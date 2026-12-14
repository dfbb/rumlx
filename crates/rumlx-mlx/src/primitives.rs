//! Safe Rust bindings for custom C++ `RumlxMetalPrimitive` operations backed by:
//! - Embedded offline `rumlx_mlx_base.metallib` (Metal 3.2, M1–M6)
//! - Embedded offline `rumlx_mlx_nax.metallib` (Metal 4.0 plural `execution_simdgroups`, M5/M6)
//! - Runtime-JIT compiled Metal 4.0 NAX singular `execution_simdgroup` shaders
//!   (`nax_skinny_qmm`, `m5_gather_qmm_nax`, `oq_a8_nax`), strictly gated by
//!   [`has_nax_jit_consecutive`].

use std::cell::Cell;
use std::os::raw::c_int;

use crate::array::{Dtype, MlxArray, default_gpu_stream};
use crate::error::{MlxError, check_status, clear_last_error};
use crate::metallib::{ensure_all_metallibs_loaded, has_nax_jit_consecutive};
use crate::runtime::has_metal4_nax;

thread_local! {
    static DFLASH_SELECT_FUSED_COUNT: Cell<u64> = const { Cell::new(0) };
    static DFLASH_BLOCK_ATTN_COUNT: Cell<u64> = const { Cell::new(0) };
    static TOPK_INDICES_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// Resets the thread-local dispatch counter for [`topk_indices_prim`].
pub fn reset_topk_indices_dispatch_count() {
    TOPK_INDICES_COUNT.with(|c| c.set(0));
}

/// Returns how many times the Metal 3.2 `rumlx_topk_indices` primitive fired.
pub fn topk_indices_dispatch_count() -> u64 {
    TOPK_INDICES_COUNT.with(Cell::get)
}

/// Resets the thread-local dispatch counter for [`dflash2_select_prim`].
pub fn reset_dflash_select_fused_dispatch_count() {
    DFLASH_SELECT_FUSED_COUNT.with(|c| c.set(0));
}

/// Returns how many times the fused Metal 3.2 `rumlx_dflash2_select` primitive fired.
pub fn dflash_select_fused_dispatch_count() -> u64 {
    DFLASH_SELECT_FUSED_COUNT.with(Cell::get)
}

/// Resets the thread-local dispatch counter for [`dflash_block_attention_prim`].
pub fn reset_dflash_block_attention_dispatch_count() {
    DFLASH_BLOCK_ATTN_COUNT.with(|c| c.set(0));
}

/// Returns how many times the zero-copy ring `rumlx_dflash_block_attention` primitive fired.
pub fn dflash_block_attention_dispatch_count() -> u64 {
    DFLASH_BLOCK_ATTN_COUNT.with(Cell::get)
}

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

/// Metal 3.2 `sg8` verify QMM (`M in 1..=16`, 2/3/4/5/6/8-bit affine).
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
/// supporting mixed bit widths in `{2, 3, 4, 5, 6, 8}` with shared `group_size`.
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

/// Metal 4.0 NAX runtime-JIT `nax_skinny_qmm` (`M in 1..=48`, 4/5/6/8-bit GS64/GS128).
pub fn nax_skinny_qmm(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    group_size: i32,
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
            group_size as c_int,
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

/// Flags for [`gdn_step_fused_prim`].
pub const GDN_FUSED_FLAG_SIGMOID_GATE: u32 = 1 << 0;
pub const GDN_FUSED_FLAG_TILED_V_HEADS: u32 = 1 << 1;
pub const GDN_FUSED_FLAG_IS_TREE: u32 = 1 << 2;
pub const GDN_FUSED_FLAG_DEFERRED: u32 = 1 << 3;

/// Output of [`gdn_step_fused_prim`].
#[derive(Debug, Clone)]
pub struct GdnStepFusedOutputs {
    pub gated_out: MlxArray,
    pub state_out: MlxArray,
    pub conv_state_out: MlxArray,
    pub step_k: Option<MlxArray>,
    pub step_v: Option<MlxArray>,
    pub step_decay: Option<MlxArray>,
    pub step_beta: Option<MlxArray>,
}

/// Metal 3.2 single-launch fused GDN step primitive (`rumlx_mlx_base.metallib`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_fused_prim(
    qkv: &MlxArray,
    z: &MlxArray,
    a: &MlxArray,
    b: &MlxArray,
    conv_w: &MlxArray,
    conv_state_in: &MlxArray,
    a_scale: &MlxArray,
    dt_bias: &MlxArray,
    norm_w: &MlxArray,
    state_in: &MlxArray,
    tree_parent: &MlxArray,
    tree_ancestors: &MlxArray,
    prev_k: &MlxArray,
    prev_v: &MlxArray,
    prev_decay: &MlxArray,
    prev_beta: &MlxArray,
    num_k_heads: i32,
    num_v_heads: i32,
    key_head_dim: i32,
    value_head_dim: i32,
    keep_steps: i32,
    rms_norm_eps: f32,
    flags: u32,
) -> Result<GdnStepFusedOutputs, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let deferred = (flags & GDN_FUSED_FLAG_DEFERRED) != 0;

    let mut out_gated = MlxArray::new_empty_raw();
    let mut out_state = MlxArray::new_empty_raw();
    let mut out_conv_state = MlxArray::new_empty_raw();
    let mut out_step_k = MlxArray::new_empty_raw();
    let mut out_step_v = MlxArray::new_empty_raw();
    let mut out_step_decay = MlxArray::new_empty_raw();
    let mut out_step_beta = MlxArray::new_empty_raw();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gdn_step_fused(
            &mut out_gated,
            &mut out_state,
            &mut out_conv_state,
            &mut out_step_k,
            &mut out_step_v,
            &mut out_step_decay,
            &mut out_step_beta,
            qkv.raw(),
            z.raw(),
            a.raw(),
            b.raw(),
            conv_w.raw(),
            conv_state_in.raw(),
            a_scale.raw(),
            dt_bias.raw(),
            norm_w.raw(),
            state_in.raw(),
            tree_parent.raw(),
            tree_ancestors.raw(),
            prev_k.raw(),
            prev_v.raw(),
            prev_decay.raw(),
            prev_beta.raw(),
            num_k_heads as c_int,
            num_v_heads as c_int,
            key_head_dim as c_int,
            value_head_dim as c_int,
            keep_steps as c_int,
            rms_norm_eps,
            flags,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gdn_step_fused") {
        unsafe {
            mlx_sys::mlx_array_free(out_gated);
            mlx_sys::mlx_array_free(out_state);
            mlx_sys::mlx_array_free(out_conv_state);
            mlx_sys::mlx_array_free(out_step_k);
            mlx_sys::mlx_array_free(out_step_v);
            mlx_sys::mlx_array_free(out_step_decay);
            mlx_sys::mlx_array_free(out_step_beta);
        }
        return Err(e);
    }

    if !deferred {
        unsafe {
            mlx_sys::mlx_array_free(out_step_k);
            mlx_sys::mlx_array_free(out_step_v);
            mlx_sys::mlx_array_free(out_step_decay);
            mlx_sys::mlx_array_free(out_step_beta);
        }
        return Ok(GdnStepFusedOutputs {
            gated_out: unsafe { MlxArray::from_raw(out_gated) },
            state_out: unsafe { MlxArray::from_raw(out_state) },
            conv_state_out: unsafe { MlxArray::from_raw(out_conv_state) },
            step_k: None,
            step_v: None,
            step_decay: None,
            step_beta: None,
        });
    }

    Ok(GdnStepFusedOutputs {
        gated_out: unsafe { MlxArray::from_raw(out_gated) },
        state_out: unsafe { MlxArray::from_raw(out_state) },
        conv_state_out: unsafe { MlxArray::from_raw(out_conv_state) },
        step_k: Some(unsafe { MlxArray::from_raw(out_step_k) }),
        step_v: Some(unsafe { MlxArray::from_raw(out_step_v) }),
        step_decay: Some(unsafe { MlxArray::from_raw(out_step_decay) }),
        step_beta: Some(unsafe { MlxArray::from_raw(out_step_beta) }),
    })
}

/// Flags for [`qsa_prep_qk_mrope_prim`].
pub const QSA_PREP_FLAG_HAS_GATE: u32 = 1 << 0;
pub const QSA_PREP_FLAG_USE_COS_SIN: u32 = 1 << 1;

/// Metal 3.2 single-launch fused QSA Q/K RMSNorm + gate split + RoPE / 3D M-RoPE.
#[allow(clippy::too_many_arguments)]
pub fn qsa_prep_qk_mrope_prim(
    q_proj: &MlxArray,
    k_proj: &MlxArray,
    q_norm_w: &MlxArray,
    k_norm_w: &MlxArray,
    positions: &MlxArray,
    inv_freq: &MlxArray,
    cos_buf: &MlxArray,
    sin_buf: &MlxArray,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    rms_norm_eps: f32,
    flags: u32,
) -> Result<(MlxArray, MlxArray, Option<MlxArray>), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let has_gate = (flags & QSA_PREP_FLAG_HAS_GATE) != 0;
    let mut out_q = MlxArray::new_empty_raw();
    let mut out_k = MlxArray::new_empty_raw();
    let mut out_gate = MlxArray::new_empty_raw();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_qsa_prep_qk_mrope(
            &mut out_q,
            &mut out_k,
            &mut out_gate,
            q_proj.raw(),
            k_proj.raw(),
            q_norm_w.raw(),
            k_norm_w.raw(),
            positions.raw(),
            inv_freq.raw(),
            cos_buf.raw(),
            sin_buf.raw(),
            n_heads as c_int,
            n_kv_heads as c_int,
            head_dim as c_int,
            rotary_dim as c_int,
            rms_norm_eps,
            flags,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_qsa_prep_qk_mrope") {
        unsafe {
            mlx_sys::mlx_array_free(out_q);
            mlx_sys::mlx_array_free(out_k);
            mlx_sys::mlx_array_free(out_gate);
        }
        return Err(e);
    }

    let q = unsafe { MlxArray::from_raw(out_q) };
    let k = unsafe { MlxArray::from_raw(out_k) };
    let gate = if has_gate {
        Some(unsafe { MlxArray::from_raw(out_gate) })
    } else {
        unsafe { mlx_sys::mlx_array_free(out_gate) };
        None
    };
    Ok((q, k, gate))
}

/// Metal 3.2 zero-copy QSA verify SDPA primitive with inline causal or `VerifyTree` ancestors mask.
pub fn qsa_verify_sdpa_prim(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    ancestors: &MlxArray,
    kv_len: i32,
    scale: f32,
    use_ancestors_mask: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_qsa_verify_sdpa(
            &mut out,
            queries.raw(),
            keys.raw(),
            values.raw(),
            ancestors.raw(),
            kv_len as c_int,
            scale,
            use_ancestors_mask,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_qsa_verify_sdpa") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 16-head GPU Resident PLE hash + multi-shard windowed gather & concat primitive.
#[allow(clippy::too_many_arguments)]
pub fn ple_hash_gather_16head_prim(
    prev_history: &MlxArray,
    input_ids: &MlxArray,
    layer_multipliers: &MlxArray,
    head_vocab_sizes: &MlxArray,
    head_offsets: &MlxArray,
    weight_scale: &MlxArray,
    shard_weights: &[&MlxArray],
    shard_scales: Option<&[&MlxArray]>,
    shard_biases: Option<&[&MlxArray]>,
    shard_offsets: &[i64],
    ngram_size: i32,
    heads_per_ngram: i32,
    head_dim: i32,
    ple_eos_token_id: i64,
    bits: i32,
    group_size: i32,
    has_biases: bool,
    has_weight_scale: bool,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let num_shards = shard_weights.len();
    if num_shards == 0 || shard_offsets.len() != num_shards + 1 {
        return Err(MlxError::InvalidArg(format!(
            "ple_hash_gather_16head_prim invalid shards ({num_shards}) / offsets ({})",
            shard_offsets.len()
        )));
    }
    let is_quantized = shard_scales.is_some();
    if let Some(scales) = shard_scales
        && scales.len() != num_shards
    {
        return Err(MlxError::InvalidArg(format!(
            "ple_hash_gather_16head_prim shard_scales len ({}) != num_shards ({num_shards})",
            scales.len()
        )));
    }
    if has_biases {
        if !is_quantized {
            return Err(MlxError::InvalidArg(
                "ple_hash_gather_16head_prim has_biases=true requires quantized shard_scales"
                    .into(),
            ));
        }
        match shard_biases {
            Some(biases) if biases.len() == num_shards => {}
            Some(biases) => {
                return Err(MlxError::InvalidArg(format!(
                    "ple_hash_gather_16head_prim shard_biases len ({}) != num_shards ({num_shards})",
                    biases.len()
                )));
            }
            None => {
                return Err(MlxError::InvalidArg(
                    "ple_hash_gather_16head_prim has_biases=true requires shard_biases=Some(..)"
                        .into(),
                ));
            }
        }
    } else if let Some(biases) = shard_biases
        && biases.len() != num_shards
    {
        return Err(MlxError::InvalidArg(format!(
            "ple_hash_gather_16head_prim shard_biases len ({}) != num_shards ({num_shards})",
            biases.len()
        )));
    }

    let _ = ensure_all_metallibs_loaded()?;

    let w_raws: Vec<mlx_sys::mlx_array> = shard_weights.iter().map(|a| a.raw()).collect();
    let sc_raws: Vec<mlx_sys::mlx_array> = shard_scales
        .map(|s| s.iter().map(|a| a.raw()).collect())
        .unwrap_or_default();
    let bi_raws: Vec<mlx_sys::mlx_array> = shard_biases
        .map(|b| b.iter().map(|a| a.raw()).collect())
        .unwrap_or_default();

    let mut out_embeds = MlxArray::new_empty_raw();
    let mut out_rows = MlxArray::new_empty_raw();
    let mut out_next = MlxArray::new_empty_raw();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_ple_hash_gather_16head(
            &mut out_embeds,
            &mut out_rows,
            &mut out_next,
            prev_history.raw(),
            input_ids.raw(),
            layer_multipliers.raw(),
            head_vocab_sizes.raw(),
            head_offsets.raw(),
            weight_scale.raw(),
            w_raws.as_ptr(),
            if is_quantized {
                sc_raws.as_ptr()
            } else {
                std::ptr::null()
            },
            if is_quantized && !bi_raws.is_empty() {
                bi_raws.as_ptr()
            } else {
                std::ptr::null()
            },
            shard_offsets.as_ptr(),
            num_shards as c_int,
            ngram_size as c_int,
            heads_per_ngram as c_int,
            head_dim as c_int,
            ple_eos_token_id,
            is_quantized,
            bits as c_int,
            group_size as c_int,
            has_biases,
            has_weight_scale,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_ple_hash_gather_16head") {
        unsafe {
            mlx_sys::mlx_array_free(out_embeds);
            mlx_sys::mlx_array_free(out_rows);
            mlx_sys::mlx_array_free(out_next);
        }
        return Err(e);
    }
    Ok(unsafe {
        (
            MlxArray::from_raw(out_embeds),
            MlxArray::from_raw(out_rows),
            MlxArray::from_raw(out_next),
        )
    })
}

/// Metal 3.2 single-launch fused DFlash2 left-to-right `CandidateSelector`
/// (`rumlx_mlx_base.metallib`).
///
/// Returns `(tokens [B, P] i32, logq [B, P, C] f32, conf [B, P] f32)`.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_select_prim(
    cand: &MlxArray,
    unary: &MlxArray,
    proj: &MlxArray,
    anchors: &MlxArray,
    pcb: &MlxArray,
    scb: &MlxArray,
    row_params: &MlxArray,
    uniforms: &MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_tokens = MlxArray::new_empty_raw();
    let mut out_logq = MlxArray::new_empty_raw();
    let mut out_conf = MlxArray::new_empty_raw();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_dflash2_select(
            &mut out_tokens,
            &mut out_logq,
            &mut out_conf,
            cand.raw(),
            unary.raw(),
            proj.raw(),
            anchors.raw(),
            pcb.raw(),
            scb.raw(),
            row_params.raw(),
            uniforms.raw(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_dflash2_select") {
        unsafe {
            mlx_sys::mlx_array_free(out_tokens);
            mlx_sys::mlx_array_free(out_logq);
            mlx_sys::mlx_array_free(out_conf);
        }
        return Err(e);
    }
    DFLASH_SELECT_FUSED_COUNT.with(|c| c.set(c.get() + 1));
    Ok(unsafe {
        (
            MlxArray::from_raw(out_tokens),
            MlxArray::from_raw(out_logq),
            MlxArray::from_raw(out_conf),
        )
    })
}

/// Metal 3.2 zero-copy in-place ring-cache DFlash2 `block_attention`
/// (`rumlx_mlx_base.metallib`), eliminating KV history concatenation copies.
#[allow(clippy::too_many_arguments)]
pub fn dflash_block_attention_prim(
    q: &MlxArray,
    ring_k: &MlxArray,
    ring_v: &MlxArray,
    block_k: &MlxArray,
    block_v: &MlxArray,
    mask: &MlxArray,
    scale: f32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_dflash_block_attention(
            &mut out,
            q.raw(),
            ring_k.raw(),
            ring_v.raw(),
            block_k.raw(),
            block_v.raw(),
            mask.raw(),
            scale,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_dflash_block_attention") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    DFLASH_BLOCK_ATTN_COUNT.with(|c| c.set(c.get() + 1));
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 exact Top-K (`1 <= k <= min(64, V)`) over the last axis of
/// BF16/FP16/F32 tensors (`rumlx_mlx_base.metallib`), replacing slow
/// `ops::argpartition_axis` for `CoarseDraftHead` (248K top-64) and
/// `CandidateSelector` (148K/248K top-16/32).
///
/// Returns sorted descending `(indices [..., k] Int32, values [..., k] Float32)`.
pub fn topk_indices_prim(x: &MlxArray, k: i32) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_indices = MlxArray::new_empty_raw();
    let mut out_values = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_topk_indices(
            &mut out_indices,
            &mut out_values,
            x.raw(),
            k as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_topk_indices") {
        unsafe {
            mlx_sys::mlx_array_free(out_indices);
            mlx_sys::mlx_array_free(out_values);
        }
        return Err(e);
    }
    TOPK_INDICES_COUNT.with(|c| c.set(c.get() + 1));
    Ok(unsafe {
        (
            MlxArray::from_raw(out_indices),
            MlxArray::from_raw(out_values),
        )
    })
}

/// Metal 3.2 GGUF native-row -> `MDGG0001` three-plane GPU repacker
/// (`rumlx_mlx_base.metallib`, M1-M6 compatible).
///
/// Expects `src` to be 2-D `UInt8 [rows, src_row_bytes]` with `rows > 0`,
/// `rows % 64 == 0`, and `input_size % max(32, fmt.block_elements) == 0`.
/// Returns `(plane0, Option<plane1>, meta)` where `plane1` is `None` when
/// `has_plane1` is `false`.
pub fn gguf_repack_prim(
    src: &MlxArray,
    rows: u32,
    input_size: u32,
    fmt: u32,
    has_plane1: bool,
) -> Result<(MlxArray, Option<MlxArray>, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_p0 = MlxArray::new_empty_raw();
    let mut out_p1 = MlxArray::new_empty_raw();
    let mut out_meta = MlxArray::new_empty_raw();

    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gguf_repack(
            &mut out_p0,
            &mut out_p1,
            &mut out_meta,
            src.raw(),
            rows,
            input_size,
            fmt,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gguf_repack") {
        unsafe {
            mlx_sys::mlx_array_free(out_p0);
            mlx_sys::mlx_array_free(out_p1);
            mlx_sys::mlx_array_free(out_meta);
        }
        return Err(e);
    }

    let p0 = unsafe { MlxArray::from_raw(out_p0) };
    let p1 = if has_plane1 {
        Some(unsafe { MlxArray::from_raw(out_p1) })
    } else {
        unsafe { mlx_sys::mlx_array_free(out_p1) };
        None
    };
    let meta = unsafe { MlxArray::from_raw(out_meta) };
    Ok((p0, p1, meta))
}

/// On-the-fly GGUF `MDGG0001` linear projection primitive (`y = x @ W^T [+ bias]`):
/// - `mode = 0`: `gguf_column` (`rumlx_mlx_base.metallib`, `M in 1..=2`)
/// - `mode = 1`: `gguf_sgmatrix` (`rumlx_mlx_base.metallib`, universal M1–M6)
/// - `mode = 2`: `gguf_staged_nax` (`rumlx_mlx_nax.metallib`, M5/M6 BF16/FP16 exact)
/// - `mode = 3`: `gguf_staged_nax_int8` (`rumlx_mlx_nax.metallib`, M5/M6 INT8 Prefill,
///   strictly whitelisted for `Q8_0`/`AF4G64`/`AF5G64`/`AF8G64`)
#[allow(clippy::too_many_arguments)]
pub fn gguf_linear_prim(
    x: &MlxArray,
    plane0: &MlxArray,
    plane1: Option<&MlxArray>,
    meta: &MlxArray,
    bias: Option<&MlxArray>,
    out_features: u32,
    in_features: u32,
    fmt: u32,
    mode: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if mode >= 2 && !has_metal4_nax() {
        return Err(MlxError::InvalidArg(format!(
            "gguf_linear_prim(mode={mode}) requires Metal 4 NAX which is unavailable or disabled"
        )));
    }
    let p1 = plane1.unwrap_or(plane0);
    let b = bias.unwrap_or(x);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gguf_linear(
            &mut res,
            x.raw(),
            plane0.raw(),
            p1.raw(),
            meta.raw(),
            b.raw(),
            out_features,
            in_features,
            fmt,
            bias.is_some(),
            mode as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gguf_linear") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// On-the-fly GGUF `MDGG0001` segmented 16-row single-expert MoE primitive binding
/// zero-copy 1-expert views (`GgufOneExpertViews`) to prevent MLX's 50 MiB command-buffer
/// auto-flush:
/// - `use_nax = true`: `moe_gguf_nax` (`rumlx_mlx_nax.metallib`, M5/M6 plural `execution_simdgroups<4>`)
/// - `use_nax = false`: `moe_gguf_base` (`rumlx_mlx_base.metallib`, M1–M6 Metal 3.2 fallback)
#[allow(clippy::too_many_arguments)]
pub fn moe_gguf_prim(
    x: &MlxArray,
    p0_view: &MlxArray,
    p1_view: Option<&MlxArray>,
    meta_view: &MlxArray,
    sorted_indices: &MlxArray,
    row_map: Option<&MlxArray>,
    num_experts: u32,
    out_features: u32,
    in_features: u32,
    fmt: u32,
    expert_stride_p0: u64,
    expert_stride_p1: u64,
    expert_stride_meta: u64,
    use_nax: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if use_nax && !has_metal4_nax() {
        return Err(MlxError::InvalidArg(
            "moe_gguf_prim(use_nax=true) requires Metal 4 NAX which is unavailable or disabled"
                .into(),
        ));
    }
    let p1 = p1_view.unwrap_or(p0_view);
    let rmap = row_map.unwrap_or(sorted_indices);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_moe_gguf(
            &mut res,
            x.raw(),
            p0_view.raw(),
            p1.raw(),
            meta_view.raw(),
            sorted_indices.raw(),
            rmap.raw(),
            num_experts,
            out_features,
            in_features,
            fmt,
            expert_stride_p0,
            expert_stride_p1,
            expert_stride_meta,
            row_map.is_some(),
            use_nax,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_moe_gguf") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 on-the-fly native GGML row gather primitive (`rumlx_mlx_base.metallib`):
/// dequantizes rows of `raw_rows [vocab_size, row_bytes]` indexed by `tokens [...]`
/// directly into `out_dtype` (`0 = BF16`, `1 = FP16`, `2 = F32`).
#[allow(clippy::too_many_arguments)]
pub fn gguf_embed_gather_prim(
    tokens: &MlxArray,
    raw_rows: &MlxArray,
    ggml_type: u32,
    vocab_size: u32,
    embed_dim: u32,
    row_bytes: u32,
    out_dtype: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gguf_embed_gather(
            &mut res,
            tokens.raw(),
            raw_rows.raw(),
            ggml_type,
            vocab_size,
            embed_dim,
            row_bytes,
            out_dtype as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gguf_embed_gather") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 exact 4.5 bpw NVFP4 KV cache quantize/write primitive (`gqa_ratio` in `{8, 12}`):
/// returns `(k_codes, k_scales, v_codes, v_scales)` all `UInt8`.
pub fn nvfp4_kv_write_prim(
    k_in: &MlxArray,
    v_in: &MlxArray,
    gqa_ratio: i32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut kc = MlxArray::new_empty_raw();
    let mut ks = MlxArray::new_empty_raw();
    let mut vc = MlxArray::new_empty_raw();
    let mut vs = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_write(
            &mut kc,
            &mut ks,
            &mut vc,
            &mut vs,
            k_in.raw(),
            v_in.raw(),
            gqa_ratio as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_nvfp4_kv_write") {
        unsafe {
            mlx_sys::mlx_array_free(kc);
            mlx_sys::mlx_array_free(ks);
            mlx_sys::mlx_array_free(vc);
            mlx_sys::mlx_array_free(vs);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(kc) },
        unsafe { MlxArray::from_raw(ks) },
        unsafe { MlxArray::from_raw(vc) },
        unsafe { MlxArray::from_raw(vs) },
    ))
}

/// Metal 3.2 exact 4.5 bpw NVFP4 KV dense/sparse SDPA primitive (`gqa_ratio` in `{8, 12}`).
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_kv_attend_prim(
    queries: &MlxArray,
    k_codes: &MlxArray,
    k_scales: &MlxArray,
    v_codes: &MlxArray,
    v_scales: &MlxArray,
    token_indices: Option<&MlxArray>,
    token_counts: Option<&MlxArray>,
    ancestors_mask: Option<&MlxArray>,
    visible: i32,
    gqa_ratio: i32,
    scale: f32,
    causal: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let dummy_i32 = MlxArray::zeros(&[1], Dtype::Int32)?;
    let dummy_u32 = MlxArray::zeros(&[1], Dtype::UInt32)?;
    let tidx = token_indices.unwrap_or(&dummy_i32);
    let tcnt = token_counts.unwrap_or(&dummy_i32);
    let anc = ancestors_mask.unwrap_or(&dummy_u32);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_attend(
            &mut res,
            queries.raw(),
            k_codes.raw(),
            k_scales.raw(),
            v_codes.raw(),
            v_scales.raw(),
            tidx.raw(),
            tcnt.raw(),
            anc.raw(),
            visible as c_int,
            gqa_ratio as c_int,
            scale,
            causal,
            token_indices.is_some(),
            token_counts.is_some(),
            ancestors_mask.is_some(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_nvfp4_kv_attend") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 exact 4.5 bpw NVFP4 KV speculative path commit/compaction (`gqa_ratio` in `{8, 12}`).
pub fn nvfp4_kv_commit_prim(
    k_codes: &MlxArray,
    k_scales: &MlxArray,
    v_codes: &MlxArray,
    v_scales: &MlxArray,
    accepted_rows: &MlxArray,
    base_offset: i32,
    gqa_ratio: i32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_kc = MlxArray::new_empty_raw();
    let mut out_ks = MlxArray::new_empty_raw();
    let mut out_vc = MlxArray::new_empty_raw();
    let mut out_vs = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_commit(
            &mut out_kc,
            &mut out_ks,
            &mut out_vc,
            &mut out_vs,
            k_codes.raw(),
            k_scales.raw(),
            v_codes.raw(),
            v_scales.raw(),
            accepted_rows.raw(),
            base_offset as c_int,
            gqa_ratio as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_nvfp4_kv_commit") {
        unsafe {
            mlx_sys::mlx_array_free(out_kc);
            mlx_sys::mlx_array_free(out_ks);
            mlx_sys::mlx_array_free(out_vc);
            mlx_sys::mlx_array_free(out_vs);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(out_kc) },
        unsafe { MlxArray::from_raw(out_ks) },
        unsafe { MlxArray::from_raw(out_vc) },
        unsafe { MlxArray::from_raw(out_vs) },
    ))
}

/// Metal 3.2 exact 4.5 bpw NVFP4 KV dequantize helper (`0 = BF16`, `1 = FP16`, `2 = F32`).
pub fn nvfp4_kv_dequant_prim(
    codes: &MlxArray,
    scales: &MlxArray,
    out_dtype: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_dequant(
            &mut res,
            codes.raw(),
            scales.raw(),
            out_dtype as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_nvfp4_kv_dequant") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// oQh v1 Primitives (`rumlx_mlx_base.metallib`, `oqh_v1.metal`)
// ============================================================================

/// Metal 3.2 oQh v1 row-scale QMV (`bits in {2, 3, 4, 5, 6, 8}`, optional fused pair).
#[allow(clippy::too_many_arguments)]
pub fn oqh_qmv_prim(
    x: &MlxArray,
    w: &MlxArray,
    rscale: &MlxArray,
    pair: Option<(&MlxArray, &MlxArray)>,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let (wb, rsb, has_pair) = match pair {
        Some((wb, rsb)) => (wb, rsb, true),
        None => (w, rscale, false),
    };
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oqh_qmv(
            &mut res,
            x.raw(),
            w.raw(),
            rscale.raw(),
            wb.raw(),
            rsb.raw(),
            bits as c_int,
            has_pair,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oqh_qmv") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 oQh v1 row-scale routed-expert gather QMV (`bits in {2, 3, 4, 5, 6, 8}`, optional pair).
#[allow(clippy::too_many_arguments)]
pub fn oqh_gather_qmv_prim(
    x: &MlxArray,
    w: &MlxArray,
    rscale: &MlxArray,
    indices: &MlxArray,
    pair: Option<(&MlxArray, &MlxArray)>,
    bits: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let (wb, rsb, has_pair) = match pair {
        Some((wb, rsb)) => (wb, rsb, true),
        None => (w, rscale, false),
    };
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oqh_gather_qmv(
            &mut res,
            x.raw(),
            w.raw(),
            rscale.raw(),
            indices.raw(),
            wb.raw(),
            rsb.raw(),
            bits as c_int,
            has_pair,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oqh_gather_qmv") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 oQh v1 row RMSNorm + 256-wide block FWHT (`D % 256 == 0 && D <= 8192`).
/// Returns `(rotated, plain)`.
pub fn oqh_rmsnorm_had_prim(
    x: &MlxArray,
    weight: &MlxArray,
    signs: &MlxArray,
    eps: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_rot = MlxArray::new_empty_raw();
    let mut out_plain = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oqh_rmsnorm_had(
            &mut out_rot,
            &mut out_plain,
            x.raw(),
            weight.raw(),
            signs.raw(),
            eps,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oqh_rmsnorm_had") {
        unsafe {
            mlx_sys::mlx_array_free(out_rot);
            mlx_sys::mlx_array_free(out_plain);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(out_rot) },
        unsafe { MlxArray::from_raw(out_plain) },
    ))
}

/// Metal 3.2 oQh v1 producer activation / pure rotation + block FWHT (`block in {128, 256}`,
/// `mode in {0=SwiGLU, 2=ClampedSwiGLU, 3=Rotate}`).
#[allow(clippy::too_many_arguments)]
pub fn oqh_act_had_prim(
    a: &MlxArray,
    b: Option<&MlxArray>,
    signs: &MlxArray,
    block: i32,
    mode: i32,
    split: bool,
    limit: f32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let b_ref = b.unwrap_or(a);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oqh_act_had(
            &mut res,
            a.raw(),
            b_ref.raw(),
            signs.raw(),
            block as c_int,
            mode as c_int,
            split,
            limit,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oqh_act_had") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 oQh v1 per-head 128 gated RMSNorm + block FWHT.
/// `gate_act`: `0 = SiLU` (Qwen3.5), `1 = Sigmoid` (Qwen4).
/// Returns `(rotated, plain)`.
#[allow(clippy::too_many_arguments)]
pub fn oqh_gnorm_had_prim(
    x: &MlxArray,
    z: &MlxArray,
    weight: &MlxArray,
    signs: &MlxArray,
    eps: f32,
    block: i32,
    gate_act: i32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_rot = MlxArray::new_empty_raw();
    let mut out_plain = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_oqh_gnorm_had(
            &mut out_rot,
            &mut out_plain,
            x.raw(),
            z.raw(),
            weight.raw(),
            signs.raw(),
            eps,
            block as c_int,
            gate_act as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_oqh_gnorm_had") {
        unsafe {
            mlx_sys::mlx_array_free(out_rot);
            mlx_sys::mlx_array_free(out_plain);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(out_rot) },
        unsafe { MlxArray::from_raw(out_plain) },
    ))
}

// ============================================================================
// oQh v2 FITQ 16x16 Trellis Primitives (`trellis_v2.metal` + `trellis_nax.metal`)
// ============================================================================

/// Metal 3.2 FITQ 16x16 Trellis dense decode GEMV (`1 <= M <= 4`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_dense_gemv_prim(
    words: &MlxArray,
    x: &MlxArray,
    isign: &MlxArray,
    osign: &MlxArray,
    rs: &MlxArray,
    code_id: i32,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_dense_gemv(
            &mut res,
            words.raw(),
            x.raw(),
            isign.raw(),
            osign.raw(),
            rs.raw(),
            code_id as c_int,
            n_out as c_int,
            k_in as c_int,
            rot_in as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_dense_gemv") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 FITQ 16x16 Trellis prefill input rotation (`x [M, K] bf16 -> (xr [pad_m, K] fp16, xsum [pad_m, K/XG] f32)`).
pub fn trellis_rotate_prim(
    x: &MlxArray,
    isign: &MlxArray,
    rot_in: i32,
    pad_m: i32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_xr = MlxArray::new_empty_raw();
    let mut out_xsum = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_rotate(
            &mut out_xr,
            &mut out_xsum,
            x.raw(),
            isign.raw(),
            rot_in as c_int,
            pad_m as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_rotate") {
        unsafe {
            mlx_sys::mlx_array_free(out_xr);
            mlx_sys::mlx_array_free(out_xsum);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(out_xr) },
        unsafe { MlxArray::from_raw(out_xsum) },
    ))
}

/// FITQ 16x16 Trellis dense prefill GEMM (`use_nax = true` runs Metal 4.0 NAX runtime JIT on M5+;
/// `use_nax = false` runs Metal 3.2 `trellis_v2.metal`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_dense_gemm_prim(
    words: &MlxArray,
    xr: &MlxArray,
    xsum: &MlxArray,
    rs: &MlxArray,
    osign: &MlxArray,
    code_id: i32,
    m_rows: i32,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
    use_nax: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if use_nax && !has_metal4_nax() {
        return Err(MlxError::InvalidArg(
            "trellis_dense_gemm_prim(use_nax=true) requires Metal 4 NAX which is unavailable or disabled"
                .into(),
        ));
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_dense_gemm(
            &mut res,
            words.raw(),
            xr.raw(),
            xsum.raw(),
            rs.raw(),
            osign.raw(),
            code_id as c_int,
            m_rows as c_int,
            n_out as c_int,
            k_in as c_int,
            rot_in as c_int,
            use_nax,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_dense_gemm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 FITQ 16x16 Trellis dense weight dequantize (`expand` + `unrotate` -> `[N, K]` BF16).
#[allow(clippy::too_many_arguments)]
pub fn trellis_dequant_prim(
    words: &MlxArray,
    rs: &MlxArray,
    isign: &MlxArray,
    osign: &MlxArray,
    code_id: i32,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_dequant(
            &mut res,
            words.raw(),
            rs.raw(),
            isign.raw(),
            osign.raw(),
            code_id as c_int,
            n_out as c_int,
            k_in as c_int,
            rot_in as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_dequant") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 FITQ 16x16 Trellis MoE decode gate+up (`M <= 64`, 1-expert view `w_view1`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_decode_gu_prim(
    w_view1: &MlxArray,
    rs: &MlxArray,
    os: &MlxArray,
    wsh: &MlxArray,
    isg: &MlxArray,
    x: &MlxArray,
    inds: &MlxArray,
    gw: &MlxArray,
    code_id: i32,
    shared_code_id: i32,
    hidden: i32,
    inter: i32,
    num_experts: i32,
    top_k: i32,
    has_shared: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_moe_decode_gu(
            &mut res,
            w_view1.raw(),
            rs.raw(),
            os.raw(),
            wsh.raw(),
            isg.raw(),
            x.raw(),
            inds.raw(),
            gw.raw(),
            code_id as c_int,
            shared_code_id as c_int,
            hidden as c_int,
            inter as c_int,
            num_experts as c_int,
            top_k as c_int,
            has_shared,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_moe_decode_gu") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 FITQ 16x16 Trellis MoE decode down (`M <= 64`, 1-expert view `w_view1`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_decode_dn_prim(
    w_view1: &MlxArray,
    rs: &MlxArray,
    os: &MlxArray,
    isx: &MlxArray,
    wsh: &MlxArray,
    parts: &MlxArray,
    inds: &MlxArray,
    scores: &MlxArray,
    residual: Option<&MlxArray>,
    code_id: i32,
    shared_code_id: i32,
    hidden: i32,
    inter: i32,
    num_experts: i32,
    top_k: i32,
    has_shared: bool,
    sum_slots: bool,
    act_kind: i32,
    act_p0: f32,
    act_p1: f32,
    out_dtype: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let res_ref = residual.unwrap_or(scores);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_moe_decode_dn(
            &mut res,
            w_view1.raw(),
            rs.raw(),
            os.raw(),
            isx.raw(),
            wsh.raw(),
            parts.raw(),
            inds.raw(),
            scores.raw(),
            res_ref.raw(),
            code_id as c_int,
            shared_code_id as c_int,
            hidden as c_int,
            inter as c_int,
            num_experts as c_int,
            top_k as c_int,
            has_shared,
            residual.is_some(),
            sum_slots,
            act_kind as c_int,
            act_p0,
            act_p1,
            out_dtype as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_moe_decode_dn") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 FITQ 16x16 Trellis MoE prefill tile plan.
pub fn trellis_moe_plan_prim(
    order: &MlxArray,
    flat: &MlxArray,
    num_experts: i32,
    bm: i32,
    p_rows: i32,
    tmax: i32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_tiles = MlxArray::new_empty_raw();
    let mut out_inv = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_moe_plan(
            &mut out_tiles,
            &mut out_inv,
            order.raw(),
            flat.raw(),
            num_experts as c_int,
            bm as c_int,
            p_rows as c_int,
            tmax as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_moe_plan") {
        unsafe {
            mlx_sys::mlx_array_free(out_tiles);
            mlx_sys::mlx_array_free(out_inv);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(out_tiles) },
        unsafe { MlxArray::from_raw(out_inv) },
    ))
}

/// Metal 3.2 FITQ 16x16 Trellis MoE prefill activation + per-expert input rotation.
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_act_rotate_prim(
    gu: &MlxArray,
    order: &MlxArray,
    flat: &MlxArray,
    isx: &MlxArray,
    p_rows: i32,
    inter: i32,
    rot_dn: i32,
    num_experts: i32,
    has_shared: bool,
    act_kind: i32,
    act_p0: f32,
    act_p1: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out_hr = MlxArray::new_empty_raw();
    let mut out_hs = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_moe_act_rotate(
            &mut out_hr,
            &mut out_hs,
            gu.raw(),
            order.raw(),
            flat.raw(),
            isx.raw(),
            p_rows as c_int,
            inter as c_int,
            rot_dn as c_int,
            num_experts as c_int,
            has_shared,
            act_kind as c_int,
            act_p0,
            act_p1,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_moe_act_rotate") {
        unsafe {
            mlx_sys::mlx_array_free(out_hr);
            mlx_sys::mlx_array_free(out_hs);
        }
        return Err(e);
    }
    Ok((
        unsafe { MlxArray::from_raw(out_hr) },
        unsafe { MlxArray::from_raw(out_hs) },
    ))
}

/// FITQ 16x16 Trellis MoE prefill gather GEMM (NAX M5+ or Metal 3.2 SIMD fallback).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_gemm_prim(
    w_view1: &MlxArray,
    wsh: &MlxArray,
    x: &MlxArray,
    xsum: &MlxArray,
    rs: &MlxArray,
    rssh: &MlxArray,
    os: &MlxArray,
    ossh: &MlxArray,
    tiles: &MlxArray,
    order: &MlxArray,
    scores: &MlxArray,
    sgl: &MlxArray,
    code_id: i32,
    shared_code_id: i32,
    n_out: i32,
    k_in: i32,
    rot_in: i32,
    num_experts: i32,
    topk1: i32,
    has_shared: bool,
    is_down: bool,
    bm: i32,
    p_rows: i32,
    use_nax: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if use_nax && !has_metal4_nax() {
        return Err(MlxError::InvalidArg(
            "trellis_moe_gemm_prim(use_nax=true) requires Metal 4 NAX which is unavailable or disabled"
                .into(),
        ));
    }
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_moe_gemm(
            &mut res,
            w_view1.raw(),
            wsh.raw(),
            x.raw(),
            xsum.raw(),
            rs.raw(),
            rssh.raw(),
            os.raw(),
            ossh.raw(),
            tiles.raw(),
            order.raw(),
            scores.raw(),
            sgl.raw(),
            code_id as c_int,
            shared_code_id as c_int,
            n_out as c_int,
            k_in as c_int,
            rot_in as c_int,
            num_experts as c_int,
            topk1 as c_int,
            has_shared,
            is_down,
            bm as c_int,
            p_rows as c_int,
            use_nax,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_moe_gemm") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

/// Metal 3.2 FITQ 16x16 Trellis MoE prefill combine (`residual + sum_k contrib[inv[t, k]]`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_moe_combine_prim(
    residual: Option<&MlxArray>,
    contrib: &MlxArray,
    inv: &MlxArray,
    m_rows: i32,
    hidden: i32,
    topk1: i32,
    out_dtype: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let res_ref = residual.unwrap_or(contrib);
    let mut res = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_trellis_moe_combine(
            &mut res,
            res_ref.raw(),
            contrib.raw(),
            inv.raw(),
            m_rows as c_int,
            hidden as c_int,
            topk1 as c_int,
            residual.is_some(),
            out_dtype as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_trellis_moe_combine") {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(res) })
}

// ============================================================================
// Inkling-2-Mini Baseline Metal 3.2 Primitives (`inkling2_kernels.metal`)
// ============================================================================

/// Metal 3.2 Inkling-2 causal short convolution (`sconv(k=4)`) with weight-dtype
/// rounding before residual add, optional FP32 external residual add, and full
/// FP32 padded window `xp` (`[B, L+K-1, C]`) for O(1) speculative verify rollback.
pub fn inkling2_short_conv(
    x: &MlxArray,
    w: &MlxArray,
    state: &MlxArray,
    residual: Option<&MlxArray>,
    scale: f32,
    out_f32: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let target_dt = w.dtype();
    let x_cast;
    let x_ref = if x.dtype() == target_dt {
        x
    } else {
        x_cast = x.astype(target_dt)?;
        &x_cast
    };
    let st_cast;
    let st_ref = if state.dtype() == Dtype::Float32 {
        state
    } else {
        st_cast = state.astype(Dtype::Float32)?;
        &st_cast
    };
    let res_cast;
    let res_ref = match residual {
        Some(r) if r.dtype() == Dtype::Float32 => r,
        Some(r) => {
            res_cast = r.astype(Dtype::Float32)?;
            &res_cast
        }
        None => st_ref,
    };

    let mut out = MlxArray::new_empty_raw();
    let mut xp = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_short_conv(
            &mut out,
            &mut xp,
            x_ref.raw(),
            w.raw(),
            st_ref.raw(),
            res_ref.raw(),
            scale,
            residual.is_some(),
            out_f32,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_short_conv") {
        unsafe {
            mlx_sys::mlx_array_free(out);
            mlx_sys::mlx_array_free(xp);
        }
        return Err(e);
    }
    Ok(unsafe { (MlxArray::from_raw(out), MlxArray::from_raw(xp)) })
}

/// Metal 3.2 Inkling-2 full-attention K/V dynamic causal short convolution
/// (`static_w[lag] + dyn[head, lag]`, lag 0 = current) + FP32 rollback window.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_dynamic_conv(
    x: &MlxArray,
    dyn_taps: &MlxArray,
    static_w: &MlxArray,
    state: &MlxArray,
    heads: i32,
    scale: f32,
    out_f32: bool,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let dt = x.dtype();
    let dyn_cast;
    let dyn_ref = if dyn_taps.dtype() == dt {
        dyn_taps
    } else {
        dyn_cast = dyn_taps.astype(dt)?;
        &dyn_cast
    };
    let sw_cast;
    let sw_ref = if static_w.dtype() == dt {
        static_w
    } else {
        sw_cast = static_w.astype(dt)?;
        &sw_cast
    };
    let st_cast;
    let st_ref = if state.dtype() == Dtype::Float32 {
        state
    } else {
        st_cast = state.astype(Dtype::Float32)?;
        &st_cast
    };

    let mut out = MlxArray::new_empty_raw();
    let mut xp = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_dynamic_conv(
            &mut out,
            &mut xp,
            x.raw(),
            dyn_ref.raw(),
            sw_ref.raw(),
            st_ref.raw(),
            heads as c_int,
            scale,
            out_f32,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_dynamic_conv") {
        unsafe {
            mlx_sys::mlx_array_free(out);
            mlx_sys::mlx_array_free(xp);
        }
        return Err(e);
    }
    Ok(unsafe { (MlxArray::from_raw(out), MlxArray::from_raw(xp)) })
}

/// Metal 3.2 Inkling-2 fused Q/R scale + L2 clip, K L2 clip, V weightless unit-RMS,
/// and optional long-context log-tau scaling.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_qkv_post(
    q: &MlxArray,
    k: &MlxArray,
    v_f32: &MlxArray,
    r: &MlxArray,
    q_scale: &MlxArray,
    r_scale: &MlxArray,
    tau: Option<&MlxArray>,
    n_heads: i32,
    n_kv_heads: i32,
    qk_clip: f32,
    r_clip: f32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let dt = q.dtype();
    let k_cast;
    let k_ref = if k.dtype() == dt {
        k
    } else {
        k_cast = k.astype(dt)?;
        &k_cast
    };
    let v_cast;
    let v_ref = if v_f32.dtype() == Dtype::Float32 {
        v_f32
    } else {
        v_cast = v_f32.astype(Dtype::Float32)?;
        &v_cast
    };
    let r_cast;
    let r_ref = if r.dtype() == dt {
        r
    } else {
        r_cast = r.astype(dt)?;
        &r_cast
    };
    let qs_cast;
    let qs_ref = if q_scale.dtype() == dt {
        q_scale
    } else {
        qs_cast = q_scale.astype(dt)?;
        &qs_cast
    };
    let rs_cast;
    let rs_ref = if r_scale.dtype() == dt {
        r_scale
    } else {
        rs_cast = r_scale.astype(dt)?;
        &rs_cast
    };
    let tau_cast;
    let tau_ref = match tau {
        Some(t) if t.dtype() == Dtype::Float32 => t,
        Some(t) => {
            tau_cast = t.astype(Dtype::Float32)?;
            &tau_cast
        }
        None => v_ref,
    };

    let mut out_q = MlxArray::new_empty_raw();
    let mut out_k = MlxArray::new_empty_raw();
    let mut out_v = MlxArray::new_empty_raw();
    let mut out_r = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_qkv_post(
            &mut out_q,
            &mut out_k,
            &mut out_v,
            &mut out_r,
            q.raw(),
            k_ref.raw(),
            v_ref.raw(),
            r_ref.raw(),
            qs_ref.raw(),
            rs_ref.raw(),
            tau_ref.raw(),
            n_heads as c_int,
            n_kv_heads as c_int,
            qk_clip,
            r_clip,
            tau.is_some(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_qkv_post") {
        unsafe {
            mlx_sys::mlx_array_free(out_q);
            mlx_sys::mlx_array_free(out_k);
            mlx_sys::mlx_array_free(out_v);
            mlx_sys::mlx_array_free(out_r);
        }
        return Err(e);
    }
    Ok(unsafe {
        (
            MlxArray::from_raw(out_q),
            MlxArray::from_raw(out_k),
            MlxArray::from_raw(out_v),
            MlxArray::from_raw(out_r),
        )
    })
}

/// Metal 3.2 Inkling-2 No-RoPE GQA attention with `rel_extent` backward-distance
/// relative bias, per-query zero-value sink logit, and optional sliding window
/// (`window == 0` for full attention, `window > 0` for sliding attention).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_banded_sink_attn(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    rel: &MlxArray,
    sink: &MlxArray,
    scale: f32,
    window: i32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let dt = q.dtype();
    let k_cast;
    let k_ref = if k.dtype() == dt {
        k
    } else {
        k_cast = k.astype(dt)?;
        &k_cast
    };
    let v_cast;
    let v_ref = if v.dtype() == dt {
        v
    } else {
        v_cast = v.astype(dt)?;
        &v_cast
    };
    let rel_cast;
    let rel_ref = if rel.dtype() == dt {
        rel
    } else {
        rel_cast = rel.astype(dt)?;
        &rel_cast
    };
    let sink_cast;
    let sink_ref = if sink.dtype() == dt {
        sink
    } else {
        sink_cast = sink.astype(dt)?;
        &sink_cast
    };

    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_banded_sink_attn(
            &mut out,
            q.raw(),
            k_ref.raw(),
            v_ref.raw(),
            rel_ref.raw(),
            sink_ref.raw(),
            scale,
            window as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_banded_sink_attn") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 Inkling-2 FP32 unbiased sigmoid MoE router:
/// `sigmoid(logits) + bias` selects Top-K; returned weights use unbiased
/// `sigmoid(logits)[inds]` normalized * `route_scale`.
pub fn inkling2_route_topk(
    logits: &MlxArray,
    bias: &MlxArray,
    top_k: i32,
    route_scale: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let log_cast;
    let log_ref = if logits.dtype() == Dtype::Float32 {
        logits
    } else {
        log_cast = logits.astype(Dtype::Float32)?;
        &log_cast
    };
    let bias_cast;
    let bias_ref = if bias.dtype() == Dtype::Float32 {
        bias
    } else {
        bias_cast = bias.astype(Dtype::Float32)?;
        &bias_cast
    };

    let mut out_inds = MlxArray::new_empty_raw();
    let mut out_weights = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_route_topk(
            &mut out_inds,
            &mut out_weights,
            log_ref.raw(),
            bias_ref.raw(),
            top_k as c_int,
            route_scale,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_route_topk") {
        unsafe {
            mlx_sys::mlx_array_free(out_inds);
            mlx_sys::mlx_array_free(out_weights);
        }
        return Err(e);
    }
    Ok(unsafe { (MlxArray::from_raw(out_inds), MlxArray::from_raw(out_weights)) })
}

/// Metal 3.2 Inkling-2 interleaved (Safetensors `w13`) or split-half (GGUF
/// `ffn_gate_up_exps`) `SiTU(gcap, ucap)` activation with optional NVFP4
/// `global_scale / 2688.0` applied strictly BEFORE softcapping.
pub fn inkling2_situ_interleaved(
    w13_out: &MlxArray,
    global_scale: Option<&MlxArray>,
    expert_inds: Option<&MlxArray>,
    gcap: f32,
    ucap: f32,
    is_interleaved: bool,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let has_gs = global_scale.is_some() && expert_inds.is_some();
    let gs_cast;
    let gs_ref = match global_scale {
        Some(g) if has_gs && g.dtype() == Dtype::Float32 => g,
        Some(g) if has_gs => {
            gs_cast = g.astype(Dtype::Float32)?;
            &gs_cast
        }
        _ => w13_out,
    };
    let inds_cast;
    let inds_ref = match expert_inds {
        Some(idx) if has_gs && idx.dtype() == Dtype::UInt32 => idx,
        Some(idx) if has_gs => {
            inds_cast = idx.astype(Dtype::UInt32)?;
            &inds_cast
        }
        _ => w13_out,
    };

    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_situ_interleaved(
            &mut out,
            w13_out.raw(),
            gs_ref.raw(),
            inds_ref.raw(),
            gcap,
            ucap,
            has_gs,
            is_interleaved,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_situ_interleaved") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

fn inkling2_float_dtype_code(dt: Dtype) -> Result<c_int, MlxError> {
    match dt {
        Dtype::BFloat16 => Ok(0),
        Dtype::Float16 => Ok(1),
        Dtype::Float32 => Ok(2),
        other => Err(MlxError::InvalidArg(format!(
            "inkling2 fused primitive requires BF16/FP16/F32 out_dtype, got {other:?}"
        ))),
    }
}

/// Metal 3.2 Inkling-2 fused Attention-Residuals + unit-RMS + optional RMSNorm & cast.
///
/// Returns `(out, out_f32_if_wanted, out_pn_if_wanted)`:
/// - When `norm_w.is_some()`: `out` is `[Q, B, L, H]` in `out_dtype`, and `out_f32` (if `want_f32`)
///   is `[Q, B, L, H]` FP32.
/// - When `norm_w.is_none()`: `out` is `[B, L, Q, H]` in `out_dtype`.
/// - When `want_pn`: `out_pn` is `[B, L, H]` FP32 unit-RMS of `partial`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_attn_res_fused(
    partial: &MlxArray,
    query: &MlxArray,
    norm_w: Option<&MlxArray>,
    blocks: &[MlxArray],
    scale: f32,
    unit_eps: f32,
    norm_eps: f32,
    out_dtype: Dtype,
    want_f32: bool,
    want_pn: bool,
    skip_partial_norm: bool,
) -> Result<(MlxArray, Option<MlxArray>, Option<MlxArray>), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    if blocks.len() > 6 {
        return Err(MlxError::InvalidArg(format!(
            "inkling2_attn_res_fused supports at most 6 blocks, got {}",
            blocks.len()
        )));
    }
    let dt_code = inkling2_float_dtype_code(out_dtype)?;
    let nw_ref = norm_w.unwrap_or(query);
    let b0 = blocks.first().unwrap_or(query);
    let b1 = blocks.get(1).unwrap_or(query);
    let b2 = blocks.get(2).unwrap_or(query);
    let b3 = blocks.get(3).unwrap_or(query);
    let b4 = blocks.get(4).unwrap_or(query);
    let b5 = blocks.get(5).unwrap_or(query);

    let mut out = MlxArray::new_empty_raw();
    let mut out_f32 = MlxArray::new_empty_raw();
    let mut out_pn = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_attn_res_fused(
            &mut out,
            &mut out_f32,
            &mut out_pn,
            partial.raw(),
            query.raw(),
            nw_ref.raw(),
            b0.raw(),
            b1.raw(),
            b2.raw(),
            b3.raw(),
            b4.raw(),
            b5.raw(),
            blocks.len() as c_int,
            scale,
            unit_eps,
            norm_eps,
            norm_w.is_some(),
            dt_code,
            want_f32,
            want_pn,
            skip_partial_norm,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_attn_res_fused") {
        unsafe {
            mlx_sys::mlx_array_free(out);
            mlx_sys::mlx_array_free(out_f32);
            mlx_sys::mlx_array_free(out_pn);
        }
        return Err(e);
    }
    let a_out = unsafe { MlxArray::from_raw(out) };
    let a_f32 = unsafe { MlxArray::from_raw(out_f32) };
    let a_pn = unsafe { MlxArray::from_raw(out_pn) };
    Ok((
        a_out,
        (norm_w.is_some() && want_f32).then_some(a_f32),
        want_pn.then_some(a_pn),
    ))
}

/// Metal 3.2 Inkling-2 fused 3-pass BF16 loop controller (`loop_down_bf16` +
/// `loop_gates_bf16` + `loop_out` with RMSNorm & optional F32 mirror).
/// Returns `(out [n_streams, B, L, H], Option<out_f32 [n_streams, B, L, H]>)`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_mix(
    mixed: &MlxArray,
    messages: &MlxArray,
    down_t_bf16: &MlxArray,
    gf_t_bf16: &MlxArray,
    norm_w: &MlxArray,
    m0: i32,
    n_streams: i32,
    unit_eps: f32,
    norm_eps: f32,
    out_dtype: Dtype,
    want_f32: bool,
) -> Result<(MlxArray, Option<MlxArray>), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let dt_code = inkling2_float_dtype_code(out_dtype)?;
    let mut out = MlxArray::new_empty_raw();
    let mut out_f32 = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_loop_mix(
            &mut out,
            &mut out_f32,
            mixed.raw(),
            messages.raw(),
            down_t_bf16.raw(),
            gf_t_bf16.raw(),
            norm_w.raw(),
            m0 as c_int,
            n_streams as c_int,
            unit_eps,
            norm_eps,
            dt_code,
            want_f32,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_loop_mix") {
        unsafe {
            mlx_sys::mlx_array_free(out);
            mlx_sys::mlx_array_free(out_f32);
        }
        return Err(e);
    }
    let a_out = unsafe { MlxArray::from_raw(out) };
    let a_f32 = unsafe { MlxArray::from_raw(out_f32) };
    Ok((a_out, want_f32.then_some(a_f32)))
}

/// Metal 3.2 Inkling-2 fused attention output transpose + sigmoid output gate.
pub fn inkling2_output_gate(
    attended: &MlxArray,
    gate: &MlxArray,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let gate_cast;
    let gate_ref = if gate.dtype() == attended.dtype() {
        gate
    } else {
        gate_cast = gate.astype(attended.dtype())?;
        &gate_cast
    };
    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_output_gate(
            &mut out,
            attended.raw(),
            gate_ref.raw(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_output_gate") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 Inkling-2 row-exact FP32 MoE router GEMV (`x[N,H] @ w^T[H,E]`).
pub fn inkling2_router_gemv(x_f32: &MlxArray, w_f32: &MlxArray) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let x_cast;
    let x_ref = if x_f32.dtype() == Dtype::Float32 {
        x_f32
    } else {
        x_cast = x_f32.astype(Dtype::Float32)?;
        &x_cast
    };
    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_router_gemv(
            &mut out,
            x_ref.raw(),
            w_f32.raw(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_router_gemv") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 Inkling-2 fused MoE weighted sum + optional NVFP4 scale + causal
/// short convolution + FP32 residual add. Returns `(out [B,L,C], out_xp [B,L+K-1,C])`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_moe_short_conv(
    z: &MlxArray,
    weights: &MlxArray,
    gscale: Option<&MlxArray>,
    inds: Option<&MlxArray>,
    w: &MlxArray,
    state: &MlxArray,
    residual: &MlxArray,
    b: i32,
    l: i32,
    conv_scale: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let has_gs = gscale.is_some() && inds.is_some();
    let w_cast;
    let w_ref = if w.dtype() == z.dtype() {
        w
    } else {
        w_cast = w.astype(z.dtype())?;
        &w_cast
    };
    let gs_ref = gscale.unwrap_or(state);
    let inds_ref = inds.unwrap_or(state);
    let mut out = MlxArray::new_empty_raw();
    let mut xp = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_moe_short_conv(
            &mut out,
            &mut xp,
            z.raw(),
            weights.raw(),
            gs_ref.raw(),
            inds_ref.raw(),
            w_ref.raw(),
            state.raw(),
            residual.raw(),
            b as c_int,
            l as c_int,
            conv_scale,
            has_gs,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_moe_short_conv") {
        unsafe {
            mlx_sys::mlx_array_free(out);
            mlx_sys::mlx_array_free(xp);
        }
        return Err(e);
    }
    Ok(unsafe { (MlxArray::from_raw(out), MlxArray::from_raw(xp)) })
}

/// Metal 3.2 Inkling-2 expert-grouped NVFP4 (`bits=4`) / MXFP8 (`bits=8`) MoE GEMV +
/// optional fused interleaved SiTU(gcap, ucap), using zero-copy 1-expert views to avoid
/// MLX's 50 MiB command-buffer auto-flush cap.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_fp_experts(
    x: &MlxArray,
    w_view1: &MlxArray,
    scales_view1: &MlxArray,
    gscale: Option<&MlxArray>,
    rhs: &MlxArray,
    num_experts: i32,
    n_out: i32,
    k_in: i32,
    bits: i32,
    lhs_div: i32,
    fused_situ: bool,
    apply_scale_in_out: bool,
    gcap: f32,
    ucap: f32,
) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let gs_ref = gscale.unwrap_or(rhs);
    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_inkling2_fp_experts(
            &mut out,
            x.raw(),
            w_view1.raw(),
            scales_view1.raw(),
            gs_ref.raw(),
            rhs.raw(),
            num_experts as c_int,
            n_out as c_int,
            k_in as c_int,
            bits as c_int,
            lhs_div as c_int,
            fused_situ,
            gscale.is_some(),
            apply_scale_in_out,
            gcap,
            ucap,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_inkling2_fp_experts") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 Gemma 4 fused MoE router Top-K + softmax over kept logits +
/// `per_expert_scale` product (`metal/base/gemma4_qwen35.metal`, bit-identical
/// to `3rd/omlx/omlx/patches/gemma4_moe_decode.py`).
pub fn gemma4_moe_router_topk(
    scores: &MlxArray,
    expert_scale: &MlxArray,
    top_k: usize,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let scale_cast;
    let scale_ref = if expert_scale.dtype() == scores.dtype() {
        expert_scale
    } else {
        scale_cast = expert_scale.astype(scores.dtype())?;
        &scale_cast
    };

    let mut out_inds = MlxArray::new_empty_raw();
    let mut out_weights = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gemma4_moe_router_topk(
            &mut out_inds,
            &mut out_weights,
            scores.raw(),
            scale_ref.raw(),
            top_k as c_int,
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gemma4_moe_router_topk") {
        unsafe {
            mlx_sys::mlx_array_free(out_inds);
            mlx_sys::mlx_array_free(out_weights);
        }
        return Err(e);
    }
    Ok(unsafe { (MlxArray::from_raw(out_inds), MlxArray::from_raw(out_weights)) })
}

/// Metal 3.2 Gemma 4 fused MoE weighted expert combine
/// `(weights[..., None] * routed).sum(-2)` (bit-identical to `gemma4_moe_decode.py`).
pub fn gemma4_moe_combine(routed: &MlxArray, weights: &MlxArray) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let w_cast;
    let w_ref = if weights.dtype() == routed.dtype() {
        weights
    } else {
        w_cast = weights.astype(routed.dtype())?;
        &w_cast
    };

    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gemma4_moe_combine(
            &mut out,
            routed.raw(),
            w_ref.raw(),
            default_gpu_stream(),
        )
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gemma4_moe_combine") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 Gemma 4 fused logit softcap `tanh(x / softcap) * softcap`.
pub fn gemma4_logit_softcap(x: &MlxArray, softcap: f32) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gemma4_logit_softcap(&mut out, x.raw(), softcap, default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gemma4_logit_softcap") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}

/// Metal 3.2 Gemma 4 fused GeGLU `gelu_approx(gate) * up`.
pub fn gemma4_geglu(gate: &MlxArray, up: &MlxArray) -> Result<MlxArray, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let up_cast;
    let up_ref = if up.dtype() == gate.dtype() {
        up
    } else {
        up_cast = up.astype(gate.dtype())?;
        &up_cast
    };

    let mut out = MlxArray::new_empty_raw();
    clear_last_error();
    let rc = unsafe {
        mlx_sys::rumlx_prim_gemma4_geglu(&mut out, gate.raw(), up_ref.raw(), default_gpu_stream())
    };
    if let Err(e) = check_status(rc, "rumlx_prim_gemma4_geglu") {
        unsafe { mlx_sys::mlx_array_free(out) };
        return Err(e);
    }
    Ok(unsafe { MlxArray::from_raw(out) })
}
