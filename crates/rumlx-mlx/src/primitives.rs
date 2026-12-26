//! Safe Rust bindings for custom C++ `RumlxMetalPrimitive` operations backed by:
//! - Embedded offline `rumlx_mlx_base.metallib` (Metal 3.2, M1–M6)
//! - Embedded offline `rumlx_mlx_nax.metallib` (Metal 4.0 plural `execution_simdgroups`, M5/M6)
//! - Runtime-JIT compiled Metal 4.0 NAX singular `execution_simdgroup` shaders
//!   (`nax_skinny_qmm`, `m5_gather_qmm_nax`, `oq_a8_nax`), strictly gated by
//!   [`has_nax_jit_consecutive`].

use std::os::raw::c_int;

use crate::array::{Dtype, MlxArray, default_gpu_stream};
use crate::error::{MlxError, check_status, clear_last_error};
use crate::metallib::{ensure_all_metallibs_loaded, has_nax_jit_consecutive};
use crate::runtime::has_metal4_nax;

/// RAII const-generic multi-output FFI invocation helper: ensures metallibs are loaded,
/// allocates `N` empty raw `mlx_array` handles, clears thread-local error state, invokes `f`,
/// and frees all `N` handles automatically on error.
#[inline]
fn invoke_prim<const N: usize>(
    name: &'static str,
    f: impl FnOnce(&mut [mlx_sys::mlx_array; N], mlx_sys::mlx_stream) -> c_int,
) -> Result<[MlxArray; N], MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut outs: [mlx_sys::mlx_array; N] = std::array::from_fn(|_| MlxArray::new_empty_raw());
    clear_last_error();
    let rc = f(&mut outs, default_gpu_stream());
    if let Err(e) = check_status(rc, name) {
        for raw in outs {
            unsafe { mlx_sys::mlx_array_free(raw) };
        }
        return Err(e);
    }
    Ok(outs.map(|raw| unsafe { MlxArray::from_raw(raw) }))
}

/// RAII variable-arity FFI invocation helper: ensures metallibs are loaded,
/// allocates `count` empty raw `mlx_array` handles, clears thread-local error state,
/// invokes `f`, and frees all handles automatically on error.
#[inline]
fn invoke_prim_vec(
    name: &'static str,
    count: usize,
    f: impl FnOnce(&mut [mlx_sys::mlx_array], mlx_sys::mlx_stream) -> c_int,
) -> Result<Vec<MlxArray>, MlxError> {
    let _ = ensure_all_metallibs_loaded()?;
    let mut outs: Vec<mlx_sys::mlx_array> =
        (0..count).map(|_| MlxArray::new_empty_raw()).collect();
    clear_last_error();
    let rc = f(&mut outs, default_gpu_stream());
    if let Err(e) = check_status(rc, name) {
        for raw in outs {
            unsafe { mlx_sys::mlx_array_free(raw) };
        }
        return Err(e);
    }
    Ok(outs
        .into_iter()
        .map(|raw| unsafe { MlxArray::from_raw(raw) })
        .collect())
}

/// RAII single-output FFI invocation helper backed by [`invoke_prim`].
#[inline]
fn invoke_prim1(
    name: &'static str,
    f: impl FnOnce(&mut mlx_sys::mlx_array, mlx_sys::mlx_stream) -> c_int,
) -> Result<MlxArray, MlxError> {
    let [out] = invoke_prim::<1>(name, |outs, s| f(&mut outs[0], s))?;
    Ok(out)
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

    invoke_prim1("rumlx_prim_smoke_add", |res, s| unsafe {
        mlx_sys::rumlx_prim_smoke_add(res, a.raw(), b.raw(), use_nax, s)
    })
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
    invoke_prim1("rumlx_prim_verify_msg", |res, s| unsafe {
        mlx_sys::rumlx_prim_verify_msg(
            res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            group_size as c_int,
            bits as c_int,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_verify_sg8", |res, s| unsafe {
        mlx_sys::rumlx_prim_verify_sg8(
            res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            group_size as c_int,
            bits as c_int,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_verify_swiglu_sg8", |res, s| unsafe {
        mlx_sys::rumlx_prim_verify_swiglu_sg8(
            res,
            x.raw(),
            wg.raw(),
            sg.raw(),
            bg.raw(),
            wu.raw(),
            su.raw(),
            bu.raw(),
            group_size as c_int,
            bits as c_int,
            s,
        )
    })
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
    let ws: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.0.raw()).collect();
    let ss: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.1.raw()).collect();
    let bs: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.2.raw()).collect();
    let bits: Vec<c_int> = projections.iter().map(|p| p.3 as c_int).collect();

    invoke_prim_vec("rumlx_prim_verify_group_sg8", count, |raw_outs, s| unsafe {
        mlx_sys::rumlx_prim_verify_group_sg8(
            raw_outs.as_mut_ptr(),
            count as c_int,
            x.raw(),
            ws.as_ptr(),
            ss.as_ptr(),
            bs.as_ptr(),
            bits.as_ptr(),
            group_size as c_int,
            s,
        )
    })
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
    let ws: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.0.raw()).collect();
    let ss: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.1.raw()).collect();
    let bs: Vec<mlx_sys::mlx_array> = projections.iter().map(|p| p.2.raw()).collect();

    invoke_prim_vec("rumlx_prim_row_exact_qmv", count, |raw_outs, s| unsafe {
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
            s,
        )
    })
}

/// Metal 3.2 Stage-A INT8 activation quantizer for `oq_a8_nax`.
pub fn oq_a8_quantize(
    x: &MlxArray,
    act_mode: i32,
    v8_permute: bool,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let [qa, sa, ra] = invoke_prim::<3>("rumlx_prim_oq_a8_quantize", |outs, s| unsafe {
        mlx_sys::rumlx_prim_oq_a8_quantize(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
            x.raw(),
            act_mode as c_int,
            v8_permute,
            s,
        )
    })?;
    Ok((qa, sa, ra))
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
    invoke_prim1("rumlx_prim_nax_skinny_qmm", |res, s| unsafe {
        mlx_sys::rumlx_prim_nax_skinny_qmm(
            res,
            x.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            group_size as c_int,
            bits as c_int,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_oq_a8_nax_qmm", |res, s| unsafe {
        mlx_sys::rumlx_prim_oq_a8_nax_qmm(
            res,
            qa.raw(),
            sa.raw(),
            ra.raw(),
            w.raw(),
            scales.raw(),
            biases.raw(),
            bits as c_int,
            act_mode as c_int,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_m5_gather_qmm_nax", |res, s| unsafe {
        mlx_sys::rumlx_prim_m5_gather_qmm_nax(
            res,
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
            s,
        )
    })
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
    let deferred = (flags & GDN_FUSED_FLAG_DEFERRED) != 0;
    let [gated_out, state_out, conv_state_out, step_k, step_v, step_decay, step_beta] =
        invoke_prim::<7>("rumlx_prim_gdn_step_fused", |outs, s| unsafe {
            mlx_sys::rumlx_prim_gdn_step_fused(
                &mut outs[0],
                &mut outs[1],
                &mut outs[2],
                &mut outs[3],
                &mut outs[4],
                &mut outs[5],
                &mut outs[6],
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
                s,
            )
        })?;

    Ok(GdnStepFusedOutputs {
        gated_out,
        state_out,
        conv_state_out,
        step_k: deferred.then_some(step_k),
        step_v: deferred.then_some(step_v),
        step_decay: deferred.then_some(step_decay),
        step_beta: deferred.then_some(step_beta),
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
    let has_gate = (flags & QSA_PREP_FLAG_HAS_GATE) != 0;
    let [q, k, gate] = invoke_prim::<3>("rumlx_prim_qsa_prep_qk_mrope", |outs, s| unsafe {
        mlx_sys::rumlx_prim_qsa_prep_qk_mrope(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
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
            s,
        )
    })?;
    Ok((q, k, has_gate.then_some(gate)))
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
    invoke_prim1("rumlx_prim_qsa_verify_sdpa", |res, s| unsafe {
        mlx_sys::rumlx_prim_qsa_verify_sdpa(
            res,
            queries.raw(),
            keys.raw(),
            values.raw(),
            ancestors.raw(),
            kv_len as c_int,
            scale,
            use_ancestors_mask,
            s,
        )
    })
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

    let w_raws: Vec<mlx_sys::mlx_array> = shard_weights.iter().map(|a| a.raw()).collect();
    let sc_raws: Vec<mlx_sys::mlx_array> = shard_scales
        .map(|s| s.iter().map(|a| a.raw()).collect())
        .unwrap_or_default();
    let bi_raws: Vec<mlx_sys::mlx_array> = shard_biases
        .map(|b| b.iter().map(|a| a.raw()).collect())
        .unwrap_or_default();

    let [embeds, rows, next] =
        invoke_prim::<3>("rumlx_prim_ple_hash_gather_16head", |outs, s| unsafe {
            mlx_sys::rumlx_prim_ple_hash_gather_16head(
                &mut outs[0],
                &mut outs[1],
                &mut outs[2],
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
                s,
            )
        })?;
    Ok((embeds, rows, next))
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
    let [tokens, logq, conf] = invoke_prim::<3>("rumlx_prim_dflash2_select", |outs, s| unsafe {
        mlx_sys::rumlx_prim_dflash2_select(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
            cand.raw(),
            unary.raw(),
            proj.raw(),
            anchors.raw(),
            pcb.raw(),
            scb.raw(),
            row_params.raw(),
            uniforms.raw(),
            s,
        )
    })?;
    Ok((tokens, logq, conf))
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
    invoke_prim1("rumlx_prim_dflash_block_attention", |res, s| unsafe {
        mlx_sys::rumlx_prim_dflash_block_attention(
            res,
            q.raw(),
            ring_k.raw(),
            ring_v.raw(),
            block_k.raw(),
            block_v.raw(),
            mask.raw(),
            scale,
            s,
        )
    })
}

/// Metal 3.2 exact Top-K (`1 <= k <= min(64, V)`) over the last axis of
/// BF16/FP16/F32 tensors (`rumlx_mlx_base.metallib`), replacing slow
/// `ops::argpartition_axis` for `CoarseDraftHead` (248K top-64) and
/// `CandidateSelector` (148K/248K top-16/32).
///
/// Returns sorted descending `(indices [..., k] Int32, values [..., k] Float32)`.
pub fn topk_indices_prim(x: &MlxArray, k: i32) -> Result<(MlxArray, MlxArray), MlxError> {
    let [indices, values] = invoke_prim::<2>("rumlx_prim_topk_indices", |outs, s| unsafe {
        mlx_sys::rumlx_prim_topk_indices(&mut outs[0], &mut outs[1], x.raw(), k as c_int, s)
    })?;
    Ok((indices, values))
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
    let [p0, p1, meta] = invoke_prim::<3>("rumlx_prim_gguf_repack", |outs, s| unsafe {
        mlx_sys::rumlx_prim_gguf_repack(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
            src.raw(),
            rows,
            input_size,
            fmt,
            s,
        )
    })?;
    Ok((p0, has_plane1.then_some(p1), meta))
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
    invoke_prim1("rumlx_prim_gguf_linear", |res, s| unsafe {
        mlx_sys::rumlx_prim_gguf_linear(
            res,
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
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_moe_gguf", |res, s| unsafe {
        mlx_sys::rumlx_prim_moe_gguf(
            res,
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
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_gguf_embed_gather", |res, s| unsafe {
        mlx_sys::rumlx_prim_gguf_embed_gather(
            res,
            tokens.raw(),
            raw_rows.raw(),
            ggml_type,
            vocab_size,
            embed_dim,
            row_bytes,
            out_dtype as c_int,
            s,
        )
    })
}

/// Metal 3.2 exact 4.5 bpw NVFP4 KV cache quantize/write primitive (`gqa_ratio` in `{8, 12}`):
/// returns `(k_codes, k_scales, v_codes, v_scales)` all `UInt8`.
pub fn nvfp4_kv_write_prim(
    k_in: &MlxArray,
    v_in: &MlxArray,
    gqa_ratio: i32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
    let [kc, ks, vc, vs] = invoke_prim::<4>("rumlx_prim_nvfp4_kv_write", |outs, s| unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_write(
            &mut outs[0],
            &mut outs[1],
            &mut outs[2],
            &mut outs[3],
            k_in.raw(),
            v_in.raw(),
            gqa_ratio as c_int,
            s,
        )
    })?;
    Ok((kc, ks, vc, vs))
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
    invoke_prim1("rumlx_prim_nvfp4_kv_attend", |res, s| unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_attend(
            res,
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
            s,
        )
    })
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
    let [out_kc, out_ks, out_vc, out_vs] =
        invoke_prim::<4>("rumlx_prim_nvfp4_kv_commit", |outs, s| unsafe {
            mlx_sys::rumlx_prim_nvfp4_kv_commit(
                &mut outs[0],
                &mut outs[1],
                &mut outs[2],
                &mut outs[3],
                k_codes.raw(),
                k_scales.raw(),
                v_codes.raw(),
                v_scales.raw(),
                accepted_rows.raw(),
                base_offset as c_int,
                gqa_ratio as c_int,
                s,
            )
        })?;
    Ok((out_kc, out_ks, out_vc, out_vs))
}

/// Metal 3.2 exact 4.5 bpw NVFP4 KV dequantize helper (`0 = BF16`, `1 = FP16`, `2 = F32`).
pub fn nvfp4_kv_dequant_prim(
    codes: &MlxArray,
    scales: &MlxArray,
    out_dtype: i32,
) -> Result<MlxArray, MlxError> {
    invoke_prim1("rumlx_prim_nvfp4_kv_dequant", |res, s| unsafe {
        mlx_sys::rumlx_prim_nvfp4_kv_dequant(
            res,
            codes.raw(),
            scales.raw(),
            out_dtype as c_int,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_oqh_qmv", |res, s| unsafe {
        mlx_sys::rumlx_prim_oqh_qmv(
            res,
            x.raw(),
            w.raw(),
            rscale.raw(),
            wb.raw(),
            rsb.raw(),
            bits as c_int,
            has_pair,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_oqh_gather_qmv", |res, s| unsafe {
        mlx_sys::rumlx_prim_oqh_gather_qmv(
            res,
            x.raw(),
            w.raw(),
            rscale.raw(),
            indices.raw(),
            wb.raw(),
            rsb.raw(),
            bits as c_int,
            has_pair,
            s,
        )
    })
}

/// Metal 3.2 oQh v1 row RMSNorm + 256-wide block FWHT (`D % 256 == 0 && D <= 8192`).
/// Returns `(rotated, plain)`.
pub fn oqh_rmsnorm_had_prim(
    x: &MlxArray,
    weight: &MlxArray,
    signs: &MlxArray,
    eps: f32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let [out_rot, out_plain] = invoke_prim::<2>("rumlx_prim_oqh_rmsnorm_had", |outs, s| unsafe {
        mlx_sys::rumlx_prim_oqh_rmsnorm_had(
            &mut outs[0],
            &mut outs[1],
            x.raw(),
            weight.raw(),
            signs.raw(),
            eps,
            s,
        )
    })?;
    Ok((out_rot, out_plain))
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
    invoke_prim1("rumlx_prim_oqh_act_had", |res, s| unsafe {
        mlx_sys::rumlx_prim_oqh_act_had(
            res,
            a.raw(),
            b_ref.raw(),
            signs.raw(),
            block as c_int,
            mode as c_int,
            split,
            limit,
            s,
        )
    })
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
    let [out_rot, out_plain] = invoke_prim::<2>("rumlx_prim_oqh_gnorm_had", |outs, s| unsafe {
        mlx_sys::rumlx_prim_oqh_gnorm_had(
            &mut outs[0],
            &mut outs[1],
            x.raw(),
            z.raw(),
            weight.raw(),
            signs.raw(),
            eps,
            block as c_int,
            gate_act as c_int,
            s,
        )
    })?;
    Ok((out_rot, out_plain))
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
    invoke_prim1("rumlx_prim_trellis_dense_gemv", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_dense_gemv(
            res,
            words.raw(),
            x.raw(),
            isign.raw(),
            osign.raw(),
            rs.raw(),
            code_id as c_int,
            n_out as c_int,
            k_in as c_int,
            rot_in as c_int,
            s,
        )
    })
}

/// Metal 3.2 FITQ 16x16 Trellis prefill input rotation (`x [M, K] bf16 -> (xr [pad_m, K] fp16, xsum [pad_m, K/XG] f32)`).
pub fn trellis_rotate_prim(
    x: &MlxArray,
    isign: &MlxArray,
    rot_in: i32,
    pad_m: i32,
) -> Result<(MlxArray, MlxArray), MlxError> {
    let [out_xr, out_xsum] = invoke_prim::<2>("rumlx_prim_trellis_rotate", |outs, s| unsafe {
        mlx_sys::rumlx_prim_trellis_rotate(
            &mut outs[0],
            &mut outs[1],
            x.raw(),
            isign.raw(),
            rot_in as c_int,
            pad_m as c_int,
            s,
        )
    })?;
    Ok((out_xr, out_xsum))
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
    invoke_prim1("rumlx_prim_trellis_dense_gemm", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_dense_gemm(
            res,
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
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_trellis_dequant", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_dequant(
            res,
            words.raw(),
            rs.raw(),
            isign.raw(),
            osign.raw(),
            code_id as c_int,
            n_out as c_int,
            k_in as c_int,
            rot_in as c_int,
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_trellis_moe_decode_gu", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_moe_decode_gu(
            res,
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
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_trellis_moe_decode_dn", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_moe_decode_dn(
            res,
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
            s,
        )
    })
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
    let [out_tiles, out_inv] = invoke_prim::<2>("rumlx_prim_trellis_moe_plan", |outs, s| unsafe {
        mlx_sys::rumlx_prim_trellis_moe_plan(
            &mut outs[0],
            &mut outs[1],
            order.raw(),
            flat.raw(),
            num_experts as c_int,
            bm as c_int,
            p_rows as c_int,
            tmax as c_int,
            s,
        )
    })?;
    Ok((out_tiles, out_inv))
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
    let [out_hr, out_hs] =
        invoke_prim::<2>("rumlx_prim_trellis_moe_act_rotate", |outs, s| unsafe {
            mlx_sys::rumlx_prim_trellis_moe_act_rotate(
                &mut outs[0],
                &mut outs[1],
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
                s,
            )
        })?;
    Ok((out_hr, out_hs))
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
    invoke_prim1("rumlx_prim_trellis_moe_gemm", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_moe_gemm(
            res,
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
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_trellis_moe_combine", |res, s| unsafe {
        mlx_sys::rumlx_prim_trellis_moe_combine(
            res,
            res_ref.raw(),
            contrib.raw(),
            inv.raw(),
            m_rows as c_int,
            hidden as c_int,
            topk1 as c_int,
            residual.is_some(),
            out_dtype as c_int,
            s,
        )
    })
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

    let [out, xp] = invoke_prim::<2>("rumlx_prim_inkling2_short_conv", |outs, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_short_conv(
            &mut outs[0],
            &mut outs[1],
            x_ref.raw(),
            w.raw(),
            st_ref.raw(),
            res_ref.raw(),
            scale,
            residual.is_some(),
            out_f32,
            s,
        )
    })?;
    Ok((out, xp))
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

    let [out, xp] = invoke_prim::<2>("rumlx_prim_inkling2_dynamic_conv", |outs, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_dynamic_conv(
            &mut outs[0],
            &mut outs[1],
            x.raw(),
            dyn_ref.raw(),
            sw_ref.raw(),
            st_ref.raw(),
            heads as c_int,
            scale,
            out_f32,
            s,
        )
    })?;
    Ok((out, xp))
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

    let [out_q, out_k, out_v, out_r] =
        invoke_prim::<4>("rumlx_prim_inkling2_qkv_post", |outs, s| unsafe {
            mlx_sys::rumlx_prim_inkling2_qkv_post(
                &mut outs[0],
                &mut outs[1],
                &mut outs[2],
                &mut outs[3],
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
                s,
            )
        })?;
    Ok((out_q, out_k, out_v, out_r))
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

    invoke_prim1("rumlx_prim_inkling2_banded_sink_attn", |res, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_banded_sink_attn(
            res,
            q.raw(),
            k_ref.raw(),
            v_ref.raw(),
            rel_ref.raw(),
            sink_ref.raw(),
            scale,
            window as c_int,
            s,
        )
    })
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

    let [out_inds, out_weights] =
        invoke_prim::<2>("rumlx_prim_inkling2_route_topk", |outs, s| unsafe {
            mlx_sys::rumlx_prim_inkling2_route_topk(
                &mut outs[0],
                &mut outs[1],
                log_ref.raw(),
                bias_ref.raw(),
                top_k as c_int,
                route_scale,
                s,
            )
        })?;
    Ok((out_inds, out_weights))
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

    invoke_prim1("rumlx_prim_inkling2_situ_interleaved", |res, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_situ_interleaved(
            res,
            w13_out.raw(),
            gs_ref.raw(),
            inds_ref.raw(),
            gcap,
            ucap,
            has_gs,
            is_interleaved,
            s,
        )
    })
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

    let [a_out, a_f32, a_pn] =
        invoke_prim::<3>("rumlx_prim_inkling2_attn_res_fused", |outs, s| unsafe {
            mlx_sys::rumlx_prim_inkling2_attn_res_fused(
                &mut outs[0],
                &mut outs[1],
                &mut outs[2],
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
                s,
            )
        })?;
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
    let [a_out, a_f32] = invoke_prim::<2>("rumlx_prim_inkling2_loop_mix", |outs, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_loop_mix(
            &mut outs[0],
            &mut outs[1],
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
            s,
        )
    })?;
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
    invoke_prim1("rumlx_prim_inkling2_output_gate", |res, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_output_gate(
            res,
            attended.raw(),
            gate_ref.raw(),
            s,
        )
    })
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
    invoke_prim1("rumlx_prim_inkling2_router_gemv", |res, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_router_gemv(
            res,
            x_ref.raw(),
            w_f32.raw(),
            s,
        )
    })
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
    let [out, xp] = invoke_prim::<2>("rumlx_prim_inkling2_moe_short_conv", |outs, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_moe_short_conv(
            &mut outs[0],
            &mut outs[1],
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
            s,
        )
    })?;
    Ok((out, xp))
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
    invoke_prim1("rumlx_prim_inkling2_fp_experts", |res, s| unsafe {
        mlx_sys::rumlx_prim_inkling2_fp_experts(
            res,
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
            s,
        )
    })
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

    let [out_inds, out_weights] =
        invoke_prim::<2>("rumlx_prim_gemma4_moe_router_topk", |outs, s| unsafe {
            mlx_sys::rumlx_prim_gemma4_moe_router_topk(
                &mut outs[0],
                &mut outs[1],
                scores.raw(),
                scale_ref.raw(),
                top_k as c_int,
                s,
            )
        })?;
    Ok((out_inds, out_weights))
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

    invoke_prim1("rumlx_prim_gemma4_moe_combine", |res, s| unsafe {
        mlx_sys::rumlx_prim_gemma4_moe_combine(
            res,
            routed.raw(),
            w_ref.raw(),
            s,
        )
    })
}

/// Metal 3.2 Gemma 4 fused logit softcap `tanh(x / softcap) * softcap`.
pub fn gemma4_logit_softcap(x: &MlxArray, softcap: f32) -> Result<MlxArray, MlxError> {
    invoke_prim1("rumlx_prim_gemma4_logit_softcap", |res, s| unsafe {
        mlx_sys::rumlx_prim_gemma4_logit_softcap(res, x.raw(), softcap, s)
    })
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

    invoke_prim1("rumlx_prim_gemma4_geglu", |res, s| unsafe {
        mlx_sys::rumlx_prim_gemma4_geglu(res, gate.raw(), up_ref.raw(), s)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::eval;
    use crate::metallib::init_embedded_mlx_runtime;

    #[test]
    fn test_primitive_boundary_guards() {
        init_embedded_mlx_runtime(None, None).expect("init embedded MLX runtime");

        // 1. Non-whitelisted Q4_K (fmt=2) must be rejected by C++ INT8 Prefill (mode=3)
        let x4 = MlxArray::zeros(&[4, 256], Dtype::BFloat16).unwrap();
        let p0 = MlxArray::zeros(&[1, 8, 64, 16], Dtype::UInt8).unwrap();
        let meta = MlxArray::zeros(&[1, 1, 64, 16], Dtype::UInt8).unwrap();
        assert!(
            gguf_linear_prim(&x4, &p0, None, &meta, None, 64, 256, 2, 3).is_err(),
            "non-whitelisted Q4_K must be rejected by C++ INT8 Prefill guard"
        );

        // 2. NVFP4 KV attend / commit guards & OOB row zero-fill
        let q = MlxArray::zeros(&[1, 8, 3, 128], Dtype::BFloat16).unwrap();
        let k = MlxArray::ones(&[1, 1, 8, 128], Dtype::BFloat16).unwrap();
        let v = MlxArray::ones(&[1, 1, 8, 128], Dtype::BFloat16).unwrap();
        let (kc, ks, vc, vs) = nvfp4_kv_write_prim(&k, &v, 8).unwrap();
        eval(&[&kc, &ks, &vc, &vs]).unwrap();

        let bad_tidx = MlxArray::zeros(&[1, 3, 3], Dtype::Float32).unwrap();
        assert!(
            nvfp4_kv_attend_prim(
                &q, &kc, &ks, &vc, &vs, Some(&bad_tidx), None, None, 8, 8, 0.088, false
            )
            .is_err(),
            "non-int32 token_indices must be rejected"
        );
        let bad_anc = MlxArray::zeros(&[1], Dtype::UInt32).unwrap();
        assert!(
            nvfp4_kv_attend_prim(
                &q, &kc, &ks, &vc, &vs, None, None, Some(&bad_anc), 8, 8, 0.088, true
            )
            .is_err(),
            "undersized ancestors_mask (< S) must be rejected"
        );
        let bad_acc_dt = MlxArray::zeros(&[2], Dtype::Float32).unwrap();
        assert!(
            nvfp4_kv_commit_prim(&kc, &ks, &vc, &vs, &bad_acc_dt, 2, 8).is_err(),
            "non-int32 accepted_rows must be rejected"
        );
        let overflow_acc = MlxArray::from_slice_i32(&[0, 1, 2, 3], &[4]).unwrap();
        assert!(
            nvfp4_kv_commit_prim(&kc, &ks, &vc, &vs, &overflow_acc, 6, 8).is_err(),
            "base_offset + n_accepted > T_cap must be rejected"
        );
        let oob_acc = MlxArray::from_slice_i32(&[-10, 999], &[2]).unwrap();
        let (okc, oks, ovc, ovs) = nvfp4_kv_commit_prim(&kc, &ks, &vc, &vs, &oob_acc, 4, 8).unwrap();
        eval(&[&okc, &oks, &ovc, &ovs]).unwrap();
        let kc_bytes = okc.to_vec_u8().unwrap();
        assert!(kc_bytes[4 * 64..6 * 64].iter().all(|&b| b == 0));

        // 3. GdnStepFused guards: Dk > 128, Dk % 32 != 0, Hk == 0, Hv % Hk != 0
        let dummy_f32 = MlxArray::zeros(&[1, 1], Dtype::Float32).unwrap();
        let dummy_i32 = MlxArray::zeros(&[1], Dtype::Int32).unwrap();
        let dummy_u32 = MlxArray::zeros(&[1], Dtype::UInt32).unwrap();
        let qkv_big = MlxArray::zeros(&[1, 2, 1024], Dtype::BFloat16).unwrap();
        for (hk, hv, dk, dv, label) in [
            (1, 2, 160, 64, "Dk > 128"),
            (1, 2, 48, 64, "Dk % 32 != 0"),
            (0, 2, 64, 64, "Hk == 0"),
            (3, 4, 64, 64, "Hv % Hk != 0"),
        ] {
            assert!(
                gdn_step_fused_prim(
                    &qkv_big, &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32,
                    &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32, &dummy_i32, &dummy_u32,
                    &dummy_f32, &dummy_f32, &dummy_f32, &dummy_f32, hk, hv, dk, dv, 0, 1e-6, 0,
                )
                .is_err(),
                "gdn_step_fused_prim must reject {label}"
            );
        }

        // 4. QsaPrepQkMrope guards: D > 512, Hkv == 0
        let qp = MlxArray::zeros(&[1, 2, 576], Dtype::BFloat16).unwrap();
        let kp = MlxArray::zeros(&[1, 2, 576], Dtype::BFloat16).unwrap();
        let nw = MlxArray::ones(&[576], Dtype::Float32).unwrap();
        let pos = MlxArray::zeros(&[1, 2], Dtype::Int32).unwrap();
        let f1 = MlxArray::zeros(&[1], Dtype::Float32).unwrap();
        assert!(
            qsa_prep_qk_mrope_prim(
                &qp, &kp, &nw, &nw, &pos, &f1, &f1, &f1, 1, 1, 576, 64, 1e-6, 0
            )
            .is_err(),
            "qsa_prep_qk_mrope_prim must reject D > 512"
        );
        assert!(
            qsa_prep_qk_mrope_prim(
                &qp, &kp, &nw, &nw, &pos, &f1, &f1, &f1, 1, 0, 64, 64, 1e-6, 0
            )
            .is_err(),
            "qsa_prep_qk_mrope_prim must reject Hkv == 0"
        );

        // 5. QsaVerifySdpa guards + negative stride rejection
        let anc = MlxArray::zeros(&[2], Dtype::UInt32).unwrap();
        for (hq, hkv, d, k_len, kv_len, label) in [
            (4, 2, 16, 8, 8, "D < 32"),
            (4, 2, 288, 8, 8, "D > 256"),
            (4, 2, 48, 8, 8, "D % 32 != 0"),
            (5, 2, 64, 8, 8, "Hq % Hkv != 0"),
            (4, 2, 64, 8, 9, "kv_len > k.shape(2)"),
        ] {
            let q = MlxArray::zeros(&[1, hq, 2, d], Dtype::BFloat16).unwrap();
            let k = MlxArray::zeros(&[1, hkv, k_len, d], Dtype::BFloat16).unwrap();
            let v = MlxArray::zeros(&[1, hkv, k_len, d], Dtype::BFloat16).unwrap();
            assert!(
                qsa_verify_sdpa_prim(&q, &k, &v, &anc, kv_len, 0.125, false).is_err(),
                "qsa_verify_sdpa_prim must reject {label}"
            );
        }
        let q = MlxArray::zeros(&[1, 4, 2, 64], Dtype::BFloat16).unwrap();
        let k_base = MlxArray::zeros(&[1, 2, 8, 64], Dtype::BFloat16).unwrap();
        let v_base = MlxArray::zeros(&[1, 2, 8, 64], Dtype::BFloat16).unwrap();
        eval(&[&q, &k_base, &v_base, &anc]).unwrap();
        let k_neg = k_base
            .slice(&[0, 0, 7, 0], &[1, 2, -9, 64], &[1, 1, -1, 1])
            .unwrap();
        eval(&[&k_neg]).unwrap();
        let neg_res = qsa_verify_sdpa_prim(&q, &k_neg, &v_base, &anc, 8, 0.125, false);
        let neg_failed = match neg_res {
            Err(_) => true,
            Ok(out) => eval(&[&out]).is_err(),
        };
        assert!(neg_failed, "qsa_verify_sdpa_prim must reject negative strides on k");
    }
}
