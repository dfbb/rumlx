use rumlx_core::TraceRegistry;

use crate::array::{Dtype, MlxArray, eval};
use crate::error::MlxError;
use crate::gguf::{GgufExperts, GgufOneExpertViews, GgufQuantFormat};
use crate::kernels::elementwise::fused_swiglu;
use crate::kernels::gguf::moe_gguf_switch_apply;
use crate::kernels::moe::{
    MoeQuantBankView, MoeSharedExpertBundle, make_one_expert_view, moe_routed_decode_verify,
    moe_routed_decode_verify_inline_router, moe_weighted_sum_tiled, router_gemv, router_gemv_topk,
    router_softmax_topk,
};
use crate::kernels::verify_qmm::{
    QmmDispatchMode, current_qmm_dispatch_mode, m5_gather_qmm_nax_dispatch,
};
use crate::metallib::has_nax_jit_consecutive;
use crate::nn::linear::{Linear, MaybeQuantizedLinear};
use crate::ops;
use crate::quant::QuantMode;

/// Token * top_k threshold above which tokens are sorted by expert ID for
/// coalesced Metal memory access in `gather_mm` / `gather_qmm`.
const SORT_THRESHOLD: i32 = 64;

/// Standard SwiGLU MLP used for always-active shared experts.
#[derive(Debug, Clone)]
pub struct SharedMlp {
    pub gate_proj: MaybeQuantizedLinear,
    pub up_proj: MaybeQuantizedLinear,
    pub down_proj: MaybeQuantizedLinear,
}

impl SharedMlp {
    pub fn new(hidden_size: i32, intermediate_size: i32) -> Result<Self, MlxError> {
        Ok(Self {
            gate_proj: MaybeQuantizedLinear::Dense(Linear::new(
                hidden_size,
                intermediate_size,
                false,
            )?),
            up_proj: MaybeQuantizedLinear::Dense(Linear::new(
                hidden_size,
                intermediate_size,
                false,
            )?),
            down_proj: MaybeQuantizedLinear::Dense(Linear::new(
                intermediate_size,
                hidden_size,
                false,
            )?),
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        let hidden =
            MaybeQuantizedLinear::swiglu_mlp_forward(&self.gate_proj, &self.up_proj, x)?;
        self.down_proj.forward(&hidden)
    }
}

/// Cached verified 1-expert views (`arr[0:1]` aliasing `arr` at offset 0) to
/// avoid MLX's 50MB Command Buffer auto-flush cap on 256-expert banks.
#[derive(Debug, Clone)]
pub struct OneExpertQuantViews {
    pub weight_view1: MlxArray,
    pub scales_view1: MlxArray,
    pub biases_view1: Option<MlxArray>,
}

/// GGUF `MDGG0001` 3D MoE expert stack strongly owning [`GgufExperts`] and its
/// zero-copy 1-expert views (`one_expert_views`) for flush-free `moe_gguf_nax`
/// and `moe_gguf_base` dispatch.
#[derive(Debug, Clone)]
pub struct GgufSwitchLinear {
    pub experts: GgufExperts,
}

impl GgufSwitchLinear {
    pub fn from_experts(experts: GgufExperts) -> Self {
        Self { experts }
    }

    pub fn experts(&self) -> &GgufExperts {
        &self.experts
    }

    pub fn one_expert_views(&self) -> &GgufOneExpertViews {
        &self.experts.one_expert_views
    }

    pub fn num_experts(&self) -> usize {
        self.experts.num_experts
    }

    pub fn in_features(&self) -> usize {
        self.experts.in_features
    }

    pub fn out_features(&self) -> usize {
        self.experts.out_features
    }

    pub fn fmt(&self) -> GgufQuantFormat {
        self.experts.fmt
    }

    pub fn apply(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        moe_gguf_switch_apply(&self.experts, x, indices, sorted_indices)
    }
}

/// Stacked per-expert linear projection supporting dense (`gather_mm`),
/// MLX-quantized (`gather_qmm`), GGUF `MDGG0001` (`moe_gguf_nax`/`moe_gguf_base`),
/// load-time fused `gate_up_proj`, and verified 1-expert view binding.
#[derive(Debug, Clone)]
pub enum SwitchLinear {
    /// Pre-transposed `[num_experts, in_dims, out_dims]` dense weight for `gather_mm`.
    Dense { weight_t: MlxArray },
    /// Quantized `[num_experts, out_dims, packed_in_dims]` weight for `gather_qmm`.
    Quantized {
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        /// Optional per-expert float32 `[num_experts]` scale for [`QuantMode::Nvfp4`].
        /// Forwarded directly to native `mlx::core::gather_qmm` without double scaling.
        global_scale: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    },
    /// Quantized expert bank with precomputed 1-expert views (used for `down_proj`
    /// and fused `gate_up_proj` after [`SwitchGlu::fuse_gate_up`]).
    QuantizedWithViews {
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        global_scale: Option<MlxArray>,
        views: OneExpertQuantViews,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
        is_gate_up: bool,
    },
    /// GGUF `MDGG0001` expert bank with zero-copy 1-expert views (`moe_gguf_nax`/`moe_gguf_base`).
    Gguf(GgufSwitchLinear),
    /// Fused dense `[num_experts, in_dims, 2 * intermediate]` `gate_up` weight.
    FusedDenseGateUp { weight_t: MlxArray },
    /// Placeholder placed in `SwitchGlu::up_proj` after [`SwitchGlu::fuse_gate_up`]
    /// folds `up_proj` into `gate_proj`.
    FusedIntoGate,
}

impl SwitchLinear {
    pub fn new_dense(num_experts: i32, in_dims: i32, out_dims: i32) -> Result<Self, MlxError> {
        let scale = (1.0 / (in_dims.max(1) as f32)).sqrt();
        let w = ops::random_normal(
            &[num_experts, out_dims, in_dims],
            Dtype::Float32,
            0.0,
            scale,
            None,
        )?;
        Self::from_dense_weight(w)
    }

    /// Wraps a stacked `[num_experts, out_dims, in_dims]` dense expert weight tensor.
    pub fn from_dense_weight(weight: MlxArray) -> Result<Self, MlxError> {
        let weight_t = weight.swapaxes(-1, -2)?;
        Ok(Self::Dense { weight_t })
    }

    /// Wraps a [`GgufExperts`] `MDGG0001` expert bank with precomputed 1-expert views.
    pub fn from_gguf_experts(experts: GgufExperts) -> Self {
        Self::Gguf(GgufSwitchLinear::from_experts(experts))
    }

    pub fn from_quantized(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        Self::from_quantized_with_global_scale(weight, scales, biases, None, group_size, bits, mode)
    }

    pub fn from_quantized_with_global_scale(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        global_scale: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        let global_scale = if mode == QuantMode::Nvfp4 {
            global_scale
        } else {
            None
        };
        Self::Quantized {
            weight,
            scales,
            biases,
            global_scale,
            group_size,
            bits,
            mode,
        }
    }

    /// Evaluates the stacked quantized tensors and attaches verified 1-expert
    /// views (`weight[0:1]`, `scales[0:1]`, `biases[0:1]`) for zero-flush Metal binding.
    pub fn prepare_one_expert_views(&mut self) -> Result<bool, MlxError> {
        let taken = match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                global_scale,
                group_size,
                bits,
                mode,
            } => Some((
                weight.clone(),
                scales.clone(),
                biases.clone(),
                global_scale.clone(),
                *group_size,
                *bits,
                *mode,
            )),
            Self::QuantizedWithViews { .. } | Self::Gguf(_) => return Ok(true),
            _ => None,
        };
        let Some((weight, scales, biases, global_scale, group_size, bits, mode)) = taken else {
            return Ok(false);
        };
        let w_c = weight.contiguous()?;
        let s_c = scales.contiguous()?;
        let b_c = match biases {
            Some(b) => Some(b.contiguous()?),
            None => None,
        };
        let gs_c = match global_scale {
            Some(g) => Some(g.contiguous()?),
            None => None,
        };
        let mut to_eval: Vec<&MlxArray> = vec![&w_c, &s_c];
        if let Some(b) = &b_c {
            to_eval.push(b);
        }
        if let Some(g) = &gs_c {
            to_eval.push(g);
        }
        eval(&to_eval)?;
        let weight_view1 = make_one_expert_view(&w_c)?;
        let scales_view1 = make_one_expert_view(&s_c)?;
        let biases_view1 = match &b_c {
            Some(b) => Some(make_one_expert_view(b)?),
            None => None,
        };
        *self = Self::QuantizedWithViews {
            weight: w_c,
            scales: s_c,
            biases: b_c,
            global_scale: gs_c,
            views: OneExpertQuantViews {
                weight_view1,
                scales_view1,
                biases_view1,
            },
            group_size,
            bits,
            mode,
            is_gate_up: false,
        };
        Ok(true)
    }

    pub(crate) fn as_quant_bank_view(&self) -> Option<MoeQuantBankView<'_>> {
        match self {
            Self::QuantizedWithViews {
                weight,
                scales,
                views,
                group_size,
                bits,
                mode,
                ..
            } if *mode == QuantMode::Affine => {
                let biases_view = views.biases_view1.as_ref()?;
                let out_dims = weight.dim(1);
                let in_dims = scales.dim(2) * *group_size;
                Some(MoeQuantBankView {
                    weight_view: &views.weight_view1,
                    scales_view: &views.scales_view1,
                    biases_view,
                    group_size: *group_size,
                    bits: *bits,
                    out_dims,
                    in_dims,
                })
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
                ..
            } if *mode == QuantMode::Affine => {
                let biases_view = biases.as_ref()?;
                let out_dims = weight.dim(1);
                let in_dims = scales.dim(2) * *group_size;
                Some(MoeQuantBankView {
                    weight_view: weight,
                    scales_view: scales,
                    biases_view,
                    group_size: *group_size,
                    bits: *bits,
                    out_dims,
                    in_dims,
                })
            }
            _ => None,
        }
    }

    pub fn apply(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense { weight_t } | Self::FusedDenseGateUp { weight_t } => {
                if weight_t.dtype() == x.dtype() {
                    ops::gather_mm(x, weight_t, None, Some(indices), sorted_indices)
                } else {
                    let w = weight_t.astype(x.dtype())?;
                    ops::gather_mm(x, &w, None, Some(indices), sorted_indices)
                }
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                global_scale,
                group_size,
                bits,
                mode,
            }
            | Self::QuantizedWithViews {
                weight,
                scales,
                biases,
                global_scale,
                group_size,
                bits,
                mode,
                ..
            } => {
                let gs_opt = if *mode == QuantMode::Nvfp4 {
                    global_scale.as_ref()
                } else {
                    None
                };
                ops::gather_qmm_with_global_scale(
                    x,
                    weight,
                    scales,
                    biases.as_ref(),
                    None,
                    Some(indices),
                    true,
                    Some(*group_size),
                    Some(*bits),
                    mode.as_str(),
                    gs_opt,
                    sorted_indices,
                )
            }
            Self::Gguf(g) => g.apply(x, indices, sorted_indices),
            Self::FusedIntoGate => Err(MlxError::InvalidArg(
                "SwitchLinear::apply called directly on FusedIntoGate placeholder".into(),
            )),
        }
    }
}

fn gather_sort(x: &MlxArray, indices: &MlxArray) -> Result<(MlxArray, MlxArray, MlxArray), MlxError> {
    let idx_shape = indices.shape();
    let k = *idx_shape.last().ok_or_else(|| {
        MlxError::ShapeMismatch("gather_sort indices cannot be scalar".into())
    })?;
    let indices_flat = indices.flatten(0, -1)?;
    let order = ops::argsort(&indices_flat)?;
    let inv_order = ops::argsort(&order)?;

    let x_shape = x.shape();
    let d = *x_shape.last().unwrap();
    let x_flat = x.reshape(&[-1, 1, d])?;
    let token_order = ops::floor_divide(&order, &MlxArray::from_i32(k))?;
    let x_sorted = ops::take_axis(&x_flat, &token_order, 0)?;
    let indices_sorted = ops::take_axis(&indices_flat, &order, 0)?;
    Ok((x_sorted, indices_sorted, inv_order))
}

fn scatter_unsort(
    x: &MlxArray,
    inv_order: &MlxArray,
    orig_prefix: &[i32],
) -> Result<MlxArray, MlxError> {
    let x_shape = x.shape();
    let d = *x_shape.last().unwrap();
    let x_flat = x.reshape(&[-1, d])?;
    let x_unsorted = ops::take_axis(&x_flat, inv_order, 0)?;
    let mut out_shape = orig_prefix.to_vec();
    out_shape.push(1);
    out_shape.push(d);
    x_unsorted.reshape(&out_shape)
}

/// Routed SwiGLU expert bank (`switch_mlp`).
#[derive(Debug, Clone)]
pub struct SwitchGlu {
    pub gate_proj: SwitchLinear,
    pub up_proj: SwitchLinear,
    pub down_proj: SwitchLinear,
}

impl SwitchGlu {
    pub fn new_dense(
        num_experts: i32,
        hidden_size: i32,
        intermediate_size: i32,
    ) -> Result<Self, MlxError> {
        Ok(Self {
            gate_proj: SwitchLinear::new_dense(num_experts, hidden_size, intermediate_size)?,
            up_proj: SwitchLinear::new_dense(num_experts, hidden_size, intermediate_size)?,
            down_proj: SwitchLinear::new_dense(num_experts, intermediate_size, hidden_size)?,
        })
    }

    /// Returns `true` if `gate_proj` and `up_proj` have been concatenated along
    /// `axis=1` via [`Self::fuse_gate_up`].
    pub fn is_gate_up_fused(&self) -> bool {
        matches!(self.up_proj, SwitchLinear::FusedIntoGate)
    }

    /// Load-time optimization: concatenates `gate_proj` and `up_proj` along the
    /// expert output axis (`axis=1` for quantized `[E, 2*NI, packed]`, `axis=2`
    /// for transposed dense `[E, K, 2*NI]`), evaluates the fused tensors, and
    /// attaches verified 1-expert views (`weight[0:1]`) to both `gate_up_proj`
    /// and `down_proj` to bypass MLX's 50MB Command Buffer auto-flush cap.
    ///
    /// Compatible with 4/5/6/8-bit affine (GS 32/64/128), MXFP4, and dense weights.
    /// Preserves non-fused fallback cleanly if `gate_proj` and `up_proj` have
    /// mismatched quantization formats.
    pub fn fuse_gate_up(&mut self) -> Result<bool, MlxError> {
        if self.is_gate_up_fused() {
            return Ok(true);
        }
        match (&self.gate_proj, &self.up_proj) {
            (
                SwitchLinear::Quantized {
                    weight: gw,
                    scales: gs,
                    biases: gb,
                    global_scale: g_gscale,
                    group_size: g_gs,
                    bits: g_bits,
                    mode: g_mode,
                },
                SwitchLinear::Quantized {
                    weight: uw,
                    scales: us,
                    biases: ub,
                    global_scale: u_gscale,
                    group_size: u_gs,
                    bits: u_bits,
                    mode: u_mode,
                },
            ) => {
                if g_gs != u_gs
                    || g_bits != u_bits
                    || g_mode != u_mode
                    || gb.is_some() != ub.is_some()
                    || g_gscale.is_some()
                    || u_gscale.is_some()
                    || gw.shape() != uw.shape()
                {
                    return Ok(false);
                }
                let weight = ops::concatenate(&[gw, uw], 1)?.contiguous()?;
                let scales = ops::concatenate(&[gs, us], 1)?.contiguous()?;
                let biases = match (gb, ub) {
                    (Some(b1), Some(b2)) => Some(ops::concatenate(&[b1, b2], 1)?.contiguous()?),
                    _ => None,
                };
                let mut to_eval: Vec<&MlxArray> = vec![&weight, &scales];
                if let Some(b) = &biases {
                    to_eval.push(b);
                }
                eval(&to_eval)?;

                let weight_view1 = make_one_expert_view(&weight)?;
                let scales_view1 = make_one_expert_view(&scales)?;
                let biases_view1 = match &biases {
                    Some(b) => Some(make_one_expert_view(b)?),
                    None => None,
                };
                let gs_val = *g_gs;
                let bits_val = *g_bits;
                let mode_val = *g_mode;

                self.gate_proj = SwitchLinear::QuantizedWithViews {
                    weight,
                    scales,
                    biases,
                    global_scale: None,
                    views: OneExpertQuantViews {
                        weight_view1,
                        scales_view1,
                        biases_view1,
                    },
                    group_size: gs_val,
                    bits: bits_val,
                    mode: mode_val,
                    is_gate_up: true,
                };
                self.up_proj = SwitchLinear::FusedIntoGate;
                let _ = self.down_proj.prepare_one_expert_views()?;
                Ok(true)
            }
            (SwitchLinear::Dense { weight_t: gwt }, SwitchLinear::Dense { weight_t: uwt }) => {
                if gwt.shape() != uwt.shape() {
                    return Ok(false);
                }
                let fused = ops::concatenate(&[gwt, uwt], 2)?.contiguous()?;
                eval(&[&fused])?;
                self.gate_proj = SwitchLinear::FusedDenseGateUp { weight_t: fused };
                self.up_proj = SwitchLinear::FusedIntoGate;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn apply_gate_up_swiglu(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        if self.is_gate_up_fused() {
            let gu = self.gate_proj.apply(x, indices, sorted_indices)?;
            let parts = ops::split(&gu, 2, -1)?;
            fused_swiglu(&parts[0], &parts[1])
        } else {
            let gate = self.gate_proj.apply(x, indices, sorted_indices)?;
            let up = self.up_proj.apply(x, indices, sorted_indices)?;
            fused_swiglu(&gate, &up)
        }
    }

    /// Evaluates the `k` selected experts per token:
    /// `x: [B, L, D]`, `indices: [B, L, k]` -> `[B, L, k, D]`.
    #[allow(non_snake_case)]
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray) -> Result<MlxArray, MlxError> {
        let idx_shape = indices.shape();
        if idx_shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "SwitchGlu indices must be 3D [B, L, K], got {idx_shape:?}"
            )));
        }
        let (B, L, K) = (idx_shape[0], idx_shape[1], idx_shape[2]);

        let x_exp = x.expand_dims(-2)?.expand_dims(-2)?; // [B, L, 1, 1, D]
        if B * L * K >= SORT_THRESHOLD {
            let (x_sorted, idx_sorted, inv_order) = gather_sort(&x_exp, indices)?;
            let hidden = self.apply_gate_up_swiglu(&x_sorted, &idx_sorted, true)?;
            let out_sorted = self.down_proj.apply(&hidden, &idx_sorted, true)?;
            let out_unsorted = scatter_unsort(&out_sorted, &inv_order, &[B, L, K])?;
            let d = *out_unsorted.shape().last().unwrap();
            out_unsorted.reshape(&[B, L, K, d])
        } else {
            let hidden = self.apply_gate_up_swiglu(&x_exp, indices, false)?;
            let out = self.down_proj.apply(&hidden, indices, false)?;
            let shape = out.shape();
            if shape.len() == 5 {
                out.reshape(&[shape[0], shape[1], shape[2], shape[4]])
            } else {
                Ok(out)
            }
        }
    }

    /// Prefill fast path that consumes sorted `down_proj` output directly via
    /// [`moe_weighted_sum_tiled`], skipping `scatter_unsort` and `[B, L, K, D]`
    /// FP32 temporary allocations.
    #[allow(non_snake_case)]
    pub fn forward_weighted_prefill(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
    ) -> Result<MlxArray, MlxError> {
        let idx_shape = indices.shape();
        let (B, L, K) = (idx_shape[0], idx_shape[1], idx_shape[2]);
        let d = x.dim(2);
        let x_exp = x.expand_dims(-2)?.expand_dims(-2)?;
        let (x_sorted, idx_sorted, inv_order) = gather_sort(&x_exp, indices)?;
        let hidden = self.apply_gate_up_swiglu(&x_sorted, &idx_sorted, true)?;
        let out_sorted = self.down_proj.apply(&hidden, &idx_sorted, true)?;
        let summed = moe_weighted_sum_tiled(&out_sorted, &inv_order, scores, K)?;
        summed.reshape(&[B, L, d])
    }

    /// M5/M6 NAX segmented single-expert MoE fast path (`M >= 4`):
    /// - Zero-copy `row_map` (eliminates `[T*k, 1, K]` activation sorting copy)
    /// - Fused SwiGLU epilogue when `gate_up` is fused
    /// - Safe `K % 64 != 0` tail-block handling and 1-expert view binding
    ///   (bypassing MLX's 50 MiB command buffer auto-flush)
    /// - Zero-scatter [`moe_weighted_sum_tiled`] combine.
    ///
    /// Returns `Ok(None)` when NAX JIT is unavailable/disabled or shapes fall
    /// outside supported affine NAX geometry.
    #[allow(non_snake_case)]
    pub fn forward_weighted_m5_nax(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
        num_experts: i32,
    ) -> Result<Option<MlxArray>, MlxError> {
        if !has_nax_jit_consecutive() {
            return Ok(None);
        }
        let idx_shape = indices.shape();
        if idx_shape.len() != 3 || x.ndim() != 3 {
            return Ok(None);
        }
        let (B, L, K) = (idx_shape[0], idx_shape[1], idx_shape[2]);
        let M = B * L;
        let d = x.dim(2);
        if M * K == 0 {
            return Ok(None);
        }

        let Some(down_view) = self.down_proj.as_quant_bank_view() else {
            return Ok(None);
        };

        // Ensure 1-expert zero-copy views even if `prepare_one_expert_views` wasn't pre-called.
        let down_w_v;
        let down_s_v;
        let down_b_v;
        let (dw_v, ds_v, db_v) = if matches!(self.down_proj, SwitchLinear::QuantizedWithViews { .. })
        {
            (
                down_view.weight_view,
                down_view.scales_view,
                down_view.biases_view,
            )
        } else {
            down_w_v = make_one_expert_view(down_view.weight_view)?;
            down_s_v = make_one_expert_view(down_view.scales_view)?;
            down_b_v = make_one_expert_view(down_view.biases_view)?;
            (&down_w_v, &down_s_v, &down_b_v)
        };

        // Zero-copy route sort: compute `idx_sorted`, `inv_order`, and `row_map`
        // WITHOUT allocating or copying `[T*k, 1, D]` activations!
        let indices_flat = indices.flatten(0, -1)?;
        let order = ops::argsort(&indices_flat)?;
        let inv_order = ops::argsort(&order)?;
        let idx_sorted = ops::take_axis(&indices_flat, &order, 0)?.astype(Dtype::UInt32)?;
        let row_map = ops::floor_divide(&order, &MlxArray::from_i32(K))?.astype(Dtype::UInt32)?;
        let x_tok = x.reshape(&[M, 1, d])?;

        let hidden = if self.is_gate_up_fused() {
            let Some(gu_view) = self.gate_proj.as_quant_bank_view() else {
                return Ok(None);
            };
            let gu_w_v;
            let gu_s_v;
            let gu_b_v;
            let (gw_v, gs_v, gb_v) =
                if matches!(self.gate_proj, SwitchLinear::QuantizedWithViews { .. }) {
                    (
                        gu_view.weight_view,
                        gu_view.scales_view,
                        gu_view.biases_view,
                    )
                } else {
                    gu_w_v = make_one_expert_view(gu_view.weight_view)?;
                    gu_s_v = make_one_expert_view(gu_view.scales_view)?;
                    gu_b_v = make_one_expert_view(gu_view.biases_view)?;
                    (&gu_w_v, &gu_s_v, &gu_b_v)
                };
            let Some(h) = m5_gather_qmm_nax_dispatch(
                &x_tok,
                gw_v,
                gs_v,
                gb_v,
                &idx_sorted,
                Some(&row_map),
                num_experts,
                gu_view.out_dims,
                gu_view.in_dims,
                gu_view.group_size,
                gu_view.bits,
                1,
            )?
            else {
                return Ok(None);
            };
            h
        } else {
            let (Some(g_view), Some(u_view)) = (
                self.gate_proj.as_quant_bank_view(),
                self.up_proj.as_quant_bank_view(),
            ) else {
                return Ok(None);
            };
            let gw_v = make_one_expert_view(g_view.weight_view)?;
            let gs_v = make_one_expert_view(g_view.scales_view)?;
            let gb_v = make_one_expert_view(g_view.biases_view)?;
            let uw_v = make_one_expert_view(u_view.weight_view)?;
            let us_v = make_one_expert_view(u_view.scales_view)?;
            let ub_v = make_one_expert_view(u_view.biases_view)?;
            let Some(g_out) = m5_gather_qmm_nax_dispatch(
                &x_tok,
                &gw_v,
                &gs_v,
                &gb_v,
                &idx_sorted,
                Some(&row_map),
                num_experts,
                g_view.out_dims,
                g_view.in_dims,
                g_view.group_size,
                g_view.bits,
                0,
            )?
            else {
                return Ok(None);
            };
            let Some(u_out) = m5_gather_qmm_nax_dispatch(
                &x_tok,
                &uw_v,
                &us_v,
                &ub_v,
                &idx_sorted,
                Some(&row_map),
                num_experts,
                u_view.out_dims,
                u_view.in_dims,
                u_view.group_size,
                u_view.bits,
                0,
            )?
            else {
                return Ok(None);
            };
            fused_swiglu(&g_out, &u_out)?
        };

        let Some(out_sorted) = m5_gather_qmm_nax_dispatch(
            &hidden,
            dw_v,
            ds_v,
            db_v,
            &idx_sorted,
            None,
            num_experts,
            down_view.out_dims,
            down_view.in_dims,
            down_view.group_size,
            down_view.bits,
            0,
        )?
        else {
            return Ok(None);
        };

        let summed = moe_weighted_sum_tiled(&out_sorted, &inv_order, scores, K)?;
        Ok(Some(summed.reshape(&[B, L, d])?))
    }
}

/// Output of [`MoeLayer::forward_with_indices`], carrying the lazy `topk_indices`
/// tensor so callers can attach it to their natural step-end `eval()` without
/// introducing any inter-layer GPU synchronization barrier.
#[derive(Debug, Clone)]
pub struct MoeOutput {
    pub hidden: MlxArray,
    /// Selected top-k expert indices `[B, L, top_k]` (lazy, not evaluated by `forward`).
    pub topk_indices: MlxArray,
}

/// Sparse Mixture-of-Experts layer with optional sigmoid-gated shared expert
/// and zero-overhead post-eval expert histogram hooks for [`TraceRegistry`].
#[derive(Debug, Clone)]
pub struct MoeLayer {
    pub num_experts: i32,
    pub top_k: i32,
    pub norm_topk_prob: bool,
    pub gate: MaybeQuantizedLinear,
    pub switch_mlp: SwitchGlu,
    pub shared_expert: Option<SharedMlp>,
    pub shared_expert_gate: Option<MaybeQuantizedLinear>,
}

impl MoeLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn new_dense(
        hidden_size: i32,
        num_experts: i32,
        top_k: i32,
        moe_intermediate_size: i32,
        shared_expert_intermediate_size: Option<i32>,
        norm_topk_prob: bool,
    ) -> Result<Self, MlxError> {
        let gate = MaybeQuantizedLinear::Dense(Linear::new(hidden_size, num_experts, false)?);
        let switch_mlp = SwitchGlu::new_dense(num_experts, hidden_size, moe_intermediate_size)?;
        let (shared_expert, shared_expert_gate) = match shared_expert_intermediate_size {
            Some(inter) => (
                Some(SharedMlp::new(hidden_size, inter)?),
                Some(MaybeQuantizedLinear::Dense(Linear::new(
                    hidden_size,
                    1,
                    false,
                )?)),
            ),
            None => (None, None),
        };
        Ok(Self {
            num_experts,
            top_k,
            norm_topk_prob,
            gate,
            switch_mlp,
            shared_expert,
            shared_expert_gate,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        num_experts: i32,
        top_k: i32,
        norm_topk_prob: bool,
        gate: MaybeQuantizedLinear,
        switch_mlp: SwitchGlu,
        shared_expert: Option<SharedMlp>,
        shared_expert_gate: Option<MaybeQuantizedLinear>,
    ) -> Self {
        Self {
            num_experts,
            top_k,
            norm_topk_prob,
            gate,
            switch_mlp,
            shared_expert,
            shared_expert_gate,
        }
    }

    /// Fuses `switch_mlp.{gate_proj, up_proj}` along `axis=1` and prepares
    /// verified 1-expert views for 2-launch decode/verify execution.
    pub fn fuse_gate_up(&mut self) -> Result<bool, MlxError> {
        self.switch_mlp.fuse_gate_up()
    }

    /// Standard forward returning only the output hidden states.
    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        self.forward_with_indices(x).map(|o| o.hidden)
    }

    /// Forward pass returning both output hidden states and the lazy top-k
    /// router indices `[B, L, top_k]`.
    ///
    /// **Zero-sync invariant**: This method NEVER calls `eval()`. Callers
    /// evaluating their decode/prefill step may optionally include `topk_indices`
    /// in the step's `eval()` ONLY when `trace.expert_tracing_enabled() == true`,
    /// then pass the post-eval indices to [`Self::record_post_eval_experts`].
    #[allow(non_snake_case)]
    pub fn forward_with_indices(&self, x: &MlxArray) -> Result<MoeOutput, MlxError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "MoeLayer expects 3D [B, L, D] input, got {shape:?}"
            )));
        }
        let (B, L) = (shape[0], shape[1]);
        let M = B * L;
        let input_dtype = x.dtype();

        let shared_bundle = match &self.shared_expert {
            Some(SharedMlp {
                gate_proj: MaybeQuantizedLinear::Quantized(sg),
                up_proj: MaybeQuantizedLinear::Quantized(su),
                down_proj: MaybeQuantizedLinear::Quantized(sd),
            }) => Some(MoeSharedExpertBundle {
                gate_proj: sg,
                up_proj: su,
                down_proj: sd,
                shared_gate: self.shared_expert_gate.as_ref(),
            }),
            _ => None,
        };

        // 0. Narrow-step inline softmax+top-k folded into gate+up Launch 1 (`M <= 3`):
        //    Saves 1 Metal launch/layer (40 launches/cycle on 40-layer MoE models).
        if M <= 3
            && self.switch_mlp.is_gate_up_fused()
            && let (Some(gu_view), Some(down_view)) = (
                self.switch_mlp.gate_proj.as_quant_bank_view(),
                self.switch_mlp.down_proj.as_quant_bank_view(),
            )
        {
            let logits = match &self.gate {
                MaybeQuantizedLinear::Dense(lin) if lin.bias.is_none() => {
                    router_gemv(x, &lin.weight)?
                }
                MaybeQuantizedLinear::Dense(lin) => lin.forward(x)?,
                MaybeQuantizedLinear::Quantized(ql) => ql.forward(x)?,
                MaybeQuantizedLinear::Gguf(gl) => gl.forward(x)?,
            };

            if self.shared_expert.is_none() || shared_bundle.is_some() {
                if let Some((fused_out, indices)) = moe_routed_decode_verify_inline_router(
                    x,
                    &logits,
                    self.top_k,
                    self.norm_topk_prob,
                    &gu_view,
                    &down_view,
                    shared_bundle.as_ref(),
                )? {
                    return Ok(MoeOutput {
                        hidden: fused_out,
                        topk_indices: indices,
                    });
                }
            } else if let Some((routed, indices)) = moe_routed_decode_verify_inline_router(
                x,
                &logits,
                self.top_k,
                self.norm_topk_prob,
                &gu_view,
                &down_view,
                None,
            )? {
                let hidden = match (&self.shared_expert, &self.shared_expert_gate) {
                    (Some(shared), Some(gate_lin)) => {
                        let shared_raw = shared.forward(x)?;
                        let shared_gate = ops::sigmoid(&gate_lin.forward(x)?)?;
                        routed.add(&shared_raw.mul(&shared_gate)?)?
                    }
                    (Some(shared), None) => routed.add(&shared.forward(x)?)?,
                    _ => routed,
                };
                return Ok(MoeOutput {
                    hidden,
                    topk_indices: indices,
                });
            }
        }

        // 1. Router projection + Softmax + Top-K selection (fused Metal fast path for short decode/verify)
        let (indices, weights) = match &self.gate {
            MaybeQuantizedLinear::Dense(lin) if lin.bias.is_none() && M <= 16 => {
                router_gemv_topk(x, &lin.weight, self.top_k, self.norm_topk_prob)?
            }
            MaybeQuantizedLinear::Dense(lin) => {
                let logits = lin.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
            MaybeQuantizedLinear::Quantized(ql) => {
                let logits = ql.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
            MaybeQuantizedLinear::Gguf(gl) => {
                let logits = gl.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
        };

        // 2. M5/M6 NAX segmented single-expert MoE fast path (`M >= 64`, Prefill only,
        //    never in `VerifyRowExact`):
        //    Fused SwiGLU epilogue + zero-copy `row_map` + 1-expert view binding +
        //    safe `K % 64 != 0` tail blocks.
        //    Aligned with `3rd/omlx/omlx/patches/m5_gather_qmm.py`: `M=1..=16` uses the
        //    2-launch `moe_routed_decode_verify` path which folds `shared_expert` and
        //    preserves 0-ULP M=1 bit-exactness while avoiding the 2.15x M=4 regression.
        if M >= 64
            && current_qmm_dispatch_mode() != QmmDispatchMode::VerifyRowExact
            && has_nax_jit_consecutive()
            && let Some(routed) = self.switch_mlp.forward_weighted_m5_nax(
                x,
                &indices,
                &weights,
                self.num_experts,
            )?
        {
            let hidden = match (&self.shared_expert, &self.shared_expert_gate) {
                (Some(shared), Some(gate_lin)) => {
                    let shared_raw = shared.forward(x)?;
                    let shared_gate = ops::sigmoid(&gate_lin.forward(x)?)?;
                    routed.add(&shared_raw.mul(&shared_gate)?)?
                }
                (Some(shared), None) => routed.add(&shared.forward(x)?)?,
                _ => routed,
            };
            return Ok(MoeOutput {
                hidden,
                topk_indices: indices,
            });
        }

        // 3. Decode/Verify 2-Launch fused Metal fast path (M1–M4 or NAX-disabled `M <= 16`)
        if M <= 16
            && self.switch_mlp.is_gate_up_fused()
            && let (Some(gu_view), Some(down_view)) = (
                self.switch_mlp.gate_proj.as_quant_bank_view(),
                self.switch_mlp.down_proj.as_quant_bank_view(),
            )
        {
            if self.shared_expert.is_none() || shared_bundle.is_some() {
                if let Some(fused_out) = moe_routed_decode_verify(
                    x,
                    &indices,
                    &weights,
                    &gu_view,
                    &down_view,
                    shared_bundle.as_ref(),
                )? {
                    return Ok(MoeOutput {
                        hidden: fused_out,
                        topk_indices: indices,
                    });
                }
            } else if let Some(routed) =
                moe_routed_decode_verify(x, &indices, &weights, &gu_view, &down_view, None)?
            {
                // Routed experts ran fused; add non-quantized shared expert cleanly.
                let hidden = match (&self.shared_expert, &self.shared_expert_gate) {
                    (Some(shared), Some(gate_lin)) => {
                        let shared_raw = shared.forward(x)?;
                        let shared_gate = ops::sigmoid(&gate_lin.forward(x)?)?;
                        routed.add(&shared_raw.mul(&shared_gate)?)?
                    }
                    (Some(shared), None) => routed.add(&shared.forward(x)?)?,
                    _ => routed,
                };
                return Ok(MoeOutput {
                    hidden,
                    topk_indices: indices,
                });
            }
        }

        // 3. Routed SwitchGLU experts weighted sum
        // Prefill (`B * L * top_k >= SORT_THRESHOLD`): use `moe_weighted_sum_tiled` to eliminate
        // `scatter_unsort` and `[B, L, top_k, D]` FP32 allocations.
        let routed = if M * self.top_k >= SORT_THRESHOLD {
            self.switch_mlp
                .forward_weighted_prefill(x, &indices, &weights)?
        } else {
            let expert_out = self.switch_mlp.forward(x, &indices)?; // [B, L, k, D]
            let w_cast = if weights.dtype() == input_dtype {
                weights.expand_dims(-1)?
            } else {
                weights.astype(input_dtype)?.expand_dims(-1)?
            };
            expert_out
                .astype(Dtype::Float32)?
                .mul(&w_cast.astype(Dtype::Float32)?)?
                .sum_axis(-2, false)?
                .astype(input_dtype)?
        };

        // 4. Optional always-active shared expert (with optional sigmoid gate)
        let hidden = match (&self.shared_expert, &self.shared_expert_gate) {
            (Some(shared), Some(gate_lin)) => {
                let shared_raw = shared.forward(x)?;
                let shared_gate = ops::sigmoid(&gate_lin.forward(x)?)?;
                routed.add(&shared_raw.mul(&shared_gate)?)?
            }
            (Some(shared), None) => routed.add(&shared.forward(x)?)?,
            _ => routed,
        };

        Ok(MoeOutput {
            hidden,
            topk_indices: indices,
        })
    }

    /// Records a caller-provided post-eval CPU slice of top-k expert IDs into
    /// `trace` ONLY when `trace.expert_tracing_enabled()` is active.
    #[inline]
    pub fn record_post_eval_expert_slice(
        trace: &TraceRegistry,
        node_id: usize,
        expert_ids: &[u32],
    ) {
        if trace.expert_tracing_enabled() {
            trace.record_experts(node_id, expert_ids);
        }
    }

    /// Reads an already-evaluated `topk_indices` array into `trace` ONLY when
    /// `trace.expert_tracing_enabled()` is active (no-op when unmonitored).
    pub fn record_post_eval_experts(
        trace: &TraceRegistry,
        node_id: usize,
        evaled_topk_indices: &MlxArray,
    ) -> Result<(), MlxError> {
        if !trace.expert_tracing_enabled() {
            return Ok(());
        }
        let ids = evaled_topk_indices.to_vec_u32()?;
        trace.record_experts(node_id, &ids);
        Ok(())
    }
}
