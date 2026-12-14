use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast;
use crate::kernels::{
    VerifyTree, fused_gated_delta_step, fused_gated_delta_step_with_trace, fused_gdn_decode,
    fused_gdn_prefill_pipelined, fused_gdn_step_single_launch, fused_gdn_verify_with_replay,
    gated_delta_recurrence_ops,
};
use crate::metallib::metal_is_available;
use crate::nn::cache::{DeltaNetCache, DeltaNetDeferredVerify, DeltaNetSpeculativeSnapshot};
use crate::nn::linear::{Linear, MaybeQuantizedLinear, QuantizedLinear};
use crate::nn::norm::{OutputGateAct, RmsNormGated};
use crate::ops;

/// Runtime options controlling [`GatedDeltaNetLayer::forward_step_fused`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnStepOptions {
    /// When `false` (safetensors `A_log`), decay uses `-exp(a_log)`.
    /// When `true` (GGUF `ssm_a` already storing `-exp(A_log)`), passes through directly
    /// without a second `-exp`.
    pub a_is_neg_exp: bool,
    /// When `true`, writes gated output value head `h` into GGUF tiled slot
    /// `(h % ratio) * num_k_heads + h / ratio` (e.g. `16K/48V`: `(h % 3) * 16 + h / 3`).
    pub tiled_v_heads: bool,
    /// Output gate activation: `true` = Qwen4 Sigmoid, `false` = Qwen3.5/3.6/3.8 SiLU.
    pub output_gate_sigmoid: bool,
}

impl Default for GdnStepOptions {
    fn default() -> Self {
        Self {
            a_is_neg_exp: false,
            tiled_v_heads: false,
            output_gate_sigmoid: true,
        }
    }
}

/// Configuration for [`GatedDeltaNetLayer`] shared by Qwen4 and Qwen3.5 / Fish Drama 3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaNetConfig {
    pub hidden_size: i32,
    pub num_k_heads: i32,
    pub num_v_heads: i32,
    pub key_head_dim: i32,
    pub value_head_dim: i32,
    pub conv_kernel_size: i32,
    pub rms_norm_eps: f32,
    pub gate_act: OutputGateAct,
}

impl GatedDeltaNetConfig {
    pub const fn key_dim(&self) -> i32 {
        self.num_k_heads * self.key_head_dim
    }

    pub const fn value_dim(&self) -> i32 {
        self.num_v_heads * self.value_head_dim
    }

    pub const fn conv_dim(&self) -> i32 {
        self.key_dim() * 2 + self.value_dim()
    }
}

/// Normalizes a checkpoint `conv1d.weight` into `[conv_dim, conv_kernel_size]`.
///
/// Accepts HuggingFace `[C, 1, K]`, MLX `[C, K, 1]`, or already flattened `[C, K]`.
pub fn normalize_conv1d_weight(
    w: MlxArray,
    conv_dim: i32,
    kernel_size: i32,
) -> Result<MlxArray, MlxError> {
    let shape = w.shape();
    match shape.as_slice() {
        [c, 1, k] if *c == conv_dim && *k == kernel_size => w.reshape(&[conv_dim, kernel_size]),
        [c, k, 1] if *c == conv_dim && *k == kernel_size => w.reshape(&[conv_dim, kernel_size]),
        [c, k] if *c == conv_dim && *k == kernel_size => Ok(w),
        _ => Err(MlxError::ShapeMismatch(format!(
            "unexpected DeltaNet conv1d.weight shape {shape:?}; expected [{conv_dim}, {kernel_size}, 1], [{conv_dim}, 1, {kernel_size}], or [{conv_dim}, {kernel_size}]"
        ))),
    }
}

/// Fast L2 normalization using fused `fast::rms_norm` while preserving input dtype
/// (`BF16`/`FP16`/`FP32`), avoiding 6 unfused FP32 ops and 2x recurrence bandwidth.
///
/// Since `rms_norm(x, None, eps / D) = x * sqrt(D) / sqrt(sum(x^2) + eps)`,
/// multiplying by `extra_scale / sqrt(D)` reproduces exact `extra_scale * x / sqrt(sum(x^2) + eps)`.
fn l2_norm_fast(x: &MlxArray, eps: f32, extra_scale: f32) -> Result<MlxArray, MlxError> {
    let d = *x.shape().last().ok_or_else(|| {
        MlxError::ShapeMismatch("l2_norm_fast expects non-scalar input".into())
    })? as f32;
    let rms_eps = eps / d;
    let normed = fast::rms_norm(x, None, rms_eps)?;
    let factor = extra_scale / d.sqrt();
    let dtype = x.dtype();
    let scale_arr = MlxArray::from_f32(factor).astype(dtype)?;
    normed.mul(&scale_arr)
}

/// Shared Gated DeltaNet linear attention layer supporting:
/// - Both Qwen4 (`OutputGateAct::Sigmoid`) and Qwen3.5 / Fish Drama 3 (`OutputGateAct::Silu`)
///   via independent 1-centered [`RmsNormGated`] (never `+1` shifted).
/// - Load-time precomputation of `-exp(a_log)` and `dt_bias.f32`, native NLC `conv1d`
///   without transposes, `fast::rms_norm` preserving BF16/FP16 `InT`.
/// - Single-launch [`fused_gdn_decode`] (`L == 1`), software-pipelined
///   [`fused_gdn_prefill_pipelined`] (`L >= 16`), and deferred-state MTP verify
///   ([`Self::forward_verify_deferred`]) alongside legacy `state_trace` rollback.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetLayer {
    pub in_proj_qkv: MaybeQuantizedLinear,
    pub in_proj_z: MaybeQuantizedLinear,
    pub in_proj_a: MaybeQuantizedLinear,
    pub in_proj_b: MaybeQuantizedLinear,
    /// Load-time concatenated `[in_proj_qkv, in_proj_z, in_proj_a, in_proj_b]` when all four
    /// are homogeneous unbiased `QuantMode::Affine` projections (1 launch instead of 4!).
    in_proj_fused: Option<QuantizedLinear>,
    /// Depthwise causal conv1d weight normalized to `[conv_dim, conv_kernel_size]`.
    pub conv1d_weight: MlxArray,
    /// Pre-cast Float32 `[conv_dim, conv_kernel_size]` weight for single-launch fused GDN step.
    conv1d_weight_f32: MlxArray,
    /// Native MLX NLC depthwise conv1d weight `[conv_dim, conv_kernel_size, 1]`.
    conv1d_weight_nlc: MlxArray,
    /// Transposed `[conv_kernel_size, conv_dim]` weight for zero-transpose `L == 1` dot.
    conv1d_weight_kc: MlxArray,
    pub a_log: MlxArray,
    pub dt_bias: MlxArray,
    /// Whether `a_log` already stores precomputed `-exp(A_log)` (e.g. GGUF `ssm_a`).
    pub a_is_neg_exp: bool,
    /// Whether `out_proj` expects GGUF tiled V-head output order `(h % ratio) * Hk + h / ratio`.
    pub tiled_v_heads: bool,
    /// Load-time precomputed `-exp(a_log.f32)` (or direct `a_log.f32` when `a_is_neg_exp`).
    neg_exp_a_log_f32: MlxArray,
    /// Load-time precomputed `dt_bias.f32` (`[num_v_heads]`, Float32).
    dt_bias_f32: MlxArray,
    /// Pre-cast Float32 `[value_head_dim]` 1-centered norm weight for single-launch fused GDN.
    norm_weight_f32: MlxArray,
    pub norm: RmsNormGated,
    pub out_proj: MaybeQuantizedLinear,
    pub config: GatedDeltaNetConfig,
}

impl GatedDeltaNetLayer {
    /// Creates a randomly initialized dense `GatedDeltaNetLayer` (for unit tests).
    pub fn new(config: GatedDeltaNetConfig) -> Result<Self, MlxError> {
        Self::new_with_options(config, false, false)
    }

    /// Creates a randomly initialized dense `GatedDeltaNetLayer` with explicit
    /// `a_is_neg_exp` and `tiled_v_heads` options.
    pub fn new_with_options(
        config: GatedDeltaNetConfig,
        a_is_neg_exp: bool,
        tiled_v_heads: bool,
    ) -> Result<Self, MlxError> {
        let hidden = config.hidden_size;
        let conv_dim = config.conv_dim();
        let value_dim = config.value_dim();
        let num_v_heads = config.num_v_heads;
        let k = config.conv_kernel_size;

        let in_proj_qkv = MaybeQuantizedLinear::Dense(Linear::new(hidden, conv_dim, false)?);
        let in_proj_z = MaybeQuantizedLinear::Dense(Linear::new(hidden, value_dim, false)?);
        let in_proj_a = MaybeQuantizedLinear::Dense(Linear::new(hidden, num_v_heads, false)?);
        let in_proj_b = MaybeQuantizedLinear::Dense(Linear::new(hidden, num_v_heads, false)?);
        let out_proj = MaybeQuantizedLinear::Dense(Linear::new(value_dim, hidden, false)?);

        let conv1d_weight = MlxArray::full(&[conv_dim, k], 1.0 / (k as f32), Dtype::Float32)?;
        let a_log = if a_is_neg_exp {
            MlxArray::full(&[num_v_heads], -1.0, Dtype::Float32)?
        } else {
            MlxArray::zeros(&[num_v_heads], Dtype::Float32)?
        };
        let dt_bias = MlxArray::ones(&[num_v_heads], Dtype::Float32)?;
        let norm = RmsNormGated::new(
            config.value_head_dim as usize,
            config.rms_norm_eps,
            config.gate_act,
        )?;

        Self::from_parts_with_options(
            config,
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
            a_is_neg_exp,
            tiled_v_heads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        config: GatedDeltaNetConfig,
        in_proj_qkv: MaybeQuantizedLinear,
        in_proj_z: MaybeQuantizedLinear,
        in_proj_a: MaybeQuantizedLinear,
        in_proj_b: MaybeQuantizedLinear,
        conv1d_weight: MlxArray,
        a_log: MlxArray,
        dt_bias: MlxArray,
        norm: RmsNormGated,
        out_proj: MaybeQuantizedLinear,
    ) -> Result<Self, MlxError> {
        Self::from_parts_with_options(
            config,
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
            false,
            false,
        )
    }

    /// Constructs `GatedDeltaNetLayer` with explicit `a_is_neg_exp` (when `true`, passes
    /// through precomputed GGUF `ssm_a` directly without taking `-exp` a second time) and
    /// `tiled_v_heads` (GGUF `GDN_TILED_HEADS` output permutation).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_options(
        config: GatedDeltaNetConfig,
        in_proj_qkv: MaybeQuantizedLinear,
        in_proj_z: MaybeQuantizedLinear,
        in_proj_a: MaybeQuantizedLinear,
        in_proj_b: MaybeQuantizedLinear,
        conv1d_weight: MlxArray,
        a_log: MlxArray,
        dt_bias: MlxArray,
        norm: RmsNormGated,
        out_proj: MaybeQuantizedLinear,
        a_is_neg_exp: bool,
        tiled_v_heads: bool,
    ) -> Result<Self, MlxError> {
        let conv_dim = config.conv_dim();
        let k = config.conv_kernel_size;
        let conv1d_weight = normalize_conv1d_weight(conv1d_weight, conv_dim, k)?;
        let conv1d_weight_f32 = conv1d_weight.astype(Dtype::Float32)?.contiguous()?;
        let conv1d_weight_nlc = conv1d_weight.reshape(&[conv_dim, k, 1])?;
        let conv1d_weight_kc = conv1d_weight.transpose()?.contiguous()?;
        let neg_exp_a_log_f32 = if a_is_neg_exp {
            a_log.astype(Dtype::Float32)?
        } else {
            a_log.astype(Dtype::Float32)?.exp()?.neg()?
        };
        let dt_bias_f32 = dt_bias.astype(Dtype::Float32)?;
        let norm_weight_f32 = norm.weight.astype(Dtype::Float32)?;
        let mut in_proj_qkv = in_proj_qkv;
        let mut in_proj_z = in_proj_z;
        let mut in_proj_a = in_proj_a;
        let mut in_proj_b = in_proj_b;
        let in_proj_fused = if let Some((fused, mut views, _)) =
            QuantizedLinear::try_concat_homogeneous(&[
                &in_proj_qkv,
                &in_proj_z,
                &in_proj_a,
                &in_proj_b,
            ])? {
            in_proj_b = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            in_proj_a = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            in_proj_z = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            in_proj_qkv = MaybeQuantizedLinear::Quantized(views.pop().unwrap());
            Some(fused)
        } else {
            None
        };

        Ok(Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            in_proj_fused,
            conv1d_weight,
            conv1d_weight_f32,
            conv1d_weight_nlc,
            conv1d_weight_kc,
            a_log,
            dt_bias,
            a_is_neg_exp,
            tiled_v_heads,
            neg_exp_a_log_f32,
            dt_bias_f32,
            norm_weight_f32,
            norm,
            out_proj,
            config,
        })
    }

    /// Default [`GdnStepOptions`] matching this layer's constructor flags and `gate_act`.
    pub fn step_options(&self) -> GdnStepOptions {
        GdnStepOptions {
            a_is_neg_exp: self.a_is_neg_exp,
            tiled_v_heads: self.tiled_v_heads,
            output_gate_sigmoid: self.config.gate_act == OutputGateAct::Sigmoid,
        }
    }

    /// Returns `true` if `in_proj_{qkv,z,a,b}` were fused at load time into one
    /// concatenated homogeneous affine `QuantizedLinear`.
    #[inline]
    pub fn is_in_proj_fused(&self) -> bool {
        self.in_proj_fused.is_some()
    }

    /// Projects `(qkv, z, a, b)` together via either the load-time concatenated
    /// homogeneous `QuantizedLinear` (1 launch across M=1, VerifyFast, and VerifyRowExact!)
    /// or carrier-safe [`MaybeQuantizedLinear::grouped_forward`] for dense/mixed carriers.
    fn project_inputs(
        &self,
        x: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
        if let Some(ref fused) = self.in_proj_fused {
            let all = fused.forward(x)?;
            let d_qkv = self.config.conv_dim();
            let d_z = self.config.value_dim();
            let d_ab = self.config.num_v_heads;
            let o1 = d_qkv;
            let o2 = o1 + d_z;
            let o3 = o2 + d_ab;
            let o4 = o3 + d_ab;
            let qkv = all.slice_axis(-1, 0, o1)?;
            let z = all.slice_axis(-1, o1, o2)?;
            let a = all.slice_axis(-1, o2, o3)?;
            let b = all.slice_axis(-1, o3, o4)?;
            return Ok((qkv, z, a, b));
        }
        let mut outs = MaybeQuantizedLinear::grouped_forward(
            &[
                &self.in_proj_qkv,
                &self.in_proj_z,
                &self.in_proj_a,
                &self.in_proj_b,
            ],
            x,
        )?;
        let b = outs.pop().unwrap();
        let a = outs.pop().unwrap();
        let z = outs.pop().unwrap();
        let qkv = outs.pop().unwrap();
        Ok((qkv, z, a, b))
    }

    #[inline]
    fn can_use_fused_step(&self, l: i32, dtype: Dtype) -> bool {
        let dk = self.config.key_head_dim;
        let dv = self.config.value_head_dim;
        self.config.conv_kernel_size == 4
            && (32..=128).contains(&dk)
            && dk % 32 == 0
            && (32..=128).contains(&dv)
            && dv % 32 == 0
            && self.config.num_v_heads % self.config.num_k_heads == 0
            && metal_is_available()
            && ((1..=8).contains(&l)
                && matches!(dtype, Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32)
                || (9..=16).contains(&l) && matches!(dtype, Dtype::BFloat16 | Dtype::Float16))
    }

    fn resolve_conv_state_in(
        &self,
        cache: &mut DeltaNetCache,
        batch: i32,
        dtype: Dtype,
    ) -> Result<MlxArray, MlxError> {
        let state_len = self.config.conv_kernel_size - 1;
        let conv_dim = self.config.conv_dim();
        match cache.conv_state.take() {
            Some(s) => {
                let s_nlc = if s.dim(1) == state_len && s.dim(2) == conv_dim {
                    s
                } else if s.dim(1) == conv_dim && s.dim(2) == state_len {
                    s.transpose_axes(&[0, 2, 1])?
                } else {
                    return Err(MlxError::ShapeMismatch(format!(
                        "unexpected DeltaNet conv_state shape {:?}; expected [{batch}, {state_len}, {conv_dim}]",
                        s.shape()
                    )));
                };
                if s_nlc.dtype() == dtype {
                    Ok(s_nlc)
                } else {
                    s_nlc.astype(dtype)
                }
            }
            None => MlxArray::zeros(&[batch, state_len, conv_dim], dtype),
        }
    }

    fn apply_tiled_v_heads_ops(
        &self,
        gated: &MlxArray,
        batch: i32,
        seq_len: i32,
        tiled_v_heads: bool,
    ) -> Result<MlxArray, MlxError> {
        let value_dim = self.config.value_dim();
        if !tiled_v_heads {
            return gated.reshape(&[batch, seq_len, value_dim]);
        }
        let hk = self.config.num_k_heads;
        let hv = self.config.num_v_heads;
        let dv = self.config.value_head_dim;
        let ratio = hv / hk;
        gated
            .reshape(&[batch, seq_len, hk, ratio, dv])?
            .transpose_axes(&[0, 1, 3, 2, 4])?
            .reshape(&[batch, seq_len, value_dim])
    }

    /// Single-launch fused GDN step (`metal/base/gdn_qsa_fused.metal` in
    /// `rumlx_mlx_base.metallib`): fuses `conv1d(K=4) + SiLU + split + L2 + decay +
    /// beta + optional pending replay + recurrence + 1-centered RmsNormGated` with
    /// full support for `a_is_neg_exp`, `output_gate_sigmoid`, `tiled_v_heads`
    /// (`(h % ratio) * Hk + h / ratio`), and [`VerifyTree`] `parent` backtracking.
    ///
    /// Never mutates any non-donated input buffers.
    #[allow(non_snake_case)]
    pub fn forward_step_fused(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
        opts: GdnStepOptions,
        tree: Option<&VerifyTree>,
    ) -> Result<MlxArray, MlxError> {
        cache.speculative_snapshot = None;
        cache.deferred_verify = None;

        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedDeltaNetLayer::forward_step_fused expects 3D [B, L, hidden], got {shape:?}"
            )));
        }
        let B = shape[0];
        let L = shape[1];
        let input_dtype = x.dtype();

        let (qkv, z, a, b) = self.project_inputs(x)?;
        let conv_state_in = self.resolve_conv_state_in(cache, B, input_dtype)?;

        let a_scale_storage;
        let a_scale_f32: &MlxArray = if opts.a_is_neg_exp == self.a_is_neg_exp {
            &self.neg_exp_a_log_f32
        } else {
            a_scale_storage = if opts.a_is_neg_exp {
                self.a_log.astype(Dtype::Float32)?
            } else {
                self.a_log.astype(Dtype::Float32)?.exp()?.neg()?
            };
            &a_scale_storage
        };

        let pending_opt = cache.pending_replay.take();
        let init_state = match &pending_opt {
            Some(p) => {
                let _ = cache.state.take();
                if p.base_state.dtype() == Dtype::Float32 {
                    p.base_state.clone()
                } else {
                    p.base_state.astype(Dtype::Float32)?
                }
            }
            None => match cache.state.take() {
                Some(s) if s.dtype() == Dtype::Float32 => s,
                Some(s) => s.astype(Dtype::Float32)?,
                None => MlxArray::zeros(
                    &[
                        B,
                        self.config.num_v_heads,
                        self.config.value_head_dim,
                        self.config.key_head_dim,
                    ],
                    Dtype::Float32,
                )?,
            },
        };

        let is_non_linear_tree = tree.is_some_and(|t| !t.is_linear_chain());

        if self.can_use_fused_step(L, input_dtype) {
            let pending_tuple = pending_opt
                .as_ref()
                .map(|p| (&p.k, &p.v, &p.decay, &p.beta, p.keep_steps));
            let fused = fused_gdn_step_single_launch(
                &qkv,
                &z,
                &a,
                &b,
                &self.conv1d_weight_f32,
                &conv_state_in,
                a_scale_f32,
                &self.dt_bias_f32,
                &self.norm_weight_f32,
                &init_state,
                self.config.num_k_heads,
                self.config.num_v_heads,
                self.config.key_head_dim,
                self.config.value_head_dim,
                self.config.rms_norm_eps,
                opts.output_gate_sigmoid,
                opts.tiled_v_heads,
                false,
                tree,
                pending_tuple,
            )?;
            cache.state = Some(fused.state_out);
            cache.conv_state = Some(fused.conv_state_out);
            if !is_non_linear_tree {
                cache.step += L;
            }
            return self.out_proj.forward(&fused.gated_out);
        }

        // Exact ops fallback for tiny test shapes (Dk < 32), L > 16, or non-Metal.
        let base_state = if let Some(p) = &pending_opt {
            crate::kernels::fused_gdn_replay_state(
                &init_state,
                &p.k,
                &p.v,
                &p.decay,
                &p.beta,
                p.keep_steps,
            )?
        } else {
            init_state
        };

        let gate_act = if opts.output_gate_sigmoid {
            OutputGateAct::Sigmoid
        } else {
            OutputGateAct::Silu
        };
        let norm_eff = RmsNormGated::from_weight(
            self.norm.weight.clone(),
            self.config.rms_norm_eps,
            gate_act,
        );
        let key_dim = self.config.key_dim();
        let Hk = self.config.num_k_heads;
        let Hv = self.config.num_v_heads;
        let Dk = self.config.key_head_dim;
        let Dv = self.config.value_head_dim;

        if let Some(t) = tree
            && !t.is_linear_chain()
        {
            t.validate(L as usize)?;
            let mut row_outs = Vec::with_capacity(L as usize);
            for r in 0..L as usize {
                let mut path = Vec::new();
                let mut cur = r as i32;
                while cur >= 0 {
                    path.push(cur);
                    cur = t.parent[cur as usize];
                }
                path.reverse();
                let plen = path.len() as i32;
                let idx = MlxArray::from_slice_i32(&path, &[plen])?;
                let qkv_p = ops::take_axis(&qkv, &idx, 1)?;
                let z_p = ops::take_axis(&z, &idx, 1)?;
                let a_p = ops::take_axis(&a, &idx, 1)?;
                let b_p = ops::take_axis(&b, &idx, 1)?;

                let mut tmp_c = DeltaNetCache::new();
                tmp_c.conv_state = Some(conv_state_in.clone());
                let (qkv_conv, _) = self.causal_conv1d_nlc(&qkv_p, &mut tmp_c, B, plen)?;
                let q = l2_norm_fast(
                    &qkv_conv.slice_axis(2, 0, key_dim)?.reshape(&[B, plen, Hk, Dk])?,
                    1e-6,
                    1.0 / (Dk as f32).sqrt(),
                )?;
                let k = l2_norm_fast(
                    &qkv_conv
                        .slice_axis(2, key_dim, key_dim * 2)?
                        .reshape(&[B, plen, Hk, Dk])?,
                    1e-6,
                    1.0,
                )?;
                let v = qkv_conv
                    .slice_axis(2, key_dim * 2, self.config.conv_dim())?
                    .reshape(&[B, plen, Hv, Dv])?;
                let sp = ops::softplus(&a_p.astype(Dtype::Float32)?.add(&self.dt_bias_f32)?)?;
                let decay = a_scale_f32.mul(&sp)?.exp()?;
                let beta = ops::sigmoid(&b_p.astype(Dtype::Float32)?)?;
                let (y, _, _) =
                    gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, &base_state, false)?;
                let y_last = y.slice_axis(1, plen - 1, plen)?.astype(input_dtype)?;
                let z_last = z_p.slice_axis(1, plen - 1, plen)?.reshape(&[B, 1, Hv, Dv])?;
                let gated = norm_eff.forward(&y_last, &z_last)?;
                let ordered = self.apply_tiled_v_heads_ops(&gated, B, 1, opts.tiled_v_heads)?;
                row_outs.push(ordered);
            }
            let refs: Vec<&MlxArray> = row_outs.iter().collect();
            let flat = ops::concatenate(&refs, 1)?;
            cache.state = Some(base_state);
            cache.conv_state = Some(conv_state_in);
            return self.out_proj.forward(&flat);
        }

        cache.conv_state = Some(conv_state_in);
        let (qkv_conv, _) = self.causal_conv1d_nlc(&qkv, cache, B, L)?;
        let q = l2_norm_fast(
            &qkv_conv.slice_axis(2, 0, key_dim)?.reshape(&[B, L, Hk, Dk])?,
            1e-6,
            1.0 / (Dk as f32).sqrt(),
        )?;
        let k = l2_norm_fast(
            &qkv_conv
                .slice_axis(2, key_dim, key_dim * 2)?
                .reshape(&[B, L, Hk, Dk])?,
            1e-6,
            1.0,
        )?;
        let v = qkv_conv
            .slice_axis(2, key_dim * 2, self.config.conv_dim())?
            .reshape(&[B, L, Hv, Dv])?;
        let z = z.reshape(&[B, L, Hv, Dv])?;
        let sp = ops::softplus(&a.astype(Dtype::Float32)?.add(&self.dt_bias_f32)?)?;
        let decay = a_scale_f32.mul(&sp)?.exp()?;
        let beta = ops::sigmoid(&b.astype(Dtype::Float32)?)?;
        let (out, final_state) = if L >= 16 {
            fused_gdn_prefill_pipelined(&q, &k, &v, &decay, &beta, &base_state)?
        } else {
            fused_gated_delta_step(&q, &k, &v, &decay, &beta, &base_state)?
        };
        cache.state = Some(final_state);
        cache.step += L;
        let out_t = if out.dtype() == input_dtype {
            out
        } else {
            out.astype(input_dtype)?
        };
        let gated = norm_eff.forward(&out_t, &z)?;
        let flat = self.apply_tiled_v_heads_ops(&gated, B, L, opts.tiled_v_heads)?;
        self.out_proj.forward(&flat)
    }

    /// Precomputed `-exp(a_log)` in Float32 (`[num_v_heads]`).
    pub fn neg_exp_a_log_f32(&self) -> &MlxArray {
        &self.neg_exp_a_log_f32
    }

    /// Precomputed `dt_bias` in Float32 (`[num_v_heads]`).
    pub fn dt_bias_f32(&self) -> &MlxArray {
        &self.dt_bias_f32
    }

    /// Runs Gated DeltaNet forward for arbitrary sequence length `L >= 1` from pre-projected
    /// `(qkv, z, a, b)` tensors (used e.g. by `Qwen3-Next` when `in_proj_qkvz`/`in_proj_ba`
    /// cannot be row-split at load time, such as `oQh`/`Trellis` carriers).
    #[allow(non_snake_case)]
    pub fn forward_from_projected(
        &self,
        qkv: &MlxArray,
        z: &MlxArray,
        a: &MlxArray,
        b: &MlxArray,
        input_dtype: Dtype,
        cache: &mut DeltaNetCache,
    ) -> Result<MlxArray, MlxError> {
        let shape = qkv.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedDeltaNetLayer::forward_from_projected expects 3D [B, L, conv_dim], got {shape:?}"
            )));
        }
        let B = shape[0];
        let L = shape[1];
        if self.can_use_fused_step(L, input_dtype) {
            cache.speculative_snapshot = None;
            cache.deferred_verify = None;
            let conv_state_in = self.resolve_conv_state_in(cache, B, input_dtype)?;
            let pending_opt = cache.pending_replay.take();
            let init_state = match &pending_opt {
                Some(p) => {
                    let _ = cache.state.take();
                    if p.base_state.dtype() == Dtype::Float32 {
                        p.base_state.clone()
                    } else {
                        p.base_state.astype(Dtype::Float32)?
                    }
                }
                None => match cache.state.take() {
                    Some(s) if s.dtype() == Dtype::Float32 => s,
                    Some(s) => s.astype(Dtype::Float32)?,
                    None => MlxArray::zeros(
                        &[
                            B,
                            self.config.num_v_heads,
                            self.config.value_head_dim,
                            self.config.key_head_dim,
                        ],
                        Dtype::Float32,
                    )?,
                },
            };
            let opts = self.step_options();
            let pending_tuple = pending_opt
                .as_ref()
                .map(|p| (&p.k, &p.v, &p.decay, &p.beta, p.keep_steps));
            let fused = fused_gdn_step_single_launch(
                qkv,
                z,
                a,
                b,
                &self.conv1d_weight_f32,
                &conv_state_in,
                &self.neg_exp_a_log_f32,
                &self.dt_bias_f32,
                &self.norm_weight_f32,
                &init_state,
                self.config.num_k_heads,
                self.config.num_v_heads,
                self.config.key_head_dim,
                self.config.value_head_dim,
                self.config.rms_norm_eps,
                opts.output_gate_sigmoid,
                opts.tiled_v_heads,
                false,
                None,
                pending_tuple,
            )?;
            cache.state = Some(fused.state_out);
            cache.conv_state = Some(fused.conv_state_out);
            cache.step += L;
            return self.out_proj.forward(&fused.gated_out);
        }

        cache.speculative_snapshot = None;
        cache.deferred_verify = None;
        cache.pending_replay = None;
        let key_dim = self.config.key_dim();
        let Hk = self.config.num_k_heads;
        let Hv = self.config.num_v_heads;
        let Dk = self.config.key_head_dim;
        let Dv = self.config.value_head_dim;

        let (qkv_conv, _) = self.causal_conv1d_nlc(qkv, cache, B, L)?;
        let q = l2_norm_fast(
            &qkv_conv.slice_axis(2, 0, key_dim)?.reshape(&[B, L, Hk, Dk])?,
            1e-6,
            1.0 / (Dk as f32).sqrt(),
        )?;
        let k = l2_norm_fast(
            &qkv_conv
                .slice_axis(2, key_dim, key_dim * 2)?
                .reshape(&[B, L, Hk, Dk])?,
            1e-6,
            1.0,
        )?;
        let v = qkv_conv
            .slice_axis(2, key_dim * 2, self.config.conv_dim())?
            .reshape(&[B, L, Hv, Dv])?;
        let z_4d = z.reshape(&[B, L, Hv, Dv])?;

        let init_state = match cache.state.take() {
            Some(s) if s.dtype() == Dtype::Float32 => s,
            Some(s) => s.astype(Dtype::Float32)?,
            None => MlxArray::zeros(&[B, Hv, Dv, Dk], Dtype::Float32)?,
        };
        let (out, final_state) = if L == 1 {
            fused_gdn_decode(
                &q,
                &k,
                &v,
                a,
                b,
                &self.neg_exp_a_log_f32,
                &self.dt_bias_f32,
                &init_state,
            )?
        } else {
            let beta = ops::sigmoid(&b.astype(Dtype::Float32)?)?;
            let decay = self.compute_decay(a)?.exp()?;
            if L >= 16 {
                fused_gdn_prefill_pipelined(&q, &k, &v, &decay, &beta, &init_state)?
            } else {
                fused_gated_delta_step(&q, &k, &v, &decay, &beta, &init_state)?
            }
        };
        cache.state = Some(final_state);
        cache.step += L;
        let out_t = if out.dtype() == input_dtype {
            out
        } else {
            out.astype(input_dtype)?
        };
        let gated = self.norm.forward(&out_t, &z_4d)?;
        let flat = self.apply_tiled_v_heads_ops(&gated, B, L, self.tiled_v_heads)?;
        self.out_proj.forward(&flat)
    }

    /// Runs Gated DeltaNet forward for arbitrary sequence length `L >= 1`.
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
    ) -> Result<MlxArray, MlxError> {
        self.forward_with_snapshot(x, cache, false)
    }

    /// Runs Gated DeltaNet forward, optionally capturing per-step recurrent &
    /// conv snapshots on `cache` for exact MTP speculative rollback.
    #[allow(non_snake_case)]
    pub fn forward_with_snapshot(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
        capture_snapshot: bool,
    ) -> Result<MlxArray, MlxError> {
        if !capture_snapshot
            && x.ndim() == 3
            && self.can_use_fused_step(x.dim(1), x.dtype())
        {
            return self.forward_step_fused(x, cache, self.step_options(), None);
        }

        cache.speculative_snapshot = None;
        cache.deferred_verify = None;
        // Any pending deferred replay is already materialized lazily into `cache.state`
        // by `commit_deferred`, so simply clear the pending_replay token.
        cache.pending_replay = None;

        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedDeltaNetLayer expects 3D [B, L, hidden] input, got {shape:?}"
            )));
        }
        let B = shape[0];
        let L = shape[1];
        let input_dtype = x.dtype();
        let prev_step = cache.step;

        let key_dim = self.config.key_dim();
        let Hk = self.config.num_k_heads;
        let Hv = self.config.num_v_heads;
        let Dk = self.config.key_head_dim;
        let Dv = self.config.value_head_dim;

        // 1. Grouped 4-way input projections (`vk_group_sg8` / `row_exact_qmv` when eligible)
        let (qkv, z, a, b) = self.project_inputs(x)?;

        // 2. Native NLC causal depthwise Conv1d + SiLU (zero per-step transpose!)
        let (qkv_conv, conv_combined) = self.causal_conv1d_nlc(&qkv, cache, B, L)?;

        // 3. Split Q, K, V and reshape into heads
        let q = qkv_conv
            .slice_axis(2, 0, key_dim)?
            .reshape(&[B, L, Hk, Dk])?;
        let k = qkv_conv
            .slice_axis(2, key_dim, key_dim * 2)?
            .reshape(&[B, L, Hk, Dk])?;
        let v = qkv_conv
            .slice_axis(2, key_dim * 2, self.config.conv_dim())?
            .reshape(&[B, L, Hv, Dv])?;
        let z = z.reshape(&[B, L, Hv, Dv])?;

        // 4. Fused `fast::rms_norm` L2-normalization preserving `input_dtype` (`BF16`/`FP16`/`FP32`)
        let q_scale = 1.0 / (Dk as f32).sqrt();
        let q = l2_norm_fast(&q, 1e-6, q_scale)?;
        let k = l2_norm_fast(&k, 1e-6, 1.0)?;

        // 5. Retrieve or initialize recurrent state `[B, Hv, Dv, Dk]` in Float32
        let init_state = match cache.state.take() {
            Some(s) if s.dtype() == Dtype::Float32 => s,
            Some(s) => s.astype(Dtype::Float32)?,
            None => MlxArray::zeros(&[B, Hv, Dv, Dk], Dtype::Float32)?,
        };

        // 6. Dispatch optimal recurrence kernel
        let (out, final_state) = if !capture_snapshot && L == 1 {
            fused_gdn_decode(
                &q,
                &k,
                &v,
                &a,
                &b,
                &self.neg_exp_a_log_f32,
                &self.dt_bias_f32,
                &init_state,
            )?
        } else {
            let beta = ops::sigmoid(&b.astype(Dtype::Float32)?)?;
            let decay = self.compute_decay(&a)?.exp()?;
            if capture_snapshot {
                if L <= 8 && Dk >= 32 && Dk % 32 == 0 && metal_is_available() {
                    let (y, st, trace) =
                        fused_gated_delta_step_with_trace(&q, &k, &v, &decay, &beta, &init_state)?;
                    cache.speculative_snapshot = Some(DeltaNetSpeculativeSnapshot {
                        conv_combined,
                        conv_state_len: self.config.conv_kernel_size - 1,
                        step_states: Vec::new(),
                        state_trace: Some(trace),
                        prev_step,
                    });
                    (y, st)
                } else {
                    let (y, st, step_states) =
                        gated_delta_recurrence_ops(&q, &k, &v, &decay, &beta, &init_state, true)?;
                    cache.speculative_snapshot = Some(DeltaNetSpeculativeSnapshot {
                        conv_combined,
                        conv_state_len: self.config.conv_kernel_size - 1,
                        step_states,
                        state_trace: None,
                        prev_step,
                    });
                    (y, st)
                }
            } else if L >= 16 {
                fused_gdn_prefill_pipelined(&q, &k, &v, &decay, &beta, &init_state)?
            } else {
                fused_gated_delta_step(&q, &k, &v, &decay, &beta, &init_state)?
            }
        };

        cache.state = Some(final_state);
        cache.step += L;

        // 7. 1-centered RmsNormGated + optional tiled_v_heads + out_proj
        let out_t = if out.dtype() == input_dtype {
            out
        } else {
            out.astype(input_dtype)?
        };
        let gated = self.norm.forward(&out_t, &z)?;
        let flat = self.apply_tiled_v_heads_ops(&gated, B, L, self.tiled_v_heads)?;
        self.out_proj.forward(&flat)
    }

    /// Zero-trace MTP verification forward with **deferred state commit**:
    /// - Uses 4-way `grouped_forward` + single-launch `rumlx_gdn_step_fused_*` when eligible
    ///   (fusing conv1d + SiLU + split + L2 + decay + beta + in-register replay + recurrence +
    ///   1-centered RmsNormGated into ONE Metal launch!).
    /// - Never writes the `[B, L, Hv, Dv, Dk]` FP32 `state_trace` buffer (saves 300-480 MB/verify).
    /// - Caller invokes [`DeltaNetCache::commit_deferred`] with `accepted` draft count after verify.
    #[allow(non_snake_case)]
    pub fn forward_verify_deferred(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
    ) -> Result<MlxArray, MlxError> {
        self.forward_verify_deferred_with_tree(x, cache, None)
    }

    /// Zero-trace deferred verification forward with optional [`VerifyTree`] topology.
    #[allow(non_snake_case)]
    pub fn forward_verify_deferred_with_tree(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
        tree: Option<&VerifyTree>,
    ) -> Result<MlxArray, MlxError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedDeltaNetLayer::forward_verify_deferred expects 3D [B, L, hidden], got {shape:?}"
            )));
        }
        let (qkv, z, a, b) = self.project_inputs(x)?;
        let flat = self.forward_verify_deferred_from_projected_with_tree(
            &qkv, &z, &a, &b, x.dtype(), cache, tree,
        )?;
        self.out_proj.forward(&flat)
    }

    /// Runs the 4-way grouped input projections `(qkv, z, a, b)` so continuous-batch
    /// callers can share all linear projections across `B` requests while running
    /// per-UID recurrent state updates independently.
    pub fn project_inputs_grouped(
        &self,
        x: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), MlxError> {
        self.project_inputs(x)
    }

    /// Runs deferred-verify conv + delta-rule recurrence + gated norm from pre-projected
    /// `(qkv, z, a, b)` tensors, returning pre-`out_proj` `[B, L, value_dim]`.
    #[allow(non_snake_case, clippy::too_many_arguments)]
    pub fn forward_verify_deferred_from_projected_with_tree(
        &self,
        qkv: &MlxArray,
        z: &MlxArray,
        a: &MlxArray,
        b: &MlxArray,
        input_dtype: Dtype,
        cache: &mut DeltaNetCache,
        tree: Option<&VerifyTree>,
    ) -> Result<MlxArray, MlxError> {
        cache.speculative_snapshot = None;
        let shape = qkv.shape();
        let B = shape[0];
        let L = shape[1];
        let prev_step = cache.step;
        let is_non_linear_tree = tree.is_some_and(|t| !t.is_linear_chain());

        if self.can_use_fused_step(L, input_dtype) {
            let conv_state_in = self.resolve_conv_state_in(cache, B, input_dtype)?;
            let pending_opt = cache.pending_replay.take();
            let init_state = match &pending_opt {
                Some(p) => {
                    let _ = cache.state.take();
                    if p.base_state.dtype() == Dtype::Float32 {
                        p.base_state.clone()
                    } else {
                        p.base_state.astype(Dtype::Float32)?
                    }
                }
                None => match cache.state.take() {
                    Some(s) if s.dtype() == Dtype::Float32 => s,
                    Some(s) => s.astype(Dtype::Float32)?,
                    None => MlxArray::zeros(
                        &[
                            B,
                            self.config.num_v_heads,
                            self.config.value_head_dim,
                            self.config.key_head_dim,
                        ],
                        Dtype::Float32,
                    )?,
                },
            };
            let pending_tuple = pending_opt
                .as_ref()
                .map(|p| (&p.k, &p.v, &p.decay, &p.beta, p.keep_steps));
            let opts = self.step_options();
            let fused = fused_gdn_step_single_launch(
                qkv,
                z,
                a,
                b,
                &self.conv1d_weight_f32,
                &conv_state_in,
                &self.neg_exp_a_log_f32,
                &self.dt_bias_f32,
                &self.norm_weight_f32,
                &init_state,
                self.config.num_k_heads,
                self.config.num_v_heads,
                self.config.key_head_dim,
                self.config.value_head_dim,
                self.config.rms_norm_eps,
                opts.output_gate_sigmoid,
                opts.tiled_v_heads,
                true,
                tree,
                pending_tuple,
            )?;

            let conv_combined = ops::concatenate(&[&conv_state_in, qkv], 1)?;
            cache.conv_state = Some(fused.conv_state_out);
            cache.state = Some(fused.state_out.clone());
            cache.deferred_verify = Some(DeltaNetDeferredVerify {
                base_state: fused.state_out,
                k: fused.step_k.expect("deferred fused GDN must emit step_k"),
                v: fused.step_v.expect("deferred fused GDN must emit step_v"),
                decay: fused
                    .step_decay
                    .expect("deferred fused GDN must emit step_decay"),
                beta: fused
                    .step_beta
                    .expect("deferred fused GDN must emit step_beta"),
                conv_combined,
                conv_state_len: self.config.conv_kernel_size - 1,
                prev_step,
            });
            if !is_non_linear_tree {
                cache.step = prev_step + L;
            }
            return Ok(fused.gated_out);
        }

        let key_dim = self.config.key_dim();
        let Hk = self.config.num_k_heads;
        let Hv = self.config.num_v_heads;
        let Dk = self.config.key_head_dim;
        let Dv = self.config.value_head_dim;

        // Non-linear VerifyTree fallback (e.g., F32 with L > 8 or tiny Dk < 32):
        // compute exact parent-backtracked conv1d(K=4) and per-row ancestor-chain
        // recurrence while populating `DeltaNetDeferredVerify` with exact per-row
        // `(k, v, decay, beta)` so `commit_accepted_path` compacts seamlessly!
        if let Some(t) = tree
            && !t.is_linear_chain()
        {
            t.validate(L as usize)?;
            let conv_state_in = self.resolve_conv_state_in(cache, B, input_dtype)?;
            let conv_combined = ops::concatenate(&[&conv_state_in, qkv], 1)?;
            let committed_base_state = if let Some(pending) = cache.pending_replay.take() {
                let _ = cache.state.take();
                crate::kernels::fused_gdn_replay_state(
                    &pending.base_state,
                    &pending.k,
                    &pending.v,
                    &pending.decay,
                    &pending.beta,
                    pending.keep_steps,
                )?
            } else {
                match cache.state.take() {
                    Some(s) if s.dtype() == Dtype::Float32 => s,
                    Some(s) => s.astype(Dtype::Float32)?,
                    None => MlxArray::zeros(&[B, Hv, Dv, Dk], Dtype::Float32)?,
                }
            };

            let state_len = self.config.conv_kernel_size - 1;
            let k_sz = self.config.conv_kernel_size;
            let conv_w_f32 = &self.conv1d_weight_f32; // [conv_dim, K]
            let conv_comb_f32 = conv_combined.astype(Dtype::Float32)?;

            // Vectorized parent-backtracked conv1d(K=4) + SiLU for all L tree rows
            let mut tap_indices: Vec<Vec<i32>> = vec![Vec::with_capacity(L as usize); k_sz as usize];
            for r in 0..L as usize {
                let mut chain = Vec::new();
                let mut cur = r as i32;
                while cur >= 0 {
                    chain.push(cur);
                    cur = t.parent[cur as usize];
                }
                chain.reverse();
                let d = chain.len() - 1;
                for (tap_k, tap_vec) in tap_indices.iter_mut().enumerate().take(k_sz as usize) {
                    let back = (k_sz as usize - 1) - tap_k;
                    let src_idx = if back <= d {
                        state_len + chain[d - back]
                    } else {
                        state_len - (back - d) as i32
                    };
                    tap_vec.push(src_idx);
                }
            }
            let mut conv_acc = MlxArray::zeros(&[B, L, self.config.conv_dim()], Dtype::Float32)?;
            for (tap_k, idxs) in tap_indices.iter().enumerate() {
                let idx_arr = MlxArray::from_slice_i32(idxs, &[L])?;
                let tap_vals = ops::take_axis(&conv_comb_f32, &idx_arr, 1)?;
                let w_tap = conv_w_f32
                    .slice_axis(1, tap_k as i32, tap_k as i32 + 1)?
                    .reshape(&[1, 1, self.config.conv_dim()])?;
                conv_acc = conv_acc.add(&tap_vals.mul(&w_tap)?)?;
            }
            let qkv_conv = ops::silu(&conv_acc)?.astype(input_dtype)?;

            let q_all = l2_norm_fast(
                &qkv_conv
                    .slice_axis(2, 0, key_dim)?
                    .reshape(&[B, L, Hk, Dk])?,
                1e-6,
                1.0 / (Dk as f32).sqrt(),
            )?;
            let k_all = l2_norm_fast(
                &qkv_conv
                    .slice_axis(2, key_dim, key_dim * 2)?
                    .reshape(&[B, L, Hk, Dk])?,
                1e-6,
                1.0,
            )?;
            let v_all = qkv_conv
                .slice_axis(2, key_dim * 2, self.config.conv_dim())?
                .reshape(&[B, L, Hv, Dv])?;
            let decay_all = self.compute_decay(a)?.exp()?;
            let beta_all = ops::sigmoid(&b.astype(Dtype::Float32)?)?;

            // Exact per-row delta-rule recurrence along each row's ancestor chain
            let mut row_outs = Vec::with_capacity(L as usize);
            let z_4d = z.reshape(&[B, L, Hv, Dv])?;
            for r in 0..L as usize {
                let mut chain = Vec::new();
                let mut cur = r as i32;
                while cur >= 0 {
                    chain.push(cur);
                    cur = t.parent[cur as usize];
                }
                chain.reverse();
                let plen = chain.len() as i32;
                let c_idx = MlxArray::from_slice_i32(&chain, &[plen])?;
                let q_p = ops::take_axis(&q_all, &c_idx, 1)?;
                let k_p = ops::take_axis(&k_all, &c_idx, 1)?;
                let v_p = ops::take_axis(&v_all, &c_idx, 1)?;
                let dec_p = ops::take_axis(&decay_all, &c_idx, 1)?;
                let bet_p = ops::take_axis(&beta_all, &c_idx, 1)?;
                let (y_p, _, _) = gated_delta_recurrence_ops(
                    &q_p,
                    &k_p,
                    &v_p,
                    &dec_p,
                    &bet_p,
                    &committed_base_state,
                    false,
                )?;
                let y_r = y_p.slice_axis(1, plen - 1, plen)?.astype(input_dtype)?;
                let z_r = z_4d.slice_axis(1, r as i32, r as i32 + 1)?;
                let gated = self.norm.forward(&y_r, &z_r)?;
                let ordered = self.apply_tiled_v_heads_ops(&gated, B, 1, self.tiled_v_heads)?;
                row_outs.push(ordered);
            }
            let refs: Vec<&MlxArray> = row_outs.iter().collect();
            let flat = ops::concatenate(&refs, 1)?;

            cache.state = Some(committed_base_state.clone());
            cache.conv_state = Some(conv_state_in);
            cache.deferred_verify = Some(DeltaNetDeferredVerify {
                base_state: committed_base_state,
                k: k_all,
                v: v_all,
                decay: decay_all,
                beta: beta_all,
                conv_combined,
                conv_state_len: state_len,
                prev_step,
            });
            return Ok(flat);
        }

        let (qkv_conv, conv_combined) = self.causal_conv1d_nlc(qkv, cache, B, L)?;

        let q = qkv_conv
            .slice_axis(2, 0, key_dim)?
            .reshape(&[B, L, Hk, Dk])?;
        let k = qkv_conv
            .slice_axis(2, key_dim, key_dim * 2)?
            .reshape(&[B, L, Hk, Dk])?;
        let v = qkv_conv
            .slice_axis(2, key_dim * 2, self.config.conv_dim())?
            .reshape(&[B, L, Hv, Dv])?;
        let z = z.reshape(&[B, L, Hv, Dv])?;

        let q_scale = 1.0 / (Dk as f32).sqrt();
        let q = l2_norm_fast(&q, 1e-6, q_scale)?;
        let k = l2_norm_fast(&k, 1e-6, 1.0)?;
        let beta = ops::sigmoid(&b.astype(Dtype::Float32)?)?;
        let decay = self.compute_decay(a)?.exp()?;

        let (out, committed_base_state) = if let Some(pending) = cache.pending_replay.take() {
            fused_gdn_verify_with_replay(
                &pending.base_state,
                &pending.k,
                &pending.v,
                &pending.decay,
                &pending.beta,
                pending.keep_steps,
                &q,
                &k,
                &v,
                &decay,
                &beta,
            )?
        } else {
            let base = match cache.state.take() {
                Some(s) if s.dtype() == Dtype::Float32 => s,
                Some(s) => s.astype(Dtype::Float32)?,
                None => MlxArray::zeros(&[B, Hv, Dv, Dk], Dtype::Float32)?,
            };
            let (y, _end_state) = fused_gated_delta_step(&q, &k, &v, &decay, &beta, &base)?;
            (y, base)
        };

        cache.state = Some(committed_base_state.clone());
        cache.deferred_verify = Some(DeltaNetDeferredVerify {
            base_state: committed_base_state,
            k,
            v,
            decay,
            beta,
            conv_combined,
            conv_state_len: self.config.conv_kernel_size - 1,
            prev_step,
        });
        cache.step = prev_step + L;

        let out_t = if out.dtype() == input_dtype {
            out
        } else {
            out.astype(input_dtype)?
        };
        let gated = self.norm.forward(&out_t, &z)?;
        self.apply_tiled_v_heads_ops(&gated, B, L, self.tiled_v_heads)
    }

    /// Native NLC causal depthwise Conv1d + SiLU (`[B, L, conv_dim]` in & out,
    /// `conv_state` stored as contiguous `[B, K - 1, conv_dim]`, zero transposes).
    #[allow(non_snake_case)]
    fn causal_conv1d_nlc(
        &self,
        qkv_nlc: &MlxArray, // [B, L, conv_dim]
        cache: &mut DeltaNetCache,
        B: i32,
        L: i32,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let K = self.config.conv_kernel_size;
        let conv_dim = self.config.conv_dim();
        let state_len = K - 1;
        let input_dtype = qkv_nlc.dtype();

        let prev_state = match cache.conv_state.take() {
            Some(s) => {
                // Backward compatibility if a legacy caller populated `[B, conv_dim, state_len]`
                if s.dim(1) == state_len && s.dim(2) == conv_dim {
                    s
                } else if s.dim(1) == conv_dim && s.dim(2) == state_len {
                    s.transpose_axes(&[0, 2, 1])?
                } else {
                    return Err(MlxError::ShapeMismatch(format!(
                        "unexpected DeltaNet conv_state shape {:?}; expected [{B}, {state_len}, {conv_dim}]",
                        s.shape()
                    )));
                }
            }
            None => MlxArray::zeros(&[B, state_len, conv_dim], input_dtype)?,
        };

        // [B, state_len + L, conv_dim]
        let combined = ops::concatenate(&[&prev_state, qkv_nlc], 1)?;
        // Contiguous trailing K - 1 frames form the next conv_state (releases prefill activation!)
        cache.conv_state = Some(combined.slice_axis(1, L, L + state_len)?.contiguous()?);

        let conv_dtype = self.conv1d_weight.dtype();
        let combined_c = if combined.dtype() == conv_dtype {
            combined.clone()
        } else {
            combined.astype(conv_dtype)?
        };

        let out = if L == 1 {
            // Zero-transpose weighted sum over K axis: `[B, K, C] * [K, C] -> sum(axis=1) -> [B, 1, C]`
            let s = combined_c
                .mul(&self.conv1d_weight_kc)?
                .sum_axis(1, true)?;
            ops::silu(&s)?
        } else {
            // Native MLX depthwise NLC conv1d (`groups = conv_dim`), eliminating 4-tap slice loop!
            let conv_out = ops::conv1d(&combined_c, &self.conv1d_weight_nlc, 1, 0, 1, conv_dim)?;
            ops::silu(&conv_out)?
        };

        let out_final = if out.dtype() == input_dtype {
            out
        } else {
            out.astype(input_dtype)?
        };
        Ok((out_final, combined))
    }

    /// Computes log-space decay `g = (-exp(A_log)) * softplus(a + dt_bias)` in Float32
    /// using load-time precomputed `-exp(A_log)` and `dt_bias.f32`.
    fn compute_decay(&self, a: &MlxArray) -> Result<MlxArray, MlxError> {
        let a_f32 = if a.dtype() == Dtype::Float32 {
            a.clone()
        } else {
            a.astype(Dtype::Float32)?
        };
        let sp = ops::softplus(&a_f32.add(&self.dt_bias_f32)?)?;
        self.neg_exp_a_log_f32.mul(&sp)
    }
}
