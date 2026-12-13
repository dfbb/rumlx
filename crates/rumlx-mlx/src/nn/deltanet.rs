use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::fast;
use crate::kernels::{
    fused_gated_delta_step, fused_gated_delta_step_with_trace, fused_gdn_decode,
    fused_gdn_prefill_pipelined, fused_gdn_verify_with_replay, gated_delta_recurrence_ops,
};
use crate::metallib::metal_is_available;
use crate::nn::cache::{DeltaNetCache, DeltaNetDeferredVerify, DeltaNetSpeculativeSnapshot};
use crate::nn::linear::{Linear, MaybeQuantizedLinear};
use crate::nn::norm::{OutputGateAct, RmsNormGated};
use crate::ops;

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
    /// Depthwise causal conv1d weight normalized to `[conv_dim, conv_kernel_size]`.
    pub conv1d_weight: MlxArray,
    /// Native MLX NLC depthwise conv1d weight `[conv_dim, conv_kernel_size, 1]`.
    conv1d_weight_nlc: MlxArray,
    /// Transposed `[conv_kernel_size, conv_dim]` weight for zero-transpose `L == 1` dot.
    conv1d_weight_kc: MlxArray,
    pub a_log: MlxArray,
    pub dt_bias: MlxArray,
    /// Load-time precomputed `-exp(a_log.f32)` (`[num_v_heads]`, Float32).
    neg_exp_a_log_f32: MlxArray,
    /// Load-time precomputed `dt_bias.f32` (`[num_v_heads]`, Float32).
    dt_bias_f32: MlxArray,
    pub norm: RmsNormGated,
    pub out_proj: MaybeQuantizedLinear,
    pub config: GatedDeltaNetConfig,
}

impl GatedDeltaNetLayer {
    /// Creates a randomly initialized dense `GatedDeltaNetLayer` (for unit tests).
    pub fn new(config: GatedDeltaNetConfig) -> Result<Self, MlxError> {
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
        let a_log = MlxArray::zeros(&[num_v_heads], Dtype::Float32)?;
        let dt_bias = MlxArray::ones(&[num_v_heads], Dtype::Float32)?;
        let norm = RmsNormGated::new(
            config.value_head_dim as usize,
            config.rms_norm_eps,
            config.gate_act,
        )?;

        Self::from_parts(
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
        let conv_dim = config.conv_dim();
        let k = config.conv_kernel_size;
        let conv1d_weight = normalize_conv1d_weight(conv1d_weight, conv_dim, k)?;
        let conv1d_weight_nlc = conv1d_weight.reshape(&[conv_dim, k, 1])?;
        let conv1d_weight_kc = conv1d_weight.transpose()?.contiguous()?;
        let neg_exp_a_log_f32 = a_log.astype(Dtype::Float32)?.exp()?.neg()?;
        let dt_bias_f32 = dt_bias.astype(Dtype::Float32)?;
        Ok(Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv1d_weight,
            conv1d_weight_nlc,
            conv1d_weight_kc,
            a_log,
            dt_bias,
            neg_exp_a_log_f32,
            dt_bias_f32,
            norm,
            out_proj,
            config,
        })
    }

    /// Precomputed `-exp(a_log)` in Float32 (`[num_v_heads]`).
    pub fn neg_exp_a_log_f32(&self) -> &MlxArray {
        &self.neg_exp_a_log_f32
    }

    /// Precomputed `dt_bias` in Float32 (`[num_v_heads]`).
    pub fn dt_bias_f32(&self) -> &MlxArray {
        &self.dt_bias_f32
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
        let value_dim = self.config.value_dim();
        let Hk = self.config.num_k_heads;
        let Hv = self.config.num_v_heads;
        let Dk = self.config.key_head_dim;
        let Dv = self.config.value_head_dim;

        // 1. Input projections
        let qkv = self.in_proj_qkv.forward(x)?; // [B, L, conv_dim]
        let z = self.in_proj_z.forward(x)?; // [B, L, value_dim]
        let a = self.in_proj_a.forward(x)?; // [B, L, Hv]
        let b = self.in_proj_b.forward(x)?; // [B, L, Hv]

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

        // 6. Dispatch optimal recurrence kernel:
        // - Decode (`L == 1 && !capture_snapshot`): single-launch `fused_gdn_decode`
        //   (fuses decay + beta + recurrence + output in one Metal dispatch!)
        // - Prefill (`L >= 16 && !capture_snapshot`): software-pipelined / TG-staged
        //   `fused_gdn_prefill_pipelined`
        // - Speculative snapshot: fused trace kernel (`L <= 8`) or ops fallback
        // - Short multi-step (`1 < L < 16 && !capture_snapshot`): `fused_gated_delta_step`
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

        // 7. 1-centered RmsNormGated + out_proj
        let out_t = if out.dtype() == input_dtype {
            out
        } else {
            out.astype(input_dtype)?
        };
        let gated = self.norm.forward(&out_t, &z)?;
        let flat = gated.reshape(&[B, L, value_dim])?;
        self.out_proj.forward(&flat)
    }

    /// Zero-trace MTP verification forward with **deferred state commit**:
    /// - Never writes the `[B, L, Hv, Dv, Dk]` FP32 `state_trace` buffer (saves 300-480 MB/verify).
    /// - If a prior verify's accepted tokens are pending replay on `cache.pending_replay`,
    ///   replays them in registers BEFORE running the new window in a single fused Metal launch!
    /// - Caller invokes [`DeltaNetCache::commit_deferred`] with `accepted` draft count after verify.
    #[allow(non_snake_case)]
    pub fn forward_verify_deferred(
        &self,
        x: &MlxArray,
        cache: &mut DeltaNetCache,
    ) -> Result<MlxArray, MlxError> {
        cache.speculative_snapshot = None;
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "GatedDeltaNetLayer::forward_verify_deferred expects 3D [B, L, hidden], got {shape:?}"
            )));
        }
        let B = shape[0];
        let L = shape[1];
        let input_dtype = x.dtype();
        let prev_step = cache.step;

        let key_dim = self.config.key_dim();
        let value_dim = self.config.value_dim();
        let Hk = self.config.num_k_heads;
        let Hv = self.config.num_v_heads;
        let Dk = self.config.key_head_dim;
        let Dv = self.config.value_head_dim;

        let qkv = self.in_proj_qkv.forward(x)?;
        let z = self.in_proj_z.forward(x)?;
        let a = self.in_proj_a.forward(x)?;
        let b = self.in_proj_b.forward(x)?;

        let (qkv_conv, conv_combined) = self.causal_conv1d_nlc(&qkv, cache, B, L)?;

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
        let decay = self.compute_decay(&a)?.exp()?;

        let (out, committed_base_state) = if let Some(pending) = cache.pending_replay.take() {
            // In-register replay of previous accepted tokens + new verify window in ONE launch!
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

        // Store lightweight deferred commit record (zero state_trace allocation!)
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
        let flat = gated.reshape(&[B, L, value_dim])?;
        self.out_proj.forward(&flat)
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
