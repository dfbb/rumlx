use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
use crate::kernels::{
    fused_gated_delta_step, fused_gated_delta_step_with_trace, gated_delta_recurrence_ops,
};
use crate::metallib::metal_is_available;
use crate::nn::cache::{DeltaNetCache, DeltaNetSpeculativeSnapshot};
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

/// L2-normalizes along the last axis in Float32.
fn l2_norm_f32(x: &MlxArray, eps: f32) -> Result<MlxArray, MlxError> {
    let x_f32 = x.astype(Dtype::Float32)?;
    let sum_sq = x_f32.square()?.sum_axis(-1, true)?;
    let inv = sum_sq.add(&MlxArray::from_f32(eps))?.rsqrt()?;
    x_f32.mul(&inv)
}

/// Shared Gated DeltaNet linear attention layer supporting:
/// - Both Qwen4 (`OutputGateAct::Sigmoid`) and Qwen3.5 / Fish Drama 3 (`OutputGateAct::Silu`)
///   via independent 1-centered [`RmsNormGated`] (never `+1` shifted).
/// - Fused Metal kernel recurrence on GPU when `key_head_dim` is a multiple of 32
///   and speculative snapshot capture is off.
/// - Exact per-step [`DeltaNetSpeculativeSnapshot`] capture & rollback for MTP verification.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetLayer {
    pub in_proj_qkv: MaybeQuantizedLinear,
    pub in_proj_z: MaybeQuantizedLinear,
    pub in_proj_a: MaybeQuantizedLinear,
    pub in_proj_b: MaybeQuantizedLinear,
    /// Depthwise causal conv1d weight normalized to `[conv_dim, conv_kernel_size]`.
    pub conv1d_weight: MlxArray,
    pub a_log: MlxArray,
    pub dt_bias: MlxArray,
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

        Ok(Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
            config,
        })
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
        let conv1d_weight =
            normalize_conv1d_weight(conv1d_weight, config.conv_dim(), config.conv_kernel_size)?;
        Ok(Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv1d_weight,
            a_log,
            dt_bias,
            norm,
            out_proj,
            config,
        })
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

        // 1. Batched input projections
        let qkv = self.in_proj_qkv.forward(x)?; // [B, L, conv_dim]
        let z = self.in_proj_z.forward(x)?; // [B, L, value_dim]
        let a = self.in_proj_a.forward(x)?; // [B, L, Hv]
        let b = self.in_proj_b.forward(x)?; // [B, L, Hv]

        // 2. Causal depthwise Conv1d + SiLU (preserving conv_state across chunks/steps)
        let qkv_cf = qkv.transpose_axes(&[0, 2, 1])?; // [B, conv_dim, L]
        let (qkv_conv, conv_combined) = self.causal_conv1d(&qkv_cf, cache, B, L)?;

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

        // 4. L2-normalize Q, K in Float32 and scale Q by Dk^-0.5
        let scale = 1.0 / (Dk as f32).sqrt();
        let q = l2_norm_f32(&q, 1e-6)?.mul(&MlxArray::from_f32(scale))?;
        let k = l2_norm_f32(&k, 1e-6)?;
        let v_f32 = v.astype(Dtype::Float32)?;

        // 5. Compute decay factor `exp(-exp(A_log) * softplus(a + dt_bias))` and `beta = sigmoid(b)`
        let beta = ops::sigmoid(&b.astype(Dtype::Float32)?)?; // [B, L, Hv]
        let decay = self.compute_decay(&a)?.exp()?; // [B, L, Hv]

        // 6. Retrieve or initialize recurrent state `[B, Hv, Dv, Dk]` in Float32
        let init_state = match cache.state.take() {
            Some(s) => s.astype(Dtype::Float32)?,
            None => MlxArray::zeros(&[B, Hv, Dv, Dk], Dtype::Float32)?,
        };

        // 7. Delta-rule recurrence:
        // - `!capture_snapshot`: fused Metal kernel (no trace allocation)
        // - `capture_snapshot && L <= 8` (default MTP verify windows): fused Metal trace kernel
        //   emitting `[B, T, Hv, Dv, Dk]` in a single dispatch instead of ~1,200 unfused ops
        // - `capture_snapshot && L > 8` or non-Metal / tiny test `Dk < 32`: op-by-op fallback
        let (out_f32, final_state) = if capture_snapshot {
            if L <= 8 && Dk >= 32 && Dk % 32 == 0 && metal_is_available() {
                let (y, st, trace) =
                    fused_gated_delta_step_with_trace(&q, &k, &v_f32, &decay, &beta, &init_state)?;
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
                    gated_delta_recurrence_ops(&q, &k, &v_f32, &decay, &beta, &init_state, true)?;
                cache.speculative_snapshot = Some(DeltaNetSpeculativeSnapshot {
                    conv_combined,
                    conv_state_len: self.config.conv_kernel_size - 1,
                    step_states,
                    state_trace: None,
                    prev_step,
                });
                (y, st)
            }
        } else {
            fused_gated_delta_step(&q, &k, &v_f32, &decay, &beta, &init_state)?
        };

        cache.state = Some(final_state);
        cache.step += L;

        // 8. 1-centered RmsNormGated + out_proj
        let out = out_f32.astype(input_dtype)?;
        let gated = self.norm.forward(&out, &z)?;
        let flat = gated.reshape(&[B, L, value_dim])?;
        self.out_proj.forward(&flat)
    }

    /// Unified causal depthwise Conv1d + SiLU supporting arbitrary `L >= 1`.
    #[allow(non_snake_case)]
    fn causal_conv1d(
        &self,
        qkv_cf: &MlxArray, // [B, conv_dim, L]
        cache: &mut DeltaNetCache,
        B: i32,
        L: i32,
    ) -> Result<(MlxArray, MlxArray), MlxError> {
        let K = self.config.conv_kernel_size;
        let conv_dim = self.config.conv_dim();
        let state_len = K - 1;
        let input_dtype = qkv_cf.dtype();

        let prev_state = match cache.conv_state.take() {
            Some(s) => s,
            None => MlxArray::zeros(&[B, conv_dim, state_len], input_dtype)?,
        };

        // [B, conv_dim, state_len + L]
        let combined = ops::concatenate(&[&prev_state, qkv_cf], -1)?;
        // Trailing K - 1 elements form the next conv_state
        cache.conv_state = Some(combined.slice_axis(2, L, L + state_len)?);

        let w = &self.conv1d_weight;
        let conv_dtype = w.dtype();
        let combined_c = combined.astype(conv_dtype)?;

        let out = if L == 1 {
            let s = combined_c.mul(w)?.sum_axis(-1, false)?;
            ops::silu(&s)?.reshape(&[B, 1, conv_dim])?
        } else {
            let mut acc = MlxArray::zeros(&[B, conv_dim, L], conv_dtype)?;
            for tap in 0..K {
                let window = combined_c.slice_axis(2, tap, tap + L)?;
                let wk = w.slice_axis(1, tap, tap + 1)?; // [conv_dim, 1]
                acc = acc.add(&window.mul(&wk)?)?;
            }
            ops::silu(&acc)?.transpose_axes(&[0, 2, 1])? // [B, L, conv_dim]
        };

        Ok((out.astype(input_dtype)?, combined))
    }

    /// Computes log-space decay `g = -exp(A_log) * softplus(a + dt_bias)` in Float32.
    fn compute_decay(&self, a: &MlxArray) -> Result<MlxArray, MlxError> {
        let a_f32 = a.astype(Dtype::Float32)?;
        let dt_f32 = self.dt_bias.astype(Dtype::Float32)?;
        let sp = ops::softplus(&a_f32.add(&dt_f32)?)?;
        let neg_a = self.a_log.astype(Dtype::Float32)?.exp()?.neg()?;
        neg_a.mul(&sp)
    }
}
