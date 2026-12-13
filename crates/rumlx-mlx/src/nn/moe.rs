use rumlx_core::TraceRegistry;

use crate::array::{Dtype, MlxArray};
use crate::error::MlxError;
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
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let hidden = ops::silu(&gate)?.mul(&up)?;
        self.down_proj.forward(&hidden)
    }
}

/// Stacked per-expert linear projection supporting both dense (`gather_mm`) and
/// quantized affine/mxfp4 (`gather_qmm`).
#[derive(Debug, Clone)]
pub enum SwitchLinear {
    /// Pre-transposed `[num_experts, in_dims, out_dims]` dense weight for `gather_mm`.
    Dense { weight_t: MlxArray },
    /// Quantized `[num_experts, out_dims, packed_in_dims]` weight for `gather_qmm`.
    Quantized {
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    },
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

    pub fn from_quantized(
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    ) -> Self {
        Self::Quantized {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        }
    }

    pub fn apply(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        match self {
            Self::Dense { weight_t } => {
                let w = weight_t.astype(x.dtype())?;
                ops::gather_mm(x, &w, None, Some(indices), sorted_indices)
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
            } => ops::gather_qmm(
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
                sorted_indices,
            ),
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
            let gate = self.gate_proj.apply(&x_sorted, &idx_sorted, true)?;
            let up = self.up_proj.apply(&x_sorted, &idx_sorted, true)?;
            let hidden = ops::silu(&gate)?.mul(&up)?;
            let out_sorted = self.down_proj.apply(&hidden, &idx_sorted, true)?;
            let out_unsorted = scatter_unsort(&out_sorted, &inv_order, &[B, L, K])?;
            let d = *out_unsorted.shape().last().unwrap();
            out_unsorted.reshape(&[B, L, K, d])
        } else {
            let gate = self.gate_proj.apply(&x_exp, indices, false)?;
            let up = self.up_proj.apply(&x_exp, indices, false)?;
            let hidden = ops::silu(&gate)?.mul(&up)?;
            let out = self.down_proj.apply(&hidden, indices, false)?;
            let shape = out.shape();
            if shape.len() == 5 {
                out.reshape(&[shape[0], shape[1], shape[2], shape[4]])
            } else {
                Ok(out)
            }
        }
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
        let input_dtype = x.dtype();

        // 1. Router logits in Float32
        let logits = match &self.gate {
            MaybeQuantizedLinear::Dense(lin) => {
                let x_f32 = x.astype(Dtype::Float32)?;
                let w_f32 = lin.weight.astype(Dtype::Float32)?;
                let out = x_f32.matmul(&w_f32.transpose()?)?;
                match &lin.bias {
                    Some(b) => out.add(&b.astype(Dtype::Float32)?)?,
                    None => out,
                }
            }
            MaybeQuantizedLinear::Quantized(ql) => ql.forward(x)?.astype(Dtype::Float32)?,
        };

        // 2. Top-k expert selection
        let indices = if self.top_k < self.num_experts {
            let neg_logits = logits.neg()?;
            let part = ops::argpartition_axis(&neg_logits, self.top_k - 1, -1)?;
            part.slice_axis(2, 0, self.top_k)?
        } else {
            let all = MlxArray::arange(0.0, self.num_experts as f64, 1.0, Dtype::Int32)?
                .reshape(&[1, 1, self.num_experts])?;
            ops::broadcast_to(&all, &[B, L, self.num_experts])?
        };

        let weights = if self.norm_topk_prob {
            let top_logits = ops::take_along_axis(&logits, &indices, -1)?;
            ops::softmax_axis(&top_logits, -1, true)?
        } else {
            let probs = ops::softmax_axis(&logits, -1, true)?;
            ops::take_along_axis(&probs, &indices, -1)?
        };

        // 3. Routed SwitchGLU experts weighted sum
        let expert_out = self.switch_mlp.forward(x, &indices)?; // [B, L, k, D]
        let routed = expert_out
            .astype(Dtype::Float32)?
            .mul(&weights.expand_dims(-1)?)?
            .sum_axis(-2, false)?
            .astype(input_dtype)?;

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
