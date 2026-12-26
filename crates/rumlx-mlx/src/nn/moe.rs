use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use rumlx_core::TraceRegistry;
use rumlx_core::gguf_meta::GgmlType;

use crate::array::{Dtype, MlxArray, QuantMode, eval};
use crate::error::MlxError;
use crate::gguf::{
    GgufExperts, GgufOneExpertViews, GgufQuantFormat, MAX_GGUF_STAGING_BYTES, QUANT_TILE_ROWS,
    repack_raw_rows_to_mdgg_with_scale,
};
use crate::kernels::elementwise::fused_swiglu;
use crate::kernels::gguf::moe_gguf_switch_apply;
use crate::kernels::moe::{
    MoeQuantBankView, MoeSharedExpertBundle, make_one_expert_view, moe_routed_decode_verify,
    moe_routed_decode_verify_inline_router, moe_weighted_sum_tiled, router_gemv, router_gemv_topk,
    router_softmax_topk,
};
use crate::kernels::trellis::{TrellisActivation, TrellisCode};
use crate::kernels::verify_qmm::{LinearProject, m5_gather_qmm_nax_dispatch};
use crate::metallib::has_nax_jit_consecutive;
use crate::nn::linear::{Linear, MaybeQuantizedLinear};
use crate::ops;
use crate::oqh::{
    OqhSwitchLinear, TrellisExpertStack, TrellisExperts, TrellisLinear, TrellisMoeBlock,
    TrellisSharedBundle,
};
use crate::telemetry::{QmmDispatchMode, current_qmm_dispatch_mode};

/// Token * top_k threshold above which tokens are sorted by expert ID for
/// coalesced Metal memory access in `gather_mm` / `gather_qmm`.
const SORT_THRESHOLD: i32 = 64;

/// Standard SwiGLU MLP used for always-active shared experts.
#[derive(Debug, Clone)]
pub struct SharedMlp {
    pub gate_proj: MaybeQuantizedLinear,
    pub up_proj: MaybeQuantizedLinear,
    pub down_proj: MaybeQuantizedLinear,
    /// Optional fused `[2 * intermediate, hidden]` `gate_up_proj` (e.g. `oQh v2` Trellis
    /// `shared_expert.gate_up_proj`). When `Some`, [`Self::forward`] projects through
    /// `gate_up_proj`, splits `[gate, up]` along the last axis, applies SwiGLU, and projects
    /// through `down_proj`.
    pub gate_up_proj: Option<MaybeQuantizedLinear>,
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
            gate_up_proj: None,
        })
    }

    /// Constructs a [`SharedMlp`] backed by a fused `[2 * intermediate, hidden]`
    /// `gate_up_proj` and `[hidden, intermediate]` `down_proj`.
    pub fn from_fused_gate_up(
        gate_up_proj: MaybeQuantizedLinear,
        down_proj: MaybeQuantizedLinear,
    ) -> Result<Self, MlxError> {
        let empty = MaybeQuantizedLinear::Dense(Linear::from_weights(
            MlxArray::zeros(&[0, 0], Dtype::BFloat16)?,
            None,
        ));
        Ok(Self {
            gate_proj: empty.clone(),
            up_proj: empty,
            down_proj,
            gate_up_proj: Some(gate_up_proj),
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Result<MlxArray, MlxError> {
        if let Some(ref gate_up) = self.gate_up_proj {
            let gu = gate_up.forward(x)?;
            let last = gu.dim(-1);
            if last % 2 != 0 {
                return Err(MlxError::ShapeMismatch(format!(
                    "SharedMlp fused gate_up_proj output dim {last} is not even"
                )));
            }
            let mid = last / 2;
            let gate = gu.slice_axis(-1, 0, mid)?;
            let up = gu.slice_axis(-1, mid, last)?;
            let hidden = fused_swiglu(&gate, &up)?;
            return self.down_proj.forward(&hidden);
        }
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

/// Telemetry counters for [`OffloadSwitchLinear`] unique-expert chunking & slot caching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffloadSwitchLinearStats {
    pub total_chunks: u64,
    pub slot_hits: u64,
    pub slot_misses: u64,
    pub slot_evictions: u64,
    pub sync_barriers: u64,
}

/// Host memory budget simulation plan for MoE expert offloading (48 GB / 64 GB / 128 GB Macs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeOffloadBudgetPlan {
    pub host_ram_bytes: u64,
    pub metal_wired_limit_bytes: u64,
    pub wired_cap_90pct_bytes: u64,
    pub offload_enabled: bool,
    pub num_experts: usize,
    pub top_k: usize,
    pub slot_capacity: usize,
    pub resident_moe_bytes: u64,
    pub total_working_set_bytes: u64,
}

/// Simulates resident MoE expert slot capacity and working set within `90%` of
/// `metal_wired_limit_bytes` (guaranteeing `slot_capacity >= top_k`).
#[allow(clippy::too_many_arguments)]
pub fn simulate_moe_offload_budget(
    host_ram_bytes: u64,
    metal_wired_limit_bytes: u64,
    non_moe_resident_bytes: u64,
    total_moe_bytes: u64,
    _num_moe_layers: usize,
    num_experts: usize,
    top_k: usize,
    kv_workspace_bytes: u64,
) -> Result<MoeOffloadBudgetPlan, MlxError> {
    if num_experts == 0 || top_k == 0 || top_k > num_experts {
        return Err(MlxError::InvalidArg(format!(
            "invalid MoE offload geometry: num_experts={num_experts}, top_k={top_k}"
        )));
    }
    let wired_cap_90pct = ((metal_wired_limit_bytes as u128) * 90 / 100) as u64;
    let fixed_bytes = non_moe_resident_bytes.saturating_add(kv_workspace_bytes);
    if fixed_bytes.saturating_add(total_moe_bytes) <= wired_cap_90pct {
        return Ok(MoeOffloadBudgetPlan {
            host_ram_bytes,
            metal_wired_limit_bytes,
            wired_cap_90pct_bytes: wired_cap_90pct,
            offload_enabled: false,
            num_experts,
            top_k,
            slot_capacity: num_experts,
            resident_moe_bytes: total_moe_bytes,
            total_working_set_bytes: fixed_bytes.saturating_add(total_moe_bytes),
        });
    }
    if fixed_bytes >= wired_cap_90pct {
        return Err(MlxError::InvalidArg(format!(
            "non-MoE + KV working set ({fixed_bytes} B) exceeds 90% wired cap ({wired_cap_90pct} B)"
        )));
    }
    let avail_for_moe = wired_cap_90pct.saturating_sub(fixed_bytes);
    let max_slots = (((avail_for_moe as u128) * (num_experts as u128))
        / (total_moe_bytes.max(1) as u128)) as usize;
    if max_slots < top_k {
        return Err(MlxError::InvalidArg(format!(
            "available MoE budget ({avail_for_moe} B) holds only {max_slots} slots < top_k={top_k}"
        )));
    }
    let slot_capacity = max_slots.min(num_experts);
    let resident_moe_bytes =
        (((total_moe_bytes as u128) * (slot_capacity as u128)) / (num_experts as u128)) as u64;
    Ok(MoeOffloadBudgetPlan {
        host_ram_bytes,
        metal_wired_limit_bytes,
        wired_cap_90pct_bytes: wired_cap_90pct,
        offload_enabled: true,
        num_experts,
        top_k,
        slot_capacity,
        resident_moe_bytes,
        total_working_set_bytes: fixed_bytes.saturating_add(resident_moe_bytes),
    })
}

/// Backing expert weight source for [`OffloadSwitchLinear`] (supports safetensors slab `pread`,
/// GGUF `MDGG0001` per-expert `F_NOCACHE` streaming, and in-memory dense/quantized banks).
#[derive(Debug, Clone)]
pub enum OffloadExpertSource {
    InMemoryDense {
        weight: MlxArray,
    },
    InMemoryQuantized {
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        global_scale: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    },
    Safetensors {
        weight_file: Arc<File>,
        weight_offset: u64,
        weight_expert_bytes: usize,
        weight_dtype: Dtype,
        weight_expert_shape: Vec<i32>,
        scales_file: Option<Arc<File>>,
        scales_offset: u64,
        scales_expert_bytes: usize,
        scales_dtype: Dtype,
        scales_expert_shape: Vec<i32>,
        biases_file: Option<Arc<File>>,
        biases_offset: u64,
        biases_expert_bytes: usize,
        biases_dtype: Dtype,
        biases_expert_shape: Vec<i32>,
        num_experts: usize,
        in_dims: usize,
        out_dims: usize,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
    },
    Gguf {
        file: Arc<File>,
        file_offset: u64,
        ggml_type: GgmlType,
        fmt: GgufQuantFormat,
        num_experts: usize,
        in_features: usize,
        out_features: usize,
        expert_raw_bytes: u64,
        expert_scales: Option<Vec<f32>>,
    },
}

#[derive(Debug)]
enum PhysicalSlotPool {
    Dense {
        weight_t: MlxArray,
        in_dims: usize,
        out_dims: usize,
    },
    Quantized {
        weight: MlxArray,
        scales: MlxArray,
        biases: Option<MlxArray>,
        global_scale: Option<MlxArray>,
        group_size: i32,
        bits: i32,
        mode: QuantMode,
        in_dims: usize,
        out_dims: usize,
    },
    Gguf {
        plane0: MlxArray,
        plane1: Option<MlxArray>,
        meta: MlxArray,
        fmt: GgufQuantFormat,
        in_features: usize,
        out_features: usize,
        slot_scales: Option<Vec<f32>>,
    },
}

impl PhysicalSlotPool {
    fn out_dims(&self) -> usize {
        match self {
            Self::Dense { out_dims, .. } | Self::Quantized { out_dims, .. } => *out_dims,
            Self::Gguf { out_features, .. } => *out_features,
        }
    }

    fn in_dims(&self) -> usize {
        match self {
            Self::Dense { in_dims, .. } | Self::Quantized { in_dims, .. } => *in_dims,
            Self::Gguf { in_features, .. } => *in_features,
        }
    }
}

#[derive(Debug)]
struct OffloadSwitchLinearInner {
    source: OffloadExpertSource,
    pool: PhysicalSlotPool,
    num_experts: usize,
    slot_capacity: usize,
    expert_to_slot: HashMap<usize, usize>,
    slot_to_expert: Vec<Option<usize>>,
    slot_last_used: Vec<u64>,
    tick: u64,
    stats: OffloadSwitchLinearStats,
}

/// Streaming MoE expert linear projection with bounded physical GPU slot pool
/// (`slot_capacity`), mandatory unique-expert chunking (`unique(routed_experts) <= slot_capacity`),
/// strict GPU sync barriers before overwriting physical slots (zero in-flight slot hazard),
/// and exact original-routing-order merge (error `< 1e-4`).
#[derive(Debug, Clone)]
pub struct OffloadSwitchLinear {
    inner: Arc<Mutex<OffloadSwitchLinearInner>>,
}

impl OffloadSwitchLinear {
    pub fn new(source: OffloadExpertSource, slot_capacity: usize) -> Result<Self, MlxError> {
        if slot_capacity == 0 {
            return Err(MlxError::InvalidArg(
                "OffloadSwitchLinear requires slot_capacity >= 1".into(),
            ));
        }
        let (num_experts, pool) = match &source {
            OffloadExpertSource::InMemoryDense { weight } => {
                let sh = weight.shape();
                if sh.len() != 3 {
                    return Err(MlxError::ShapeMismatch(format!(
                        "InMemoryDense expects [E, out, in], got {sh:?}"
                    )));
                }
                let e = sh[0] as usize;
                let out_dims = sh[1] as usize;
                let in_dims = sh[2] as usize;
                let cap = slot_capacity.min(e).max(1);
                let weight_t = MlxArray::zeros(
                    &[cap as i32, in_dims as i32, out_dims as i32],
                    weight.dtype(),
                )?;
                (
                    e,
                    PhysicalSlotPool::Dense {
                        weight_t,
                        in_dims,
                        out_dims,
                    },
                )
            }
            OffloadExpertSource::InMemoryQuantized {
                weight,
                scales,
                biases,
                global_scale,
                group_size,
                bits,
                mode,
            } => {
                let wsh = weight.shape();
                let ssh = scales.shape();
                if wsh.len() != 3 || ssh.len() != 3 {
                    return Err(MlxError::ShapeMismatch(format!(
                        "InMemoryQuantized expects 3D weight/scales, got {wsh:?} / {ssh:?}"
                    )));
                }
                let e = wsh[0] as usize;
                let out_dims = wsh[1] as usize;
                let in_dims = (ssh[2] * *group_size) as usize;
                let cap = slot_capacity.min(e).max(1) as i32;
                let pw = MlxArray::zeros(&[cap, wsh[1], wsh[2]], weight.dtype())?;
                let ps = MlxArray::zeros(&[cap, ssh[1], ssh[2]], scales.dtype())?;
                let pb = match biases {
                    Some(b) => {
                        let bsh = b.shape();
                        Some(MlxArray::zeros(&[cap, bsh[1], bsh[2]], b.dtype())?)
                    }
                    None => None,
                };
                let pgs = match global_scale {
                    Some(g) => Some(MlxArray::zeros(&[cap], g.dtype())?),
                    None => None,
                };
                (
                    e,
                    PhysicalSlotPool::Quantized {
                        weight: pw,
                        scales: ps,
                        biases: pb,
                        global_scale: pgs,
                        group_size: *group_size,
                        bits: *bits,
                        mode: *mode,
                        in_dims,
                        out_dims,
                    },
                )
            }
            OffloadExpertSource::Safetensors {
                weight_dtype,
                weight_expert_shape,
                scales_file,
                scales_dtype,
                scales_expert_shape,
                biases_file,
                biases_dtype,
                biases_expert_shape,
                num_experts,
                in_dims,
                out_dims,
                group_size,
                bits,
                mode,
                ..
            } => {
                let cap = slot_capacity.min(*num_experts).max(1) as i32;
                if scales_file.is_some() {
                    let mut wsh = vec![cap];
                    wsh.extend_from_slice(weight_expert_shape);
                    let mut ssh = vec![cap];
                    ssh.extend_from_slice(scales_expert_shape);
                    let pw = MlxArray::zeros(&wsh, *weight_dtype)?;
                    let ps = MlxArray::zeros(&ssh, *scales_dtype)?;
                    let pb = if biases_file.is_some() {
                        let mut bsh = vec![cap];
                        bsh.extend_from_slice(biases_expert_shape);
                        Some(MlxArray::zeros(&bsh, *biases_dtype)?)
                    } else {
                        None
                    };
                    (
                        *num_experts,
                        PhysicalSlotPool::Quantized {
                            weight: pw,
                            scales: ps,
                            biases: pb,
                            global_scale: None,
                            group_size: *group_size,
                            bits: *bits,
                            mode: *mode,
                            in_dims: *in_dims,
                            out_dims: *out_dims,
                        },
                    )
                } else {
                    let wt = MlxArray::zeros(
                        &[cap, *in_dims as i32, *out_dims as i32],
                        *weight_dtype,
                    )?;
                    (
                        *num_experts,
                        PhysicalSlotPool::Dense {
                            weight_t: wt,
                            in_dims: *in_dims,
                            out_dims: *out_dims,
                        },
                    )
                }
            }
            OffloadExpertSource::Gguf {
                ggml_type,
                fmt,
                num_experts,
                in_features,
                out_features,
                expert_scales,
                ..
            } => {
                if !out_features.is_multiple_of(QUANT_TILE_ROWS)
                    || !in_features.is_multiple_of(32)
                {
                    return Err(MlxError::ShapeMismatch(format!(
                        "GGUF OffloadSwitchLinear requires out_features%64==0 & in_features%32==0, got {out_features}x{in_features}"
                    )));
                }
                let cap = slot_capacity.min(*num_experts).max(1) as i32;
                let tiles = (*out_features / QUANT_TILE_ROWS) as i32;
                let groups = (*in_features / 32) as i32;
                let meta_units = (groups as usize / fmt.meta_groups()) as i32;
                let plane0 = MlxArray::zeros(
                    &[cap, tiles, groups, QUANT_TILE_ROWS as i32, fmt.plane0_bytes() as i32],
                    Dtype::UInt8,
                )?;
                let plane1 = if fmt.plane1_bytes() > 0 {
                    Some(MlxArray::zeros(
                        &[cap, tiles, groups, QUANT_TILE_ROWS as i32, fmt.plane1_bytes() as i32],
                        Dtype::UInt8,
                    )?)
                } else {
                    None
                };
                let meta = MlxArray::zeros(
                    &[cap, tiles, meta_units, QUANT_TILE_ROWS as i32, fmt.meta_bytes() as i32],
                    Dtype::UInt8,
                )?;
                let slot_scales = if *ggml_type != GgmlType::NVFP4 && expert_scales.is_some() {
                    Some(vec![1.0f32; cap as usize])
                } else {
                    None
                };
                (
                    *num_experts,
                    PhysicalSlotPool::Gguf {
                        plane0,
                        plane1,
                        meta,
                        fmt: *fmt,
                        in_features: *in_features,
                        out_features: *out_features,
                        slot_scales,
                    },
                )
            }
        };

        let eff_cap = slot_capacity.min(num_experts).max(1);
        Ok(Self {
            inner: Arc::new(Mutex::new(OffloadSwitchLinearInner {
                source,
                pool,
                num_experts,
                slot_capacity: eff_cap,
                expert_to_slot: HashMap::with_capacity(eff_cap),
                slot_to_expert: vec![None; eff_cap],
                slot_last_used: vec![0; eff_cap],
                tick: 0,
                stats: OffloadSwitchLinearStats::default(),
            })),
        })
    }

    /// Convenience constructor opening a GGUF shard file (`F_NOCACHE`) for per-expert streaming.
    pub fn from_gguf_file(
        shard_path: &Path,
        file_offset: u64,
        ggml_type: GgmlType,
        num_experts: usize,
        in_features: usize,
        out_features: usize,
        slot_capacity: usize,
    ) -> Result<Self, MlxError> {
        Self::from_gguf_file_with_scales(
            shard_path,
            file_offset,
            ggml_type,
            num_experts,
            in_features,
            out_features,
            slot_capacity,
            None,
        )
    }

    /// Same as [`Self::from_gguf_file`], with optional per-expert `F32` companion `<stem>.scale` values.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_file_with_scales(
        shard_path: &Path,
        file_offset: u64,
        ggml_type: GgmlType,
        num_experts: usize,
        in_features: usize,
        out_features: usize,
        slot_capacity: usize,
        expert_scales: Option<Vec<f32>>,
    ) -> Result<Self, MlxError> {
        if let Some(ref sc) = expert_scales
            && sc.len() != num_experts
        {
            return Err(MlxError::ShapeMismatch(format!(
                "GGUF OffloadSwitchLinear expert_scales len {} != num_experts {num_experts}",
                sc.len()
            )));
        }
        let file = File::open(shard_path)?;
        rumlx_core::set_fd_nocache(&file);
        let fmt = GgufQuantFormat::from_ggml_type(ggml_type, in_features)?;
        let row_bytes = ggml_type
            .row_bytes(in_features as u64)
            .map_err(|e| MlxError::InvalidArg(e.to_string()))?;
        let expert_raw_bytes = row_bytes
            .checked_mul(out_features as u64)
            .ok_or_else(|| MlxError::InvalidArg("GGUF expert_raw_bytes overflow".into()))?;
        Self::new(
            OffloadExpertSource::Gguf {
                file: Arc::new(file),
                file_offset,
                ggml_type,
                fmt,
                num_experts,
                in_features,
                out_features,
                expert_raw_bytes,
                expert_scales,
            },
            slot_capacity,
        )
    }

    pub fn stats(&self) -> OffloadSwitchLinearStats {
        self.inner.lock().unwrap().stats
    }

    pub fn slot_capacity(&self) -> usize {
        self.inner.lock().unwrap().slot_capacity
    }

    /// Evicts all resident expert mappings (used by optional `idle_release_secs` hooks).
    pub fn clear_slots(&self) {
        let mut st = self.inner.lock().unwrap();
        st.expert_to_slot.clear();
        st.slot_to_expert.fill(None);
        st.slot_last_used.fill(0);
    }

    fn install_expert(
        st: &mut OffloadSwitchLinearInner,
        expert_id: usize,
        slot: usize,
    ) -> Result<(), MlxError> {
        if expert_id >= st.num_experts {
            return Err(MlxError::InvalidArg(format!(
                "OffloadSwitchLinear expert_id {expert_id} >= num_experts {}",
                st.num_experts
            )));
        }
        let s = slot as i32;
        let e = expert_id as i32;
        match (&st.source, &mut st.pool) {
            (OffloadExpertSource::InMemoryDense { weight }, PhysicalSlotPool::Dense { weight_t, .. }) => {
                let slice_t = weight.slice_axis(0, e, e + 1)?.swapaxes(-1, -2)?;
                *weight_t = ops::slice_update_axis(weight_t, &slice_t, 0, s, s + 1)?;
            }
            (
                OffloadExpertSource::InMemoryQuantized {
                    weight: src_w,
                    scales: src_s,
                    biases: src_b,
                    global_scale: src_gs,
                    ..
                },
                PhysicalSlotPool::Quantized {
                    weight,
                    scales,
                    biases,
                    global_scale,
                    ..
                },
            ) => {
                let sw = src_w.slice_axis(0, e, e + 1)?;
                let ss = src_s.slice_axis(0, e, e + 1)?;
                *weight = ops::slice_update_axis(weight, &sw, 0, s, s + 1)?;
                *scales = ops::slice_update_axis(scales, &ss, 0, s, s + 1)?;
                if let (Some(sb), Some(dst_b)) = (src_b.as_ref(), biases.as_mut()) {
                    let slb = sb.slice_axis(0, e, e + 1)?;
                    *dst_b = ops::slice_update_axis(dst_b, &slb, 0, s, s + 1)?;
                }
                if let (Some(sg), Some(dst_g)) = (src_gs.as_ref(), global_scale.as_mut()) {
                    let slg = sg.slice_axis(0, e, e + 1)?;
                    *dst_g = ops::slice_update_axis(dst_g, &slg, 0, s, s + 1)?;
                }
            }
            (
                OffloadExpertSource::Safetensors {
                    weight_file,
                    weight_offset,
                    weight_expert_bytes,
                    weight_dtype,
                    weight_expert_shape,
                    scales_file,
                    scales_offset,
                    scales_expert_bytes,
                    scales_dtype,
                    scales_expert_shape,
                    biases_file,
                    biases_offset,
                    biases_expert_bytes,
                    biases_dtype,
                    biases_expert_shape,
                    ..
                },
                pool,
            ) => {
                let mut w_raw = vec![0u8; *weight_expert_bytes];
                weight_file.read_exact_at(
                    &mut w_raw,
                    weight_offset + (expert_id as u64) * (*weight_expert_bytes as u64),
                )?;
                let mut w_sh = vec![1i32];
                w_sh.extend_from_slice(weight_expert_shape);
                let w_arr = MlxArray::from_raw_bytes(&w_raw, &w_sh, *weight_dtype)?;
                match pool {
                    PhysicalSlotPool::Dense { weight_t, .. } => {
                        let wt = w_arr.swapaxes(-1, -2)?;
                        *weight_t = ops::slice_update_axis(weight_t, &wt, 0, s, s + 1)?;
                    }
                    PhysicalSlotPool::Quantized {
                        weight,
                        scales,
                        biases,
                        ..
                    } => {
                        let sf = scales_file.as_ref().ok_or_else(|| {
                            MlxError::InvalidArg("Safetensors quantized source missing scales_file".into())
                        })?;
                        let mut s_raw = vec![0u8; *scales_expert_bytes];
                        sf.read_exact_at(
                            &mut s_raw,
                            scales_offset + (expert_id as u64) * (*scales_expert_bytes as u64),
                        )?;
                        let mut s_sh = vec![1i32];
                        s_sh.extend_from_slice(scales_expert_shape);
                        let s_arr = MlxArray::from_raw_bytes(&s_raw, &s_sh, *scales_dtype)?;
                        *weight = ops::slice_update_axis(weight, &w_arr, 0, s, s + 1)?;
                        *scales = ops::slice_update_axis(scales, &s_arr, 0, s, s + 1)?;
                        if let (Some(bf), Some(dst_b)) = (biases_file.as_ref(), biases.as_mut()) {
                            let mut b_raw = vec![0u8; *biases_expert_bytes];
                            bf.read_exact_at(
                                &mut b_raw,
                                biases_offset + (expert_id as u64) * (*biases_expert_bytes as u64),
                            )?;
                            let mut b_sh = vec![1i32];
                            b_sh.extend_from_slice(biases_expert_shape);
                            let b_arr = MlxArray::from_raw_bytes(&b_raw, &b_sh, *biases_dtype)?;
                            *dst_b = ops::slice_update_axis(dst_b, &b_arr, 0, s, s + 1)?;
                        }
                    }
                    PhysicalSlotPool::Gguf { .. } => unreachable!(),
                }
            }
            (
                OffloadExpertSource::Gguf {
                    file,
                    file_offset,
                    ggml_type,
                    in_features,
                    out_features,
                    expert_raw_bytes,
                    expert_scales,
                    ..
                },
                PhysicalSlotPool::Gguf {
                    plane0,
                    plane1,
                    meta,
                    slot_scales,
                    ..
                },
            ) => {
                let mut raw = vec![0u8; *expert_raw_bytes as usize];
                let off = file_offset + (expert_id as u64) * (*expert_raw_bytes);
                file.read_exact_at(&mut raw, off)?;
                let nvfp4_scale = if *ggml_type == GgmlType::NVFP4 {
                    expert_scales.as_ref().and_then(|sc| sc.get(expert_id).copied())
                } else {
                    None
                };
                let (lin, _) = repack_raw_rows_to_mdgg_with_scale(
                    &raw,
                    *ggml_type,
                    *in_features,
                    *out_features,
                    MAX_GGUF_STAGING_BYTES,
                    nvfp4_scale,
                )?;
                let p0_e = lin.plane0.expand_dims(0)?;
                let meta_e = lin.meta.expand_dims(0)?;
                *plane0 = ops::slice_update_axis(plane0, &p0_e, 0, s, s + 1)?;
                *meta = ops::slice_update_axis(meta, &meta_e, 0, s, s + 1)?;
                if let (Some(src_p1), Some(dst_p1)) = (lin.plane1.as_ref(), plane1.as_mut()) {
                    let p1_e = src_p1.expand_dims(0)?;
                    *dst_p1 = ops::slice_update_axis(dst_p1, &p1_e, 0, s, s + 1)?;
                }
                if let (Some(src_s), Some(dst_s)) = (expert_scales.as_ref(), slot_scales.as_mut()) {
                    dst_s[slot] = src_s[expert_id];
                }
            }
            _ => {
                return Err(MlxError::InvalidArg(
                    "OffloadSwitchLinear source/pool variant mismatch".into(),
                ));
            }
        }
        Ok(())
    }

    fn ensure_chunk_experts(
        st: &mut OffloadSwitchLinearInner,
        chunk_experts: &[usize],
    ) -> Result<(), MlxError> {
        let protected: HashSet<usize> = chunk_experts.iter().copied().collect();
        let mut installed_any = false;
        for &eid in chunk_experts {
            st.tick = st.tick.wrapping_add(1);
            let now = st.tick;
            if let Some(&slot) = st.expert_to_slot.get(&eid) {
                st.slot_last_used[slot] = now;
                st.stats.slot_hits += 1;
                continue;
            }
            st.stats.slot_misses += 1;
            let chosen_slot = if let Some(free) = st.slot_to_expert.iter().position(|s| s.is_none())
            {
                free
            } else {
                let mut victim = None;
                let mut oldest = u64::MAX;
                for slot in 0..st.slot_capacity {
                    if let Some(prev_e) = st.slot_to_expert[slot]
                        && !protected.contains(&prev_e)
                        && st.slot_last_used[slot] < oldest
                    {
                        oldest = st.slot_last_used[slot];
                        victim = Some(slot);
                    }
                }
                let v = victim.ok_or_else(|| {
                    MlxError::InvalidArg(
                        "OffloadSwitchLinear chunk exceeds slot_capacity (no evictable slot)".into(),
                    )
                })?;
                if let Some(prev_e) = st.slot_to_expert[v].take() {
                    st.expert_to_slot.remove(&prev_e);
                    st.stats.slot_evictions += 1;
                }
                v
            };

            Self::install_expert(st, eid, chosen_slot)?;
            st.slot_to_expert[chosen_slot] = Some(eid);
            st.expert_to_slot.insert(eid, chosen_slot);
            st.slot_last_used[chosen_slot] = now;
            installed_any = true;
        }
        if installed_any {
            match &st.pool {
                PhysicalSlotPool::Dense { weight_t, .. } => eval(&[weight_t])?,
                PhysicalSlotPool::Quantized {
                    weight,
                    scales,
                    biases,
                    global_scale,
                    ..
                } => {
                    let mut to_eval: Vec<&MlxArray> = vec![weight, scales];
                    if let Some(b) = biases {
                        to_eval.push(b);
                    }
                    if let Some(g) = global_scale {
                        to_eval.push(g);
                    }
                    eval(&to_eval)?;
                }
                PhysicalSlotPool::Gguf {
                    plane0,
                    plane1,
                    meta,
                    ..
                } => {
                    let mut to_eval: Vec<&MlxArray> = vec![plane0, meta];
                    if let Some(p1) = plane1 {
                        to_eval.push(p1);
                    }
                    eval(&to_eval)?;
                }
            }
        }
        Ok(())
    }

    fn execute_chunk(
        pool: &PhysicalSlotPool,
        x_2d: &MlxArray,
        tok_ids: &[i32],
        slot_ids: &[i32],
    ) -> Result<MlxArray, MlxError> {
        let n = tok_ids.len() as i32;
        let in_dims = pool.in_dims() as i32;
        let out_dims = pool.out_dims() as i32;
        let tok_arr = MlxArray::from_slice_i32(tok_ids, &[n])?;
        let chunk_x_2d = ops::take_axis(x_2d, &tok_arr, 0)?;

        match pool {
            PhysicalSlotPool::Dense { weight_t, .. } => {
                let x_4d = chunk_x_2d.reshape(&[n, 1, 1, in_dims])?;
                let sl_arr = MlxArray::from_slice_i32(slot_ids, &[n, 1])?;
                let w_cast;
                let w_ref = if weight_t.dtype() == x_4d.dtype() {
                    weight_t
                } else {
                    w_cast = weight_t.astype(x_4d.dtype())?;
                    &w_cast
                };
                let y = ops::gather_mm(&x_4d, w_ref, None, Some(&sl_arr), false)?;
                y.reshape(&[n, out_dims])
            }
            PhysicalSlotPool::Quantized {
                weight,
                scales,
                biases,
                global_scale,
                group_size,
                bits,
                mode,
                ..
            } => {
                let x_4d = chunk_x_2d.reshape(&[n, 1, 1, in_dims])?;
                let sl_arr = MlxArray::from_slice_i32(slot_ids, &[n, 1])?;
                let gs_opt = if *mode == QuantMode::Nvfp4 {
                    global_scale.as_ref()
                } else {
                    None
                };
                let y = ops::gather_qmm_with_global_scale(
                    &x_4d,
                    weight,
                    scales,
                    biases.as_ref(),
                    None,
                    Some(&sl_arr),
                    true,
                    Some(*group_size),
                    Some(*bits),
                    mode.as_str(),
                    gs_opt,
                    false,
                )?;
                y.reshape(&[n, out_dims])
            }
            PhysicalSlotPool::Gguf {
                plane0,
                plane1,
                meta,
                fmt,
                in_features,
                out_features,
                slot_scales,
            } => {
                let p0_c = plane0.contiguous()?;
                let p1_c = match plane1 {
                    Some(p1) => Some(p1.contiguous()?),
                    None => None,
                };
                let meta_c = meta.contiguous()?;
                let mut to_eval: Vec<&MlxArray> = vec![&p0_c, &meta_c];
                if let Some(ref p1) = p1_c {
                    to_eval.push(p1);
                }
                eval(&to_eval)?;
                let p0_view = make_one_expert_view(&p0_c)?;
                let p1_view = match &p1_c {
                    Some(p1) => Some(make_one_expert_view(p1)?),
                    None => None,
                };
                let meta_view = make_one_expert_view(&meta_c)?;
                let groups = (*in_features / 32) as u64;
                let meta_units = groups / (fmt.meta_groups() as u64);
                let expert_scales = match slot_scales {
                    Some(sc) => {
                        let arr = MlxArray::from_slice_f32(sc, &[sc.len() as i32])?;
                        eval(&[&arr])?;
                        Some(arr)
                    }
                    None => None,
                };
                let slot_experts = GgufExperts {
                    plane0: p0_c,
                    plane1: p1_c,
                    meta: meta_c,
                    fmt: *fmt,
                    num_experts: plane0.dim(0) as usize,
                    in_features: *in_features,
                    out_features: *out_features,
                    one_expert_views: GgufOneExpertViews {
                        plane0_view: p0_view,
                        plane1_view: p1_view,
                        meta_view,
                        expert_stride_p0: (*out_features as u64) * groups * (fmt.plane0_bytes() as u64),
                        expert_stride_p1: (*out_features as u64) * groups * (fmt.plane1_bytes() as u64),
                        expert_stride_meta: (*out_features as u64)
                            * meta_units
                            * (fmt.meta_bytes() as u64),
                    },
                    expert_scales,
                };
                let sl_arr = MlxArray::from_slice_i32(slot_ids, &[n])?;
                let y = moe_gguf_switch_apply(&slot_experts, &chunk_x_2d, &sl_arr, false)?;
                y.reshape(&[n, out_dims])
            }
        }
    }

    pub fn apply(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        _sorted_indices: bool,
    ) -> Result<MlxArray, MlxError> {
        let idx_shape = indices.shape();
        let x_shape = x.shape();
        if idx_shape.is_empty() || x_shape.is_empty() {
            return Err(MlxError::ShapeMismatch(
                "OffloadSwitchLinear::apply expects non-scalar x and indices".into(),
            ));
        }
        let mut st = self.inner.lock().unwrap();
        let out_dims = st.pool.out_dims();
        let in_dims = st.pool.in_dims();
        let x_last = *x_shape.last().unwrap() as usize;
        if x_last != in_dims {
            return Err(MlxError::ShapeMismatch(format!(
                "OffloadSwitchLinear::apply x last dim {x_last} != in_dims {in_dims}"
            )));
        }

        let total_routes: usize = idx_shape.iter().map(|&d| d.max(0) as usize).product();
        let keep_inner_one = (x_shape.len() >= idx_shape.len() + 2
            && x_shape[x_shape.len() - 2] == 1)
            || (x_shape.len() == 3 && idx_shape.len() == 1 && x_shape[1] == 1);
        let mut target_shape = idx_shape.clone();
        if keep_inner_one {
            target_shape.push(1);
        }
        target_shape.push(out_dims as i32);
        if total_routes == 0 {
            return MlxArray::zeros(&target_shape, x.dtype());
        }

        let x_rows = x.size() / in_dims;
        if x_rows == 0 || !total_routes.is_multiple_of(x_rows) {
            return Err(MlxError::ShapeMismatch(format!(
                "OffloadSwitchLinear incompatible x_rows={x_rows} vs total_routes={total_routes}"
            )));
        }
        let repeat_k = total_routes / x_rows;

        let ids_flat = indices.flatten(0, -1)?.astype(Dtype::Int32)?;
        eval(&[&ids_flat])?;
        let ids = ids_flat.to_vec_i32()?;

        // Group route positions by logical expert ID.
        let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (pos, &raw_e) in ids.iter().enumerate() {
            if raw_e < 0 || (raw_e as usize) >= st.num_experts {
                return Err(MlxError::InvalidArg(format!(
                    "OffloadSwitchLinear route expert_id {raw_e} out of [0, {})",
                    st.num_experts
                )));
            }
            by_expert.entry(raw_e as usize).or_default().push(pos);
        }

        // Order resident experts first so hits execute before evictions.
        let mut resident_e = Vec::new();
        let mut missing_e = Vec::new();
        for &eid in by_expert.keys() {
            if st.expert_to_slot.contains_key(&eid) {
                resident_e.push(eid);
            } else {
                missing_e.push(eid);
            }
        }
        let mut ordered_experts = resident_e;
        ordered_experts.extend(missing_e);

        let x_2d = x.reshape(&[x_rows as i32, in_dims as i32])?;
        let cap = st.slot_capacity;
        let mut chunk_outs: Vec<MlxArray> = Vec::new();
        let mut concat_order: Vec<usize> = Vec::with_capacity(total_routes);

        for chunk_experts in ordered_experts.chunks(cap) {
            Self::ensure_chunk_experts(&mut st, chunk_experts)?;
            let mut tok_ids = Vec::new();
            let mut slot_ids = Vec::new();
            for &eid in chunk_experts {
                let slot = st.expert_to_slot[&eid] as i32;
                for &route_pos in &by_expert[&eid] {
                    tok_ids.push((route_pos / repeat_k) as i32);
                    slot_ids.push(slot);
                    concat_order.push(route_pos);
                }
            }
            let chunk_out = Self::execute_chunk(&st.pool, &x_2d, &tok_ids, &slot_ids)?;
            // HARD GPU SYNC BARRIER: materialize this chunk completely BEFORE the next
            // chunk can overwrite any physical slot in `st.pool`!
            eval(&[&chunk_out])?;
            st.stats.total_chunks += 1;
            st.stats.sync_barriers += 1;
            chunk_outs.push(chunk_out);
        }

        let merged = if chunk_outs.len() == 1 {
            chunk_outs.pop().unwrap()
        } else {
            let refs: Vec<&MlxArray> = chunk_outs.iter().collect();
            ops::concatenate(&refs, 0)?
        };
        let mut inverse = vec![0i32; total_routes];
        for (concat_idx, &orig_pos) in concat_order.iter().enumerate() {
            inverse[orig_pos] = concat_idx as i32;
        }
        let inv_arr = MlxArray::from_slice_i32(&inverse, &[total_routes as i32])?;
        let restored = ops::take_axis(&merged, &inv_arr, 0)?;
        restored.reshape(&target_shape)
    }
}

/// Stacked per-expert linear projection supporting dense (`gather_mm`),
/// MLX-quantized (`gather_qmm`), GGUF `MDGG0001` (`moe_gguf_nax`/`moe_gguf_base`),
/// chunked SSD/streaming [`OffloadSwitchLinear`], load-time fused `gate_up_proj`,
/// and verified 1-expert view binding.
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
    /// `oQh v1` Hadamard-rotated expert projection bank (`OqhSwitchLinear`).
    Oqh(OqhSwitchLinear),
    /// `oQh v2` FITQ 16x16 Trellis routed expert bank (`TrellisExperts`, gate_up + down).
    Trellis(TrellisExperts),
    /// Bounded-slot SSD/streaming MoE expert offload with unique-expert chunking & GPU sync barriers.
    Offload(OffloadSwitchLinear),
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
            Self::Oqh(o) => o.apply(x, indices, sorted_indices),
            Self::Trellis(_) => Err(MlxError::InvalidArg(
                "SwitchLinear::apply called directly on fused TrellisExperts; use SwitchGlu / TrellisExperts::forward_*"
                    .into(),
            )),
            Self::Offload(o) => o.apply(x, indices, sorted_indices),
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

    /// Wraps a fused `oQh v2` [`TrellisExperts`] bank (`gate_up` + `down`) as a [`SwitchGlu`].
    pub fn from_trellis_experts(experts: TrellisExperts) -> Self {
        Self {
            gate_proj: SwitchLinear::Trellis(experts),
            up_proj: SwitchLinear::FusedIntoGate,
            down_proj: SwitchLinear::FusedIntoGate,
        }
    }

    /// Returns the underlying [`TrellisExperts`] bank if this `SwitchGlu` is Trellis-backed.
    pub fn as_trellis_experts(&self) -> Option<&TrellisExperts> {
        match &self.gate_proj {
            SwitchLinear::Trellis(te) => Some(te),
            _ => None,
        }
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
        } else if let (SwitchLinear::Oqh(g), SwitchLinear::Oqh(u)) = (&self.gate_proj, &self.up_proj)
        {
            let gu = g.apply_pair(u, x, indices, sorted_indices)?;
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
        if let Some(te) = self.as_trellis_experts() {
            return te.forward_slots(x, indices);
        }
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
        if let Some(te) = self.as_trellis_experts() {
            return te.forward_weighted(x, indices, scores, None);
        }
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
    /// Optional fused `oQh v2` FITQ 16x16 [`TrellisMoE`] (routed + gated shared expert).
    pub trellis_moe: Option<TrellisMoE>,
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
            trellis_moe: None,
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
            trellis_moe: None,
        }
    }

    /// Wraps a fused `oQh v2` [`TrellisMoE`] (router + routed experts + gated shared expert).
    pub fn from_trellis_moe(trellis_moe: TrellisMoE) -> Self {
        let num_experts = trellis_moe.num_experts;
        let top_k = trellis_moe.top_k;
        let norm_topk_prob = trellis_moe.norm_topk_prob;
        let gate = trellis_moe.gate.clone();
        Self {
            num_experts,
            top_k,
            norm_topk_prob,
            gate,
            switch_mlp: SwitchGlu {
                gate_proj: SwitchLinear::FusedIntoGate,
                up_proj: SwitchLinear::FusedIntoGate,
                down_proj: SwitchLinear::FusedIntoGate,
            },
            shared_expert: None,
            shared_expert_gate: None,
            trellis_moe: Some(trellis_moe),
        }
    }

    /// Fuses `switch_mlp.{gate_proj, up_proj}` along `axis=1` and prepares
    /// verified 1-expert views for 2-launch decode/verify execution.
    pub fn fuse_gate_up(&mut self) -> Result<bool, MlxError> {
        if self.trellis_moe.is_some() {
            return Ok(true);
        }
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
        if let Some(ref tm) = self.trellis_moe {
            let (hidden, topk_indices) = tm.forward(x)?;
            return Ok(MoeOutput {
                hidden,
                topk_indices,
            });
        }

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
                gate_up_proj: None,
            }) => Some(MoeSharedExpertBundle {
                gate_proj: sg.into(),
                up_proj: su.into(),
                down_proj: sd.into(),
                shared_gate: self
                    .shared_expert_gate
                    .as_ref()
                    .map(|g| g as &dyn LinearProject),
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
                MaybeQuantizedLinear::Oqh(ol) => ol.forward(x)?,
                MaybeQuantizedLinear::Trellis(tl) => tl.forward(x)?,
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
            MaybeQuantizedLinear::Oqh(ol) => {
                let logits = ol.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
            MaybeQuantizedLinear::Trellis(tl) => {
                let logits = tl.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
        };

        // 1b. Standalone `TrellisExperts` (without fused shared expert)
        if let Some(te) = self.switch_mlp.as_trellis_experts() {
            let routed = te.forward_weighted(x, &indices, &weights, None)?;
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

/// Complete `oQh v2` FITQ 16x16 Trellis MoE block with router, gated `shared_expert`,
/// and SwiGLU activation (moved into Tier 3 `nn::moe` to break the `oqh` <-> `nn` cycle).
#[derive(Debug, Clone)]
pub struct TrellisMoE {
    pub gate: MaybeQuantizedLinear,
    pub shared_expert_gate: MaybeQuantizedLinear,
    pub top_k: i32,
    pub norm_topk_prob: bool,
    pub num_experts: i32,
    block: TrellisMoeBlock,
}

impl TrellisMoE {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        gate: MaybeQuantizedLinear,
        shared_expert_gate: MaybeQuantizedLinear,
        routed_gu: TrellisExpertStack,
        routed_dn: TrellisExpertStack,
        shared_gu: TrellisLinear,
        shared_dn: TrellisLinear,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<Self, MlxError> {
        let gw_arr = match &shared_expert_gate {
            MaybeQuantizedLinear::Dense(lin) => lin.weight.clone(),
            MaybeQuantizedLinear::Quantized(ql) => ql.dequantize(Some(Dtype::BFloat16))?,
            MaybeQuantizedLinear::Oqh(oqh) => oqh.dequantize()?,
            MaybeQuantizedLinear::Trellis(tl) => tl.dequantize_bf16()?,
            MaybeQuantizedLinear::Gguf(gl) => {
                return Err(MlxError::InvalidArg(format!(
                    "TrellisMoE shared_expert_gate does not support GGUF carrier ({}x{})",
                    gl.out_features(),
                    gl.in_features()
                )));
            }
        };
        let hidden = routed_gu.in_features;
        let inter = routed_dn.in_features;
        if shared_gu.out_features() != 2 * inter
            || shared_gu.in_features() != hidden
            || shared_dn.out_features() != hidden
            || shared_dn.in_features() != inter
        {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoE shared expert dimensions mismatch: shared_gu=[{}, {}], shared_dn=[{}, {}], expected gu=[{}, {}], dn=[{}, {}]",
                shared_gu.out_features(),
                shared_gu.in_features(),
                shared_dn.out_features(),
                shared_dn.in_features(),
                2 * inter,
                hidden,
                hidden,
                inter
            )));
        }
        if gw_arr.size() != hidden as usize {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoE shared_expert_gate size {} != hidden {hidden}",
                gw_arr.size()
            )));
        }
        if shared_gu.code() != shared_dn.code() {
            return Err(MlxError::InvalidArg(format!(
                "TrellisMoE requires matching shared gate_up ({:?}) and down ({:?}) codes",
                shared_gu.code(),
                shared_dn.code()
            )));
        }
        if shared_gu.rot_in() != routed_gu.rot_in || shared_dn.rot_in() != routed_dn.rot_in {
            return Err(MlxError::InvalidArg(format!(
                "TrellisMoE shared rot_in mismatch: shared=({}, {}), routed=({}, {})",
                shared_gu.rot_in(),
                shared_dn.rot_in(),
                routed_gu.rot_in,
                routed_dn.rot_in
            )));
        }
        let routed_isg_flat = routed_gu.tq_isign.reshape(&[-1])?;
        eval(&[shared_gu.isign_flat(), &routed_isg_flat])?;
        if shared_gu.isign_flat().to_vec_u32()? != routed_isg_flat.to_vec_u32()? {
            return Err(MlxError::InvalidArg(
                "TrellisMoE shared_gu.tq_isign must match routed_gu.tq_isign word-for-word".into(),
            ));
        }
        let shared = TrellisSharedBundle {
            gate_up_words: shared_gu.tq_words.clone(),
            gate_up_rscale: shared_gu.tq_rscale.clone(),
            gate_up_isign: shared_gu.tq_isign.clone(),
            gate_up_osign: shared_gu.tq_osign.clone(),
            down_words: shared_dn.tq_words.clone(),
            down_rscale: shared_dn.tq_rscale.clone(),
            down_osign: shared_dn.tq_osign.clone(),
            down_isign: shared_dn.tq_isign.clone(),
            gate_weight: gw_arr,
            shared_code: shared_gu.code(),
        };
        let num_experts = routed_gu.num_experts;
        let block = TrellisMoeBlock::new(
            &routed_gu,
            &routed_dn,
            Some(shared),
            top_k,
            TrellisActivation::SiLU,
        )?;
        Ok(Self {
            gate,
            shared_expert_gate,
            top_k,
            norm_topk_prob,
            num_experts,
            block,
        })
    }

    pub fn code(&self) -> TrellisCode {
        self.block.code()
    }

    pub fn shared_code(&self) -> TrellisCode {
        self.block.shared_code()
    }

    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a MlxArray>) {
        self.gate.collect_eval_arrays(out);
        self.shared_expert_gate.collect_eval_arrays(out);
        self.block.collect_eval_arrays(out);
    }

    pub fn eval_weights(&self) -> Result<(), MlxError> {
        let mut refs = Vec::with_capacity(24);
        self.collect_eval_arrays(&mut refs);
        eval(&refs)
    }

    /// Runs the full TrellisMoE block (router + routed experts + gated shared expert).
    /// Returns `(hidden, topk_indices)`.
    pub fn forward(&self, x: &MlxArray) -> Result<(MlxArray, MlxArray), MlxError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(MlxError::ShapeMismatch(format!(
                "TrellisMoE::forward expects 3D [B, L, H], got {shape:?}"
            )));
        }
        let m = shape[0] * shape[1];
        let (indices, weights) = match &self.gate {
            MaybeQuantizedLinear::Dense(lin) if lin.bias.is_none() && m <= 16 => {
                router_gemv_topk(x, &lin.weight, self.top_k, self.norm_topk_prob)?
            }
            other => {
                let logits = other.forward(x)?;
                router_softmax_topk(&logits, self.top_k, self.norm_topk_prob)?
            }
        };
        let hidden = self.forward_routed(x, &indices, &weights, None)?;
        Ok((hidden, indices))
    }

    /// Runs routed + gated shared Trellis experts given precomputed `(inds, scores)`
    /// and optional fused residual addition.
    pub fn forward_routed(
        &self,
        x: &MlxArray,
        inds: &MlxArray,
        scores: &MlxArray,
        residual: Option<&MlxArray>,
    ) -> Result<MlxArray, MlxError> {
        self.block.forward_weighted(x, inds, scores, residual)
    }
}
