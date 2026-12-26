use bytemuck::{Pod, Zeroable};

use super::{VSA_CUBE, VSA_TILE};
use crate::MetalError;
use crate::buffer::MetalBuffer;
use crate::device::{KernelBinding, MetalCommandStream, MetalContext};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawVsaParams {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    num_tiles: u32,
    prefix_tiles: u32,
    kept_video_tiles: u32,
    has_gate: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawFlashAttnParams {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawAttnNaxParams {
    tokens: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    causal: u32,
    head_major: u32,
    num_tiles: u32,
    has_gate: u32,
    scale: f32,
    scale_log2: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RawQkQuantParams {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    head_major: u32,
    apply_wht: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// ============================================================================
// Video Sparse Attention (VSA) — Full Pooled-QKV Coarse + Dynamic-K Fine + Gate
// ============================================================================

/// Precision of `Q, K, V, gate, output` tensors passed to VSA / FlashAttention kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsaAttentionDtype {
    F32,
    F16,
    Bf16,
}

/// 64-token VSA tiling plan aligned with `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VsaTilePlan {
    pub tile_starts: Vec<u32>,
    pub tile_lengths: Vec<u32>,
    pub prefix_tiles: usize,
    pub video_start: usize,
    pub video_order: Vec<usize>,
}

impl VsaTilePlan {
    /// Builds a VSA tiling plan from explicit non-video prefix segment lengths and a 3D video
    /// patch grid `[latent_frames, patch_rows, patch_cols]` grouped into `4x4x4` cubes.
    pub fn for_grid(
        prefix_segment_lengths: &[usize],
        latent_frames: usize,
        patch_rows: usize,
        patch_cols: usize,
    ) -> Self {
        let mut tile_starts = Vec::new();
        let mut tile_lengths = Vec::new();
        let mut cursor = 0usize;

        for &seg_len in prefix_segment_lengths {
            let seg_end = cursor + seg_len;
            let mut pos = cursor;
            while pos < seg_end {
                let len = (seg_end - pos).min(VSA_TILE);
                tile_starts.push(pos as u32);
                tile_lengths.push(len as u32);
                pos += len;
            }
            cursor = seg_end;
        }
        let prefix_tiles = tile_starts.len();
        let video_start = cursor;

        let mut video_order = Vec::with_capacity(latent_frames * patch_rows * patch_cols);
        for ft in (0..latent_frames).step_by(VSA_CUBE[0]) {
            for rt in (0..patch_rows).step_by(VSA_CUBE[1]) {
                for ct in (0..patch_cols).step_by(VSA_CUBE[2]) {
                    let before = video_order.len();
                    for f in ft..(ft + VSA_CUBE[0]).min(latent_frames) {
                        for r in rt..(rt + VSA_CUBE[1]).min(patch_rows) {
                            for c in ct..(ct + VSA_CUBE[2]).min(patch_cols) {
                                video_order.push((f * patch_rows + r) * patch_cols + c);
                            }
                        }
                    }
                    let len = video_order.len() - before;
                    tile_starts.push(cursor as u32);
                    tile_lengths.push(len as u32);
                    cursor += len;
                }
            }
        }

        Self {
            tile_starts,
            tile_lengths,
            prefix_tiles,
            video_start,
            video_order,
        }
    }

    /// Builds a VSA tiling plan directly from contiguous tile lengths (`<= 64` each).
    pub fn from_tile_lengths(prefix_tiles: usize, tile_lengths: &[usize]) -> Result<Self, MetalError> {
        if prefix_tiles > tile_lengths.len() {
            return Err(MetalError::InvalidShape(format!(
                "prefix_tiles ({prefix_tiles}) exceeds total tiles ({})",
                tile_lengths.len()
            )));
        }
        let mut tile_starts = Vec::with_capacity(tile_lengths.len());
        let mut lens_u32 = Vec::with_capacity(tile_lengths.len());
        let mut cursor = 0usize;
        let mut video_start = 0usize;
        for (i, &len) in tile_lengths.iter().enumerate() {
            if len == 0 || len > VSA_TILE {
                return Err(MetalError::InvalidShape(format!(
                    "VSA tile {i} has length {len}, expected 1..={VSA_TILE}"
                )));
            }
            if i == prefix_tiles {
                video_start = cursor;
            }
            tile_starts.push(cursor as u32);
            lens_u32.push(len as u32);
            cursor += len;
        }
        if prefix_tiles == tile_lengths.len() {
            video_start = cursor;
        }
        let video_tokens = cursor - video_start;
        Ok(Self {
            tile_starts,
            tile_lengths: lens_u32,
            prefix_tiles,
            video_start,
            video_order: (0..video_tokens).collect(),
        })
    }

    pub fn num_tiles(&self) -> usize {
        self.tile_starts.len()
    }

    pub fn num_video_tiles(&self) -> usize {
        self.num_tiles() - self.prefix_tiles
    }

    pub fn total_tokens(&self) -> usize {
        self.tile_lengths.iter().map(|&l| l as usize).sum()
    }

    /// Dynamic video key tile count: `K = ceil((1.0 - sparsity) * num_video_tiles).clamp(1, num_video_tiles)`.
    pub fn kept_video_tiles(&self, sparsity: f64) -> usize {
        let tiles = self.num_video_tiles();
        if tiles == 0 {
            return 0;
        }
        (((1.0 - sparsity) * tiles as f64).ceil() as usize).clamp(1, tiles)
    }

    /// Reorders video rows `[num_video_tokens, width]` from raster order into 4x4x4 cube order.
    pub fn reorder_video<T: Copy>(&self, rows: &[T], width: usize) -> Vec<T> {
        assert_eq!(rows.len(), self.video_order.len() * width);
        self.video_order
            .iter()
            .flat_map(|&idx| rows[idx * width..(idx + 1) * width].iter().copied())
            .collect()
    }

    /// Restores video rows `[num_video_tokens, width]` from 4x4x4 cube order back to raster order.
    pub fn restore_video<T: Copy + Default>(&self, rows: &[T], width: usize) -> Vec<T> {
        assert_eq!(rows.len(), self.video_order.len() * width);
        let mut out = vec![T::default(); rows.len()];
        for (pos, &idx) in self.video_order.iter().enumerate() {
            out[idx * width..(idx + 1) * width]
                .copy_from_slice(&rows[pos * width..(pos + 1) * width]);
        }
        out
    }
}

/// Reusable GPU scratch buffers for [`vsa_attention_forward`].
pub struct VsaScratch {
    pub tile_starts: MetalBuffer,
    pub tile_lengths: MetalBuffer,
    pub pooled_qkv: MetalBuffer,
    pub coarse_out: MetalBuffer,
    pub selected_tiles: MetalBuffer,
    pub num_tiles: usize,
    pub heads: usize,
    pub head_dim: usize,
    plan_tile_starts: Vec<u32>,
    plan_tile_lengths: Vec<u32>,
}

impl VsaScratch {
    pub fn new(
        ctx: &MetalContext,
        plan: &VsaTilePlan,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, MetalError> {
        let num_tiles = plan.num_tiles();
        if num_tiles == 0 || heads == 0 || head_dim == 0 {
            return Err(MetalError::InvalidShape(
                "VsaScratch dimensions must be positive".to_string(),
            ));
        }
        if num_tiles > 4096 {
            return Err(MetalError::InvalidShape(format!(
                "VSA num_tiles {num_tiles} exceeds threadgroup score cache limit 4096"
            )));
        }
        let tile_starts = ctx.buffer_from_slice(&plan.tile_starts)?;
        let tile_lengths = ctx.buffer_from_slice(&plan.tile_lengths)?;
        let pooled_elems = 3 * num_tiles * heads * head_dim;
        let coarse_elems = num_tiles * heads * head_dim;
        let select_elems = heads * num_tiles * (num_tiles + 1);

        let pooled_qkv = ctx.alloc_private(pooled_elems * std::mem::size_of::<f32>())?;
        let coarse_out = ctx.alloc_private(coarse_elems * std::mem::size_of::<f32>())?;
        let selected_tiles = ctx.alloc_private(select_elems * std::mem::size_of::<u32>())?;

        Ok(Self {
            tile_starts,
            tile_lengths,
            pooled_qkv,
            coarse_out,
            selected_tiles,
            num_tiles,
            heads,
            head_dim,
            plan_tile_starts: plan.tile_starts.clone(),
            plan_tile_lengths: plan.tile_lengths.clone(),
        })
    }

    /// Returns `true` iff this scratch's GPU `tile_starts` / `tile_lengths` metadata and shape
    /// match `plan`, `heads`, and `head_dim` element-for-element.
    pub fn matches_plan(&self, plan: &VsaTilePlan, heads: usize, head_dim: usize) -> bool {
        self.num_tiles == plan.num_tiles()
            && self.heads == heads
            && self.head_dim == head_dim
            && self.plan_tile_starts == plan.tile_starts
            && self.plan_tile_lengths == plan.tile_lengths
    }
}

#[allow(clippy::too_many_arguments)]
fn vsa_attention_impl(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    dtype: VsaAttentionDtype,
    head_major: bool,
    force_m31: bool,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    let tokens = plan.total_tokens();
    let num_tiles = plan.num_tiles();
    if tokens == 0 || num_tiles == 0 || heads == 0 || head_dim == 0 {
        return Err(MetalError::InvalidShape(
            "VSA dimensions must be positive".to_string(),
        ));
    }
    if head_dim > 256 {
        return Err(MetalError::InvalidShape(format!(
            "VSA head_dim {head_dim} exceeds maximum supported 256"
        )));
    }
    if num_tiles > 4096 {
        return Err(MetalError::InvalidShape(format!(
            "VSA num_tiles {num_tiles} exceeds threadgroup score cache limit 4096"
        )));
    }

    let owned_scratch;
    let sc = match scratch {
        Some(existing) if existing.matches_plan(plan, heads, head_dim) => existing,
        _ => {
            owned_scratch = VsaScratch::new(stream.context(), plan, heads, head_dim)?;
            &owned_scratch
        }
    };

    let kept = plan.kept_video_tiles(sparsity);
    let params = RawVsaParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        num_tiles: num_tiles as u32,
        prefix_tiles: plan.prefix_tiles as u32,
        kept_video_tiles: kept as u32,
        has_gate: u32::from(gate.is_some()),
        scale,
    };

    let pool_kernel = match (dtype, head_major) {
        (VsaAttentionDtype::F32, false) => "vsa_pool_qkv_f32",
        (VsaAttentionDtype::F16, false) => "vsa_pool_qkv_f16",
        (VsaAttentionDtype::Bf16, false) => "vsa_pool_qkv_bf16",
        (VsaAttentionDtype::F32, true) => "vsa_pool_qkv_hm_f32",
        (VsaAttentionDtype::F16, true) => "vsa_pool_qkv_hm_f16",
        (VsaAttentionDtype::Bf16, true) => "vsa_pool_qkv_hm_bf16",
    };

    // Stage 1: Simultaneously 4-wide vectorized mean-pool Q, K, V over each tile.
    let pool_bindings = [
        KernelBinding::Buffer {
            buffer: query,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: &sc.pooled_qkv,
            offset: 0,
            index: 5,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 6,
        },
    ];
    let grid_d4 = (head_dim as u32).div_ceil(4);
    let tpg_x = grid_d4.min(128);
    stream.dispatch_threads(
        pool_kernel,
        false,
        &pool_bindings,
        None,
        (grid_d4, heads as u32, num_tiles as u32),
        (tpg_x, 1, 1),
    )?;

    // Stage 2: Coarse block scores + O(32 * T / 256) 32-bit Radix Top-K + softmax(S_coarse)*V_pool.
    let coarse_bindings = [
        KernelBinding::Buffer {
            buffer: &sc.pooled_qkv,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    let tg_scores_bytes = num_tiles * std::mem::size_of::<f32>();
    stream.dispatch_threadgroups(
        "vsa_coarse_select",
        false,
        &coarse_bindings,
        Some((tg_scores_bytes, 0)),
        (heads as u32, num_tiles as u32, 1),
        (256, 1, 1), // 8 SIMD-groups for 32-bit Radix Top-K
    )?;

    // Stage 3: Token-level fine sparse attention + fused `gate * broadcast(coarse_out)`.
    let gate_buf = gate.unwrap_or(output);
    let max_tile_len = plan.tile_lengths.iter().copied().max().unwrap_or(1);
    let use_nax = !force_m31
        && stream.context().has_metal4_nax()
        && stream.context().has_nax_library()
        && (head_dim == 64 || head_dim == 128);

    if use_nax {
        let fine_kernel = match (dtype, head_dim) {
            (VsaAttentionDtype::F16, 64) => "vsa_fine_nax_f16_d64",
            (VsaAttentionDtype::F16, 128) => "vsa_fine_nax_f16_d128",
            (VsaAttentionDtype::Bf16, 64) => "vsa_fine_nax_bf16_d64",
            (VsaAttentionDtype::Bf16, 128) => "vsa_fine_nax_bf16_d128",
            (VsaAttentionDtype::F32, 64) => "vsa_fine_nax_f32_d64",
            (VsaAttentionDtype::F32, 128) => "vsa_fine_nax_f32_d128",
            _ => unreachable!(),
        };
        let nax_params = RawAttnNaxParams {
            tokens: tokens as u32,
            q_heads: heads as u32,
            kv_heads: heads as u32,
            head_dim: head_dim as u32,
            causal: 0,
            head_major: u32::from(head_major),
            num_tiles: num_tiles as u32,
            has_gate: u32::from(gate.is_some()),
            scale,
            scale_log2: scale * std::f32::consts::LOG2_E,
            pad0: 0,
            pad1: 0,
        };
        let fine_bindings = [
            KernelBinding::Buffer {
                buffer: query,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: key,
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: value,
                offset: 0,
                index: 2,
            },
            KernelBinding::Buffer {
                buffer: gate_buf,
                offset: 0,
                index: 3,
            },
            KernelBinding::Buffer {
                buffer: &sc.coarse_out,
                offset: 0,
                index: 4,
            },
            KernelBinding::Buffer {
                buffer: &sc.tile_starts,
                offset: 0,
                index: 5,
            },
            KernelBinding::Buffer {
                buffer: &sc.tile_lengths,
                offset: 0,
                index: 6,
            },
            KernelBinding::Buffer {
                buffer: &sc.selected_tiles,
                offset: 0,
                index: 7,
            },
            KernelBinding::Buffer {
                buffer: output,
                offset: 0,
                index: 8,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&nax_params),
                index: 9,
            },
        ];
        let q_groups = max_tile_len.div_ceil(64);
        return stream.dispatch_threadgroups(
            fine_kernel,
            true,
            &fine_bindings,
            None,
            (q_groups, num_tiles as u32, heads as u32),
            (128, 1, 1), // 4 SIMD-groups (BQ = 64 via 16x16 NAX fragments)
        );
    }

    if head_major {
        return Err(MetalError::InvalidShape(format!(
            "head-major VSA fine attention requires Metal 4 NAX with head_dim 64 or 128 (got {head_dim})"
        )));
    }

    let (fine_kernel, bq, threads_per_tg): (&str, u32, u32) = match (dtype, head_dim) {
        (VsaAttentionDtype::F32, 1..=64) => ("vsa_fine_fuse_f32_d64", 64, 256),
        (VsaAttentionDtype::F32, 65..=128) => ("vsa_fine_fuse_f32_d128", 64, 256),
        (VsaAttentionDtype::F32, _) => ("vsa_fine_fuse_f32_d256", 32, 128),
        (VsaAttentionDtype::F16, 1..=64) => ("vsa_fine_fuse_f16_d64", 64, 256),
        (VsaAttentionDtype::F16, 65..=128) => ("vsa_fine_fuse_f16_d128", 64, 256),
        (VsaAttentionDtype::F16, _) => ("vsa_fine_fuse_f16_d256", 32, 128),
        (VsaAttentionDtype::Bf16, 1..=64) => ("vsa_fine_fuse_bf16_d64", 64, 256),
        (VsaAttentionDtype::Bf16, 65..=128) => ("vsa_fine_fuse_bf16_d128", 64, 256),
        (VsaAttentionDtype::Bf16, _) => ("vsa_fine_fuse_bf16_d256", 32, 128),
    };
    let fine_bindings = [
        KernelBinding::Buffer {
            buffer: query,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 8,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 9,
        },
    ];
    let q_groups = max_tile_len.div_ceil(bq);
    stream.dispatch_threadgroups(
        fine_kernel,
        false,
        &fine_bindings,
        None,
        (q_groups, num_tiles as u32, heads as u32),
        (threads_per_tg, 1, 1),
    )
}

/// Full exact VSA attention forward pass on F32 tensors (`[tokens, heads, head_dim]`).
/// Automatically dispatches Metal 4 NAX (`rumlx_nax::mma`) on M5/M6 and probed M1–M4 devices,
/// with zero-matmul direct-register Metal 3.1 fallback.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        VsaAttentionDtype::F32,
        false,
        false,
        scratch,
    )
}

/// FP16 variant of [`vsa_attention_forward`] (auto-selects Metal 4 NAX or upgraded Metal 3.1).
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_f16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        VsaAttentionDtype::F16,
        false,
        false,
        scratch,
    )
}

/// BF16 variant of [`vsa_attention_forward`] for production FastH3 DiT execution.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_bf16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        VsaAttentionDtype::Bf16,
        false,
        false,
        scratch,
    )
}

/// Head-major `[heads, tokens, head_dim]` VSA forward pass (zero-transpose consumer of
/// [`crate::qkv_int8_split_qknorm_rope`] with `head_major = true`).
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_head_major(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    dtype: VsaAttentionDtype,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        dtype,
        true,
        false,
        scratch,
    )
}

/// Explicitly runs the upgraded Metal 3.1 (`simdgroup_half8x8`, zero-matmul register scaling)
/// VSA path (useful for fallback verification and M3.1 vs NAX A/B benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_m31(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    dtype: VsaAttentionDtype,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    vsa_attention_impl(
        stream,
        query,
        key,
        value,
        gate,
        output,
        plan,
        heads,
        head_dim,
        scale,
        sparsity,
        dtype,
        false,
        true,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn flash_attention_core(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    dtype: VsaAttentionDtype,
    causal: bool,
    head_major: bool,
    force_m31: bool,
) -> Result<(), MetalError> {
    if tokens == 0 || q_heads == 0 || kv_heads == 0 || head_dim == 0 {
        return Err(MetalError::InvalidShape(
            "FlashAttention dimensions must be positive".to_string(),
        ));
    }
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(MetalError::InvalidShape(format!(
            "GQA requires q_heads ({q_heads}) to be divisible by kv_heads ({kv_heads})"
        )));
    }
    if head_dim > 256 {
        return Err(MetalError::InvalidShape(format!(
            "FlashAttention head_dim {head_dim} exceeds maximum supported 256"
        )));
    }

    let use_nax = !force_m31
        && stream.context().has_metal4_nax()
        && stream.context().has_nax_library()
        && (head_dim == 64 || head_dim == 128);

    if use_nax {
        let kernel_name = match (dtype, head_dim) {
            (VsaAttentionDtype::F16, 64) => "flash_attn_dense_nax_f16_d64",
            (VsaAttentionDtype::F16, 128) => "flash_attn_dense_nax_f16_d128",
            (VsaAttentionDtype::Bf16, 64) => "flash_attn_dense_nax_bf16_d64",
            (VsaAttentionDtype::Bf16, 128) => "flash_attn_dense_nax_bf16_d128",
            (VsaAttentionDtype::F32, 64) => "flash_attn_dense_nax_f32_d64",
            (VsaAttentionDtype::F32, 128) => "flash_attn_dense_nax_f32_d128",
            _ => unreachable!(),
        };
        let params = RawAttnNaxParams {
            tokens: tokens as u32,
            q_heads: q_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            causal: u32::from(causal),
            head_major: u32::from(head_major),
            num_tiles: 0,
            has_gate: 0,
            scale,
            scale_log2: scale * std::f32::consts::LOG2_E,
            pad0: 0,
            pad1: 0,
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: query,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: key,
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: value,
                offset: 0,
                index: 2,
            },
            KernelBinding::Buffer {
                buffer: output,
                offset: 0,
                index: 3,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&params),
                index: 4,
            },
        ];
        let q_groups = (tokens as u32).div_ceil(64);
        return stream.dispatch_threadgroups(
            kernel_name,
            true,
            &bindings,
            None,
            (q_groups, q_heads as u32, 1),
            (128, 1, 1),
        );
    }

    if causal || q_heads != kv_heads || head_major {
        let (kernel_name, bq, threads_per_tg): (&str, u32, u32) = match (dtype, head_dim) {
            (VsaAttentionDtype::F32, 1..=64) => ("causal_gqa_attn_f32_d64", 64, 256),
            (VsaAttentionDtype::F32, 65..=128) => ("causal_gqa_attn_f32_d128", 64, 256),
            (VsaAttentionDtype::F32, _) => ("causal_gqa_attn_f32_d256", 32, 128),
            (VsaAttentionDtype::F16, 1..=64) => ("causal_gqa_attn_f16_d64", 64, 256),
            (VsaAttentionDtype::F16, 65..=128) => ("causal_gqa_attn_f16_d128", 64, 256),
            (VsaAttentionDtype::F16, _) => ("causal_gqa_attn_f16_d256", 32, 128),
            (VsaAttentionDtype::Bf16, 1..=64) => ("causal_gqa_attn_bf16_d64", 64, 256),
            (VsaAttentionDtype::Bf16, 65..=128) => ("causal_gqa_attn_bf16_d128", 64, 256),
            (VsaAttentionDtype::Bf16, _) => ("causal_gqa_attn_bf16_d256", 32, 128),
        };
        let params = RawAttnNaxParams {
            tokens: tokens as u32,
            q_heads: q_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            causal: u32::from(causal),
            head_major: u32::from(head_major),
            num_tiles: 0,
            has_gate: 0,
            scale,
            scale_log2: scale * std::f32::consts::LOG2_E,
            pad0: 0,
            pad1: 0,
        };
        let bindings = [
            KernelBinding::Buffer {
                buffer: query,
                offset: 0,
                index: 0,
            },
            KernelBinding::Buffer {
                buffer: key,
                offset: 0,
                index: 1,
            },
            KernelBinding::Buffer {
                buffer: value,
                offset: 0,
                index: 2,
            },
            KernelBinding::Buffer {
                buffer: output,
                offset: 0,
                index: 3,
            },
            KernelBinding::Bytes {
                data: bytemuck::bytes_of(&params),
                index: 4,
            },
        ];
        let q_groups = (tokens as u32).div_ceil(bq);
        return stream.dispatch_threadgroups(
            kernel_name,
            false,
            &bindings,
            None,
            (q_groups, q_heads as u32, 1),
            (threads_per_tg, 1, 1),
        );
    }

    let (kernel_name, bq, threads_per_tg): (&str, u32, u32) = match (dtype, head_dim) {
        (VsaAttentionDtype::F32, 1..=64) => ("flash_attn_dense_f32_d64", 64, 256),
        (VsaAttentionDtype::F32, 65..=128) => ("flash_attn_dense_f32_d128", 64, 256),
        (VsaAttentionDtype::F32, _) => ("flash_attn_dense_f32_d256", 32, 128),
        (VsaAttentionDtype::F16, 1..=64) => ("flash_attn_dense_f16_d64", 64, 256),
        (VsaAttentionDtype::F16, 65..=128) => ("flash_attn_dense_f16_d128", 64, 256),
        (VsaAttentionDtype::F16, _) => ("flash_attn_dense_f16_d256", 32, 128),
        (VsaAttentionDtype::Bf16, 1..=64) => ("flash_attn_dense_bf16_d64", 64, 256),
        (VsaAttentionDtype::Bf16, 65..=128) => ("flash_attn_dense_bf16_d128", 64, 256),
        (VsaAttentionDtype::Bf16, _) => ("flash_attn_dense_bf16_d256", 32, 128),
    };
    let params = RawFlashAttnParams {
        tokens: tokens as u32,
        heads: q_heads as u32,
        head_dim: head_dim as u32,
        scale,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: query,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 4,
        },
    ];
    let q_groups = (tokens as u32).div_ceil(bq);
    stream.dispatch_threadgroups(
        kernel_name,
        false,
        &bindings,
        None,
        (q_groups, q_heads as u32, 1),
        (threads_per_tg, 1, 1),
    )
}

/// Independent Dense FlashAttention on FP16 tensors (`[tokens, heads, head_dim]`).
/// Auto-dispatches Metal 4 NAX (`rumlx_nax::mma`) when available, else upgraded Metal 3.1.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_f16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::F16,
        false,
        false,
        false,
    )
}

/// Independent Dense FlashAttention on BF16 tensors (`[tokens, heads, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_bf16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::Bf16,
        false,
        false,
        false,
    )
}

/// Independent Dense FlashAttention on F32 tensors (`[tokens, heads, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_f32(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream,
        query,
        key,
        value,
        output,
        tokens,
        heads,
        heads,
        head_dim,
        scale,
        VsaAttentionDtype::F32,
        false,
        false,
        false,
    )
}

/// Dense FlashAttention supporting explicit layout (`head_major = [H, T, D]` or token-major
/// `[T, H, D]`) and optional causal mask.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_with_layout(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    dtype: VsaAttentionDtype,
    causal: bool,
    head_major: bool,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream, query, key, value, output, tokens, heads, heads, head_dim, scale, dtype, causal,
        head_major, false,
    )
}

/// Explicitly runs the upgraded Metal 3.1 Dense FlashAttention kernel (for fallback & A/B testing).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_m31(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    dtype: VsaAttentionDtype,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream, query, key, value, output, tokens, heads, heads, head_dim, scale, dtype, false,
        false, true,
    )
}

/// Full-GPU Causal GQA Attention (P0-6: Qwen3-VL-32B 64Q / 8KV TextEncoder).
/// Automatically dispatches Metal 4 NAX (`head_dim == 64 || 128`) with Metal 3.1 fallback.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    dtype: VsaAttentionDtype,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    head_major: bool,
) -> Result<(), MetalError> {
    flash_attention_core(
        stream, query, key, value, output, tokens, q_heads, kv_heads, head_dim, scale, dtype, true,
        head_major, false,
    )
}

/// FP16 convenience wrapper for [`causal_gqa_attention`] (token-major `[T, H, D]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_f16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    causal_gqa_attention(
        stream,
        query,
        key,
        value,
        output,
        VsaAttentionDtype::F16,
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        scale,
        false,
    )
}

/// BF16 convenience wrapper for [`causal_gqa_attention`] (token-major `[T, H, D]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_bf16(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    causal_gqa_attention(
        stream,
        query,
        key,
        value,
        output,
        VsaAttentionDtype::Bf16,
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        scale,
        false,
    )
}

/// F32 convenience wrapper for [`causal_gqa_attention`] (token-major `[T, H, D]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_f32(
    stream: &mut MetalCommandStream,
    query: &MetalBuffer,
    key: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    causal_gqa_attention(
        stream,
        query,
        key,
        value,
        output,
        VsaAttentionDtype::F32,
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        scale,
        false,
    )
}

/// Quantizes `Q` or `K` per `(token, head)` to symmetric INT8 + FP32 scale, with optional
/// orthonormal 64-pt / 128-pt Sylvester WHT smoothing (`apply_wht = true`), feeding
/// [`flash_attention_dense_qk8`] and [`vsa_attention_forward_qk8`] (P0-2).
#[allow(clippy::too_many_arguments)]
pub fn quantize_qk_int8(
    stream: &mut MetalCommandStream,
    src: &MetalBuffer,
    dtype: VsaAttentionDtype,
    out_i8: &MetalBuffer,
    out_scales: &MetalBuffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    head_major: bool,
    apply_wht: bool,
) -> Result<(), MetalError> {
    if tokens == 0 || heads == 0 || head_dim == 0 {
        return Ok(());
    }
    let params = RawQkQuantParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        head_major: u32::from(head_major),
        apply_wht: u32::from(apply_wht),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let kernel_name = match dtype {
        VsaAttentionDtype::F32 => "quantize_qk_int8_f32",
        VsaAttentionDtype::Bf16 => "quantize_qk_int8_bf16",
        VsaAttentionDtype::F16 => "quantize_qk_int8_f16",
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: src,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: out_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: out_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 3,
        },
    ];
    stream.dispatch_threadgroups(
        kernel_name,
        false,
        &bindings,
        None,
        (tokens as u32, heads as u32, 1),
        (32, 1, 1),
    )
}

/// INT8 QK quantized Metal 4 NAX Dense / Causal GQA FlashAttention (`rumlx_nax.metallib`, P0-2).
/// Doubles QK^T NAX MAC throughput & cuts K threadgroup bandwidth in half (`BK = 64` for `D = 128`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_dense_qk8(
    stream: &mut MetalCommandStream,
    q_i8: &MetalBuffer,
    k_i8: &MetalBuffer,
    q_scales: &MetalBuffer,
    k_scales: &MetalBuffer,
    value: &MetalBuffer,
    output: &MetalBuffer,
    dtype: VsaAttentionDtype,
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    head_major: bool,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    if head_dim != 64 && head_dim != 128 {
        return Err(MetalError::InvalidShape(format!(
            "flash_attention_dense_qk8 requires head_dim 64 or 128, got {head_dim}"
        )));
    }
    if tokens == 0 || q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(MetalError::InvalidShape(
            "invalid flash_attention_dense_qk8 dimensions".to_string(),
        ));
    }
    let kernel_name = match (dtype, head_dim) {
        (VsaAttentionDtype::F16, 64) => "flash_attn_dense_nax_qk8_f16_d64",
        (VsaAttentionDtype::F16, 128) => "flash_attn_dense_nax_qk8_f16_d128",
        (VsaAttentionDtype::Bf16, 64) => "flash_attn_dense_nax_qk8_bf16_d64",
        (VsaAttentionDtype::Bf16, 128) => "flash_attn_dense_nax_qk8_bf16_d128",
        (VsaAttentionDtype::F32, 64) => "flash_attn_dense_nax_qk8_f32_d64",
        (VsaAttentionDtype::F32, 128) => "flash_attn_dense_nax_qk8_f32_d128",
        _ => unreachable!(),
    };
    let params = RawAttnNaxParams {
        tokens: tokens as u32,
        q_heads: q_heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: head_dim as u32,
        causal: u32::from(causal),
        head_major: u32::from(head_major),
        num_tiles: 0,
        has_gate: 0,
        scale,
        scale_log2: scale * std::f32::consts::LOG2_E,
        pad0: 0,
        pad1: 0,
    };
    let bindings = [
        KernelBinding::Buffer {
            buffer: q_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: k_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: q_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: k_scales,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 5,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&params),
            index: 6,
        },
    ];
    stream.dispatch_threadgroups(
        kernel_name,
        true,
        &bindings,
        None,
        ((tokens as u32).div_ceil(64), q_heads as u32, 1),
        (128, 1, 1),
    )
}

/// INT8 QK quantized Metal 4 NAX VSA attention (`rumlx_nax.metallib`, P0-2):
/// runs float QKV pooling + 32-bit Radix Top-K coarse selection, then INT8 QK NAX fine attention.
#[allow(clippy::too_many_arguments)]
pub fn vsa_attention_forward_qk8(
    stream: &mut MetalCommandStream,
    query_float: &MetalBuffer,
    key_float: &MetalBuffer,
    q_i8: &MetalBuffer,
    k_i8: &MetalBuffer,
    q_scales: &MetalBuffer,
    k_scales: &MetalBuffer,
    value: &MetalBuffer,
    gate: Option<&MetalBuffer>,
    output: &MetalBuffer,
    plan: &VsaTilePlan,
    heads: usize,
    head_dim: usize,
    scale: f32,
    sparsity: f64,
    dtype: VsaAttentionDtype,
    head_major: bool,
    scratch: Option<&VsaScratch>,
) -> Result<(), MetalError> {
    if !stream.context().has_metal4_nax() || !stream.context().has_nax_library() {
        return Err(MetalError::NaxUnsupported(
            stream.context().device_info().name.clone(),
        ));
    }
    let tokens = plan.total_tokens();
    let num_tiles = plan.num_tiles();
    if head_dim != 64 && head_dim != 128 {
        return Err(MetalError::InvalidShape(format!(
            "vsa_attention_forward_qk8 requires head_dim 64 or 128, got {head_dim}"
        )));
    }
    if tokens == 0 || num_tiles == 0 || heads == 0 || num_tiles > 4096 {
        return Err(MetalError::InvalidShape(
            "invalid vsa_attention_forward_qk8 dimensions".to_string(),
        ));
    }

    let owned_scratch;
    let sc = match scratch {
        Some(existing) if existing.matches_plan(plan, heads, head_dim) => existing,
        _ => {
            owned_scratch = VsaScratch::new(stream.context(), plan, heads, head_dim)?;
            &owned_scratch
        }
    };

    let kept = plan.kept_video_tiles(sparsity);
    let vsa_params = RawVsaParams {
        tokens: tokens as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        num_tiles: num_tiles as u32,
        prefix_tiles: plan.prefix_tiles as u32,
        kept_video_tiles: kept as u32,
        has_gate: u32::from(gate.is_some()),
        scale,
    };

    let pool_kernel = match (dtype, head_major) {
        (VsaAttentionDtype::F32, false) => "vsa_pool_qkv_f32",
        (VsaAttentionDtype::F16, false) => "vsa_pool_qkv_f16",
        (VsaAttentionDtype::Bf16, false) => "vsa_pool_qkv_bf16",
        (VsaAttentionDtype::F32, true) => "vsa_pool_qkv_hm_f32",
        (VsaAttentionDtype::F16, true) => "vsa_pool_qkv_hm_f16",
        (VsaAttentionDtype::Bf16, true) => "vsa_pool_qkv_hm_bf16",
    };
    let pool_bindings = [
        KernelBinding::Buffer {
            buffer: query_float,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: key_float,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: &sc.pooled_qkv,
            offset: 0,
            index: 5,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&vsa_params),
            index: 6,
        },
    ];
    let grid_d4 = (head_dim as u32).div_ceil(4);
    stream.dispatch_threads(
        pool_kernel,
        false,
        &pool_bindings,
        None,
        (grid_d4, heads as u32, num_tiles as u32),
        (grid_d4.min(128), 1, 1),
    )?;

    let coarse_bindings = [
        KernelBinding::Buffer {
            buffer: &sc.pooled_qkv,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 3,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&vsa_params),
            index: 4,
        },
    ];
    stream.dispatch_threadgroups(
        "vsa_coarse_select",
        false,
        &coarse_bindings,
        Some((num_tiles * std::mem::size_of::<f32>(), 0)),
        (heads as u32, num_tiles as u32, 1),
        (256, 1, 1),
    )?;

    let fine_kernel = match (dtype, head_dim) {
        (VsaAttentionDtype::F16, 64) => "vsa_fine_nax_qk8_f16_d64",
        (VsaAttentionDtype::F16, 128) => "vsa_fine_nax_qk8_f16_d128",
        (VsaAttentionDtype::Bf16, 64) => "vsa_fine_nax_qk8_bf16_d64",
        (VsaAttentionDtype::Bf16, 128) => "vsa_fine_nax_qk8_bf16_d128",
        (VsaAttentionDtype::F32, 64) => "vsa_fine_nax_qk8_f32_d64",
        (VsaAttentionDtype::F32, 128) => "vsa_fine_nax_qk8_f32_d128",
        _ => unreachable!(),
    };
    let nax_params = RawAttnNaxParams {
        tokens: tokens as u32,
        q_heads: heads as u32,
        kv_heads: heads as u32,
        head_dim: head_dim as u32,
        causal: 0,
        head_major: u32::from(head_major),
        num_tiles: num_tiles as u32,
        has_gate: u32::from(gate.is_some()),
        scale,
        scale_log2: scale * std::f32::consts::LOG2_E,
        pad0: 0,
        pad1: 0,
    };
    let gate_buf = gate.unwrap_or(output);
    let fine_bindings = [
        KernelBinding::Buffer {
            buffer: q_i8,
            offset: 0,
            index: 0,
        },
        KernelBinding::Buffer {
            buffer: k_i8,
            offset: 0,
            index: 1,
        },
        KernelBinding::Buffer {
            buffer: q_scales,
            offset: 0,
            index: 2,
        },
        KernelBinding::Buffer {
            buffer: k_scales,
            offset: 0,
            index: 3,
        },
        KernelBinding::Buffer {
            buffer: value,
            offset: 0,
            index: 4,
        },
        KernelBinding::Buffer {
            buffer: gate_buf,
            offset: 0,
            index: 5,
        },
        KernelBinding::Buffer {
            buffer: &sc.coarse_out,
            offset: 0,
            index: 6,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_starts,
            offset: 0,
            index: 7,
        },
        KernelBinding::Buffer {
            buffer: &sc.tile_lengths,
            offset: 0,
            index: 8,
        },
        KernelBinding::Buffer {
            buffer: &sc.selected_tiles,
            offset: 0,
            index: 9,
        },
        KernelBinding::Buffer {
            buffer: output,
            offset: 0,
            index: 10,
        },
        KernelBinding::Bytes {
            data: bytemuck::bytes_of(&nax_params),
            index: 11,
        },
    ];
    let max_tile_len = plan.tile_lengths.iter().copied().max().unwrap_or(1);
    stream.dispatch_threadgroups(
        fine_kernel,
        true,
        &fine_bindings,
        None,
        (max_tile_len.div_ceil(64), num_tiles as u32, heads as u32),
        (128, 1, 1),
    )
}

