//! MiniMax-H3 / FastH3 2-Refiner + 50-Block VSA DiT Engine.
//!
//! Full-GPU Metal 4 NAX & M1–M4 MPS execution (`P0-1..P0-4`, `P0-8`, `P0-9`, `P1-1`, `P2-4`, `P2-5`):
//! - **GPU Offline Weight Quantization (`P0-8`)**: loads raw safetensors shards directly via
//!   `read_tensor_into` and quantizes on GPU with `hadamard_quantize_weights_i8_gpu` /
//!   `quantize_weights_i4_gpu` (cutting cold-start quantization from ~25s CPU to <1s GPU).
//! - **3 Fused DiT NAX Kernels + Adaptive Tiles + Split-K (`P0-1`, `P0-2`)**:
//!   - Concatenated `[Q | K | V | Gate]` INT8 weights -> `qkv_int8_split_qknorm_rope` (1 pass,
//!     single read of `act_i8`, fused split + QK-Norm + 3D RoPE) -> NAX VSA (`vsa_attention_forward_f16`
//!     or optional INT8-QK `vsa_attention_forward_qk8`).
//!   - Fused `fc1_swiglu_hadamard_q8_nax` (or `fc1_swiglu_int8`) eliminating `[S, 28672]` BF16
//!     global writeback & reread.
//!   - Fused `gate_residual_adaln_hadamard_q8` across Attn->MLP and Block `i`->Block `i+1` boundaries.
//!   - `W8A8NaxTile::Auto` (106.4 TOPS) + `recommended_split_k` / `gemm_w8a8_nax_splitk` for long-K
//!     `out_proj` (`K=7168`) and `fc2` (`K=14336`).
//! - **Mixed INT8-Attn + INT4-MLP & W4A8 (`P1-1`)**: `gemm_w4a8_nax_typed` (`group_size = 128`)
//!   cuts resident DiT weights to ~13.5 GiB (INT4-MLP) or ~10.1 GiB (W4A8).
//! - **Lock-Free 3-Slot 8-Thread Streaming + Zero-Sync MPS (`P0-3`, `P0-4`)**: `StreamerConfig` +
//!   `guard.release_after_stream` + GPU `swiglu_*` / `gated_residual_f32` / `cast_slot_slice_to_f16_gpu`.
//! - **Zero-Reload Online NAX Multi-LoRA (`P0-9`)**: supports `token_refiner`, multi-LoRA stacking,
//!   unmapped-key diagnostics, and `FastH3Dit::set_lora` hot-swapping without reloading 20 GiB weights.
//! - **VSA `min_tokens` / first-step dense fallback (`P2-4`) & `256x256` `0.5x` spatial RoPE (`P2-5`)**.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rumlx_core::TraceRegistry;
use rumlx_metal::{
    DEFAULT_HADAMARD_SEED, GateResAdalnConfig, GemmEpilogue, GemmOutputDtype, HadamardInputDtype,
    HadamardQuantMode, LoraTensorPatch, MetalBuffer, MetalCommandStream, MetalContext, MetalError,
    SafetensorsIndex, SsdBlockStreamer, StorageMode, StreamBlockSpec, StreamerConfig, TensorDtype,
    VsaAttentionDtype, VsaScratch, VsaTilePlan, cast_bf16_to_f32, cast_f16_to_bf16,
    cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16, fc1_swiglu_hadamard_q8_nax,
    fc1_swiglu_int8, flash_attention_dense_bf16, flash_attention_dense_f16,
    gate_residual_adaln_hadamard_q8, gated_residual_f16,
    gated_residual_f32, gemm_bf16_nax, gemm_bf16_nax_typed, gemm_f32_mps, gemm_fp16_mps,
    gemm_fp16_to_f32_mps, gemm_w4a8_nax_typed, gemm_w8a8_nax, gemm_w8a8_nax_splitk,
    hadamard_quantize_weights_i8_gpu, hadamard_rotate_quant_i8, hadamard_sign,
    qkv_int8_split_qknorm_rope, qkv_split_rope_vit, quantize_qk_int8, quantize_weights_i4_gpu,
    recommended_split_k, rms_norm_f32, rms_norm_f32_to_bf16, rms_norm_f32_to_f16, rope_bf16,
    rope_f16, swiglu_bf16, swiglu_f16, vsa_attention_forward_f16,
    vsa_attention_forward_qk8,
};

use crate::config::{
    DitComputePrecision, DitModelConfig, DitResidencyPolicy, FASTH3_MAX_VSA_TILES, VideoGraphNodes,
};
use crate::modulation::{
    BlockStepModGpu, FastH3SigmaSchedule, Modality, PrecomputedModulation,
    cast_slot_slice_to_f16_gpu, gemm_bf16_nax_with_weight_offset_typed, read_tensor_as_bf16,
    read_tensor_as_f16, read_tensor_as_f32, view_map,
};
use crate::text_encoder::TextEmbedding;

const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const SPATIAL_EXTENT: f64 = 32.0;
const INT4_GROUP_SIZE: usize = 128;

/// Default minimum sequence length before enabling sparse VSA attention (`P2-4`).
/// Shorter sequences fall back to exact dense attention (`sparsity = 0.0`).
pub const DEFAULT_VSA_MIN_TOKENS: usize = 128;

/// Computes effective VSA sparsity for a given sequence length and denoising step (`P2-4`).
///
/// Falls back to exact dense fine+coarse attention (`0.0`) when `seq_len < min_tokens`
/// or `step < sparse_start_step`.
pub fn effective_vsa_sparsity(
    requested_sparsity: f64,
    seq_len: usize,
    step: usize,
    min_tokens: usize,
    sparse_start_step: usize,
) -> f64 {
    if seq_len < min_tokens || step < sparse_start_step {
        0.0
    } else {
        requested_sparsity.clamp(0.0, 0.99)
    }
}

/// Packed `[text | audio | video]` sequence layout and 3D positions matching `3rd/mmh3` and `inf/h3-metal`.
#[derive(Debug, Clone)]
pub struct PackedT2avLayout {
    pub text_tokens: usize,
    pub audio_frames: usize,
    pub audio_start: usize,
    pub audio_rows: usize,
    pub video_start: usize,
    pub video_rows: usize,
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub total_tokens: usize,
    /// `[total_tokens]` 3D positions `(t, h, w)` in VSA cube-reordered order.
    pub positions_reordered: Vec<[f64; 3]>,
    /// `[total_tokens]` AdaLN modality IDs (`0 = Video, 1 = Text, 2 = Audio`).
    pub rtype: Vec<u8>,
    pub vsa_plan: VsaTilePlan,
}

impl PackedT2avLayout {
    pub fn build(
        text_tokens: usize,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        audio_frames: usize,
    ) -> Self {
        assert!(
            latent_h.is_multiple_of(2) && latent_w.is_multiple_of(2),
            "latent_h ({latent_h}) and latent_w ({latent_w}) must be even"
        );
        let patch_rows = latent_h / 2;
        let patch_cols = latent_w / 2;
        let audio_rows = audio_frames * 2;
        let video_rows = latent_t * patch_rows * patch_cols;
        let audio_start = text_tokens;
        let video_start = audio_start + audio_rows;
        let total_tokens = video_start + video_rows;

        let sqrt_area = ((latent_h * latent_w) as f64).sqrt();
        let ratio_h = latent_h as f64 / sqrt_area;
        let ratio_w = latent_w as f64 / sqrt_area;
        let height_axis: Vec<f64> = (0..patch_rows)
            .map(|i| {
                (i as f64 * (ratio_h / patch_rows as f64) + (1.0 - ratio_h) / 2.0) * SPATIAL_EXTENT
            })
            .collect();
        let width_axis: Vec<f64> = (0..patch_cols)
            .map(|i| {
                (i as f64 * (ratio_w / patch_cols as f64) + (1.0 - ratio_w) / 2.0) * SPATIAL_EXTENT
            })
            .collect();

        // 1. Prefix positions: text then stereo audio (left at w_axis[0], right at w_axis[last]).
        let mut prefix_positions = Vec::with_capacity(video_start);
        for i in 0..text_tokens {
            prefix_positions.push([i as f64, 0.0, 0.0]);
        }
        let cursor = text_tokens as f64;
        let w_extremes = [width_axis[0], width_axis[width_axis.len() - 1]];
        for &w in &w_extremes {
            for f in 0..audio_frames {
                prefix_positions.push([cursor + f as f64, 0.0, w]);
            }
        }

        // 2. Video positions in raster order, then reordered into 4x4x4 VSA cube order.
        let mut video_raster = Vec::with_capacity(video_rows);
        let mut frame_time = cursor;
        for f in 0..latent_t {
            for &h in &height_axis {
                for &w in &width_axis {
                    video_raster.push([frame_time, h, w]);
                }
            }
            frame_time += FRAME_RESCALE * FRAME_PER_TOKEN[f % FRAME_PER_TOKEN.len()];
        }

        let vsa_plan =
            VsaTilePlan::for_grid(&[text_tokens, audio_rows], latent_t, patch_rows, patch_cols);
        let video_reordered = vsa_plan.reorder_video(&video_raster, 1);

        let mut positions_reordered = Vec::with_capacity(total_tokens);
        positions_reordered.extend_from_slice(&prefix_positions);
        positions_reordered.extend_from_slice(&video_reordered);

        let mut rtype = Vec::with_capacity(total_tokens);
        rtype.resize(text_tokens, Modality::Text as u8);
        rtype.resize(video_start, Modality::Audio as u8);
        rtype.resize(total_tokens, Modality::Video as u8);

        Self {
            text_tokens,
            audio_frames,
            audio_start,
            audio_rows,
            video_start,
            video_rows,
            latent_t,
            latent_h,
            latent_w,
            total_tokens,
            positions_reordered,
            rtype,
            vsa_plan,
        }
    }

    /// Spatial RoPE coordinate scale (`P2-5`): `0.5` for `256x256` (`latent_h == 16 && latent_w == 16`),
    /// matching `inf/h3-metal/h3.c:1595-1596`, and `1.0` for all other resolutions.
    pub fn spatial_rope_scale(&self) -> f32 {
        if self.latent_h == 16 && self.latent_w == 16 {
            0.5
        } else {
            1.0
        }
    }

    /// Builds 3-axis DiT RoPE cos/sin tables `[total_tokens, 3 * rope_freq_dim]`, applying
    /// `0.5x` spatial scaling on `(h, w)` axes at `256x256` (`P2-5`).
    pub fn build_rope_tables(&self, cfg: &DitModelConfig) -> (Vec<f32>, Vec<f32>) {
        let freqs = cfg.rope_freq_dim;
        let half = freqs * 3;
        let spatial_scale = self.spatial_rope_scale();
        let inv_freq: Vec<f32> = (0..freqs)
            .map(|i| cfg.rope_theta.powf(-(i as f64) / (freqs as f64)) as f32)
            .collect();
        let mut cos_tab = vec![0.0f32; self.total_tokens * half];
        let mut sin_tab = vec![0.0f32; self.total_tokens * half];
        for (row, pos) in self.positions_reordered.iter().enumerate() {
            let axes = [
                pos[0] as f32,
                (pos[1] as f32) * spatial_scale,
                (pos[2] as f32) * spatial_scale,
            ];
            for (axis, &coord) in axes.iter().enumerate() {
                for (f, &inv) in inv_freq.iter().enumerate() {
                    let angle = coord * inv;
                    let idx = row * half + axis * freqs + f;
                    cos_tab[idx] = angle.cos();
                    sin_tab[idx] = angle.sin();
                }
            }
        }
        (cos_tab, sin_tab)
    }
}

/// Patchifies video latent `[C=24, T, H, W]` into `[T*(H/2)*(W/2), C*4=96]` rows (raster order).
pub fn patchify_video(
    latent: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let mut rows = Vec::with_capacity(latent.len());
    for f in 0..frames {
        for py in 0..height / 2 {
            for px in 0..width / 2 {
                for c in 0..channels {
                    for oy in 0..2 {
                        for ox in 0..2 {
                            let y = py * 2 + oy;
                            let x = px * 2 + ox;
                            rows.push(latent[((c * frames + f) * height + y) * width + x]);
                        }
                    }
                }
            }
        }
    }
    rows
}

/// Inverse of [`patchify_video`].
pub fn unpatchify_video(
    rows: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let mut latent = vec![0.0f32; rows.len()];
    let mut idx = 0usize;
    for f in 0..frames {
        for py in 0..height / 2 {
            for px in 0..width / 2 {
                for c in 0..channels {
                    for oy in 0..2 {
                        for ox in 0..2 {
                            let y = py * 2 + oy;
                            let x = px * 2 + ox;
                            latent[((c * frames + f) * height + y) * width + x] = rows[idx];
                            idx += 1;
                        }
                    }
                }
            }
        }
    }
    latent
}

/// Packs audio latent `[C=32, 2, T]` into `[2*T, 32]` stereo-channel-major rows.
pub fn pack_audio(latent: &[f32], channels: usize, frames: usize) -> Vec<f32> {
    let mut rows = Vec::with_capacity(latent.len());
    for side in 0..2 {
        for f in 0..frames {
            for c in 0..channels {
                rows.push(latent[(c * 2 + side) * frames + f]);
            }
        }
    }
    rows
}

/// Inverse of [`pack_audio`].
pub fn unpack_audio(rows: &[f32], channels: usize, frames: usize) -> Vec<f32> {
    let mut latent = vec![0.0f32; rows.len()];
    for side in 0..2 {
        for f in 0..frames {
            for c in 0..channels {
                latent[(c * 2 + side) * frames + f] = rows[(side * frames + f) * channels + c];
            }
        }
    }
    latent
}

/// Data-ward rectified-flow Euler update matching `inf/h3-metal/h3_host.c:650-658`:
/// `x <- x + (sigma - sigma_next) * v`.
pub fn euler_velocity_step(latent: &mut [f32], velocity: &[f32], sigma: f32, sigma_next: f32) {
    let delta = sigma - sigma_next;
    for (x, &v) in latent.iter_mut().zip(velocity.iter()) {
        *x += delta * v;
    }
}

/// Single parsed LoRA patch mapped to a FastH3 diffusers target tensor name.
#[derive(Debug, Clone)]
pub struct ParsedLoraEntry {
    pub target_tensor: String,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    /// Effective scale (`user_scale * alpha_ratio`).
    pub scale: f32,
    /// Intrinsic `alpha / rank` factor (or `1.0` when no alpha tensor was stored).
    pub alpha_ratio: f32,
}

/// Parsed LoRA adapter(s) mapped cleanly to FastH3 diffusers tensor names (`P0-9`).
///
/// Supports single or stacked multi-LoRA adapters, `token_refiner.refiner_blocks.*` targets,
/// `with_scale` zero-disk rescaling, and explicit diagnostics for unmapped keys.
#[derive(Debug, Clone, Default)]
pub struct FastH3Lora {
    pub entries: HashMap<String, Vec<ParsedLoraEntry>>,
    pub path: Option<PathBuf>,
    pub scale: f32,
    pub unmapped_modules: Vec<String>,
}

impl FastH3Lora {
    /// Loads a `.safetensors` LoRA file (supporting FastH3 diffusers names, MiniMax-H3 / ComfyUI
    /// `diffusion_model.blocks.*` names including `qkv_proj` split and `mlp.fc1` SwiGLU half-swap,
    /// and `token_refiner.refiner_blocks.*` weights).
    ///
    /// Returns an error if the safetensors file contains paired LoRA weights yet zero modules map
    /// to any recognized FastH3 target (`P0-9`).
    pub fn load(path: &Path, user_scale: f32) -> Result<Self, MetalError> {
        let index = SafetensorsIndex::open_files(&[path.to_path_buf()])?;
        type LoraTriplet = (Option<String>, Option<String>, Option<String>);
        let mut by_module: HashMap<String, LoraTriplet> = HashMap::new();

        for name in index.tensor_names() {
            let stripped = strip_lora_prefixes(name);
            if let Some((module, part)) = split_lora_key(stripped) {
                let slot = by_module.entry(module.to_string()).or_default();
                match part {
                    "A" => slot.0 = Some(name.to_string()),
                    "B" => slot.1 = Some(name.to_string()),
                    "ALPHA" => slot.2 = Some(name.to_string()),
                    _ => {}
                }
            }
        }

        let mut entries: HashMap<String, Vec<ParsedLoraEntry>> = HashMap::new();
        let mut unmapped_modules = Vec::new();
        let mut paired_modules = 0usize;

        for (module, (a_opt, b_opt, alpha_opt)) in by_module {
            let (Some(a_name), Some(b_name)) = (a_opt, b_opt) else {
                continue;
            };
            let a_meta = index.get(&a_name).expect("a_meta");
            let b_meta = index.get(&b_name).expect("b_meta");
            if a_meta.shape.len() != 2 || b_meta.shape.len() != 2 {
                continue;
            }
            let rank = a_meta.shape[0];
            let in_dim = a_meta.shape[1];
            let out_dim = b_meta.shape[0];
            if rank == 0 || b_meta.shape[1] != rank {
                continue;
            }
            paired_modules += 1;

            let mut alpha_ratio = 1.0f32;
            if let Some(alpha_name) = alpha_opt {
                let vals = read_tensor_as_f32(&index, &alpha_name)?;
                if let Some(&alpha) = vals.first() {
                    alpha_ratio = alpha / (rank as f32);
                }
            }
            let eff_scale = user_scale * alpha_ratio;

            let lora_a = read_tensor_as_f32(&index, &a_name)?;
            let lora_b = read_tensor_as_f32(&index, &b_name)?;

            let mapped = map_lora_module(&module, &lora_b, out_dim, rank);
            if mapped.is_empty() {
                unmapped_modules.push(module);
                continue;
            }

            for (target, b_slice, target_out) in mapped {
                entries.entry(target.clone()).or_default().push(ParsedLoraEntry {
                    target_tensor: target,
                    lora_a: lora_a.clone(),
                    lora_b: b_slice,
                    rank,
                    in_dim,
                    out_dim: target_out,
                    scale: eff_scale,
                    alpha_ratio,
                });
            }
        }

        if paired_modules > 0 && entries.is_empty() {
            let sample: Vec<&str> = unmapped_modules.iter().take(4).map(|s| s.as_str()).collect();
            return Err(MetalError::InvalidShape(format!(
                "LoRA '{}' contained {paired_modules} paired module(s) but 0 matched FastH3 targets (examples: {:?})",
                path.display(),
                sample
            )));
        }

        if !unmapped_modules.is_empty() {
            tracing::warn!(
                path = %path.display(),
                unmapped_count = unmapped_modules.len(),
                sample = ?unmapped_modules.iter().take(4).collect::<Vec<_>>(),
                "some LoRA modules were not recognized by FastH3"
            );
        }

        tracing::info!(
            path = %path.display(),
            targets = entries.len(),
            scale = user_scale,
            "loaded FastH3 LoRA adapter"
        );

        Ok(Self {
            entries,
            path: Some(path.to_path_buf()),
            scale: user_scale,
            unmapped_modules,
        })
    }

    /// Loads and stacks multiple LoRA `.safetensors` adapters into one [`FastH3Lora`],
    /// preserving ALL patches per target tensor (supports multi-LoRA online NAX fusion, `P0-9`).
    pub fn load_many(specs: &[(PathBuf, f32)]) -> Result<Self, MetalError> {
        let mut combined = Self::default();
        for (path, scale) in specs {
            let one = Self::load(path, *scale)?;
            if combined.path.is_none() {
                combined.path = one.path;
                combined.scale = one.scale;
            }
            for (target, patches) in one.entries {
                combined.entries.entry(target).or_default().extend(patches);
            }
            combined.unmapped_modules.extend(one.unmapped_modules);
        }
        Ok(combined)
    }

    /// Returns a cloned LoRA with all patch effective scales updated to `new_user_scale * alpha_ratio`
    /// without re-reading safetensors from disk (`P0-9` instant scale switching).
    pub fn with_scale(&self, new_user_scale: f32) -> Self {
        let mut out = self.clone();
        out.scale = new_user_scale;
        for patches in out.entries.values_mut() {
            for p in patches {
                p.scale = new_user_scale * p.alpha_ratio;
            }
        }
        out
    }

    pub fn has_target(&self, target: &str) -> bool {
        self.entries.contains_key(target)
    }

    /// Returns `true` if `target` has at least one non-zero-scale LoRA patch.
    pub fn has_active_target(&self, target: &str) -> bool {
        self.entries
            .get(target)
            .is_some_and(|ps| ps.iter().any(|p| p.scale != 0.0))
    }

    /// Fuses matching LoRA deltas directly into a host F32 `[out_dim, in_dim]` weight matrix.
    pub fn fuse_into_f32(&self, target: &str, w: &mut [f32], out_dim: usize, in_dim: usize) {
        let Some(patches) = self.entries.get(target) else {
            return;
        };
        for p in patches {
            if p.scale == 0.0 {
                continue;
            }
            if p.out_dim != out_dim || p.in_dim != in_dim {
                tracing::warn!(
                    target,
                    expected_out = out_dim,
                    got_out = p.out_dim,
                    expected_in = in_dim,
                    got_in = p.in_dim,
                    "skipping mismatched LoRA patch"
                );
                continue;
            }
            let r = p.rank;
            let sc = p.scale;
            for n in 0..out_dim {
                let b_row = &p.lora_b[n * r..(n + 1) * r];
                let w_row = &mut w[n * in_dim..(n + 1) * in_dim];
                for ri in 0..r {
                    let br = b_row[ri] * sc;
                    if br == 0.0 {
                        continue;
                    }
                    let a_row = &p.lora_a[ri * in_dim..(ri + 1) * in_dim];
                    for k in 0..in_dim {
                        w_row[k] += br * a_row[k];
                    }
                }
            }
        }
    }

    /// Builds `SsdBlockStreamer::with_config` metadata per streamed block index (retaining ALL
    /// stacked LoRA patches per target tensor, `P0-9`).
    pub fn streamer_patches(&self, num_blocks: usize) -> HashMap<usize, Vec<LoraTensorPatch>> {
        let mut map: HashMap<usize, Vec<LoraTensorPatch>> = HashMap::new();
        for blk in 0..num_blocks {
            let prefix = format!("transformer_blocks.{blk}.");
            let mut list = Vec::new();
            for (target, patches) in &self.entries {
                if target.starts_with(&prefix) {
                    for (idx, p) in patches.iter().enumerate() {
                        if p.scale == 0.0 {
                            continue;
                        }
                        list.push(LoraTensorPatch {
                            target_tensor: target.clone(),
                            lora_a_name: format!("{target}.lora_A.{idx}"),
                            lora_b_name: format!("{target}.lora_B.{idx}"),
                            scale: p.scale,
                        });
                    }
                }
            }
            if !list.is_empty() {
                map.insert(blk, list);
            }
        }
        map
    }
}

fn strip_lora_prefixes(mut key: &str) -> &str {
    loop {
        let mut changed = false;
        for pfx in [
            "model.diffusion_model.",
            "diffusion_model.",
            "base_model.model.",
            "transformer.",
        ] {
            if let Some(rest) = key.strip_prefix(pfx) {
                key = rest;
                changed = true;
                break;
            }
        }
        if !changed {
            return key;
        }
    }
}

fn split_lora_key(key: &str) -> Option<(&str, &'static str)> {
    for (marker, part) in [
        (".lora_A.weight", "A"),
        (".lora_down.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_up.weight", "B"),
        (".alpha", "ALPHA"),
        (".lora_alpha", "ALPHA"),
    ] {
        if let Some(module) = key.strip_suffix(marker) {
            return Some((module, part));
        }
    }
    None
}

/// Maps a LoRA module name to `(diffusers_target_name, transformed_lora_B, target_out_dim)`.
/// Supports main DiT `transformer_blocks.*` / `blocks.*`, `token_refiner.refiner_blocks.*` /
/// `refiner_blocks.*`, and I/O projection weights (`P0-9`).
pub fn map_lora_module(
    module: &str,
    lora_b: &[f32],
    out_dim: usize,
    rank: usize,
) -> Vec<(String, Vec<f32>, usize)> {
    // 1. Token Refiner blocks: `token_refiner.refiner_blocks.<N>.<tail>` or `refiner_blocks.<N>.<tail>`
    let refiner_parsed = module
        .strip_prefix("token_refiner.refiner_blocks.")
        .or_else(|| module.strip_prefix("refiner_blocks."))
        .and_then(|rest| {
            let (idx_s, tail) = rest.split_once('.')?;
            let idx = idx_s.parse::<usize>().ok()?;
            Some((idx, tail))
        });

    if let Some((idx, tail)) = refiner_parsed {
        let pfx = format!("token_refiner.refiner_blocks.{idx}.");
        return map_block_lora_tail(&pfx, tail, lora_b, out_dim, rank, false);
    }

    // 2. Main DiT blocks: `blocks.<N>.<tail>` or `transformer_blocks.<N>.<tail>`
    let block_parsed = module
        .strip_prefix("transformer_blocks.")
        .or_else(|| module.strip_prefix("blocks."))
        .and_then(|rest| {
            let (idx_s, tail) = rest.split_once('.')?;
            let idx = idx_s.parse::<usize>().ok()?;
            Some((idx, tail))
        });

    if let Some((idx, tail)) = block_parsed {
        let pfx = format!("transformer_blocks.{idx}.");
        return map_block_lora_tail(&pfx, tail, lora_b, out_dim, rank, true);
    }

    // 3. Top-level I/O projections
    match module {
        "video_patch_proj" | "proj_in" => {
            vec![("proj_in.weight".to_string(), lora_b.to_vec(), out_dim)]
        }
        "audio_patch_proj" | "audio_proj_in" => {
            vec![("audio_proj_in.weight".to_string(), lora_b.to_vec(), out_dim)]
        }
        "condition_proj" | "context_embedder" => {
            vec![("context_embedder.weight".to_string(), lora_b.to_vec(), out_dim)]
        }
        "final_layer.video_out" | "proj_out" => {
            vec![("proj_out.weight".to_string(), lora_b.to_vec(), out_dim)]
        }
        "final_layer.audio_out" | "audio_proj_out" => {
            vec![("audio_proj_out.weight".to_string(), lora_b.to_vec(), out_dim)]
        }
        _ => Vec::new(),
    }
}

fn map_block_lora_tail(
    pfx: &str,
    tail: &str,
    lora_b: &[f32],
    out_dim: usize,
    rank: usize,
    allow_gate_compress: bool,
) -> Vec<(String, Vec<f32>, usize)> {
    match tail {
        "attn.qkv_proj" if out_dim.is_multiple_of(3) => {
            let third = out_dim / 3;
            let elems = third * rank;
            vec![
                (format!("{pfx}attn.to_q.weight"), lora_b[0..elems].to_vec(), third),
                (
                    format!("{pfx}attn.to_k.weight"),
                    lora_b[elems..2 * elems].to_vec(),
                    third,
                ),
                (
                    format!("{pfx}attn.to_v.weight"),
                    lora_b[2 * elems..3 * elems].to_vec(),
                    third,
                ),
            ]
        }
        "attn.to_q" => vec![(format!("{pfx}attn.to_q.weight"), lora_b.to_vec(), out_dim)],
        "attn.to_k" => vec![(format!("{pfx}attn.to_k.weight"), lora_b.to_vec(), out_dim)],
        "attn.to_v" => vec![(format!("{pfx}attn.to_v.weight"), lora_b.to_vec(), out_dim)],
        "attn.to_gate_compress" if allow_gate_compress => vec![(
            format!("{pfx}attn.to_gate_compress.weight"),
            lora_b.to_vec(),
            out_dim,
        )],
        "attn.out_proj" | "attn.to_out.0" | "attn.to_out" => {
            vec![(format!("{pfx}attn.to_out.0.weight"), lora_b.to_vec(), out_dim)]
        }
        "mlp.fc1" if out_dim.is_multiple_of(2) => {
            // ComfyUI `mlp.fc1` is [gate, up]; diffusers `ff.net.0.proj` is [up, gate] -> swap halves!
            let half = (out_dim / 2) * rank;
            let mut swapped = Vec::with_capacity(lora_b.len());
            swapped.extend_from_slice(&lora_b[half..]);
            swapped.extend_from_slice(&lora_b[..half]);
            vec![(format!("{pfx}ff.net.0.proj.weight"), swapped, out_dim)]
        }
        "ff.net.0.proj" => vec![(
            format!("{pfx}ff.net.0.proj.weight"),
            lora_b.to_vec(),
            out_dim,
        )],
        "mlp.fc2" | "ff.net.2" => {
            vec![(format!("{pfx}ff.net.2.weight"), lora_b.to_vec(), out_dim)]
        }
        _ => Vec::new(),
    }
}

/// Pre-uploaded GPU LoRA target merging 1 or more stacked LoRA adapters along the rank axis.
///
/// For `P` stacked LoRAs with ranks `r_i` and scales `s_i`:
/// `sum_i s_i (X A_i^T) B_i^T = (X [A_1; A_2; ...]^T) [s_1 B_1, s_2 B_2, ...]^T`,
/// enabling single-pass exact multi-LoRA execution inside hardware NAX epilogues!
struct GpuLoraTarget {
    lora_a: MetalBuffer, // F32 [rank, in_dim]
    lora_b: MetalBuffer, // F32 [out_dim, rank]
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
}

/// Complete GPU-resident online LoRA state (hot-swappable via [`FastH3Dit::set_lora`] with zero
/// 20 GiB DiT weight reload!).
struct OnlineLoraGpu {
    targets: HashMap<String, GpuLoraTarget>,
    max_rank: usize,
}

impl OnlineLoraGpu {
    fn build(ctx: &MetalContext, lora: &FastH3Lora) -> Result<Self, MetalError> {
        let mut targets = HashMap::new();
        let mut max_rank = 0usize;

        for (target_name, patches) in &lora.entries {
            let active: Vec<&ParsedLoraEntry> = patches
                .iter()
                .filter(|p| p.scale != 0.0 && p.rank > 0)
                .collect();
            if active.is_empty() {
                continue;
            }
            let in_dim = active[0].in_dim;
            let out_dim = active[0].out_dim;

            if active.len() == 1 {
                let p = active[0];
                max_rank = max_rank.max(p.rank);
                targets.insert(
                    target_name.clone(),
                    GpuLoraTarget {
                        lora_a: ctx.buffer_from_slice(&p.lora_a)?,
                        lora_b: ctx.buffer_from_slice(&p.lora_b)?,
                        rank: p.rank,
                        in_dim,
                        out_dim,
                        scale: p.scale,
                    },
                );
            } else {
                // Multi-LoRA rank concatenation: exact single-pass accumulation!
                let compatible: Vec<&ParsedLoraEntry> = active
                    .into_iter()
                    .filter(|p| p.in_dim == in_dim && p.out_dim == out_dim)
                    .collect();
                let total_rank: usize = compatible.iter().map(|p| p.rank).sum();
                let mut a_cat = Vec::with_capacity(total_rank * in_dim);
                for p in &compatible {
                    a_cat.extend_from_slice(&p.lora_a);
                }
                let mut b_cat = Vec::with_capacity(out_dim * total_rank);
                for row in 0..out_dim {
                    for p in &compatible {
                        let slice = &p.lora_b[row * p.rank..(row + 1) * p.rank];
                        for &v in slice {
                            b_cat.push(v * p.scale);
                        }
                    }
                }
                max_rank = max_rank.max(total_rank);
                targets.insert(
                    target_name.clone(),
                    GpuLoraTarget {
                        lora_a: ctx.buffer_from_slice(&a_cat)?,
                        lora_b: ctx.buffer_from_slice(&b_cat)?,
                        rank: total_rank,
                        in_dim,
                        out_dim,
                        scale: 1.0,
                    },
                );
            }
        }

        Ok(Self { targets, max_rank })
    }

    fn get(&self, target: &str, out_dim: usize, in_dim: usize) -> Option<&GpuLoraTarget> {
        self.targets
            .get(target)
            .filter(|t| t.out_dim == out_dim && t.in_dim == in_dim && t.scale != 0.0)
    }

    fn has_any(&self, names: &[&str]) -> bool {
        names.iter().any(|n| self.targets.contains_key(*n))
    }
}

#[allow(clippy::large_enum_variant)]
enum QuantQkvWeights {
    /// Concatenated `[Q | K | V | Gate]` (`[4 * inner, hidden]`) INT8 + per-row scales `[4 * inner]`,
    /// directly consumed by `qkv_int8_split_qknorm_rope` in a single pass!
    FusedInt8 {
        w_qkvg: MetalBuffer,
        sw_qkvg: MetalBuffer,
    },
    /// Packed signed INT4 weights (`group_size = 128`) for `Metal4NaxW4A8` ultra-low-RAM mode.
    SplitInt4 {
        w_q: MetalBuffer,
        sw_q: MetalBuffer,
        w_k: MetalBuffer,
        sw_k: MetalBuffer,
        w_v: MetalBuffer,
        sw_v: MetalBuffer,
        w_gate: MetalBuffer,
        sw_gate: MetalBuffer,
    },
}

enum QuantMatrix {
    Int8 {
        w: MetalBuffer,
        sw: MetalBuffer,
    },
    Int4 {
        w: MetalBuffer,
        sw: MetalBuffer,
        group_size: usize,
    },
}

/// GPU-resident Hadamard-256 rotated W8A8 / INT4-MLP / W4A8 weights for one DiT block.
struct NaxQuantDitBlock {
    qkv: QuantQkvWeights,
    out_proj: QuantMatrix,
    fc1: QuantMatrix,
    fc2: QuantMatrix,
    norm_q: MetalBuffer,
    norm_k: MetalBuffer,
}

/// GPU-resident FP16 weights for one DiT block (M1–M4 MPS path, ~808 MiB).
struct MpsFp16DitBlock {
    w_qkv: MetalBuffer,  // F16 [3 * inner, hidden] packed [Q | K | V] for `qkv_split_rope_vit`
    w_gate: MetalBuffer, // F16 [inner, hidden]
    w_out: MetalBuffer,
    w_fc1: MetalBuffer,
    w_fc2: MetalBuffer,
    norm_q: MetalBuffer,
    norm_k: MetalBuffer,
}

/// Small persistent DiT input/output projections (~10 MiB total), keeping clean host base copies
/// so [`FastH3Dit::set_lora`] can re-apply or remove I/O LoRAs instantaneously without disk IO!
struct DitIoWeights {
    proj_in_base: Vec<f32>,
    audio_in_base: Vec<f32>,
    proj_out_base: Vec<f32>,
    audio_out_base: Vec<f32>,
    proj_in_w: MetalBuffer,  // [5376, 96] F32
    proj_in_b: MetalBuffer,  // [5376] F32
    audio_in_w: MetalBuffer, // [5376, 32] F32
    audio_in_b: MetalBuffer, // [5376] F32
    proj_out_w: MetalBuffer, // [96, 5376] F32
    proj_out_b: MetalBuffer, // [96] F32
    audio_out_w: MetalBuffer, // [32, 5376] F32
    audio_out_b: MetalBuffer, // [32] F32
}

impl DitIoWeights {
    fn apply_lora(
        &mut self,
        ctx: &MetalContext,
        cfg: &DitModelConfig,
        lora: Option<&FastH3Lora>,
    ) -> Result<(), MetalError> {
        let make_buf = |name: &str, base: &[f32], out_d: usize, in_d: usize| -> Result<MetalBuffer, MetalError> {
            let mut w = base.to_vec();
            if let Some(l) = lora {
                l.fuse_into_f32(name, &mut w, out_d, in_d);
            }
            ctx.buffer_from_slice(&w)
        };
        self.proj_in_w = make_buf(
            "proj_in.weight",
            &self.proj_in_base,
            cfg.hidden_size,
            cfg.video_patch_dim(),
        )?;
        self.audio_in_w = make_buf(
            "audio_proj_in.weight",
            &self.audio_in_base,
            cfg.hidden_size,
            cfg.audio_in_channels,
        )?;
        self.proj_out_w = make_buf(
            "proj_out.weight",
            &self.proj_out_base,
            cfg.video_patch_dim(),
            cfg.hidden_size,
        )?;
        self.audio_out_w = make_buf(
            "audio_proj_out.weight",
            &self.audio_out_base,
            cfg.audio_in_channels,
            cfg.hidden_size,
        )?;
        Ok(())
    }
}

/// GPU-resident Token Refiner block weights (~808 MiB BF16 on NAX or FP16 on MPS).
struct RefinerBlockGpu {
    norm1_w: MetalBuffer,
    norm2_w: MetalBuffer,
    qn_w: MetalBuffer,
    kn_w: MetalBuffer,
    w_q: MetalBuffer,
    w_k: MetalBuffer,
    w_v: MetalBuffer,
    w_out: MetalBuffer,
    w_fc1: MetalBuffer,
    w_fc2: MetalBuffer,
}

/// Complete hot-resident Token Refiner (~1.6 GiB) kept resident on `DitResidencyPolicy::Resident`.
/// Base weights stay clean; LoRAs targeting `context_embedder` or `token_refiner.refiner_blocks.*`
/// are applied dynamically via `OnlineLoraGpu` / `apply_lora` with zero reload!
struct ResidentTokenRefiner {
    use_nax: bool,
    cond_w_base: Vec<f32>,
    cond_w: MetalBuffer,
    cond_b: MetalBuffer,
    blocks: Vec<RefinerBlockGpu>,
    final_norm_w: MetalBuffer,
}

impl ResidentTokenRefiner {
    fn load(
        ctx: &MetalContext,
        index: &SafetensorsIndex,
        cfg: &DitModelConfig,
        lora: Option<&FastH3Lora>,
    ) -> Result<Self, MetalError> {
        let use_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
        let hidden = cfg.hidden_size;

        let cond_w_base = read_tensor_as_f32(index, "context_embedder.weight")?;
        let mut cond_w = cond_w_base.clone();
        if let Some(l) = lora {
            l.fuse_into_f32("context_embedder.weight", &mut cond_w, hidden, cfg.text_dim);
        }
        let cond_w = ctx.buffer_from_slice(&cond_w)?;
        let cond_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "context_embedder.bias")?)?;

        let load_w = |name: &str| -> Result<MetalBuffer, MetalError> {
            if use_nax {
                ctx.buffer_from_slice(&read_tensor_as_bf16(index, name)?)
            } else {
                ctx.buffer_from_slice(&read_tensor_as_f16(index, name)?)
            }
        };

        let mut blocks = Vec::with_capacity(cfg.num_refiner_layers);
        for blk in 0..cfg.num_refiner_layers {
            let pfx = format!("token_refiner.refiner_blocks.{blk}.");
            blocks.push(RefinerBlockGpu {
                norm1_w: ctx.buffer_from_slice(&read_tensor_as_f32(
                    index,
                    &format!("{pfx}norm1.weight"),
                )?)?,
                norm2_w: ctx.buffer_from_slice(&read_tensor_as_f32(
                    index,
                    &format!("{pfx}norm2.weight"),
                )?)?,
                qn_w: ctx.buffer_from_slice(&read_tensor_as_f32(
                    index,
                    &format!("{pfx}attn.norm_q.weight"),
                )?)?,
                kn_w: ctx.buffer_from_slice(&read_tensor_as_f32(
                    index,
                    &format!("{pfx}attn.norm_k.weight"),
                )?)?,
                w_q: load_w(&format!("{pfx}attn.to_q.weight"))?,
                w_k: load_w(&format!("{pfx}attn.to_k.weight"))?,
                w_v: load_w(&format!("{pfx}attn.to_v.weight"))?,
                w_out: load_w(&format!("{pfx}attn.to_out.0.weight"))?,
                w_fc1: load_w(&format!("{pfx}ff.net.0.proj.weight"))?,
                w_fc2: load_w(&format!("{pfx}ff.net.2.weight"))?,
            });
        }

        let final_norm_w = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            "token_refiner.final_norm.weight",
        )?)?;

        tracing::info!(
            layers = blocks.len(),
            use_nax,
            "loaded hot-resident Token Refiner weights"
        );

        Ok(Self {
            use_nax,
            cond_w_base,
            cond_w,
            cond_b,
            blocks,
            final_norm_w,
        })
    }

    fn apply_lora(
        &mut self,
        ctx: &MetalContext,
        cfg: &DitModelConfig,
        lora: Option<&FastH3Lora>,
    ) -> Result<(), MetalError> {
        let mut cond_w = self.cond_w_base.clone();
        if let Some(l) = lora {
            l.fuse_into_f32(
                "context_embedder.weight",
                &mut cond_w,
                cfg.hidden_size,
                cfg.text_dim,
            );
        }
        self.cond_w = ctx.buffer_from_slice(&cond_w)?;
        Ok(())
    }
}

enum DitCoreStorage {
    NaxQuantResident(Vec<NaxQuantDitBlock>),
    NaxQuantHybrid {
        resident: Vec<NaxQuantDitBlock>,
        stream_start_layer: usize,
        index: Arc<SafetensorsIndex>,
        /// Preloaded tiny 1D `(norm_q, norm_k)` for streamed layers `stream_start_layer..num_layers`.
        streamed_qk_norms: Vec<(MetalBuffer, MetalBuffer)>,
    },
    MpsFp16Hybrid {
        resident: Vec<MpsFp16DitBlock>,
        stream_start_layer: usize,
        index: Arc<SafetensorsIndex>,
        streamed_qk_norms: Vec<(MetalBuffer, MetalBuffer)>,
    },
    TwoBlockStream {
        use_nax_bf16: bool,
        index: Arc<SafetensorsIndex>,
        streamed_qk_norms: Vec<(MetalBuffer, MetalBuffer)>,
    },
}

/// Complete FastH3 DiT engine supporting Resident/Staged/Hybrid NAX (INT8 / INT4-MLP / W4A8),
/// M1–M4 MPS FP16, and lock-free 3-slot 8-thread `TwoBlockStream`, with online NAX multi-LoRA.
pub struct FastH3Dit {
    ctx: MetalContext,
    transformer_dir: PathBuf,
    cfg: DitModelConfig,
    precision: DitComputePrecision,
    residency: DitResidencyPolicy,
    modulation: PrecomputedModulation,
    io: DitIoWeights,
    refiner: Option<ResidentTokenRefiner>,
    storage: DitCoreStorage,
    lora: Option<Arc<FastH3Lora>>,
    online_lora: Option<OnlineLoraGpu>,
    vsa_min_tokens: usize,
    vsa_sparse_start_step: usize,
    use_qk8_vsa: bool,
}

/// Timing and step metrics returned by [`FastH3Dit::denoise_t2av`].
#[derive(Debug, Clone, Copy)]
pub struct DenoiseMetrics {
    pub steps_executed: usize,
    pub total_dit_secs: f64,
    pub sec_per_dit_step: f64,
}

impl FastH3Dit {
    /// Loads the FastH3 DiT according to the resolved `(precision, residency)` policy.
    ///
    /// Base weights are loaded and GPU-quantized cleanly (never mutated by LoRA), while optional
    /// `lora` is uploaded as lightweight online GPU tensors so [`FastH3Dit::set_lora`] can switch
    /// scales or adapters in milliseconds without reloading 20 GiB base weights (`P0-9`).
    pub fn load(
        ctx: &MetalContext,
        model_dir: &Path,
        cfg: DitModelConfig,
        schedule: FastH3SigmaSchedule,
        precision: DitComputePrecision,
        residency: DitResidencyPolicy,
        lora: Option<Arc<FastH3Lora>>,
    ) -> Result<Self, MetalError> {
        let transformer_dir = model_dir.join("transformer");
        let index = Arc::new(SafetensorsIndex::open_dir(&transformer_dir)?);

        // 1. Precompute 4-step modulation tables & discard 24.23 GiB adaln_proj.
        let modulation = PrecomputedModulation::precompute_from_index(ctx, &index, &cfg, schedule)?;

        // 2. Load tiny I/O projection weights (with clean base copies for zero-reload LoRA swaps).
        let io = load_io_weights(ctx, &index, &cfg, lora.as_deref())?;

        // 2b. On `Resident` tier, keep Token Refiner (~1.6 GiB) hot-resident.
        let refiner = if residency == DitResidencyPolicy::Resident {
            Some(ResidentTokenRefiner::load(ctx, &index, &cfg, lora.as_deref())?)
        } else {
            None
        };

        // 3. Upload lightweight online LoRA GPU tensors (supports multi-LoRA & refiner!).
        let online_lora = match lora.as_deref() {
            Some(l) => Some(OnlineLoraGpu::build(ctx, l)?),
            None => None,
        };

        // 4. Load core blocks according to decoupled (precision, residency) with GPU quantization!
        let ctx_has_nax = ctx.has_metal4_nax() && ctx.has_nax_library();
        if precision.is_nax_quantized() && !ctx_has_nax {
            return Err(MetalError::NaxUnsupported(format!(
                "{} (plan requires {:?}/{:?} but Metal 4 NAX library is unavailable; refusing silent FP16 fallback)",
                ctx.device_info().name,
                precision,
                residency
            )));
        }
        let use_nax_quant = ctx_has_nax && precision.is_nax_quantized();

        let storage = match (use_nax_quant, residency) {
            (true, DitResidencyPolicy::Resident | DitResidencyPolicy::Staged) => {
                let blocks = load_nax_quantized_blocks_range(
                    ctx,
                    &index,
                    &cfg,
                    0..cfg.num_layers,
                    precision,
                )?;
                DitCoreStorage::NaxQuantResident(blocks)
            }
            (true, DitResidencyPolicy::TwoBlockStream) => {
                let streamed_qk_norms = load_qk_norms_range(ctx, &index, 0..cfg.num_layers)?;
                DitCoreStorage::TwoBlockStream {
                    use_nax_bf16: true,
                    index: Arc::clone(&index),
                    streamed_qk_norms,
                }
            }
            (true, DitResidencyPolicy::AdaptiveBlockStream { resident_blocks }) => {
                let n_res = resident_blocks.min(cfg.num_layers);
                let resident =
                    load_nax_quantized_blocks_range(ctx, &index, &cfg, 0..n_res, precision)?;
                let streamed_qk_norms = load_qk_norms_range(ctx, &index, n_res..cfg.num_layers)?;
                DitCoreStorage::NaxQuantHybrid {
                    resident,
                    stream_start_layer: n_res,
                    index: Arc::clone(&index),
                    streamed_qk_norms,
                }
            }
            (false, DitResidencyPolicy::Resident | DitResidencyPolicy::Staged) => {
                let resident = load_mps_fp16_blocks(ctx, &index, &cfg, 0..cfg.num_layers)?;
                DitCoreStorage::MpsFp16Hybrid {
                    resident,
                    stream_start_layer: cfg.num_layers,
                    index: Arc::clone(&index),
                    streamed_qk_norms: Vec::new(),
                }
            }
            (false, DitResidencyPolicy::AdaptiveBlockStream { resident_blocks }) => {
                let n_res = resident_blocks.min(cfg.num_layers);
                let resident = load_mps_fp16_blocks(ctx, &index, &cfg, 0..n_res)?;
                let streamed_qk_norms = load_qk_norms_range(ctx, &index, n_res..cfg.num_layers)?;
                DitCoreStorage::MpsFp16Hybrid {
                    resident,
                    stream_start_layer: n_res,
                    index: Arc::clone(&index),
                    streamed_qk_norms,
                }
            }
            (false, DitResidencyPolicy::TwoBlockStream) => {
                let streamed_qk_norms = load_qk_norms_range(ctx, &index, 0..cfg.num_layers)?;
                DitCoreStorage::TwoBlockStream {
                    use_nax_bf16: false,
                    index: Arc::clone(&index),
                    streamed_qk_norms,
                }
            }
        };

        Ok(Self {
            ctx: ctx.clone(),
            transformer_dir,
            cfg,
            precision,
            residency,
            modulation,
            io,
            refiner,
            storage,
            lora,
            online_lora,
            vsa_min_tokens: DEFAULT_VSA_MIN_TOKENS,
            vsa_sparse_start_step: 0,
            use_qk8_vsa: false,
        })
    }

    /// Hot-swaps the active LoRA adapter (or clears LoRA back to clean base weights with `None`)
    /// in milliseconds with **ZERO** 20 GiB base DiT weight reload (`P0-9`)!
    pub fn set_lora(&mut self, lora: Option<Arc<FastH3Lora>>) -> Result<(), MetalError> {
        self.io.apply_lora(&self.ctx, &self.cfg, lora.as_deref())?;
        if let Some(ref mut refiner) = self.refiner {
            refiner.apply_lora(&self.ctx, &self.cfg, lora.as_deref())?;
        }
        self.online_lora = match lora.as_deref() {
            Some(l) => Some(OnlineLoraGpu::build(&self.ctx, l)?),
            None => None,
        };
        self.lora = lora;
        Ok(())
    }

    /// Returns the currently attached [`FastH3Lora`] (if any).
    pub fn active_lora(&self) -> Option<&Arc<FastH3Lora>> {
        self.lora.as_ref()
    }

    /// Configures VSA `min_tokens` threshold and optional dense early steps (`sparse_start_step`, `P2-4`).
    pub fn set_vsa_options(&mut self, min_tokens: usize, sparse_start_step: usize) {
        self.vsa_min_tokens = min_tokens;
        self.vsa_sparse_start_step = sparse_start_step;
    }

    /// Enables or disables INT8-QK quantized NAX VSA (`vsa_attention_forward_qk8`, `P0-2`).
    pub fn set_qk8_vsa(&mut self, enabled: bool) {
        self.use_qk8_vsa = enabled;
    }

    pub fn config(&self) -> &DitModelConfig {
        &self.cfg
    }

    pub fn schedule(&self) -> &FastH3SigmaSchedule {
        &self.modulation.schedule
    }

    pub fn precision(&self) -> DitComputePrecision {
        self.precision
    }

    pub fn residency(&self) -> DitResidencyPolicy {
        self.residency
    }

    /// Runs `context_embedder` + 2 Token Refiner blocks + `token_refiner.final_norm` on
    /// `[text_tokens, 5120]` BF16 text embeddings, producing `[text_tokens, 5376]` F32.
    ///
    /// Full-GPU execution (zero mid-block host syncs, zero CPU residual loops) with online
    /// `token_refiner` LoRA support (`P0-9`).
    pub fn refine_text(
        &self,
        text: &TextEmbedding,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
    ) -> Result<Vec<f32>, MetalError> {
        let mut stream = self.ctx.new_stream()?;
        let rows = text.tokens;
        let hidden = self.cfg.hidden_size;
        let inner = self.cfg.inner_dim();
        let ffn = self.cfg.ffn_dim;
        let heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.attention_head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let use_nax = self.ctx.has_metal4_nax() && self.ctx.has_nax_library();
        let pool = self.ctx.buffer_pool();

        let text_f32: Vec<f32> = text.values.iter().map(|v| v.to_f32()).collect();
        let text_buf = self.ctx.buffer_from_slice(&text_f32)?;
        let hidden_buf = pool.acquire(rows * hidden * 4, StorageMode::Private)?;
        let norm_buf = self.ctx.alloc_shared_uninit(rows * hidden * 4)?;
        let norm_lowp = pool.acquire(rows * hidden * 2, StorageMode::Private)?;
        let q_buf = pool.acquire(rows * inner * 2, StorageMode::Private)?;
        let k_buf = pool.acquire(rows * inner * 2, StorageMode::Private)?;
        let v_buf = pool.acquire(rows * inner * 2, StorageMode::Private)?;
        let q_normed = pool.acquire(rows * inner * 2, StorageMode::Private)?;
        let k_normed = pool.acquire(rows * inner * 2, StorageMode::Private)?;
        let attn_out = pool.acquire(rows * inner * 2, StorageMode::Private)?;
        let ff1_lowp = pool.acquire(rows * ffn * 2 * 2, StorageMode::Private)?;
        let act_lowp = pool.acquire(rows * ffn * 2, StorageMode::Private)?;
        let branch_buf = pool.acquire(rows * hidden * 4, StorageMode::Private)?;
        let lora_x_f32 = if self.online_lora.is_some() {
            Some(pool.acquire(rows * ffn * 4, StorageMode::Private)?)
        } else {
            None
        };
        let lora_t_buf = self
            .online_lora
            .as_ref()
            .filter(|l| l.max_rank > 0)
            .map(|l| pool.acquire(rows * l.max_rank * 4, StorageMode::Private))
            .transpose()?;
        let lora_delta_f32 = if self.online_lora.is_some() {
            Some(pool.acquire(rows * (ffn * 2) * 4, StorageMode::Private)?)
        } else {
            None
        };
        let lora_delta_lowp = if self.online_lora.is_some() {
            Some(pool.acquire(rows * (ffn * 2) * 2, StorageMode::Private)?)
        } else {
            None
        };
        let dummy_cos = self.ctx.buffer_from_slice(&vec![1.0f32; rows])?;
        let dummy_sin = self.ctx.buffer_from_slice(&vec![0.0f32; rows])?;

        let run_refiner_block = |stream: &mut MetalCommandStream,
                                 blk_idx: usize,
                                 blk_use_nax: bool,
                                 norm1_w: &MetalBuffer,
                                 norm2_w: &MetalBuffer,
                                 qn_w: &MetalBuffer,
                                 kn_w: &MetalBuffer,
                                 w_q: &MetalBuffer,
                                 w_k: &MetalBuffer,
                                 w_v: &MetalBuffer,
                                 w_out: &MetalBuffer,
                                 w_fc1: &MetalBuffer,
                                 w_fc2: &MetalBuffer|
         -> Result<(), MetalError> {
            let pfx = format!("token_refiner.refiner_blocks.{blk_idx}.");
            let q_name = format!("{pfx}attn.to_q.weight");
            let k_name = format!("{pfx}attn.to_k.weight");
            let v_name = format!("{pfx}attn.to_v.weight");
            let o_name = format!("{pfx}attn.to_out.0.weight");
            let f1_name = format!("{pfx}ff.net.0.proj.weight");
            let f2_name = format!("{pfx}ff.net.2.weight");

            let need_attn_x_f32 = self
                .online_lora
                .as_ref()
                .is_some_and(|l| l.has_any(&[&q_name, &k_name, &v_name]));
            if need_attn_x_f32 {
                rms_norm_f32(
                    stream,
                    &hidden_buf,
                    Some(norm1_w),
                    None,
                    &norm_buf,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
                if blk_use_nax {
                    cast_f32_to_bf16(stream, &norm_buf, &norm_lowp, rows * hidden)?;
                } else {
                    cast_f32_to_f16(stream, &norm_buf, &norm_lowp, rows * hidden)?;
                }
            } else if blk_use_nax {
                rms_norm_f32_to_bf16(
                    stream,
                    &hidden_buf,
                    Some(norm1_w),
                    None,
                    &norm_lowp,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
            } else {
                rms_norm_f32_to_f16(
                    stream,
                    &hidden_buf,
                    Some(norm1_w),
                    None,
                    &norm_lowp,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
            }

            for (name, w, dst) in [(&q_name, w_q, &q_buf), (&k_name, w_k, &k_buf), (&v_name, w_v, &v_buf)] {
                let lora_target = self
                    .online_lora
                    .as_ref()
                    .and_then(|l| l.get(name, inner, hidden));
                if blk_use_nax {
                    let lora_epi = if let (Some(lt), Some(tbuf)) = (lora_target, lora_t_buf.as_ref()) {
                        gemm_f32_mps(stream, &norm_buf, &lt.lora_a, tbuf, rows, lt.rank, hidden, None)?;
                        Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
                    } else {
                        None
                    };
                    gemm_bf16_nax_typed(
                        stream,
                        &norm_lowp,
                        w,
                        dst,
                        GemmOutputDtype::Bf16,
                        rows,
                        inner,
                        hidden,
                        &GemmEpilogue {
                            lora: lora_epi,
                            ..Default::default()
                        },
                    )?;
                } else {
                    gemm_fp16_mps(stream, &norm_lowp, w, dst, rows, inner, hidden, None)?;
                    if let (Some(lt), Some(tbuf), Some(df32), Some(df16)) = (
                        lora_target,
                        lora_t_buf.as_ref(),
                        lora_delta_f32.as_ref(),
                        lora_delta_lowp.as_ref(),
                    ) {
                        apply_online_lora_f16(stream, &norm_buf, lt, tbuf, df32, df16, dst, rows)?;
                    }
                }
            }

            if blk_use_nax {
                rope_bf16(
                    stream,
                    &q_buf,
                    Some(qn_w),
                    &dummy_cos,
                    &dummy_sin,
                    &q_normed,
                    rows,
                    heads,
                    head_dim,
                    0,
                    self.cfg.qk_norm_eps,
                )?;
                rope_bf16(
                    stream,
                    &k_buf,
                    Some(kn_w),
                    &dummy_cos,
                    &dummy_sin,
                    &k_normed,
                    rows,
                    heads,
                    head_dim,
                    0,
                    self.cfg.qk_norm_eps,
                )?;
                flash_attention_dense_bf16(
                    stream,
                    &q_normed,
                    &k_normed,
                    &v_buf,
                    &attn_out,
                    rows,
                    heads,
                    head_dim,
                    scale,
                )?;
            } else {
                rope_f16(
                    stream,
                    &q_buf,
                    Some(qn_w),
                    &dummy_cos,
                    &dummy_sin,
                    &q_normed,
                    rows,
                    heads,
                    head_dim,
                    0,
                    self.cfg.qk_norm_eps,
                )?;
                rope_f16(
                    stream,
                    &k_buf,
                    Some(kn_w),
                    &dummy_cos,
                    &dummy_sin,
                    &k_normed,
                    rows,
                    heads,
                    head_dim,
                    0,
                    self.cfg.qk_norm_eps,
                )?;
                flash_attention_dense_f16(
                    stream,
                    &q_normed,
                    &k_normed,
                    &v_buf,
                    &attn_out,
                    rows,
                    heads,
                    head_dim,
                    scale,
                )?;
            }

            // Out-proj + residual (full GPU, 0 syncs!)
            let out_lora = self
                .online_lora
                .as_ref()
                .and_then(|l| l.get(&o_name, hidden, inner));
            if blk_use_nax {
                let lora_epi = if let (Some(lt), Some(xf32), Some(tbuf)) =
                    (out_lora, lora_x_f32.as_ref(), lora_t_buf.as_ref())
                {
                    cast_bf16_to_f32(stream, &attn_out, xf32, rows * inner)?;
                    gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, rows, lt.rank, inner, None)?;
                    Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
                } else {
                    None
                };
                gemm_bf16_nax(
                    stream,
                    &attn_out,
                    w_out,
                    &hidden_buf,
                    rows,
                    hidden,
                    inner,
                    &GemmEpilogue {
                        residual_add: true,
                        lora: lora_epi,
                        ..Default::default()
                    },
                )?;
            } else {
                gemm_fp16_to_f32_mps(stream, &attn_out, w_out, &branch_buf, rows, hidden, inner, None)?;
                if let (Some(lt), Some(xf32), Some(tbuf), Some(df32)) = (
                    out_lora,
                    lora_x_f32.as_ref(),
                    lora_t_buf.as_ref(),
                    lora_delta_f32.as_ref(),
                ) {
                    cast_f16_to_f32(stream, &attn_out, xf32, rows * inner)?;
                    apply_online_lora_f32(stream, xf32, lt, tbuf, df32, &branch_buf, rows)?;
                }
                gated_residual_f32(stream, &hidden_buf, &branch_buf, None, None, 0, 1.0, rows, hidden)?;
            }

            // MLP norm -> fc1 -> SwiGLU -> fc2 + residual (full GPU, 0 syncs!)
            let fc1_lora = self
                .online_lora
                .as_ref()
                .and_then(|l| l.get(&f1_name, ffn * 2, hidden));
            let fc2_lora = self
                .online_lora
                .as_ref()
                .and_then(|l| l.get(&f2_name, hidden, ffn));

            if fc1_lora.is_some() {
                rms_norm_f32(
                    stream,
                    &hidden_buf,
                    Some(norm2_w),
                    None,
                    &norm_buf,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
                if blk_use_nax {
                    cast_f32_to_bf16(stream, &norm_buf, &norm_lowp, rows * hidden)?;
                } else {
                    cast_f32_to_f16(stream, &norm_buf, &norm_lowp, rows * hidden)?;
                }
            } else if blk_use_nax {
                rms_norm_f32_to_bf16(
                    stream,
                    &hidden_buf,
                    Some(norm2_w),
                    None,
                    &norm_lowp,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
            } else {
                rms_norm_f32_to_f16(
                    stream,
                    &hidden_buf,
                    Some(norm2_w),
                    None,
                    &norm_lowp,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
            }

            if blk_use_nax {
                let f1_epi = if let (Some(lt), Some(tbuf)) = (fc1_lora, lora_t_buf.as_ref()) {
                    gemm_f32_mps(stream, &norm_buf, &lt.lora_a, tbuf, rows, lt.rank, hidden, None)?;
                    Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
                } else {
                    None
                };
                gemm_bf16_nax_typed(
                    stream,
                    &norm_lowp,
                    w_fc1,
                    &ff1_lowp,
                    GemmOutputDtype::Bf16,
                    rows,
                    ffn * 2,
                    hidden,
                    &GemmEpilogue {
                        lora: f1_epi,
                        ..Default::default()
                    },
                )?;
                swiglu_bf16(stream, &ff1_lowp, &act_lowp, rows, ffn)?;
                let f2_epi = if let (Some(lt), Some(xf32), Some(tbuf)) =
                    (fc2_lora, lora_x_f32.as_ref(), lora_t_buf.as_ref())
                {
                    cast_bf16_to_f32(stream, &act_lowp, xf32, rows * ffn)?;
                    gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, rows, lt.rank, ffn, None)?;
                    Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
                } else {
                    None
                };
                gemm_bf16_nax(
                    stream,
                    &act_lowp,
                    w_fc2,
                    &hidden_buf,
                    rows,
                    hidden,
                    ffn,
                    &GemmEpilogue {
                        residual_add: true,
                        lora: f2_epi,
                        ..Default::default()
                    },
                )
            } else {
                gemm_fp16_mps(stream, &norm_lowp, w_fc1, &ff1_lowp, rows, ffn * 2, hidden, None)?;
                if let (Some(lt), Some(tbuf), Some(df32), Some(df16)) = (
                    fc1_lora,
                    lora_t_buf.as_ref(),
                    lora_delta_f32.as_ref(),
                    lora_delta_lowp.as_ref(),
                ) {
                    apply_online_lora_f16(stream, &norm_buf, lt, tbuf, df32, df16, &ff1_lowp, rows)?;
                }
                swiglu_f16(stream, &ff1_lowp, &act_lowp, rows, ffn)?;
                gemm_fp16_to_f32_mps(stream, &act_lowp, w_fc2, &branch_buf, rows, hidden, ffn, None)?;
                if let (Some(lt), Some(xf32), Some(tbuf), Some(df32)) = (
                    fc2_lora,
                    lora_x_f32.as_ref(),
                    lora_t_buf.as_ref(),
                    lora_delta_f32.as_ref(),
                ) {
                    cast_f16_to_f32(stream, &act_lowp, xf32, rows * ffn)?;
                    apply_online_lora_f32(stream, xf32, lt, tbuf, df32, &branch_buf, rows)?;
                }
                gated_residual_f32(stream, &hidden_buf, &branch_buf, None, None, 0, 1.0, rows, hidden)
            }
        };

        if let Some(refiner) = &self.refiner {
            gemm_f32_mps(
                &mut stream,
                &text_buf,
                &refiner.cond_w,
                &hidden_buf,
                rows,
                hidden,
                self.cfg.text_dim,
                Some(&refiner.cond_b),
            )?;
            for (blk_idx, blk) in refiner.blocks.iter().enumerate() {
                trace.inc_node(nodes.refiner_block(blk_idx));
                run_refiner_block(
                    &mut stream,
                    blk_idx,
                    refiner.use_nax,
                    &blk.norm1_w,
                    &blk.norm2_w,
                    &blk.qn_w,
                    &blk.kn_w,
                    &blk.w_q,
                    &blk.w_k,
                    &blk.w_v,
                    &blk.w_out,
                    &blk.w_fc1,
                    &blk.w_fc2,
                )?;
            }
            rms_norm_f32(
                &mut stream,
                &hidden_buf,
                Some(&refiner.final_norm_w),
                None,
                &norm_buf,
                rows,
                hidden,
                self.cfg.norm_eps,
            )?;
            stream.sync()?;
        } else {
            let index = SafetensorsIndex::open_dir(&self.transformer_dir)?;
            let mut cond_w = read_tensor_as_f32(&index, "context_embedder.weight")?;
            if let Some(lora) = &self.lora {
                lora.fuse_into_f32("context_embedder.weight", &mut cond_w, hidden, self.cfg.text_dim);
            }
            let cond_b = read_tensor_as_f32(&index, "context_embedder.bias")?;
            let cond_w_buf = self.ctx.buffer_from_slice(&cond_w)?;
            let cond_b_buf = self.ctx.buffer_from_slice(&cond_b)?;
            gemm_f32_mps(
                &mut stream,
                &text_buf,
                &cond_w_buf,
                &hidden_buf,
                rows,
                hidden,
                self.cfg.text_dim,
                Some(&cond_b_buf),
            )?;

            let load_w = |name: &str| -> Result<MetalBuffer, MetalError> {
                if use_nax {
                    self.ctx.buffer_from_slice(&read_tensor_as_bf16(&index, name)?)
                } else {
                    self.ctx.buffer_from_slice(&read_tensor_as_f16(&index, name)?)
                }
            };
            for blk in 0..self.cfg.num_refiner_layers {
                trace.inc_node(nodes.refiner_block(blk));
                let pfx = format!("token_refiner.refiner_blocks.{blk}.");
                let norm1_w = self
                    .ctx
                    .buffer_from_slice(&read_tensor_as_f32(&index, &format!("{pfx}norm1.weight"))?)?;
                let norm2_w = self
                    .ctx
                    .buffer_from_slice(&read_tensor_as_f32(&index, &format!("{pfx}norm2.weight"))?)?;
                let qn_w = self.ctx.buffer_from_slice(&read_tensor_as_f32(
                    &index,
                    &format!("{pfx}attn.norm_q.weight"),
                )?)?;
                let kn_w = self.ctx.buffer_from_slice(&read_tensor_as_f32(
                    &index,
                    &format!("{pfx}attn.norm_k.weight"),
                )?)?;
                let w_q = load_w(&format!("{pfx}attn.to_q.weight"))?;
                let w_k = load_w(&format!("{pfx}attn.to_k.weight"))?;
                let w_v = load_w(&format!("{pfx}attn.to_v.weight"))?;
                let w_out = load_w(&format!("{pfx}attn.to_out.0.weight"))?;
                let w_fc1 = load_w(&format!("{pfx}ff.net.0.proj.weight"))?;
                let w_fc2 = load_w(&format!("{pfx}ff.net.2.weight"))?;
                run_refiner_block(
                    &mut stream,
                    blk,
                    use_nax,
                    &norm1_w,
                    &norm2_w,
                    &qn_w,
                    &kn_w,
                    &w_q,
                    &w_k,
                    &w_v,
                    &w_out,
                    &w_fc1,
                    &w_fc2,
                )?;
                // Sync once per transient layer before dropping its temporary weight buffers.
                stream.sync()?;
            }

            let final_norm_w = self.ctx.buffer_from_slice(&read_tensor_as_f32(
                &index,
                "token_refiner.final_norm.weight",
            )?)?;
            rms_norm_f32(
                &mut stream,
                &hidden_buf,
                Some(&final_norm_w),
                None,
                &norm_buf,
                rows,
                hidden,
                self.cfg.norm_eps,
            )?;
            stream.sync()?;
        }

        let out = norm_buf.as_slice::<f32>()?.to_vec();
        for buf in [
            hidden_buf,
            norm_lowp,
            q_buf,
            k_buf,
            v_buf,
            q_normed,
            k_normed,
            attn_out,
            ff1_lowp,
            act_lowp,
            branch_buf,
        ] {
            pool.release(buf);
        }
        if let Some(b) = lora_x_f32 {
            pool.release(b);
        }
        if let Some(b) = lora_t_buf {
            pool.release(b);
        }
        if let Some(b) = lora_delta_f32 {
            pool.release(b);
        }
        if let Some(b) = lora_delta_lowp {
            pool.release(b);
        }
        Ok(out)
    }

    /// Runs the full multi-step T2AV denoising loop in place on `(video_latent, audio_latent)`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_t2av(
        &self,
        refined_text: &[f32],
        layout: &PackedT2avLayout,
        video_latent: &mut [f32],
        audio_latent: &mut [f32],
        vsa_sparsity: f64,
        trace: &TraceRegistry,
        nodes: &VideoGraphNodes,
        cancel_flag: &AtomicBool,
        mut on_step: impl FnMut(usize, usize),
    ) -> Result<DenoiseMetrics, MetalError> {
        let steps = self.modulation.schedule.steps;
        let seq_len = layout.total_tokens;
        let hidden = self.cfg.hidden_size;
        let inner = self.cfg.inner_dim();
        let ffn = self.cfg.ffn_dim;
        let heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.attention_head_dim;
        let rot_dim = self.cfg.rope_rot_dim();
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let pool = self.ctx.buffer_pool();

        // Build RoPE tables (with 256x256 0.5x spatial scale, P2-5), rtype, Hadamard signs, and VSA scratch once!
        let (rope_cos, rope_sin) = layout.build_rope_tables(&self.cfg);
        let rope_cos_buf = self.ctx.buffer_from_slice(&rope_cos)?;
        let rope_sin_buf = self.ctx.buffer_from_slice(&rope_sin)?;
        let rtype_buf = self.ctx.buffer_from_slice(&layout.rtype)?;
        let zero_rtype_video = self.ctx.buffer_from_slice(&vec![0u8; layout.video_rows])?;
        let zero_rtype_audio = self.ctx.buffer_from_slice(&vec![0u8; layout.audio_rows])?;
        let hadamard_signs: Vec<f32> = (0..hidden)
            .map(|c| hadamard_sign(c, DEFAULT_HADAMARD_SEED))
            .collect();
        let hadamard_signs_buf = self.ctx.buffer_from_slice(&hadamard_signs)?;
        let num_tiles = layout.vsa_plan.num_tiles();
        if num_tiles == 0 || num_tiles > FASTH3_MAX_VSA_TILES {
            return Err(MetalError::InvalidShape(format!(
                "VSA tile count {num_tiles} exceeds maximum supported {FASTH3_MAX_VSA_TILES} (text_tokens={}, audio_rows={}, video_rows={})",
                layout.text_tokens, layout.audio_rows, layout.video_rows
            )));
        }
        let vsa_scratch = VsaScratch::new(&self.ctx, &layout.vsa_plan, heads, head_dim)?;

        // Reusable pooled GPU activations across all 50 blocks x 4 steps!
        let mut hidden_buf = self.ctx.alloc_shared_uninit(seq_len * hidden * 4)?;
        let branch_f32_buf = pool.acquire(seq_len * hidden * 4, StorageMode::Private)?;
        let q_raw = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;
        let k_raw = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;
        let v_buf = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;
        let gate_buf = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;
        let q_rot = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;
        let k_rot = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;
        let attn_out = pool.acquire(seq_len * inner * 2, StorageMode::Private)?;

        let has_nax_quant = matches!(
            self.storage,
            DitCoreStorage::NaxQuantResident(_) | DitCoreStorage::NaxQuantHybrid { .. }
        );
        let has_non_quant = !matches!(self.storage, DitCoreStorage::NaxQuantResident(_));
        let has_online_lora = self.online_lora.is_some();
        let use_qk8_vsa =
            self.use_qk8_vsa && self.ctx.has_metal4_nax() && self.ctx.has_nax_library();

        let act_i8_buf = if has_nax_quant {
            Some(pool.acquire(seq_len * ffn, StorageMode::Private)?) // covers K = 5376, 7168, 14336
        } else {
            None
        };
        let act_scales_buf = if has_nax_quant {
            Some(pool.acquire(seq_len * 4, StorageMode::Private)?)
        } else {
            None
        };
        // Fused `fc1_swiglu_hadamard_q8_nax` scratch (half the size of `[seq_len, 2*ffn]`!)
        let rot_bf16_buf = if has_nax_quant {
            Some(pool.acquire(seq_len * ffn * 2, StorageMode::Private)?)
        } else {
            None
        };
        let row_amax_u32_buf = if has_nax_quant {
            Some(pool.acquire(seq_len * 4, StorageMode::Private)?)
        } else {
            None
        };
        // Split-K partial F32 scratch for `out_proj` (K=7168) and `fc2` (K=14336) when `recommended_split_k > 1`.
        let max_sk = recommended_split_k(seq_len, hidden, inner)
            .max(recommended_split_k(seq_len, hidden, ffn));
        let splitk_partial_buf = if has_nax_quant && max_sk > 1 {
            Some(pool.acquire(max_sk * seq_len * hidden * 4, StorageMode::Private)?)
        } else {
            None
        };
        // Needed for INT4-MLP / W4A8 or FC1 LoRA fallback or streamed BF16/FP16 paths.
        let need_ff1_lowp = has_non_quant
            || has_online_lora
            || matches!(
                self.precision,
                DitComputePrecision::Metal4NaxInt4Mlp | DitComputePrecision::Metal4NaxW4A8
            );
        let ff1_lowp_buf = if need_ff1_lowp {
            Some(pool.acquire(seq_len * ffn * 2 * 2, StorageMode::Private)?)
        } else {
            None
        };
        // Optional QK8 VSA buffers (`quantize_qk_int8` + `vsa_attention_forward_qk8`).
        let qk8_q_i8 = if use_qk8_vsa {
            Some(pool.acquire(seq_len * inner, StorageMode::Private)?)
        } else {
            None
        };
        let qk8_k_i8 = if use_qk8_vsa {
            Some(pool.acquire(seq_len * inner, StorageMode::Private)?)
        } else {
            None
        };
        let qk8_q_sc = if use_qk8_vsa {
            Some(pool.acquire(seq_len * heads * 4, StorageMode::Private)?)
        } else {
            None
        };
        let qk8_k_sc = if use_qk8_vsa {
            Some(pool.acquire(seq_len * heads * 4, StorageMode::Private)?)
        } else {
            None
        };

        // Scratch for non-quantized paths (Hybrid tail, M1-M4 MPS FP16, TwoBlockStream) + online LoRA
        let norm_f32_buf = if has_non_quant || has_online_lora {
            Some(pool.acquire(seq_len * ffn * 4, StorageMode::Private)?) // large enough for hidden, inner, and ffn!
        } else {
            None
        };
        let act_lowp_buf = if has_non_quant {
            Some(pool.acquire(seq_len * ffn * 2, StorageMode::Private)?)
        } else {
            None
        };
        let need_mps_qkv_buf = matches!(self.storage, DitCoreStorage::MpsFp16Hybrid { .. });
        let mps_qkv_f16_buf = if need_mps_qkv_buf {
            Some(pool.acquire(seq_len * 3 * inner * 2, StorageMode::Private)?)
        } else {
            None
        };
        let need_mps_w_scratch = matches!(
            self.storage,
            DitCoreStorage::MpsFp16Hybrid {
                stream_start_layer,
                ..
            } if stream_start_layer < self.cfg.num_layers
        ) || matches!(
            self.storage,
            DitCoreStorage::TwoBlockStream {
                use_nax_bf16: false,
                ..
            }
        );
        let mut mps_w_f16 = if need_mps_w_scratch {
            Some(pool.acquire(ffn * 2 * hidden * 2, StorageMode::Shared)?)
        } else {
            None
        };

        // Online LoRA scratch (zero per-block allocation!)
        let lora_t_buf = self
            .online_lora
            .as_ref()
            .filter(|l| l.max_rank > 0)
            .map(|l| pool.acquire(seq_len * l.max_rank * 4, StorageMode::Private))
            .transpose()?;
        let lora_delta_f32_buf = if has_online_lora {
            Some(pool.acquire(seq_len * (ffn * 2) * 4, StorageMode::Private)?)
        } else {
            None
        };
        let lora_delta_f16_buf = if has_online_lora {
            Some(pool.acquire(seq_len * (ffn * 2) * 2, StorageMode::Private)?)
        } else {
            None
        };

        // Input/output small staging buffers
        let mut video_in_buf = self
            .ctx
            .alloc_shared_uninit(layout.video_rows * self.cfg.video_patch_dim() * 4)?;
        let mut audio_in_buf = self
            .ctx
            .alloc_shared_uninit(layout.audio_rows * self.cfg.audio_in_channels * 4)?;
        let video_emb_buf = self.ctx.alloc_shared_uninit(layout.video_rows * hidden * 4)?;
        let audio_emb_buf = self.ctx.alloc_shared_uninit(layout.audio_rows * hidden * 4)?;
        let mut final_video_in = self.ctx.alloc_shared_uninit(layout.video_rows * hidden * 4)?;
        let mut final_audio_in = self.ctx.alloc_shared_uninit(layout.audio_rows * hidden * 4)?;
        let final_video_norm = pool.acquire(layout.video_rows * hidden * 4, StorageMode::Private)?;
        let final_audio_norm = pool.acquire(layout.audio_rows * hidden * 4, StorageMode::Private)?;
        let video_out_buf = self
            .ctx
            .alloc_shared_uninit(layout.video_rows * self.cfg.video_patch_dim() * 4)?;
        let audio_out_buf = self
            .ctx
            .alloc_shared_uninit(layout.audio_rows * self.cfg.audio_in_channels * 4)?;

        // Lock-free 3-slot 8-thread SSD streamer (`StreamerConfig`, P0-3) for streaming/hybrid modes!
        let streamer = match &self.storage {
            DitCoreStorage::NaxQuantHybrid {
                stream_start_layer,
                index,
                ..
            }
            | DitCoreStorage::MpsFp16Hybrid {
                stream_start_layer,
                index,
                ..
            } if *stream_start_layer < self.cfg.num_layers => {
                let specs = build_fasth3_core_stream_specs(*stream_start_layer, self.cfg.num_layers);
                let loras = self
                    .lora
                    .as_deref()
                    .map(|l| l.streamer_patches(self.cfg.num_layers))
                    .unwrap_or_default();
                Some((
                    *stream_start_layer,
                    SsdBlockStreamer::with_config(
                        &self.ctx,
                        Arc::clone(index),
                        specs,
                        StreamerConfig {
                            block_loras: loras,
                            ..StreamerConfig::default()
                        },
                    )?,
                ))
            }
            DitCoreStorage::TwoBlockStream { index, .. } => {
                let specs = build_fasth3_core_stream_specs(0, self.cfg.num_layers);
                let loras = self
                    .lora
                    .as_deref()
                    .map(|l| l.streamer_patches(self.cfg.num_layers))
                    .unwrap_or_default();
                Some((
                    0usize,
                    SsdBlockStreamer::with_config(
                        &self.ctx,
                        Arc::clone(index),
                        specs,
                        StreamerConfig {
                            block_loras: loras,
                            ..StreamerConfig::default()
                        },
                    )?,
                ))
            }
            _ => None,
        };

        let mut stream = self.ctx.new_stream()?;
        let t_start = Instant::now();
        let mut steps_executed = 0usize;

        for step in 0..steps {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(MetalError::Kernel(format!(
                    "cancelled before DiT step {step}/{steps}"
                )));
            }
            on_step(step, steps);

            let step_sparsity = effective_vsa_sparsity(
                vsa_sparsity,
                seq_len,
                step,
                self.vsa_min_tokens,
                self.vsa_sparse_start_step,
            );

            // 1. Patchify video (and reorder into 4x4x4 VSA cube order) + pack audio
            let v_patch = patchify_video(
                video_latent,
                self.cfg.in_channels,
                layout.latent_t,
                layout.latent_h,
                layout.latent_w,
            );
            let v_reordered = layout
                .vsa_plan
                .reorder_video(&v_patch, self.cfg.video_patch_dim());
            let a_packed = pack_audio(audio_latent, self.cfg.audio_in_channels, layout.audio_frames);

            video_in_buf.copy_from_slice(&v_reordered)?;
            audio_in_buf.copy_from_slice(&a_packed)?;

            gemm_f32_mps(
                &mut stream,
                &video_in_buf,
                &self.io.proj_in_w,
                &video_emb_buf,
                layout.video_rows,
                hidden,
                self.cfg.video_patch_dim(),
                Some(&self.io.proj_in_b),
            )?;
            gemm_f32_mps(
                &mut stream,
                &audio_in_buf,
                &self.io.audio_in_w,
                &audio_emb_buf,
                layout.audio_rows,
                hidden,
                self.cfg.audio_in_channels,
                Some(&self.io.audio_in_b),
            )?;
            stream.sync()?;

            // Assemble packed hidden sequence [text | audio | video]
            {
                let dst = hidden_buf.as_mut_slice::<f32>()?;
                let text_elems = layout.text_tokens * hidden;
                let audio_elems = layout.audio_rows * hidden;
                let video_elems = layout.video_rows * hidden;
                dst[0..text_elems].copy_from_slice(&refined_text[0..text_elems]);
                dst[text_elems..text_elems + audio_elems]
                    .copy_from_slice(audio_emb_buf.as_slice::<f32>()?);
                dst[text_elems + audio_elems..text_elems + audio_elems + video_elems]
                    .copy_from_slice(video_emb_buf.as_slice::<f32>()?);
            }

            // 2. Run all 50 DiT blocks (with lock-free 3-slot prefetch pipelining when streaming)
            if let Some((_, ref s)) = streamer {
                s.prefetch(0)?;
                if s.num_blocks() > 1 {
                    s.prefetch(1)?;
                }
            }

            // Track whether previous NAX block left its MLP output in `branch_f32_buf` for
            // cross-block `gate_residual_adaln_hadamard_q8` fusion!
            let mut pending_prev_mlp_gate: Option<&MetalBuffer> = None;

            for blk in 0..self.cfg.num_layers {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(MetalError::Kernel(format!(
                        "cancelled during DiT step {step} block {blk}"
                    )));
                }
                trace.inc_node(nodes.dit_block(blk));
                let blk_mod = &self.modulation.blocks[blk][step];

                match &self.storage {
                    DitCoreStorage::NaxQuantResident(blocks) => {
                        let fuse_next_block = blk + 1 < self.cfg.num_layers;
                        run_nax_quantized_dit_block(
                            &mut stream,
                            blk,
                            &blocks[blk],
                            blk_mod,
                            pending_prev_mlp_gate,
                            fuse_next_block,
                            self.online_lora.as_ref(),
                            &hidden_buf,
                            &branch_f32_buf,
                            &rtype_buf,
                            &hadamard_signs_buf,
                            &rope_cos_buf,
                            &rope_sin_buf,
                            act_i8_buf.as_ref().expect("act_i8"),
                            act_scales_buf.as_ref().expect("act_scales"),
                            rot_bf16_buf.as_ref().expect("rot_bf16"),
                            row_amax_u32_buf.as_ref().expect("row_amax_u32"),
                            splitk_partial_buf.as_ref(),
                            ff1_lowp_buf.as_ref(),
                            norm_f32_buf.as_ref(),
                            lora_t_buf.as_ref(),
                            lora_delta_f32_buf.as_ref(),
                            lora_delta_f16_buf.as_ref(),
                            &q_raw,
                            &k_raw,
                            &v_buf,
                            &gate_buf,
                            &q_rot,
                            &k_rot,
                            &attn_out,
                            qk8_q_i8.as_ref(),
                            qk8_k_i8.as_ref(),
                            qk8_q_sc.as_ref(),
                            qk8_k_sc.as_ref(),
                            &layout.vsa_plan,
                            &vsa_scratch,
                            seq_len,
                            hidden,
                            inner,
                            ffn,
                            heads,
                            head_dim,
                            rot_dim,
                            attn_scale,
                            step_sparsity,
                            self.cfg.norm_eps,
                            self.cfg.qk_norm_eps,
                        )?;
                        pending_prev_mlp_gate = if fuse_next_block {
                            Some(&blk_mod.mlp_gate)
                        } else {
                            None
                        };
                        if (blk + 1).is_multiple_of(10) {
                            stream.commit()?;
                        }
                    }
                    DitCoreStorage::NaxQuantHybrid {
                        resident,
                        stream_start_layer,
                        streamed_qk_norms,
                        ..
                    } => {
                        if blk < *stream_start_layer {
                            let fuse_next_block = blk + 1 < *stream_start_layer;
                            run_nax_quantized_dit_block(
                                &mut stream,
                                blk,
                                &resident[blk],
                                blk_mod,
                                pending_prev_mlp_gate,
                                fuse_next_block,
                                self.online_lora.as_ref(),
                                &hidden_buf,
                                &branch_f32_buf,
                                &rtype_buf,
                                &hadamard_signs_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                act_i8_buf.as_ref().expect("act_i8"),
                                act_scales_buf.as_ref().expect("act_scales"),
                                rot_bf16_buf.as_ref().expect("rot_bf16"),
                                row_amax_u32_buf.as_ref().expect("row_amax_u32"),
                                splitk_partial_buf.as_ref(),
                                ff1_lowp_buf.as_ref(),
                                norm_f32_buf.as_ref(),
                                lora_t_buf.as_ref(),
                                lora_delta_f32_buf.as_ref(),
                                lora_delta_f16_buf.as_ref(),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                qk8_q_i8.as_ref(),
                                qk8_k_i8.as_ref(),
                                qk8_q_sc.as_ref(),
                                qk8_k_sc.as_ref(),
                                &layout.vsa_plan,
                                &vsa_scratch,
                                seq_len,
                                hidden,
                                inner,
                                ffn,
                                heads,
                                head_dim,
                                rot_dim,
                                attn_scale,
                                step_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            pending_prev_mlp_gate = if fuse_next_block {
                                Some(&blk_mod.mlp_gate)
                            } else {
                                None
                            };
                            if (blk + 1).is_multiple_of(10) {
                                stream.commit()?;
                            }
                        } else {
                            let (base, s) = streamer.as_ref().expect("nax hybrid streamer");
                            let s_idx = blk - base;
                            let guard = s.acquire(s_idx)?;
                            if s_idx + 1 < s.num_blocks() {
                                s.prefetch(s_idx + 1)?;
                            } else if step + 1 < steps {
                                s.prefetch(0)?;
                            }
                            let (norm_q, norm_k) = &streamed_qk_norms[s_idx];
                            run_streamed_dit_block(
                                &mut stream,
                                true,
                                blk,
                                &guard,
                                norm_q,
                                norm_k,
                                blk_mod,
                                self.online_lora.as_ref(),
                                &hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                norm_f32_buf.as_ref().expect("norm_f32"),
                                act_lowp_buf.as_ref().expect("act_lowp"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_lowp_buf.as_ref().expect("ff1_lowp"),
                                &branch_f32_buf,
                                None,
                                lora_t_buf.as_ref(),
                                lora_delta_f32_buf.as_ref(),
                                lora_delta_f16_buf.as_ref(),
                                &layout.vsa_plan,
                                &vsa_scratch,
                                seq_len,
                                hidden,
                                inner,
                                ffn,
                                heads,
                                head_dim,
                                rot_dim,
                                attn_scale,
                                step_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            // Async completion-handler release (ZERO blocking `stream.sync()`, P0-3!)
                            guard.release_after_stream(&mut stream, true)?;
                        }
                    }
                    DitCoreStorage::MpsFp16Hybrid {
                        resident,
                        stream_start_layer,
                        streamed_qk_norms,
                        ..
                    } => {
                        if blk < *stream_start_layer {
                            run_mps_fp16_dit_block(
                                &mut stream,
                                blk,
                                &resident[blk],
                                blk_mod,
                                self.online_lora.as_ref(),
                                &hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                norm_f32_buf.as_ref().expect("norm_f32"),
                                act_lowp_buf.as_ref().expect("act_lowp"),
                                mps_qkv_f16_buf.as_ref().expect("mps_qkv_f16"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_lowp_buf.as_ref().expect("ff1_lowp"),
                                &branch_f32_buf,
                                lora_t_buf.as_ref(),
                                lora_delta_f32_buf.as_ref(),
                                lora_delta_f16_buf.as_ref(),
                                &layout.vsa_plan,
                                &vsa_scratch,
                                seq_len,
                                hidden,
                                inner,
                                ffn,
                                heads,
                                head_dim,
                                rot_dim,
                                attn_scale,
                                step_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            if (blk + 1).is_multiple_of(8) {
                                stream.commit()?;
                            }
                        } else {
                            let (base, s) = streamer.as_ref().expect("hybrid streamer");
                            let s_idx = blk - base;
                            let guard = s.acquire(s_idx)?;
                            if s_idx + 1 < s.num_blocks() {
                                s.prefetch(s_idx + 1)?;
                            } else if step + 1 < steps {
                                s.prefetch(0)?;
                            }
                            let (norm_q, norm_k) = &streamed_qk_norms[s_idx];
                            run_streamed_dit_block(
                                &mut stream,
                                false,
                                blk,
                                &guard,
                                norm_q,
                                norm_k,
                                blk_mod,
                                self.online_lora.as_ref(),
                                &hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                norm_f32_buf.as_ref().expect("norm_f32"),
                                act_lowp_buf.as_ref().expect("act_lowp"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_lowp_buf.as_ref().expect("ff1_lowp"),
                                &branch_f32_buf,
                                mps_w_f16.as_mut(),
                                lora_t_buf.as_ref(),
                                lora_delta_f32_buf.as_ref(),
                                lora_delta_f16_buf.as_ref(),
                                &layout.vsa_plan,
                                &vsa_scratch,
                                seq_len,
                                hidden,
                                inner,
                                ffn,
                                heads,
                                head_dim,
                                rot_dim,
                                attn_scale,
                                step_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            guard.release_after_stream(&mut stream, true)?;
                        }
                    }
                    DitCoreStorage::TwoBlockStream {
                        use_nax_bf16,
                        streamed_qk_norms,
                        ..
                    } => {
                        let (_, s) = streamer.as_ref().expect("two-block streamer");
                        let guard = s.acquire(blk)?;
                        if blk + 1 < s.num_blocks() {
                            s.prefetch(blk + 1)?;
                        } else if step + 1 < steps {
                            s.prefetch(0)?;
                        }
                        let (norm_q, norm_k) = &streamed_qk_norms[blk];
                        run_streamed_dit_block(
                            &mut stream,
                            *use_nax_bf16,
                            blk,
                            &guard,
                            norm_q,
                            norm_k,
                            blk_mod,
                            self.online_lora.as_ref(),
                            &hidden_buf,
                            &rtype_buf,
                            &rope_cos_buf,
                            &rope_sin_buf,
                            norm_f32_buf.as_ref().expect("norm_f32"),
                            act_lowp_buf.as_ref().expect("act_lowp"),
                            &q_raw,
                            &k_raw,
                            &v_buf,
                            &gate_buf,
                            &q_rot,
                            &k_rot,
                            &attn_out,
                            ff1_lowp_buf.as_ref().expect("ff1_lowp"),
                            &branch_f32_buf,
                            mps_w_f16.as_mut(),
                            lora_t_buf.as_ref(),
                            lora_delta_f32_buf.as_ref(),
                            lora_delta_f16_buf.as_ref(),
                            &layout.vsa_plan,
                            &vsa_scratch,
                            seq_len,
                            hidden,
                            inner,
                            ffn,
                            heads,
                            head_dim,
                            rot_dim,
                            attn_scale,
                            step_sparsity,
                            self.cfg.norm_eps,
                            self.cfg.qk_norm_eps,
                        )?;
                        guard.release_after_stream(&mut stream, true)?;
                    }
                }
            }

            // 3. Final modulated RMSNorm + video/audio velocity output heads
            stream.sync()?;
            {
                let h_all = hidden_buf.as_slice::<f32>()?;
                let a0 = layout.audio_start * hidden;
                let a1 = a0 + layout.audio_rows * hidden;
                let v0 = layout.video_start * hidden;
                let v1 = v0 + layout.video_rows * hidden;
                final_audio_in.copy_from_slice(&h_all[a0..a1])?;
                final_video_in.copy_from_slice(&h_all[v0..v1])?;
            }

            let final_mod = &self.modulation.final_steps[step];
            rms_norm_f32(
                &mut stream,
                &final_audio_in,
                None,
                Some((&final_mod.audio_mod_rmsnorm, &zero_rtype_audio, 2 * hidden)),
                &final_audio_norm,
                layout.audio_rows,
                hidden,
                self.cfg.final_norm_eps,
            )?;
            rms_norm_f32(
                &mut stream,
                &final_video_in,
                None,
                Some((&final_mod.video_mod_rmsnorm, &zero_rtype_video, 2 * hidden)),
                &final_video_norm,
                layout.video_rows,
                hidden,
                self.cfg.final_norm_eps,
            )?;

            gemm_f32_mps(
                &mut stream,
                &final_audio_norm,
                &self.io.audio_out_w,
                &audio_out_buf,
                layout.audio_rows,
                self.cfg.audio_in_channels,
                hidden,
                Some(&self.io.audio_out_b),
            )?;
            gemm_f32_mps(
                &mut stream,
                &final_video_norm,
                &self.io.proj_out_w,
                &video_out_buf,
                layout.video_rows,
                self.cfg.video_patch_dim(),
                hidden,
                Some(&self.io.proj_out_b),
            )?;
            stream.sync()?;

            // 4. Restore VSA cube order -> unpatchify/unpack -> Euler step
            let v_out_cube = video_out_buf.as_slice::<f32>()?;
            let v_out_raster = layout
                .vsa_plan
                .restore_video(v_out_cube, self.cfg.video_patch_dim());
            let v_vel = unpatchify_video(
                &v_out_raster,
                self.cfg.in_channels,
                layout.latent_t,
                layout.latent_h,
                layout.latent_w,
            );
            let a_vel = unpack_audio(
                audio_out_buf.as_slice::<f32>()?,
                self.cfg.audio_in_channels,
                layout.audio_frames,
            );

            euler_velocity_step(
                video_latent,
                &v_vel,
                self.modulation.schedule.video[step],
                self.modulation.schedule.video[step + 1],
            );
            euler_velocity_step(
                audio_latent,
                &a_vel,
                self.modulation.schedule.audio[step],
                self.modulation.schedule.audio[step + 1],
            );

            steps_executed += 1;
            on_step(step + 1, steps);
        }

        if let Some((_, ref s)) = streamer {
            s.mark_idle_slots_volatile();
        }

        // Return pooled scratch buffers to `MetalBufferPool` (and mark volatile on release, P0-8).
        let mut to_recycle = vec![
            branch_f32_buf,
            q_raw,
            k_raw,
            v_buf,
            gate_buf,
            q_rot,
            k_rot,
            attn_out,
            final_video_norm,
            final_audio_norm,
        ];
        for b in [
            act_i8_buf,
            act_scales_buf,
            rot_bf16_buf,
            row_amax_u32_buf,
            splitk_partial_buf,
            ff1_lowp_buf,
            qk8_q_i8,
            qk8_k_i8,
            qk8_q_sc,
            qk8_k_sc,
            norm_f32_buf,
            act_lowp_buf,
            mps_qkv_f16_buf,
            mps_w_f16,
            lora_t_buf,
            lora_delta_f32_buf,
            lora_delta_f16_buf,
        ]
        .into_iter()
        .flatten()
        {
            to_recycle.push(b);
        }
        for buf in to_recycle {
            pool.release(buf);
        }
        pool.mark_all_volatile();

        let total_dit_secs = t_start.elapsed().as_secs_f64();
        let sec_per_dit_step = if steps_executed > 0 {
            total_dit_secs / steps_executed as f64
        } else {
            0.0
        };
        Ok(DenoiseMetrics {
            steps_executed,
            total_dit_secs,
            sec_per_dit_step,
        })
    }
}

fn build_fasth3_core_stream_specs(start_layer: usize, num_layers: usize) -> Vec<StreamBlockSpec> {
    // Tiny 1D `norm_q`/`norm_k` (~51 KiB total) are preloaded at startup, so stream ONLY the 7 big matrices!
    (start_layer..num_layers)
        .enumerate()
        .map(|(block_index, layer)| {
            let p = format!("transformer_blocks.{layer}.");
            StreamBlockSpec {
                block_index,
                tensor_names: vec![
                    format!("{p}attn.to_q.weight"),
                    format!("{p}attn.to_k.weight"),
                    format!("{p}attn.to_v.weight"),
                    format!("{p}attn.to_gate_compress.weight"),
                    format!("{p}attn.to_out.0.weight"),
                    format!("{p}ff.net.0.proj.weight"),
                    format!("{p}ff.net.2.weight"),
                ],
            }
        })
        .collect()
}

fn load_qk_norms_range(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    range: Range<usize>,
) -> Result<Vec<(MetalBuffer, MetalBuffer)>, MetalError> {
    let mut out = Vec::with_capacity(range.len());
    for blk in range {
        let p = format!("transformer_blocks.{blk}.");
        let nq = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            &format!("{p}attn.norm_q.weight"),
        )?)?;
        let nk = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            &format!("{p}attn.norm_k.weight"),
        )?)?;
        out.push((nq, nk));
    }
    Ok(out)
}

fn load_io_weights(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    cfg: &DitModelConfig,
    lora: Option<&FastH3Lora>,
) -> Result<DitIoWeights, MetalError> {
    let proj_in_base = read_tensor_as_f32(index, "proj_in.weight")?;
    let audio_in_base = read_tensor_as_f32(index, "audio_proj_in.weight")?;
    let proj_out_base = read_tensor_as_f32(index, "proj_out.weight")?;
    let audio_out_base = read_tensor_as_f32(index, "audio_proj_out.weight")?;

    let mut io = DitIoWeights {
        proj_in_w: ctx.buffer_from_slice(&proj_in_base)?,
        proj_in_b: ctx.buffer_from_slice(&read_tensor_as_f32(index, "proj_in.bias")?)?,
        audio_in_w: ctx.buffer_from_slice(&audio_in_base)?,
        audio_in_b: ctx.buffer_from_slice(&read_tensor_as_f32(index, "audio_proj_in.bias")?)?,
        proj_out_w: ctx.buffer_from_slice(&proj_out_base)?,
        proj_out_b: ctx.buffer_from_slice(&read_tensor_as_f32(index, "proj_out.bias")?)?,
        audio_out_w: ctx.buffer_from_slice(&audio_out_base)?,
        audio_out_b: ctx.buffer_from_slice(&read_tensor_as_f32(index, "audio_proj_out.bias")?)?,
        proj_in_base,
        audio_in_base,
        proj_out_base,
        audio_out_base,
    };
    if lora.is_some() {
        io.apply_lora(ctx, cfg, lora)?;
    }
    Ok(io)
}

fn tensor_dtype_to_hadamard(dtype: TensorDtype) -> Result<(HadamardInputDtype, usize), MetalError> {
    match dtype {
        TensorDtype::Bf16 => Ok((HadamardInputDtype::Bf16, 2)),
        TensorDtype::F16 => Ok((HadamardInputDtype::F16, 2)),
        TensorDtype::F32 => Ok((HadamardInputDtype::F32, 4)),
        other => Err(MetalError::InvalidShape(format!(
            "unsupported DiT weight dtype {other:?} for GPU Hadamard quantization"
        ))),
    }
}

/// GPU-quantizes a single `[n, k]` weight tensor from `index` into `QuantMatrix::Int8` or
/// `QuantMatrix::Int4` using a reusable shared `staging` buffer (`P0-8`, `P1-1`).
#[allow(clippy::too_many_arguments)]
fn load_quantize_matrix_gpu(
    ctx: &MetalContext,
    stream: &mut MetalCommandStream,
    index: &SafetensorsIndex,
    staging: &mut MetalBuffer,
    name: &str,
    n: usize,
    k: usize,
    as_int4: bool,
) -> Result<QuantMatrix, MetalError> {
    let meta = index
        .get(name)
        .ok_or_else(|| MetalError::Streaming(format!("missing DiT tensor '{name}'")))?;
    let (src_dtype, elem_bytes) = tensor_dtype_to_hadamard(meta.dtype)?;
    let byte_len = n * k * elem_bytes;
    if meta.byte_len != byte_len {
        return Err(MetalError::InvalidShape(format!(
            "DiT tensor '{name}' byte_len {} != expected {byte_len} ({n}x{k}x{elem_bytes})",
            meta.byte_len
        )));
    }
    index.read_tensor_into(name, &mut staging.as_mut_bytes()?[..byte_len])?;

    if as_int4 {
        let groups = k / INT4_GROUP_SIZE;
        let w = ctx.alloc_private(n * (k / 2))?;
        let sw = ctx.alloc_private(groups * n * 4)?;
        quantize_weights_i4_gpu(
            stream,
            staging,
            src_dtype,
            &w,
            &sw,
            n,
            k,
            INT4_GROUP_SIZE,
            DEFAULT_HADAMARD_SEED,
        )?;
        stream.sync()?;
        Ok(QuantMatrix::Int4 {
            w,
            sw,
            group_size: INT4_GROUP_SIZE,
        })
    } else {
        let w = ctx.alloc_private(n * k)?;
        let sw = ctx.alloc_private(n * 4)?;
        hadamard_quantize_weights_i8_gpu(
            stream,
            staging,
            src_dtype,
            &w,
            &sw,
            n,
            k,
            DEFAULT_HADAMARD_SEED,
        )?;
        stream.sync()?;
        Ok(QuantMatrix::Int8 { w, sw })
    }
}

/// Loads & GPU-quantizes DiT blocks `range` (`P0-8`, `P1-1`):
/// - `Metal4NaxInt8`: concatenated `[Q|K|V|Gate]` INT8 + `out/fc1/fc2` INT8.
/// - `Metal4NaxInt4Mlp`: concatenated `[Q|K|V|Gate]` + `out` INT8, `fc1/fc2` INT4 (`group_size=128`).
/// - `Metal4NaxW4A8`: all 7 matrices INT4 (`group_size=128`).
fn load_nax_quantized_blocks_range(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    cfg: &DitModelConfig,
    range: Range<usize>,
    precision: DitComputePrecision,
) -> Result<Vec<NaxQuantDitBlock>, MetalError> {
    let hidden = cfg.hidden_size;
    let inner = cfg.inner_dim();
    let ffn = cfg.ffn_dim;
    let t0 = Instant::now();
    let mut blocks = Vec::with_capacity(range.len());

    let attn_is_int4 = precision == DitComputePrecision::Metal4NaxW4A8;
    let mlp_is_int4 = matches!(
        precision,
        DitComputePrecision::Metal4NaxInt4Mlp | DitComputePrecision::Metal4NaxW4A8
    );

    // Determine staging buffer size from actual tensor element size (usually BF16 = 2 bytes -> 308 MiB).
    let sample_name = format!("transformer_blocks.{}.ff.net.0.proj.weight", range.start);
    let max_elem_bytes = index
        .get(&sample_name)
        .and_then(|m| tensor_dtype_to_hadamard(m.dtype).ok())
        .map(|(_, b)| b)
        .unwrap_or(2)
        .max(2);
    let max_elems = (4 * inner * hidden).max(ffn * 2 * hidden);
    let mut staging = ctx.alloc_shared_uninit(max_elems * max_elem_bytes)?;
    let mut stream = ctx.new_stream()?;

    for blk in range {
        let p = format!("transformer_blocks.{blk}.");
        let n_q = format!("{p}attn.to_q.weight");
        let n_k = format!("{p}attn.to_k.weight");
        let n_v = format!("{p}attn.to_v.weight");
        let n_g = format!("{p}attn.to_gate_compress.weight");
        let n_o = format!("{p}attn.to_out.0.weight");
        let n_f1 = format!("{p}ff.net.0.proj.weight");
        let n_f2 = format!("{p}ff.net.2.weight");

        let qkv = if attn_is_int4 {
            let QuantMatrix::Int4 { w: w_q, sw: sw_q, .. } =
                load_quantize_matrix_gpu(ctx, &mut stream, index, &mut staging, &n_q, inner, hidden, true)?
            else {
                unreachable!()
            };
            let QuantMatrix::Int4 { w: w_k, sw: sw_k, .. } =
                load_quantize_matrix_gpu(ctx, &mut stream, index, &mut staging, &n_k, inner, hidden, true)?
            else {
                unreachable!()
            };
            let QuantMatrix::Int4 { w: w_v, sw: sw_v, .. } =
                load_quantize_matrix_gpu(ctx, &mut stream, index, &mut staging, &n_v, inner, hidden, true)?
            else {
                unreachable!()
            };
            let QuantMatrix::Int4 {
                w: w_gate,
                sw: sw_gate,
                ..
            } = load_quantize_matrix_gpu(ctx, &mut stream, index, &mut staging, &n_g, inner, hidden, true)?
            else {
                unreachable!()
            };
            QuantQkvWeights::SplitInt4 {
                w_q,
                sw_q,
                w_k,
                sw_k,
                w_v,
                sw_v,
                w_gate,
                sw_gate,
            }
        } else {
            // Read Q, K, V, Gate concurrently via 4 threads straight into 4 disjoint quadrants of `staging`,
            // then GPU-quantize the entire concatenated `[4 * inner, hidden]` matrix in ONE dispatch!
            let q_meta = index
                .get(&n_q)
                .ok_or_else(|| MetalError::Streaming(format!("missing '{n_q}'")))?;
            let (src_dtype, elem_bytes) = tensor_dtype_to_hadamard(q_meta.dtype)?;
            let part_bytes = inner * hidden * elem_bytes;
            {
                let bytes = &mut staging.as_mut_bytes()?[..4 * part_bytes];
                let (s_q, rest) = bytes.split_at_mut(part_bytes);
                let (s_k, rest) = rest.split_at_mut(part_bytes);
                let (s_v, s_g) = rest.split_at_mut(part_bytes);
                let (rq, rk, rv, rg) = std::thread::scope(|s| {
                    let hq = s.spawn(|| index.read_tensor_into(&n_q, s_q));
                    let hk = s.spawn(|| index.read_tensor_into(&n_k, s_k));
                    let hv = s.spawn(|| index.read_tensor_into(&n_v, s_v));
                    let hg = s.spawn(|| index.read_tensor_into(&n_g, s_g));
                    (
                        hq.join().expect("q read"),
                        hk.join().expect("k read"),
                        hv.join().expect("v read"),
                        hg.join().expect("gate read"),
                    )
                });
                rq?;
                rk?;
                rv?;
                rg?;
            }
            let w_qkvg = ctx.alloc_private(4 * inner * hidden)?;
            let sw_qkvg = ctx.alloc_private(4 * inner * 4)?;
            hadamard_quantize_weights_i8_gpu(
                &mut stream,
                &staging,
                src_dtype,
                &w_qkvg,
                &sw_qkvg,
                4 * inner,
                hidden,
                DEFAULT_HADAMARD_SEED,
            )?;
            stream.sync()?;
            QuantQkvWeights::FusedInt8 { w_qkvg, sw_qkvg }
        };

        let out_proj = load_quantize_matrix_gpu(
            ctx,
            &mut stream,
            index,
            &mut staging,
            &n_o,
            hidden,
            inner,
            attn_is_int4,
        )?;
        let fc1 = load_quantize_matrix_gpu(
            ctx,
            &mut stream,
            index,
            &mut staging,
            &n_f1,
            ffn * 2,
            hidden,
            mlp_is_int4,
        )?;
        let fc2 = load_quantize_matrix_gpu(
            ctx,
            &mut stream,
            index,
            &mut staging,
            &n_f2,
            hidden,
            ffn,
            mlp_is_int4,
        )?;
        let norm_q = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            &format!("{p}attn.norm_q.weight"),
        )?)?;
        let norm_k = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            &format!("{p}attn.norm_k.weight"),
        )?)?;

        blocks.push(NaxQuantDitBlock {
            qkv,
            out_proj,
            fc1,
            fc2,
            norm_q,
            norm_k,
        });
    }

    tracing::info!(
        blocks = blocks.len(),
        precision = ?precision,
        elapsed_secs = format!("{:.2}", t0.elapsed().as_secs_f64()),
        "loaded & GPU Hadamard-256 quantized FastH3 DiT blocks"
    );
    Ok(blocks)
}

fn load_mps_fp16_blocks(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    _cfg: &DitModelConfig,
    range: Range<usize>,
) -> Result<Vec<MpsFp16DitBlock>, MetalError> {
    let mut blocks = Vec::with_capacity(range.len());

    let load_f16 = |name: &str| -> Result<MetalBuffer, MetalError> {
        let f16s = read_tensor_as_f16(index, name)?;
        ctx.buffer_from_slice(&f16s)
    };

    for blk in range {
        let p = format!("transformer_blocks.{blk}.");
        let mut qkv = read_tensor_as_f16(index, &format!("{p}attn.to_q.weight"))?;
        qkv.extend(read_tensor_as_f16(index, &format!("{p}attn.to_k.weight"))?);
        qkv.extend(read_tensor_as_f16(index, &format!("{p}attn.to_v.weight"))?);

        blocks.push(MpsFp16DitBlock {
            w_qkv: ctx.buffer_from_slice(&qkv)?,
            w_gate: load_f16(&format!("{p}attn.to_gate_compress.weight"))?,
            w_out: load_f16(&format!("{p}attn.to_out.0.weight"))?,
            w_fc1: load_f16(&format!("{p}ff.net.0.proj.weight"))?,
            w_fc2: load_f16(&format!("{p}ff.net.2.weight"))?,
            norm_q: ctx.buffer_from_slice(&read_tensor_as_f32(
                index,
                &format!("{p}attn.norm_q.weight"),
            )?)?,
            norm_k: ctx.buffer_from_slice(&read_tensor_as_f32(
                index,
                &format!("{p}attn.norm_k.weight"),
            )?)?,
        });
    }
    Ok(blocks)
}

/// Applies online LoRA `dst_f16 += scale * ((x_f32 @ A^T) @ B^T)` entirely on GPU.
#[allow(clippy::too_many_arguments)]
fn apply_online_lora_f16(
    stream: &mut MetalCommandStream,
    x_f32: &MetalBuffer,
    lt: &GpuLoraTarget,
    lora_t: &MetalBuffer,
    delta_f32: &MetalBuffer,
    delta_f16: &MetalBuffer,
    dst_f16: &MetalBuffer,
    m: usize,
) -> Result<(), MetalError> {
    gemm_f32_mps(stream, x_f32, &lt.lora_a, lora_t, m, lt.rank, lt.in_dim, None)?;
    gemm_f32_mps(stream, lora_t, &lt.lora_b, delta_f32, m, lt.out_dim, lt.rank, None)?;
    cast_f32_to_f16(stream, delta_f32, delta_f16, m * lt.out_dim)?;
    gated_residual_f16(
        stream,
        dst_f16,
        delta_f16,
        None,
        None,
        0,
        lt.scale,
        m,
        lt.out_dim,
    )
}

/// Applies online LoRA `dst_f32 += scale * ((x_f32 @ A^T) @ B^T)` entirely on GPU.
#[allow(clippy::too_many_arguments)]
fn apply_online_lora_f32(
    stream: &mut MetalCommandStream,
    x_f32: &MetalBuffer,
    lt: &GpuLoraTarget,
    lora_t: &MetalBuffer,
    delta_f32: &MetalBuffer,
    dst_f32: &MetalBuffer,
    m: usize,
) -> Result<(), MetalError> {
    gemm_f32_mps(stream, x_f32, &lt.lora_a, lora_t, m, lt.rank, lt.in_dim, None)?;
    gemm_f32_mps(stream, lora_t, &lt.lora_b, delta_f32, m, lt.out_dim, lt.rank, None)?;
    gated_residual_f32(
        stream,
        dst_f32,
        delta_f32,
        None,
        None,
        0,
        lt.scale,
        m,
        lt.out_dim,
    )
}

/// Dispatches a `QuantMatrix` (`Int8` with Split-K / Auto tile, or `Int4` W4A8) + optional online LoRA.
#[allow(clippy::too_many_arguments)]
fn dispatch_quant_matrix(
    stream: &mut MetalCommandStream,
    act_i8: &MetalBuffer,
    act_scales: &MetalBuffer,
    mat: &QuantMatrix,
    out: &MetalBuffer,
    out_dtype: GemmOutputDtype,
    m: usize,
    n: usize,
    k: usize,
    epilogue: &GemmEpilogue<'_>,
    splitk_partial: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    match mat {
        QuantMatrix::Int8 { w, sw } => {
            let sk = recommended_split_k(m, n, k);
            if sk > 1 && epilogue.lora.is_none()
                && let Some(partial) = splitk_partial
            {
                gemm_w8a8_nax_splitk(
                    stream, act_i8, act_scales, w, sw, partial, out, out_dtype, m, n, k, sk,
                    epilogue,
                )
            } else {
                gemm_w8a8_nax(
                    stream, act_i8, act_scales, w, sw, out, out_dtype, m, n, k, epilogue,
                )
            }
        }
        QuantMatrix::Int4 { w, sw, group_size } => gemm_w4a8_nax_typed(
            stream,
            act_i8,
            act_scales,
            w,
            sw,
            out,
            out_dtype,
            m,
            n,
            k,
            *group_size,
            epilogue,
        ),
    }
}

/// Pure-GPU Metal 4 NAX quantized DiT block execution (INT8 / INT4-MLP / W4A8) with all 3 fused
/// kernels (`qkv_int8_split_qknorm_rope`, `fc1_swiglu_hadamard_q8_nax`, `gate_residual_adaln_hadamard_q8`),
/// Split-K, optional QK8 VSA, and online NAX multi-LoRA (`P0-1`, `P0-2`, `P0-9`, `P1-1`).
#[allow(clippy::too_many_arguments)]
fn run_nax_quantized_dit_block(
    stream: &mut MetalCommandStream,
    blk_idx: usize,
    w: &NaxQuantDitBlock,
    m: &BlockStepModGpu,
    prev_mlp_gate: Option<&MetalBuffer>,
    fuse_next_block: bool,
    online_lora: Option<&OnlineLoraGpu>,
    hidden_buf: &MetalBuffer,
    branch_f32: &MetalBuffer,
    rtype_buf: &MetalBuffer,
    hadamard_signs: &MetalBuffer,
    rope_cos: &MetalBuffer,
    rope_sin: &MetalBuffer,
    act_i8: &MetalBuffer,
    act_scales: &MetalBuffer,
    rot_bf16: &MetalBuffer,
    row_amax_u32: &MetalBuffer,
    splitk_partial: Option<&MetalBuffer>,
    ff1_lowp: Option<&MetalBuffer>,
    norm_f32: Option<&MetalBuffer>,
    lora_t: Option<&MetalBuffer>,
    lora_delta_f32: Option<&MetalBuffer>,
    lora_delta_f16: Option<&MetalBuffer>,
    q_raw: &MetalBuffer,
    k_raw: &MetalBuffer,
    v_buf: &MetalBuffer,
    gate_buf: &MetalBuffer,
    q_rot: &MetalBuffer,
    k_rot: &MetalBuffer,
    attn_out: &MetalBuffer,
    qk8_q_i8: Option<&MetalBuffer>,
    qk8_k_i8: Option<&MetalBuffer>,
    qk8_q_sc: Option<&MetalBuffer>,
    qk8_k_sc: Option<&MetalBuffer>,
    vsa_plan: &VsaTilePlan,
    vsa_scratch: &VsaScratch,
    seq_len: usize,
    hidden: usize,
    inner: usize,
    ffn: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    attn_scale: f32,
    vsa_sparsity: f64,
    norm_eps: f32,
    qk_norm_eps: f32,
) -> Result<(), MetalError> {
    let pfx = format!("transformer_blocks.{blk_idx}.");
    let q_lora = online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_q.weight"), inner, hidden));
    let k_lora = online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_k.weight"), inner, hidden));
    let v_lora = online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_v.weight"), inner, hidden));
    let g_lora = online_lora
        .and_then(|l| l.get(&format!("{pfx}attn.to_gate_compress.weight"), inner, hidden));
    let o_lora =
        online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_out.0.weight"), hidden, inner));
    let f1_lora =
        online_lora.and_then(|l| l.get(&format!("{pfx}ff.net.0.proj.weight"), ffn * 2, hidden));
    let f2_lora = online_lora.and_then(|l| l.get(&format!("{pfx}ff.net.2.weight"), hidden, ffn));

    let has_qkvg_lora = q_lora.is_some() || k_lora.is_some() || v_lora.is_some() || g_lora.is_some();

    // 1. Fused [prev MLP gated residual ->] Attn RMSNorm + folded AdaLN + WHT + INT8 quant!
    gate_residual_adaln_hadamard_q8(
        stream,
        HadamardInputDtype::F32,
        hidden_buf,
        act_i8,
        act_scales,
        seq_len,
        hidden,
        &GateResAdalnConfig {
            delta: prev_mlp_gate.map(|_| branch_f32),
            gate: prev_mlp_gate.map(|g| (g, hidden)),
            out_residual: prev_mlp_gate.map(|_| hidden_buf),
            norm_w: None,
            mod_table: Some((&m.attn_mod_folded, 2 * hidden)),
            rtype: Some(rtype_buf),
            signs_buf: Some(hadamard_signs),
            out_normed: if has_qkvg_lora { norm_f32 } else { None },
            mod_add_one: false,
            seed: 0,
            eps: norm_eps,
        },
    )?;

    // 2. Q, K, V, Gate + QK-Norm + 3D RoPE
    match &w.qkv {
        QuantQkvWeights::FusedInt8 { w_qkvg, sw_qkvg } => {
            if !has_qkvg_lora {
                // FAST PATH: single fused kernel reads `act_i8` ONCE, computes Q/K/V/Gate + QK-Norm + RoPE!
                qkv_int8_split_qknorm_rope(
                    stream,
                    act_i8,
                    act_scales,
                    w_qkvg,
                    sw_qkvg,
                    None,
                    Some(&w.norm_q),
                    Some(&w.norm_k),
                    rope_cos,
                    rope_sin,
                    q_rot,
                    k_rot,
                    v_buf,
                    Some((gate_buf, inner)),
                    GemmOutputDtype::F16,
                    seq_len,
                    hidden,
                    heads,
                    head_dim,
                    rot_dim,
                    qk_norm_eps,
                    false, // token-major: direct input to VSA & downstream out_proj (zero transpose!)
                )?;
            } else {
                // Online LoRA active on Q/K/V/Gate: run fused projection without QK-Norm/RoPE,
                // add GPU LoRA deltas, then apply QK-Norm + 3D RoPE.
                qkv_int8_split_qknorm_rope(
                    stream,
                    act_i8,
                    act_scales,
                    w_qkvg,
                    sw_qkvg,
                    None,
                    None,
                    None,
                    rope_cos,
                    rope_sin,
                    q_raw,
                    k_raw,
                    v_buf,
                    Some((gate_buf, inner)),
                    GemmOutputDtype::F16,
                    seq_len,
                    hidden,
                    heads,
                    head_dim,
                    0,
                    qk_norm_eps,
                    false,
                )?;
                let xf32 = norm_f32.expect("norm_f32 for qkv lora");
                let tbuf = lora_t.expect("lora_t");
                let df32 = lora_delta_f32.expect("lora_delta_f32");
                let df16 = lora_delta_f16.expect("lora_delta_f16");
                for (lt_opt, dst) in [
                    (q_lora, q_raw),
                    (k_lora, k_raw),
                    (v_lora, v_buf),
                    (g_lora, gate_buf),
                ] {
                    if let Some(lt) = lt_opt {
                        apply_online_lora_f16(stream, xf32, lt, tbuf, df32, df16, dst, seq_len)?;
                    }
                }
                rope_f16(
                    stream,
                    q_raw,
                    Some(&w.norm_q),
                    rope_cos,
                    rope_sin,
                    q_rot,
                    seq_len,
                    heads,
                    head_dim,
                    rot_dim,
                    qk_norm_eps,
                )?;
                rope_f16(
                    stream,
                    k_raw,
                    Some(&w.norm_k),
                    rope_cos,
                    rope_sin,
                    k_rot,
                    seq_len,
                    heads,
                    head_dim,
                    rot_dim,
                    qk_norm_eps,
                )?;
            }
        }
        QuantQkvWeights::SplitInt4 {
            w_q,
            sw_q,
            w_k,
            sw_k,
            w_v,
            sw_v,
            w_gate,
            sw_gate,
        } => {
            for (wm, swm, lt_opt, dst) in [
                (w_q, sw_q, q_lora, q_raw),
                (w_k, sw_k, k_lora, k_raw),
                (w_v, sw_v, v_lora, v_buf),
                (w_gate, sw_gate, g_lora, gate_buf),
            ] {
                let lora_epi = if let (Some(lt), Some(xf32), Some(tbuf)) = (lt_opt, norm_f32, lora_t)
                {
                    gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, seq_len, lt.rank, hidden, None)?;
                    Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
                } else {
                    None
                };
                gemm_w4a8_nax_typed(
                    stream,
                    act_i8,
                    act_scales,
                    wm,
                    swm,
                    dst,
                    GemmOutputDtype::F16,
                    seq_len,
                    inner,
                    hidden,
                    INT4_GROUP_SIZE,
                    &GemmEpilogue {
                        lora: lora_epi,
                        ..Default::default()
                    },
                )?;
            }
            rope_f16(
                stream,
                q_raw,
                Some(&w.norm_q),
                rope_cos,
                rope_sin,
                q_rot,
                seq_len,
                heads,
                head_dim,
                rot_dim,
                qk_norm_eps,
            )?;
            rope_f16(
                stream,
                k_raw,
                Some(&w.norm_k),
                rope_cos,
                rope_sin,
                k_rot,
                seq_len,
                heads,
                head_dim,
                rot_dim,
                qk_norm_eps,
            )?;
        }
    }

    // 3. NAX VSA sparse fine + coarse gated attention (FP16 NAX or optional INT8-QK NAX)
    if let (Some(qi8), Some(ki8), Some(qsc), Some(ksc)) = (qk8_q_i8, qk8_k_i8, qk8_q_sc, qk8_k_sc)
    {
        quantize_qk_int8(
            stream,
            q_rot,
            VsaAttentionDtype::F16,
            qi8,
            qsc,
            seq_len,
            heads,
            head_dim,
            false,
            true,
        )?;
        quantize_qk_int8(
            stream,
            k_rot,
            VsaAttentionDtype::F16,
            ki8,
            ksc,
            seq_len,
            heads,
            head_dim,
            false,
            true,
        )?;
        vsa_attention_forward_qk8(
            stream,
            q_rot,
            k_rot,
            qi8,
            ki8,
            qsc,
            ksc,
            v_buf,
            Some(gate_buf),
            attn_out,
            vsa_plan,
            heads,
            head_dim,
            attn_scale,
            vsa_sparsity,
            VsaAttentionDtype::F16,
            false,
            Some(vsa_scratch),
        )?;
    } else {
        vsa_attention_forward_f16(
            stream,
            q_rot,
            k_rot,
            v_buf,
            Some(gate_buf),
            attn_out,
            vsa_plan,
            heads,
            head_dim,
            attn_scale,
            vsa_sparsity,
            Some(vsa_scratch),
        )?;
    }

    // 4. Hadamard-256 + INT8 quant on `attn_out` -> O-proj (`branch_f32`, Split-K / Auto / W4A8 + LoRA)
    hadamard_rotate_quant_i8(
        stream,
        attn_out,
        HadamardInputDtype::F16,
        act_i8,
        act_scales,
        seq_len,
        inner,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::Plain,
    )?;
    let o_lora_epi = if let (Some(lt), Some(xf32), Some(tbuf)) = (o_lora, norm_f32, lora_t) {
        cast_f16_to_f32(stream, attn_out, xf32, seq_len * inner)?;
        gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, seq_len, lt.rank, inner, None)?;
        Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
    } else {
        None
    };
    dispatch_quant_matrix(
        stream,
        act_i8,
        act_scales,
        &w.out_proj,
        branch_f32,
        GemmOutputDtype::F32,
        seq_len,
        hidden,
        inner,
        &GemmEpilogue {
            lora: o_lora_epi,
            ..Default::default()
        },
        splitk_partial,
    )?;

    // 5. Fused Attn gated residual (`hidden += attn_gate * branch_f32`) + MLP RMSNorm + AdaLN + WHT + Q8!
    gate_residual_adaln_hadamard_q8(
        stream,
        HadamardInputDtype::F32,
        hidden_buf,
        act_i8,
        act_scales,
        seq_len,
        hidden,
        &GateResAdalnConfig {
            delta: Some(branch_f32),
            gate: Some((&m.attn_gate, hidden)),
            out_residual: Some(hidden_buf),
            norm_w: None,
            mod_table: Some((&m.mlp_mod_folded, 2 * hidden)),
            rtype: Some(rtype_buf),
            signs_buf: Some(hadamard_signs),
            out_normed: if f1_lora.is_some() { norm_f32 } else { None },
            mod_add_one: false,
            seed: 0,
            eps: norm_eps,
        },
    )?;

    // 6. FC1 + SwiGLU + Hadamard-256 + Q8
    match &w.fc1 {
        QuantMatrix::Int8 { w: w_fc1, sw: sw_fc1 } => {
            if f1_lora.is_none() && f2_lora.is_none() {
                // FAST PATH: fused `fc1_swiglu_hadamard_q8_nax` eliminates `[S, 28672]` BF16 AND standalone WHT!
                fc1_swiglu_hadamard_q8_nax(
                    stream,
                    act_i8,
                    act_scales,
                    w_fc1,
                    sw_fc1,
                    None,
                    rot_bf16,
                    row_amax_u32,
                    act_i8,
                    act_scales,
                    seq_len,
                    ffn,
                    hidden,
                    DEFAULT_HADAMARD_SEED,
                    true,
                )?;
            } else if f1_lora.is_none() {
                // Only `fc2` has LoRA: `fc1_swiglu_int8` still eliminates `[S, 28672]` AND yields F32 `norm_f32`!
                let xf32 = norm_f32.expect("norm_f32 for fc2 lora");
                fc1_swiglu_int8(
                    stream,
                    act_i8,
                    act_scales,
                    w_fc1,
                    sw_fc1,
                    None,
                    xf32,
                    GemmOutputDtype::F32,
                    seq_len,
                    ffn,
                    hidden,
                )?;
                hadamard_rotate_quant_i8(
                    stream,
                    xf32,
                    HadamardInputDtype::F32,
                    act_i8,
                    act_scales,
                    seq_len,
                    ffn,
                    DEFAULT_HADAMARD_SEED,
                    HadamardQuantMode::Plain,
                )?;
            } else {
                // `fc1` has online LoRA: use hardware NAX LoRA epilogue on `gemm_w8a8_nax` -> SwiGLU + WHT + Q8
                let ff1_bf16 = ff1_lowp.expect("ff1_lowp for fc1 lora");
                let xf32 = norm_f32.expect("norm_f32 for fc1 lora");
                let tbuf = lora_t.expect("lora_t");
                let lt = f1_lora.expect("f1_lora");
                gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, seq_len, lt.rank, hidden, None)?;
                gemm_w8a8_nax(
                    stream,
                    act_i8,
                    act_scales,
                    w_fc1,
                    sw_fc1,
                    ff1_bf16,
                    GemmOutputDtype::Bf16,
                    seq_len,
                    ffn * 2,
                    hidden,
                    &GemmEpilogue {
                        lora: Some((tbuf, &lt.lora_b, lt.rank, lt.scale)),
                        ..Default::default()
                    },
                )?;
                if f2_lora.is_some() {
                    swiglu_bf16(stream, ff1_bf16, rot_bf16, seq_len, ffn)?;
                    cast_bf16_to_f32(stream, rot_bf16, xf32, seq_len * ffn)?;
                    hadamard_rotate_quant_i8(
                        stream,
                        xf32,
                        HadamardInputDtype::F32,
                        act_i8,
                        act_scales,
                        seq_len,
                        ffn,
                        DEFAULT_HADAMARD_SEED,
                        HadamardQuantMode::Plain,
                    )?;
                } else {
                    hadamard_rotate_quant_i8(
                        stream,
                        ff1_bf16,
                        HadamardInputDtype::Bf16,
                        act_i8,
                        act_scales,
                        seq_len,
                        ffn,
                        DEFAULT_HADAMARD_SEED,
                        HadamardQuantMode::SwiGlu,
                    )?;
                }
            }
        }
        QuantMatrix::Int4 {
            w: w_fc1,
            sw: sw_fc1,
            group_size,
        } => {
            let ff1_bf16 = ff1_lowp.expect("ff1_lowp for int4 mlp");
            let f1_epi = if let (Some(lt), Some(xf32), Some(tbuf)) = (f1_lora, norm_f32, lora_t) {
                gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, seq_len, lt.rank, hidden, None)?;
                Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
            } else {
                None
            };
            gemm_w4a8_nax_typed(
                stream,
                act_i8,
                act_scales,
                w_fc1,
                sw_fc1,
                ff1_bf16,
                GemmOutputDtype::Bf16,
                seq_len,
                ffn * 2,
                hidden,
                *group_size,
                &GemmEpilogue {
                    lora: f1_epi,
                    ..Default::default()
                },
            )?;
            if f2_lora.is_some() {
                let xf32 = norm_f32.expect("norm_f32 for int4 fc2 lora");
                swiglu_bf16(stream, ff1_bf16, rot_bf16, seq_len, ffn)?;
                cast_bf16_to_f32(stream, rot_bf16, xf32, seq_len * ffn)?;
                hadamard_rotate_quant_i8(
                    stream,
                    xf32,
                    HadamardInputDtype::F32,
                    act_i8,
                    act_scales,
                    seq_len,
                    ffn,
                    DEFAULT_HADAMARD_SEED,
                    HadamardQuantMode::Plain,
                )?;
            } else {
                hadamard_rotate_quant_i8(
                    stream,
                    ff1_bf16,
                    HadamardInputDtype::Bf16,
                    act_i8,
                    act_scales,
                    seq_len,
                    ffn,
                    DEFAULT_HADAMARD_SEED,
                    HadamardQuantMode::SwiGlu,
                )?;
            }
        }
    }

    // 7. FC2 (`K=14336`, Split-K / Auto / W4A8 + optional online LoRA)
    let f2_lora_epi = if let (Some(lt), Some(xf32), Some(tbuf)) = (f2_lora, norm_f32, lora_t) {
        gemm_f32_mps(stream, xf32, &lt.lora_a, tbuf, seq_len, lt.rank, ffn, None)?;
        Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
    } else {
        None
    };

    if fuse_next_block {
        // Leave FC2 output in `branch_f32`; next block's `gate_residual_adaln_hadamard_q8` fuses it!
        dispatch_quant_matrix(
            stream,
            act_i8,
            act_scales,
            &w.fc2,
            branch_f32,
            GemmOutputDtype::F32,
            seq_len,
            hidden,
            ffn,
            &GemmEpilogue {
                lora: f2_lora_epi,
                ..Default::default()
            },
            splitk_partial,
        )
    } else {
        // Last quantized block: fuse gated residual directly into `hidden_buf`.
        dispatch_quant_matrix(
            stream,
            act_i8,
            act_scales,
            &w.fc2,
            hidden_buf,
            GemmOutputDtype::F32,
            seq_len,
            hidden,
            ffn,
            &GemmEpilogue {
                residual_add: true,
                gate: Some((rtype_buf, &m.mlp_gate, hidden)),
                lora: f2_lora_epi,
                ..Default::default()
            },
            splitk_partial,
        )
    }
}

/// Zero-sync full-GPU M1–M4 MPS FP16 DiT block (`P0-4`): uses fused `rms_norm_f32_to_f16`,
/// concatenated QKV + `qkv_split_rope_vit`, `swiglu_f16`, `gemm_fp16_to_f32_mps`, `gated_residual_f32`,
/// and online GPU LoRA!
#[allow(clippy::too_many_arguments)]
fn run_mps_fp16_dit_block(
    stream: &mut MetalCommandStream,
    blk_idx: usize,
    w: &MpsFp16DitBlock,
    m: &BlockStepModGpu,
    online_lora: Option<&OnlineLoraGpu>,
    hidden_buf: &MetalBuffer,
    rtype_buf: &MetalBuffer,
    rope_cos: &MetalBuffer,
    rope_sin: &MetalBuffer,
    norm_f32: &MetalBuffer,
    act_f16: &MetalBuffer,
    qkv_f16: &MetalBuffer,
    q_raw: &MetalBuffer,
    k_raw: &MetalBuffer,
    v_buf: &MetalBuffer,
    gate_buf: &MetalBuffer,
    q_rot: &MetalBuffer,
    k_rot: &MetalBuffer,
    attn_out: &MetalBuffer,
    ff1_f16: &MetalBuffer,
    branch_f32: &MetalBuffer,
    lora_t: Option<&MetalBuffer>,
    lora_delta_f32: Option<&MetalBuffer>,
    lora_delta_f16: Option<&MetalBuffer>,
    vsa_plan: &VsaTilePlan,
    vsa_scratch: &VsaScratch,
    seq_len: usize,
    hidden: usize,
    inner: usize,
    ffn: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    attn_scale: f32,
    vsa_sparsity: f64,
    norm_eps: f32,
    qk_norm_eps: f32,
) -> Result<(), MetalError> {
    let pfx = format!("transformer_blocks.{blk_idx}.");
    let q_lora = online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_q.weight"), inner, hidden));
    let k_lora = online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_k.weight"), inner, hidden));
    let v_lora = online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_v.weight"), inner, hidden));
    let g_lora = online_lora
        .and_then(|l| l.get(&format!("{pfx}attn.to_gate_compress.weight"), inner, hidden));
    let o_lora =
        online_lora.and_then(|l| l.get(&format!("{pfx}attn.to_out.0.weight"), hidden, inner));
    let f1_lora =
        online_lora.and_then(|l| l.get(&format!("{pfx}ff.net.0.proj.weight"), ffn * 2, hidden));
    let f2_lora = online_lora.and_then(|l| l.get(&format!("{pfx}ff.net.2.weight"), hidden, ffn));

    let has_qkvg_lora = q_lora.is_some() || k_lora.is_some() || v_lora.is_some() || g_lora.is_some();

    if has_qkvg_lora {
        rms_norm_f32(
            stream,
            hidden_buf,
            None,
            Some((&m.attn_mod_rmsnorm, rtype_buf, 2 * hidden)),
            norm_f32,
            seq_len,
            hidden,
            norm_eps,
        )?;
        cast_f32_to_f16(stream, norm_f32, act_f16, seq_len * hidden)?;
    } else {
        rms_norm_f32_to_f16(
            stream,
            hidden_buf,
            None,
            Some((&m.attn_mod_rmsnorm, rtype_buf, 2 * hidden)),
            act_f16,
            seq_len,
            hidden,
            norm_eps,
        )?;
    }

    // Concatenated QKV + Gate projections
    gemm_fp16_mps(stream, act_f16, &w.w_qkv, qkv_f16, seq_len, 3 * inner, hidden, None)?;
    gemm_fp16_mps(stream, act_f16, &w.w_gate, gate_buf, seq_len, inner, hidden, None)?;

    if !has_qkvg_lora {
        qkv_split_rope_vit(
            stream,
            qkv_f16,
            None,
            Some(&w.norm_q),
            Some(&w.norm_k),
            rope_cos,
            rope_sin,
            q_rot,
            k_rot,
            v_buf,
            VsaAttentionDtype::F16,
            seq_len,
            heads,
            head_dim,
            rot_dim,
            qk_norm_eps,
            false,
        )?;
    } else {
        qkv_split_rope_vit(
            stream,
            qkv_f16,
            None,
            None,
            None,
            rope_cos,
            rope_sin,
            q_raw,
            k_raw,
            v_buf,
            VsaAttentionDtype::F16,
            seq_len,
            heads,
            head_dim,
            0,
            qk_norm_eps,
            false,
        )?;
        let tbuf = lora_t.expect("lora_t");
        let df32 = lora_delta_f32.expect("lora_delta_f32");
        let df16 = lora_delta_f16.expect("lora_delta_f16");
        for (lt_opt, dst) in [
            (q_lora, q_raw),
            (k_lora, k_raw),
            (v_lora, v_buf),
            (g_lora, gate_buf),
        ] {
            if let Some(lt) = lt_opt {
                apply_online_lora_f16(stream, norm_f32, lt, tbuf, df32, df16, dst, seq_len)?;
            }
        }
        rope_f16(
            stream,
            q_raw,
            Some(&w.norm_q),
            rope_cos,
            rope_sin,
            q_rot,
            seq_len,
            heads,
            head_dim,
            rot_dim,
            qk_norm_eps,
        )?;
        rope_f16(
            stream,
            k_raw,
            Some(&w.norm_k),
            rope_cos,
            rope_sin,
            k_rot,
            seq_len,
            heads,
            head_dim,
            rot_dim,
            qk_norm_eps,
        )?;
    }

    vsa_attention_forward_f16(
        stream,
        q_rot,
        k_rot,
        v_buf,
        Some(gate_buf),
        attn_out,
        vsa_plan,
        heads,
        head_dim,
        attn_scale,
        vsa_sparsity,
        Some(vsa_scratch),
    )?;

    // Out-proj FP16 -> F32 + GPU `gated_residual_f32` (ZERO sync, ZERO CPU!)
    gemm_fp16_to_f32_mps(stream, attn_out, &w.w_out, branch_f32, seq_len, hidden, inner, None)?;
    if let (Some(lt), Some(tbuf), Some(df32)) = (o_lora, lora_t, lora_delta_f32) {
        cast_f16_to_f32(stream, attn_out, norm_f32, seq_len * inner)?;
        apply_online_lora_f32(stream, norm_f32, lt, tbuf, df32, branch_f32, seq_len)?;
    }
    gated_residual_f32(
        stream,
        hidden_buf,
        branch_f32,
        Some(&m.attn_gate),
        Some(rtype_buf),
        hidden,
        1.0,
        seq_len,
        hidden,
    )?;

    // MLP: fused RMSNorm -> FC1 -> GPU `swiglu_f16` -> FC2 FP16->F32 + GPU `gated_residual_f32`!
    if f1_lora.is_some() {
        rms_norm_f32(
            stream,
            hidden_buf,
            None,
            Some((&m.mlp_mod_rmsnorm, rtype_buf, 2 * hidden)),
            norm_f32,
            seq_len,
            hidden,
            norm_eps,
        )?;
        cast_f32_to_f16(stream, norm_f32, act_f16, seq_len * hidden)?;
    } else {
        rms_norm_f32_to_f16(
            stream,
            hidden_buf,
            None,
            Some((&m.mlp_mod_rmsnorm, rtype_buf, 2 * hidden)),
            act_f16,
            seq_len,
            hidden,
            norm_eps,
        )?;
    }
    gemm_fp16_mps(stream, act_f16, &w.w_fc1, ff1_f16, seq_len, ffn * 2, hidden, None)?;
    if let (Some(lt), Some(tbuf), Some(df32), Some(df16)) =
        (f1_lora, lora_t, lora_delta_f32, lora_delta_f16)
    {
        apply_online_lora_f16(stream, norm_f32, lt, tbuf, df32, df16, ff1_f16, seq_len)?;
    }
    swiglu_f16(stream, ff1_f16, act_f16, seq_len, ffn)?;
    gemm_fp16_to_f32_mps(stream, act_f16, &w.w_fc2, branch_f32, seq_len, hidden, ffn, None)?;
    if let (Some(lt), Some(tbuf), Some(df32)) = (f2_lora, lora_t, lora_delta_f32) {
        cast_f16_to_f32(stream, act_f16, norm_f32, seq_len * ffn)?;
        apply_online_lora_f32(stream, norm_f32, lt, tbuf, df32, branch_f32, seq_len)?;
    }
    gated_residual_f32(
        stream,
        hidden_buf,
        branch_f32,
        Some(&m.mlp_gate),
        Some(rtype_buf),
        hidden,
        1.0,
        seq_len,
        hidden,
    )
}

/// Zero-sync streamed DiT block (`P0-3`, `P0-4`, `P0-9`):
/// - Runs both Metal 4 NAX BF16 (direct `slot_buf + byte_offset` reads) and M1–M4 MPS FP16
///   (GPU `cast_slot_slice_to_f16_gpu`, zero CPU `bytes_to_f16`!) completely on GPU with ZERO
///   mid-block `stream.sync()`, ZERO CPU SwiGLU, ZERO CPU `gated_residual`, and full multi-LoRA!
/// - Caller releases `guard` asynchronously via `guard.release_after_stream(&mut stream, true)`.
#[allow(clippy::too_many_arguments)]
fn run_streamed_dit_block(
    stream: &mut MetalCommandStream,
    use_nax_bf16: bool,
    layer: usize,
    guard: &rumlx_metal::StreamedBlockGuard,
    norm_q: &MetalBuffer,
    norm_k: &MetalBuffer,
    m: &BlockStepModGpu,
    online_lora: Option<&OnlineLoraGpu>,
    hidden_buf: &MetalBuffer,
    rtype_buf: &MetalBuffer,
    rope_cos: &MetalBuffer,
    rope_sin: &MetalBuffer,
    norm_f32: &MetalBuffer,
    act_lowp: &MetalBuffer,
    q_raw: &MetalBuffer,
    k_raw: &MetalBuffer,
    v_buf: &MetalBuffer,
    gate_buf: &MetalBuffer,
    q_rot: &MetalBuffer,
    k_rot: &MetalBuffer,
    attn_out: &MetalBuffer,
    ff1_lowp: &MetalBuffer,
    branch_f32: &MetalBuffer,
    mut mps_w_f16: Option<&mut MetalBuffer>,
    lora_t: Option<&MetalBuffer>,
    lora_delta_f32: Option<&MetalBuffer>,
    lora_delta_f16: Option<&MetalBuffer>,
    vsa_plan: &VsaTilePlan,
    vsa_scratch: &VsaScratch,
    seq_len: usize,
    hidden: usize,
    inner: usize,
    ffn: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    attn_scale: f32,
    vsa_sparsity: f64,
    norm_eps: f32,
    qk_norm_eps: f32,
) -> Result<(), MetalError> {
    let p = format!("transformer_blocks.{layer}.");
    let q_name = format!("{p}attn.to_q.weight");
    let k_name = format!("{p}attn.to_k.weight");
    let v_name = format!("{p}attn.to_v.weight");
    let g_name = format!("{p}attn.to_gate_compress.weight");
    let o_name = format!("{p}attn.to_out.0.weight");
    let f1_name = format!("{p}ff.net.0.proj.weight");
    let f2_name = format!("{p}ff.net.2.weight");

    let has_qkvg_lora =
        online_lora.is_some_and(|l| l.has_any(&[&q_name, &k_name, &v_name, &g_name]));
    let o_lora = online_lora.and_then(|l| l.get(&o_name, hidden, inner));
    let f1_lora = online_lora.and_then(|l| l.get(&f1_name, ffn * 2, hidden));
    let f2_lora = online_lora.and_then(|l| l.get(&f2_name, hidden, ffn));

    // 1. Attention RMSNorm + modulation (fused F32->BF16/F16 when no QKV LoRA!)
    if has_qkvg_lora {
        rms_norm_f32(
            stream,
            hidden_buf,
            None,
            Some((&m.attn_mod_rmsnorm, rtype_buf, 2 * hidden)),
            norm_f32,
            seq_len,
            hidden,
            norm_eps,
        )?;
        if use_nax_bf16 {
            cast_f32_to_bf16(stream, norm_f32, act_lowp, seq_len * hidden)?;
        } else {
            cast_f32_to_f16(stream, norm_f32, act_lowp, seq_len * hidden)?;
        }
    } else if use_nax_bf16 {
        rms_norm_f32_to_bf16(
            stream,
            hidden_buf,
            None,
            Some((&m.attn_mod_rmsnorm, rtype_buf, 2 * hidden)),
            act_lowp,
            seq_len,
            hidden,
            norm_eps,
        )?;
    } else {
        rms_norm_f32_to_f16(
            stream,
            hidden_buf,
            None,
            Some((&m.attn_mod_rmsnorm, rtype_buf, 2 * hidden)),
            act_lowp,
            seq_len,
            hidden,
            norm_eps,
        )?;
    }

    // 2. Q, K, V, Gate projections directly from streamed slot (0 syncs!)
    guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
        let vmap = view_map(views);
        for (name, dst) in [(&q_name, q_raw), (&k_name, k_raw), (&v_name, v_buf), (&g_name, gate_buf)]
        {
            let lt = online_lora.and_then(|l| l.get(name, inner, hidden));
            streamed_dit_linear(
                stream,
                use_nax_bf16,
                act_lowp,
                norm_f32,
                slot_buf,
                &vmap,
                name,
                dst,
                GemmOutputDtype::F16,
                seq_len,
                inner,
                hidden,
                None,
                lt,
                mps_w_f16.as_deref_mut(),
                lora_t,
                lora_delta_f32,
                lora_delta_f16,
            )?;
        }
        Ok(())
    })?;

    // 3. QK-Norm + 3D RoPE + VSA Attention
    rope_f16(
        stream,
        q_raw,
        Some(norm_q),
        rope_cos,
        rope_sin,
        q_rot,
        seq_len,
        heads,
        head_dim,
        rot_dim,
        qk_norm_eps,
    )?;
    rope_f16(
        stream,
        k_raw,
        Some(norm_k),
        rope_cos,
        rope_sin,
        k_rot,
        seq_len,
        heads,
        head_dim,
        rot_dim,
        qk_norm_eps,
    )?;
    vsa_attention_forward_f16(
        stream,
        q_rot,
        k_rot,
        v_buf,
        Some(gate_buf),
        attn_out,
        vsa_plan,
        heads,
        head_dim,
        attn_scale,
        vsa_sparsity,
        Some(vsa_scratch),
    )?;

    // 4. Out-proj + gated residual (0 syncs!)
    if use_nax_bf16 {
        cast_f16_to_bf16(stream, attn_out, act_lowp, seq_len * inner)?;
        if o_lora.is_some() {
            cast_f16_to_f32(stream, attn_out, norm_f32, seq_len * inner)?;
        }
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                stream,
                true,
                act_lowp,
                norm_f32,
                slot_buf,
                &vmap,
                &o_name,
                hidden_buf,
                GemmOutputDtype::F32,
                seq_len,
                hidden,
                inner,
                Some((rtype_buf, &m.attn_gate, hidden)),
                o_lora,
                None,
                lora_t,
                lora_delta_f32,
                lora_delta_f16,
            )
        })?;
    } else {
        if o_lora.is_some() {
            cast_f16_to_f32(stream, attn_out, norm_f32, seq_len * inner)?;
        }
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                stream,
                false,
                attn_out,
                norm_f32,
                slot_buf,
                &vmap,
                &o_name,
                branch_f32,
                GemmOutputDtype::F32,
                seq_len,
                hidden,
                inner,
                None,
                o_lora,
                mps_w_f16.as_deref_mut(),
                lora_t,
                lora_delta_f32,
                lora_delta_f16,
            )
        })?;
        gated_residual_f32(
            stream,
            hidden_buf,
            branch_f32,
            Some(&m.attn_gate),
            Some(rtype_buf),
            hidden,
            1.0,
            seq_len,
            hidden,
        )?;
    }

    // 5. MLP RMSNorm + modulation -> FC1 -> GPU SwiGLU -> FC2 + gated residual (0 syncs!)
    if f1_lora.is_some() {
        rms_norm_f32(
            stream,
            hidden_buf,
            None,
            Some((&m.mlp_mod_rmsnorm, rtype_buf, 2 * hidden)),
            norm_f32,
            seq_len,
            hidden,
            norm_eps,
        )?;
        if use_nax_bf16 {
            cast_f32_to_bf16(stream, norm_f32, act_lowp, seq_len * hidden)?;
        } else {
            cast_f32_to_f16(stream, norm_f32, act_lowp, seq_len * hidden)?;
        }
    } else if use_nax_bf16 {
        rms_norm_f32_to_bf16(
            stream,
            hidden_buf,
            None,
            Some((&m.mlp_mod_rmsnorm, rtype_buf, 2 * hidden)),
            act_lowp,
            seq_len,
            hidden,
            norm_eps,
        )?;
    } else {
        rms_norm_f32_to_f16(
            stream,
            hidden_buf,
            None,
            Some((&m.mlp_mod_rmsnorm, rtype_buf, 2 * hidden)),
            act_lowp,
            seq_len,
            hidden,
            norm_eps,
        )?;
    }

    let fc1_out_dtype = if use_nax_bf16 {
        GemmOutputDtype::Bf16
    } else {
        GemmOutputDtype::F16
    };
    guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
        let vmap = view_map(views);
        streamed_dit_linear(
            stream,
            use_nax_bf16,
            act_lowp,
            norm_f32,
            slot_buf,
            &vmap,
            &f1_name,
            ff1_lowp,
            fc1_out_dtype,
            seq_len,
            ffn * 2,
            hidden,
            None,
            f1_lora,
            mps_w_f16.as_deref_mut(),
            lora_t,
            lora_delta_f32,
            lora_delta_f16,
        )
    })?;

    // Full-GPU SwiGLU directly from BF16/FP16 `ff1_lowp` -> `act_lowp` (ZERO CPU loop, ZERO sync!)
    if use_nax_bf16 {
        swiglu_bf16(stream, ff1_lowp, act_lowp, seq_len, ffn)?;
        if f2_lora.is_some() {
            cast_bf16_to_f32(stream, act_lowp, norm_f32, seq_len * ffn)?;
        }
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                stream,
                true,
                act_lowp,
                norm_f32,
                slot_buf,
                &vmap,
                &f2_name,
                hidden_buf,
                GemmOutputDtype::F32,
                seq_len,
                hidden,
                ffn,
                Some((rtype_buf, &m.mlp_gate, hidden)),
                f2_lora,
                None,
                lora_t,
                lora_delta_f32,
                lora_delta_f16,
            )
        })
    } else {
        swiglu_f16(stream, ff1_lowp, act_lowp, seq_len, ffn)?;
        if f2_lora.is_some() {
            cast_f16_to_f32(stream, act_lowp, norm_f32, seq_len * ffn)?;
        }
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                stream,
                false,
                act_lowp,
                norm_f32,
                slot_buf,
                &vmap,
                &f2_name,
                branch_f32,
                GemmOutputDtype::F32,
                seq_len,
                hidden,
                ffn,
                None,
                f2_lora,
                mps_w_f16,
                lora_t,
                lora_delta_f32,
                lora_delta_f16,
            )
        })?;
        gated_residual_f32(
            stream,
            hidden_buf,
            branch_f32,
            Some(&m.mlp_gate),
            Some(rtype_buf),
            hidden,
            1.0,
            seq_len,
            hidden,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn streamed_dit_linear(
    stream: &mut MetalCommandStream,
    use_nax_bf16: bool,
    a_lowp: &MetalBuffer,
    a_f32_for_lora: &MetalBuffer,
    slot_buf: &MetalBuffer,
    vmap: &HashMap<&str, &rumlx_metal::StreamedTensorView>,
    weight_name: &str,
    out_buf: &MetalBuffer,
    out_dtype: GemmOutputDtype,
    m: usize,
    n: usize,
    k: usize,
    gate_epilogue: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    lora_target: Option<&GpuLoraTarget>,
    mps_w_f16: Option<&mut MetalBuffer>,
    lora_t: Option<&MetalBuffer>,
    lora_delta_f32: Option<&MetalBuffer>,
    lora_delta_f16: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    let view = vmap
        .get(weight_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing streamed tensor '{weight_name}'")))?;

    if use_nax_bf16 {
        let lora_epi = if let (Some(lt), Some(tbuf)) = (lora_target, lora_t) {
            gemm_f32_mps(stream, a_f32_for_lora, &lt.lora_a, tbuf, m, lt.rank, k, None)?;
            Some((tbuf, &lt.lora_b, lt.rank, lt.scale))
        } else {
            None
        };
        let epi = GemmEpilogue {
            residual_add: gate_epilogue.is_some(),
            gate: gate_epilogue,
            lora: lora_epi,
            ..Default::default()
        };
        gemm_bf16_nax_with_weight_offset_typed(
            stream,
            a_lowp,
            slot_buf,
            view.byte_offset,
            out_buf,
            out_dtype,
            m,
            n,
            k,
            &epi,
        )
    } else {
        // Full-GPU BF16/F32/F16 slot slice -> F16 scratch conversion (ZERO CPU `bytes_to_f16`, ZERO sync!)
        let w_scratch = mps_w_f16.expect("mps_w_f16");
        cast_slot_slice_to_f16_gpu(
            stream,
            slot_buf,
            view.byte_offset,
            view.byte_len,
            view.dtype,
            w_scratch,
            n * k,
            weight_name,
        )?;
        match out_dtype {
            GemmOutputDtype::F16 => {
                gemm_fp16_mps(stream, a_lowp, w_scratch, out_buf, m, n, k, None)?;
                if let (Some(lt), Some(tbuf), Some(df32), Some(df16)) =
                    (lora_target, lora_t, lora_delta_f32, lora_delta_f16)
                {
                    apply_online_lora_f16(stream, a_f32_for_lora, lt, tbuf, df32, df16, out_buf, m)?;
                }
            }
            GemmOutputDtype::F32 => {
                gemm_fp16_to_f32_mps(stream, a_lowp, w_scratch, out_buf, m, n, k, None)?;
                if let (Some(lt), Some(tbuf), Some(df32)) = (lora_target, lora_t, lora_delta_f32) {
                    apply_online_lora_f32(stream, a_f32_for_lora, lt, tbuf, df32, out_buf, m)?;
                }
            }
            GemmOutputDtype::Bf16 => {
                return Err(MetalError::InvalidShape(
                    "MPS FP16 streamed linear does not output BF16".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Return tuple `(out_residual, q_out, k_out, mlp_out)` from [`run_dit_fused_kernels_probe_gpu`].
pub type DitFusedProbeOutputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Runs a compact synthetic DiT fused-kernel GPU pipeline (GPU offline quantization +
/// `gate_residual_adaln_hadamard_q8` + `qkv_int8_split_qknorm_rope` + `fc1_swiglu_hadamard_q8_nax`
/// + `gemm_w8a8_nax_splitk` + optional `gemm_w4a8_nax_typed` MLP) for numerical regression testing.
#[allow(clippy::too_many_arguments)]
pub fn run_dit_fused_kernels_probe_gpu(
    ctx: &MetalContext,
    residual_f32: &[f32],
    delta_f32: &[f32],
    gate_f32: &[f32],
    mod_folded_f32: &[f32],
    w_qkv_f32: &[f32],
    norm_q_f32: &[f32],
    norm_k_f32: &[f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    w_fc1_f32: &[f32],
    w_fc2_f32: &[f32],
    seq_len: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    ffn: usize,
    use_int4_mlp: bool,
) -> Result<DitFusedProbeOutputs, MetalError> {
    let inner = heads * head_dim;
    let res_buf = ctx.buffer_from_slice(residual_f32)?;
    let del_buf = ctx.buffer_from_slice(delta_f32)?;
    let gate_buf = ctx.buffer_from_slice(gate_f32)?;
    let mod_buf = ctx.buffer_from_slice(mod_folded_f32)?;
    let rtype_buf = ctx.buffer_from_slice(&vec![0u8; seq_len])?;
    let signs: Vec<f32> = (0..hidden)
        .map(|c| hadamard_sign(c, DEFAULT_HADAMARD_SEED))
        .collect();
    let signs_buf = ctx.buffer_from_slice(&signs)?;
    let out_res = ctx.alloc_shared(seq_len * hidden * 4)?;
    let act_i8 = ctx.alloc_private(seq_len * hidden.max(ffn))?;
    let act_sc = ctx.alloc_private(seq_len * 4)?;

    // GPU offline weight quantization for QKV [3*inner, hidden], FC1 [2*ffn, hidden], FC2 [hidden, ffn]
    let w_qkv_src = ctx.buffer_from_slice(w_qkv_f32)?;
    let w_qkv_i8 = ctx.alloc_private(3 * inner * hidden)?;
    let sw_qkv = ctx.alloc_private(3 * inner * 4)?;

    let w_fc1_src = ctx.buffer_from_slice(w_fc1_f32)?;
    let w_fc2_src = ctx.buffer_from_slice(w_fc2_f32)?;

    let norm_q_buf = ctx.buffer_from_slice(norm_q_f32)?;
    let norm_k_buf = ctx.buffer_from_slice(norm_k_f32)?;
    let cos_buf = ctx.buffer_from_slice(cos_tab)?;
    let sin_buf = ctx.buffer_from_slice(sin_tab)?;

    let q_out = ctx.alloc_shared(seq_len * inner * 4)?;
    let k_out = ctx.alloc_shared(seq_len * inner * 4)?;
    let v_out = ctx.alloc_shared(seq_len * inner * 4)?;
    let mlp_out = ctx.alloc_shared(seq_len * hidden * 4)?;

    let mut stream = ctx.new_stream()?;
    hadamard_quantize_weights_i8_gpu(
        &mut stream,
        &w_qkv_src,
        HadamardInputDtype::F32,
        &w_qkv_i8,
        &sw_qkv,
        3 * inner,
        hidden,
        DEFAULT_HADAMARD_SEED,
    )?;

    // 1. Fused gate_residual_adaln_hadamard_q8
    gate_residual_adaln_hadamard_q8(
        &mut stream,
        HadamardInputDtype::F32,
        &res_buf,
        &act_i8,
        &act_sc,
        seq_len,
        hidden,
        &GateResAdalnConfig {
            delta: Some(&del_buf),
            gate: Some((&gate_buf, hidden)),
            out_residual: Some(&out_res),
            norm_w: None,
            mod_table: Some((&mod_buf, 2 * hidden)),
            rtype: Some(&rtype_buf),
            signs_buf: Some(&signs_buf),
            out_normed: None,
            mod_add_one: false,
            seed: 0,
            eps: 1e-6,
        },
    )?;

    // 2. Fused qkv_int8_split_qknorm_rope (F32 output for clean comparison)
    qkv_int8_split_qknorm_rope(
        &mut stream,
        &act_i8,
        &act_sc,
        &w_qkv_i8,
        &sw_qkv,
        None,
        Some(&norm_q_buf),
        Some(&norm_k_buf),
        &cos_buf,
        &sin_buf,
        &q_out,
        &k_out,
        &v_out,
        None,
        GemmOutputDtype::F32,
        seq_len,
        hidden,
        heads,
        head_dim,
        rot_dim,
        1e-6,
        false,
    )?;

    // 3. Fused MLP: either INT8 (`fc1_swiglu_hadamard_q8_nax` + `gemm_w8a8_nax_splitk`) or INT4 W4A8
    if use_int4_mlp {
        let g1 = hidden / INT4_GROUP_SIZE;
        let g2 = ffn / INT4_GROUP_SIZE;
        let w_fc1_i4 = ctx.alloc_private(2 * ffn * (hidden / 2))?;
        let sw_fc1_i4 = ctx.alloc_private(g1 * 2 * ffn * 4)?;
        let w_fc2_i4 = ctx.alloc_private(hidden * (ffn / 2))?;
        let sw_fc2_i4 = ctx.alloc_private(g2 * hidden * 4)?;
        let ff1_bf16 = ctx.alloc_private(seq_len * 2 * ffn * 2)?;
        quantize_weights_i4_gpu(
            &mut stream,
            &w_fc1_src,
            HadamardInputDtype::F32,
            &w_fc1_i4,
            &sw_fc1_i4,
            2 * ffn,
            hidden,
            INT4_GROUP_SIZE,
            DEFAULT_HADAMARD_SEED,
        )?;
        quantize_weights_i4_gpu(
            &mut stream,
            &w_fc2_src,
            HadamardInputDtype::F32,
            &w_fc2_i4,
            &sw_fc2_i4,
            hidden,
            ffn,
            INT4_GROUP_SIZE,
            DEFAULT_HADAMARD_SEED,
        )?;
        gemm_w4a8_nax_typed(
            &mut stream,
            &act_i8,
            &act_sc,
            &w_fc1_i4,
            &sw_fc1_i4,
            &ff1_bf16,
            GemmOutputDtype::Bf16,
            seq_len,
            2 * ffn,
            hidden,
            INT4_GROUP_SIZE,
            &GemmEpilogue::default(),
        )?;
        hadamard_rotate_quant_i8(
            &mut stream,
            &ff1_bf16,
            HadamardInputDtype::Bf16,
            &act_i8,
            &act_sc,
            seq_len,
            ffn,
            DEFAULT_HADAMARD_SEED,
            HadamardQuantMode::SwiGlu,
        )?;
        gemm_w4a8_nax_typed(
            &mut stream,
            &act_i8,
            &act_sc,
            &w_fc2_i4,
            &sw_fc2_i4,
            &mlp_out,
            GemmOutputDtype::F32,
            seq_len,
            hidden,
            ffn,
            INT4_GROUP_SIZE,
            &GemmEpilogue::default(),
        )?;
    } else {
        let w_fc1_i8 = ctx.alloc_private(2 * ffn * hidden)?;
        let sw_fc1 = ctx.alloc_private(2 * ffn * 4)?;
        let w_fc2_i8 = ctx.alloc_private(hidden * ffn)?;
        let sw_fc2 = ctx.alloc_private(hidden * 4)?;
        let rot_bf16 = ctx.alloc_private(seq_len * ffn * 2)?;
        let row_amax = ctx.alloc_private(seq_len * 4)?;
        let partial = ctx.alloc_private(2 * seq_len * hidden * 4)?;
        hadamard_quantize_weights_i8_gpu(
            &mut stream,
            &w_fc1_src,
            HadamardInputDtype::F32,
            &w_fc1_i8,
            &sw_fc1,
            2 * ffn,
            hidden,
            DEFAULT_HADAMARD_SEED,
        )?;
        hadamard_quantize_weights_i8_gpu(
            &mut stream,
            &w_fc2_src,
            HadamardInputDtype::F32,
            &w_fc2_i8,
            &sw_fc2,
            hidden,
            ffn,
            DEFAULT_HADAMARD_SEED,
        )?;
        fc1_swiglu_hadamard_q8_nax(
            &mut stream,
            &act_i8,
            &act_sc,
            &w_fc1_i8,
            &sw_fc1,
            None,
            &rot_bf16,
            &row_amax,
            &act_i8,
            &act_sc,
            seq_len,
            ffn,
            hidden,
            DEFAULT_HADAMARD_SEED,
            true,
        )?;
        gemm_w8a8_nax_splitk(
            &mut stream,
            &act_i8,
            &act_sc,
            &w_fc2_i8,
            &sw_fc2,
            &partial,
            &mlp_out,
            GemmOutputDtype::F32,
            seq_len,
            hidden,
            ffn,
            2,
            &GemmEpilogue::default(),
        )?;
    }

    stream.sync()?;
    Ok((
        out_res.as_slice::<f32>()?.to_vec(),
        q_out.as_slice::<f32>()?.to_vec(),
        k_out.as_slice::<f32>()?.to_vec(),
        mlp_out.as_slice::<f32>()?.to_vec(),
    ))
}

/// Exercises hardware NAX online multi-LoRA (`FastH3Lora::load_many` + `OnlineLoraGpu`) on a
/// single INT8 quantized projection and returns the F32 output for regression verification (`P0-9`).
#[allow(clippy::too_many_arguments)]
pub fn run_online_multi_lora_nax_probe_gpu(
    ctx: &MetalContext,
    x_f32: &[f32],
    w_base_f32: &[f32],
    lora: &FastH3Lora,
    target_name: &str,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, MetalError> {
    let x_buf = ctx.buffer_from_slice(x_f32)?;
    let w_src = ctx.buffer_from_slice(w_base_f32)?;
    let w_i8 = ctx.alloc_private(n * k)?;
    let sw = ctx.alloc_private(n * 4)?;
    let act_i8 = ctx.alloc_private(m * k)?;
    let act_sc = ctx.alloc_private(m * 4)?;
    let out_buf = ctx.alloc_shared(m * n * 4)?;
    let online = OnlineLoraGpu::build(ctx, lora)?;

    let mut stream = ctx.new_stream()?;
    hadamard_quantize_weights_i8_gpu(
        &mut stream,
        &w_src,
        HadamardInputDtype::F32,
        &w_i8,
        &sw,
        n,
        k,
        DEFAULT_HADAMARD_SEED,
    )?;
    hadamard_rotate_quant_i8(
        &mut stream,
        &x_buf,
        HadamardInputDtype::F32,
        &act_i8,
        &act_sc,
        m,
        k,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::Plain,
    )?;

    let lora_t_buf = if let Some(lt) = online.get(target_name, n, k) {
        let tbuf = ctx.alloc_private(m * lt.rank * 4)?;
        gemm_f32_mps(&mut stream, &x_buf, &lt.lora_a, &tbuf, m, lt.rank, k, None)?;
        Some((tbuf, lt))
    } else {
        None
    };

    gemm_w8a8_nax(
        &mut stream,
        &act_i8,
        &act_sc,
        &w_i8,
        &sw,
        &out_buf,
        GemmOutputDtype::F32,
        m,
        n,
        k,
        &GemmEpilogue {
            lora: lora_t_buf
                .as_ref()
                .map(|(tbuf, lt)| (tbuf, &lt.lora_b, lt.rank, lt.scale)),
            ..Default::default()
        },
    )?;
    stream.sync()?;
    Ok(out_buf.as_slice::<f32>()?.to_vec())
}
