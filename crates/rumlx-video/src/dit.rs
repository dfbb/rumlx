//! MiniMax-H3 / FastH3 2-Refiner + 50-Block VSA DiT Engine.
//!
//! Features:
//! - Exact 64-token 4x4x4 cube VSA attention via `rumlx_metal::vsa_attention_forward*` with
//!   dynamic `K = ceil((1 - sparsity) * num_video_tiles)`, full prefix retention, and
//!   `attn.to_gate_compress.weight` pooled-QKV broadcast coarse branch.
//! - Decoupled compute precision & residency:
//!   - M5/M6 Metal 4 NAX W8A8 with load-time Hadamard-256 weight rotation + exact LoRA fusion
//!     (`Resident` or `Staged`, ~20.2 GiB core weights).
//!   - M1–M4 MPS FP16 (`Resident` or `AdaptiveBlockStream { resident_blocks }`).
//!   - 16–24 GiB `TwoBlockStream` via `SsdBlockStreamer` (native FastH3 diffusers blocks with
//!     `attn.to_gate_compress.weight` and dynamic LoRA, zero `adaln_proj` I/O overhead).
//! - Data-ward rectified-flow Euler sampler matching `inf/h3-metal/h3_host.c:650-658`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use half::{bf16, f16};
use rumlx_core::TraceRegistry;
use rumlx_metal::{
    DEFAULT_HADAMARD_SEED, GemmEpilogue, GemmOutputDtype, HadamardInputDtype, HadamardQuantMode,
    LoraTensorPatch, MetalBuffer, MetalCommandStream, MetalContext, MetalError, QuantizedWeightI8,
    SafetensorsIndex, SsdBlockStreamer, StreamBlockSpec, VsaScratch, VsaTilePlan, cast_bf16_to_f32,
    cast_f16_to_bf16, cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16,
    flash_attention_dense_f16, gemm_bf16_nax, gemm_bf16_nax_typed, gemm_f32_mps, gemm_fp16_mps,
    gemm_w8a8_nax, hadamard_rotate_quant_i8, hadamard_rotate_weights_bf16_i8,
    hadamard_rotate_weights_i8, rms_norm_f32, rope_f16, swiglu_f32, vsa_attention_forward_f16,
};

use crate::config::{
    DitComputePrecision, DitModelConfig, DitResidencyPolicy, VideoGraphNodes,
};
use crate::modulation::{
    BlockStepModGpu, FastH3SigmaSchedule, Modality, PrecomputedModulation, bytes_to_f16,
    bytes_to_f32, gemm_bf16_nax_with_weight_offset_typed, read_tensor_as_bf16, read_tensor_as_f16,
    read_tensor_as_f32, view_map,
};
use crate::text_encoder::TextEmbedding;

const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const SPATIAL_EXTENT: f64 = 32.0;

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
            .map(|i| (i as f64 * (ratio_h / patch_rows as f64) + (1.0 - ratio_h) / 2.0) * SPATIAL_EXTENT)
            .collect();
        let width_axis: Vec<f64> = (0..patch_cols)
            .map(|i| (i as f64 * (ratio_w / patch_cols as f64) + (1.0 - ratio_w) / 2.0) * SPATIAL_EXTENT)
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

    /// Builds 3-axis DiT RoPE cos/sin tables `[total_tokens, 3 * rope_freq_dim]`.
    pub fn build_rope_tables(&self, cfg: &DitModelConfig) -> (Vec<f32>, Vec<f32>) {
        let freqs = cfg.rope_freq_dim;
        let half = freqs * 3;
        let inv_freq: Vec<f32> = (0..freqs)
            .map(|i| cfg.rope_theta.powf(-(i as f64) / (freqs as f64)) as f32)
            .collect();
        let mut cos_tab = vec![0.0f32; self.total_tokens * half];
        let mut sin_tab = vec![0.0f32; self.total_tokens * half];
        for (row, pos) in self.positions_reordered.iter().enumerate() {
            for (axis, &coord_f64) in pos.iter().enumerate() {
                let coord = coord_f64 as f32;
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
    pub scale: f32,
}

/// Parsed LoRA adapter mapped cleanly to FastH3 diffusers tensor names.
#[derive(Debug, Clone, Default)]
pub struct FastH3Lora {
    pub entries: HashMap<String, Vec<ParsedLoraEntry>>,
    pub path: Option<PathBuf>,
    pub scale: f32,
}

impl FastH3Lora {
    /// Loads a `.safetensors` LoRA file (supporting both FastH3 diffusers names and
    /// MiniMax-H3 / ComfyUI `diffusion_model.blocks.*` names including `qkv_proj` split
    /// and `mlp.fc1` SwiGLU half-swap).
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

            let mut eff_scale = user_scale;
            if let Some(alpha_name) = alpha_opt {
                let vals = read_tensor_as_f32(&index, &alpha_name)?;
                if let Some(&alpha) = vals.first() {
                    eff_scale *= alpha / (rank as f32);
                }
            }
            if eff_scale == 0.0 {
                continue;
            }

            let lora_a = read_tensor_as_f32(&index, &a_name)?;
            let lora_b = read_tensor_as_f32(&index, &b_name)?;

            for (target, b_slice, target_out) in map_lora_module(&module, &lora_b, out_dim, rank) {
                entries.entry(target.clone()).or_default().push(ParsedLoraEntry {
                    target_tensor: target,
                    lora_a: lora_a.clone(),
                    lora_b: b_slice,
                    rank,
                    in_dim,
                    out_dim: target_out,
                    scale: eff_scale,
                });
            }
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
        })
    }

    pub fn has_target(&self, target: &str) -> bool {
        self.entries.contains_key(target)
    }

    /// Fuses matching LoRA deltas directly into a host F32 `[out_dim, in_dim]` weight matrix.
    pub fn fuse_into_f32(&self, target: &str, w: &mut [f32], out_dim: usize, in_dim: usize) {
        let Some(patches) = self.entries.get(target) else {
            return;
        };
        for p in patches {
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

    /// Builds `SsdBlockStreamer::with_lora` metadata per block index.
    pub fn streamer_patches(&self, num_blocks: usize) -> HashMap<usize, Vec<LoraTensorPatch>> {
        let mut map: HashMap<usize, Vec<LoraTensorPatch>> = HashMap::new();
        for blk in 0..num_blocks {
            let prefix = format!("transformer_blocks.{blk}.");
            let mut list = Vec::new();
            for (target, patches) in &self.entries {
                if target.starts_with(&prefix) {
                    for p in patches {
                        list.push(LoraTensorPatch {
                            target_tensor: target.clone(),
                            lora_a_name: format!("{target}.lora_A"),
                            lora_b_name: format!("{target}.lora_B"),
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
fn map_lora_module(
    module: &str,
    lora_b: &[f32],
    out_dim: usize,
    rank: usize,
) -> Vec<(String, Vec<f32>, usize)> {
    // Parse block prefix: `blocks.<N>.<rest>` or `transformer_blocks.<N>.<rest>`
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
        match tail {
            "attn.qkv_proj" if out_dim.is_multiple_of(3) => {
                // Stacked [Q, K, V] -> split into diffusers to_q, to_k, to_v!
                let third = out_dim / 3;
                let elems = third * rank;
                return vec![
                    (
                        format!("{pfx}attn.to_q.weight"),
                        lora_b[0..elems].to_vec(),
                        third,
                    ),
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
                ];
            }
            "attn.to_q" => return vec![(format!("{pfx}attn.to_q.weight"), lora_b.to_vec(), out_dim)],
            "attn.to_k" => return vec![(format!("{pfx}attn.to_k.weight"), lora_b.to_vec(), out_dim)],
            "attn.to_v" => return vec![(format!("{pfx}attn.to_v.weight"), lora_b.to_vec(), out_dim)],
            "attn.to_gate_compress" => {
                return vec![(
                    format!("{pfx}attn.to_gate_compress.weight"),
                    lora_b.to_vec(),
                    out_dim,
                )];
            }
            "attn.out_proj" | "attn.to_out.0" | "attn.to_out" => {
                return vec![(
                    format!("{pfx}attn.to_out.0.weight"),
                    lora_b.to_vec(),
                    out_dim,
                )];
            }
            "mlp.fc1" if out_dim.is_multiple_of(2) => {
                // ComfyUI `mlp.fc1` is [gate, up]; diffusers `ff.net.0.proj` is [up, gate] -> swap halves!
                let half = (out_dim / 2) * rank;
                let mut swapped = Vec::with_capacity(lora_b.len());
                swapped.extend_from_slice(&lora_b[half..]);
                swapped.extend_from_slice(&lora_b[..half]);
                return vec![(format!("{pfx}ff.net.0.proj.weight"), swapped, out_dim)];
            }
            "ff.net.0.proj" => {
                return vec![(
                    format!("{pfx}ff.net.0.proj.weight"),
                    lora_b.to_vec(),
                    out_dim,
                )];
            }
            "mlp.fc2" | "ff.net.2" => {
                return vec![(format!("{pfx}ff.net.2.weight"), lora_b.to_vec(), out_dim)];
            }
            _ => return Vec::new(),
        }
    }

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

/// GPU-resident Hadamard-256 rotated W8A8 weights for one DiT block (~404 MiB).
struct NaxInt8DitBlock {
    w_q: MetalBuffer,
    sw_q: MetalBuffer,
    w_k: MetalBuffer,
    sw_k: MetalBuffer,
    w_v: MetalBuffer,
    sw_v: MetalBuffer,
    w_gate: MetalBuffer,
    sw_gate: MetalBuffer,
    w_out: MetalBuffer,
    sw_out: MetalBuffer,
    w_fc1: MetalBuffer,
    sw_fc1: MetalBuffer,
    w_fc2: MetalBuffer,
    sw_fc2: MetalBuffer,
    norm_q: MetalBuffer,
    norm_k: MetalBuffer,
}

/// GPU-resident FP16 weights for one DiT block (M1–M4 MPS path, ~808 MiB).
struct MpsFp16DitBlock {
    w_q: MetalBuffer,
    w_k: MetalBuffer,
    w_v: MetalBuffer,
    w_gate: MetalBuffer,
    w_out: MetalBuffer,
    w_fc1: MetalBuffer,
    w_fc2: MetalBuffer,
    norm_q: MetalBuffer,
    norm_k: MetalBuffer,
}

/// Small persistent DiT input/output projections (~10 MiB total).
struct DitIoWeights {
    proj_in_w: MetalBuffer, // [5376, 96] F32
    proj_in_b: MetalBuffer, // [5376] F32
    audio_in_w: MetalBuffer, // [5376, 32] F32
    audio_in_b: MetalBuffer, // [5376] F32
    proj_out_w: MetalBuffer, // [96, 5376] F32
    proj_out_b: MetalBuffer, // [96] F32
    audio_out_w: MetalBuffer, // [32, 5376] F32
    audio_out_b: MetalBuffer, // [32] F32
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

/// Complete hot-resident Token Refiner (~1.6 GiB) kept resident on `DitResidencyPolicy::Resident`
/// so warm runs never re-read 1.6 GiB from disk.
struct ResidentTokenRefiner {
    use_nax: bool,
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

        let mut cond_w = read_tensor_as_f32(index, "context_embedder.weight")?;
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
            cond_w,
            cond_b,
            blocks,
            final_norm_w,
        })
    }
}

enum DitCoreStorage {
    NaxInt8Resident(Vec<NaxInt8DitBlock>),
    NaxInt8Hybrid {
        resident: Vec<NaxInt8DitBlock>,
        stream_start_layer: usize,
        index: Arc<SafetensorsIndex>,
        lora: Option<Arc<FastH3Lora>>,
    },
    MpsFp16Hybrid {
        resident: Vec<MpsFp16DitBlock>,
        stream_start_layer: usize,
        index: Arc<SafetensorsIndex>,
        lora: Option<Arc<FastH3Lora>>,
    },
    TwoBlockStream {
        use_nax_bf16: bool,
        index: Arc<SafetensorsIndex>,
        lora: Option<Arc<FastH3Lora>>,
    },
}

/// Complete FastH3 DiT engine supporting Resident NAX INT8, Staged NAX INT8,
/// AdaptiveBlockStream NAX INT8 / M1–M4 FP16, and TwoBlockStream low-RAM modes.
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
    /// Precomputes and folds the 4-step `[999, 749, 500, 250]` modulation tables first so
    /// the 24.23 GiB `adaln_proj` weights are never kept resident alongside the DiT core.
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
        let modulation = PrecomputedModulation::precompute_from_index(
            ctx,
            &index,
            &cfg,
            schedule,
        )?;

        // 2. Load tiny I/O projection weights (with optional LoRA fusion).
        let io = load_io_weights(ctx, &index, &cfg, lora.as_deref())?;

        // 2b. On `Resident` tier, keep Token Refiner (~1.6 GiB) hot-resident to avoid disk IO on warm runs!
        let refiner = if residency == DitResidencyPolicy::Resident {
            Some(ResidentTokenRefiner::load(ctx, &index, &cfg, lora.as_deref())?)
        } else {
            None
        };

        // 3. Load core blocks according to decoupled (precision, residency).
        let use_nax = ctx.has_metal4_nax()
            && ctx.has_nax_library()
            && precision == DitComputePrecision::Metal4NaxInt8;

        let storage = match (use_nax, residency) {
            (true, DitResidencyPolicy::Resident | DitResidencyPolicy::Staged) => {
                let blocks = load_nax_int8_blocks_range(
                    ctx,
                    &index,
                    &cfg,
                    0..cfg.num_layers,
                    lora.as_deref(),
                )?;
                DitCoreStorage::NaxInt8Resident(blocks)
            }
            (true, DitResidencyPolicy::TwoBlockStream) => DitCoreStorage::TwoBlockStream {
                use_nax_bf16: true,
                index: Arc::clone(&index),
                lora: lora.clone(),
            },
            (true, DitResidencyPolicy::AdaptiveBlockStream { resident_blocks }) => {
                let n_res = resident_blocks.min(cfg.num_layers);
                let resident =
                    load_nax_int8_blocks_range(ctx, &index, &cfg, 0..n_res, lora.as_deref())?;
                DitCoreStorage::NaxInt8Hybrid {
                    resident,
                    stream_start_layer: n_res,
                    index: Arc::clone(&index),
                    lora: lora.clone(),
                }
            }
            (false, DitResidencyPolicy::Resident | DitResidencyPolicy::Staged) => {
                let resident = load_mps_fp16_blocks(
                    ctx,
                    &index,
                    &cfg,
                    0..cfg.num_layers,
                    lora.as_deref(),
                )?;
                DitCoreStorage::MpsFp16Hybrid {
                    resident,
                    stream_start_layer: cfg.num_layers,
                    index: Arc::clone(&index),
                    lora: lora.clone(),
                }
            }
            (false, DitResidencyPolicy::AdaptiveBlockStream { resident_blocks }) => {
                let n_res = resident_blocks.min(cfg.num_layers);
                let resident =
                    load_mps_fp16_blocks(ctx, &index, &cfg, 0..n_res, lora.as_deref())?;
                DitCoreStorage::MpsFp16Hybrid {
                    resident,
                    stream_start_layer: n_res,
                    index: Arc::clone(&index),
                    lora: lora.clone(),
                }
            }
            (false, DitResidencyPolicy::TwoBlockStream) => DitCoreStorage::TwoBlockStream {
                use_nax_bf16: false,
                index: Arc::clone(&index),
                lora: lora.clone(),
            },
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
        })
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
    /// Uses hot-resident GPU weights on `Resident` tier (ZERO disk IO) and independent dense
    /// FlashAttention (`flash_attention_dense_f16`, completely skipping VSA tile pooling/selection).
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

        // Reusable refiner activation buffers (tiny: rows ~ 8..128; FP16 attention!)
        let text_f32: Vec<f32> = text.values.iter().map(|v| v.to_f32()).collect();
        let text_buf = self.ctx.buffer_from_slice(&text_f32)?;
        let mut hidden_buf = self.ctx.alloc_shared(rows * hidden * 4)?;
        let norm_buf = self.ctx.alloc_shared(rows * hidden * 4)?;
        let norm_lowp = self.ctx.alloc_shared(rows * hidden * 2)?;
        let q_buf = self.ctx.alloc_shared(rows * inner * 2)?;
        let k_buf = self.ctx.alloc_shared(rows * inner * 2)?;
        let v_buf = self.ctx.alloc_shared(rows * inner * 2)?;
        let q_normed = self.ctx.alloc_shared(rows * inner * 2)?;
        let k_normed = self.ctx.alloc_shared(rows * inner * 2)?;
        let attn_out = self.ctx.alloc_shared(rows * inner * 2)?;
        let attn_lowp = self.ctx.alloc_shared(rows * inner * 2)?;
        let ff1_buf = self.ctx.alloc_shared(rows * ffn * 2 * 4)?;
        let act_buf = self.ctx.alloc_shared(rows * ffn * 4)?;
        let act_lowp = self.ctx.alloc_shared(rows * ffn * 2)?;
        let branch_buf = self.ctx.alloc_shared(rows * hidden * 4)?;
        let mps_out_f16 = if !use_nax {
            Some(self.ctx.alloc_shared(rows * ffn * 2 * 2)?)
        } else {
            None
        };
        let dummy_cos = self.ctx.buffer_from_slice(&vec![1.0f32; rows])?;
        let dummy_sin = self.ctx.buffer_from_slice(&vec![0.0f32; rows])?;

        if let Some(refiner) = &self.refiner {
            // Fast hot-resident path: ZERO disk IO!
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

                rms_norm_f32(
                    &mut stream,
                    &hidden_buf,
                    Some(&blk.norm1_w),
                    None,
                    &norm_buf,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;

                if refiner.use_nax {
                    cast_f32_to_bf16(&mut stream, &norm_buf, &norm_lowp, rows * hidden)?;
                    for (w, dst) in [(&blk.w_q, &q_buf), (&blk.w_k, &k_buf), (&blk.w_v, &v_buf)] {
                        gemm_bf16_nax_typed(
                            &mut stream,
                            &norm_lowp,
                            w,
                            dst,
                            GemmOutputDtype::F16,
                            rows,
                            inner,
                            hidden,
                            &GemmEpilogue::default(),
                        )?;
                    }
                } else {
                    cast_f32_to_f16(&mut stream, &norm_buf, &norm_lowp, rows * hidden)?;
                    for (w, dst) in [(&blk.w_q, &q_buf), (&blk.w_k, &k_buf), (&blk.w_v, &v_buf)] {
                        gemm_fp16_mps(&mut stream, &norm_lowp, w, dst, rows, inner, hidden, None)?;
                    }
                }

                // Per-head QK RMSNorm (rot_dim = 0 -> no RoPE in refiner) + Dense FlashAttention
                rope_f16(
                    &mut stream,
                    &q_buf,
                    Some(&blk.qn_w),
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
                    &mut stream,
                    &k_buf,
                    Some(&blk.kn_w),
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
                    &mut stream,
                    &q_normed,
                    &k_normed,
                    &v_buf,
                    &attn_out,
                    rows,
                    heads,
                    head_dim,
                    scale,
                )?;

                if refiner.use_nax {
                    cast_f16_to_bf16(&mut stream, &attn_out, &attn_lowp, rows * inner)?;
                    gemm_bf16_nax(
                        &mut stream,
                        &attn_lowp,
                        &blk.w_out,
                        &hidden_buf,
                        rows,
                        hidden,
                        inner,
                        &GemmEpilogue {
                            residual_add: true,
                            ..Default::default()
                        },
                    )?;
                } else {
                    let out16 = mps_out_f16.as_ref().expect("mps_out_f16");
                    gemm_fp16_mps(&mut stream, &attn_out, &blk.w_out, out16, rows, hidden, inner, None)?;
                    cast_f16_to_f32(&mut stream, out16, &branch_buf, rows * hidden)?;
                    stream.sync()?;
                    add_f32_buffers(&mut hidden_buf, &branch_buf)?;
                }

                // MLP norm -> fc1 -> SwiGLU -> fc2 + residual
                rms_norm_f32(
                    &mut stream,
                    &hidden_buf,
                    Some(&blk.norm2_w),
                    None,
                    &norm_buf,
                    rows,
                    hidden,
                    self.cfg.norm_eps,
                )?;
                if refiner.use_nax {
                    cast_f32_to_bf16(&mut stream, &norm_buf, &norm_lowp, rows * hidden)?;
                    gemm_bf16_nax(
                        &mut stream,
                        &norm_lowp,
                        &blk.w_fc1,
                        &ff1_buf,
                        rows,
                        ffn * 2,
                        hidden,
                        &GemmEpilogue::default(),
                    )?;
                    swiglu_f32(&mut stream, &ff1_buf, &act_buf, rows, ffn)?;
                    cast_f32_to_bf16(&mut stream, &act_buf, &act_lowp, rows * ffn)?;
                    gemm_bf16_nax(
                        &mut stream,
                        &act_lowp,
                        &blk.w_fc2,
                        &hidden_buf,
                        rows,
                        hidden,
                        ffn,
                        &GemmEpilogue {
                            residual_add: true,
                            ..Default::default()
                        },
                    )?;
                } else {
                    let out16 = mps_out_f16.as_ref().expect("mps_out_f16");
                    cast_f32_to_f16(&mut stream, &norm_buf, &norm_lowp, rows * hidden)?;
                    gemm_fp16_mps(&mut stream, &norm_lowp, &blk.w_fc1, out16, rows, ffn * 2, hidden, None)?;
                    cast_f16_to_f32(&mut stream, out16, &ff1_buf, rows * ffn * 2)?;
                    swiglu_f32(&mut stream, &ff1_buf, &act_buf, rows, ffn)?;
                    cast_f32_to_f16(&mut stream, &act_buf, &act_lowp, rows * ffn)?;
                    gemm_fp16_mps(&mut stream, &act_lowp, &blk.w_fc2, out16, rows, hidden, ffn, None)?;
                    cast_f16_to_f32(&mut stream, out16, &branch_buf, rows * hidden)?;
                    stream.sync()?;
                    add_f32_buffers(&mut hidden_buf, &branch_buf)?;
                }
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
            return Ok(norm_buf.as_slice::<f32>()?.to_vec());
        }

        // Non-resident fallback (Staged / AdaptiveBlockStream / TwoBlockStream): stream from F_NOCACHE index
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
        stream.sync()?;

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

            rms_norm_f32(
                &mut stream,
                &hidden_buf,
                Some(&norm1_w),
                None,
                &norm_buf,
                rows,
                hidden,
                self.cfg.norm_eps,
            )?;

            for (suffix, dst) in [
                ("attn.to_q.weight", &q_buf),
                ("attn.to_k.weight", &k_buf),
                ("attn.to_v.weight", &v_buf),
            ] {
                linear_from_index(
                    &self.ctx,
                    &mut stream,
                    use_nax,
                    &index,
                    &format!("{pfx}{suffix}"),
                    &norm_buf,
                    &norm_lowp,
                    dst,
                    true,
                    rows,
                    inner,
                    hidden,
                    false,
                )?;
            }

            rope_f16(
                &mut stream,
                &q_buf,
                Some(&qn_w),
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
                &mut stream,
                &k_buf,
                Some(&kn_w),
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
                &mut stream,
                &q_normed,
                &k_normed,
                &v_buf,
                &attn_out,
                rows,
                heads,
                head_dim,
                scale,
            )?;

            // Output proj + residual (cast attn_out FP16 -> attn_lowp BF16/F16)
            if use_nax {
                cast_f16_to_bf16(&mut stream, &attn_out, &attn_lowp, rows * inner)?;
                let w_bf16 = self
                    .ctx
                    .buffer_from_slice(&read_tensor_as_bf16(&index, &format!("{pfx}attn.to_out.0.weight"))?)?;
                gemm_bf16_nax(
                    &mut stream,
                    &attn_lowp,
                    &w_bf16,
                    &hidden_buf,
                    rows,
                    hidden,
                    inner,
                    &GemmEpilogue {
                        residual_add: true,
                        ..Default::default()
                    },
                )?;
                stream.sync()?;
            } else {
                let out16 = mps_out_f16.as_ref().expect("mps_out_f16");
                let w_f16 = self
                    .ctx
                    .buffer_from_slice(&read_tensor_as_f16(&index, &format!("{pfx}attn.to_out.0.weight"))?)?;
                gemm_fp16_mps(&mut stream, &attn_out, &w_f16, out16, rows, hidden, inner, None)?;
                cast_f16_to_f32(&mut stream, out16, &branch_buf, rows * hidden)?;
                stream.sync()?;
                add_f32_buffers(&mut hidden_buf, &branch_buf)?;
            }

            // MLP norm -> fc1 -> SwiGLU -> fc2 + residual
            rms_norm_f32(
                &mut stream,
                &hidden_buf,
                Some(&norm2_w),
                None,
                &norm_buf,
                rows,
                hidden,
                self.cfg.norm_eps,
            )?;
            linear_from_index(
                &self.ctx,
                &mut stream,
                use_nax,
                &index,
                &format!("{pfx}ff.net.0.proj.weight"),
                &norm_buf,
                &norm_lowp,
                &ff1_buf,
                false,
                rows,
                ffn * 2,
                hidden,
                false,
            )?;
            swiglu_f32(&mut stream, &ff1_buf, &act_buf, rows, ffn)?;
            linear_from_index(
                &self.ctx,
                &mut stream,
                use_nax,
                &index,
                &format!("{pfx}ff.net.2.weight"),
                &act_buf,
                &act_lowp,
                &branch_buf,
                false,
                rows,
                hidden,
                ffn,
                false,
            )?;
            stream.sync()?;
            add_f32_buffers(&mut hidden_buf, &branch_buf)?;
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

        Ok(norm_buf.as_slice::<f32>()?.to_vec())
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

        // Build RoPE tables, rtype buffer, and reusable VSA scratch once for all 4 steps!
        let (rope_cos, rope_sin) = layout.build_rope_tables(&self.cfg);
        let rope_cos_buf = self.ctx.buffer_from_slice(&rope_cos)?;
        let rope_sin_buf = self.ctx.buffer_from_slice(&rope_sin)?;
        let rtype_buf = self.ctx.buffer_from_slice(&layout.rtype)?;
        let zero_rtype_video = self.ctx.buffer_from_slice(&vec![0u8; layout.video_rows])?;
        let zero_rtype_audio = self.ctx.buffer_from_slice(&vec![0u8; layout.audio_rows])?;
        let vsa_scratch = VsaScratch::new(&self.ctx, &layout.vsa_plan, heads, head_dim)?;

        // Reusable GPU activations across all 50 blocks x 4 steps!
        // Attention Q/K/V/Gate/AttnOut stay in FP16 to halve bandwidth & memory vs FP32!
        let mut hidden_buf = self.ctx.alloc_shared(seq_len * hidden * 4)?;
        let q_raw = self.ctx.alloc_private(seq_len * inner * 2)?;
        let k_raw = self.ctx.alloc_private(seq_len * inner * 2)?;
        let v_buf = self.ctx.alloc_private(seq_len * inner * 2)?;
        let gate_buf = self.ctx.alloc_private(seq_len * inner * 2)?;
        let q_rot = self.ctx.alloc_private(seq_len * inner * 2)?;
        let k_rot = self.ctx.alloc_private(seq_len * inner * 2)?;
        let attn_out = self.ctx.alloc_private(seq_len * inner * 2)?;

        // Precision-specific scratch buffers
        let has_nax_int8 = matches!(
            self.storage,
            DitCoreStorage::NaxInt8Resident(_) | DitCoreStorage::NaxInt8Hybrid { .. }
        );
        let has_non_int8 = !matches!(self.storage, DitCoreStorage::NaxInt8Resident(_));
        let act_i8_buf = if has_nax_int8 {
            Some(self.ctx.alloc_private(seq_len * ffn)?) // covers K = 5376, 7168, 14336
        } else {
            None
        };
        let act_scales_buf = if has_nax_int8 {
            Some(self.ctx.alloc_private(seq_len * 4)?)
        } else {
            None
        };
        let ff1_bf16_buf = if has_nax_int8 {
            Some(self.ctx.alloc_private(seq_len * ffn * 2 * 2)?)
        } else {
            None
        };

        // Fallback scratch for non-pure-NAX-INT8 modes (NaxInt8Hybrid tail, M1–M4 MPS FP16, TwoBlockStream)
        let norm_f32_buf = if has_non_int8 {
            Some(self.ctx.alloc_shared(seq_len * hidden * 4)?)
        } else {
            None
        };
        let mut act_lowp_buf = if has_non_int8 {
            Some(self.ctx.alloc_shared(seq_len * ffn * 2)?)
        } else {
            None
        };
        let ff1_f32_buf = if has_non_int8 {
            Some(self.ctx.alloc_shared(seq_len * ffn * 2 * 4)?)
        } else {
            None
        };
        let branch_f32_buf = if has_non_int8 {
            Some(self.ctx.alloc_shared(seq_len * hidden * 4)?)
        } else {
            None
        };
        let need_mps_scratch = matches!(
            self.storage,
            DitCoreStorage::MpsFp16Hybrid { .. }
                | DitCoreStorage::TwoBlockStream {
                    use_nax_bf16: false,
                    ..
                }
        );
        let mut mps_w_f16 = if need_mps_scratch {
            Some(self.ctx.alloc_shared(ffn * 2 * hidden * 2)?)
        } else {
            None
        };
        let mps_out_f16 = if need_mps_scratch {
            Some(self.ctx.alloc_shared(seq_len * ffn * 2 * 2)?)
        } else {
            None
        };

        // Input/output small staging buffers
        let mut video_in_buf =
            self.ctx
                .alloc_shared(layout.video_rows * self.cfg.video_patch_dim() * 4)?;
        let mut audio_in_buf =
            self.ctx
                .alloc_shared(layout.audio_rows * self.cfg.audio_in_channels * 4)?;
        let video_emb_buf = self.ctx.alloc_shared(layout.video_rows * hidden * 4)?;
        let audio_emb_buf = self.ctx.alloc_shared(layout.audio_rows * hidden * 4)?;
        let mut final_video_in = self.ctx.alloc_shared(layout.video_rows * hidden * 4)?;
        let mut final_audio_in = self.ctx.alloc_shared(layout.audio_rows * hidden * 4)?;
        let final_video_norm = self.ctx.alloc_shared(layout.video_rows * hidden * 4)?;
        let final_audio_norm = self.ctx.alloc_shared(layout.audio_rows * hidden * 4)?;
        let video_out_buf =
            self.ctx
                .alloc_shared(layout.video_rows * self.cfg.video_patch_dim() * 4)?;
        let audio_out_buf =
            self.ctx
                .alloc_shared(layout.audio_rows * self.cfg.audio_in_channels * 4)?;

        // Prepare optional SSD streamer for streaming / hybrid modes (core tensors ONLY, no adaln_proj!).
        let streamer = match &self.storage {
            DitCoreStorage::NaxInt8Hybrid {
                stream_start_layer,
                index,
                lora,
                ..
            }
            | DitCoreStorage::MpsFp16Hybrid {
                stream_start_layer,
                index,
                lora,
                ..
            } if *stream_start_layer < self.cfg.num_layers => {
                let specs = build_fasth3_core_stream_specs(*stream_start_layer, self.cfg.num_layers);
                let loras = lora
                    .as_ref()
                    .map(|l| l.streamer_patches(self.cfg.num_layers))
                    .unwrap_or_default();
                Some((
                    *stream_start_layer,
                    SsdBlockStreamer::with_lora(&self.ctx, Arc::clone(index), specs, 2, loras)?,
                ))
            }
            DitCoreStorage::TwoBlockStream { index, lora, .. } => {
                let specs = build_fasth3_core_stream_specs(0, self.cfg.num_layers);
                let loras = lora
                    .as_ref()
                    .map(|l| l.streamer_patches(self.cfg.num_layers))
                    .unwrap_or_default();
                Some((
                    0usize,
                    SsdBlockStreamer::with_lora(&self.ctx, Arc::clone(index), specs, 2, loras)?,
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

            // 2. Run all 50 DiT blocks
            if let Some((_, ref s)) = streamer {
                s.prefetch(0)?;
            }

            for blk in 0..self.cfg.num_layers {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(MetalError::Kernel(format!(
                        "cancelled during DiT step {step} block {blk}"
                    )));
                }
                trace.inc_node(nodes.dit_block(blk));
                let blk_mod = &self.modulation.blocks[blk][step];

                match &self.storage {
                    DitCoreStorage::NaxInt8Resident(blocks) => {
                        run_nax_int8_dit_block(
                            &mut stream,
                            &blocks[blk],
                            blk_mod,
                            &hidden_buf,
                            &rtype_buf,
                            &rope_cos_buf,
                            &rope_sin_buf,
                            act_i8_buf.as_ref().expect("act_i8"),
                            act_scales_buf.as_ref().expect("act_scales"),
                            &q_raw,
                            &k_raw,
                            &v_buf,
                            &gate_buf,
                            &q_rot,
                            &k_rot,
                            &attn_out,
                            ff1_bf16_buf.as_ref().expect("ff1_bf16"),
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
                            vsa_sparsity,
                            self.cfg.norm_eps,
                            self.cfg.qk_norm_eps,
                        )?;
                        // Commit periodically without blocking CPU to keep command buffers lean
                        if (blk + 1) % 5 == 0 {
                            stream.commit()?;
                        }
                    }
                    DitCoreStorage::NaxInt8Hybrid {
                        resident,
                        stream_start_layer,
                        lora,
                        ..
                    } => {
                        if blk < *stream_start_layer {
                            run_nax_int8_dit_block(
                                &mut stream,
                                &resident[blk],
                                blk_mod,
                                &hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                act_i8_buf.as_ref().expect("act_i8"),
                                act_scales_buf.as_ref().expect("act_scales"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_bf16_buf.as_ref().expect("ff1_bf16"),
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
                                vsa_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            if (blk + 1) % 5 == 0 {
                                stream.commit()?;
                            }
                        } else {
                            let (base, s) = streamer.as_ref().expect("nax hybrid streamer");
                            let s_idx = blk - base;
                            let guard = s.acquire(s_idx)?;
                            if s_idx + 1 < s.num_blocks() {
                                s.prefetch(s_idx + 1)?;
                            }
                            run_streamed_dit_block(
                                &self.ctx,
                                &mut stream,
                                true,
                                blk,
                                &guard,
                                blk_mod,
                                lora.as_deref(),
                                &mut hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                norm_f32_buf.as_ref().expect("norm_f32"),
                                act_lowp_buf.as_mut().expect("act_lowp"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_f32_buf.as_ref().expect("ff1_f32"),
                                branch_f32_buf.as_ref().expect("branch_f32"),
                                None,
                                None,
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
                                vsa_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            drop(guard);
                        }
                    }
                    DitCoreStorage::MpsFp16Hybrid {
                        resident,
                        stream_start_layer,
                        lora,
                        ..
                    } => {
                        if blk < *stream_start_layer {
                            run_mps_fp16_dit_block(
                                &mut stream,
                                &resident[blk],
                                blk_mod,
                                &mut hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                norm_f32_buf.as_ref().expect("norm_f32"),
                                act_lowp_buf.as_mut().expect("act_lowp"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_f32_buf.as_ref().expect("ff1_f32"),
                                branch_f32_buf.as_ref().expect("branch_f32"),
                                mps_out_f16.as_ref().expect("mps_out_f16"),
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
                                vsa_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                        } else {
                            let (base, s) = streamer.as_ref().expect("hybrid streamer");
                            let s_idx = blk - base;
                            let guard = s.acquire(s_idx)?;
                            if s_idx + 1 < s.num_blocks() {
                                s.prefetch(s_idx + 1)?;
                            }
                            run_streamed_dit_block(
                                &self.ctx,
                                &mut stream,
                                false,
                                blk,
                                &guard,
                                blk_mod,
                                lora.as_deref(),
                                &mut hidden_buf,
                                &rtype_buf,
                                &rope_cos_buf,
                                &rope_sin_buf,
                                norm_f32_buf.as_ref().expect("norm_f32"),
                                act_lowp_buf.as_mut().expect("act_lowp"),
                                &q_raw,
                                &k_raw,
                                &v_buf,
                                &gate_buf,
                                &q_rot,
                                &k_rot,
                                &attn_out,
                                ff1_f32_buf.as_ref().expect("ff1_f32"),
                                branch_f32_buf.as_ref().expect("branch_f32"),
                                mps_w_f16.as_mut(),
                                mps_out_f16.as_ref(),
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
                                vsa_sparsity,
                                self.cfg.norm_eps,
                                self.cfg.qk_norm_eps,
                            )?;
                            drop(guard);
                        }
                    }
                    DitCoreStorage::TwoBlockStream {
                        use_nax_bf16,
                        lora,
                        ..
                    } => {
                        let (_, s) = streamer.as_ref().expect("two-block streamer");
                        let guard = s.acquire(blk)?;
                        if blk + 1 < s.num_blocks() {
                            s.prefetch(blk + 1)?;
                        }
                        run_streamed_dit_block(
                            &self.ctx,
                            &mut stream,
                            *use_nax_bf16,
                            blk,
                            &guard,
                            blk_mod,
                            lora.as_deref(),
                            &mut hidden_buf,
                            &rtype_buf,
                            &rope_cos_buf,
                            &rope_sin_buf,
                            norm_f32_buf.as_ref().expect("norm_f32"),
                            act_lowp_buf.as_mut().expect("act_lowp"),
                            &q_raw,
                            &k_raw,
                            &v_buf,
                            &gate_buf,
                            &q_rot,
                            &k_rot,
                            &attn_out,
                            ff1_f32_buf.as_ref().expect("ff1_f32"),
                            branch_f32_buf.as_ref().expect("branch_f32"),
                            mps_w_f16.as_mut(),
                            mps_out_f16.as_ref(),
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
                            vsa_sparsity,
                            self.cfg.norm_eps,
                            self.cfg.qk_norm_eps,
                        )?;
                        drop(guard);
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
    (start_layer..num_layers)
        .enumerate()
        .map(|(block_index, layer)| {
            let p = format!("transformer_blocks.{layer}.");
            StreamBlockSpec {
                block_index,
                tensor_names: vec![
                    format!("{p}attn.norm_q.weight"),
                    format!("{p}attn.norm_k.weight"),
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

fn load_io_weights(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    cfg: &DitModelConfig,
    lora: Option<&FastH3Lora>,
) -> Result<DitIoWeights, MetalError> {
    let load_w = |name: &str, out_d: usize, in_d: usize| -> Result<MetalBuffer, MetalError> {
        let mut w = read_tensor_as_f32(index, name)?;
        if let Some(l) = lora {
            l.fuse_into_f32(name, &mut w, out_d, in_d);
        }
        ctx.buffer_from_slice(&w)
    };
    let proj_in_w = load_w("proj_in.weight", cfg.hidden_size, cfg.video_patch_dim())?;
    let proj_in_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "proj_in.bias")?)?;
    let audio_in_w = load_w("audio_proj_in.weight", cfg.hidden_size, cfg.audio_in_channels)?;
    let audio_in_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "audio_proj_in.bias")?)?;
    let proj_out_w = load_w("proj_out.weight", cfg.video_patch_dim(), cfg.hidden_size)?;
    let proj_out_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "proj_out.bias")?)?;
    let audio_out_w = load_w("audio_proj_out.weight", cfg.audio_in_channels, cfg.hidden_size)?;
    let audio_out_b = ctx.buffer_from_slice(&read_tensor_as_f32(index, "audio_proj_out.bias")?)?;
    Ok(DitIoWeights {
        proj_in_w,
        proj_in_b,
        audio_in_w,
        audio_in_b,
        proj_out_w,
        proj_out_b,
        audio_out_w,
        audio_out_b,
    })
}

fn load_quantize_one_matrix(
    index: &SafetensorsIndex,
    name: &str,
    out_dim: usize,
    in_dim: usize,
    lora: Option<&FastH3Lora>,
) -> Result<QuantizedWeightI8, MetalError> {
    if let Some(l) = lora
        && l.has_target(name)
    {
        let mut w = read_tensor_as_f32(index, name)?;
        l.fuse_into_f32(name, &mut w, out_dim, in_dim);
        return hadamard_rotate_weights_i8(&w, out_dim, in_dim, DEFAULT_HADAMARD_SEED);
    }
    let w_bf16 = read_tensor_as_bf16(index, name)?;
    hadamard_rotate_weights_bf16_i8(&w_bf16, out_dim, in_dim, DEFAULT_HADAMARD_SEED)
}

fn load_nax_int8_blocks_range(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    cfg: &DitModelConfig,
    range: std::ops::Range<usize>,
    lora: Option<&FastH3Lora>,
) -> Result<Vec<NaxInt8DitBlock>, MetalError> {
    let hidden = cfg.hidden_size;
    let inner = cfg.inner_dim();
    let ffn = cfg.ffn_dim;
    let t0 = Instant::now();
    let mut blocks = Vec::with_capacity(range.len());

    // Load block by block so peak transient BF16 RAM stays bounded to 1 block (~800 MiB),
    // while quantizing the 7 matrices of each block in parallel across CPU cores!
    for blk in range {
        let p = format!("transformer_blocks.{blk}.");
        let n_q = format!("{p}attn.to_q.weight");
        let n_k = format!("{p}attn.to_k.weight");
        let n_v = format!("{p}attn.to_v.weight");
        let n_g = format!("{p}attn.to_gate_compress.weight");
        let n_o = format!("{p}attn.to_out.0.weight");
        let n_f1 = format!("{p}ff.net.0.proj.weight");
        let n_f2 = format!("{p}ff.net.2.weight");

        let (rq, rk, rv, rg, ro, rf1, rf2) = std::thread::scope(|s| {
            let hq = s.spawn(|| load_quantize_one_matrix(index, &n_q, inner, hidden, lora));
            let hk = s.spawn(|| load_quantize_one_matrix(index, &n_k, inner, hidden, lora));
            let hv = s.spawn(|| load_quantize_one_matrix(index, &n_v, inner, hidden, lora));
            let hg = s.spawn(|| load_quantize_one_matrix(index, &n_g, inner, hidden, lora));
            let ho = s.spawn(|| load_quantize_one_matrix(index, &n_o, hidden, inner, lora));
            let hf1 = s.spawn(|| load_quantize_one_matrix(index, &n_f1, ffn * 2, hidden, lora));
            let hf2 = s.spawn(|| load_quantize_one_matrix(index, &n_f2, hidden, ffn, lora));
            (
                hq.join().expect("q thread"),
                hk.join().expect("k thread"),
                hv.join().expect("v thread"),
                hg.join().expect("gate thread"),
                ho.join().expect("out thread"),
                hf1.join().expect("fc1 thread"),
                hf2.join().expect("fc2 thread"),
            )
        });

        let (w_q, sw_q) = rq?.upload(ctx)?;
        let (w_k, sw_k) = rk?.upload(ctx)?;
        let (w_v, sw_v) = rv?.upload(ctx)?;
        let (w_gate, sw_gate) = rg?.upload(ctx)?;
        let (w_out, sw_out) = ro?.upload(ctx)?;
        let (w_fc1, sw_fc1) = rf1?.upload(ctx)?;
        let (w_fc2, sw_fc2) = rf2?.upload(ctx)?;
        let norm_q = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            &format!("{p}attn.norm_q.weight"),
        )?)?;
        let norm_k = ctx.buffer_from_slice(&read_tensor_as_f32(
            index,
            &format!("{p}attn.norm_k.weight"),
        )?)?;

        blocks.push(NaxInt8DitBlock {
            w_q,
            sw_q,
            w_k,
            sw_k,
            w_v,
            sw_v,
            w_gate,
            sw_gate,
            w_out,
            sw_out,
            w_fc1,
            sw_fc1,
            w_fc2,
            sw_fc2,
            norm_q,
            norm_k,
        });
    }

    tracing::info!(
        blocks = blocks.len(),
        elapsed_secs = format!("{:.2}", t0.elapsed().as_secs_f64()),
        "loaded & Hadamard-256 INT8-quantized FastH3 DiT blocks"
    );
    Ok(blocks)
}

fn load_mps_fp16_blocks(
    ctx: &MetalContext,
    index: &SafetensorsIndex,
    cfg: &DitModelConfig,
    range: std::ops::Range<usize>,
    lora: Option<&FastH3Lora>,
) -> Result<Vec<MpsFp16DitBlock>, MetalError> {
    let hidden = cfg.hidden_size;
    let inner = cfg.inner_dim();
    let ffn = cfg.ffn_dim;
    let mut blocks = Vec::with_capacity(range.len());

    let load_f16 = |name: &str, out_d: usize, in_d: usize| -> Result<MetalBuffer, MetalError> {
        if let Some(l) = lora
            && l.has_target(name)
        {
            let mut w = read_tensor_as_f32(index, name)?;
            l.fuse_into_f32(name, &mut w, out_d, in_d);
            let f16s: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
            return ctx.buffer_from_slice(&f16s);
        }
        let f16s = read_tensor_as_f16(index, name)?;
        ctx.buffer_from_slice(&f16s)
    };

    for blk in range {
        let p = format!("transformer_blocks.{blk}.");
        blocks.push(MpsFp16DitBlock {
            w_q: load_f16(&format!("{p}attn.to_q.weight"), inner, hidden)?,
            w_k: load_f16(&format!("{p}attn.to_k.weight"), inner, hidden)?,
            w_v: load_f16(&format!("{p}attn.to_v.weight"), inner, hidden)?,
            w_gate: load_f16(&format!("{p}attn.to_gate_compress.weight"), inner, hidden)?,
            w_out: load_f16(&format!("{p}attn.to_out.0.weight"), hidden, inner)?,
            w_fc1: load_f16(&format!("{p}ff.net.0.proj.weight"), ffn * 2, hidden)?,
            w_fc2: load_f16(&format!("{p}ff.net.2.weight"), hidden, ffn)?,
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

/// Pure GPU Metal 4 NAX W8A8 + VSA block execution (ZERO CPU roundtrips inside the block!).
#[allow(clippy::too_many_arguments)]
fn run_nax_int8_dit_block(
    stream: &mut MetalCommandStream,
    w: &NaxInt8DitBlock,
    m: &BlockStepModGpu,
    hidden_buf: &MetalBuffer,
    rtype_buf: &MetalBuffer,
    rope_cos: &MetalBuffer,
    rope_sin: &MetalBuffer,
    act_i8: &MetalBuffer,
    act_scales: &MetalBuffer,
    q_raw: &MetalBuffer,
    k_raw: &MetalBuffer,
    v_buf: &MetalBuffer,
    gate_buf: &MetalBuffer,
    q_rot: &MetalBuffer,
    k_rot: &MetalBuffer,
    attn_out: &MetalBuffer,
    ff1_bf16: &MetalBuffer,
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
    let plain_epi = GemmEpilogue::default();

    // 1. Fused RMSNorm + folded AdaLN modulation + Hadamard-256 + per-row INT8 quant
    hadamard_rotate_quant_i8(
        stream,
        hidden_buf,
        HadamardInputDtype::F32,
        act_i8,
        act_scales,
        seq_len,
        hidden,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::RmsNormMod {
            mod_table: &m.attn_mod_folded,
            rtype: rtype_buf,
            mod_stride: 2 * hidden,
            eps: norm_eps,
        },
    )?;

    // 2. Q, K, V, and VSA coarse gate projections sharing `act_i8` -> FP16 directly!
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_q,
        &w.sw_q,
        q_raw,
        GemmOutputDtype::F16,
        seq_len,
        inner,
        hidden,
        &plain_epi,
    )?;
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_k,
        &w.sw_k,
        k_raw,
        GemmOutputDtype::F16,
        seq_len,
        inner,
        hidden,
        &plain_epi,
    )?;
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_v,
        &w.sw_v,
        v_buf,
        GemmOutputDtype::F16,
        seq_len,
        inner,
        hidden,
        &plain_epi,
    )?;
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_gate,
        &w.sw_gate,
        gate_buf,
        GemmOutputDtype::F16,
        seq_len,
        inner,
        hidden,
        &plain_epi,
    )?;

    // 3. Per-head QK-RMSNorm + 3D RoPE (`rot_dim = 96`) in FP16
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

    // 4. Full VSA sparse fine (tiled simdgroup_matrix FP16 MMA + FP32 acc) + coarse gated attention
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

    // 5. Hadamard-256 + INT8 quant directly from FP16 attention output -> O-proj + gated residual add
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
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_out,
        &w.sw_out,
        hidden_buf,
        GemmOutputDtype::F32,
        seq_len,
        hidden,
        inner,
        &GemmEpilogue {
            residual_add: true,
            gate: Some((rtype_buf, &m.attn_gate, hidden)),
            ..Default::default()
        },
    )?;

    // 6. MLP fused RMSNorm + folded AdaLN + Hadamard-256 + INT8 quant
    hadamard_rotate_quant_i8(
        stream,
        hidden_buf,
        HadamardInputDtype::F32,
        act_i8,
        act_scales,
        seq_len,
        hidden,
        DEFAULT_HADAMARD_SEED,
        HadamardQuantMode::RmsNormMod {
            mod_table: &m.mlp_mod_folded,
            rtype: rtype_buf,
            mod_stride: 2 * hidden,
            eps: norm_eps,
        },
    )?;

    // 7. FC1 -> BF16 [seq_len, 2 * ffn] -> fused SwiGLU + Hadamard-256 + INT8 quant -> FC2 + gated residual
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_fc1,
        &w.sw_fc1,
        ff1_bf16,
        GemmOutputDtype::Bf16,
        seq_len,
        ffn * 2,
        hidden,
        &plain_epi,
    )?;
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
    gemm_w8a8_nax(
        stream,
        act_i8,
        act_scales,
        &w.w_fc2,
        &w.sw_fc2,
        hidden_buf,
        GemmOutputDtype::F32,
        seq_len,
        hidden,
        ffn,
        &GemmEpilogue {
            residual_add: true,
            gate: Some((rtype_buf, &m.mlp_gate, hidden)),
            ..Default::default()
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mps_fp16_dit_block(
    stream: &mut MetalCommandStream,
    w: &MpsFp16DitBlock,
    m: &BlockStepModGpu,
    hidden_buf: &mut MetalBuffer,
    rtype_buf: &MetalBuffer,
    rope_cos: &MetalBuffer,
    rope_sin: &MetalBuffer,
    norm_f32: &MetalBuffer,
    act_f16: &mut MetalBuffer,
    q_raw: &MetalBuffer,
    k_raw: &MetalBuffer,
    v_buf: &MetalBuffer,
    gate_buf: &MetalBuffer,
    q_rot: &MetalBuffer,
    k_rot: &MetalBuffer,
    attn_out: &MetalBuffer,
    ff1_f32: &MetalBuffer,
    branch_f32: &MetalBuffer,
    mps_out_f16: &MetalBuffer,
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

    for (weight, dst) in [(&w.w_q, q_raw), (&w.w_k, k_raw), (&w.w_v, v_buf), (&w.w_gate, gate_buf)] {
        gemm_fp16_mps(stream, act_f16, weight, dst, seq_len, inner, hidden, None)?;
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

    gemm_fp16_mps(stream, attn_out, &w.w_out, mps_out_f16, seq_len, hidden, inner, None)?;
    cast_f16_to_f32(stream, mps_out_f16, branch_f32, seq_len * hidden)?;
    stream.sync()?;
    gated_residual_add_cpu(hidden_buf, branch_f32, rtype_buf, &m.attn_gate, seq_len, hidden)?;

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
    gemm_fp16_mps(stream, act_f16, &w.w_fc1, mps_out_f16, seq_len, ffn * 2, hidden, None)?;
    cast_f16_to_f32(stream, mps_out_f16, ff1_f32, seq_len * ffn * 2)?;
    // Reuse `q_raw`? No, ffn=14336 > inner=7168; write SwiGLU into first half of `ff1_f32`?
    // Safe: cast via `norm_f32`? No, `swiglu_f32` reads `[2*ffn]` into `ff1_f32` would alias!
    // Use `cast_f32_to_f16` after computing SwiGLU into a dedicated buffer or CPU-side on unified memory!
    stream.sync()?;
    {
        let src = ff1_f32.as_slice::<f32>()?;
        let dst = act_f16.as_mut_slice::<f16>()?;
        for r in 0..seq_len {
            let row = &src[r * 2 * ffn..(r + 1) * 2 * ffn];
            let out_row = &mut dst[r * ffn..(r + 1) * ffn];
            for c in 0..ffn {
                let g = row[ffn + c];
                out_row[c] = f16::from_f32(row[c] * (g / (1.0 + (-g).exp())));
            }
        }
    }
    gemm_fp16_mps(stream, act_f16, &w.w_fc2, mps_out_f16, seq_len, hidden, ffn, None)?;
    cast_f16_to_f32(stream, mps_out_f16, branch_f32, seq_len * hidden)?;
    stream.sync()?;
    gated_residual_add_cpu(hidden_buf, branch_f32, rtype_buf, &m.mlp_gate, seq_len, hidden)
}

#[allow(clippy::too_many_arguments)]
fn run_streamed_dit_block(
    ctx: &MetalContext,
    stream: &mut MetalCommandStream,
    use_nax_bf16: bool,
    layer: usize,
    guard: &rumlx_metal::StreamedBlockGuard,
    m: &BlockStepModGpu,
    lora: Option<&FastH3Lora>,
    hidden_buf: &mut MetalBuffer,
    rtype_buf: &MetalBuffer,
    rope_cos: &MetalBuffer,
    rope_sin: &MetalBuffer,
    norm_f32: &MetalBuffer,
    act_lowp: &mut MetalBuffer,
    q_raw: &MetalBuffer,
    k_raw: &MetalBuffer,
    v_buf: &MetalBuffer,
    gate_buf: &MetalBuffer,
    q_rot: &MetalBuffer,
    k_rot: &MetalBuffer,
    attn_out: &MetalBuffer,
    ff1_f32: &MetalBuffer,
    branch_f32: &MetalBuffer,
    mut mps_w_f16: Option<&mut MetalBuffer>,
    mps_out_f16: Option<&MetalBuffer>,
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
    let nq_name = format!("{p}attn.norm_q.weight");
    let nk_name = format!("{p}attn.norm_k.weight");
    let nq_view = guard
        .tensor(&nq_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing {nq_name}")))?;
    let nk_view = guard
        .tensor(&nk_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing {nk_name}")))?;
    let norm_q = ctx.buffer_from_slice(&bytes_to_f32(
        &guard.copy_tensor_bytes(&nq_name)?,
        nq_view.dtype,
        &nq_name,
    )?)?;
    let norm_k = ctx.buffer_from_slice(&bytes_to_f32(
        &guard.copy_tensor_bytes(&nk_name)?,
        nk_view.dtype,
        &nk_name,
    )?)?;

    // 1. Attention RMSNorm + modulation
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

    // 2. Q, K, V, Gate projections directly from streamed slot
    let q_name = format!("{p}attn.to_q.weight");
    let k_name = format!("{p}attn.to_k.weight");
    let v_name = format!("{p}attn.to_v.weight");
    let g_name = format!("{p}attn.to_gate_compress.weight");
    let o_name = format!("{p}attn.to_out.0.weight");
    let f1_name = format!("{p}ff.net.0.proj.weight");
    let f2_name = format!("{p}ff.net.2.weight");

    guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
        let vmap = view_map(views);
        for (name, dst) in [(&q_name, q_raw), (&k_name, k_raw), (&v_name, v_buf), (&g_name, gate_buf)] {
            streamed_dit_linear(
                ctx,
                stream,
                use_nax_bf16,
                act_lowp,
                norm_f32,
                slot_buf,
                &vmap,
                name,
                dst,
                true,
                seq_len,
                inner,
                hidden,
                None,
                lora,
                mps_w_f16.as_deref_mut(),
                mps_out_f16,
            )?;
        }
        Ok(())
    })?;

    // 3. QK-Norm + 3D RoPE + VSA Attention (FP16 tiled simdgroup_matrix MMA + FP32 acc)
    rope_f16(
        stream,
        q_raw,
        Some(&norm_q),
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
        Some(&norm_k),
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

    // 4. Attention output proj + gated residual
    if use_nax_bf16 {
        cast_f16_to_bf16(stream, attn_out, act_lowp, seq_len * inner)?;
        if lora.is_some_and(|l| l.has_target(&o_name)) {
            cast_f16_to_f32(stream, attn_out, ff1_f32, seq_len * inner)?;
        }
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                ctx,
                stream,
                true,
                act_lowp,
                ff1_f32,
                slot_buf,
                &vmap,
                &o_name,
                hidden_buf,
                false,
                seq_len,
                hidden,
                inner,
                Some((rtype_buf, &m.attn_gate, hidden)),
                lora,
                None,
                None,
            )
        })?;
    } else {
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                ctx,
                stream,
                false,
                attn_out,
                ff1_f32,
                slot_buf,
                &vmap,
                &o_name,
                branch_f32,
                false,
                seq_len,
                hidden,
                inner,
                None,
                lora,
                mps_w_f16.as_deref_mut(),
                mps_out_f16,
            )
        })?;
        stream.sync()?;
        gated_residual_add_cpu(hidden_buf, branch_f32, rtype_buf, &m.attn_gate, seq_len, hidden)?;
    }

    // 5. MLP RMSNorm + modulation -> fc1 -> SwiGLU -> fc2 + gated residual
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

    guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
        let vmap = view_map(views);
        streamed_dit_linear(
            ctx,
            stream,
            use_nax_bf16,
            act_lowp,
            norm_f32,
            slot_buf,
            &vmap,
            &f1_name,
            ff1_f32,
            false,
            seq_len,
            ffn * 2,
            hidden,
            None,
            lora,
            mps_w_f16.as_deref_mut(),
            mps_out_f16,
        )
    })?;
    stream.sync()?;

    // SwiGLU `[val | gate]` -> `act_lowp`
    {
        let src = ff1_f32.as_slice::<f32>()?;
        if use_nax_bf16 {
            let dst = act_lowp.as_mut_slice::<bf16>()?;
            for r in 0..seq_len {
                let row = &src[r * 2 * ffn..(r + 1) * 2 * ffn];
                let out_row = &mut dst[r * ffn..(r + 1) * ffn];
                for c in 0..ffn {
                    let g = row[ffn + c];
                    out_row[c] = bf16::from_f32(row[c] * (g / (1.0 + (-g).exp())));
                }
            }
        } else {
            let dst = act_lowp.as_mut_slice::<f16>()?;
            for r in 0..seq_len {
                let row = &src[r * 2 * ffn..(r + 1) * 2 * ffn];
                let out_row = &mut dst[r * ffn..(r + 1) * ffn];
                for c in 0..ffn {
                    let g = row[ffn + c];
                    out_row[c] = f16::from_f32(row[c] * (g / (1.0 + (-g).exp())));
                }
            }
        }
    }

    if use_nax_bf16 {
        // If dynamic LoRA targets ff.net.2, provide post-SwiGLU f32 activations in `ff1_f32`.
        if lora.is_some_and(|l| l.has_target(&f2_name)) {
            cast_bf16_to_f32(stream, act_lowp, ff1_f32, seq_len * ffn)?;
        }
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                ctx,
                stream,
                true,
                act_lowp,
                ff1_f32,
                slot_buf,
                &vmap,
                &f2_name,
                hidden_buf,
                false,
                seq_len,
                hidden,
                ffn,
                Some((rtype_buf, &m.mlp_gate, hidden)),
                lora,
                None,
                None,
            )
        })?;
        stream.sync()
    } else {
        guard.with_slot(|slot_buf, views, _| -> Result<(), MetalError> {
            let vmap = view_map(views);
            streamed_dit_linear(
                ctx,
                stream,
                false,
                act_lowp,
                ff1_f32,
                slot_buf,
                &vmap,
                &f2_name,
                branch_f32,
                false,
                seq_len,
                hidden,
                ffn,
                None,
                lora,
                mps_w_f16,
                mps_out_f16,
            )
        })?;
        stream.sync()?;
        gated_residual_add_cpu(hidden_buf, branch_f32, rtype_buf, &m.mlp_gate, seq_len, hidden)
    }
}

#[allow(clippy::too_many_arguments)]
fn streamed_dit_linear(
    ctx: &MetalContext,
    stream: &mut MetalCommandStream,
    use_nax_bf16: bool,
    a_lowp: &MetalBuffer,
    a_f32_for_lora: &MetalBuffer,
    slot_buf: &MetalBuffer,
    vmap: &HashMap<&str, &rumlx_metal::StreamedTensorView>,
    weight_name: &str,
    out_buf: &MetalBuffer,
    out_is_f16: bool,
    m: usize,
    n: usize,
    k: usize,
    gate_epilogue: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    lora: Option<&FastH3Lora>,
    mps_w_f16: Option<&mut MetalBuffer>,
    mps_out_f16: Option<&MetalBuffer>,
) -> Result<(), MetalError> {
    let view = vmap
        .get(weight_name)
        .ok_or_else(|| MetalError::Streaming(format!("missing streamed tensor '{weight_name}'")))?;

    if use_nax_bf16 {
        // Optional dynamic LoRA via NAX epilogue when present for this tensor.
        let lora_pair = if let Some(l) = lora
            && let Some(patches) = l.entries.get(weight_name)
            && let Some(p) = patches.first()
            && p.in_dim == k
            && p.out_dim == n
        {
            let a_gpu = ctx.buffer_from_slice(&p.lora_a)?;
            let b_gpu = ctx.buffer_from_slice(&p.lora_b)?;
            let t_gpu = ctx.alloc_shared(m * p.rank * 4)?;
            gemm_f32_mps(stream, a_f32_for_lora, &a_gpu, &t_gpu, m, p.rank, k, None)?;
            Some((t_gpu, b_gpu, p.rank, p.scale))
        } else {
            None
        };

        let epi = GemmEpilogue {
            residual_add: gate_epilogue.is_some(),
            gate: gate_epilogue,
            lora: lora_pair
                .as_ref()
                .map(|(t, b, r, sc)| (t, b, *r, *sc)),
            ..Default::default()
        };
        let out_dtype = if out_is_f16 {
            GemmOutputDtype::F16
        } else {
            GemmOutputDtype::F32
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
        let w_scratch = mps_w_f16.expect("mps_w_f16");
        let raw = &slot_buf.as_bytes()?[view.byte_offset..view.byte_offset + view.byte_len];
        let f16s: Vec<f16> = if let Some(l) = lora
            && l.has_target(weight_name)
        {
            let mut w_f32 = bytes_to_f32(raw, view.dtype, weight_name)?;
            l.fuse_into_f32(weight_name, &mut w_f32, n, k);
            w_f32.iter().map(|&v| f16::from_f32(v)).collect()
        } else {
            bytes_to_f16(raw, view.dtype, weight_name)?
        };
        // Wait for any prior GPU GEMM referencing `w_scratch` before CPU overwrites it (Astra-Sys #6).
        stream.sync()?;
        w_scratch.copy_from_slice(&f16s)?;
        if out_is_f16 {
            gemm_fp16_mps(stream, a_lowp, w_scratch, out_buf, m, n, k, None)?;
        } else {
            let out_scratch = mps_out_f16.expect("mps_out_f16");
            gemm_fp16_mps(stream, a_lowp, w_scratch, out_scratch, m, n, k, None)?;
            cast_f16_to_f32(stream, out_scratch, out_buf, m * n)?;
        }
        stream.commit()
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_from_index(
    ctx: &MetalContext,
    stream: &mut MetalCommandStream,
    use_nax: bool,
    index: &SafetensorsIndex,
    weight_name: &str,
    a_f32: &MetalBuffer,
    a_lowp: &MetalBuffer,
    out_buf: &MetalBuffer,
    out_is_f16: bool,
    m: usize,
    n: usize,
    k: usize,
    residual_add: bool,
) -> Result<(), MetalError> {
    if use_nax {
        cast_f32_to_bf16(stream, a_f32, a_lowp, m * k)?;
        let w_bf16 = ctx.buffer_from_slice(&read_tensor_as_bf16(index, weight_name)?)?;
        let out_dtype = if out_is_f16 {
            GemmOutputDtype::F16
        } else {
            GemmOutputDtype::F32
        };
        gemm_bf16_nax_typed(
            stream,
            a_lowp,
            &w_bf16,
            out_buf,
            out_dtype,
            m,
            n,
            k,
            &GemmEpilogue {
                residual_add,
                ..Default::default()
            },
        )?;
        stream.sync()?;
    } else {
        cast_f32_to_f16(stream, a_f32, a_lowp, m * k)?;
        let w_f16 = ctx.buffer_from_slice(&read_tensor_as_f16(index, weight_name)?)?;
        if out_is_f16 {
            gemm_fp16_mps(stream, a_lowp, &w_f16, out_buf, m, n, k, None)?;
        } else {
            let out_f16 = ctx.alloc_shared(m * n * 2)?;
            gemm_fp16_mps(stream, a_lowp, &w_f16, &out_f16, m, n, k, None)?;
            cast_f16_to_f32(stream, &out_f16, out_buf, m * n)?;
        }
        stream.sync()?;
    }
    Ok(())
}

fn add_f32_buffers(dst: &mut MetalBuffer, src: &MetalBuffer) -> Result<(), MetalError> {
    let s = src.as_slice::<f32>()?;
    let d = dst.as_mut_slice::<f32>()?;
    for (x, &y) in d.iter_mut().zip(s.iter()) {
        *x += y;
    }
    Ok(())
}

fn gated_residual_add_cpu(
    hidden: &mut MetalBuffer,
    branch: &MetalBuffer,
    rtype: &MetalBuffer,
    gate_table: &MetalBuffer,
    seq_len: usize,
    hidden_dim: usize,
) -> Result<(), MetalError> {
    let b = branch.as_slice::<f32>()?;
    let rt = rtype.as_bytes()?;
    let g = gate_table.as_slice::<f32>()?;
    let h = hidden.as_mut_slice::<f32>()?;
    for row in 0..seq_len {
        let g_row = &g[(rt[row] as usize) * hidden_dim..(rt[row] as usize + 1) * hidden_dim];
        let off = row * hidden_dim;
        for c in 0..hidden_dim {
            h[off + c] += b[off + c] * g_row[c];
        }
    }
    Ok(())
}
