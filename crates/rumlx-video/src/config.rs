use std::fs;
use std::path::Path;

use rumlx_core::{
    CoreError, GIB, GraphEdge, GraphNode, HardwareProfile, MIB, MemoryBudget, ModelEntry,
    ModelFactory, ModelGraphSpec, ModelKind,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// FastH3 default distilled DMD denoising timesteps (4 transformer forwards).
pub const FASTH3_DMD_STEPS: [u32; 4] = [999, 749, 500, 250];
pub const FASTH3_VIDEO_SHIFT: f32 = 12.0;
pub const FASTH3_AUDIO_SHIFT: f32 = 3.0;
pub const FASTH3_VSA_TILE_SIZE: usize = 64;
/// Hardware threadgroup score-cache ceiling enforced by VSA attention kernels.
pub const FASTH3_MAX_VSA_TILES: usize = 4096;
pub const FASTH3_DEFAULT_VSA_SPARSITY: f64 = 0.9;
pub const FASTH3_TEXT_ENC_LAYERS: usize = 50;
pub const FASTH3_REFINER_LAYERS: usize = 2;
pub const FASTH3_DIT_LAYERS: usize = 50;
pub const FASTH3_VAE_SPATIAL_RATIO: usize = 16;
pub const FASTH3_CANVAS_MULTIPLE: u32 = 32;
pub const FASTH3_DEFAULT_FPS: u32 = 24;
pub const FASTH3_AUDIO_SAMPLE_RATE: u32 = 32_000;
pub const FASTH3_AUDIO_HOP_LENGTH: usize = 800;
pub const FASTH3_AUDIO_LATENT_FPS: f64 = 40.0;

/// Decoupled compute precision for the 50-layer MiniMax-H3 DiT core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DitComputePrecision {
    /// M5/M6 Metal 4 NAX W8A8 dynamic row-wise INT8 + Hadamard-256 (~19.75 GiB core DiT).
    Metal4NaxInt8,
    /// M5/M6 Metal 4 NAX hybrid INT8 Attention + group-128 INT4 MLP (`gemm_w4a8_nax_typed`, ~14.7 GiB core DiT).
    Metal4NaxInt4Mlp,
    /// M5/M6 Metal 4 NAX full group-128 W4A8 (`gemm_w4a8_nax_typed`, ~10.8 GiB core DiT).
    Metal4NaxW4A8,
    /// M1–M4 MPS FP16/BF16 fallback (~41.05 GiB core DiT).
    MpsFp16,
}

impl DitComputePrecision {
    /// Returns `true` for any Metal 4 NAX quantized DiT precision (`INT8`, `INT4-MLP`, or `W4A8`).
    pub fn is_nax_quantized(self) -> bool {
        matches!(
            self,
            Self::Metal4NaxInt8 | Self::Metal4NaxInt4Mlp | Self::Metal4NaxW4A8
        )
    }

    /// Parses an optional user override string (`"int8"`, `"int4_mlp"`, `"w4a8"`, `"fp16"`).
    pub fn parse_override(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "int8" | "w8a8" | "metal4_nax_int8" => Some(Self::Metal4NaxInt8),
            "int4_mlp" | "hybrid_int4" | "w4a8_mlp" | "metal4_nax_int4_mlp" => {
                Some(Self::Metal4NaxInt4Mlp)
            }
            "int4" | "w4a8" | "metal4_nax_w4a8" => Some(Self::Metal4NaxW4A8),
            "fp16" | "mps" | "mps_fp16" => Some(Self::MpsFp16),
            _ => None,
        }
    }
}

/// Decoupled memory residency policy for the 50-layer MiniMax-H3 DiT core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DitResidencyPolicy {
    /// All 50 DiT blocks remain resident in unified memory.
    Resident,
    /// Sequential staging: streamed TextEnc -> free -> full DiT -> free -> VAE.
    Staged,
    /// Adaptive hybrid: `resident_blocks` resident in unified memory + SSD double-buffered
    /// streaming for the remaining `50 - resident_blocks` blocks.
    AdaptiveBlockStream { resident_blocks: usize },
    /// Two-block double-buffered SSD streaming for 16–24 GiB unified memory Macs.
    TwoBlockStream,
}

/// TextEncoder (Qwen3-VL-32B, first 50/64 layers, 45.4–49.5 GiB BF16) residency policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextEncoderPolicy {
    /// Single-layer double-buffered SSD streaming + prompt embedding LRU cache.
    /// Mandatory on `<96 GiB` and default even on `128 GiB` to hold peak RAM at ~35–40 GiB.
    StreamedSingleLayer,
    /// Full resident TextEncoder (only allowed on `>=96 GiB` if explicitly requested).
    Resident,
}

/// Video VAE precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoVaePrecision {
    /// BF16 fast path (~4.8 GiB resident or staged).
    Bf16,
    /// Low-memory FP16 non-resident/tiled path (saves ~3 GiB working set on 16–24 GiB Macs).
    Fp16,
}

/// Resolved hardware-aware execution plan decoupling compute precision from residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoExecutionPlan {
    pub text_encoder: TextEncoderPolicy,
    pub dit_precision: DitComputePrecision,
    pub dit_residency: DitResidencyPolicy,
    pub vae_precision: VideoVaePrecision,
    pub vae_resident: bool,
    pub default_width: u32,
    pub default_height: u32,
    pub default_num_frames: u32,
}

/// Transformer hyperparameters parsed from `transformer/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DitModelConfig {
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    pub ffn_dim: usize,
    pub in_channels: usize,
    pub audio_in_channels: usize,
    pub patch_size: [usize; 3],
    pub text_dim: usize,
    pub freq_dim: usize,
    pub time_embed_hidden_dim: usize,
    pub time_embed_dim: usize,
    pub rope_freq_dim: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
}

impl Default for DitModelConfig {
    fn default() -> Self {
        Self {
            num_attention_heads: 56,
            attention_head_dim: 128,
            hidden_size: 5376,
            num_layers: 50,
            num_refiner_layers: 2,
            ffn_dim: 14336,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: 16,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }
}

impl DitModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self, CoreError> {
        let path = model_dir.join("transformer/config.json");
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn video_patch_dim(&self) -> usize {
        self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    pub fn rope_half(&self) -> usize {
        self.rope_freq_dim * 3
    }

    pub fn rope_rot_dim(&self) -> usize {
        self.rope_half() * 2
    }
}

/// FastH3 inference contract parsed from `fastvideo_inference.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FastH3InferenceConfig {
    #[serde(default = "default_task")]
    pub task: String,
    #[serde(default = "default_dmd_steps")]
    pub dmd_denoising_steps: Vec<u32>,
    #[serde(default = "default_vsa_tile_size")]
    pub vsa_tile_size: usize,
    #[serde(default = "default_vsa_sparsity")]
    pub vsa_sparsity: f64,
    #[serde(default = "default_guidance")]
    pub guidance_scale: f32,
}

fn default_task() -> String {
    "t2av".to_string()
}

fn default_dmd_steps() -> Vec<u32> {
    FASTH3_DMD_STEPS.to_vec()
}

fn default_vsa_tile_size() -> usize {
    FASTH3_VSA_TILE_SIZE
}

fn default_vsa_sparsity() -> f64 {
    FASTH3_DEFAULT_VSA_SPARSITY
}

fn default_guidance() -> f32 {
    1.0
}

impl Default for FastH3InferenceConfig {
    fn default() -> Self {
        Self {
            task: default_task(),
            dmd_denoising_steps: default_dmd_steps(),
            vsa_tile_size: default_vsa_tile_size(),
            vsa_sparsity: default_vsa_sparsity(),
            guidance_scale: default_guidance(),
        }
    }
}

impl FastH3InferenceConfig {
    pub fn load(model_dir: &Path) -> Result<Self, CoreError> {
        let path = model_dir.join("fastvideo_inference.json");
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        Ok(cfg)
    }
}

/// Effective runtime parameters for a `rumlx-video` worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoEffectiveParams {
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub steps: usize,
    pub fps: u32,
    pub vsa_tile_size: usize,
    pub vsa_sparsity: f64,
    pub stream_text_encoder: bool,
    pub lora_path: Option<String>,
    pub lora_scale: f32,
    pub prompt_cache_size: usize,
}

impl VideoEffectiveParams {
    pub fn from_json(params: &Value, hw: &HardwareProfile) -> Self {
        let low_ram = hw.total_ram_bytes < 28 * GIB;
        let default_w = if low_ram { 640 } else { 768 };
        let default_h = if low_ram { 384 } else { 448 };
        let default_f = if low_ram { 33 } else { 49 };

        let width = params
            .get("width")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(default_w);
        let height = params
            .get("height")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(default_h);
        let num_frames = params
            .get("num_frames")
            .or_else(|| params.get("frames"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(default_f);
        let steps = params
            .get("steps")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).max(1))
            .unwrap_or(4);
        let fps = params
            .get("fps")
            .and_then(Value::as_u64)
            .map(|v| (v as u32).max(1))
            .unwrap_or(FASTH3_DEFAULT_FPS);
        let vsa_tile_size = params
            .get("vsa_tile_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(FASTH3_VSA_TILE_SIZE);
        let vsa_sparsity = params
            .get("vsa_sparsity")
            .and_then(Value::as_f64)
            .unwrap_or(FASTH3_DEFAULT_VSA_SPARSITY)
            .clamp(0.0, 0.99);
        let stream_text_encoder = params
            .get("stream_text_encoder")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let lora_path = params
            .get("lora_path")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string);
        let lora_scale = params
            .get("lora_scale")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(1.0);
        let prompt_cache_size = params
            .get("prompt_cache_size")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).clamp(1, 128))
            .unwrap_or(16);

        Self {
            width,
            height,
            num_frames,
            steps,
            fps,
            vsa_tile_size,
            vsa_sparsity,
            stream_text_encoder,
            lora_path,
            lora_scale,
            prompt_cache_size,
        }
    }
}

/// Aligns a requested frame count up to the MiniMax-H3 Video VAE temporal grid `5 + 17 * k`.
pub fn align_frame_count(requested: u32) -> u32 {
    let min_frames = 22u32; // at least 1 full 7-latent-frame chunk for decoder_decode_chunk
    let v = requested.max(min_frames);
    let rem = (v - 5) % 17;
    if rem == 0 { v } else { v + (17 - rem) }
}

/// Converts an aligned pixel frame count (`5 + 17 * k`) to latent video frame count (`5 * k + 2`).
pub fn video_latent_frames(aligned_frames: u32) -> usize {
    if aligned_frames <= 5 {
        return 2;
    }
    (((aligned_frames - 5) / 17) * 5 + 2) as usize
}

/// Computes the corresponding audio latent frame count at 40 Hz (`32 kHz / 800 hop`) for a
/// specific target video frame count and output `fps` (P2-2: eliminates non-24fps A/V drift and
/// avoids decoding ~14% excess padding frames when `aligned_frames > target_frames`).
pub fn audio_latent_frames_for_fps(target_frames: u32, fps: u32) -> usize {
    let fps_f = fps.max(1) as f64;
    ((target_frames.max(1) as f64) * FASTH3_AUDIO_LATENT_FPS / fps_f)
        .ceil()
        .max(1.0) as usize
}

/// Computes the corresponding audio latent frame count at 40 Hz (`32 kHz / 800 hop`) assuming
/// the default 24 fps timeline (backward-compatible helper; prefer [`audio_latent_frames_for_fps`]).
pub fn audio_latent_frames(aligned_frames: u32) -> usize {
    ((aligned_frames as f64) * FASTH3_AUDIO_LATENT_FPS / (FASTH3_DEFAULT_FPS as f64))
        .round()
        .max(1.0) as usize
}

/// Aligns spatial width/height to a valid multiple of 32 (`>= 64`).
pub fn align_spatial_dim(dim: u32) -> u32 {
    let rounded = ((dim + FASTH3_CANVAS_MULTIPLE / 2) / FASTH3_CANVAS_MULTIPLE)
        * FASTH3_CANVAS_MULTIPLE;
    rounded.max(64)
}

/// Exact per-block INT8 Hadamard-256 DiT weight + scale footprint (~404.54 MiB/block,
/// 50 blocks = ~19.75 GiB).
const DIT_INT8_BLOCK_BYTES: u64 = 424_195_840;
/// Exact 50-block INT8 DiT core weights (`~19.75 GiB`).
const DIT_50_INT8_WEIGHTS_BYTES: u64 = DIT_INT8_BLOCK_BYTES * (FASTH3_DIT_LAYERS as u64);
/// Exact per-block hybrid INT8-Attn + group-128 INT4-MLP footprint (~301.0 MiB/block,
/// 50 blocks = ~14.70 GiB, P1-1).
const DIT_INT4_MLP_BLOCK_BYTES: u64 = 315_642_880;
const DIT_50_INT4_MLP_WEIGHTS_BYTES: u64 = DIT_INT4_MLP_BLOCK_BYTES * (FASTH3_DIT_LAYERS as u64);
/// Exact per-block full group-128 W4A8 footprint (~213.6 MiB/block, 50 blocks = ~10.43 GiB, P1-1).
const DIT_W4A8_BLOCK_BYTES: u64 = 223_985_664;
const DIT_50_W4A8_WEIGHTS_BYTES: u64 = DIT_W4A8_BLOCK_BYTES * (FASTH3_DIT_LAYERS as u64);
/// Exact per-block BF16/FP16 DiT core weight footprint (~808.8 MiB/block, 50 blocks = ~39.5 GiB).
const DIT_FP16_BLOCK_BYTES: u64 = 821 * MIB;
/// Precomputed folded AdaLN modulation table footprint per denoising step across all 50 blocks
/// (`50 * 645_120 B ≈ 30.8 MiB/step`, conservatively rounded up to `33 MiB/step`).
const MODULATION_BYTES_PER_STEP: u64 = 33 * MIB;
/// Small persistent DiT I/O projections + final-norm modulation overhead.
const DIT_IO_AND_FINAL_MOD_BYTES: u64 = 16 * MIB;

/// Simultaneously live GPU activation & host staging footprint derived from aligned geometry
/// and effective output frame rate (`fps`).
#[derive(Debug, Clone, Copy)]
struct RequestLiveFootprint {
    aligned_width: u64,
    aligned_height: u64,
    aligned_frames: u64,
    num_tiles: u64,
    mod_io_bytes: u64,
    nax_int8_act_wired_bytes: u64,
    hybrid_act_wired_bytes: u64,
    audio_vae_wired_bytes: u64,
    audio_vae_host_bytes: u64,
    host_frame_staging_bytes: u64,
    scale_std: f64,
    scale_low: f64,
}

fn compute_request_live_footprint(
    width: u32,
    height: u32,
    num_frames: u32,
    steps: usize,
    fps: u32,
) -> RequestLiveFootprint {
    let aligned_width = align_spatial_dim(width) as u64;
    let aligned_height = align_spatial_dim(height) as u64;
    let target_frames = num_frames.max(5);
    let aligned_frames = align_frame_count(target_frames) as u64;
    let steps_u64 = steps.max(1) as u64;
    let fps = fps.max(1);

    let latent_t = video_latent_frames(aligned_frames as u32) as u64;
    let latent_h = aligned_height / (FASTH3_VAE_SPATIAL_RATIO as u64);
    let latent_w = aligned_width / (FASTH3_VAE_SPATIAL_RATIO as u64);
    let patch_h = (latent_h / 2).max(1);
    let patch_w = (latent_w / 2).max(1);
    let video_rows = latent_t.saturating_mul(patch_h).saturating_mul(patch_w);
    // Exact target-duration 40 Hz audio latent frames matching `pipeline.rs` (`audio_latent_frames_for_fps`).
    let audio_t = audio_latent_frames_for_fps(target_frames, fps) as u64;
    let audio_rows = audio_t.saturating_mul(2);
    // Conservative 64 prompt tokens on top of audio + video rows.
    let prompt_tokens = 64u64;
    let seq_len = prompt_tokens
        .saturating_add(audio_rows)
        .saturating_add(video_rows);

    // Exact segmented VSA tile count matching `VsaTilePlan::for_grid(&[text, audio], latent_t, patch_h, patch_w)`.
    let text_tiles = prompt_tokens.div_ceil(FASTH3_VSA_TILE_SIZE as u64);
    let audio_tiles = audio_rows.div_ceil(FASTH3_VSA_TILE_SIZE as u64);
    let video_tiles = latent_t
        .div_ceil(4)
        .saturating_mul(patch_h.div_ceil(4))
        .saturating_mul(patch_w.div_ceil(4));
    let num_tiles = text_tiles
        .saturating_add(audio_tiles)
        .saturating_add(video_tiles);

    let mod_io_bytes = steps_u64
        .saturating_mul(MODULATION_BYTES_PER_STEP)
        .saturating_add(DIT_IO_AND_FINAL_MOD_BYTES);

    // VSA scratch: pooled_qkv (3 * T * H * D * 4) + coarse_out (T * H * D * 4) + selected_tiles (H * T * (T+1) * 4)
    let vsa_scratch_bytes = num_tiles
        .saturating_mul(4 * 56 * 128 * 4)
        .saturating_add(
            56u64
                .saturating_mul(num_tiles)
                .saturating_mul(num_tiles.saturating_add(1))
                .saturating_mul(4),
        );

    // Simultaneously live DiT GPU buffers during `denoise_t2av`:
    //   hidden_buf (5376*4) + 7x FP16 attn buffers (7*7168*2) + RoPE/IO staging (16 KiB)
    //   + NAX INT8 scratch (act_i8 14336 + ff1_bf16 28672*2) ≈ 209,920 B/token
    //   + Metal command-queue / MPS / driver working set overhead (~640 MiB).
    let nax_int8_act_wired_bytes = seq_len
        .saturating_mul(209_920)
        .saturating_add(vsa_scratch_bytes)
        .saturating_add(640 * MIB);

    // Hybrid / streamed DiT additionally holds norm_f32, act_lowp, ff1_f32, branch_f32 (~355 KiB/tok) + 512 MiB overhead.
    let hybrid_act_wired_bytes = seq_len
        .saturating_mul(363_520)
        .saturating_add(vsa_scratch_bytes)
        .saturating_add(512 * MIB);

    // Full-GPU Audio VAE peak scratch matching `audio_vae.rs:294-308, 492`:
    //   6 * max_act_bytes (6 * 2 * audio_t * 6400 * 4 = 307,200 * audio_t)
    //   + col_buf (2 * audio_t * 6400 * 11 * 4 = 563,200 * audio_t)
    //   + planar_buf (2 * audio_t * 800 * 4 = 6,400 * audio_t)
    //   + latent_buf (2 * audio_t * 32 * 4 = 256 * audio_t).
    let audio_vae_wired_bytes = audio_t.saturating_mul(307_200 + 563_200 + 6_400 + 256);
    // Host AudioVAE input + interleaved stereo PCM staging.
    let audio_vae_host_bytes = audio_t.saturating_mul(6_400 + 256);

    // Host Video VAE frame accumulation (`final_rgb_f32` + `temporal_overlap` + `rgb24`).
    let frame_rgb_elems = aligned_width.saturating_mul(aligned_height).saturating_mul(3);
    let host_frame_staging_bytes = aligned_frames
        .saturating_add(5)
        .saturating_mul(frame_rgb_elems)
        .saturating_mul(4)
        .saturating_add((target_frames as u64).saturating_mul(frame_rgb_elems));

    // Reference volumes aligned to the same temporal/spatial grid so defaults give scale == 1.0:
    //   std: 768x448x49 -> aligned 768x448x56
    //   low: 640x384x33 -> aligned 640x384x39
    let aligned_vol = aligned_width
        .saturating_mul(aligned_height)
        .saturating_mul(aligned_frames) as f64;
    let std_vol = (768u64 * 448 * 56) as f64;
    let low_vol = (640u64 * 384 * 39) as f64;

    RequestLiveFootprint {
        aligned_width,
        aligned_height,
        aligned_frames,
        num_tiles,
        mod_io_bytes,
        nax_int8_act_wired_bytes,
        hybrid_act_wired_bytes,
        audio_vae_wired_bytes,
        audio_vae_host_bytes,
        host_frame_staging_bytes,
        scale_std: (aligned_vol / std_vol).max(0.25),
        scale_low: (aligned_vol / low_vol).max(0.25),
    }
}

/// Video modality factory implementing [`rumlx_core::ModelFactory`].
///
/// Decouples compute precision (`Metal4NaxInt8` ~19.75 GiB DiT vs `MpsFp16` ~41.05 GiB DiT)
/// from memory residency (`Resident`, `Staged`, `AdaptiveBlockStream`, `TwoBlockStream`),
/// and always streams the 50-layer Qwen3-VL-32B TextEncoder layer-by-layer on `<96 GiB`
/// (and by default on `128 GiB`) with a prompt embedding LRU cache.
#[derive(Debug, Default, Clone, Copy)]
pub struct VideoFactory;

impl VideoFactory {
    pub fn new() -> Self {
        Self
    }

    /// Selects the exact decoupled compute precision and residency tier for `hw` and `params`.
    pub fn select_execution_plan(hw: &HardwareProfile, params: &Value) -> VideoExecutionPlan {
        let total_ram = hw.total_ram_bytes;
        let wired_cap = rumlx_core::metal_wired_cap_bytes(hw.metal_wired_limit_bytes);
        let eff = VideoEffectiveParams::from_json(params, hw);
        let requested_stream_text = eff.stream_text_encoder;

        // TextEncoder: ALWAYS streamed on <96 GiB; streamed by default on >=96 GiB too
        // (only resident if >=96 GiB AND explicitly disabled via `stream_text_encoder: false`).
        let text_encoder = if total_ram >= 96 * GIB && !requested_stream_text {
            TextEncoderPolicy::Resident
        } else {
            TextEncoderPolicy::StreamedSingleLayer
        };

        let requested_precision = params
            .get("dit_precision")
            .and_then(Value::as_str)
            .and_then(DitComputePrecision::parse_override);

        let dit_precision = match (hw.has_metal4_nax, requested_precision) {
            (true, Some(p)) => p,
            // 24 GiB M5/M6 NAX tier (22..28 GiB): automatically select hybrid INT8-Attn + INT4-MLP
            // (~14.7 GiB) when no explicit precision override is set so full/high-residency NAX works!
            (true, None) if (22 * GIB..28 * GIB).contains(&total_ram) => {
                DitComputePrecision::Metal4NaxInt4Mlp
            }
            (true, None) => DitComputePrecision::Metal4NaxInt8,
            (false, _) => DitComputePrecision::MpsFp16,
        };

        // Residency & VAE precision strictly decoupled from compute precision.
        if total_ram < 22 * GIB || (!hw.has_metal4_nax && total_ram < 28 * GIB) {
            // 16 GiB any chip (or 24 GiB M1–M4 without NAX): TwoBlockStream DiT + low-memory FP16 VAE.
            return VideoExecutionPlan {
                text_encoder,
                dit_precision,
                dit_residency: DitResidencyPolicy::TwoBlockStream,
                vae_precision: VideoVaePrecision::Fp16,
                vae_resident: false,
                default_width: 640,
                default_height: 384,
                default_num_frames: 33,
            };
        }

        if hw.has_metal4_nax && dit_precision.is_nax_quantized() {
            let (block_bytes, all_50_bytes) = match dit_precision {
                DitComputePrecision::Metal4NaxInt4Mlp => {
                    (DIT_INT4_MLP_BLOCK_BYTES, DIT_50_INT4_MLP_WEIGHTS_BYTES)
                }
                DitComputePrecision::Metal4NaxW4A8 => {
                    (DIT_W4A8_BLOCK_BYTES, DIT_50_W4A8_WEIGHTS_BYTES)
                }
                _ => (DIT_INT8_BLOCK_BYTES, DIT_50_INT8_WEIGHTS_BYTES),
            };

            if total_ram >= 48 * GIB && wired_cap >= 34 * GIB {
                // 48+ GiB M5/M6 NAX (e.g. 128 GiB M5 Max): Resident quantized DiT + hot BF16 VideoVAE
                // + resident Token Refiner + pre-folded AudioVAE (~38 GiB hard RAM cap).
                VideoExecutionPlan {
                    text_encoder,
                    dit_precision,
                    dit_residency: DitResidencyPolicy::Resident,
                    vae_precision: VideoVaePrecision::Bf16,
                    vae_resident: true,
                    default_width: 768,
                    default_height: 448,
                    default_num_frames: 49,
                }
            } else {
                // 24–48 GiB M5/M6 NAX (e.g. 24 GiB M5, 32 GiB / 36 GiB M5 Pro):
                // Honestly evaluate whether full 50-block Staged DiT (weights + modulation + live
                // GPU activation buffers) fits within `wired_cap` (0.90 * limit) and `total_ram - margin`.
                let live = compute_request_live_footprint(
                    eff.width.max(64),
                    eff.height.max(64),
                    eff.num_frames.max(5),
                    eff.steps,
                    eff.fps,
                );
                let peak_nax_act = live
                    .nax_int8_act_wired_bytes
                    .max(live.audio_vae_wired_bytes);
                let peak_hybrid_act = live
                    .hybrid_act_wired_bytes
                    .max(live.audio_vae_wired_bytes);
                let staged_wired = all_50_bytes
                    .saturating_add(live.mod_io_bytes)
                    .saturating_add(peak_nax_act);
                let margin = rumlx_core::safety_margin_bytes(total_ram);
                let staged_ram = all_50_bytes
                    .saturating_add(live.mod_io_bytes)
                    .saturating_add(peak_nax_act)
                    .saturating_add(live.host_frame_staging_bytes)
                    .saturating_add(live.audio_vae_host_bytes)
                    .saturating_add(GIB);

                let dit_residency = if staged_wired <= wired_cap
                    && staged_ram.saturating_add(margin) <= total_ram
                {
                    DitResidencyPolicy::Staged
                } else {
                    // Three BF16 streaming slots (~2.37 GiB) or two slots + modulation + hybrid activations.
                    let streaming_overhead_wired = (2 * 809 * MIB)
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(peak_hybrid_act)
                        .saturating_add(512 * MIB);
                    let streaming_overhead_ram = streaming_overhead_wired
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(GIB);
                    let wired_for_blocks = wired_cap.saturating_sub(streaming_overhead_wired);
                    let ram_for_blocks = total_ram
                        .saturating_sub(margin)
                        .saturating_sub(streaming_overhead_ram);
                    let budget_for_blocks = wired_for_blocks.min(ram_for_blocks);
                    let resident_blocks = ((budget_for_blocks / block_bytes) as usize)
                        .clamp(4, FASTH3_DIT_LAYERS - 4);
                    DitResidencyPolicy::AdaptiveBlockStream { resident_blocks }
                };

                let low_ram_24 = total_ram < 28 * GIB;
                VideoExecutionPlan {
                    text_encoder,
                    dit_precision,
                    dit_residency,
                    vae_precision: VideoVaePrecision::Fp16,
                    vae_resident: false,
                    default_width: if low_ram_24 { 640 } else { 768 },
                    default_height: if low_ram_24 { 384 } else { 448 },
                    default_num_frames: if low_ram_24 { 33 } else { 49 },
                }
            }
        } else {
            // M1–M4 without Metal 4 NAX (FP16 DiT core = ~41.05 GiB = ~821 MiB/block).
            if total_ram >= 64 * GIB && wired_cap >= 44 * GIB {
                let vae_resident = total_ram >= 96 * GIB && wired_cap >= 56 * GIB;
                VideoExecutionPlan {
                    text_encoder,
                    dit_precision,
                    dit_residency: DitResidencyPolicy::Resident,
                    vae_precision: VideoVaePrecision::Bf16,
                    vae_resident,
                    default_width: 768,
                    default_height: 448,
                    default_num_frames: 49,
                }
            } else {
                // 36–64 GiB M1–M4 no-NAX: Adaptive N resident FP16 blocks + SSD streaming (~20 GiB on 36 GiB).
                let block_bytes = DIT_FP16_BLOCK_BYTES;
                // Reserve headroom for streaming slots (~1.6 GiB) + workspace (~5 GiB) + OS safety margin.
                let usable_ram = total_ram
                    .saturating_sub(rumlx_core::safety_margin_bytes(total_ram))
                    .min(wired_cap.saturating_add(4 * GIB));
                // Target ~20 GiB total on 36 GiB Macs so coexistence & headroom stay healthy.
                let target_total = if total_ram <= 40 * GIB {
                    20 * GIB
                } else {
                    usable_ram.min(34 * GIB)
                };
                let resident_weight_budget = target_total.saturating_sub(7 * GIB);
                let resident_blocks = ((resident_weight_budget / block_bytes) as usize).clamp(4, 46);
                VideoExecutionPlan {
                    text_encoder,
                    dit_precision,
                    dit_residency: DitResidencyPolicy::AdaptiveBlockStream { resident_blocks },
                    vae_precision: VideoVaePrecision::Fp16,
                    vae_resident: false,
                    default_width: 768,
                    default_height: 448,
                    default_num_frames: 49,
                }
            }
        }
    }

    /// Returns the estimated total segmented VSA tile count (text + FPS-adjusted audio + 4x4x4 video)
    /// for `(width, height, num_frames, fps)` so callers can enforce [`FASTH3_MAX_VSA_TILES`].
    pub fn estimate_vsa_tiles(width: u32, height: u32, num_frames: u32, fps: u32) -> u64 {
        compute_request_live_footprint(width, height, num_frames, 1, fps).num_tiles
    }

    /// Computes exact runtime RAM & Metal wired [`MemoryBudget`] for a specific request
    /// `(width, height, num_frames, steps)` assuming [`FASTH3_DEFAULT_FPS`] (24 fps).
    ///
    /// Prefer [`VideoFactory::estimate_request_budget_for_fps`] whenever a request or startup
    /// configuration specifies an explicit `fps`.
    pub fn estimate_request_budget(
        plan: VideoExecutionPlan,
        width: u32,
        height: u32,
        num_frames: u32,
        steps: usize,
    ) -> MemoryBudget {
        Self::estimate_request_budget_for_fps(
            plan,
            width,
            height,
            num_frames,
            steps,
            FASTH3_DEFAULT_FPS,
        )
    }

    /// Computes exact runtime RAM & Metal wired [`MemoryBudget`] for a specific request
    /// `(width, height, num_frames, steps, fps)` under a frozen [`VideoExecutionPlan`].
    ///
    /// Accounts for FPS-dependent 40 Hz audio tokens (`audio_latent_frames_for_fps`), segmented
    /// VSA tile scratch, DiT activation peak, and full-GPU `AudioVAE` peak (including `col_buf`)
    /// so low-FPS / long-duration requests cannot bypass memory caps.
    pub fn estimate_request_budget_for_fps(
        plan: VideoExecutionPlan,
        width: u32,
        height: u32,
        num_frames: u32,
        steps: usize,
        fps: u32,
    ) -> MemoryBudget {
        let live = compute_request_live_footprint(width, height, num_frames, steps, fps);
        let _ = (
            live.aligned_width,
            live.aligned_height,
            live.aligned_frames,
            live.num_tiles,
        );
        let steps_extra_mod =
            (steps.saturating_sub(4) as u64).saturating_mul(MODULATION_BYTES_PER_STEP);

        let text_extra_resident: u64 = match plan.text_encoder {
            TextEncoderPolicy::StreamedSingleLayer => 0,
            TextEncoderPolicy::Resident => 46 * GIB,
        };

        let (nax_block_bytes, nax_50_bytes) = match plan.dit_precision {
            DitComputePrecision::Metal4NaxInt4Mlp => {
                (DIT_INT4_MLP_BLOCK_BYTES, DIT_50_INT4_MLP_WEIGHTS_BYTES)
            }
            DitComputePrecision::Metal4NaxW4A8 => (DIT_W4A8_BLOCK_BYTES, DIT_50_W4A8_WEIGHTS_BYTES),
            _ => (DIT_INT8_BLOCK_BYTES, DIT_50_INT8_WEIGHTS_BYTES),
        };

        let peak_nax_act = live
            .nax_int8_act_wired_bytes
            .max(live.audio_vae_wired_bytes);
        let peak_hybrid_act = live
            .hybrid_act_wired_bytes
            .max(live.audio_vae_wired_bytes);

        let (resident_weights_bytes, runtime_workspace_bytes, metal_wired_bytes) =
            match (plan.dit_precision, plan.dit_residency) {
                (
                    DitComputePrecision::Metal4NaxInt8
                    | DitComputePrecision::Metal4NaxInt4Mlp
                    | DitComputePrecision::Metal4NaxW4A8,
                    DitResidencyPolicy::Resident,
                ) => {
                    // ~19.75 GiB (INT8) / ~14.70 GiB (INT4-MLP) / ~10.43 GiB (W4A8) DiT
                    // + ~4.50 GiB BF16 VideoVAE + ~1.58 GiB Refiner
                    // + ~0.25 GiB AudioVAE + ~1.82 GiB TextEnc streaming + modulation (~0.15 GiB)
                    let weights = nax_50_bytes
                        .saturating_add(4 * GIB + 512 * MIB)
                        .saturating_add(GIB + 594 * MIB)
                        .saturating_add(256 * MIB)
                        .saturating_add(GIB + 840 * MIB)
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(text_extra_resident);
                    // At 768x448x49 @ 24fps (4 steps): workspace ~9.6 GiB -> INT8 hard_ram_cap ~= 37.7 GiB.
                    // Floor by actual live DiT / AudioVAE / host staging peak so low-FPS audio explosions
                    // cannot hide behind a small video spatial volume.
                    let min_live_workspace = peak_nax_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(GIB);
                    let workspace = (3 * GIB + 600 * MIB)
                        .saturating_add(((6.0 * GIB as f64) * live.scale_std) as u64)
                        .max(min_live_workspace);
                    // Wired GPU working set: all resident weights + peak live DiT/AudioVAE/VideoVAE activations
                    let wired = nax_50_bytes
                        .saturating_add(4 * GIB + 512 * MIB)
                        .saturating_add(GIB + 594 * MIB)
                        .saturating_add(256 * MIB)
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(text_extra_resident)
                        .saturating_add(peak_nax_act)
                        .saturating_add(((3.5 * GIB as f64) * live.scale_std) as u64);
                    (weights, workspace, wired)
                }
                (
                    DitComputePrecision::Metal4NaxInt8
                    | DitComputePrecision::Metal4NaxInt4Mlp
                    | DitComputePrecision::Metal4NaxW4A8,
                    DitResidencyPolicy::Staged,
                ) => {
                    // Honest Staged accounting: 50 quantized blocks + modulation + live GPU activations.
                    let weights = nax_50_bytes
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(text_extra_resident);
                    let workspace = peak_nax_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(GIB + 512 * MIB);
                    let wired = nax_50_bytes
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(text_extra_resident)
                        .saturating_add(peak_nax_act);
                    (weights, workspace, wired)
                }
                (
                    DitComputePrecision::Metal4NaxInt8
                    | DitComputePrecision::Metal4NaxInt4Mlp
                    | DitComputePrecision::Metal4NaxW4A8,
                    DitResidencyPolicy::AdaptiveBlockStream { resident_blocks },
                ) => {
                    // Resident quantized blocks + streaming slots + modulation + live hybrid activations.
                    let blocks_bytes = (resident_blocks as u64).saturating_mul(nax_block_bytes);
                    let streaming_slots = 2 * 809 * MIB;
                    let weights = blocks_bytes
                        .saturating_add(streaming_slots)
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(text_extra_resident);
                    let workspace = peak_hybrid_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(GIB + 256 * MIB);
                    let wired = blocks_bytes
                        .saturating_add(streaming_slots)
                        .saturating_add(live.mod_io_bytes)
                        .saturating_add(text_extra_resident)
                        .saturating_add(peak_hybrid_act);
                    (weights, workspace, wired)
                }
                (DitComputePrecision::MpsFp16, DitResidencyPolicy::Resident) => {
                    let vae_bytes = if plan.vae_resident { 5 * GIB } else { 0 };
                    let weights = (41 * GIB + 256 * MIB)
                        .saturating_add(vae_bytes)
                        .saturating_add(steps_extra_mod)
                        .saturating_add(text_extra_resident);
                    let min_live_workspace = peak_hybrid_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(GIB);
                    let workspace = (3 * GIB)
                        .saturating_add(((5.0 * GIB as f64) * live.scale_std) as u64)
                        .max(min_live_workspace);
                    let wired = (39 * GIB)
                        .saturating_add(vae_bytes)
                        .saturating_add(steps_extra_mod)
                        .saturating_add(text_extra_resident)
                        .saturating_add((((4.5 * GIB as f64) * live.scale_std) as u64).max(peak_hybrid_act));
                    (weights, workspace, wired)
                }
                (
                    DitComputePrecision::MpsFp16,
                    DitResidencyPolicy::AdaptiveBlockStream { resident_blocks },
                ) => {
                    // Each FP16 DiT block core ~821 MiB + 2 streaming slots (~1.6 GiB) + mod/small (~0.6 GiB)
                    let blocks_bytes = (resident_blocks as u64).saturating_mul(DIT_FP16_BLOCK_BYTES);
                    let weights = blocks_bytes
                        .saturating_add(2 * GIB + 256 * MIB)
                        .saturating_add(steps_extra_mod)
                        .saturating_add(text_extra_resident);
                    // At 768x448x49 with 16 resident blocks (~15.0 GiB weights): workspace 5.0 GiB -> ~20.0 GiB total
                    let min_live_workspace = peak_hybrid_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(512 * MIB);
                    let workspace = (2 * GIB)
                        .saturating_add(((3.0 * GIB as f64) * live.scale_std) as u64)
                        .max(min_live_workspace);
                    let wired = blocks_bytes
                        .saturating_add(GIB + 400 * MIB)
                        .saturating_add(steps_extra_mod)
                        .saturating_add(text_extra_resident)
                        .saturating_add((((2.8 * GIB as f64) * live.scale_std) as u64).max(peak_hybrid_act));
                    (weights, workspace, wired)
                }
                (_, DitResidencyPolicy::TwoBlockStream) => {
                    // 16–24 GiB Macs: StreamedTextEnc + TwoBlockStream DiT + non-resident single-layer FP16 VAE.
                    // Peak stage weights: ~5.6 GiB (NAX) or ~6.0 GiB (MPS FP16) + extra modulation steps.
                    let base_weights = if plan.dit_precision.is_nax_quantized() {
                        5 * GIB + 614 * MIB
                    } else {
                        6 * GIB
                    };
                    let weights = base_weights.saturating_add(steps_extra_mod);
                    let min_live_workspace = peak_hybrid_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(512 * MIB);
                    let workspace = (2 * GIB + 512 * MIB)
                        .saturating_add(((3.5 * GIB as f64) * live.scale_low) as u64)
                        .max(min_live_workspace);
                    let wired = (5 * GIB + 205 * MIB)
                        .saturating_add(steps_extra_mod)
                        .saturating_add((((4.0 * GIB as f64) * live.scale_low) as u64).max(peak_hybrid_act));
                    (weights, workspace, wired)
                }
                (DitComputePrecision::MpsFp16, DitResidencyPolicy::Staged) => {
                    let weights = (41 * GIB + 256 * MIB)
                        .saturating_add(steps_extra_mod)
                        .saturating_add(text_extra_resident);
                    let min_live_workspace = peak_hybrid_act
                        .saturating_add(live.host_frame_staging_bytes)
                        .saturating_add(live.audio_vae_host_bytes)
                        .saturating_add(512 * MIB);
                    let workspace = (2 * GIB)
                        .saturating_add(((3.0 * GIB as f64) * live.scale_std) as u64)
                        .max(min_live_workspace);
                    let wired = (39 * GIB)
                        .saturating_add(steps_extra_mod)
                        .saturating_add(text_extra_resident)
                        .saturating_add((((2.5 * GIB as f64) * live.scale_std) as u64).max(peak_hybrid_act));
                    (weights, workspace, wired)
                }
            };

        let hard_ram_cap_bytes = resident_weights_bytes.saturating_add(runtime_workspace_bytes);
        MemoryBudget {
            resident_weights_bytes,
            runtime_workspace_bytes,
            metal_wired_bytes,
            hard_ram_cap_bytes,
        }
    }

    /// Computes both the selected [`VideoExecutionPlan`] and exact runtime [`MemoryBudget`].
    pub fn plan_and_budget(
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<(VideoExecutionPlan, MemoryBudget), CoreError> {
        let plan = Self::select_execution_plan(hw, params);
        let eff = VideoEffectiveParams::from_json(params, hw);
        if eff.width == 0 || eff.height == 0 || eff.num_frames == 0 {
            return Err(CoreError::InvalidConfig(
                "video width, height, and num_frames must be positive".to_string(),
            ));
        }

        let budget = Self::estimate_request_budget_for_fps(
            plan,
            eff.width,
            eff.height,
            eff.num_frames,
            eff.steps,
            eff.fps,
        );
        Ok((plan, budget))
    }

    /// Re-validates the resolved `(VideoExecutionPlan, MemoryBudget)` after [`MetalContext`]
    /// initialization using the context's true NAX capability
    /// (`actual_has_nax = ctx.has_metal4_nax() && ctx.has_nax_library()`).
    ///
    /// If the pre-context plan assumed Metal 4 NAX quantization (`INT8` / `INT4-MLP` / `W4A8`)
    /// while `actual_has_nax == false`, recomputes the exact fallback FP16 plan & budget and
    /// rejects loading whenever the fallback exceeds the worker's admitted RAM / Metal wired caps
    /// (or the host's hardware safety margins), preventing silent 39.5 GiB FP16 OOM loads.
    pub fn resolve_plan_for_context(
        params: &Value,
        hw: &HardwareProfile,
        actual_has_nax: bool,
        memory_cap_bytes: Option<u64>,
        metal_wired_cap_bytes: Option<u64>,
    ) -> Result<(VideoExecutionPlan, MemoryBudget), CoreError> {
        let (orig_plan, orig_budget) = Self::plan_and_budget(params, hw)?;
        let effective_has_nax = hw.has_metal4_nax && actual_has_nax;
        let effective_hw = HardwareProfile {
            has_metal4_nax: effective_has_nax,
            ..hw.clone()
        };
        let (resolved_plan, resolved_budget) = if effective_has_nax == hw.has_metal4_nax {
            (orig_plan, orig_budget)
        } else {
            Self::plan_and_budget(params, &effective_hw)?
        };

        let nax_fell_back = orig_plan.dit_precision.is_nax_quantized() && !effective_has_nax;
        let hw_ram_limit = effective_hw
            .total_ram_bytes
            .saturating_sub(rumlx_core::safety_margin_bytes(effective_hw.total_ram_bytes));
        let hw_wired_limit = rumlx_core::metal_wired_cap_bytes(effective_hw.metal_wired_limit_bytes);

        let eff_ram_cap = match memory_cap_bytes {
            Some(cap) if cap > 0 => cap.min(hw_ram_limit),
            _ => hw_ram_limit,
        };
        let eff_wired_cap = match metal_wired_cap_bytes {
            Some(cap) if cap > 0 => cap.min(hw_wired_limit),
            _ => hw_wired_limit,
        };

        if nax_fell_back {
            if resolved_budget.hard_ram_cap_bytes > eff_ram_cap
                || resolved_budget.metal_wired_bytes > eff_wired_cap
            {
                return Err(CoreError::InvalidConfig(format!(
                    "Metal 4 NAX unavailable on live MetalContext (initial plan {:?}/{:?} budgeted {:.2} GiB RAM / {:.2} GiB wired); fallback {:?}/{:?} requires {:.2} GiB RAM / {:.2} GiB wired, exceeding caps {:.2} GiB RAM / {:.2} GiB wired",
                    orig_plan.dit_precision,
                    orig_plan.dit_residency,
                    orig_budget.hard_ram_cap_bytes as f64 / (GIB as f64),
                    orig_budget.metal_wired_bytes as f64 / (GIB as f64),
                    resolved_plan.dit_precision,
                    resolved_plan.dit_residency,
                    resolved_budget.hard_ram_cap_bytes as f64 / (GIB as f64),
                    resolved_budget.metal_wired_bytes as f64 / (GIB as f64),
                    eff_ram_cap as f64 / (GIB as f64),
                    eff_wired_cap as f64 / (GIB as f64),
                )));
            }
        } else {
            if let Some(cap) = memory_cap_bytes
                && cap > 0
                && resolved_budget.hard_ram_cap_bytes > cap
            {
                return Err(CoreError::InvalidConfig(format!(
                    "resolved video plan {:?}/{:?} requires {:.2} GiB RAM, exceeding worker cap {:.2} GiB",
                    resolved_plan.dit_precision,
                    resolved_plan.dit_residency,
                    resolved_budget.hard_ram_cap_bytes as f64 / (GIB as f64),
                    cap as f64 / (GIB as f64),
                )));
            }
            if let Some(cap) = metal_wired_cap_bytes
                && cap > 0
                && resolved_budget.metal_wired_bytes > cap
            {
                return Err(CoreError::InvalidConfig(format!(
                    "resolved video plan {:?}/{:?} requires {:.2} GiB Metal wired, exceeding worker cap {:.2} GiB",
                    resolved_plan.dit_precision,
                    resolved_plan.dit_residency,
                    resolved_budget.metal_wired_bytes as f64 / (GIB as f64),
                    cap as f64 / (GIB as f64),
                )));
            }
        }

        Ok((resolved_plan, resolved_budget))
    }
}

impl ModelFactory for VideoFactory {
    fn kind(&self) -> ModelKind {
        ModelKind::Video
    }

    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        if entry.kind != ModelKind::Video {
            return Err(CoreError::InvalidConfig(format!(
                "VideoFactory cannot estimate budget for kind {}",
                entry.kind
            )));
        }
        let (_plan, budget) = Self::plan_and_budget(params, hw)?;
        Ok(budget)
    }
}

/// Static node indices inside the FastH3 execution DAG for zero-overhead `AtomicU64` counting.
#[derive(Debug, Clone, Copy)]
pub struct VideoGraphNodes {
    pub text_enc_start: usize,
    pub text_enc_layers: usize,
    pub refiner_start: usize,
    pub refiner_layers: usize,
    pub dit_start: usize,
    pub dit_layers: usize,
    pub video_vae: usize,
    pub audio_vae: usize,
    pub muxer: usize,
}

impl VideoGraphNodes {
    pub const fn new(text_enc_layers: usize, refiner_layers: usize, dit_layers: usize) -> Self {
        let text_enc_start = 0;
        let refiner_start = text_enc_start + text_enc_layers;
        let dit_start = refiner_start + refiner_layers;
        let video_vae = dit_start + dit_layers;
        let audio_vae = video_vae + 1;
        let muxer = audio_vae + 1;
        Self {
            text_enc_start,
            text_enc_layers,
            refiner_start,
            refiner_layers,
            dit_start,
            dit_layers,
            video_vae,
            audio_vae,
            muxer,
        }
    }

    #[inline]
    pub const fn text_layer(&self, idx: usize) -> usize {
        self.text_enc_start + idx
    }

    #[inline]
    pub const fn refiner_block(&self, idx: usize) -> usize {
        self.refiner_start + idx
    }

    #[inline]
    pub const fn dit_block(&self, idx: usize) -> usize {
        self.dit_start + idx
    }
}

/// Builds the static `ModelGraphSpec` for FastH3:
/// 50 Streamed Qwen3-VL-32B TextEnc layers -> 2 Refiner Blocks ->
/// 50 MiniMaxH3 DiT VSA Blocks -> Video VAE + Audio VAE -> AVAssetWriter MP4.
pub fn build_fasth3_graph_spec(
    model_id: impl Into<String>,
    dit_cfg: &DitModelConfig,
) -> (ModelGraphSpec, VideoGraphNodes) {
    let nodes_map = VideoGraphNodes::new(
        FASTH3_TEXT_ENC_LAYERS,
        dit_cfg.num_refiner_layers,
        dit_cfg.num_layers,
    );

    let mut nodes = Vec::with_capacity(nodes_map.muxer + 1);
    let mut edges = Vec::with_capacity(nodes_map.muxer + 4);

    for i in 0..nodes_map.text_enc_layers {
        let id = nodes_map.text_layer(i);
        nodes.push(GraphNode {
            id,
            label: format!("TextEnc Layer {i}"),
            stage: "text_encoder".to_string(),
            layer_idx: Some(i),
            layer_type: "qwen3_vl_streamed_layer".to_string(),
            num_experts: None,
            top_k: None,
        });
        if i > 0 {
            edges.push(GraphEdge {
                from: id - 1,
                to: id,
                label: None,
            });
        }
    }

    for i in 0..nodes_map.refiner_layers {
        let id = nodes_map.refiner_block(i);
        nodes.push(GraphNode {
            id,
            label: format!("Refiner Block {i}"),
            stage: "token_refiner".to_string(),
            layer_idx: Some(i),
            layer_type: "token_refiner_block".to_string(),
            num_experts: None,
            top_k: None,
        });
        if id > 0 {
            edges.push(GraphEdge {
                from: id - 1,
                to: id,
                label: if i == 0 {
                    Some("text_embeddings".to_string())
                } else {
                    None
                },
            });
        }
    }

    for i in 0..nodes_map.dit_layers {
        let id = nodes_map.dit_block(i);
        nodes.push(GraphNode {
            id,
            label: format!("DiT Block {i} (VSA)"),
            stage: "dit".to_string(),
            layer_idx: Some(i),
            layer_type: "minimax_h3_dit_vsa_block".to_string(),
            num_experts: None,
            top_k: None,
        });
        if id > 0 {
            edges.push(GraphEdge {
                from: id - 1,
                to: id,
                label: if i == 0 {
                    Some("refined_text_plus_latents".to_string())
                } else {
                    None
                },
            });
        }
    }

    let last_dit = nodes_map.dit_block(nodes_map.dit_layers.saturating_sub(1));

    nodes.push(GraphNode {
        id: nodes_map.video_vae,
        label: "Video VAE (36L ViT)".to_string(),
        stage: "video_vae".to_string(),
        layer_idx: None,
        layer_type: "vit_video_vae_decoder".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: last_dit,
        to: nodes_map.video_vae,
        label: Some("video_latent".to_string()),
    });

    nodes.push(GraphNode {
        id: nodes_map.audio_vae,
        label: "Audio VAE (32kHz)".to_string(),
        stage: "audio_vae".to_string(),
        layer_idx: None,
        layer_type: "dac_audio_vae_decoder".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: last_dit,
        to: nodes_map.audio_vae,
        label: Some("audio_latent".to_string()),
    });

    nodes.push(GraphNode {
        id: nodes_map.muxer,
        label: "AVAssetWriter MP4 (H.264 + AAC)".to_string(),
        stage: "muxer".to_string(),
        layer_idx: None,
        layer_type: "av_asset_writer_mp4".to_string(),
        num_experts: None,
        top_k: None,
    });
    edges.push(GraphEdge {
        from: nodes_map.video_vae,
        to: nodes_map.muxer,
        label: Some("rgb24_frames".to_string()),
    });
    edges.push(GraphEdge {
        from: nodes_map.audio_vae,
        to: nodes_map.muxer,
        label: Some("pcm_f32_32khz".to_string()),
    });

    let spec = ModelGraphSpec {
        model_id: model_id.into(),
        arch: "minimax_h3_fast".to_string(),
        nodes,
        edges,
    };

    (spec, nodes_map)
}
