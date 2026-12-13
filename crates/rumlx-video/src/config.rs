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
    /// M5/M6 Metal 4 NAX W8A8 dynamic row-wise INT8 + Hadamard-256 (~20.5 GiB core DiT).
    Metal4NaxInt8,
    /// M1–M4 MPS FP16/BF16 fallback (~41.05 GiB core DiT).
    MpsFp16,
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

/// Computes the corresponding audio latent frame count at 40 Hz (`32 kHz / 800 hop`).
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

/// Video modality factory implementing [`rumlx_core::ModelFactory`].
///
/// Decouples compute precision (`Metal4NaxInt8` ~20.5 GiB DiT vs `MpsFp16` ~41.05 GiB DiT)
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
        let requested_stream_text = params
            .get("stream_text_encoder")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        // TextEncoder: ALWAYS streamed on <96 GiB; streamed by default on >=96 GiB too
        // (only resident if >=96 GiB AND explicitly disabled via `stream_text_encoder: false`).
        let text_encoder = if total_ram >= 96 * GIB && !requested_stream_text {
            TextEncoderPolicy::Resident
        } else {
            TextEncoderPolicy::StreamedSingleLayer
        };

        let dit_precision = if hw.has_metal4_nax {
            DitComputePrecision::Metal4NaxInt8
        } else {
            DitComputePrecision::MpsFp16
        };

        // Residency & VAE precision strictly decoupled from compute precision.
        if total_ram < 28 * GIB {
            // 16–24 GiB any chip (M1–M6): TwoBlockStream DiT + low-memory non-resident FP16 VAE.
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

        if hw.has_metal4_nax {
            if total_ram >= 48 * GIB && wired_cap >= 30 * GIB {
                // 48+ GiB M5/M6 NAX (e.g. 128 GiB M5 Max): Resident INT8 DiT + hot BF16 VAE (~38 GiB).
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
                // 32–48 GiB M5/M6 NAX: StreamedTextEnc -> Staged INT8 DiT -> Staged VAE (~24 GiB).
                VideoExecutionPlan {
                    text_encoder,
                    dit_precision,
                    dit_residency: DitResidencyPolicy::Staged,
                    vae_precision: VideoVaePrecision::Fp16,
                    vae_resident: false,
                    default_width: 768,
                    default_height: 448,
                    default_num_frames: 49,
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
                let block_bytes = 821 * MIB;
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

        let pixel_frames = (eff.width as u64)
            .saturating_mul(eff.height as u64)
            .saturating_mul(eff.num_frames as u64);
        let std_vol: f64 = (768u64 * 448 * 49) as f64;
        let low_vol: f64 = (640u64 * 384 * 33) as f64;
        let scale_std = (pixel_frames as f64 / std_vol).max(0.25);
        let scale_low = (pixel_frames as f64 / low_vol).max(0.25);

        let text_extra_resident: u64 = match plan.text_encoder {
            TextEncoderPolicy::StreamedSingleLayer => 0,
            TextEncoderPolicy::Resident => 46 * GIB,
        };

        let (resident_weights_bytes, runtime_workspace_bytes, metal_wired_bytes) =
            match (plan.dit_precision, plan.dit_residency) {
                (DitComputePrecision::Metal4NaxInt8, DitResidencyPolicy::Resident) => {
                    // ~20.5 GiB INT8 DiT + ~5.0 GiB BF16 VAE + ~1.8 GiB TextEnc 2-slot + ~0.7 GiB mod/audio = ~28.0 GiB
                    let weights = 28 * GIB + text_extra_resident;
                    // At 768x448x49: 4.0 + 6.0 = 10.0 GiB -> hard_ram_cap = 38.0 GiB
                    let workspace = 4 * GIB + ((6.0 * GIB as f64) * scale_std) as u64;
                    // Wired GPU working set excludes host-only RGB/PCM/IO buffers: 25.5 + 5.5 = 31.0 GiB
                    let wired = (25 * GIB + 512 * MIB)
                        + text_extra_resident
                        + ((5.5 * GIB as f64) * scale_std) as u64;
                    (weights, workspace, wired)
                }
                (DitComputePrecision::Metal4NaxInt8, DitResidencyPolicy::Staged) => {
                    // Staged: TextEnc streamed & released -> INT8 DiT (~20.5 GiB + 0.15 GiB mod) -> released -> VAE
                    let weights = 20 * GIB + 665 * MIB + text_extra_resident;
                    // At 768x448x49: 1.35 + 2.0 = 3.35 GiB -> hard_ram_cap ~= 24.0 GiB
                    let workspace = (GIB + 358 * MIB) + ((2.0 * GIB as f64) * scale_std) as u64;
                    // Active GPU wired set stays <= 0.90 * 24 GiB (21.6 GiB) on 32 GiB M5
                    let wired = (19 * GIB + 512 * MIB)
                        + text_extra_resident
                        + ((1.5 * GIB as f64) * scale_std) as u64;
                    (weights, workspace, wired)
                }
                (DitComputePrecision::MpsFp16, DitResidencyPolicy::Resident) => {
                    let vae_bytes = if plan.vae_resident { 5 * GIB } else { 0 };
                    let weights = 41 * GIB + 256 * MIB + vae_bytes + text_extra_resident;
                    let workspace = 3 * GIB + ((5.0 * GIB as f64) * scale_std) as u64;
                    let wired =
                        (39 * GIB + vae_bytes + text_extra_resident)
                            + ((4.5 * GIB as f64) * scale_std) as u64;
                    (weights, workspace, wired)
                }
                (
                    DitComputePrecision::MpsFp16,
                    DitResidencyPolicy::AdaptiveBlockStream { resident_blocks },
                ) => {
                    // Each FP16 DiT block core ~821 MiB + 2 streaming slots (~1.6 GiB) + mod/small (~0.6 GiB)
                    let blocks_bytes = (resident_blocks as u64) * 821 * MIB;
                    let weights = blocks_bytes + 2 * GIB + 256 * MIB + text_extra_resident;
                    // At 768x448x49 with 16 resident blocks (~15.0 GiB weights): workspace 5.0 GiB -> ~20.0 GiB total
                    let workspace = 2 * GIB + ((3.0 * GIB as f64) * scale_std) as u64;
                    let wired = blocks_bytes
                        + (GIB + 400 * MIB)
                        + text_extra_resident
                        + ((2.8 * GIB as f64) * scale_std) as u64;
                    (weights, workspace, wired)
                }
                (_, DitResidencyPolicy::TwoBlockStream) => {
                    // 16–24 GiB Macs: StreamedTextEnc (1 layer x 2 slots) + TwoBlockStream DiT + non-resident FP16 VAE.
                    // Peak stage weights: ~5.6 GiB (NAX) or ~6.0 GiB (MPS FP16).
                    let weights = if plan.dit_precision == DitComputePrecision::Metal4NaxInt8 {
                        5 * GIB + 614 * MIB
                    } else {
                        6 * GIB
                    };
                    // At 640x384, 33 frames (scale_low = 1.0):
                    //   workspace = 2.5 + 3.5 = 6.0 GiB -> hard_ram_cap = 11.6–12.0 GiB (<= 13.6 GiB!)
                    //   metal_wired = 5.2 + 4.0 = 9.2 GiB (<= 0.90 * 11.5 GiB = 10.35 GiB!)
                    // At 768x448, 49 frames (scale_low = 2.08):
                    //   workspace = 2.5 + 7.28 = 9.78 GiB -> hard_ram_cap = 15.4–15.8 GiB (> 13.6 GiB -> cleanly rejected on 16 GiB!)
                    let workspace =
                        (2 * GIB + 512 * MIB) + ((3.5 * GIB as f64) * scale_low) as u64;
                    let wired =
                        (5 * GIB + 205 * MIB) + ((4.0 * GIB as f64) * scale_low) as u64;
                    (weights, workspace, wired)
                }
                // Fallback for any other combination (e.g. NAX + AdaptiveBlockStream).
                (
                    DitComputePrecision::Metal4NaxInt8,
                    DitResidencyPolicy::AdaptiveBlockStream { resident_blocks },
                ) => {
                    let blocks_bytes = (resident_blocks as u64) * 410 * MIB;
                    let weights = blocks_bytes + 2 * GIB + text_extra_resident;
                    let workspace = 2 * GIB + ((3.0 * GIB as f64) * scale_std) as u64;
                    let wired =
                        blocks_bytes + GIB + text_extra_resident + ((2.5 * GIB as f64) * scale_std) as u64;
                    (weights, workspace, wired)
                }
                (DitComputePrecision::MpsFp16, DitResidencyPolicy::Staged) => {
                    let weights = 41 * GIB + 256 * MIB + text_extra_resident;
                    let workspace = 2 * GIB + ((3.0 * GIB as f64) * scale_std) as u64;
                    let wired = 39 * GIB + text_extra_resident + ((2.5 * GIB as f64) * scale_std) as u64;
                    (weights, workspace, wired)
                }
            };

        let hard_ram_cap_bytes = resident_weights_bytes.saturating_add(runtime_workspace_bytes);
        Ok((
            plan,
            MemoryBudget {
                resident_weights_bytes,
                runtime_workspace_bytes,
                metal_wired_bytes,
                hard_ram_cap_bytes,
            },
        ))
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
