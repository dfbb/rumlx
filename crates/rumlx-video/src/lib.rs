//! Native macOS Metal 4 NAX / M1–M4 MPS video generation engine (`rumlx-video`, port `9005`)
//! for `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` and compatible `MiniMaxH3` checkpoints.
//!
//! Zero MLX, zero `ffmpeg`, and zero Swift dependencies. All Metal compute kernels,
//! double-buffered SSD streaming, and `AVAssetWriter` H.264 + AAC MP4 muxing reuse
//! `crates/rumlx-metal`.

pub mod audio_vae;
pub mod config;
pub mod dit;
pub mod modulation;
pub mod pipeline;
pub mod server;
pub mod text_encoder;
pub mod video_vae;

pub use audio_vae::{DecodedAudioWaveform, FastH3AudioVae};
pub use config::{
    DitComputePrecision, DitModelConfig, DitResidencyPolicy, FASTH3_AUDIO_HOP_LENGTH,
    FASTH3_AUDIO_LATENT_FPS, FASTH3_AUDIO_SAMPLE_RATE, FASTH3_AUDIO_SHIFT, FASTH3_CANVAS_MULTIPLE,
    FASTH3_DEFAULT_FPS, FASTH3_DEFAULT_VSA_SPARSITY, FASTH3_DIT_LAYERS, FASTH3_DMD_STEPS,
    FASTH3_REFINER_LAYERS, FASTH3_TEXT_ENC_LAYERS, FASTH3_VAE_SPATIAL_RATIO, FASTH3_VIDEO_SHIFT,
    FASTH3_VSA_TILE_SIZE, FastH3InferenceConfig, TextEncoderPolicy, VideoEffectiveParams,
    VideoExecutionPlan, VideoFactory, VideoGraphNodes, VideoVaePrecision, align_frame_count,
    align_spatial_dim, audio_latent_frames, build_fasth3_graph_spec, video_latent_frames,
};
pub use dit::{
    DenoiseMetrics, FastH3Dit, FastH3Lora, PackedT2avLayout, ParsedLoraEntry, euler_velocity_step,
    pack_audio, patchify_video, unpack_audio, unpatchify_video,
};
pub use modulation::{
    ADALN_SLOTS, BlockStepModGpu, FastH3SigmaSchedule, FinalStepModGpu, FoldedBlockStepHost,
    MODALITY_COUNT, Modality, PrecomputedModulation, fold_block_modulation_host, time_shift_sigma,
};
pub use pipeline::{
    DitReloadKey, VideoGenerationParams, VideoGenerationResult, VideoPipeline, VideoStageTimings,
    sample_joint_initial_latents,
};
pub use server::{VideoGenerationRequest, VideoRouterState, build_video_router, run_worker};
pub use text_encoder::{Qwen3VlTextEncoder, TextEmbedding};
pub use video_vae::{DecodedVideoFrames, FastH3VideoVae};
