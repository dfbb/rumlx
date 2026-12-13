//! Native macOS Metal 4 NAX / M1–M4 MPS video generation engine (`rumlx-video`, port `9005`)
//! for `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` and compatible `MiniMaxH3` checkpoints.
//!
//! Zero MLX, zero `ffmpeg`, and zero Swift dependencies. All Metal compute kernels,
//! lock-free 3-slot 8-thread SSD streaming, and BT.709 `AVAssetWriter` H.264 + AAC MP4 muxing
//! reuse `crates/rumlx-metal`.

pub mod audio_vae;
pub mod config;
pub mod dit;
pub mod modulation;
pub mod pipeline;
pub mod server;
pub mod text_encoder;
pub mod video_vae;

pub use audio_vae::{
    DecodedAudioWaveform, FastH3AudioVae, apply_tail_fade_out, run_audio_bigvgan_stage_gpu,
};
pub use config::{
    DitComputePrecision, DitModelConfig, DitResidencyPolicy, FASTH3_AUDIO_HOP_LENGTH,
    FASTH3_AUDIO_LATENT_FPS, FASTH3_AUDIO_SAMPLE_RATE, FASTH3_AUDIO_SHIFT, FASTH3_CANVAS_MULTIPLE,
    FASTH3_DEFAULT_FPS, FASTH3_DEFAULT_VSA_SPARSITY, FASTH3_DIT_LAYERS, FASTH3_DMD_STEPS,
    FASTH3_MAX_VSA_TILES, FASTH3_REFINER_LAYERS, FASTH3_TEXT_ENC_LAYERS, FASTH3_VAE_SPATIAL_RATIO,
    FASTH3_VIDEO_SHIFT, FASTH3_VSA_TILE_SIZE, FastH3InferenceConfig, TextEncoderPolicy, VideoEffectiveParams,
    VideoExecutionPlan, VideoFactory, VideoGraphNodes, VideoVaePrecision, align_frame_count,
    align_spatial_dim, audio_latent_frames, audio_latent_frames_for_fps, build_fasth3_graph_spec,
    video_latent_frames,
};
pub use dit::{
    DEFAULT_VSA_MIN_TOKENS, DenoiseMetrics, FastH3Dit, FastH3Lora, PackedT2avLayout,
    ParsedLoraEntry, effective_vsa_sparsity, euler_velocity_step, map_lora_module, pack_audio,
    patchify_video, run_dit_fused_kernels_probe_gpu, run_online_multi_lora_nax_probe_gpu,
    unpack_audio, unpatchify_video,
};
pub use modulation::{
    ADALN_SLOTS, BlockStepModGpu, FastH3SigmaSchedule, FinalStepModGpu, FoldedBlockStepHost,
    MODALITY_COUNT, Modality, PrecomputedModulation, fold_block_modulation_host, time_shift_sigma,
};
pub use pipeline::{
    DefaultLoraCache, DitReloadKey, LoraFileStamp, ResolvedRequestLora, VideoGenerationParams,
    VideoGenerationResult, VideoPipeline, VideoStageTimings, sample_joint_initial_latents,
};
pub use server::{VideoGenerationRequest, VideoRouterState, build_video_router, run_worker};
pub use text_encoder::{
    QWEN_MAX_TOKENS, Qwen3VlTextEncoder, TextEmbedding, run_text_encoder_gqa_layer_gpu,
};
pub use video_vae::{
    DecodedVideoFrames, FastH3VideoVae, VIDEO_VAE_TILE_OVERLAP_MIN, VideoVaeCheckpointFormat,
    detect_video_vae_format, fold_post_quant_into_proj_in, plan_video_vae_tiles,
    reorder_native_qkv_to_packed, run_video_vae_fused_attn_gpu, swap_swiglu_halves,
};
