//! TTS worker engine (`rumlx-tts`, port `9003`) for Fish Audio Drama 3.
//!
//! Exports the unified worker contract consumed by `rumlx-cli`:
//! - [`TtsFactory`] implementing [`rumlx_core::ModelFactory`] (enforcing minimum ≥36 GB Mac gate)
//! - [`run_worker`] initializing embedded MLX, loading `FishDrama3Model`, and starting `rumlx_server`
//! - [`build_tts_router`] serving OpenAI-compatible `POST /v1/audio/speech` + shared base routes

pub mod backbone;
pub mod chunking;
pub mod codec;
pub mod config;
pub(crate) mod fused;
pub mod model;
pub mod sampling;
pub mod server;
pub mod tower;
pub mod voice_cache;

pub use backbone::{
    BackboneAttn, BackboneFullAttention, BackboneLayer, BackboneLayerCache, BackboneQkvProj,
    FishBackbone,
};
pub use chunking::{
    CHUNK_BYTES, CHUNK_SPEAKERS, flatten_lines, primary_speaker_tag, reference_transcript,
    reference_transcript_for, split_text, split_text_for_speaker, validate_speaker_tag,
    validate_text, with_speaker_tag, with_speaker_tag_for,
};
pub use codec::{FISH_S1_DAC_FRAME_LENGTH, FISH_S1_DAC_HOP_LENGTH, FISH_S1_DAC_SAMPLE_RATE, FishS1Dac};
pub use config::{
    BackboneConfig, CODEBOOK_TOP_K, DECODE_FRAMES, DEFAULT_MAX_FRAMES, DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K, DEFAULT_TOP_P, DEFAULT_TTS_MAX_IN_FLIGHT, FISH_DRAMA3_MIN_RAM_BYTES,
    FishDrama3Config, MAX_REF_AUDIO_SAMPLES, MAX_REF_AUDIO_SECS, PREFILL_CHUNK, RAS_WINDOW,
    TOWER_LAYER_COUNT, TowerConfig, TtsError, TtsRuntimeParams, VOICE_CACHE_SIZE,
};
pub use model::{
    FishDrama3Model, PromptTokenizer, ReferenceAudioInput, SynthesisOptions, SynthesisStats,
    TtsGraphLayout, build_fish_drama3_graph, decode_reference_audio_bounded,
    resolve_voice_cache_key,
};
pub use sampling::{sample_main_token_ras, sample_top_k_top_p};
pub use server::{
    AudioResponseFormat, FishDrama3Backend, MockTtsBackend, SynthesisInput, TtsBackend,
    TtsFactory, TtsRouterState, ValidatedSpeechRequest, build_tts_router, run_worker,
};
pub use tower::{CodebookTower, TowerAttention, TowerBlock, TowerGateUpProj, TowerLayer, TowerMlp};
pub use voice_cache::{
    CachedVoice, VoicePrefixCache, VoicePrefixSnapshot, compute_voice_cache_key,
};
