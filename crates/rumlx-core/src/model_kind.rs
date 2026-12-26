use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::memory::AdmissionError;

/// Inference modality kind and its deterministic port offset (`1..=6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    Llm,
    Image,
    Tts,
    Asr,
    Video,
    Restore,
}

impl ModelKind {
    /// All supported modalities in port-offset order.
    pub const ALL: [ModelKind; 6] = [
        ModelKind::Llm,
        ModelKind::Image,
        ModelKind::Tts,
        ModelKind::Asr,
        ModelKind::Video,
        ModelKind::Restore,
    ];

    /// Port offset relative to the control-plane serve port (`1..=6`).
    pub const fn port_offset(&self) -> u16 {
        match self {
            ModelKind::Llm => 1,
            ModelKind::Image => 2,
            ModelKind::Tts => 3,
            ModelKind::Asr => 4,
            ModelKind::Video => 5,
            ModelKind::Restore => 6,
        }
    }

    /// Default worker port when control plane runs on `:9000` (`9001..=9006`).
    pub const fn default_port(&self) -> u16 {
        9000 + self.port_offset()
    }

    /// Worker port derived from a custom control-plane port (`serve_port + offset`).
    pub const fn port_for_serve(&self, serve_port: u16) -> u16 {
        serve_port.saturating_add(self.port_offset())
    }

    /// Canonical lowercase string identifier.
    pub const fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Llm => "llm",
            ModelKind::Image => "image",
            ModelKind::Tts => "tts",
            ModelKind::Asr => "asr",
            ModelKind::Video => "video",
            ModelKind::Restore => "restore",
        }
    }

    /// Canonical fallback architecture associated with this modality (used for synthetic
    /// descriptors and mock workers when a directory has no explicit manifest).
    pub const fn default_arch(&self) -> ArchitectureId {
        match self {
            ModelKind::Llm => ArchitectureId::Qwen4Moe,
            ModelKind::Image => ArchitectureId::QwenImage21,
            ModelKind::Tts => ArchitectureId::FishDrama3,
            ModelKind::Asr => ArchitectureId::CohereAsrV2,
            ModelKind::Video => ArchitectureId::MiniMaxH3Fast,
            ModelKind::Restore => ArchitectureId::TopazStarLightPrecise,
        }
    }

    /// Baseline capabilities advertised for this modality when synthesized.
    pub fn default_capabilities(&self) -> ModelCapabilities {
        match self {
            ModelKind::Llm => ModelCapabilities {
                chat: true,
                vision_input: true,
                ..Default::default()
            },
            ModelKind::Image => ModelCapabilities {
                txt2img: true,
                img2img: true,
                ..Default::default()
            },
            ModelKind::Tts => ModelCapabilities {
                tts: true,
                voice_clone_requires_ref_text: true,
                ..Default::default()
            },
            ModelKind::Asr => ModelCapabilities {
                asr: true,
                word_timestamps: true,
                ..Default::default()
            },
            ModelKind::Video => ModelCapabilities {
                t2av: true,
                fl2va: true,
                ref2va: true,
                ..Default::default()
            },
            ModelKind::Restore => ModelCapabilities {
                video_restore: true,
                ..Default::default()
            },
        }
    }

    /// Primary HTTP inference route path served by this modality worker.
    pub const fn primary_endpoint(&self) -> &'static str {
        match self {
            ModelKind::Llm => "/v1/chat/completions",
            ModelKind::Image => "/v1/images/generations",
            ModelKind::Tts => "/v1/audio/speech",
            ModelKind::Asr => "/v1/audio/transcriptions",
            ModelKind::Video => "/v1/videos/generations",
            ModelKind::Restore => "/v1/restore/jobs",
        }
    }

    /// Returns `true` if this modality is strictly local loopback-only (never LAN-accessible).
    pub const fn is_local_only(&self) -> bool {
        matches!(self, ModelKind::Restore)
    }

    /// Returns the complete canonical [`ModalityMetadata`] descriptor for this modality.
    pub fn metadata(&self) -> ModalityMetadata {
        let (label, badge) = match self {
            ModelKind::Llm => ("LLM", "LLM"),
            ModelKind::Image => ("Image", "IMG"),
            ModelKind::Tts => ("TTS", "TTS"),
            ModelKind::Asr => ("ASR", "ASR"),
            ModelKind::Video => ("Video", "VID"),
            ModelKind::Restore => ("Restore", "SLP"),
        };
        ModalityMetadata {
            kind: *self,
            label,
            badge,
            port_offset: self.port_offset(),
            default_port: self.default_port(),
            default_arch: self.default_arch(),
            primary_endpoint: self.primary_endpoint(),
            local_only: self.is_local_only(),
        }
    }
}

/// Canonical per-modality metadata exported by `rumlx-core` to the Control Plane, CLI, and Web UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModalityMetadata {
    pub kind: ModelKind,
    pub label: &'static str,
    pub badge: &'static str,
    pub port_offset: u16,
    pub default_port: u16,
    pub default_arch: ArchitectureId,
    pub primary_endpoint: &'static str,
    pub local_only: bool,
}

impl fmt::Display for ModelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelKind {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "llm" => Ok(ModelKind::Llm),
            "image" => Ok(ModelKind::Image),
            "tts" => Ok(ModelKind::Tts),
            "asr" => Ok(ModelKind::Asr),
            "video" => Ok(ModelKind::Video),
            "restore" | "video_restore" => Ok(ModelKind::Restore),
            other => Err(CoreError::InvalidModelKind(other.to_string())),
        }
    }
}

/// Recognized model architecture families.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureId {
    // 7 modern single-machine LLM families
    Qwen4Moe,
    Qwen35,
    Inkling2Loop,
    InklingSmall,
    Glm4MoeHyV3,
    Gemma4,
    DeepSeekV41Flash,
    // Non-LLM multimodal engines
    QwenImage21,
    FishDrama3,
    CohereAsrV2,
    MiniMaxH3Fast,
    TopazStarLightPrecise,
    Unknown(String),
}

impl ArchitectureId {
    /// All 7 modern single-machine LLM architecture families supported by `rumlx`.
    pub fn all_modern_llm() -> [ArchitectureId; 7] {
        [
            ArchitectureId::Qwen4Moe,
            ArchitectureId::Qwen35,
            ArchitectureId::Inkling2Loop,
            ArchitectureId::InklingSmall,
            ArchitectureId::Glm4MoeHyV3,
            ArchitectureId::Gemma4,
            ArchitectureId::DeepSeekV41Flash,
        ]
    }

    /// Returns `true` if this architecture is one of the 7 supported modern LLM families.
    pub fn is_modern_llm(&self) -> bool {
        matches!(
            self,
            ArchitectureId::Qwen4Moe
                | ArchitectureId::Qwen35
                | ArchitectureId::Inkling2Loop
                | ArchitectureId::InklingSmall
                | ArchitectureId::Glm4MoeHyV3
                | ArchitectureId::Gemma4
                | ArchitectureId::DeepSeekV41Flash
        )
    }

    pub fn as_str(&self) -> &str {
        match self {
            ArchitectureId::Qwen4Moe => "qwen4_moe",
            ArchitectureId::Qwen35 => "qwen3_5",
            ArchitectureId::Inkling2Loop => "inkling2_loop",
            ArchitectureId::InklingSmall => "inkling_small",
            ArchitectureId::Glm4MoeHyV3 => "glm4_moe_hy_v3",
            ArchitectureId::Gemma4 => "gemma4",
            ArchitectureId::DeepSeekV41Flash => "deepseek_v41_flash",
            ArchitectureId::QwenImage21 => "qwen_image_21",
            ArchitectureId::FishDrama3 => "fish_drama3",
            ArchitectureId::CohereAsrV2 => "cohere_asr_v2",
            ArchitectureId::MiniMaxH3Fast => "minimax_h3_fast",
            ArchitectureId::TopazStarLightPrecise => "topaz_starlight_precise",
            ArchitectureId::Unknown(s) => s.as_str(),
        }
    }
}

impl fmt::Display for ArchitectureId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Advertised capabilities used to gate API routes and Web UI controls.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub chat: bool,
    pub vision_input: bool,
    pub txt2img: bool,
    pub img2img: bool,
    pub tts: bool,
    pub voice_clone_requires_ref_text: bool,
    pub asr: bool,
    pub word_timestamps: bool,
    pub t2av: bool,
    pub fl2va: bool,
    pub ref2va: bool,
    #[serde(default)]
    pub video_restore: bool,
}

/// Core error type shared across `rumlx` crates.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid model kind: {0}")]
    InvalidModelKind(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("memory admission denied: {0}")]
    Admission(#[from] AdmissionError),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("unsupported capability: {0}")]
    UnsupportedCapability(String),

    #[error("system query failed: {0}")]
    System(String),

    #[error("model not found: {0}")]
    NotFound(String),

    #[error("{0}")]
    Other(String),
}
