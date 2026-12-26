use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::discovery::ModelEntry;
use crate::memory::{GIB, HardwareProfile};
use crate::model_kind::{ArchitectureId, CoreError};

/// Default context window (256K tokens) shared across all modern text LLMs.
pub const DEFAULT_TEXT_MAX_CONTEXT: usize = 262_144;
/// Canonical default BF16 VAE decoder filename for `Topaz-StarLightPrecise`.
pub const TOPAZ_SLP_DEFAULT_DECODER: &str = "vae_decoder_bf16.safetensors";
/// Canonical default step cache mode for `Topaz-StarLightPrecise` (`tier2`).
pub const TOPAZ_SLP_DEFAULT_STEP_CACHE: &str = "tea_cache";

/// Canonical baseline inference parameters for a recognized model architecture before
/// checkpoint-specific discovery metadata, hardware scaling, or user overrides are applied.
pub fn arch_default_params(arch: &ArchitectureId) -> Value {
    match arch {
        ArchitectureId::Qwen4Moe => json!({
            "max_context": DEFAULT_TEXT_MAX_CONTEXT,
            "ple_mode": "ssd",
            "kv_cache_bits": 8,
            "num_draft_tokens": 3,
            "dflash_enabled": true,
            "temperature": 0.7,
            "top_p": 0.9,
        }),
        ArchitectureId::Qwen35
        | ArchitectureId::Inkling2Loop
        | ArchitectureId::InklingSmall
        | ArchitectureId::Glm4MoeHyV3
        | ArchitectureId::Gemma4 => json!({
            "max_context": DEFAULT_TEXT_MAX_CONTEXT,
            "kv_cache_bits": Value::Null,
            "temperature": 0.7,
            "top_p": 0.9,
        }),
        ArchitectureId::DeepSeekV41Flash => json!({
            "max_context": DEFAULT_TEXT_MAX_CONTEXT,
            "kv_cache_bits": Value::Null,
            "engram_mode": "ssd",
            "temperature": 0.7,
            "top_p": 0.9,
        }),
        ArchitectureId::QwenImage21 => json!({
            "width": 1024,
            "height": 1024,
            "steps": 40,
            "cfg_scale": 4.0,
            "text_encoder_policy": "unload_after_encode",
        }),
        ArchitectureId::FishDrama3 => json!({
            "temperature": 0.8,
            "top_p": 0.8,
            "repetition_penalty": 1.1,
            "max_new_tokens": 2048,
        }),
        ArchitectureId::CohereAsrV2 => json!({
            "language": "auto",
            "word_timestamps": true,
        }),
        ArchitectureId::MiniMaxH3Fast => json!({
            "width": 1280,
            "height": 720,
            "num_frames": 81,
            "steps": 4,
            "compute_mode": "mps_fp16",
            "residency": "adaptive_block_stream",
            "stream_text_encoder": true,
        }),
        ArchitectureId::TopazStarLightPrecise => json!({
            "block_residency": "resident",
            "precision": "bf16",
            "resolution_mode": "auto",
            "decoder": TOPAZ_SLP_DEFAULT_DECODER,
            "step_cache_mode": TOPAZ_SLP_DEFAULT_STEP_CACHE,
            "steps": 50,
            "cfg_scale": 7.5,
            "cfg_cache": false,
            "noise_scale": 0.25,
            "seed": 42,
            "shared_noise": false,
            "chunk_size": 9,
            "overlap": 3,
            "vae_split_size": 4,
        }),
        ArchitectureId::Unknown(_) => json!({}),
    }
}

/// Canonical parameter enum options exported by the Control Plane (`/api/system`) so
/// Web UI controls never hand-mirror Rust enum strings.
pub fn param_enums_schema() -> Value {
    json!({
        "ple_mode": ["auto", "in_ram", "ssd", "off"],
        "engram_mode": ["auto", "in_ram", "ssd"],
        "quantize": [4, 8, "none"],
        "kv_cache_bits": [4, 8],
        "text_encoder_policy": ["resident", "unload_after_encode", "ssd_layer_stream"],
        "transcript_mode": ["clean", "verbatim"],
        "compute_mode": ["metal4_nax_int8", "mps_fp16"],
        "residency": ["resident", "staged", "adaptive_block_stream"],
        "block_residency": ["resident", "streaming"],
        "precision": ["bf16", "q8_mixed"],
        "resolution_mode": ["auto", "480", "720"],
        "decoder": [
            "vae_decoder_bf16.safetensors",
            "vae_decoder_m05_bf16.safetensors",
            "vae_decoder_m10_bf16.safetensors"
        ],
        "step_cache_mode": [
            "off",
            "fb_cache",
            "taylor_seer",
            "tea_cache",
            "mag_cache",
            "velocity_guard"
        ],
    })
}

/// Optional static user configuration file `<data_dir>/models.toml`, layered beneath
/// `<data_dir>/state.json` and explicit CLI overrides.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelsToml {
    #[serde(default)]
    pub models_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
}

/// Loads `<data_dir>/models.toml` if present, returning [`ModelsToml::default()`] on
/// missing or unreadable files (logging a warning on parse failure).
pub fn load_models_toml(data_dir: &Path) -> ModelsToml {
    let path = data_dir.join("models.toml");
    let Ok(raw) = fs::read_to_string(&path) else {
        return ModelsToml::default();
    };
    match toml::from_str::<ModelsToml>(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("warning: failed to parse {}: {err}", path.display());
            ModelsToml::default()
        }
    }
}

/// Merges and deduplicates model scan directories across CLI flags, `state.json`, and
/// `models.toml` in priority order (`cli_dirs` → `persisted.models_dirs` → `toml_cfg.models_dirs`).
pub fn collect_scan_dirs(
    cli_dirs: &[PathBuf],
    persisted: &PersistedState,
    toml_cfg: &ModelsToml,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for dir in cli_dirs
        .iter()
        .chain(persisted.models_dirs.iter())
        .chain(toml_cfg.models_dirs.iter())
    {
        if !dirs.contains(dir) {
            dirs.push(dir.clone());
        }
    }
    dirs
}

/// Persisted user configuration stored at `~/.config/rumlx/state.json`
/// (or `<data-dir>/state.json`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PersistedState {
    #[serde(default)]
    pub model_params: BTreeMap<String, Value>,
    #[serde(default)]
    pub models_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
}

/// Atomic file-backed persistence for [`PersistedState`].
#[derive(Debug, Clone)]
pub struct StateStore {
    path: PathBuf,
}

impl StateStore {
    /// Returns the default user data directory (`~/.config/rumlx`).
    pub fn default_data_dir() -> PathBuf {
        if let Some(home) = std::env::var_os("HOME") {
            PathBuf::from(home).join(".config").join("rumlx")
        } else {
            PathBuf::from(".rumlx")
        }
    }

    /// Creates a store backed by `~/.config/rumlx/state.json`.
    pub fn default_store() -> Self {
        Self::from_data_dir(Self::default_data_dir())
    }

    /// Creates a store backed by `<data_dir>/state.json`.
    pub fn from_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            path: data_dir.into().join("state.json"),
        }
    }

    /// Creates a store backed by an explicit `state.json` file path.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Returns the backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Loads persisted state, returning `PersistedState::default()` if the file
    /// does not exist yet.
    pub fn load(&self) -> Result<PersistedState, CoreError> {
        if !self.path.exists() {
            return Ok(PersistedState::default());
        }
        let bytes = fs::read(&self.path)?;
        let state = serde_json::from_slice(&bytes)?;
        Ok(state)
    }

    /// Atomically writes `state` to disk via a sibling temporary file and rename.
    pub fn save(&self, state: &PersistedState) -> Result<(), CoreError> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let payload = serde_json::to_vec_pretty(state)?;
        let tmp_name = format!(
            ".{}.tmp.{}",
            self.path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("state.json"),
            std::process::id()
        );
        let tmp_path = self.path.with_file_name(tmp_name);
        fs::write(&tmp_path, payload)?;
        fs::rename(&tmp_path, &self.path)?;
        Ok(())
    }
}

/// Merges optional user parameter overrides onto a default JSON object.
pub fn merge_params(defaults: &Value, overrides: Option<&Value>) -> Value {
    match (defaults, overrides) {
        (Value::Object(base), Some(Value::Object(over))) => {
            let mut merged = base.clone();
            for (k, v) in over {
                merged.insert(k.clone(), v.clone());
            }
            Value::Object(merged)
        }
        (_, Some(other)) if !other.is_null() => other.clone(),
        (base, _) => base.clone(),
    }
}

/// Derives hardware-adaptive default parameters for a discovered model on `hw`.
pub fn hardware_default_params(entry: &ModelEntry, hw: &HardwareProfile) -> Value {
    let mut base = entry.default_params.clone();
    let Some(obj) = base.as_object_mut() else {
        return base;
    };

    match entry.arch {
        ArchitectureId::Qwen4Moe => {
            let is_gguf_ssd_ple = obj
                .get("has_ssd_streaming_ple")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    crate::gguf_meta::GgufMetadataIndex::open_dir_or_file(&entry.path)
                        .ok()
                        .is_some_and(|idx| {
                            idx.tensors.iter().any(|t| {
                                crate::gguf_meta::classify_tensor(t)
                                    == crate::gguf_meta::GgufTensorClass::SsdStreamingRows
                            })
                        })
                });
            let ple_mode = if is_gguf_ssd_ple {
                // Keep GGUF `SsdStreamingRows` PLE (e.g. Flash-Next 26.822 GiB) on SSD
                // with 237 MiB `SsdPleRowCache` even on 128 GB M5 Max (wired limit >= 64 GiB).
                "ssd"
            } else if hw.metal_wired_limit_bytes >= 64 * GIB {
                "in_ram"
            } else {
                "ssd"
            };
            obj.insert("ple_mode".into(), json!(ple_mode));
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
        }
        ArchitectureId::Qwen35 => {
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
            // Qwen3.5 uses full-precision BF16/FP16 KvCache (never advertise fake KV quantization).
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::Inkling2Loop => {
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::InklingSmall => {
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::Glm4MoeHyV3 => {
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::Gemma4 => {
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::DeepSeekV41Flash => {
            let engram_mode = if hw.metal_wired_limit_bytes >= 96 * GIB {
                "auto"
            } else {
                "ssd"
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(DEFAULT_TEXT_MAX_CONTEXT));
            obj.insert("kv_cache_bits".into(), Value::Null);
            obj.insert("engram_mode".into(), json!(engram_mode));
        }
        ArchitectureId::QwenImage21 => {
            let text_enc_policy = if hw.total_ram_bytes >= 48 * GIB {
                "resident"
            } else if hw.total_ram_bytes >= 32 * GIB {
                "unload_after_encode"
            } else {
                "ssd_layer_stream"
            };
            obj.insert("text_encoder_policy".into(), json!(text_enc_policy));
        }
        ArchitectureId::MiniMaxH3Fast => {
            let compute_mode = if hw.has_metal4_nax {
                "metal4_nax_int8"
            } else {
                "mps_fp16"
            };
            let residency = if hw.has_metal4_nax && hw.total_ram_bytes >= 48 * GIB {
                "resident"
            } else if hw.has_metal4_nax && hw.total_ram_bytes >= 32 * GIB {
                "staged"
            } else {
                "adaptive_block_stream"
            };
            obj.insert("compute_mode".into(), json!(compute_mode));
            obj.insert("residency".into(), json!(residency));
            obj.insert("stream_text_encoder".into(), json!(true));
            if hw.total_ram_bytes <= 24 * GIB {
                obj.insert("width".into(), json!(640));
                obj.insert("height".into(), json!(384));
                obj.insert("num_frames".into(), json!(33));
            }
        }
        ArchitectureId::TopazStarLightPrecise => {
            let defaults = arch_default_params(&ArchitectureId::TopazStarLightPrecise);
            if let Some(def_obj) = defaults.as_object() {
                for (k, v) in def_obj {
                    obj.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            let block_residency = if hw.total_ram_bytes >= 24 * GIB {
                "resident"
            } else {
                "streaming"
            };
            obj.insert("block_residency".into(), json!(block_residency));
            obj.insert("precision".into(), json!("bf16"));
        }
        ArchitectureId::FishDrama3 | ArchitectureId::CohereAsrV2 | ArchitectureId::Unknown(_) => {}
    }

    base
}
