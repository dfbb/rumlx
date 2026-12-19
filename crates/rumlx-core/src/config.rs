use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::discovery::ModelEntry;
use crate::memory::{GIB, HardwareProfile};
use crate::model_kind::{ArchitectureId, CoreError};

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
        }
        ArchitectureId::Qwen35 => {
            let max_ctx: u64 = if hw.total_ram_bytes >= 48 * GIB {
                32768
            } else {
                16384
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(max_ctx));
            // Qwen3.5 uses full-precision BF16/FP16 KvCache (never advertise fake KV quantization).
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::Inkling2Loop => {
            let max_ctx: u64 = if hw.total_ram_bytes >= 36 * GIB {
                32768
            } else {
                16384
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(max_ctx));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::InklingSmall => {
            let max_ctx: u64 = if hw.total_ram_bytes >= 24 * GIB {
                32768
            } else {
                16384
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(max_ctx));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::Glm4MoeHyV3 => {
            let max_ctx: u64 = if hw.total_ram_bytes >= 48 * GIB {
                32768
            } else {
                16384
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(max_ctx));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::Gemma4 => {
            let max_ctx: u64 = if hw.total_ram_bytes >= 36 * GIB {
                32768
            } else {
                16384
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(max_ctx));
            obj.insert("kv_cache_bits".into(), Value::Null);
        }
        ArchitectureId::DeepSeekV41Flash => {
            let max_ctx: u64 = if hw.total_ram_bytes >= 64 * GIB {
                32768
            } else {
                16384
            };
            let engram_mode = if hw.metal_wired_limit_bytes >= 96 * GIB {
                "auto"
            } else {
                "ssd"
            };
            obj.entry("max_context".to_string())
                .or_insert_with(|| json!(max_ctx));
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
            let block_residency = if hw.total_ram_bytes >= 24 * GIB {
                "resident"
            } else {
                "streaming"
            };
            obj.insert("block_residency".into(), json!(block_residency));
            obj.insert("precision".into(), json!("bf16"));
            obj.entry("resolution_mode".to_string())
                .or_insert_with(|| json!("auto"));
            obj.entry("decoder".to_string())
                .or_insert_with(|| json!("vae_decoder_bf16.safetensors"));
            obj.entry("step_cache_mode".to_string())
                .or_insert_with(|| json!("tea_cache"));
            obj.entry("steps".to_string()).or_insert_with(|| json!(50));
            obj.entry("cfg_scale".to_string())
                .or_insert_with(|| json!(7.5));
            obj.entry("cfg_cache".to_string())
                .or_insert_with(|| json!(false));
            obj.entry("noise_scale".to_string())
                .or_insert_with(|| json!(0.25));
            obj.entry("seed".to_string()).or_insert_with(|| json!(42));
            obj.entry("shared_noise".to_string())
                .or_insert_with(|| json!(false));
            obj.entry("chunk_size".to_string())
                .or_insert_with(|| json!(9));
            obj.entry("overlap".to_string()).or_insert_with(|| json!(3));
            obj.entry("vae_split_size".to_string())
                .or_insert_with(|| json!(4));
        }
        ArchitectureId::FishDrama3 | ArchitectureId::CohereAsrV2 | ArchitectureId::Unknown(_) => {}
    }

    base
}
