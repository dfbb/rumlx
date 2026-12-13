use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::model_kind::{ArchitectureId, CoreError, ModelCapabilities, ModelKind};

/// Discovered local model directory metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub kind: ModelKind,
    pub arch: ArchitectureId,
    pub capabilities: ModelCapabilities,
    /// Informational on-disk size only — never used as runtime RAM budget.
    pub disk_bytes: u64,
    pub default_params: Value,
}

/// Scans 1-level subdirectories of each directory in `dirs` for recognized models.
///
/// Inspects `modular_model_index.json`, `model_index.json`, `config.json`,
/// `fastvideo_inference.json`, and `transformer_ref/` to derive exact
/// [`ModelKind`], [`ArchitectureId`], [`ModelCapabilities`], and defaults.
pub fn discover_models(dirs: &[PathBuf]) -> Result<Vec<ModelEntry>, CoreError> {
    let mut entries = Vec::new();
    let mut used_ids = HashSet::new();

    for root in dirs {
        if !root.exists() {
            continue;
        }
        if !root.is_dir() {
            continue;
        }

        let read_dir = fs::read_dir(root)?;
        let mut subdirs: Vec<PathBuf> = Vec::new();
        for item in read_dir {
            let item = match item {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let path = item.path();
            let file_name = item.file_name();
            if file_name.to_string_lossy().starts_with('.') {
                continue;
            }
            if path.is_dir() {
                subdirs.push(path);
            }
        }
        subdirs.sort();

        for subdir in subdirs {
            if let Some(mut entry) = inspect_model_dir(&subdir)? {
                let base_id = entry.id.clone();
                let mut candidate_id = base_id.clone();
                let mut suffix = 2usize;
                while !used_ids.insert(candidate_id.clone()) {
                    candidate_id = format!("{base_id}-{suffix}");
                    suffix += 1;
                }
                entry.id = candidate_id;
                entries.push(entry);
            }
        }
    }

    entries.sort_by(|a, b| {
        a.kind
            .port_offset()
            .cmp(&b.kind.port_offset())
            .then_with(|| a.name.cmp(&b.name))
    });

    Ok(entries)
}

/// Inspects a single model directory and returns `Ok(Some(ModelEntry))` if it
/// contains a recognizable model manifest (`modular_model_index.json`,
/// `model_index.json`, or `config.json`).
pub fn inspect_model_dir(dir: &Path) -> Result<Option<ModelEntry>, CoreError> {
    if !dir.is_dir() {
        return Ok(None);
    }

    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let id = sanitize_model_id(&name);

    // 1. Diffusers modular pipeline (`modular_model_index.json`), e.g. FastVideo-FastH3 / MiniMax-H3
    let modular_index_path = dir.join("modular_model_index.json");
    if modular_index_path.is_file()
        && let Some(val) = read_json_optional(&modular_index_path)
        && let Some((kind, arch, capabilities, default_params)) =
            classify_modular_or_diffusers(dir, &val)
    {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return Ok(Some(ModelEntry {
            id,
            name,
            path: dir.to_path_buf(),
            kind,
            arch,
            capabilities,
            disk_bytes,
            default_params,
        }));
    }

    // 2. Standard diffusers pipeline (`model_index.json`), e.g. Qwen-Image-2.1-Turbo
    let model_index_path = dir.join("model_index.json");
    if model_index_path.is_file()
        && let Some(val) = read_json_optional(&model_index_path)
        && let Some((kind, arch, capabilities, default_params)) =
            classify_modular_or_diffusers(dir, &val)
    {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return Ok(Some(ModelEntry {
            id,
            name,
            path: dir.to_path_buf(),
            kind,
            arch,
            capabilities,
            disk_bytes,
            default_params,
        }));
    }

    // 3. Transformers / MLX checkpoint (`config.json`), e.g. Qwen4, Fish Drama 3, Cohere ASR v2
    let config_path = dir.join("config.json");
    if config_path.is_file()
        && let Some(val) = read_json_optional(&config_path)
        && let Some((kind, arch, capabilities, default_params)) = classify_config_json(&val)
    {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return Ok(Some(ModelEntry {
            id,
            name,
            path: dir.to_path_buf(),
            kind,
            arch,
            capabilities,
            disk_bytes,
            default_params,
        }));
    }

    Ok(None)
}

fn classify_modular_or_diffusers(
    dir: &Path,
    index: &Value,
) -> Option<(ModelKind, ArchitectureId, ModelCapabilities, Value)> {
    let class_name = index
        .get("_class_name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let blocks_class = index
        .get("_blocks_class_name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let transformer_class = index
        .get("transformer")
        .and_then(Value::as_array)
        .and_then(|arr| arr.get(1))
        .and_then(Value::as_str)
        .unwrap_or_default();

    // MiniMax-H3 / FastVideo-FastH3 video pipeline
    if class_name.contains("MiniMaxH3")
        || blocks_class.contains("MiniMaxH3")
        || transformer_class.contains("MiniMaxH3")
    {
        let has_transformer_ref = dir.join("transformer_ref").is_dir();
        let fastvideo = read_json_optional(&dir.join("fastvideo_inference.json"));

        let task = fastvideo
            .as_ref()
            .and_then(|v| v.get("task"))
            .and_then(Value::as_str);
        let vsa_tile_size = fastvideo
            .as_ref()
            .and_then(|v| v.get("vsa_tile_size"))
            .and_then(Value::as_u64)
            .unwrap_or(64);
        let vsa_sparsity = fastvideo
            .as_ref()
            .and_then(|v| v.get("vsa_sparsity"))
            .and_then(Value::as_f64)
            .unwrap_or(0.9);
        let steps = fastvideo
            .as_ref()
            .and_then(|v| v.get("dmd_denoising_steps"))
            .and_then(Value::as_array)
            .map(|a| a.len() as u64)
            .unwrap_or(4);

        let capabilities = ModelCapabilities {
            t2av: true,
            ref2va: has_transformer_ref,
            fl2va: has_transformer_ref || task == Some("fl2va"),
            ..Default::default()
        };

        let default_params = json!({
            "width": 768,
            "height": 448,
            "num_frames": 49,
            "steps": steps,
            "fps": 16,
            "vsa_tile_size": vsa_tile_size,
            "vsa_sparsity": vsa_sparsity,
            "stream_text_encoder": true,
        });

        return Some((
            ModelKind::Video,
            ArchitectureId::MiniMaxH3Fast,
            capabilities,
            default_params,
        ));
    }

    // Qwen-Image-2.1 / Qwen-Image-2.1-Turbo
    if class_name.contains("QwenImage21") || transformer_class.contains("QwenImage21") {
        let is_turbo = index
            .get("sample_sigmas")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());

        let capabilities = ModelCapabilities {
            txt2img: true,
            img2img: true,
            ..Default::default()
        };

        let default_params = json!({
            "quantize": 4,
            "steps": if is_turbo { 4 } else { 28 },
            "guidance": if is_turbo { 1.0 } else { 4.0 },
            "width": 1024,
            "height": 1024,
            "is_turbo": is_turbo,
        });

        return Some((
            ModelKind::Image,
            ArchitectureId::QwenImage21,
            capabilities,
            default_params,
        ));
    }

    if !class_name.is_empty() {
        let lower = class_name.to_ascii_lowercase();
        let (kind, capabilities) = if lower.contains("video") {
            (
                ModelKind::Video,
                ModelCapabilities {
                    t2av: true,
                    ..Default::default()
                },
            )
        } else {
            (
                ModelKind::Image,
                ModelCapabilities {
                    txt2img: true,
                    img2img: true,
                    ..Default::default()
                },
            )
        };
        return Some((
            kind,
            ArchitectureId::Unknown(class_name.to_string()),
            capabilities,
            json!({}),
        ));
    }

    None
}

fn classify_config_json(
    cfg: &Value,
) -> Option<(ModelKind, ArchitectureId, ModelCapabilities, Value)> {
    let model_type = cfg
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let model_type_lower = model_type.to_ascii_lowercase();

    let architectures: Vec<&str> = cfg
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let has_arch = |needle: &str| architectures.iter().any(|a| a.eq_ignore_ascii_case(needle));

    // 1. Qwen4 MoE (LLM)
    if model_type_lower == "qwen4_moe" || has_arch("Qwen4MoeForConditionalGeneration") {
        let vision_input = cfg.get("vision_config").is_some_and(|v| !v.is_null());
        let capabilities = ModelCapabilities {
            chat: true,
            vision_input,
            ..Default::default()
        };
        let default_params = json!({
            "language_only": false,
            "ple_mode": "auto",
            "max_context": 32768,
            "enable_mtp": true,
            "kv_cache_bits": null,
        });
        return Some((
            ModelKind::Llm,
            ArchitectureId::Qwen4Moe,
            capabilities,
            default_params,
        ));
    }

    // 2. Fish Audio Drama 3 (TTS)
    if model_type_lower == "fish_drama3" || has_arch("FishOmniModel") {
        let capabilities = ModelCapabilities {
            tts: true,
            voice_clone_requires_ref_text: true,
            ..Default::default()
        };
        let default_params = json!({
            "temperature": 0.7,
            "top_p": 0.8,
            "decode_frames": 64,
            "voice_cache_size": 4,
        });
        return Some((
            ModelKind::Tts,
            ArchitectureId::FishDrama3,
            capabilities,
            default_params,
        ));
    }

    // 3. Cohere Transcribe 2.0 (ASR)
    if model_type_lower == "cohere_asr_v2" || has_arch("CohereAsrV2ForConditionalGeneration") {
        let word_timestamps = cfg
            .get("alignment_head_config")
            .is_some_and(|v| !v.is_null());
        let capabilities = ModelCapabilities {
            asr: true,
            word_timestamps,
            ..Default::default()
        };
        let default_params = json!({
            "language": "auto",
            "transcript_mode": "clean",
            "word_timestamps": false,
        });
        return Some((
            ModelKind::Asr,
            ArchitectureId::CohereAsrV2,
            capabilities,
            default_params,
        ));
    }

    // 4. Generic fallback for other valid HuggingFace/MLX checkpoints
    let tag = if !model_type.is_empty() {
        model_type.to_string()
    } else {
        (*architectures.first()?).to_string()
    };

    let tag_lower = tag.to_ascii_lowercase();
    if tag_lower.contains("asr")
        || tag_lower.contains("whisper")
        || tag_lower.contains("transcribe")
    {
        return Some((
            ModelKind::Asr,
            ArchitectureId::Unknown(tag),
            ModelCapabilities {
                asr: true,
                ..Default::default()
            },
            json!({}),
        ));
    }
    if tag_lower.contains("tts") || tag_lower.contains("speech") {
        return Some((
            ModelKind::Tts,
            ArchitectureId::Unknown(tag),
            ModelCapabilities {
                tts: true,
                ..Default::default()
            },
            json!({}),
        ));
    }

    let vision_input = cfg.get("vision_config").is_some_and(|v| !v.is_null());
    Some((
        ModelKind::Llm,
        ArchitectureId::Unknown(tag),
        ModelCapabilities {
            chat: true,
            vision_input,
            ..Default::default()
        },
        json!({}),
    ))
}

fn read_json_optional(path: &Path) -> Option<Value> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn sanitize_model_id(name: &str) -> String {
    let sanitized: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "model".to_string()
    } else {
        sanitized
    }
}

fn compute_dir_disk_bytes(root: &Path) -> u64 {
    let mut total: u64 = 0;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for item in entries.flatten() {
            let Ok(ft) = item.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if !item.file_name().to_string_lossy().starts_with('.') {
                    stack.push(item.path());
                }
            } else if ft.is_file()
                && let Ok(meta) = item.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}
