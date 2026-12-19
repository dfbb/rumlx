use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::gguf_meta::{GgufMetadataIndex, GgufTensorClass, classify_tensor};
use crate::memory::GIB;
use crate::model_kind::{ArchitectureId, CoreError, ModelCapabilities, ModelKind};

/// Maximum single-machine layer ceiling for `deepseek_v41` Flash checkpoints.
const DEEPSEEK_V41_FLASH_MAX_LAYERS: u64 = 40;
/// Maximum single-machine hidden size ceiling for `deepseek_v41` Flash checkpoints.
const DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE: u64 = 5120;
/// Maximum non-Engram quantized resident on-disk weight ceiling for `deepseek_v41` Flash (320 GiB).
const DEEPSEEK_V41_FLASH_MAX_DISK_BYTES: u64 = 320 * GIB;
/// Maximum unquantized BF16 footprint ceiling for single-machine `deepseek_v41` Flash (180 GiB).
const DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES: u64 = 180 * GIB;
/// Maximum estimated MoE parameter count for single-machine `deepseek_v41` Flash (`560B`,
/// admitting real 40L×5120×384E×2304 = 543.6B Flash while rejecting >560B flagship).
const DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS: u128 = 560_000_000_000;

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

/// Diagnostic reason why a candidate directory or `.gguf` file was rejected by Discovery v2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "category", rename_all = "snake_case")]
pub enum DiscoveryRejection {
    /// Draft, assistant, hidden, or tokenizer-auxiliary directory (not a standalone model).
    DraftOrAuxiliary { reason: String },
    /// Legacy / out-of-scope architecture explicitly rejected by v2 modern-family policy.
    LegacyArchitecture { model_type: String, reason: String },
    /// Oversized multi-node checkpoint (e.g. non-Flash full DeepSeek-V4.1) exceeding single-machine limits.
    OversizedNonSingleMachine { model_type: String, reason: String },
    /// Directory or file contains no recognizable model manifest or uses an unsupported format.
    Unrecognized { reason: String },
}

impl DiscoveryRejection {
    pub fn reason(&self) -> &str {
        match self {
            Self::DraftOrAuxiliary { reason }
            | Self::LegacyArchitecture { reason, .. }
            | Self::OversizedNonSingleMachine { reason, .. }
            | Self::Unrecognized { reason } => reason.as_str(),
        }
    }
}

impl fmt::Display for DiscoveryRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DraftOrAuxiliary { reason } => write!(f, "draft/auxiliary skipped: {reason}"),
            Self::LegacyArchitecture { model_type, reason } => {
                write!(f, "legacy architecture `{model_type}` rejected: {reason}")
            }
            Self::OversizedNonSingleMachine { model_type, reason } => {
                write!(f, "oversized non-single-machine `{model_type}` rejected: {reason}")
            }
            Self::Unrecognized { reason } => write!(f, "unrecognized model path: {reason}"),
        }
    }
}

/// Result of inspecting a single candidate model directory or `.gguf` file.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelInspection {
    Recognized(ModelEntry),
    Rejected(DiscoveryRejection),
}

impl ModelInspection {
    pub fn into_entry(self) -> Option<ModelEntry> {
        match self {
            Self::Recognized(entry) => Some(entry),
            Self::Rejected(_) => None,
        }
    }

    pub fn rejection(&self) -> Option<&DiscoveryRejection> {
        match self {
            Self::Recognized(_) => None,
            Self::Rejected(r) => Some(r),
        }
    }
}

/// Scans up to 2-level nested subdirectories (and direct `.gguf` files) of each directory
/// in `dirs` for recognized models.
///
/// Discovery v2 capabilities:
/// - Inspects `modular_model_index.json`, `model_index.json`, `config.json` (including
///   `text_config.model_type`, `hy_v3_source`, `omlx_oqh`, `quantization`/`quantization_config`),
///   and single/split GGUF bundles + `mmproj` via [`crate::gguf_meta`].
/// - Supports 2-level nested weight directories (e.g.,
///   `Hy-MT3-30B-A3B-abliterated-MLX/Hy-MT3-30B-A3B-abliterated-MLX-22GB`), setting `path`
///   to the actual weights directory without ever recursing into already-recognized top-level
///   model directories (protecting nested drafters like `Qwen4-35B-A3B-DFlash2`).
/// - Filters draft/auxiliary/hidden directories (`*_mtp`, `*_assistant`, `*dflash*`,
///   `dflash_config`, `DFlash2DraftModel`, `tokenizer-compat`, `.hfd`).
/// - Explicitly rejects legacy architectures (`qwen2`, `qwen3`, `deepseek_v3`, `gemma3`, etc.)
///   and oversized non-Flash multi-node checkpoints (e.g., `deepseek_v41` with `> 40` layers).
pub fn discover_models(dirs: &[PathBuf]) -> Result<Vec<ModelEntry>, CoreError> {
    let mut entries = Vec::new();
    let mut used_ids = HashSet::new();

    for root in dirs {
        if !root.exists() || !root.is_dir() {
            continue;
        }

        let (subdirs, direct_ggufs) = list_candidate_children(root)?;

        for subdir in subdirs {
            let parent_name = dir_display_name(&subdir);
            if is_draft_or_auxiliary_dir_name(&parent_name).is_some() {
                continue;
            }

            match inspect_model_dir_shallow(&subdir)? {
                ModelInspection::Recognized(entry) => {
                    // Recognized at level 1: NEVER recurse into its children (protects nested
                    // drafters such as `Qwen4-35B-A3B-DFlash2` or diffusers `text_encoder`).
                    push_unique_entry(&mut entries, &mut used_ids, entry);
                }
                ModelInspection::Rejected(
                    DiscoveryRejection::DraftOrAuxiliary { .. }
                    | DiscoveryRejection::LegacyArchitecture { .. }
                    | DiscoveryRejection::OversizedNonSingleMachine { .. },
                ) => {
                    // Explicitly rejected at level 1: do not descend.
                }
                ModelInspection::Rejected(DiscoveryRejection::Unrecognized { .. }) => {
                    // Level-2 nested container scan (e.g. `Hy-MT3-30B-A3B-abliterated-MLX/Hy-MT3-30B-A3B-abliterated-MLX-22GB`).
                    let nested = discover_level2_children(&subdir, &parent_name)?;
                    for entry in nested {
                        push_unique_entry(&mut entries, &mut used_ids, entry);
                    }
                }
            }
        }

        let mut seen_gguf_roots: HashSet<String> = HashSet::new();
        for gguf_path in direct_ggufs {
            if let ModelInspection::Recognized(entry) = inspect_model_dir_shallow(&gguf_path)?
                && seen_gguf_roots.insert(entry.name.clone())
            {
                push_unique_entry(&mut entries, &mut used_ids, entry);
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

/// Inspects a single model directory (including 2-level single-model wrapper directories)
/// or single `.gguf` file and returns `Ok(Some(ModelEntry))` if recognized, or `Ok(None)`
/// if rejected or unrecognized.
pub fn inspect_model_dir(dir: &Path) -> Result<Option<ModelEntry>, CoreError> {
    Ok(inspect_model_dir_with_reason(dir)?.into_entry())
}

/// Diagnostic inspection returning either [`ModelInspection::Recognized`] or a typed
/// [`ModelInspection::Rejected`] reason (`DraftOrAuxiliary`, `LegacyArchitecture`,
/// `OversizedNonSingleMachine`, or `Unrecognized`).
pub fn inspect_model_dir_with_reason(dir: &Path) -> Result<ModelInspection, CoreError> {
    let shallow = inspect_model_dir_shallow(dir)?;
    if matches!(shallow, ModelInspection::Recognized(_)) {
        return Ok(shallow);
    }
    if !matches!(
        shallow,
        ModelInspection::Rejected(DiscoveryRejection::Unrecognized { .. })
    ) || !dir.is_dir()
    {
        return Ok(shallow);
    }

    // Attempt 2-level container resolution when `dir` itself holds no top-level manifest.
    let parent_name = dir_display_name(dir);
    let (child_dirs, child_ggufs) = list_candidate_children(dir)?;
    let mut recognized = Vec::new();
    let mut notable_rejection: Option<DiscoveryRejection> = None;

    for child in child_dirs {
        let cname = dir_display_name(&child);
        if is_draft_or_auxiliary_dir_name(&cname).is_some() {
            continue;
        }
        match inspect_model_dir_shallow(&child)? {
            ModelInspection::Recognized(entry) => recognized.push(entry),
            ModelInspection::Rejected(rej @ DiscoveryRejection::LegacyArchitecture { .. })
            | ModelInspection::Rejected(
                rej @ DiscoveryRejection::OversizedNonSingleMachine { .. },
            ) => {
                if notable_rejection.is_none() {
                    notable_rejection = Some(rej);
                }
            }
            ModelInspection::Rejected(_) => {}
        }
    }
    if recognized.is_empty() {
        let mut seen_gguf_names = HashSet::new();
        for gguf in child_ggufs {
            if let ModelInspection::Recognized(entry) = inspect_model_dir_shallow(&gguf)?
                && seen_gguf_names.insert(entry.name.clone())
            {
                recognized.push(entry);
            }
        }
    }

    if recognized.len() == 1 {
        let mut entry = recognized.pop().unwrap();
        let resolved_name = resolve_nested_model_name(&parent_name, &entry.name, true);
        entry.id = sanitize_model_id(&resolved_name);
        entry.name = resolved_name;
        return Ok(ModelInspection::Recognized(entry));
    }

    if recognized.len() > 1 {
        return Ok(ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
            reason: format!(
                "directory `{}` contains {} nested models; pass a specific child directory instead",
                dir.display(),
                recognized.len()
            ),
        }));
    }

    if let Some(rej) = notable_rejection {
        return Ok(ModelInspection::Rejected(rej));
    }

    Ok(shallow)
}

fn push_unique_entry(
    entries: &mut Vec<ModelEntry>,
    used_ids: &mut HashSet<String>,
    mut entry: ModelEntry,
) {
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

fn list_candidate_children(dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), CoreError> {
    let read_dir = fs::read_dir(dir)?;
    let mut subdirs: Vec<PathBuf> = Vec::new();
    let mut direct_ggufs: Vec<PathBuf> = Vec::new();
    for item in read_dir {
        let item = match item {
            Ok(entry) => entry,
            Err(_) => continue,
        };
        let path = item.path();
        let file_name = item.file_name();
        let name_lossy = file_name.to_string_lossy();
        if name_lossy.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            subdirs.push(path);
        } else if path.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            && !is_auxiliary_gguf_filename(&name_lossy)
        {
            direct_ggufs.push(path);
        }
    }
    subdirs.sort();
    direct_ggufs.sort();
    Ok((subdirs, direct_ggufs))
}

fn discover_level2_children(
    parent_dir: &Path,
    parent_name: &str,
) -> Result<Vec<ModelEntry>, CoreError> {
    let (child_dirs, child_ggufs) = list_candidate_children(parent_dir)?;
    let mut recognized = Vec::new();

    for child in child_dirs {
        let cname = dir_display_name(&child);
        if is_draft_or_auxiliary_dir_name(&cname).is_some() {
            continue;
        }
        if let ModelInspection::Recognized(entry) = inspect_model_dir_shallow(&child)? {
            recognized.push(entry);
        }
    }

    let mut seen_gguf_names = HashSet::new();
    for gguf in child_ggufs {
        if let ModelInspection::Recognized(entry) = inspect_model_dir_shallow(&gguf)?
            && seen_gguf_names.insert(entry.name.clone())
        {
            recognized.push(entry);
        }
    }

    let single = recognized.len() == 1;
    for entry in &mut recognized {
        let resolved_name = resolve_nested_model_name(parent_name, &entry.name, single);
        entry.id = sanitize_model_id(&resolved_name);
        entry.name = resolved_name;
    }

    Ok(recognized)
}

fn resolve_nested_model_name(parent_name: &str, child_name: &str, is_single_child: bool) -> String {
    let parent_lower = parent_name.to_ascii_lowercase();
    let child_lower = child_name.to_ascii_lowercase();
    let child_is_generic = matches!(
        child_lower.as_str(),
        "weights" | "model" | "mlx" | "checkpoint" | "safetensors" | "gguf"
    );

    if is_single_child {
        if child_lower == parent_lower
            || child_lower.starts_with(&parent_lower)
            || child_is_generic
        {
            parent_name.to_string()
        } else {
            child_name.to_string()
        }
    } else if child_lower.starts_with(&parent_lower) {
        child_name.to_string()
    } else {
        format!("{parent_name}/{child_name}")
    }
}

fn dir_display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

fn is_auxiliary_gguf_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mmproj")
        || lower.contains("mmproj-")
        || lower.starts_with("imatrix")
        || lower.starts_with("mtp-")
        || lower.starts_with("mtp_")
}

/// Checks directory naming conventions for hidden, tokenizer-compat, or draft/assistant folders.
///
/// NOTE: Carefully distinguishes `_mtp` draft directories (rejected) from `-mtp` main model
/// directories such as `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` (allowed).
fn is_draft_or_auxiliary_dir_name(name: &str) -> Option<String> {
    if name.starts_with('.') {
        return Some(format!("hidden directory `{name}`"));
    }
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "tokenizer-compat" | "tokenizer_compat" | "alignment_tokenizer" | "assets"
    ) {
        return Some(format!("auxiliary directory `{name}`"));
    }
    if lower.ends_with("_mtp") || lower.starts_with("mtp_") || lower.starts_with("mtp-") {
        return Some(format!("MTP draft directory `{name}`"));
    }
    if lower.ends_with("_assistant") || lower.ends_with("-assistant") || lower == "assistant" {
        return Some(format!("assistant drafter directory `{name}`"));
    }
    if lower.contains("dflash") {
        return Some(format!("DFlash drafter directory `{name}`"));
    }
    None
}

fn is_draft_or_auxiliary_config(cfg: &Value) -> Option<String> {
    if cfg.get("dflash_config").is_some_and(|v| !v.is_null()) {
        return Some("config contains `dflash_config` (DFlash auxiliary drafter)".into());
    }

    let architectures: Vec<&str> = cfg
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    for arch in &architectures {
        let lower = arch.to_ascii_lowercase();
        if lower.contains("dflash")
            || lower.contains("draftmodel")
            || lower.contains("draft_model")
            || lower.contains("assistant")
        {
            return Some(format!("config architecture `{arch}` is a draft/assistant model"));
        }
    }

    for mt in config_model_types(cfg) {
        let lower = mt.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "dflash"
                | "dflash2"
                | "gemma4_assistant"
                | "gemma4_unified_assistant"
                | "mtp"
        ) || lower.ends_with("_assistant")
            || lower.ends_with("_draft")
            || lower.ends_with("_mtp")
        {
            return Some(format!("config model_type `{mt}` is a draft/assistant model"));
        }
    }

    if cfg.get("has_embed_tokens") == Some(&Value::Bool(false))
        && cfg.get("draft_vocab_size").is_some_and(|v| !v.is_null())
    {
        return Some("headless draft checkpoint (`has_embed_tokens=false` with `draft_vocab_size`)".into());
    }

    None
}

fn config_model_types(cfg: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    if let Some(s) = cfg.get("model_type").and_then(Value::as_str)
        && !s.is_empty()
    {
        out.push(s);
    }
    if let Some(s) = cfg
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(Value::as_str)
        && !s.is_empty()
        && !out.contains(&s)
    {
        out.push(s);
    }
    if let Some(s) = cfg
        .get("hy_v3_source")
        .and_then(|hy| hy.get("model_type"))
        .and_then(Value::as_str)
        && !s.is_empty()
        && !out.contains(&s)
    {
        out.push(s);
    }
    out
}

fn inspect_model_dir_shallow(dir: &Path) -> Result<ModelInspection, CoreError> {
    if dir.is_file() {
        let fname = dir_display_name(dir);
        if is_auxiliary_gguf_filename(&fname) {
            return Ok(ModelInspection::Rejected(
                DiscoveryRejection::DraftOrAuxiliary {
                    reason: format!("auxiliary GGUF file `{fname}`"),
                },
            ));
        }
        if dir
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return match GgufMetadataIndex::open_dir_or_file(dir) {
                Ok(index) => Ok(entry_from_gguf_index(dir, &index)),
                Err(e) => Ok(ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
                    reason: format!("invalid GGUF file `{}`: {e}", dir.display()),
                })),
            };
        }
        return Ok(ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
            reason: format!("non-GGUF file `{}`", dir.display()),
        }));
    }

    if !dir.is_dir() {
        return Ok(ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
            reason: format!("path does not exist or is not a directory: {}", dir.display()),
        }));
    }

    let name = dir_display_name(dir);
    if let Some(reason) = is_draft_or_auxiliary_dir_name(&name) {
        return Ok(ModelInspection::Rejected(
            DiscoveryRejection::DraftOrAuxiliary { reason },
        ));
    }
    let id = sanitize_model_id(&name);

    // 1. Diffusers modular pipeline (`modular_model_index.json`), e.g. FastVideo-FastH3 / MiniMax-H3
    let modular_index_path = dir.join("modular_model_index.json");
    if modular_index_path.is_file()
        && let Some(val) = read_json_optional(&modular_index_path)
        && let Some((kind, arch, capabilities, default_params)) =
            classify_modular_or_diffusers(dir, &val)
    {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return Ok(ModelInspection::Recognized(ModelEntry {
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

    // 2. Standard diffusers pipeline (`model_index.json`), e.g. Qwen-Image-2.1 / Qwen-Image-2.1-Turbo
    let model_index_path = dir.join("model_index.json");
    if model_index_path.is_file()
        && let Some(val) = read_json_optional(&model_index_path)
        && let Some((kind, arch, capabilities, default_params)) =
            classify_modular_or_diffusers(dir, &val)
    {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return Ok(ModelInspection::Recognized(ModelEntry {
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

    // 2.5. Topaz-StarLightPrecise video restoration checkpoint (SLP26: 3B NaDiT + 3D Causal VAE)
    if is_topaz_slp_dir(dir) {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return Ok(ModelInspection::Recognized(ModelEntry {
            id,
            name,
            path: dir.to_path_buf(),
            kind: ModelKind::Restore,
            arch: ArchitectureId::TopazStarLightPrecise,
            capabilities: ModelCapabilities {
                video_restore: true,
                ..Default::default()
            },
            disk_bytes,
            default_params: topaz_slp_default_params(),
        }));
    }

    // 3. Transformers / MLX checkpoint (`config.json`)
    let config_path = dir.join("config.json");
    if config_path.is_file()
        && let Some(val) = read_json_optional(&config_path)
    {
        let disk_bytes = compute_dir_disk_bytes(dir);
        return match classify_config_json(dir, &val, disk_bytes) {
            Ok((kind, arch, capabilities, default_params)) => {
                Ok(ModelInspection::Recognized(ModelEntry {
                    id,
                    name,
                    path: dir.to_path_buf(),
                    kind,
                    arch,
                    capabilities,
                    disk_bytes,
                    default_params,
                }))
            }
            Err(rej) => Ok(ModelInspection::Rejected(rej)),
        };
    }

    // 4. Native GGUF bundle (single file, split shards, `VARIANT/` subdirs, optional `mmproj`)
    if let Ok(index) = GgufMetadataIndex::open_dir_or_file(dir) {
        return Ok(entry_from_gguf_index(dir, &index));
    }

    Ok(ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
        reason: format!("no model manifest or GGUF bundle found in `{}`", dir.display()),
    }))
}

fn entry_from_gguf_index(path: &Path, index: &GgufMetadataIndex) -> ModelInspection {
    let raw_name = if path.is_file() {
        index.model_id.clone()
    } else {
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&index.model_id)
            .to_string()
    };
    let id = sanitize_model_id(&raw_name);
    let arch_raw = index.architecture().unwrap_or("unknown");
    let arch_lower = arch_raw.to_ascii_lowercase();

    if let Some(rej) = legacy_architecture_rejection(&arch_lower, arch_raw) {
        return ModelInspection::Rejected(rej);
    }

    let disk_bytes = index.total_disk_bytes();
    let arch = match arch_lower.as_str() {
        "qwen4exp" | "qwen4" | "qwen4_moe" | "qwen4moe" => ArchitectureId::Qwen4Moe,
        "qwen35" | "qwen35moe" | "qwen3_5" | "qwen3_5_moe" | "qwen3next" | "qwen3_next" => {
            ArchitectureId::Qwen35
        }
        "inkling2" | "inkling2_loop" => ArchitectureId::Inkling2Loop,
        "inkling" | "inkling_small" | "glm4moe" | "glm4_moe" | "hy_v3" | "hyv3" | "gemma4"
        | "gemma4_unified" => {
            return ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
                reason: format!(
                    "GGUF carrier is not supported for architecture `{arch_raw}`; use MLX/Safetensors weights (supported GGUF architectures: qwen4, qwen35, inkling2)"
                ),
            });
        }
        "deepseek_v41" | "deepseekv41" | "deepseek_v41_flash" => {
            if let Some(rej) = check_deepseek_v41_gguf_single_machine(index, disk_bytes) {
                return ModelInspection::Rejected(rej);
            }
            return ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
                reason: format!(
                    "GGUF carrier is not supported for architecture `{arch_raw}`; use MLX/Safetensors weights (supported GGUF architectures: qwen4, qwen35, inkling2)"
                ),
            });
        }
        "muse_spark" => {
            return ModelInspection::Rejected(DiscoveryRejection::OversizedNonSingleMachine {
                model_type: arch_raw.to_string(),
                reason: "Muse-Spark exceeds single-machine deployment limits".into(),
            });
        }
        _ => {
            return ModelInspection::Rejected(DiscoveryRejection::Unrecognized {
                reason: format!("unsupported GGUF architecture `{arch_raw}`"),
            });
        }
    };

    let has_ssd_streaming_ple = index
        .tensors
        .iter()
        .any(|t| classify_tensor(t) == GgufTensorClass::SsdStreamingRows);
    let has_mtp = index.tensors.iter().any(|t| t.name.starts_with("mtp."));
    // Only Qwen4 GGUF loader currently consumes `mmproj`; report `vision_input` honestly.
    let vision_input = arch == ArchitectureId::Qwen4Moe && index.mmproj.is_some();

    let mut tensor_types: BTreeSet<&'static str> = BTreeSet::new();
    for t in &index.tensors {
        tensor_types.insert(t.ggml_type.name());
    }
    let tensor_type_list: Vec<&'static str> = tensor_types.into_iter().collect();

    let capabilities = ModelCapabilities {
        chat: true,
        vision_input,
        ..Default::default()
    };
    let mut params = Map::new();
    params.insert("language_only".into(), json!(false));
    if arch == ArchitectureId::Qwen4Moe {
        params.insert(
            "ple_mode".into(),
            json!(if has_ssd_streaming_ple { "ssd" } else { "auto" }),
        );
    }
    params.insert("max_context".into(), json!(32768));
    params.insert("enable_mtp".into(), json!(has_mtp));
    params.insert("kv_cache_bits".into(), Value::Null);
    params.insert("is_gguf".into(), json!(true));
    params.insert("gguf_arch".into(), json!(arch_raw));
    params.insert("gguf_shard_count".into(), json!(index.shards.len()));
    params.insert("has_mmproj".into(), json!(vision_input));
    params.insert(
        "has_ssd_streaming_ple".into(),
        json!(has_ssd_streaming_ple),
    );
    params.insert("gguf_tensor_types".into(), json!(tensor_type_list));

    ModelInspection::Recognized(ModelEntry {
        id,
        name: raw_name,
        path: path.to_path_buf(),
        kind: ModelKind::Llm,
        arch,
        capabilities,
        disk_bytes,
        default_params: Value::Object(params),
    })
}

fn check_deepseek_v41_gguf_single_machine(
    index: &GgufMetadataIndex,
    disk_bytes: u64,
) -> Option<DiscoveryRejection> {
    let arch = index.architecture().unwrap_or("deepseek_v41");
    let block_count = index
        .get_u64(&format!("{arch}.block_count"))
        .or_else(|| index.get_u64("deepseek_v41.block_count"));
    if let Some(layers) = block_count
        && layers > DEEPSEEK_V41_FLASH_MAX_LAYERS
    {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: format!(
                "GGUF DeepSeek-V4.1 has {layers} layers (> {DEEPSEEK_V41_FLASH_MAX_LAYERS}); non-Flash multi-node checkpoints are rejected"
            ),
        });
    }
    let emb_len = index
        .get_u64(&format!("{arch}.embedding_length"))
        .or_else(|| index.get_u64("deepseek_v41.embedding_length"));
    if let Some(dim) = emb_len
        && dim > DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE
    {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: format!(
                "GGUF DeepSeek-V4.1 hidden_size={dim} (> {DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE}) exceeds single-machine Flash limit"
            ),
        });
    }
    let ssd_offload_bytes: u64 = index
        .tensors
        .iter()
        .filter(|t| {
            classify_tensor(t) == GgufTensorClass::SsdStreamingRows
                || t.name.contains(".engram.embed.")
        })
        .map(|t| t.byte_len)
        .sum();
    let non_engram_disk = disk_bytes.saturating_sub(ssd_offload_bytes);
    if non_engram_disk > DEEPSEEK_V41_FLASH_MAX_DISK_BYTES {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: format!(
                "GGUF DeepSeek-V4.1 non-Engram size {:.1} GiB exceeds single-machine Flash ceiling ({} GiB)",
                non_engram_disk as f64 / GIB as f64,
                DEEPSEEK_V41_FLASH_MAX_DISK_BYTES / GIB
            ),
        });
    }
    None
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
        let fastvideo = read_json_optional(&dir.join("fastvideo_inference.json"));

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

        // Keep `fl2va` and `ref2va` strictly disabled until the reference-conditioning
        // inference pipeline is implemented so inputs are never silently dropped.
        let capabilities = ModelCapabilities {
            t2av: true,
            ref2va: false,
            fl2va: false,
            ..Default::default()
        };

        let default_params = json!({
            "width": 768,
            "height": 448,
            "num_frames": 49,
            "steps": steps,
            "fps": 24,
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
    dir: &Path,
    cfg: &Value,
    disk_bytes: u64,
) -> Result<(ModelKind, ArchitectureId, ModelCapabilities, Value), DiscoveryRejection> {
    // 0. Always filter draft/auxiliary configs first (e.g. `DFlash2DraftModel`, `gemma4_assistant`).
    if let Some(reason) = is_draft_or_auxiliary_config(cfg) {
        return Err(DiscoveryRejection::DraftOrAuxiliary { reason });
    }

    let top_model_type = cfg
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let text_model_type = cfg
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let hy_v3_source_type = cfg
        .get("hy_v3_source")
        .and_then(|hy| hy.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or_default();

    let top_lower = top_model_type.to_ascii_lowercase();
    let text_lower = text_model_type.to_ascii_lowercase();
    let hy_lower = hy_v3_source_type.to_ascii_lowercase();

    let architectures: Vec<&str> = cfg
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let has_arch = |needle: &str| architectures.iter().any(|a| a.eq_ignore_ascii_case(needle));

    // 1. Non-LLM modalities (checked BEFORE LLM rules so e.g. Fish Drama 3 is never misclassified).
    if top_lower == "fish_drama3" || has_arch("FishOmniModel") {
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
        return Ok((
            ModelKind::Tts,
            ArchitectureId::FishDrama3,
            capabilities,
            default_params,
        ));
    }

    if top_lower == "cohere_asr_v2" || has_arch("CohereAsrV2ForConditionalGeneration") {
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
        return Ok((
            ModelKind::Asr,
            ArchitectureId::CohereAsrV2,
            capabilities,
            default_params,
        ));
    }

    // 2. Modern 7 LLM families (check both top-level `model_type` and `text_config.model_type`).
    let any_mt_is = |candidates: &[&str]| {
        candidates.contains(&top_lower.as_str())
            || candidates.contains(&text_lower.as_str())
            || candidates.contains(&hy_lower.as_str())
    };

    let vision_input = cfg.get("vision_config").is_some_and(|v| !v.is_null());

    // Family 1: Qwen4 MoE / Qwen4-Exp
    if any_mt_is(&["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4exp", "qwen4"])
        || has_arch("Qwen4MoeForConditionalGeneration")
        || has_arch("Qwen4ExpForCausalLM")
        || has_arch("Qwen4ForCausalLM")
    {
        let mut params = Map::new();
        params.insert("language_only".into(), json!(false));
        params.insert("ple_mode".into(), json!("auto"));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(true));
        params.insert("kv_cache_bits".into(), Value::Null);
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::Qwen4Moe,
            ModelCapabilities {
                chat: true,
                vision_input,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // Family 2: Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen3-Next
    if any_mt_is(&[
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
        "qwen3_next_text",
        "qwen35",
        "qwen35_moe",
        "qwen35moe",
    ]) || has_arch("Qwen3_5ForConditionalGeneration")
        || has_arch("Qwen3_5ForCausalLM")
        || has_arch("Qwen3_5MoeForConditionalGeneration")
        || has_arch("Qwen3_5MoeForCausalLM")
        || has_arch("Qwen3NextForCausalLM")
        || has_arch("Qwen3NextForConditionalGeneration")
    {
        let has_mtp = cfg
            .get("text_config")
            .and_then(|tc| tc.get("mtp_num_hidden_layers"))
            .or_else(|| cfg.get("mtp_num_hidden_layers"))
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0);
        let mut params = Map::new();
        params.insert("language_only".into(), json!(false));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(has_mtp));
        params.insert("kv_cache_bits".into(), Value::Null);
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::Qwen35,
            ModelCapabilities {
                chat: true,
                vision_input: false,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // Family 3: Inkling-2 Loop (e.g. real `Inkling-2-Mini-Uncensored-MLX-oQ8`)
    if any_mt_is(&["inkling2_loop", "inkling2_loop_text", "inkling2", "inkling2_text"])
        || has_arch("Inkling2LoopForConditionalGeneration")
        || has_arch("Inkling2ForConditionalGeneration")
        || has_arch("Inkling2ForCausalLM")
    {
        let has_dspark = cfg.get("mtp_config").is_some_and(|v| !v.is_null())
            || dir.join("mtp.safetensors").is_file();
        let mut params = Map::new();
        params.insert("language_only".into(), json!(false));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(has_dspark));
        params.insert("has_dspark".into(), json!(has_dspark));
        params.insert("kv_cache_bits".into(), Value::Null);
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::Inkling2Loop,
            ModelCapabilities {
                chat: true,
                vision_input,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // Family 4: Inkling Small (`inkling` / `inkling_mm_model`)
    if any_mt_is(&["inkling", "inkling_mm_model", "inkling_text"])
        || has_arch("InklingForConditionalGeneration")
        || has_arch("InklingMmForConditionalGeneration")
        || has_arch("InklingForCausalLM")
    {
        let has_mtp = cfg.get("mtp_config").is_some_and(|v| !v.is_null())
            || dir.join("mtp.safetensors").is_file();
        let mut params = Map::new();
        params.insert("language_only".into(), json!(false));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(has_mtp));
        params.insert("kv_cache_bits".into(), Value::Null);
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::InklingSmall,
            ModelCapabilities {
                chat: true,
                vision_input: false,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // Family 5: GLM4-MoE / Hy-V3 (e.g. real `Hy-MT3-30B-A3B-abliterated-MLX`)
    if any_mt_is(&["glm4_moe", "glm4_moe_text", "hy_v3", "hy_v3_text", "hunyuan_v3"])
        || has_arch("Glm4MoeForCausalLM")
        || has_arch("HYV3ForCausalLM")
        || has_arch("HyV3ForCausalLM")
    {
        let mut params = Map::new();
        params.insert("language_only".into(), json!(true));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(false));
        params.insert("kv_cache_bits".into(), Value::Null);
        params.insert(
            "has_hy_v3_source".into(),
            json!(cfg.get("hy_v3_source").is_some_and(|v| !v.is_null()) || hy_lower == "hy_v3"),
        );
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::Glm4MoeHyV3,
            ModelCapabilities {
                chat: true,
                vision_input: false,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // Family 6: Gemma 4 (`gemma4` / `gemma4_unified`)
    if any_mt_is(&["gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"])
        || has_arch("Gemma4ForConditionalGeneration")
        || has_arch("Gemma4ForCausalLM")
        || has_arch("Gemma4UnifiedForConditionalGeneration")
    {
        let mut params = Map::new();
        params.insert("language_only".into(), json!(false));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(false));
        params.insert("kv_cache_bits".into(), Value::Null);
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::Gemma4,
            ModelCapabilities {
                chat: true,
                vision_input: false,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // Family 7: DeepSeek-V4.1 Flash (single-machine quantized Flash ONLY; reject oversized non-Flash!)
    if any_mt_is(&["deepseek_v41", "deepseek_v41_text", "deepseek_v41_flash"])
        || has_arch("DeepseekV41ForCausalLM")
        || has_arch("DeepseekV41ForConditionalGeneration")
        || has_arch("DeepSeekV41ForCausalLM")
    {
        if let Some(rej) = check_deepseek_v41_config_single_machine(dir, cfg, disk_bytes) {
            return Err(rej);
        }
        let has_dspark = cfg
            .get("dspark_block_size")
            .or_else(|| cfg.get("text_config").and_then(|tc| tc.get("dspark_block_size")))
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0);
        let mut params = Map::new();
        params.insert("language_only".into(), json!(false));
        params.insert("max_context".into(), json!(32768));
        params.insert("enable_mtp".into(), json!(has_dspark));
        params.insert("kv_cache_bits".into(), Value::Null);
        params.insert("engram_mode".into(), json!("auto"));
        extract_quantization_metadata(cfg, &mut params);
        return Ok((
            ModelKind::Llm,
            ArchitectureId::DeepSeekV41Flash,
            ModelCapabilities {
                chat: true,
                vision_input: false,
                ..Default::default()
            },
            Value::Object(params),
        ));
    }

    // 3. Explicit rejection of oversized non-single-machine models (e.g. Muse-Spark 816B).
    if any_mt_is(&["muse_spark", "muse_spark_text"]) {
        return Err(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "muse_spark".into(),
            reason: "Muse-Spark (816B) exceeds single-machine limits and is out of scope".into(),
        });
    }

    // 4. Explicit rejection of legacy architectures (top-level or `text_config.model_type`).
    for raw_mt in config_model_types(cfg) {
        let lower = raw_mt.to_ascii_lowercase();
        if let Some(rej) = legacy_architecture_rejection(&lower, raw_mt) {
            return Err(rej);
        }
    }

    // 5. Fallback for non-LLM ASR/TTS or explicit unrecognized rejection for unknown LLMs.
    let tag = if !top_model_type.is_empty() {
        top_model_type.to_string()
    } else if !text_model_type.is_empty() {
        text_model_type.to_string()
    } else if let Some(first_arch) = architectures.first() {
        (*first_arch).to_string()
    } else {
        return Err(DiscoveryRejection::Unrecognized {
            reason: "config.json contains neither `model_type` nor `architectures`".into(),
        });
    };

    let tag_lower = tag.to_ascii_lowercase();
    if tag_lower.contains("asr")
        || tag_lower.contains("whisper")
        || tag_lower.contains("transcribe")
    {
        return Ok((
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
        return Ok((
            ModelKind::Tts,
            ArchitectureId::Unknown(tag),
            ModelCapabilities {
                tts: true,
                ..Default::default()
            },
            json!({}),
        ));
    }

    Err(DiscoveryRejection::Unrecognized {
        reason: format!(
            "unsupported model_type `{tag}`; rumlx supports only the 7 modern single-machine LLM families and 4 multimodal engines"
        ),
    })
}

fn legacy_architecture_rejection(tag_lower: &str, raw_tag: &str) -> Option<DiscoveryRejection> {
    let is_legacy = matches!(
        tag_lower,
        "qwen"
            | "qwen2"
            | "qwen2_text"
            | "qwen2_moe"
            | "qwen2moe"
            | "qwen2_vl"
            | "qwen2_5"
            | "qwen2_5_vl"
            | "qwen2_5_omni"
            | "qwen3"
            | "qwen3_text"
            | "qwen3_moe"
            | "qwen3moe"
            | "qwen3_vl"
            | "qwen3_vl_moe"
            | "deepseek"
            | "deepseek2"
            | "deepseek_v2"
            | "deepseek3"
            | "deepseek_v3"
            | "deepseek_v32"
            | "deepseek_r1"
            | "gemma"
            | "gemma2"
            | "gemma3"
            | "gemma3_text"
            | "gemma3n"
            | "llama"
            | "llama2"
            | "llama3"
            | "llama4"
            | "mllama"
            | "mistral"
            | "mixtral"
            | "mistral3"
            | "pixtral"
            | "phi"
            | "phi2"
            | "phi3"
            | "phi4"
            | "gpt2"
            | "gpt_neox"
            | "gptj"
            | "falcon"
            | "baichuan"
            | "chatglm"
            | "internlm"
            | "internlm2"
            | "yi"
            | "starcoder"
            | "starcoder2"
            | "cohere"
            | "cohere2"
            | "command-r"
            | "olmo"
            | "olmo2"
            | "granite"
            | "mpt"
            | "opt"
            | "bloom"
            | "bert"
            | "roberta"
            | "t5"
    );

    if is_legacy {
        Some(DiscoveryRejection::LegacyArchitecture {
            model_type: raw_tag.to_string(),
            reason: format!(
                "legacy architecture `{raw_tag}` is explicitly out of scope; supported modern LLM families: qwen4_moe, qwen3_5/qwen3_next, inkling2_loop, inkling_small, glm4_moe/hy_v3, gemma4, deepseek_v41_flash"
            ),
        })
    } else {
        None
    }
}

fn read_u64_any(primary: &Value, fallback: &Value, keys: &[&str]) -> Option<u64> {
    for key in keys {
        if let Some(v) = primary.get(*key).and_then(Value::as_u64) {
            return Some(v);
        }
        if let Some(v) = fallback.get(*key).and_then(Value::as_u64) {
            return Some(v);
        }
    }
    None
}

fn deepseek_v41_has_quantization(root: &Value, text: &Value) -> bool {
    let has_quant_obj = |v: &Value| {
        v.get("quantization").is_some_and(Value::is_object)
            || v.get("quantization_config").is_some_and(Value::is_object)
            || v.get("omlx_oqh").is_some_and(Value::is_object)
            || v.get("omlx_deepseek_v41")
                .and_then(|o| o.get("quantized_modules"))
                .and_then(Value::as_object)
                .is_some_and(|m| !m.is_empty())
    };
    if has_quant_obj(root) || has_quant_obj(text) {
        return true;
    }
    if let Some(dt) = text
        .get("dtype")
        .or_else(|| root.get("dtype"))
        .and_then(Value::as_str)
        && (dt.eq_ignore_ascii_case("fp8") || dt.eq_ignore_ascii_case("fp4"))
    {
        return true;
    }
    if let Some(edt) = text
        .get("expert_dtype")
        .or_else(|| root.get("expert_dtype"))
        .and_then(Value::as_str)
        && (edt.eq_ignore_ascii_case("fp4") || edt.eq_ignore_ascii_case("fp8"))
    {
        return true;
    }
    false
}

/// Scans `.safetensors` headers inside `dir` (without mapping or reading payloads) and sums
/// byte sizes of SSD-streamable `.engram.embed.` tensors so the DeepSeek-V4.1 Flash disk gate
/// evaluates only non-Engram resident weight bytes.
fn compute_safetensors_engram_embed_bytes(dir: &Path) -> u64 {
    use std::io::Read;

    let mut shard_paths: Vec<PathBuf> = Vec::new();
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file()
        && let Some(val) = read_json_optional(&index_path)
        && let Some(wmap) = val.get("weight_map").and_then(Value::as_object)
    {
        let mut names: BTreeSet<String> = BTreeSet::new();
        for (k, v) in wmap {
            if k.contains(".engram.embed.")
                && let Some(fname) = v.as_str()
            {
                names.insert(fname.to_string());
            }
        }
        for name in names {
            let p = dir.join(name);
            if p.is_file() {
                shard_paths.push(p);
            }
        }
    } else if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().is_some_and(|e| e == "safetensors") {
                shard_paths.push(p);
            }
        }
    }

    const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;
    let mut engram_bytes = 0u64;
    for shard in shard_paths {
        let Ok(mut file) = fs::File::open(&shard) else {
            continue;
        };
        let mut len_buf = [0u8; 8];
        if file.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            continue;
        }
        let mut hdr_buf = vec![0u8; header_len as usize];
        if file.read_exact(&mut hdr_buf).is_err() {
            continue;
        }
        let Ok(Value::Object(map)) = serde_json::from_slice::<Value>(&hdr_buf) else {
            continue;
        };
        for (k, v) in map {
            if k.contains(".engram.embed.")
                && let Some(offs) = v.get("data_offsets").and_then(Value::as_array)
                && offs.len() == 2
                && let (Some(start), Some(end)) = (offs[0].as_u64(), offs[1].as_u64())
            {
                engram_bytes = engram_bytes.saturating_add(end.saturating_sub(start));
            }
        }
    }
    engram_bytes
}

fn check_deepseek_v41_config_single_machine(
    dir: &Path,
    cfg: &Value,
    disk_bytes: u64,
) -> Option<DiscoveryRejection> {
    let text = cfg
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(cfg);

    if cfg.get("is_flash") == Some(&Value::Bool(false))
        || text.get("is_flash") == Some(&Value::Bool(false))
    {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: "config sets `is_flash=false`; only single-machine quantized DeepSeek-V4.1 Flash is supported".into(),
        });
    }

    if let Some(variant) = cfg
        .get("variant")
        .or_else(|| text.get("variant"))
        .and_then(Value::as_str)
    {
        let vl = variant.to_ascii_lowercase();
        if matches!(vl.as_str(), "full" | "base" | "multi_node" | "flagship") {
            return Some(DiscoveryRejection::OversizedNonSingleMachine {
                model_type: "deepseek_v41".into(),
                reason: format!(
                    "DeepSeek-V4.1 variant `{variant}` is non-Flash; only single-machine quantized Flash is supported"
                ),
            });
        }
    }

    let num_layers = read_u64_any(text, cfg, &["num_hidden_layers", "n_layers"]);
    if let Some(layers) = num_layers
        && layers > DEEPSEEK_V41_FLASH_MAX_LAYERS
    {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: format!(
                "DeepSeek-V4.1 has num_hidden_layers={layers} (> {DEEPSEEK_V41_FLASH_MAX_LAYERS}); non-Flash multi-node checkpoints are rejected"
            ),
        });
    }

    let hidden_size = read_u64_any(text, cfg, &["hidden_size", "dim"]);
    if let Some(dim) = hidden_size
        && dim > DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE
    {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: format!(
                "DeepSeek-V4.1 hidden_size={dim} (> {DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE}) exceeds single-machine Flash limit"
            ),
        });
    }

    if let (Some(layers), Some(dim), Some(experts), Some(moe_inter)) = (
        num_layers,
        hidden_size,
        read_u64_any(text, cfg, &["n_routed_experts", "num_experts"]),
        read_u64_any(text, cfg, &["moe_intermediate_size", "moe_inter_dim"]),
    ) {
        let est_moe_params = (layers as u128)
            .saturating_mul(experts as u128)
            .saturating_mul(3)
            .saturating_mul(dim as u128)
            .saturating_mul(moe_inter as u128);
        if est_moe_params > DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS {
            return Some(DiscoveryRejection::OversizedNonSingleMachine {
                model_type: "deepseek_v41".into(),
                reason: format!(
                    "DeepSeek-V4.1 estimated MoE parameter count ({:.1}B) exceeds single-machine Flash ceiling ({}B)",
                    est_moe_params as f64 / 1e9,
                    DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS / 1_000_000_000
                ),
            });
        }
        if !deepseek_v41_has_quantization(cfg, text) {
            let est_unquant_bytes = est_moe_params.saturating_mul(2);
            if est_unquant_bytes > DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES as u128 {
                return Some(DiscoveryRejection::OversizedNonSingleMachine {
                    model_type: "deepseek_v41".into(),
                    reason: format!(
                        "unquantized DeepSeek-V4.1 estimated BF16 footprint ({:.1} GiB) exceeds single-machine quantized Flash ceiling ({} GiB)",
                        est_unquant_bytes as f64 / GIB as f64,
                        DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES / GIB
                    ),
                });
            }
        }
    }

    let engram_embed_bytes = compute_safetensors_engram_embed_bytes(dir);
    let non_engram_disk = disk_bytes.saturating_sub(engram_embed_bytes);
    if non_engram_disk > DEEPSEEK_V41_FLASH_MAX_DISK_BYTES {
        return Some(DiscoveryRejection::OversizedNonSingleMachine {
            model_type: "deepseek_v41".into(),
            reason: format!(
                "DeepSeek-V4.1 non-Engram on-disk footprint ({:.1} GiB) exceeds single-machine Flash ceiling ({} GiB)",
                non_engram_disk as f64 / GIB as f64,
                DEEPSEEK_V41_FLASH_MAX_DISK_BYTES / GIB
            ),
        });
    }

    None
}

/// Probes `omlx_oqh` (v1/v2) and `quantization` / `quantization_config` (including per-layer
/// mixed-precision overrides such as Inkling-2's `affine` + `nvfp4` + `mxfp8`) from `config.json`.
fn extract_quantization_metadata(cfg: &Value, params: &mut Map<String, Value>) {
    if let Some(oqh) = cfg.get("omlx_oqh").and_then(Value::as_object)
        && let Some(ver) = oqh.get("version").and_then(Value::as_u64)
    {
        params.insert("oqh_version".into(), json!(ver));
        params.insert("quant_format".into(), json!(format!("oqh_v{ver}")));
    }

    let mut default_bits: Option<u64> = None;
    let mut default_group_size: Option<u64> = None;
    let mut default_mode: Option<String> = None;
    let mut modes: BTreeSet<String> = BTreeSet::new();
    let mut bits_set: BTreeSet<u64> = BTreeSet::new();

    for key in ["quantization", "quantization_config"] {
        let Some(qobj) = cfg.get(key).and_then(Value::as_object) else {
            continue;
        };
        if let Some(b) = qobj.get("bits").and_then(Value::as_u64) {
            if default_bits.is_none() {
                default_bits = Some(b);
            }
            bits_set.insert(b);
        }
        if let Some(gs) = qobj.get("group_size").and_then(Value::as_u64)
            && default_group_size.is_none()
        {
            default_group_size = Some(gs);
        }
        if let Some(m) = qobj.get("mode").and_then(Value::as_str) {
            let ml = m.to_ascii_lowercase();
            if default_mode.is_none() {
                default_mode = Some(ml.clone());
            }
            modes.insert(ml);
        }
        for val in qobj.values() {
            if let Some(sub) = val.as_object() {
                if let Some(b) = sub.get("bits").and_then(Value::as_u64) {
                    bits_set.insert(b);
                }
                if let Some(m) = sub.get("mode").and_then(Value::as_str) {
                    modes.insert(m.to_ascii_lowercase());
                }
            }
        }
    }

    if !modes.is_empty() || !bits_set.is_empty() {
        let mode_vec: Vec<String> = modes.into_iter().collect();
        let bits_vec: Vec<u64> = bits_set.into_iter().collect();
        params.insert(
            "quantization_summary".into(),
            json!({
                "default_bits": default_bits,
                "default_group_size": default_group_size,
                "default_mode": default_mode,
                "modes": mode_vec,
                "bits_set": bits_vec,
            }),
        );
    }
}

fn is_topaz_slp_dir(dir: &Path) -> bool {
    const ANCHORS: [&str; 6] = [
        "nadit_blocks_3b/blocks/block_0000.safetensors",
        "nadit_blocks_3b/io_components/vid_in.safetensors",
        "vae_encoder_bf16.safetensors",
        "vae_decoder_bf16.safetensors",
        "pos_emb.pt",
        "neg_emb.pt",
    ];
    ANCHORS.iter().all(|rel| dir.join(rel).is_file())
}

fn topaz_slp_default_params() -> Value {
    json!({
        "block_residency": "resident",
        "precision": "bf16",
        "resolution_mode": "auto",
        "decoder": "vae_decoder_bf16.safetensors",
        "step_cache_mode": "tea_cache",
        "steps": 50,
        "cfg_scale": 7.5,
        "cfg_cache": false,
        "noise_scale": 0.25,
        "seed": 42,
        "shared_noise": false,
        "chunk_size": 9,
        "overlap": 3,
        "vae_split_size": 4,
    })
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
