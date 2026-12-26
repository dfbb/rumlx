//! Configuration types, Qwen4-MoE checkpoint parsing, hardware-adaptive `PleMode`
//! selection, and [`LlmFactory`] implementing [`rumlx_core::ModelFactory`].

use std::collections::HashSet;
use std::fs::{self, File};
use std::path::Path;

use memmap2::Mmap;
use rumlx_core::gguf_meta::{GgufMetadataIndex, GgufTensorClass, classify_tensor};
use rumlx_core::{
    AdmissionError, ArchitectureId, CoreError, GIB, HardwareProfile, MIB, MemoryBudget, ModelEntry,
    ModelFactory, ModelKind, metal_wired_cap_bytes,
};
pub use rumlx_core::DEFAULT_TEXT_MAX_CONTEXT;
pub use rumlx_mlx::KvQuantFormat;
pub use crate::qwen4::config::*;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::qwen4::ple::PLE_ROW_CACHE_MAX_BYTES;

// ============================================================================
// Verified Qwen4-35B-A3B-Uncensored-oQ6e-mtp Component Byte Sizes
// ============================================================================

/// Verified tensor payload bytes for `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` (total 45.371 GiB).
pub const QWEN4_OQ6E_BACKBONE_BYTES: u64 = 29_169_335_552; // 27.166 GiB
pub const QWEN4_OQ6E_PLE_SHARDS_BYTES: u64 = 17_920_401_408; // 16.690 GiB
pub const QWEN4_OQ6E_PLE_SMALL_BYTES: u64 = 22_397_210; // 0.021 GiB
pub const QWEN4_OQ6E_MTP_BYTES: u64 = 711_388_800; // 0.663 GiB
pub const QWEN4_OQ6E_VISION_BYTES: u64 = 893_142_496; // 0.832 GiB

// ============================================================================
// Single-Machine Quantized DeepSeek-V4.1 Flash Hard Size Gate
// ============================================================================

pub use rumlx_core::discovery::{
    DEEPSEEK_V41_FLASH_MAX_DISK_BYTES, DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE,
    DEEPSEEK_V41_FLASH_MAX_LAYERS, DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS,
    DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES,
};

fn read_json_u64_any(primary: &Value, fallback: &Value, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = primary
            .get(k)
            .or_else(|| fallback.get(k))
            .and_then(Value::as_u64)
        {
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

/// Hard single-machine admission gate enforcing that only quantized single-machine
/// `DeepSeek-V4.1 Flash` checkpoints are admitted (rejecting non-Flash flagship/full
/// multi-node checkpoints by flag, variant, layer count, hidden size, estimated MoE
/// parameter count, unquantized giant weight footprint, or on-disk size).
pub fn validate_deepseek_v41_flash_config_json(
    cfg: &Value,
    disk_bytes: u64,
) -> Result<(), CoreError> {
    let text = cfg
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(cfg);

    if cfg.get("is_flash") == Some(&Value::Bool(false))
        || text.get("is_flash") == Some(&Value::Bool(false))
    {
        return Err(CoreError::UnsupportedCapability(
            "DeepSeek-V4.1 config sets `is_flash=false`; only single-machine quantized DeepSeek-V4.1 Flash is supported".into(),
        ));
    }

    if let Some(variant) = cfg
        .get("variant")
        .or_else(|| text.get("variant"))
        .and_then(Value::as_str)
    {
        let vl = variant.to_ascii_lowercase();
        if matches!(vl.as_str(), "full" | "base" | "multi_node" | "flagship") {
            return Err(CoreError::UnsupportedCapability(format!(
                "DeepSeek-V4.1 variant `{variant}` is non-Flash; only single-machine quantized Flash is supported"
            )));
        }
    }

    let num_layers = read_json_u64_any(text, cfg, &["num_hidden_layers", "n_layers"]);
    if let Some(layers) = num_layers
        && layers > DEEPSEEK_V41_FLASH_MAX_LAYERS
    {
        return Err(CoreError::UnsupportedCapability(format!(
            "DeepSeek-V4.1 has num_hidden_layers={layers} (> {DEEPSEEK_V41_FLASH_MAX_LAYERS}); non-Flash multi-node checkpoints are rejected"
        )));
    }

    let hidden_size = read_json_u64_any(text, cfg, &["hidden_size", "dim"]);
    if let Some(dim) = hidden_size
        && dim > DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE
    {
        return Err(CoreError::UnsupportedCapability(format!(
            "DeepSeek-V4.1 hidden_size={dim} (> {DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE}) exceeds single-machine Flash limit"
        )));
    }

    if let (Some(layers), Some(dim), Some(experts), Some(moe_inter)) = (
        num_layers,
        hidden_size,
        read_json_u64_any(text, cfg, &["n_routed_experts", "num_experts"]),
        read_json_u64_any(text, cfg, &["moe_intermediate_size", "moe_inter_dim"]),
    ) {
        let est_moe_params = (layers as u128)
            .saturating_mul(experts as u128)
            .saturating_mul(3)
            .saturating_mul(dim as u128)
            .saturating_mul(moe_inter as u128);
        if est_moe_params > DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS {
            return Err(CoreError::UnsupportedCapability(format!(
                "DeepSeek-V4.1 estimated MoE parameter count ({:.1}B) exceeds single-machine Flash ceiling ({}B)",
                est_moe_params as f64 / 1e9,
                DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS / 1_000_000_000
            )));
        }
        // Reject unquantized giant checkpoints whose BF16/FP16 footprint alone exceeds
        // the single-machine unquantized ceiling (e.g. unquantized >90B BF16 > 180 GiB,
        // including unquantized 543.6B BF16 ~1.1 TiB).
        if !deepseek_v41_has_quantization(cfg, text) {
            let est_unquant_bytes = est_moe_params.saturating_mul(2);
            if est_unquant_bytes > DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES as u128 {
                return Err(CoreError::UnsupportedCapability(format!(
                    "unquantized DeepSeek-V4.1 estimated BF16 footprint ({:.1} GiB) exceeds single-machine quantized Flash ceiling ({} GiB)",
                    est_unquant_bytes as f64 / GIB as f64,
                    DEEPSEEK_V41_FLASH_MAX_UNQUANTIZED_BYTES / GIB
                )));
            }
        }
    }

    if disk_bytes > DEEPSEEK_V41_FLASH_MAX_DISK_BYTES {
        return Err(CoreError::UnsupportedCapability(format!(
            "DeepSeek-V4.1 non-Engram on-disk footprint ({:.1} GiB) exceeds single-machine Flash ceiling ({} GiB)",
            disk_bytes as f64 / GIB as f64,
            DEEPSEEK_V41_FLASH_MAX_DISK_BYTES / GIB
        )));
    }

    Ok(())
}

/// Validates a `DeepSeek-V4.1 Flash` model directory or GGUF path against the hard
/// single-machine size gate before budget admission or weight loading.
pub fn validate_deepseek_v41_flash_path(path: &Path, disk_bytes: u64) -> Result<(), CoreError> {
    let cfg_path = path.join("config.json");
    if cfg_path.is_file() {
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            CoreError::InvalidConfig(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let val: Value = serde_json::from_str(&raw)?;
        let breakdown = inspect_safetensors_breakdown(path, false);
        let engram_offload_bytes = breakdown.map(|b| b.ple_shards_bytes).unwrap_or(0);
        let total_disk = if disk_bytes > 0 {
            disk_bytes
        } else {
            breakdown.map(|b| b.total_bytes()).unwrap_or(0)
        };
        let non_engram_disk = total_disk.saturating_sub(engram_offload_bytes);
        validate_deepseek_v41_flash_config_json(&val, non_engram_disk)?;
        return Ok(());
    }

    if let Ok(index) = GgufMetadataIndex::open_dir_or_file(path) {
        let arch = index.architecture().unwrap_or("deepseek_v41");
        let block_count = index
            .get_u64(&format!("{arch}.block_count"))
            .or_else(|| index.get_u64("deepseek_v41.block_count"));
        if let Some(layers) = block_count
            && layers > DEEPSEEK_V41_FLASH_MAX_LAYERS
        {
            return Err(CoreError::UnsupportedCapability(format!(
                "GGUF DeepSeek-V4.1 has block_count={layers} (> {DEEPSEEK_V41_FLASH_MAX_LAYERS}); non-Flash multi-node checkpoints are rejected"
            )));
        }
        let emb_len = index
            .get_u64(&format!("{arch}.embedding_length"))
            .or_else(|| index.get_u64("deepseek_v41.embedding_length"));
        if let Some(dim) = emb_len
            && dim > DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE
        {
            return Err(CoreError::UnsupportedCapability(format!(
                "GGUF DeepSeek-V4.1 embedding_length={dim} (> {DEEPSEEK_V41_FLASH_MAX_HIDDEN_SIZE}) exceeds single-machine Flash limit"
            )));
        }
        let has_quantized_tensor = index.tensors.iter().any(|t| t.ggml_type.is_quantized());
        if !has_quantized_tensor {
            return Err(CoreError::UnsupportedCapability(
                "GGUF DeepSeek-V4.1 contains no quantized tensors; only single-machine quantized Flash checkpoints are supported".into(),
            ));
        }
        if let (Some(layers), Some(dim), Some(experts), Some(moe_inter)) = (
            block_count,
            emb_len,
            index
                .get_u64(&format!("{arch}.expert_count"))
                .or_else(|| index.get_u64("deepseek_v41.expert_count")),
            index
                .get_u64(&format!("{arch}.expert_feed_forward_length"))
                .or_else(|| index.get_u64("deepseek_v41.expert_feed_forward_length")),
        ) {
            let est_moe_params = (layers as u128)
                .saturating_mul(experts as u128)
                .saturating_mul(3)
                .saturating_mul(dim as u128)
                .saturating_mul(moe_inter as u128);
            if est_moe_params > DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS {
                return Err(CoreError::UnsupportedCapability(format!(
                    "GGUF DeepSeek-V4.1 estimated MoE parameter count ({:.1}B) exceeds single-machine Flash ceiling ({}B)",
                    est_moe_params as f64 / 1e9,
                    DEEPSEEK_V41_FLASH_MAX_MOE_PARAMS / 1_000_000_000
                )));
            }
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
        let total_disk = if disk_bytes > 0 {
            disk_bytes
        } else {
            index.total_disk_bytes()
        };
        let non_engram_disk = total_disk.saturating_sub(ssd_offload_bytes);
        if non_engram_disk > DEEPSEEK_V41_FLASH_MAX_DISK_BYTES {
            return Err(CoreError::UnsupportedCapability(format!(
                "GGUF DeepSeek-V4.1 non-Engram footprint ({:.1} GiB) exceeds single-machine Flash ceiling ({} GiB)",
                non_engram_disk as f64 / GIB as f64,
                DEEPSEEK_V41_FLASH_MAX_DISK_BYTES / GIB
            )));
        }
        return Ok(());
    }

    if disk_bytes > DEEPSEEK_V41_FLASH_MAX_DISK_BYTES {
        return Err(CoreError::UnsupportedCapability(format!(
            "DeepSeek-V4.1 on-disk footprint ({:.1} GiB) exceeds single-machine Flash ceiling ({} GiB)",
            disk_bytes as f64 / GIB as f64,
            DEEPSEEK_V41_FLASH_MAX_DISK_BYTES / GIB
        )));
    }
    Ok(())
}

/// Exact model architecture geometry extracted from `config.json` or GGUF metadata,
/// carried on [`LlmWeightBreakdown`] so [`estimate_kv_and_runtime_workspace_bytes_for_breakdown`]
/// computes true per-model KV, QSA indexer, and DeltaNet state budgets instead of 35B defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmModelGeometry {
    pub num_hidden_layers: u32,
    pub num_full_attention_layers: u32,
    pub num_linear_attention_layers: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub indexer_head_dim: u32,
    pub indexer_compress_ratio: u32,
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    pub linear_conv_kernel_dim: u32,
    pub has_mtp: bool,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_weight_bytes: u64,
    /// `true` ONLY for architectures that actually implement quantized KV cache storage
    /// (`Qwen4Moe`). Non-Qwen4 architectures using BF16/FP16 `KvCache` set this to `false`
    /// so admission & runtime memory caps always bill exact 2 B/elem full-precision KV.
    #[serde(default)]
    pub supports_kv_quant: bool,
}

impl LlmModelGeometry {
    pub const fn qwen4_35b_default() -> Self {
        Self {
            num_hidden_layers: 40,
            num_full_attention_layers: 10,
            num_linear_attention_layers: 30,
            num_key_value_heads: 2,
            head_dim: 256,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            has_mtp: true,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_weight_bytes: 25_000_000_000,
            supports_kv_quant: true,
        }
    }

    pub fn from_text_config(cfg: &Qwen4TextConfig, has_mtp: bool, moe_weight_bytes: u64) -> Self {
        let ltypes = cfg.effective_layer_types();
        let num_full = ltypes
            .iter()
            .filter(|&&lt| lt == LayerType::FullAttention)
            .count() as u32;
        let num_linear = ltypes
            .iter()
            .filter(|&&lt| lt == LayerType::LinearAttention)
            .count() as u32;
        Self {
            num_hidden_layers: cfg.num_hidden_layers.max(1) as u32,
            num_full_attention_layers: num_full,
            num_linear_attention_layers: num_linear,
            num_key_value_heads: cfg.num_key_value_heads.max(1) as u32,
            head_dim: cfg.head_dim.max(1) as u32,
            indexer_head_dim: cfg.indexer_head_dim.max(1) as u32,
            indexer_compress_ratio: cfg.indexer_compress_ratio.max(1) as u32,
            linear_num_key_heads: cfg.linear_num_key_heads.max(1) as u32,
            linear_num_value_heads: cfg.linear_num_value_heads.max(1) as u32,
            linear_key_head_dim: cfg.linear_key_head_dim.max(1) as u32,
            linear_value_head_dim: cfg.linear_value_head_dim.max(1) as u32,
            linear_conv_kernel_dim: cfg.linear_conv_kernel_dim.max(1) as u32,
            has_mtp,
            num_experts: cfg.num_experts.max(0) as u32,
            num_experts_per_tok: cfg.num_experts_per_tok.max(0) as u32,
            moe_weight_bytes,
            supports_kv_quant: true,
        }
    }

    /// Exact per-token KV + QSA Lightning Indexer bytes for this model geometry.
    pub fn per_token_kv_indexer_bytes(
        &self,
        is_nvfp4: bool,
        k_bits: Option<i32>,
        v_bits: Option<i32>,
        mtp_enabled: bool,
    ) -> u64 {
        let n_kv = self.num_key_value_heads.max(1) as u64;
        let hd = self.head_dim.max(1) as u64;
        let num_full = self.num_full_attention_layers as usize;
        let elems = n_kv.saturating_mul(hd);
        let full_layer_bytes = elems.saturating_mul(4); // BF16 K + V
        let quant_layer_bytes = if is_nvfp4 {
            (elems.saturating_mul(9) / 16).saturating_mul(2)
        } else {
            one_kv_tensor_bytes_per_token(n_kv, hd, k_bits)
                .saturating_add(one_kv_tensor_bytes_per_token(n_kv, hd, v_bits))
        };
        let quant_active =
            self.supports_kv_quant && (is_nvfp4 || k_bits.is_some() || v_bits.is_some());
        let mut kv_total = 0u64;
        for i in 0..num_full {
            if quant_active && should_quantize_kv_layer(i, num_full) {
                kv_total = kv_total.saturating_add(quant_layer_bytes);
            } else {
                kv_total = kv_total.saturating_add(full_layer_bytes);
            }
        }
        let mtp_layers = if mtp_enabled && self.has_mtp { 1u64 } else { 0u64 };
        if mtp_layers > 0 {
            let per_mtp = if quant_active {
                quant_layer_bytes
            } else {
                full_layer_bytes
            };
            kv_total = kv_total.saturating_add(mtp_layers.saturating_mul(per_mtp));
        }
        let ratio = self.indexer_compress_ratio.max(1) as u64;
        let idx_per_layer = if self.indexer_head_dim == 0 {
            0
        } else {
            ((self.indexer_head_dim as u64) * 2).div_ceil(ratio)
        };
        let idx_total = (num_full as u64)
            .saturating_add(mtp_layers)
            .saturating_mul(idx_per_layer);
        kv_total.saturating_add(idx_total)
    }

    /// Exact fixed DeltaNet recurrent + conv state bytes per concurrent request slot.
    pub fn deltanet_state_per_slot_bytes(&self) -> u64 {
        let hv = self.linear_num_value_heads.max(1) as u64;
        let hk = self.linear_num_key_heads.max(1) as u64;
        let dv = self.linear_value_head_dim.max(1) as u64;
        let dk = self.linear_key_head_dim.max(1) as u64;
        let conv_k = self.linear_conv_kernel_dim.saturating_sub(1) as u64;
        let conv_dim = hk * dk * 2 + hv * dv;
        let rec_per_layer = hv * dv * dk * 4;
        let conv_per_layer = conv_k * conv_dim * 2;
        (self.num_linear_attention_layers as u64)
            .saturating_mul(rec_per_layer.saturating_add(conv_per_layer))
    }
}

/// Per-component weight byte breakdown inspected from `.safetensors` or `.gguf` headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmWeightBreakdown {
    pub backbone_bytes: u64,
    pub ple_shards_bytes: u64,
    pub ple_small_bytes: u64,
    pub mtp_bytes: u64,
    pub vision_bytes: u64,
    /// `true` when PLE comes from a GGUF `SsdStreamingRows` table (e.g., 26.822 GiB
    /// `per_layer_token_embd.weight` in Flash-Next), forcing `PleMode::Auto -> ResolvedPleMode::Ssd`
    /// even on 128 GB Apple Silicon hosts.
    #[serde(default)]
    pub is_gguf_ssd_ple: bool,
    /// `true` for architectures with mandatory Engram tables (DeepSeek-V4.1) that cannot be
    /// disabled under `ple_mode/engram_mode=off` (and thus must be billed `InRam` rather than 0 B).
    #[serde(default)]
    pub has_required_engram: bool,
    /// Number of distinct Engram layers carrying `.engram.embed.` tables (for SSD cache billing).
    #[serde(default)]
    pub engram_layer_count: u32,
    /// Optional real model architecture geometry for exact KV/DeltaNet/Indexer accounting.
    #[serde(default)]
    pub geometry: Option<LlmModelGeometry>,
}

impl LlmWeightBreakdown {
    /// Verified breakdown of `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` (45.37 GiB total).
    pub const fn qwen4_oq6e_default() -> Self {
        Self {
            backbone_bytes: QWEN4_OQ6E_BACKBONE_BYTES,
            ple_shards_bytes: QWEN4_OQ6E_PLE_SHARDS_BYTES,
            ple_small_bytes: QWEN4_OQ6E_PLE_SMALL_BYTES,
            mtp_bytes: QWEN4_OQ6E_MTP_BYTES,
            vision_bytes: QWEN4_OQ6E_VISION_BYTES,
            is_gguf_ssd_ple: false,
            has_required_engram: false,
            engram_layer_count: 0,
            geometry: Some(LlmModelGeometry::qwen4_35b_default()),
        }
    }

    /// Total PLE weight bytes (128 n-gram shards + small projection/conv/norm tensors).
    pub const fn ple_total_bytes(&self) -> u64 {
        self.ple_shards_bytes.saturating_add(self.ple_small_bytes)
    }

    /// Total checkpoint tensor bytes across all components.
    pub const fn total_bytes(&self) -> u64 {
        self.backbone_bytes
            .saturating_add(self.ple_shards_bytes)
            .saturating_add(self.ple_small_bytes)
            .saturating_add(self.mtp_bytes)
            .saturating_add(self.vision_bytes)
    }

    /// Returns `true` ONLY when full resident PLE exceeds `memory_ceiling` while
    /// SSD-offloaded PLE fits within `memory_ceiling` (keeps 35B `16.69 GiB` PLE
    /// resident on 128 GB Apple Silicon hosts).
    pub const fn force_ssd_offload(&self, memory_ceiling: u64, kv_reserve: u64) -> bool {
        if self.ple_shards_bytes == 0 || memory_ceiling == 0 {
            return false;
        }
        let in_ram_total = self.total_bytes().saturating_add(kv_reserve);
        let ssd_total = self
            .total_bytes()
            .saturating_sub(self.ple_shards_bytes)
            .saturating_add(kv_reserve);
        in_ram_total > memory_ceiling && ssd_total <= memory_ceiling
    }

    /// Inspects actual `.safetensors` or `.gguf` (+ `mmproj`) headers in `model_dir`
    /// (zero GPU allocation, zero tensor reads). Falls back to [`Self::qwen4_oq6e_default`]
    /// if the path contains neither `.safetensors` nor `.gguf` files (e.g., synthetic test entries).
    pub fn inspect_dir(model_dir: &Path) -> Self {
        if let Some(b) = inspect_safetensors_breakdown(model_dir, true)
            && b.total_bytes() > 0
        {
            return b;
        }
        if let Some(b) = inspect_gguf_breakdown(model_dir, true)
            && b.total_bytes() > 0
        {
            return b;
        }
        Self::qwen4_oq6e_default()
    }

    /// Architecture-aware header inspection for any discovered [`ModelEntry`].
    ///
    /// Preserves exact [`Self::inspect_dir`] behavior for [`ArchitectureId::Qwen4Moe`] and
    /// derives accurate non-PLE geometry and fallback defaults for the other 6 modern LLM families.
    pub fn inspect_entry(entry: &ModelEntry) -> Self {
        if matches!(entry.arch, ArchitectureId::Qwen4Moe | ArchitectureId::Unknown(_)) {
            return Self::inspect_dir(&entry.path);
        }
        let desc = crate::models::registry::family_descriptor(&entry.arch);
        if let Some(mut b) = inspect_safetensors_breakdown(&entry.path, false)
            && b.total_bytes() > 0
        {
            if let Some(finalize) = desc.and_then(|d| d.finalize_breakdown) {
                finalize(&mut b);
            }
            if b.geometry.is_none() {
                b.geometry =
                    inspect_generic_config_geometry(&entry.path, &entry.arch, b.mtp_bytes > 0);
            }
            return b;
        }
        if let Some(b) = inspect_gguf_breakdown(&entry.path, false)
            && b.total_bytes() > 0
        {
            return b;
        }

        let fallback_backbone = if entry.disk_bytes > 0 {
            entry.disk_bytes
        } else {
            desc.map(|d| d.fallback_backbone_bytes)
                .unwrap_or(QWEN4_OQ6E_BACKBONE_BYTES)
        };
        let geom = inspect_generic_config_geometry(&entry.path, &entry.arch, false)
            .unwrap_or_else(|| default_geometry_for_arch(&entry.arch, fallback_backbone));
        Self {
            backbone_bytes: fallback_backbone,
            ple_shards_bytes: 0,
            ple_small_bytes: 0,
            mtp_bytes: 0,
            vision_bytes: 0,
            is_gguf_ssd_ple: false,
            has_required_engram: false,
            engram_layer_count: 0,
            geometry: Some(geom),
        }
    }
}

fn default_geometry_for_arch(arch: &ArchitectureId, moe_weight_bytes: u64) -> LlmModelGeometry {
    crate::models::registry::family_descriptor(arch)
        .map(|d| (d.default_geometry)(moe_weight_bytes))
        .unwrap_or_else(LlmModelGeometry::qwen4_35b_default)
}

fn inspect_generic_config_geometry(
    model_dir: &Path,
    arch: &ArchitectureId,
    has_mtp: bool,
) -> Option<LlmModelGeometry> {
    let raw = fs::read_to_string(model_dir.join("config.json")).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let inspect = crate::models::registry::family_descriptor(arch)?.inspect_config_geometry?;
    let mut geom = inspect(&val)?;
    geom.has_mtp = has_mtp;
    Some(geom)
}

fn inspect_gguf_breakdown(model_path: &Path, supports_kv_quant: bool) -> Option<LlmWeightBreakdown> {
    let index = GgufMetadataIndex::open_dir_or_file(model_path).ok()?;
    let mut out = LlmWeightBreakdown {
        backbone_bytes: 0,
        ple_shards_bytes: 0,
        ple_small_bytes: 0,
        mtp_bytes: 0,
        vision_bytes: 0,
        is_gguf_ssd_ple: false,
        has_required_engram: false,
        engram_layer_count: 0,
        geometry: None,
    };
    let mut moe_weight_bytes = 0u64;
    for t in &index.tensors {
        let nb = t.byte_len;
        if classify_tensor(t) == GgufTensorClass::SsdStreamingRows {
            out.ple_shards_bytes = out.ple_shards_bytes.saturating_add(nb);
            out.is_gguf_ssd_ple = true;
        } else if t.name.starts_with("mtp.") {
            out.mtp_bytes = out.mtp_bytes.saturating_add(nb);
        } else if t.name.contains(".ple_") {
            out.ple_small_bytes = out.ple_small_bytes.saturating_add(nb);
        } else {
            out.backbone_bytes = out.backbone_bytes.saturating_add(nb);
            if t.name.ends_with("_exps.weight") {
                moe_weight_bytes = moe_weight_bytes.saturating_add(nb);
            }
        }
    }
    if let Some(mm) = &index.mmproj {
        out.vision_bytes = mm.tensors.iter().map(|t| t.byte_len).sum();
    }
    if let Ok(cfg) = Qwen4MoeConfig::from_gguf_index(&index) {
        let mut geom = LlmModelGeometry::from_text_config(
            &cfg.text_config,
            out.mtp_bytes > 0,
            moe_weight_bytes,
        );
        geom.supports_kv_quant = supports_kv_quant;
        if !supports_kv_quant {
            geom.indexer_head_dim = 0;
        }
        out.geometry = Some(geom);
    }
    Some(out)
}

fn inspect_safetensors_breakdown(
    model_dir: &Path,
    parse_qwen4_geometry: bool,
) -> Option<LlmWeightBreakdown> {
    if !model_dir.is_dir() {
        return None;
    }

    let mut shard_paths = Vec::new();
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file()
        && let Ok(text) = fs::read_to_string(&index_path)
        && let Ok(val) = serde_json::from_str::<Value>(&text)
        && let Some(weight_map) = val.get("weight_map").and_then(Value::as_object)
    {
        let mut names: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(String::from))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        names.sort();
        for name in names {
            let p = model_dir.join(name);
            if p.is_file() {
                shard_paths.push(p);
            }
        }
    }

    if shard_paths.is_empty() {
        let entries = fs::read_dir(model_dir).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().is_some_and(|e| e == "safetensors") {
                shard_paths.push(p);
            }
        }
        shard_paths.sort();
    } else {
        // Also include standalone sibling `mtp.safetensors` (e.g. Inkling-2-Mini DSpark weights).
        let mtp_file = model_dir.join("mtp.safetensors");
        if mtp_file.is_file() && !shard_paths.contains(&mtp_file) {
            shard_paths.push(mtp_file);
        }
    }

    // Collect optional external DeepSeek-V4.1 `omlx_deepseek_v41.engram_tables` shards and keys
    // so both `validate_deepseek_v41_flash_path` and `LlmFactory::resolve_with_breakdown` account
    // for external Engram tables identically to indexed `.engram.embed.` tensors.
    let mut manifest_engram_keys: std::collections::HashMap<(String, String), String> =
        std::collections::HashMap::new();
    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file()
        && let Ok(cfg_raw) = fs::read_to_string(&cfg_path)
        && let Ok(cfg_val) = serde_json::from_str::<Value>(&cfg_raw)
        && let Some(tables) = cfg_val
            .get("omlx_deepseek_v41")
            .and_then(|o| o.get("engram_tables"))
            .and_then(Value::as_object)
    {
        for (module, spec_val) in tables {
            let Some(spec) = spec_val.as_object() else {
                continue;
            };
            let norm_mod = module
                .strip_prefix("language_model.")
                .or_else(|| module.strip_prefix("model."))
                .unwrap_or(module)
                .strip_suffix(".engram.embed")
                .unwrap_or(module)
                .to_string();
            let wf = spec.get("weight_file").and_then(Value::as_str);
            let sf = spec
                .get("scale_file")
                .or_else(|| spec.get("scales_file"))
                .and_then(Value::as_str)
                .or(wf);
            let bf = spec
                .get("bias_file")
                .or_else(|| spec.get("biases_file"))
                .and_then(Value::as_str)
                .or(sf);
            let gf = spec
                .get("global_scale_file")
                .and_then(Value::as_str)
                .or(sf);
            let pairs = [
                (wf, spec.get("weight_key").and_then(Value::as_str)),
                (
                    sf,
                    spec.get("scale_key")
                        .or_else(|| spec.get("scales_key"))
                        .and_then(Value::as_str),
                ),
                (
                    bf,
                    spec.get("bias_key")
                        .or_else(|| spec.get("biases_key"))
                        .and_then(Value::as_str),
                ),
                (gf, spec.get("global_scale_key").and_then(Value::as_str)),
            ];
            for (file_opt, key_opt) in pairs {
                if let (Some(fname), Some(kname)) = (file_opt, key_opt) {
                    let p = model_dir.join(fname);
                    if p.is_file() && !shard_paths.contains(&p) {
                        shard_paths.push(p);
                    }
                    manifest_engram_keys.insert(
                        (fname.to_string(), kname.to_string()),
                        norm_mod.clone(),
                    );
                }
            }
        }
    }

    if shard_paths.is_empty() {
        return None;
    }

    let mut out = LlmWeightBreakdown {
        backbone_bytes: 0,
        ple_shards_bytes: 0,
        ple_small_bytes: 0,
        mtp_bytes: 0,
        vision_bytes: 0,
        is_gguf_ssd_ple: false,
        has_required_engram: false,
        engram_layer_count: 0,
        geometry: None,
    };
    let mut moe_weight_bytes = 0u64;
    let mut engram_layer_prefixes: HashSet<String> = HashSet::new();

    for shard_path in shard_paths {
        let shard_fname = shard_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let is_mtp_shard = shard_fname.eq_ignore_ascii_case("mtp.safetensors");
        let file = File::open(&shard_path).ok()?;
        // SAFETY: Read-only header inspection of immutable safetensors shard.
        let mmap = unsafe { Mmap::map(&file).ok()? };
        let (_, meta) = SafeTensors::read_metadata(&mmap).ok()?;
        for (key, info) in meta.tensors() {
            let nb = info.data_offsets.1.saturating_sub(info.data_offsets.0) as u64;
            if let Some(mod_id) = manifest_engram_keys.get(&(shard_fname.clone(), key.clone())) {
                out.has_required_engram = true;
                out.ple_shards_bytes = out.ple_shards_bytes.saturating_add(nb);
                engram_layer_prefixes.insert(mod_id.clone());
            } else if is_mtp_shard
                || key.starts_with("mtp.")
                || key.starts_with("language_model.mtp.")
                || key.starts_with("model.mtp.")
            {
                out.mtp_bytes = out.mtp_bytes.saturating_add(nb);
            } else if key.starts_with("vision_tower.")
                || key.starts_with("model.vision_tower.")
                || key.starts_with("vision_model.")
                || key.starts_with("vision_encoder.")
                || key.starts_with("visual.")
                || key.starts_with("model.visual.")
            {
                out.vision_bytes = out.vision_bytes.saturating_add(nb);
            } else if key.contains(".ple.") {
                if key.contains(".ngram_embedding.shards.")
                    || key.contains(".ngram_embedding.shard_")
                {
                    out.ple_shards_bytes = out.ple_shards_bytes.saturating_add(nb);
                } else {
                    out.ple_small_bytes = out.ple_small_bytes.saturating_add(nb);
                }
            } else if key.contains(".engram.") {
                out.has_required_engram = true;
                if let Some((layer_pfx, _)) = key.split_once(".engram.embed.") {
                    out.ple_shards_bytes = out.ple_shards_bytes.saturating_add(nb);
                    let norm_pfx = layer_pfx
                        .strip_prefix("language_model.")
                        .or_else(|| layer_pfx.strip_prefix("model."))
                        .unwrap_or(layer_pfx);
                    engram_layer_prefixes.insert(norm_pfx.to_string());
                } else if key.contains(".engram.embed.") {
                    out.ple_shards_bytes = out.ple_shards_bytes.saturating_add(nb);
                } else {
                    out.ple_small_bytes = out.ple_small_bytes.saturating_add(nb);
                }
            } else {
                out.backbone_bytes = out.backbone_bytes.saturating_add(nb);
                if key.contains(".switch_mlp.") || key.contains(".experts.") {
                    moe_weight_bytes = moe_weight_bytes.saturating_add(nb);
                }
            }
        }
    }

    out.engram_layer_count = engram_layer_prefixes.len() as u32;

    if parse_qwen4_geometry
        && let Ok(cfg) = Qwen4MoeConfig::from_model_dir(model_dir)
    {
        let has_mtp = out.mtp_bytes > 0 && cfg.text_config.effective_mtp().is_some();
        out.geometry = Some(LlmModelGeometry::from_text_config(
            &cfg.text_config,
            has_mtp,
            moe_weight_bytes,
        ));
    }

    Some(out)
}

// ============================================================================
// PLE Storage Mode & Effective Runtime Parameters
// ============================================================================

/// Requested PLE n-gram table residency policy (from `effective_params["ple_mode"]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PleMode {
    /// Dynamically choose `InRam` when `non_ple + ple + kv_reserve <= 0.85 * metal_wired_limit`,
    /// otherwise `Ssd` if `non_ple + kv_reserve <= 0.90 * metal_wired_limit`, otherwise error.
    #[default]
    Auto,
    /// Load all 128 PLE n-gram shards resident in RAM/GPU memory (fastest, >= 96 GB Mac).
    InRam,
    /// Keep 128 PLE n-gram shards on SSD and gather indexed rows on demand via `mmap` (48-64 GB Mac).
    Ssd,
    /// Disable PLE layer entirely.
    Off,
}

impl PleMode {
    pub fn parse(s: &str) -> Result<Self, CoreError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "in_ram" | "inram" | "ram" => Ok(Self::InRam),
            "ssd" | "disk" | "mmap" => Ok(Self::Ssd),
            "off" | "none" | "disabled" => Ok(Self::Off),
            other => Err(CoreError::InvalidConfig(format!(
                "invalid ple_mode '{other}'; expected auto | in_ram | ssd | off"
            ))),
        }
    }
}

/// Concrete resolved PLE residency mode chosen for execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedPleMode {
    InRam,
    Ssd,
    Off,
}

impl ResolvedPleMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InRam => "in_ram",
            Self::Ssd => "ssd",
            Self::Off => "off",
        }
    }
}

/// Effective runtime parameters parsed from `effective_params: serde_json::Value`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmEffectiveParams {
    pub ple_mode: PleMode,
    pub language_only: bool,
    pub max_context: usize,
    /// Optional KV cache affine quantization bit-width (`None` = BF16, `Some(2|3|4|5|6|8)`).
    pub kv_bits: Option<i32>,
    /// Optional asymmetric key bit-width (overrides `kv_bits` for keys when set).
    #[serde(default)]
    pub kv_k_bits: Option<i32>,
    /// Optional asymmetric value bit-width (overrides `kv_bits` for values when set).
    #[serde(default)]
    pub kv_v_bits: Option<i32>,
    /// Optional orthogonal RHT rotation before KV quantization (improves low-bit accuracy).
    #[serde(default)]
    pub kv_rht: bool,
    /// Optional explicit KV cache storage format (`Full`, `Affine4`, `Affine8`, `Nvfp4Gqa8`, `Nvfp4Gqa12`).
    #[serde(default)]
    pub kv_format: Option<KvQuantFormat>,
    /// Auto-select 4.5 bpw NVFP4 KV (`Nvfp4Gqa8` for 16Q/2KV, `Nvfp4Gqa12` for 24Q/2KV).
    #[serde(default)]
    pub kv_nvfp4: bool,
    pub max_concurrent_requests: usize,
    pub mtp_enabled: bool,
    pub num_draft_tokens: usize,
    /// Optional external `Qwen4-35B-A3B-DFlash2` draft model toggle.
    pub dflash_enabled: bool,
    /// Chunk size for long-prompt chunked prefill (rounded up to multiple of 16).
    pub prefill_chunk_size: usize,
    /// Optional explicit cap on prefix cache bytes (further clamped by `--memory-cap-bytes`).
    pub prefix_cache_max_bytes: Option<u64>,
    /// Optional cap on SSD tiered prefix cache bytes (`None` => 8 GiB when `data_dir` is enabled).
    #[serde(default)]
    pub ssd_prefix_cache_max_bytes: Option<u64>,
    /// Optional cap on RAM `VisionFeatureCache` bytes (`None` => 1 GiB).
    #[serde(default)]
    pub vision_cache_max_bytes: Option<u64>,
    /// Optional `VerifyTree` branching verification toggle (Phase 1 defaults to `false`:
    /// single-chain linear verification; enable explicitly for non-contiguous tree paths).
    #[serde(default)]
    pub tree_verify_enabled: bool,
    /// Optional row-exact quantized verification toggle (`QmmDispatchMode::VerifyRowExact`)
    /// for bit-exact greedy parity vs `M=1` standard decode.
    #[serde(default)]
    pub row_exact_verify: bool,
    /// Optional idle seconds after which cached PLE rows, offload slots, and MLX allocator
    /// buffers are released back to macOS unified memory.
    #[serde(default)]
    pub idle_release_secs: Option<u64>,
    /// Optional explicit toggle for zero-draft-forward 3-gram `ContextCopy-15` speculative
    /// acceleration on compatible generic models (`Glm4MoeModel`, etc.).
    #[serde(default)]
    pub context_copy_enabled: Option<bool>,
}

impl Default for LlmEffectiveParams {
    fn default() -> Self {
        Self {
            ple_mode: PleMode::Auto,
            language_only: false,
            max_context: DEFAULT_TEXT_MAX_CONTEXT,
            kv_bits: None,
            kv_k_bits: None,
            kv_v_bits: None,
            kv_rht: false,
            kv_format: None,
            kv_nvfp4: false,
            max_concurrent_requests: 1,
            mtp_enabled: true,
            num_draft_tokens: 3,
            dflash_enabled: false,
            prefill_chunk_size: 512,
            prefix_cache_max_bytes: None,
            ssd_prefix_cache_max_bytes: None,
            vision_cache_max_bytes: None,
            tree_verify_enabled: false,
            row_exact_verify: false,
            idle_release_secs: None,
            context_copy_enabled: None,
        }
    }
}

impl LlmEffectiveParams {
    /// Effective key quantization bit-width (`kv_k_bits` falling back to `kv_bits`).
    pub const fn effective_kv_k_bits(&self) -> Option<i32> {
        match self.kv_k_bits {
            Some(b) => Some(b),
            None => self.kv_bits,
        }
    }

    /// Effective value quantization bit-width (`kv_v_bits` falling back to `kv_bits`).
    pub const fn effective_kv_v_bits(&self) -> Option<i32> {
        match self.kv_v_bits {
            Some(b) => Some(b),
            None => self.kv_bits,
        }
    }

    /// Resolves the concrete [`KvQuantFormat`] for `text_cfg` (auto-selecting
    /// `Nvfp4Gqa8` for `16Q/2KV` vs `Nvfp4Gqa12` for `24Q/2KV` when `kv_nvfp4` is set).
    pub fn effective_kv_format(&self, text_cfg: Option<&Qwen4TextConfig>) -> KvQuantFormat {
        if let Some(fmt) = self.kv_format {
            return fmt;
        }
        if self.kv_nvfp4 {
            let gqa = text_cfg
                .map(|c| c.num_attention_heads.max(1) / c.num_key_value_heads.max(1))
                .unwrap_or(8);
            return if gqa >= 12 {
                KvQuantFormat::Nvfp4Gqa12
            } else {
                KvQuantFormat::Nvfp4Gqa8
            };
        }
        match (self.effective_kv_k_bits(), self.effective_kv_v_bits()) {
            (Some(4), Some(4)) => KvQuantFormat::Affine4,
            (Some(8), Some(8)) => KvQuantFormat::Affine8,
            _ => KvQuantFormat::Full,
        }
    }

    /// Parses `effective_params` JSON, accepting both canonical names and aliases from
    /// `rumlx-core::discovery` (`enable_mtp`/`mtp_enabled`, `kv_cache_bits`/`kv_bits`).
    pub fn from_value(params: &Value) -> Result<Self, CoreError> {
        let mut cfg = Self::default();
        let Some(obj) = params.as_object() else {
            return Ok(cfg);
        };

        let parse_bits = |name: &str, raw: &Value| -> Result<Option<i32>, CoreError> {
            if raw.is_null() {
                Ok(None)
            } else if let Some(b) = raw.as_i64() {
                let b = b as i32;
                if !matches!(b, 2 | 3 | 4 | 5 | 6 | 8) {
                    return Err(CoreError::InvalidConfig(format!(
                        "unsupported {name}={b}; expected null or one of 2, 3, 4, 5, 6, 8"
                    )));
                }
                Ok(Some(b))
            } else {
                Ok(None)
            }
        };

        if let Some(v) = obj
            .get("ple_mode")
            .or_else(|| obj.get("engram_mode"))
            .and_then(Value::as_str)
        {
            cfg.ple_mode = PleMode::parse(v)?;
        }
        if let Some(v) = obj.get("language_only").and_then(Value::as_bool) {
            cfg.language_only = v;
        }
        if let Some(v) = obj.get("max_context").and_then(Value::as_u64) {
            cfg.max_context = (v as usize).clamp(256, 1_048_576);
        }
        if let Some(raw_bits) = obj.get("kv_bits").or_else(|| obj.get("kv_cache_bits")) {
            cfg.kv_bits = parse_bits("kv_bits", raw_bits)?;
        }
        if let Some(raw_k) = obj.get("kv_k_bits") {
            cfg.kv_k_bits = parse_bits("kv_k_bits", raw_k)?;
        }
        if let Some(raw_v) = obj.get("kv_v_bits") {
            cfg.kv_v_bits = parse_bits("kv_v_bits", raw_v)?;
        }
        if let Some(v) = obj
            .get("kv_rht")
            .or_else(|| obj.get("kv_use_rht"))
            .and_then(Value::as_bool)
        {
            cfg.kv_rht = v;
        }
        if let Some(raw_fmt) = obj
            .get("kv_format")
            .or_else(|| obj.get("kv_mode"))
            .and_then(Value::as_str)
        {
            match raw_fmt.trim().to_ascii_lowercase().as_str() {
                "full" | "bf16" | "fp16" | "none" => {
                    cfg.kv_format = Some(KvQuantFormat::Full);
                    cfg.kv_nvfp4 = false;
                }
                "affine4" | "q4" => {
                    cfg.kv_format = Some(KvQuantFormat::Affine4);
                    cfg.kv_bits = Some(4);
                    cfg.kv_nvfp4 = false;
                }
                "affine8" | "q8" => {
                    cfg.kv_format = Some(KvQuantFormat::Affine8);
                    cfg.kv_bits = Some(8);
                    cfg.kv_nvfp4 = false;
                }
                "nvfp4" | "nvfp4_auto" => {
                    cfg.kv_format = None;
                    cfg.kv_nvfp4 = true;
                }
                "nvfp4_gqa8" | "nvfp4-gqa8" => {
                    cfg.kv_format = Some(KvQuantFormat::Nvfp4Gqa8);
                    cfg.kv_nvfp4 = true;
                }
                "nvfp4_gqa12" | "nvfp4-gqa12" => {
                    cfg.kv_format = Some(KvQuantFormat::Nvfp4Gqa12);
                    cfg.kv_nvfp4 = true;
                }
                other => {
                    return Err(CoreError::InvalidConfig(format!(
                        "unsupported kv_format '{other}'; expected full | affine4 | affine8 | nvfp4 | nvfp4_gqa8 | nvfp4_gqa12"
                    )));
                }
            }
        }
        if let Some(v) = obj.get("kv_nvfp4").and_then(Value::as_bool) {
            cfg.kv_nvfp4 = v;
        }
        if let Some(v) = obj.get("max_concurrent_requests").and_then(Value::as_u64) {
            cfg.max_concurrent_requests = (v as usize).clamp(1, 32);
        }
        if let Some(v) = obj
            .get("mtp_enabled")
            .or_else(|| obj.get("enable_mtp"))
            .and_then(Value::as_bool)
        {
            cfg.mtp_enabled = v;
        }
        if let Some(v) = obj.get("num_draft_tokens").and_then(Value::as_u64) {
            cfg.num_draft_tokens = (v as usize).clamp(1, 8);
        }
        if let Some(v) = obj
            .get("dflash_enabled")
            .or_else(|| obj.get("use_dflash"))
            .and_then(Value::as_bool)
        {
            cfg.dflash_enabled = v;
        }
        if let Some(v) = obj.get("prefill_chunk_size").and_then(Value::as_u64) {
            let aligned = ((v as usize).max(64)).div_ceil(16) * 16;
            cfg.prefill_chunk_size = aligned;
        }
        if let Some(v) = obj.get("prefix_cache_max_bytes").and_then(Value::as_u64) {
            cfg.prefix_cache_max_bytes = Some(v);
        }
        if let Some(v) = obj.get("ssd_prefix_cache_max_bytes").and_then(Value::as_u64) {
            cfg.ssd_prefix_cache_max_bytes = Some(v);
        }
        if let Some(v) = obj.get("vision_cache_max_bytes").and_then(Value::as_u64) {
            cfg.vision_cache_max_bytes = Some(v);
        }
        if let Some(v) = obj.get("tree_verify_enabled").and_then(Value::as_bool) {
            cfg.tree_verify_enabled = v;
        }
        if let Some(v) = obj.get("row_exact_verify").and_then(Value::as_bool) {
            cfg.row_exact_verify = v;
        }
        if let Some(v) = obj.get("idle_release_secs").and_then(Value::as_u64) {
            cfg.idle_release_secs = (v > 0).then_some(v);
        }
        if let Some(v) = obj
            .get("context_copy_enabled")
            .or_else(|| obj.get("enable_context_copy"))
            .and_then(Value::as_bool)
        {
            cfg.context_copy_enabled = Some(v);
        }

        Ok(cfg)
    }
}

// ============================================================================
// LlmFactory (ModelFactory Implementation + Dynamic PleMode Selection)
// ============================================================================

/// Text LLM factory estimating runtime memory budgets and selecting `PleMode`
/// dynamically against `0.85 * metal_wired_limit` (v1.2 §6.1).
#[derive(Debug, Clone, Copy, Default)]
pub struct LlmFactory;

impl LlmFactory {
    pub const fn new() -> Self {
        Self
    }

    /// Resolves the concrete [`ResolvedPleMode`] and computes the exact [`MemoryBudget`]
    /// for `entry` under `params` and `hw`.
    ///
    /// Decision formula (Spec §6.1):
    /// - `non_ple + ple + kv_reserve <= 0.85 * metal_wired_limit` -> [`ResolvedPleMode::InRam`]
    /// - Otherwise, if `non_ple + kv_reserve <= 0.90 * metal_wired_limit` -> [`ResolvedPleMode::Ssd`]
    /// - Otherwise (e.g. `<= 32 GB` Mac with `metal_wired_limit = 24 GiB` vs `27.17 GiB` backbone)
    ///   returns `Err(CoreError::Admission(AdmissionError::MetalWiredLimitExceeded { .. }))`.
    pub fn resolve_ple_mode_and_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<(ResolvedPleMode, MemoryBudget), CoreError> {
        if let Some(validate) = crate::models::registry::family_descriptor(&entry.arch)
            .and_then(|d| d.validate_entry)
        {
            validate(entry)?;
        }
        let eff = LlmEffectiveParams::from_value(params)?;
        let breakdown = LlmWeightBreakdown::inspect_entry(entry);
        self.resolve_with_breakdown(&breakdown, &eff, hw)
    }

    /// Deterministic budget & `PleMode` resolver using an explicit [`LlmWeightBreakdown`].
    pub fn resolve_with_breakdown(
        &self,
        breakdown: &LlmWeightBreakdown,
        eff: &LlmEffectiveParams,
        hw: &HardwareProfile,
    ) -> Result<(ResolvedPleMode, MemoryBudget), CoreError> {
        let mtp_bytes = if eff.mtp_enabled {
            breakdown.mtp_bytes
        } else {
            0
        };
        let vision_bytes = if eff.language_only {
            0
        } else {
            breakdown.vision_bytes
        };

        // Base non-PLE resident weights (backbone + optional MTP + optional Vision).
        let base_non_ple = breakdown
            .backbone_bytes
            .saturating_add(mtp_bytes)
            .saturating_add(vision_bytes);

        let ple_small = breakdown.ple_small_bytes;
        let ple_shards = breakdown.ple_shards_bytes;

        let wired_85_pct = ((hw.metal_wired_limit_bytes as u128) * 85 / 100) as u64;
        let wired_90_pct = metal_wired_cap_bytes(hw.metal_wired_limit_bytes);

        let in_ram_resident = base_non_ple
            .saturating_add(ple_small)
            .saturating_add(ple_shards);
        let in_ram_kv =
            estimate_kv_and_runtime_workspace_bytes_for_breakdown(eff, breakdown, in_ram_resident);
        let in_ram_total = in_ram_resident.saturating_add(in_ram_kv);

        // SSD PLE keeps only small projections + bounded 237 MiB `SsdPleRowCache` resident.
        // For DeepSeek-V4.1 mandatory Engram layers, bill the cumulative per-layer SSD cache cap.
        let ssd_row_cache_bytes = if ple_shards > 0 {
            if breakdown.has_required_engram {
                let layers = breakdown.engram_layer_count.max(1) as u64;
                layers.saturating_mul(PLE_ROW_CACHE_MAX_BYTES as u64)
            } else {
                PLE_ROW_CACHE_MAX_BYTES as u64
            }
        } else {
            0
        };
        let ssd_resident = base_non_ple
            .saturating_add(ple_small)
            .saturating_add(ssd_row_cache_bytes);
        let ssd_kv =
            estimate_kv_and_runtime_workspace_bytes_for_breakdown(eff, breakdown, ssd_resident);
        let ssd_total = ssd_resident.saturating_add(ssd_kv);

        let off_resident = if breakdown.has_required_engram {
            in_ram_resident
        } else {
            base_non_ple
        };
        let off_kv =
            estimate_kv_and_runtime_workspace_bytes_for_breakdown(eff, breakdown, off_resident);
        let off_total = off_resident.saturating_add(off_kv);

        let (resolved_mode, resident_weights_bytes, kv_reserve) = match eff.ple_mode {
            PleMode::Auto => {
                if ple_shards == 0 {
                    // Model has no PLE/Engram shards; check base (plus required small Engram) against 90% wired cap.
                    if off_total > wired_90_pct {
                        return Err(CoreError::Admission(
                            AdmissionError::MetalWiredLimitExceeded {
                                required_bytes: off_total,
                                limit_bytes: wired_90_pct,
                            },
                        ));
                    }
                    let mode = if breakdown.has_required_engram && ple_small > 0 {
                        ResolvedPleMode::InRam
                    } else {
                        ResolvedPleMode::Off
                    };
                    (mode, off_resident, off_kv)
                } else if breakdown.is_gguf_ssd_ple {
                    // GGUF `SsdStreamingRows` PLE (e.g. 26.822 GiB Flash-Next) ALWAYS defaults to
                    // `ResolvedPleMode::Ssd` (+237 MiB `SsdPleRowCache`), even on 128 GB M5 Max!
                    if ssd_total > wired_90_pct {
                        return Err(CoreError::Admission(
                            AdmissionError::MetalWiredLimitExceeded {
                                required_bytes: ssd_total,
                                limit_bytes: wired_90_pct,
                            },
                        ));
                    }
                    (ResolvedPleMode::Ssd, ssd_resident, ssd_kv)
                } else if in_ram_total <= wired_85_pct {
                    (ResolvedPleMode::InRam, in_ram_resident, in_ram_kv)
                } else if ssd_total <= wired_90_pct {
                    (ResolvedPleMode::Ssd, ssd_resident, ssd_kv)
                } else {
                    return Err(CoreError::Admission(
                        AdmissionError::MetalWiredLimitExceeded {
                            required_bytes: ssd_total,
                            limit_bytes: wired_90_pct,
                        },
                    ));
                }
            }
            PleMode::InRam => {
                if in_ram_total > wired_90_pct {
                    return Err(CoreError::Admission(
                        AdmissionError::MetalWiredLimitExceeded {
                            required_bytes: in_ram_total,
                            limit_bytes: wired_90_pct,
                        },
                    ));
                }
                (ResolvedPleMode::InRam, in_ram_resident, in_ram_kv)
            }
            PleMode::Ssd => {
                if ssd_total > wired_90_pct {
                    return Err(CoreError::Admission(
                        AdmissionError::MetalWiredLimitExceeded {
                            required_bytes: ssd_total,
                            limit_bytes: wired_90_pct,
                        },
                    ));
                }
                (ResolvedPleMode::Ssd, ssd_resident, ssd_kv)
            }
            PleMode::Off => {
                if breakdown.has_required_engram && (ple_shards > 0 || ple_small > 0) {
                    // DeepSeek-V4.1 Engram tables cannot be disabled; bill InRam honestly!
                    if in_ram_total > wired_90_pct {
                        return Err(CoreError::Admission(
                            AdmissionError::MetalWiredLimitExceeded {
                                required_bytes: in_ram_total,
                                limit_bytes: wired_90_pct,
                            },
                        ));
                    }
                    (ResolvedPleMode::InRam, in_ram_resident, in_ram_kv)
                } else {
                    if off_total > wired_90_pct {
                        return Err(CoreError::Admission(
                            AdmissionError::MetalWiredLimitExceeded {
                                required_bytes: off_total,
                                limit_bytes: wired_90_pct,
                            },
                        ));
                    }
                    (ResolvedPleMode::Off, off_resident, off_kv)
                }
            }
        };

        let metal_wired_bytes = resident_weights_bytes.saturating_add(kv_reserve);
        // Host RSS includes tokenizer tables (~256 MiB), MLX graph buffers, and mmap page cache slack.
        let hard_ram_cap_bytes = metal_wired_bytes.saturating_add(HOST_OVERHEAD_BYTES);

        let budget = MemoryBudget {
            resident_weights_bytes,
            runtime_workspace_bytes: kv_reserve,
            metal_wired_bytes,
            hard_ram_cap_bytes,
        };

        Ok((resolved_mode, budget))
    }
}

/// Fixed DeltaNet recurrent + conv state memory reserved per concurrent request slot.
pub const DELTANET_STATE_PER_SLOT_BYTES: u64 = 64 * MIB;
/// Base activation / Metal scratchpad workspace reserved for active inference.
pub const BASE_ACTIVATION_SCRATCH_BYTES: u64 = 1536 * MIB;
/// Host RSS overhead (tokenizer tables, MLX graph buffers, mmap slack).
pub const HOST_OVERHEAD_BYTES: u64 = 512 * MIB;
/// QSA Lightning Indexer block-key cache bytes per token across all full-attention layers.
pub const INDEXER_BYTES_PER_TOKEN: u64 = 640;
/// Safe default Prefix Cache RAM capacity when `memory_cap_bytes == 0` and no explicit
/// `prefix_cache_max_bytes` was requested (never silently disables prefix caching!).
pub const DEFAULT_UNBOUNDED_PREFIX_CACHE_BYTES: u64 = GIB;

/// Policy matching `3rd/omlx/.../qwen4_exp/cache.py:should_quantize_kv_layer`:
/// For deep stacks (`num_full_layers > 2`), keeps the final QSA full-attention layer
/// in full BF16 precision to preserve output quality while quantizing earlier layers.
/// Shallow stacks (`num_full_layers <= 2`) quantize every full-attention layer.
pub const fn should_quantize_kv_layer(full_layer_idx: usize, num_full_layers: usize) -> bool {
    if num_full_layers <= 2 {
        true
    } else {
        full_layer_idx + 1 < num_full_layers
    }
}

/// Per-token KV cache bytes across all 11 full-attention layers (10 QSA + 1 MTP) for Qwen4-35B.
pub const fn kv_bytes_per_token(kv_bits: Option<i32>) -> u64 {
    match kv_bits {
        Some(2) => 4_096,
        Some(3) => 5_376,
        Some(4) => 6_656,
        Some(5) => 8_064,
        Some(6) => 9_472,
        Some(8) => 12_288,
        _ => 22_528,
    }
}

/// Combined per-token KV + QSA Lightning Indexer bytes for one active request slot (Qwen4-35B default).
pub const fn per_token_kv_indexer_bytes(kv_bits: Option<i32>) -> u64 {
    kv_bytes_per_token(kv_bits) + INDEXER_BYTES_PER_TOKEN
}

fn one_kv_tensor_bytes_per_token(n_kv_heads: u64, head_dim: u64, bits: Option<i32>) -> u64 {
    let elems = n_kv_heads.saturating_mul(head_dim);
    match bits {
        Some(b @ (2 | 3 | 4 | 5 | 6 | 8)) => {
            let b = b as u64;
            let gs = 64u64.min(head_dim.max(1));
            let packed = (elems.saturating_mul(b)).div_ceil(8);
            let meta = (elems / gs.max(1)).saturating_mul(4); // BF16 scale + bias
            packed.saturating_add(meta)
        }
        _ => elems.saturating_mul(2), // BF16
    }
}

/// Dynamically computes per-token KV cache bytes from [`Qwen4TextConfig`] and optional
/// asymmetric `(k_bits, v_bits)`, respecting [`should_quantize_kv_layer`] last-layer protection.
pub fn kv_bytes_per_token_for_config(
    cfg: &Qwen4TextConfig,
    k_bits: Option<i32>,
    v_bits: Option<i32>,
    mtp_enabled: bool,
) -> u64 {
    let n_kv = cfg.num_key_value_heads.max(1) as u64;
    let hd = cfg.head_dim.max(1) as u64;
    let num_full = cfg
        .effective_layer_types()
        .iter()
        .filter(|&&lt| lt == LayerType::FullAttention)
        .count();

    let full_layer_bytes = one_kv_tensor_bytes_per_token(n_kv, hd, None)
        .saturating_add(one_kv_tensor_bytes_per_token(n_kv, hd, None));
    let quant_layer_bytes = one_kv_tensor_bytes_per_token(n_kv, hd, k_bits)
        .saturating_add(one_kv_tensor_bytes_per_token(n_kv, hd, v_bits));

    let mut total = 0u64;
    for i in 0..num_full {
        if (k_bits.is_some() || v_bits.is_some()) && should_quantize_kv_layer(i, num_full) {
            total = total.saturating_add(quant_layer_bytes);
        } else {
            total = total.saturating_add(full_layer_bytes);
        }
    }
    if mtp_enabled
        && let Some(mtp) = cfg.effective_mtp()
    {
        let mtp_layers = mtp.num_hidden_layers.max(1) as u64;
        let per_mtp = if k_bits.is_some() || v_bits.is_some() {
            quant_layer_bytes
        } else {
            full_layer_bytes
        };
        total = total.saturating_add(mtp_layers.saturating_mul(per_mtp));
    }
    total
}

/// Dynamically computes per-token QSA Lightning Indexer bytes from [`Qwen4TextConfig`].
pub fn indexer_bytes_per_token_for_config(cfg: &Qwen4TextConfig, mtp_enabled: bool) -> u64 {
    let num_full = cfg
        .effective_layer_types()
        .iter()
        .filter(|&&lt| lt == LayerType::FullAttention)
        .count() as u64;
    let mtp_extra = if mtp_enabled {
        cfg.effective_mtp()
            .map(|m| m.num_hidden_layers.max(1) as u64)
            .unwrap_or(0)
    } else {
        0
    };
    let ratio = cfg.indexer_compress_ratio.max(1) as u64;
    // BF16 block key vector (`indexer_head_dim * 2` bytes) amortized over `compress_ratio` tokens.
    let per_layer = ((cfg.indexer_head_dim.max(1) as u64) * 2).div_ceil(ratio);
    (num_full.saturating_add(mtp_extra)).saturating_mul(per_layer)
}

/// Dynamically computes combined per-token KV + Indexer bytes from [`Qwen4TextConfig`].
pub fn per_token_kv_indexer_bytes_for_config(
    cfg: &Qwen4TextConfig,
    k_bits: Option<i32>,
    v_bits: Option<i32>,
    mtp_enabled: bool,
) -> u64 {
    kv_bytes_per_token_for_config(cfg, k_bits, v_bits, mtp_enabled)
        .saturating_add(indexer_bytes_per_token_for_config(cfg, mtp_enabled))
}

/// Dynamically computes fixed DeltaNet recurrent + conv + PLE state bytes per active slot.
pub fn deltanet_state_bytes_for_config(cfg: &Qwen4TextConfig) -> u64 {
    let num_linear = cfg
        .effective_layer_types()
        .iter()
        .filter(|&&lt| lt == LayerType::LinearAttention)
        .count() as u64;
    let hv = cfg.linear_num_value_heads.max(1) as u64;
    let hk = cfg.linear_num_key_heads.max(1) as u64;
    let dv = cfg.linear_value_head_dim.max(1) as u64;
    let dk = cfg.linear_key_head_dim.max(1) as u64;
    let conv_k = cfg.linear_conv_kernel_dim.saturating_sub(1).max(0) as u64;
    let conv_dim = hk * dk * 2 + hv * dv;
    let rec_per_layer = hv * dv * dk * 4; // Float32 recurrent state
    let conv_per_layer = conv_k * conv_dim * 2; // BF16 conv state
    let ple_conv = if !cfg.ple_layer_ids.is_empty() {
        let state_len =
            (cfg.ple_conv_kernel_size.saturating_sub(1).max(0) * cfg.ngram_size.max(1)) as u64;
        state_len * (cfg.hc_count.max(1) as u64) * (cfg.hidden_size.max(1) as u64) * 2
    } else {
        0
    };
    num_linear
        .saturating_mul(rec_per_layer.saturating_add(conv_per_layer))
        .saturating_add(ple_conv)
}

/// Application-level memory budget split enforced inside `memory_cap_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeMemoryPlan {
    /// Total active reserve: `resident_weights + workspace + concurrent * (deltanet + max_context * per_tok)`.
    pub active_reserve_bytes: u64,
    /// Hard byte cap granted to [`crate::BlockPagedPrefixCache`] / [`crate::PrefixCachePool`] from remaining headroom.
    pub prefix_cache_max_bytes: u64,
    /// Effective `max_context` after clamping to fit inside `memory_cap_bytes`.
    pub effective_max_context: usize,
}

fn default_unbounded_prefix_cap(
    resident_weights_bytes: u64,
    active_reserve_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> u64 {
    if let Some(hw) = hw {
        let wired_headroom = hw
            .metal_wired_limit_bytes
            .saturating_sub(active_reserve_bytes.max(resident_weights_bytes));
        let quarter = wired_headroom / 4;
        if quarter >= 256 * MIB {
            return quarter.min(4 * GIB);
        }
        return (256 * MIB).min(wired_headroom.max(64 * MIB));
    }
    DEFAULT_UNBOUNDED_PREFIX_CACHE_BYTES
}

/// Enforces `memory_cap_bytes` at the application layer (Qwen4-35B default constants).
///
/// When `memory_cap_bytes == 0` and `eff.prefix_cache_max_bytes.is_none()`, allocates a
/// safe default prefix cache budget ([`DEFAULT_UNBOUNDED_PREFIX_CACHE_BYTES`]) instead of
/// silently disabling prefix caching.
pub fn plan_runtime_memory_caps(
    eff: &mut LlmEffectiveParams,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
) -> RuntimeMemoryPlan {
    let per_tok = per_token_kv_indexer_bytes(eff.effective_kv_k_bits());
    plan_runtime_memory_caps_inner(
        eff,
        resident_weights_bytes,
        memory_cap_bytes,
        per_tok,
        DELTANET_STATE_PER_SLOT_BYTES,
        None,
    )
}

pub fn kv_bytes_per_token_for_format(
    cfg: &Qwen4TextConfig,
    kv_format: KvQuantFormat,
    k_bits: Option<i32>,
    v_bits: Option<i32>,
    mtp_enabled: bool,
) -> u64 {
    if kv_format.is_nvfp4() {
        let n_kv = cfg.num_key_value_heads.max(1) as u64;
        let hd = cfg.head_dim.max(1) as u64;
        let num_full = cfg
            .effective_layer_types()
            .iter()
            .filter(|&&lt| lt == LayerType::FullAttention)
            .count();
        let elems = n_kv.saturating_mul(hd);
        // Exact 4.5 bpw: 8B codes + 1B E4M3 scale per 16 values = 9 bytes / 16 values per tensor (K or V).
        let nvfp4_layer_bytes = (elems.saturating_mul(9) / 16).saturating_mul(2);
        let full_layer_bytes = elems.saturating_mul(4); // BF16 K + V
        let mut total = 0u64;
        for i in 0..num_full {
            if should_quantize_kv_layer(i, num_full) {
                total = total.saturating_add(nvfp4_layer_bytes);
            } else {
                total = total.saturating_add(full_layer_bytes);
            }
        }
        if mtp_enabled
            && let Some(mtp) = cfg.effective_mtp()
        {
            let mtp_layers = mtp.num_hidden_layers.max(1) as u64;
            total = total.saturating_add(mtp_layers.saturating_mul(nvfp4_layer_bytes));
        }
        return total;
    }
    kv_bytes_per_token_for_config(cfg, k_bits, v_bits, mtp_enabled)
}

/// Dynamically enforces `memory_cap_bytes` using exact per-token KV/Indexer and DeltaNet
/// byte counts derived from `text_cfg` and optional [`HardwareProfile`].
pub fn plan_runtime_memory_caps_for_config(
    eff: &mut LlmEffectiveParams,
    text_cfg: &Qwen4TextConfig,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> RuntimeMemoryPlan {
    let kv_format = eff.effective_kv_format(Some(text_cfg));
    let per_tok = kv_bytes_per_token_for_format(
        text_cfg,
        kv_format,
        eff.effective_kv_k_bits(),
        eff.effective_kv_v_bits(),
        eff.mtp_enabled,
    )
    .saturating_add(indexer_bytes_per_token_for_config(
        text_cfg,
        eff.mtp_enabled,
    ));
    let dn_slot = deltanet_state_bytes_for_config(text_cfg);
    plan_runtime_memory_caps_inner(
        eff,
        resident_weights_bytes,
        memory_cap_bytes,
        per_tok,
        dn_slot,
        hw,
    )
}

/// Dynamically enforces `memory_cap_bytes` using exact per-token KV/Indexer and DeltaNet
/// byte counts derived from `breakdown.geometry` (automatically enforcing full 2 B/elem BF16
/// KV billing on non-Qwen4 architectures where `supports_kv_quant == false`).
pub fn plan_runtime_memory_caps_for_breakdown(
    eff: &mut LlmEffectiveParams,
    breakdown: &LlmWeightBreakdown,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> RuntimeMemoryPlan {
    let is_nvfp4 = eff.kv_nvfp4 || eff.kv_format.is_some_and(KvQuantFormat::is_nvfp4);
    let (per_tok, dn_slot) = if let Some(geom) = breakdown.geometry {
        (
            geom.per_token_kv_indexer_bytes(
                is_nvfp4,
                eff.effective_kv_k_bits(),
                eff.effective_kv_v_bits(),
                eff.mtp_enabled,
            ),
            geom.deltanet_state_per_slot_bytes(),
        )
    } else {
        (
            per_token_kv_indexer_bytes(eff.effective_kv_k_bits()),
            DELTANET_STATE_PER_SLOT_BYTES,
        )
    };
    plan_runtime_memory_caps_inner(
        eff,
        resident_weights_bytes,
        memory_cap_bytes,
        per_tok,
        dn_slot,
        hw,
    )
}

/// High-resident weight threshold (`48 GiB`) above which default chunked-prefill
/// activation scratch and prefix reserve are tightened so Flash-Next 256K INT8
/// `--language-only` stays strictly `<= 58 GiB`.
const HIGH_RESIDENT_WEIGHT_THRESHOLD_BYTES: u64 = 48 * GIB;
/// Tightened activation scratchpad for high-resident models using chunked prefill (640 MiB).
const HIGH_RESIDENT_ACTIVATION_SCRATCH_BYTES: u64 = 640 * MIB;
/// Tightened default prefix reserve for high-resident models (128 MiB).
const HIGH_RESIDENT_PREFIX_RESERVE_BYTES: u64 = 128 * MIB;

/// Returns the activation / Metal scratchpad reserve for a given resident weight footprint.
#[inline]
pub const fn activation_scratch_bytes_for_resident(resident_weights_bytes: u64) -> u64 {
    if resident_weights_bytes >= HIGH_RESIDENT_WEIGHT_THRESHOLD_BYTES {
        HIGH_RESIDENT_ACTIVATION_SCRATCH_BYTES
    } else {
        BASE_ACTIVATION_SCRATCH_BYTES
    }
}

fn plan_runtime_memory_caps_inner(
    eff: &mut LlmEffectiveParams,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
    per_tok: u64,
    deltanet_per_slot_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> RuntimeMemoryPlan {
    let concurrent = eff.max_concurrent_requests.max(1) as u64;
    let activation_scratch = activation_scratch_bytes_for_resident(resident_weights_bytes);
    let workspace_fixed = activation_scratch
        .saturating_add(HOST_OVERHEAD_BYTES)
        .saturating_add(concurrent.saturating_mul(deltanet_per_slot_bytes));
    let fixed_base = resident_weights_bytes.saturating_add(workspace_fixed);

    if memory_cap_bytes > 0 {
        let remaining_for_kv = memory_cap_bytes.saturating_sub(fixed_base);
        let per_ctx_tok_all = concurrent.saturating_mul(per_tok).max(1);
        let max_fit_ctx = (remaining_for_kv / per_ctx_tok_all) as usize;
        let clamped_fit = if max_fit_ctx >= 16 {
            (max_fit_ctx / 16) * 16
        } else {
            max_fit_ctx.max(1)
        };
        if eff.max_context > clamped_fit {
            eff.max_context = clamped_fit;
        }
    }

    let active_kv_bytes = concurrent
        .saturating_mul(eff.max_context as u64)
        .saturating_mul(per_tok);
    let active_reserve_bytes = fixed_base.saturating_add(active_kv_bytes);

    let prefix_cache_max_bytes = if memory_cap_bytes > 0 {
        let headroom = memory_cap_bytes.saturating_sub(active_reserve_bytes);
        eff.prefix_cache_max_bytes
            .unwrap_or(headroom / 2)
            .min(headroom)
    } else {
        eff.prefix_cache_max_bytes.unwrap_or_else(|| {
            default_unbounded_prefix_cap(resident_weights_bytes, active_reserve_bytes, hw)
        })
    };

    RuntimeMemoryPlan {
        active_reserve_bytes,
        prefix_cache_max_bytes,
        effective_max_context: eff.max_context,
    }
}

/// Estimates KV cache + DeltaNet recurrent state + QSA indexer + prefix cache + activation
/// working set bytes for Qwen4-MoE.
///
/// For Qwen4-35B-A3B (10 QSA Full-Attn layers + 1 MTP layer, 2 KV heads, head_dim=256):
/// - BF16 KV: 11 * 2 * 2 * 256 * 2 = 22,528 B/token (~704 MiB at 32K context)
/// - 8-bit KV: ~12,288 B/token; 4-bit KV: ~6,656 B/token
/// - 10 QSA indexer block caches: ~640 B/token (~20 MiB at 32K context)
/// - 30 DeltaNet states (F32 `[32, 128, 128]`): ~60 MiB/slot
/// - Base activation scratch + prefix cache reserve: ~1.5 GiB (scaled up when memory allows)
pub fn estimate_kv_and_runtime_workspace_bytes(eff: &LlmEffectiveParams) -> u64 {
    let is_nvfp4 = eff.kv_nvfp4
        || eff.kv_format.is_some_and(KvQuantFormat::is_nvfp4);
    let per_tok = if is_nvfp4 {
        // 11 layers * (2 KV * 256 D * 9/8 B = 576 B) + 640 B indexer = 6,976 B/tok (4.5 bpw)
        11 * (2 * 256 * 9 / 8) + INDEXER_BYTES_PER_TOKEN
    } else {
        per_token_kv_indexer_bytes(eff.kv_bits)
    };
    let per_slot_kv = (eff.max_context as u64)
        .saturating_mul(per_tok)
        .saturating_add(DELTANET_STATE_PER_SLOT_BYTES);

    let concurrent = eff.max_concurrent_requests.max(1) as u64;
    let active_kv_total = per_slot_kv.saturating_mul(concurrent);

    // Activation scratch + bounded prefix cache reserve (at least 1.5 GiB).
    let prefix_reserve = eff
        .prefix_cache_max_bytes
        .unwrap_or_else(|| per_slot_kv.min(2 * GIB));

    active_kv_total
        .saturating_add(BASE_ACTIVATION_SCRATCH_BYTES)
        .saturating_add(prefix_reserve)
}

/// Estimates KV cache + DeltaNet recurrent state + QSA indexer + prefix cache + activation
/// working set bytes using the real model geometry carried on `breakdown` (falling back to
/// Qwen4-35B constants if `breakdown.geometry` is absent) and tightening default scratch /
/// prefix reserves for high-resident models (`>= 48 GiB`, e.g. Flash-Next 256K INT8
/// `--language-only <= 58 GiB`).
pub fn estimate_kv_and_runtime_workspace_bytes_for_breakdown(
    eff: &LlmEffectiveParams,
    breakdown: &LlmWeightBreakdown,
    resident_weights_bytes: u64,
) -> u64 {
    let is_nvfp4 = eff.kv_nvfp4 || eff.kv_format.is_some_and(KvQuantFormat::is_nvfp4);
    let (per_tok, dn_per_slot) = if let Some(geom) = breakdown.geometry {
        (
            geom.per_token_kv_indexer_bytes(
                is_nvfp4,
                eff.effective_kv_k_bits(),
                eff.effective_kv_v_bits(),
                eff.mtp_enabled,
            ),
            geom.deltanet_state_per_slot_bytes(),
        )
    } else {
        let pt = if is_nvfp4 {
            11 * (2 * 256 * 9 / 8) + INDEXER_BYTES_PER_TOKEN
        } else {
            per_token_kv_indexer_bytes(eff.kv_bits)
        };
        (pt, DELTANET_STATE_PER_SLOT_BYTES)
    };

    let per_slot_kv = (eff.max_context as u64)
        .saturating_mul(per_tok)
        .saturating_add(dn_per_slot);
    let concurrent = eff.max_concurrent_requests.max(1) as u64;
    let active_kv_total = per_slot_kv.saturating_mul(concurrent);

    let activation_scratch = activation_scratch_bytes_for_resident(resident_weights_bytes);
    let prefix_reserve = eff.prefix_cache_max_bytes.unwrap_or_else(|| {
        if resident_weights_bytes >= HIGH_RESIDENT_WEIGHT_THRESHOLD_BYTES {
            per_slot_kv.min(HIGH_RESIDENT_PREFIX_RESERVE_BYTES)
        } else {
            per_slot_kv.min(2 * GIB)
        }
    });

    active_kv_total
        .saturating_add(activation_scratch)
        .saturating_add(prefix_reserve)
}

impl ModelFactory for LlmFactory {
    fn kind(&self) -> ModelKind {
        ModelKind::Llm
    }

    fn supports(&self, entry: &ModelEntry) -> bool {
        entry.kind == ModelKind::Llm
            && (crate::models::registry::is_supported_llm_arch(&entry.arch)
                || matches!(entry.arch, ArchitectureId::Unknown(_)))
    }

    fn estimate_budget(
        &self,
        entry: &ModelEntry,
        params: &Value,
        hw: &HardwareProfile,
    ) -> Result<MemoryBudget, CoreError> {
        let (_mode, budget) = self.resolve_ple_mode_and_budget(entry, params, hw)?;
        Ok(budget)
    }
}
