//! Localized LLM family registry (`LlmFamilyDescriptor`).
//!
//! Each supported modern LLM architecture registers its fallback weight footprint,
//! default model geometry, optional entry validation, runtime memory-cap planner,
//! and concrete [`LlmModel`] loader in a single table so adding or updating a family
//! stays localized instead of fanning across `config.rs`, `models/mod.rs`, and `server.rs`.

use std::collections::HashSet;

use rumlx_core::{ArchitectureId, CoreError, GIB, HardwareProfile, ModelEntry};
use rumlx_mlx::MlxError;
use serde_json::Value;

use crate::config::{
    LlmEffectiveParams, LlmModelGeometry, LlmWeightBreakdown, QWEN4_OQ6E_BACKBONE_BYTES,
    Qwen4MoeConfig, ResolvedPleMode, RuntimeMemoryPlan, plan_runtime_memory_caps_for_breakdown,
    plan_runtime_memory_caps_for_config, validate_deepseek_v41_flash_path,
};
use crate::models::deepseek_v41::DeepSeekV41FlashModel;
use crate::models::gemma4::Gemma4Model;
use crate::models::glm4_moe::Glm4MoeModel;
use crate::models::inkling2::Inkling2Model;
use crate::models::inkling_small::InklingSmallModel;
use crate::models::qwen35::Qwen35Model;
use crate::qwen4::model::Qwen4Model;
use crate::traits::LlmModel;

/// Per-architecture descriptor unifying geometry defaults, admission validation,
/// runtime memory-cap planning, and concrete model loading.
pub struct LlmFamilyDescriptor {
    pub arch: ArchitectureId,
    pub fallback_backbone_bytes: u64,
    pub default_geometry: fn(moe_weight_bytes: u64) -> LlmModelGeometry,
    pub inspect_config_geometry: Option<fn(&Value) -> Option<LlmModelGeometry>>,
    pub finalize_breakdown: Option<fn(&mut LlmWeightBreakdown)>,
    pub validate_entry: Option<fn(&ModelEntry) -> Result<(), CoreError>>,
    pub plan_memory_caps: fn(
        &ModelEntry,
        &mut LlmEffectiveParams,
        u64,
        u64,
        Option<&HardwareProfile>,
    ) -> RuntimeMemoryPlan,
    pub load_model: fn(
        &ModelEntry,
        &LlmEffectiveParams,
        ResolvedPleMode,
    ) -> Result<Box<dyn LlmModel>, MlxError>,
}

fn config_text_section(val: &Value) -> &Value {
    val.get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(val)
}

fn read_config_u64(text: &Value, root: &Value, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = text.get(k).or_else(|| root.get(k)).and_then(Value::as_u64) {
            return Some(v);
        }
    }
    None
}

fn base_config_geometry(
    val: &Value,
    default_geometry: fn(u64) -> LlmModelGeometry,
) -> (LlmModelGeometry, &Value) {
    let text = config_text_section(val);
    let mut base = default_geometry(0);
    base.supports_kv_quant = false;
    if let Some(n) = read_config_u64(text, val, &["num_hidden_layers", "n_layers"]) {
        base.num_hidden_layers = n.max(1) as u32;
    }
    if let Some(n) = read_config_u64(text, val, &["num_key_value_heads", "n_kv_heads"]) {
        base.num_key_value_heads = n.max(1) as u32;
    }
    if let Some(d) = read_config_u64(text, val, &["head_dim"]) {
        base.head_dim = d.max(1) as u32;
    } else if let (Some(h), Some(nh)) = (
        read_config_u64(text, val, &["hidden_size", "dim"]),
        read_config_u64(text, val, &["num_attention_heads", "n_heads"]),
    ) && nh > 0
    {
        base.head_dim = (h / nh).max(1) as u32;
    }
    (base, text)
}

fn apply_moe_counts(text: &Value, root: &Value, base: &mut LlmModelGeometry) {
    if let Some(e) = read_config_u64(text, root, &["n_routed_experts", "num_experts"]) {
        base.num_experts = e as u32;
    }
    if let Some(k) = read_config_u64(text, root, &["num_experts_per_tok", "n_activated_experts"]) {
        base.num_experts_per_tok = k as u32;
    }
}

fn inspect_qwen35_config_geometry(val: &Value) -> Option<LlmModelGeometry> {
    let (mut base, text) = base_config_geometry(val, default_qwen35_geometry);
    if let Some(arr) = text
        .get("layer_types")
        .or_else(|| val.get("layer_types"))
        .and_then(Value::as_array)
        && !arr.is_empty()
    {
        let mut full = 0u32;
        let mut linear = 0u32;
        for item in arr {
            if item.as_str() == Some("linear_attention") {
                linear += 1;
            } else {
                full += 1;
            }
        }
        base.num_hidden_layers = (full + linear).max(1);
        base.num_full_attention_layers = full;
        base.num_linear_attention_layers = linear;
    } else {
        let interval = read_config_u64(text, val, &["full_attention_interval"])
            .unwrap_or(4)
            .max(1) as u32;
        let full = (base.num_hidden_layers / interval).max(1);
        base.num_full_attention_layers = full;
        base.num_linear_attention_layers = base.num_hidden_layers.saturating_sub(full);
    }
    if let Some(v) = read_config_u64(text, val, &["linear_num_key_heads"]) {
        base.linear_num_key_heads = v.max(1) as u32;
    }
    if let Some(v) = read_config_u64(text, val, &["linear_num_value_heads"]) {
        base.linear_num_value_heads = v.max(1) as u32;
    }
    if let Some(v) = read_config_u64(text, val, &["linear_key_head_dim"]) {
        base.linear_key_head_dim = v.max(1) as u32;
    }
    if let Some(v) = read_config_u64(text, val, &["linear_value_head_dim"]) {
        base.linear_value_head_dim = v.max(1) as u32;
    }
    if let Some(v) = read_config_u64(text, val, &["linear_conv_kernel_dim"]) {
        base.linear_conv_kernel_dim = v.max(1) as u32;
    }
    base.indexer_head_dim = 0;
    apply_moe_counts(text, val, &mut base);
    Some(base)
}

fn inspect_inkling2_config_geometry(val: &Value) -> Option<LlmModelGeometry> {
    let (mut base, text) = base_config_geometry(val, default_inkling2_geometry);
    let n = base.num_hidden_layers as usize;
    let schedule_layers: Vec<usize> = if let Some(lp) = text
        .get("loop_config")
        .or_else(|| val.get("loop_config"))
        .and_then(Value::as_object)
    {
        let cs = lp.get("core_start").and_then(Value::as_u64).unwrap_or(0) as usize;
        let ce = lp.get("core_end").and_then(Value::as_u64).unwrap_or(0) as usize;
        let np = lp.get("num_passes").and_then(Value::as_u64).unwrap_or(1) as usize;
        if cs > 0 && cs < ce && ce <= n && np > 0 {
            let mut s = Vec::with_capacity(cs + np * (ce - cs) + (n - ce));
            for i in 0..cs {
                s.push(i);
            }
            for _ in 0..np {
                for i in cs..ce {
                    s.push(i);
                }
            }
            for i in ce..n {
                s.push(i);
            }
            s
        } else {
            (0..n).collect()
        }
    } else {
        (0..n).collect()
    };
    let local_ids: Option<HashSet<usize>> = text
        .get("local_layer_ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        });
    let layer_types: Option<Vec<&str>> = text
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect());
    let block = read_config_u64(text, val, &["n_layers_per_attn_res_block"])
        .unwrap_or(6)
        .max(1) as usize;
    let mut full = 0u32;
    for &li in &schedule_layers {
        let is_sliding = if let Some(ref lt) = layer_types
            && let Some(&t) = lt.get(li)
        {
            t == "hybrid_sliding" || t == "sliding_attention"
        } else if let Some(ref locals) = local_ids {
            locals.contains(&li)
        } else {
            !(li + 1).is_multiple_of(block)
        };
        if !is_sliding {
            full += 1;
        }
    }
    base.num_hidden_layers = schedule_layers.len().max(1) as u32;
    base.num_full_attention_layers = full.max(1);
    base.num_linear_attention_layers = 0;
    base.indexer_head_dim = 0;
    apply_moe_counts(text, val, &mut base);
    Some(base)
}

fn inspect_inkling_small_config_geometry(val: &Value) -> Option<LlmModelGeometry> {
    let (mut base, text) = base_config_geometry(val, default_inkling_small_geometry);
    let n = base.num_hidden_layers as usize;
    let local_ids: Option<HashSet<usize>> = text
        .get("local_layer_ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        });
    let layer_types: Option<Vec<&str>> = text
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect());
    let full = if let Some(ref lt) = layer_types
        && lt.len() == n
    {
        lt.iter()
            .filter(|&&t| t != "hybrid_sliding" && t != "sliding_attention")
            .count() as u32
    } else if let Some(ref locals) = local_ids {
        (0..n).filter(|i| !locals.contains(i)).count() as u32
    } else {
        base.num_hidden_layers
    };
    base.num_full_attention_layers = full.max(1);
    base.num_linear_attention_layers = 0;
    base.indexer_head_dim = 0;
    apply_moe_counts(text, val, &mut base);
    Some(base)
}

fn inspect_glm4_moe_config_geometry(val: &Value) -> Option<LlmModelGeometry> {
    let (mut base, text) = base_config_geometry(val, default_glm4_moe_geometry);
    base.num_full_attention_layers = base.num_hidden_layers;
    base.num_linear_attention_layers = 0;
    base.indexer_head_dim = 0;
    apply_moe_counts(text, val, &mut base);
    Some(base)
}

fn inspect_gemma4_config_geometry(val: &Value) -> Option<LlmModelGeometry> {
    let (mut base, text) = base_config_geometry(val, default_gemma4_geometry);
    let n = base.num_hidden_layers as usize;
    let num_shared = read_config_u64(text, val, &["num_kv_shared_layers"]).unwrap_or(0) as usize;
    let active_kv_layers = n.saturating_sub(num_shared);
    let pattern = read_config_u64(text, val, &["sliding_window_pattern"])
        .unwrap_or(5)
        .max(1) as usize;
    let full = if let Some(arr) = text.get("layer_types").and_then(Value::as_array)
        && !arr.is_empty()
    {
        arr.iter()
            .take(active_kv_layers)
            .filter(|v| v.as_str() == Some("full_attention"))
            .count() as u32
    } else {
        (0..active_kv_layers)
            .filter(|&i| (i + 1).is_multiple_of(pattern))
            .count() as u32
    };
    base.num_full_attention_layers = full.max(1);
    base.num_linear_attention_layers = 0;
    if let Some(gd) = read_config_u64(text, val, &["global_head_dim"]) {
        base.head_dim = gd.max(1) as u32;
    }
    if let Some(gn) = read_config_u64(text, val, &["num_global_key_value_heads"]) {
        base.num_key_value_heads = gn.max(1) as u32;
    }
    base.indexer_head_dim = 0;
    apply_moe_counts(text, val, &mut base);
    Some(base)
}

fn inspect_deepseek_v41_config_geometry(val: &Value) -> Option<LlmModelGeometry> {
    let (mut base, text) = base_config_geometry(val, default_deepseek_v41_geometry);
    let kv_sources = text
        .get("kv_source_layer_ids")
        .or_else(|| text.get("kv_source_layers"))
        .or_else(|| val.get("kv_source_layer_ids"))
        .or_else(|| val.get("kv_source_layers"))
        .and_then(Value::as_array)
        .map(|a| a.len() as u32)
        .filter(|&c| c > 0);
    base.num_full_attention_layers = kv_sources.unwrap_or(base.num_hidden_layers);
    base.num_linear_attention_layers = 0;
    if let Some(idx_d) = read_config_u64(text, val, &["index_head_dim"]) {
        base.indexer_head_dim = idx_d as u32;
    }
    if let Some(ratios) = text
        .get("compress_ratios")
        .or_else(|| val.get("compress_ratios"))
        .and_then(Value::as_array)
        && let Some(r) = ratios.iter().filter_map(Value::as_u64).find(|&r| r > 0)
    {
        base.indexer_compress_ratio = r as u32;
    }
    apply_moe_counts(text, val, &mut base);
    Some(base)
}

fn finalize_deepseek_v41_breakdown(b: &mut LlmWeightBreakdown) {
    if b.ple_shards_bytes > 0 || b.ple_small_bytes > 0 {
        b.has_required_engram = true;
        if b.engram_layer_count == 0 && b.ple_shards_bytes > 0 {
            b.engram_layer_count = 1;
        }
    }
}

fn plan_breakdown_memory_caps(
    entry: &ModelEntry,
    eff: &mut LlmEffectiveParams,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> RuntimeMemoryPlan {
    let breakdown = LlmWeightBreakdown::inspect_entry(entry);
    plan_runtime_memory_caps_for_breakdown(
        eff,
        &breakdown,
        resident_weights_bytes,
        memory_cap_bytes,
        hw,
    )
}

fn plan_qwen4_memory_caps(
    entry: &ModelEntry,
    eff: &mut LlmEffectiveParams,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> RuntimeMemoryPlan {
    if let Ok(cfg) = Qwen4MoeConfig::from_model_dir(&entry.path) {
        plan_runtime_memory_caps_for_config(
            eff,
            &cfg.text_config,
            resident_weights_bytes,
            memory_cap_bytes,
            hw,
        )
    } else {
        plan_breakdown_memory_caps(entry, eff, resident_weights_bytes, memory_cap_bytes, hw)
    }
}

fn default_qwen4_geometry(_moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry::qwen4_35b_default()
}

fn default_qwen35_geometry(moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry {
        num_hidden_layers: 40,
        num_full_attention_layers: 10,
        num_linear_attention_layers: 30,
        num_key_value_heads: 2,
        head_dim: 256,
        indexer_head_dim: 0,
        indexer_compress_ratio: 1,
        linear_num_key_heads: 16,
        linear_num_value_heads: 32,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        has_mtp: false,
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_weight_bytes,
        supports_kv_quant: false,
    }
}

fn default_inkling2_geometry(moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry {
        num_hidden_layers: 48,
        num_full_attention_layers: 8,
        num_linear_attention_layers: 0,
        num_key_value_heads: 8,
        head_dim: 128,
        indexer_head_dim: 0,
        indexer_compress_ratio: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        has_mtp: true,
        num_experts: 128,
        num_experts_per_tok: 8,
        moe_weight_bytes,
        supports_kv_quant: false,
    }
}

fn default_inkling_small_geometry(_moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry {
        num_hidden_layers: 24,
        num_full_attention_layers: 24,
        num_linear_attention_layers: 0,
        num_key_value_heads: 4,
        head_dim: 128,
        indexer_head_dim: 0,
        indexer_compress_ratio: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        has_mtp: true,
        num_experts: 0,
        num_experts_per_tok: 0,
        moe_weight_bytes: 0,
        supports_kv_quant: false,
    }
}

fn default_glm4_moe_geometry(moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry {
        num_hidden_layers: 48,
        num_full_attention_layers: 48,
        num_linear_attention_layers: 0,
        num_key_value_heads: 4,
        head_dim: 128,
        indexer_head_dim: 0,
        indexer_compress_ratio: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        has_mtp: false,
        num_experts: 128,
        num_experts_per_tok: 8,
        moe_weight_bytes,
        supports_kv_quant: false,
    }
}

fn default_gemma4_geometry(moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry {
        num_hidden_layers: 30,
        num_full_attention_layers: 6,
        num_linear_attention_layers: 0,
        num_key_value_heads: 4,
        head_dim: 256,
        indexer_head_dim: 0,
        indexer_compress_ratio: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        has_mtp: false,
        num_experts: 128,
        num_experts_per_tok: 8,
        moe_weight_bytes,
        supports_kv_quant: false,
    }
}

fn default_deepseek_v41_geometry(moe_weight_bytes: u64) -> LlmModelGeometry {
    LlmModelGeometry {
        num_hidden_layers: 32,
        num_full_attention_layers: 16,
        num_linear_attention_layers: 0,
        num_key_value_heads: 4,
        head_dim: 128,
        indexer_head_dim: 64,
        indexer_compress_ratio: 2,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        has_mtp: true,
        num_experts: 128,
        num_experts_per_tok: 8,
        moe_weight_bytes,
        supports_kv_quant: false,
    }
}

fn validate_deepseek_v41_entry(entry: &ModelEntry) -> Result<(), CoreError> {
    validate_deepseek_v41_flash_path(&entry.path, entry.disk_bytes)
}

fn load_qwen4_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let model = Qwen4Model::load_from_dir(
        &entry.id,
        &entry.path,
        resolved_ple_mode,
        params.language_only,
        params.mtp_enabled,
        params.dflash_enabled,
    )?;
    Ok(Box::new(model))
}

fn load_qwen35_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    _resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let model = Qwen35Model::load_from_path_with_context(
        &entry.id,
        &entry.path,
        params.language_only,
        params.mtp_enabled,
        params.dflash_enabled,
        Some(params.max_context),
    )?;
    Ok(Box::new(model))
}

fn load_inkling2_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    _resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let load_dspark = params.dflash_enabled || params.mtp_enabled;
    let model = Inkling2Model::load_from_path(
        &entry.id,
        &entry.path,
        params.language_only,
        load_dspark,
    )?;
    Ok(Box::new(model))
}

fn load_inkling_small_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    _resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let model = InklingSmallModel::load_from_dir(
        &entry.id,
        &entry.path,
        params.language_only,
        params.mtp_enabled,
    )?;
    Ok(Box::new(model))
}

fn load_glm4_moe_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    _resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let context_copy_enabled = params.context_copy_enabled.unwrap_or(params.mtp_enabled);
    let model = Glm4MoeModel::load_from_dir(&entry.id, &entry.path, context_copy_enabled)?;
    Ok(Box::new(model))
}

fn load_gemma4_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    _resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let model = Gemma4Model::load_from_dir(
        &entry.id,
        &entry.path,
        params.language_only,
        params.mtp_enabled,
    )?;
    Ok(Box::new(model))
}

fn load_deepseek_v41_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    validate_deepseek_v41_entry(entry).map_err(MlxError::Core)?;
    let enable_dspark = params.mtp_enabled || params.dflash_enabled;
    let model = DeepSeekV41FlashModel::load_from_dir(
        &entry.id,
        &entry.path,
        resolved_ple_mode,
        enable_dspark,
    )?;
    Ok(Box::new(model))
}

const GLM4_MOE_FALLBACK_BACKBONE_BYTES: u64 = 21 * GIB + GIB / 2;

/// Canonical registry of all 7 supported modern LLM families.
pub static LLM_FAMILIES: [LlmFamilyDescriptor; 7] = [
    LlmFamilyDescriptor {
        arch: ArchitectureId::Qwen4Moe,
        fallback_backbone_bytes: QWEN4_OQ6E_BACKBONE_BYTES,
        default_geometry: default_qwen4_geometry,
        inspect_config_geometry: None,
        finalize_breakdown: None,
        validate_entry: None,
        plan_memory_caps: plan_qwen4_memory_caps,
        load_model: load_qwen4_model,
    },
    LlmFamilyDescriptor {
        arch: ArchitectureId::Qwen35,
        fallback_backbone_bytes: 20 * GIB,
        default_geometry: default_qwen35_geometry,
        inspect_config_geometry: Some(inspect_qwen35_config_geometry),
        finalize_breakdown: None,
        validate_entry: None,
        plan_memory_caps: plan_breakdown_memory_caps,
        load_model: load_qwen35_model,
    },
    LlmFamilyDescriptor {
        arch: ArchitectureId::Inkling2Loop,
        fallback_backbone_bytes: 18 * GIB,
        default_geometry: default_inkling2_geometry,
        inspect_config_geometry: Some(inspect_inkling2_config_geometry),
        finalize_breakdown: None,
        validate_entry: None,
        plan_memory_caps: plan_breakdown_memory_caps,
        load_model: load_inkling2_model,
    },
    LlmFamilyDescriptor {
        arch: ArchitectureId::InklingSmall,
        fallback_backbone_bytes: 6 * GIB,
        default_geometry: default_inkling_small_geometry,
        inspect_config_geometry: Some(inspect_inkling_small_config_geometry),
        finalize_breakdown: None,
        validate_entry: None,
        plan_memory_caps: plan_breakdown_memory_caps,
        load_model: load_inkling_small_model,
    },
    LlmFamilyDescriptor {
        arch: ArchitectureId::Glm4MoeHyV3,
        fallback_backbone_bytes: GLM4_MOE_FALLBACK_BACKBONE_BYTES,
        default_geometry: default_glm4_moe_geometry,
        inspect_config_geometry: Some(inspect_glm4_moe_config_geometry),
        finalize_breakdown: None,
        validate_entry: None,
        plan_memory_caps: plan_breakdown_memory_caps,
        load_model: load_glm4_moe_model,
    },
    LlmFamilyDescriptor {
        arch: ArchitectureId::Gemma4,
        fallback_backbone_bytes: 16 * GIB,
        default_geometry: default_gemma4_geometry,
        inspect_config_geometry: Some(inspect_gemma4_config_geometry),
        finalize_breakdown: None,
        validate_entry: None,
        plan_memory_caps: plan_breakdown_memory_caps,
        load_model: load_gemma4_model,
    },
    LlmFamilyDescriptor {
        arch: ArchitectureId::DeepSeekV41Flash,
        fallback_backbone_bytes: 36 * GIB,
        default_geometry: default_deepseek_v41_geometry,
        inspect_config_geometry: Some(inspect_deepseek_v41_config_geometry),
        finalize_breakdown: Some(finalize_deepseek_v41_breakdown),
        validate_entry: Some(validate_deepseek_v41_entry),
        plan_memory_caps: plan_breakdown_memory_caps,
        load_model: load_deepseek_v41_model,
    },
];

/// Looks up the registered [`LlmFamilyDescriptor`] for `arch`, if supported.
pub fn family_descriptor(arch: &ArchitectureId) -> Option<&'static LlmFamilyDescriptor> {
    LLM_FAMILIES.iter().find(|d| &d.arch == arch)
}

/// Returns `true` when `arch` is a registered modern LLM family.
pub fn is_supported_llm_arch(arch: &ArchitectureId) -> bool {
    family_descriptor(arch).is_some()
}

/// Plans runtime memory caps for `entry` by dispatching through its family descriptor.
pub fn plan_runtime_memory_caps_for_entry(
    entry: &ModelEntry,
    eff: &mut LlmEffectiveParams,
    resident_weights_bytes: u64,
    memory_cap_bytes: u64,
    hw: Option<&HardwareProfile>,
) -> RuntimeMemoryPlan {
    if let Some(desc) = family_descriptor(&entry.arch) {
        (desc.plan_memory_caps)(entry, eff, resident_weights_bytes, memory_cap_bytes, hw)
    } else {
        plan_breakdown_memory_caps(entry, eff, resident_weights_bytes, memory_cap_bytes, hw)
    }
}

/// Loads the concrete [`LlmModel`] implementation for `entry` via the family registry.
pub fn load_llm_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    let Some(desc) = family_descriptor(&entry.arch) else {
        return Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "unsupported LLM architecture `{}`",
            entry.arch
        ))));
    };
    (desc.load_model)(entry, params, resolved_ple_mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_family_registry_covers_all_seven_modern_llm_architectures() {
        let expected = [
            ArchitectureId::Qwen4Moe,
            ArchitectureId::Qwen35,
            ArchitectureId::Inkling2Loop,
            ArchitectureId::InklingSmall,
            ArchitectureId::Glm4MoeHyV3,
            ArchitectureId::Gemma4,
            ArchitectureId::DeepSeekV41Flash,
        ];
        assert_eq!(LLM_FAMILIES.len(), expected.len());
        for arch in &expected {
            let desc = family_descriptor(arch).expect("registered family descriptor");
            assert_eq!(&desc.arch, arch);
            assert!(desc.fallback_backbone_bytes > 0);
            assert!(is_supported_llm_arch(arch));
        }
        assert!(!is_supported_llm_arch(&ArchitectureId::Unknown(
            "nonexistent".into()
        )));
    }
}
