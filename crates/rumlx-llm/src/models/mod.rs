//! Dynamic model loader routing discovered [`ArchitectureId`] families to concrete
//! [`LlmModel`] implementations.
//!
//! Preserves 100% of Phase 1 & Phase 2 Qwen4 hot paths while routing modern families
//! (`inkling2_loop`, `inkling_small`, ...) to their native pure-Rust MLX implementations.

pub mod deepseek_v41;
pub mod gemma4;
pub mod glm4_moe;
pub mod inkling2;
pub mod inkling_small;
pub mod qwen35;

use rumlx_core::{ArchitectureId, CoreError, ModelEntry};
use rumlx_mlx::MlxError;

use crate::config::{LlmEffectiveParams, ResolvedPleMode};
use crate::models::deepseek_v41::DeepSeekV41FlashModel;
use crate::models::gemma4::Gemma4Model;
use crate::models::glm4_moe::Glm4MoeModel;
use crate::models::inkling2::Inkling2Model;
use crate::models::inkling_small::InklingSmallModel;
use crate::models::qwen35::Qwen35Model;
use crate::qwen4::model::Qwen4Model;
use crate::traits::LlmModel;

/// Loads the concrete [`LlmModel`] implementation for `entry` based on `entry.arch`.
pub fn load_llm_model(
    entry: &ModelEntry,
    params: &LlmEffectiveParams,
    resolved_ple_mode: ResolvedPleMode,
) -> Result<Box<dyn LlmModel>, MlxError> {
    match &entry.arch {
        ArchitectureId::Qwen4Moe => {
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
        ArchitectureId::Qwen35 => {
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
        ArchitectureId::Inkling2Loop => {
            let load_dspark = params.dflash_enabled || params.mtp_enabled;
            let model = Inkling2Model::load_from_path(
                &entry.id,
                &entry.path,
                params.language_only,
                load_dspark,
            )?;
            Ok(Box::new(model))
        }
        ArchitectureId::InklingSmall => {
            let model = InklingSmallModel::load_from_dir(
                &entry.id,
                &entry.path,
                params.language_only,
                params.mtp_enabled,
            )?;
            Ok(Box::new(model))
        }
        ArchitectureId::Glm4MoeHyV3 => {
            let context_copy_enabled = params.context_copy_enabled.unwrap_or(params.mtp_enabled);
            let model = Glm4MoeModel::load_from_dir(
                &entry.id,
                &entry.path,
                context_copy_enabled,
            )?;
            Ok(Box::new(model))
        }
        ArchitectureId::Gemma4 => {
            let model = Gemma4Model::load_from_dir(
                &entry.id,
                &entry.path,
                params.language_only,
                params.mtp_enabled,
            )?;
            Ok(Box::new(model))
        }
        ArchitectureId::DeepSeekV41Flash => {
            crate::config::validate_deepseek_v41_flash_path(&entry.path, entry.disk_bytes)
                .map_err(MlxError::Core)?;
            let enable_dspark = params.mtp_enabled || params.dflash_enabled;
            let model = DeepSeekV41FlashModel::load_from_dir(
                &entry.id,
                &entry.path,
                resolved_ple_mode,
                enable_dspark,
            )?;
            Ok(Box::new(model))
        }
        other => Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "unsupported LLM architecture `{other}`"
        )))),
    }
}
