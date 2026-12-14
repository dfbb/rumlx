//! Dynamic model loader routing discovered [`ArchitectureId`] families to concrete
//! [`LlmModel`] implementations.
//!
//! Currently routes [`ArchitectureId::Qwen4Moe`] to [`Qwen4Model`] (preserving 100% of
//! Phase 1 & Phase 2 hot paths) and returns explicit [`CoreError::UnsupportedCapability`]
//! errors for the remaining 6 modern families until Tasks 10–13 populate their loaders.

use rumlx_core::{ArchitectureId, CoreError, ModelEntry};
use rumlx_mlx::MlxError;

use crate::config::{LlmEffectiveParams, ResolvedPleMode};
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
        ArchitectureId::Qwen35 => Err(MlxError::Core(CoreError::UnsupportedCapability(
            "architecture `qwen3_5` (Qwen3.5/3.6/3.8 / Qwen3-Next) is recognized by Discovery v2 but its runtime loader is not yet implemented (scheduled for Task 12)".into(),
        ))),
        ArchitectureId::Inkling2Loop => Err(MlxError::Core(CoreError::UnsupportedCapability(
            "architecture `inkling2_loop` (Inkling-2-Mini) is recognized by Discovery v2 but its runtime loader is not yet implemented (scheduled for Task 10)".into(),
        ))),
        ArchitectureId::InklingSmall => Err(MlxError::Core(CoreError::UnsupportedCapability(
            "architecture `inkling_small` (Inkling Small) is recognized by Discovery v2 but its runtime loader is not yet implemented (scheduled for Task 10)".into(),
        ))),
        ArchitectureId::Glm4MoeHyV3 => Err(MlxError::Core(CoreError::UnsupportedCapability(
            "architecture `glm4_moe_hy_v3` (Hy-MT3 / GLM4-MoE / Hy-V3) is recognized by Discovery v2 but its runtime loader is not yet implemented (scheduled for Task 11)".into(),
        ))),
        ArchitectureId::Gemma4 => Err(MlxError::Core(CoreError::UnsupportedCapability(
            "architecture `gemma4` (Gemma 4) is recognized by Discovery v2 but its runtime loader is not yet implemented (scheduled for Task 12)".into(),
        ))),
        ArchitectureId::DeepSeekV41Flash => Err(MlxError::Core(CoreError::UnsupportedCapability(
            "architecture `deepseek_v41_flash` (DeepSeek-V4.1 Flash) is recognized by Discovery v2 but its runtime loader is not yet implemented (scheduled for Task 13)".into(),
        ))),
        other => Err(MlxError::Core(CoreError::UnsupportedCapability(format!(
            "unsupported LLM architecture `{other}`"
        )))),
    }
}
