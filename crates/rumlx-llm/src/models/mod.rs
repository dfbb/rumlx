//! Dynamic model loader and localized family registry routing discovered
//! [`rumlx_core::ArchitectureId`] families to concrete [`crate::traits::LlmModel`]
//! implementations.

pub mod deepseek_v41;
pub mod gemma4;
pub mod glm4_moe;
pub mod inkling2;
pub mod inkling_small;
pub mod qwen35;
pub mod registry;

pub use registry::{
    LLM_FAMILIES, LlmFamilyDescriptor, family_descriptor, is_supported_llm_arch, load_llm_model,
    plan_runtime_memory_caps_for_entry,
};
