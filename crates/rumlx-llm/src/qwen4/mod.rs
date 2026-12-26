//! Qwen4-MoE model architecture: Hyper-Connections, Gated DeltaNet, QSA Full Attention
//! and Lightning Indexer, Layer-1 PLE N-gram Embeddings, 1-Layer Hybrid MTP, optional
//! Vision Tower + 3D M-RoPE, and optional DFlash2 drafter.

pub mod config;
pub mod dflash;
pub mod hc;
pub mod model;
pub mod mtp;
pub mod ple;
pub mod qsa;
pub mod vision;

use rumlx_core::CoreError;

use crate::config::Qwen4MoeConfig;
use crate::tokenizer::{
    ChatMessage, ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer, StreamingResponseParser,
    ToolDefinition,
};
use crate::traits::{ChatResponseParser, ModelChatAdapter};

/// Qwen4-family [`ModelChatAdapter`] wrapping the anti-injection [`Qwen4ChatEncoder`]
/// and control-token-aware [`StreamingResponseParser`] with zero behavior regression.
#[derive(Debug, Clone)]
pub struct Qwen4ChatAdapter {
    stop_ids: Vec<u32>,
    image_pad_id: Option<u32>,
}

impl Qwen4ChatAdapter {
    pub fn new(stop_ids: Vec<u32>, image_pad_id: Option<u32>) -> Self {
        Self {
            stop_ids,
            image_pad_id,
        }
    }

    pub fn from_config(cfg: &Qwen4MoeConfig) -> Self {
        let stop_ids = cfg.stop_token_ids();
        let image_pad_id = (cfg.image_token_id >= 0).then_some(cfg.image_token_id as u32);
        Self {
            stop_ids,
            image_pad_id,
        }
    }
}

impl ModelChatAdapter for Qwen4ChatAdapter {
    fn family_name(&self) -> &str {
        "qwen4"
    }

    fn stop_token_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    fn image_pad_token_id(&self) -> Option<u32> {
        self.image_pad_id
    }

    fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(Vec<u32>, bool), CoreError> {
        Qwen4ChatEncoder::new().render_tokens(messages, tools, options, tokenizer)
    }

    fn build_response_parser(
        &self,
        in_thinking: bool,
        tools: Vec<ToolDefinition>,
    ) -> Box<dyn ChatResponseParser> {
        Box::new(StreamingResponseParser::with_tools(in_thinking, tools))
    }
}
