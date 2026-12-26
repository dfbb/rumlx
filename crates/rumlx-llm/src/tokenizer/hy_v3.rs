//! Hy-MT3 / Hy-V3 / GLM4-MoE chat adapter and dual-variant streaming response parser.

#[allow(unused_imports)]
use super::*;

// ============================================================================
// Hy-MT3 / Hy-V3 / GLM4-MoE Chat Adapter & Dual-Variant Response Parser
// ============================================================================

pub const HY_V3_BOS_ID: u32 = 120_000;
pub const HY_V3_LEGACY_EOS_ID: u32 = 120_001;
pub const HY_V3_PAD_ID: u32 = 120_002;
pub const HY_V3_USER_ID: u32 = 120_006;
pub const HY_V3_ASSISTANT_ID: u32 = 120_007;
pub const HY_V3_EOT_ID: u32 = 120_008;
pub const HY_V3_EOS_ID: u32 = 120_025;
pub const HY_V3_THINK_OPEN_ID: u32 = 120_029;
pub const HY_V3_THINK_CLOSE_ID: u32 = 120_030;
pub const HY_V3_TOOL_CALL_OPEN_ID: u32 = 120_033;
pub const HY_V3_TOOL_CALL_CLOSE_ID: u32 = 120_034;
pub const HY_V3_TOOL_CALLS_OPEN_ID: u32 = 120_035;
pub const HY_V3_TOOL_CALLS_CLOSE_ID: u32 = 120_036;
pub const HY_V3_TOOL_RESPONSE_OPEN_ID: u32 = 120_037;
pub const HY_V3_TOOL_RESPONSE_CLOSE_ID: u32 = 120_038;
pub const HY_V3_TOOL_RESPONSES_OPEN_ID: u32 = 120_041;
pub const HY_V3_TOOL_RESPONSES_CLOSE_ID: u32 = 120_042;
pub const HY_V3_TOOL_SEP_ID: u32 = 120_043;
pub const HY_V3_REASONING_MODE_ID: u32 = 120_044;
pub const HY_V3_ARG_KEY_OPEN_ID: u32 = 120_066;
pub const HY_V3_ARG_KEY_CLOSE_ID: u32 = 120_067;
pub const HY_V3_ARG_VALUE_OPEN_ID: u32 = 120_068;
pub const HY_V3_ARG_VALUE_CLOSE_ID: u32 = 120_069;

pub const HY_V3_BOS_TOKEN: &str = "<｜hy_begin▁of▁sentence｜>";
pub const HY_V3_LEGACY_EOS_TOKEN: &str = "<｜hy_end▁of▁sentence｜>";
pub const HY_V3_USER_TOKEN: &str = "<｜hy_User｜>";
pub const HY_V3_ASSISTANT_TOKEN: &str = "<｜hy_Assistant｜>";
pub const HY_V3_EOT_TOKEN: &str = "<｜hy_EOT｜>";
pub const HY_V3_EOS_TOKEN: &str = "<eos:6124c78e>";
pub const HY_V3_REASONING_MODE_TOKEN: &str = "<｜reasoning_mode｜>";

/// Chat template / special-token naming variant for Tencent Hy-V3 / Hy-MT3 checkpoints.
///
/// Mirrors `3rd/omlx/omlx/patches/hy_v3/{__init__.py, hy_v3_tool_parser.py, hy_v3_opensource_tool_parser.py}`:
/// - [`Self::Unsuffixed`] (`HYTK = ''`, real `Hy-MT3-30B-A3B-abliterated-MLX-22GB` & Hy3-preview):
///   `<think>`, `</think>`, `<tool_calls>`, `<tool_call>`, `<tool_sep>`, `<arg_key>`, `<arg_value>`.
/// - [`Self::Opensource`] (`HYTK = 'opensource'`, full Hy3 open-source release):
///   `<think:opensource>`, `</think:opensource>`, `<tool_calls:opensource>`, `<tool_call:opensource>`,
///   `<tool_sep:opensource>`, `<arg_key:opensource>`, `<arg_value:opensource>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HyV3TemplateVariant {
    Unsuffixed,
    Opensource,
}

impl HyV3TemplateVariant {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Unsuffixed => "",
            Self::Opensource => ":opensource",
        }
    }

    pub const fn think_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<think>",
            Self::Opensource => "<think:opensource>",
        }
    }

    pub const fn think_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</think>",
            Self::Opensource => "</think:opensource>",
        }
    }

    pub const fn tool_calls_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<tool_calls>",
            Self::Opensource => "<tool_calls:opensource>",
        }
    }

    pub const fn tool_calls_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</tool_calls>",
            Self::Opensource => "</tool_calls:opensource>",
        }
    }

    pub const fn tool_call_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<tool_call>",
            Self::Opensource => "<tool_call:opensource>",
        }
    }

    pub const fn tool_call_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</tool_call>",
            Self::Opensource => "</tool_call:opensource>",
        }
    }

    pub const fn tool_sep(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<tool_sep>",
            Self::Opensource => "<tool_sep:opensource>",
        }
    }

    pub const fn arg_key_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<arg_key>",
            Self::Opensource => "<arg_key:opensource>",
        }
    }

    pub const fn arg_key_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</arg_key>",
            Self::Opensource => "</arg_key:opensource>",
        }
    }

    pub const fn arg_value_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<arg_value>",
            Self::Opensource => "<arg_value:opensource>",
        }
    }

    pub const fn arg_value_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</arg_value>",
            Self::Opensource => "</arg_value:opensource>",
        }
    }

    pub const fn tool_responses_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<tool_responses>",
            Self::Opensource => "<tool_responses:opensource>",
        }
    }

    pub const fn tool_responses_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</tool_responses>",
            Self::Opensource => "</tool_responses:opensource>",
        }
    }

    pub const fn tool_response_open(self) -> &'static str {
        match self {
            Self::Unsuffixed => "<tool_response>",
            Self::Opensource => "<tool_response:opensource>",
        }
    }

    pub const fn tool_response_close(self) -> &'static str {
        match self {
            Self::Unsuffixed => "</tool_response>",
            Self::Opensource => "</tool_response:opensource>",
        }
    }
}

fn template_indicates_opensource(template: &str) -> bool {
    if template.contains(":opensource") {
        return true;
    }
    let compact: String = template.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("HYTK='opensource'") || compact.contains("HYTK=\"opensource\"")
}

/// Detects [`HyV3TemplateVariant`] from optional raw `chat_template` text and parsed
/// `tokenizer_config.json` value.
pub fn detect_hy_v3_variant_from_metadata(
    chat_template: Option<&str>,
    tokenizer_config: Option<&Value>,
) -> HyV3TemplateVariant {
    if let Some(tpl) = chat_template
        && template_indicates_opensource(tpl)
    {
        return HyV3TemplateVariant::Opensource;
    }
    if let Some(cfg) = tokenizer_config {
        if let Some(tpl) = cfg.get("chat_template").and_then(Value::as_str)
            && template_indicates_opensource(tpl)
        {
            return HyV3TemplateVariant::Opensource;
        }
        if let Some(added) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
            for info in added.values() {
                if let Some(content) = info.get("content").and_then(Value::as_str)
                    && matches!(
                        content,
                        "<think:opensource>"
                            | "</think:opensource>"
                            | "<tool_calls:opensource>"
                            | "</tool_calls:opensource>"
                    )
                {
                    return HyV3TemplateVariant::Opensource;
                }
            }
        }
    }
    HyV3TemplateVariant::Unsuffixed
}

/// Dynamically detects [`HyV3TemplateVariant`] from a checkpoint directory's
/// `chat_template.jinja` and `tokenizer_config.json`.
pub fn detect_hy_v3_variant(model_dir: &Path) -> HyV3TemplateVariant {
    let jinja = std::fs::read_to_string(model_dir.join("chat_template.jinja")).ok();
    let tok_cfg: Option<Value> = std::fs::read_to_string(model_dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    detect_hy_v3_variant_from_metadata(jinja.as_deref(), tok_cfg.as_ref())
}

#[derive(Debug, Clone)]
struct HyV3ControlTokenIds {
    think_open: Option<u32>,
    think_close: Option<u32>,
    tool_calls_open: Option<u32>,
    tool_calls_close: Option<u32>,
    tool_call_open: Option<u32>,
    tool_call_close: Option<u32>,
    eos_ids: Vec<u32>,
}

impl HyV3ControlTokenIds {
    fn from_tokenizer_config(
        variant: HyV3TemplateVariant,
        tok_cfg: Option<&Value>,
        stop_ids: &[u32],
    ) -> Self {
        let mut by_content: HashMap<String, u32> = HashMap::new();
        if let Some(added) = tok_cfg
            .and_then(|v| v.get("added_tokens_decoder"))
            .and_then(Value::as_object)
        {
            for (id_str, entry) in added {
                if let Ok(id) = id_str.parse::<u32>()
                    && let Some(content) = entry.get("content").and_then(Value::as_str)
                {
                    by_content.insert(content.to_string(), id);
                }
            }
        }
        Self {
            think_open: by_content
                .get(variant.think_open())
                .copied()
                .or(Some(HY_V3_THINK_OPEN_ID)),
            think_close: by_content
                .get(variant.think_close())
                .copied()
                .or(Some(HY_V3_THINK_CLOSE_ID)),
            tool_calls_open: by_content
                .get(variant.tool_calls_open())
                .copied()
                .or(Some(HY_V3_TOOL_CALLS_OPEN_ID)),
            tool_calls_close: by_content
                .get(variant.tool_calls_close())
                .copied()
                .or(Some(HY_V3_TOOL_CALLS_CLOSE_ID)),
            tool_call_open: by_content
                .get(variant.tool_call_open())
                .copied()
                .or(Some(HY_V3_TOOL_CALL_OPEN_ID)),
            tool_call_close: by_content
                .get(variant.tool_call_close())
                .copied()
                .or(Some(HY_V3_TOOL_CALL_CLOSE_ID)),
            eos_ids: stop_ids.to_vec(),
        }
    }
}

fn extract_token_string(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Object(obj)) => obj
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from),
        _ => None,
    }
}

/// Model-family [`crate::traits::ModelChatAdapter`] for `Hy-MT3-30B-A3B` (`glm4_moe`) and
/// native `hy_v3` checkpoints.
///
/// Faithfully implements `chat_template.jinja` and dynamically selects either the unsuffixed
/// (`HYTK=''`) or `:opensource` special-token variant from `chat_template.jinja` and
/// `tokenizer_config.json`, using the checkpoint's canonical EOS (`120025` `<eos:6124c78e>`)
/// and defaulting to `reasoning_effort = "no_think"` (`starts_in_thinking_mode == false`) to
/// prevent Qwen4 `Thinking` deadlocks.
#[derive(Debug, Clone)]
pub struct HyV3ChatAdapter {
    variant: HyV3TemplateVariant,
    stop_ids: Vec<u32>,
    bos_token: String,
    eos_token: String,
    control_ids: HyV3ControlTokenIds,
}

impl Default for HyV3ChatAdapter {
    fn default() -> Self {
        Self::new(HyV3TemplateVariant::Unsuffixed, vec![HY_V3_EOS_ID])
    }
}

impl HyV3ChatAdapter {
    pub fn new(variant: HyV3TemplateVariant, stop_ids: Vec<u32>) -> Self {
        let stop_ids = if stop_ids.is_empty() {
            vec![HY_V3_EOS_ID]
        } else {
            stop_ids
        };
        let control_ids = HyV3ControlTokenIds::from_tokenizer_config(variant, None, &stop_ids);
        Self {
            variant,
            stop_ids,
            bos_token: HY_V3_BOS_TOKEN.to_string(),
            eos_token: HY_V3_EOS_TOKEN.to_string(),
            control_ids,
        }
    }

    /// Constructs a [`HyV3ChatAdapter`] from explicit optional `chat_template` text and
    /// `tokenizer_config.json` JSON value plus config EOS stop IDs.
    pub fn from_template_and_config(
        chat_template: Option<&str>,
        tokenizer_config: Option<&Value>,
        config_eos_ids: &[u32],
    ) -> Self {
        let variant = detect_hy_v3_variant_from_metadata(chat_template, tokenizer_config);
        let bos_token = extract_token_string(tokenizer_config.and_then(|v| v.get("bos_token")))
            .unwrap_or_else(|| HY_V3_BOS_TOKEN.to_string());
        let eos_token = extract_token_string(tokenizer_config.and_then(|v| v.get("eos_token")))
            .unwrap_or_else(|| HY_V3_EOS_TOKEN.to_string());

        let mut stop_ids: Vec<u32> = config_eos_ids.to_vec();
        if let Some(added) = tokenizer_config
            .and_then(|v| v.get("added_tokens_decoder"))
            .and_then(Value::as_object)
        {
            for (id_str, entry) in added {
                if entry.get("content").and_then(Value::as_str) == Some(eos_token.as_str())
                    && let Ok(id) = id_str.parse::<u32>()
                    && !stop_ids.contains(&id)
                {
                    stop_ids.push(id);
                }
            }
        }
        if stop_ids.is_empty() {
            stop_ids.push(HY_V3_EOS_ID);
        }

        let control_ids =
            HyV3ControlTokenIds::from_tokenizer_config(variant, tokenizer_config, &stop_ids);
        Self {
            variant,
            stop_ids,
            bos_token,
            eos_token,
            control_ids,
        }
    }

    /// Dynamically initializes a [`HyV3ChatAdapter`] by inspecting `chat_template.jinja` and
    /// `tokenizer_config.json` inside `model_dir`.
    pub fn from_model_dir(model_dir: &Path, config_eos_ids: &[u32]) -> Self {
        let jinja = std::fs::read_to_string(model_dir.join("chat_template.jinja")).ok();
        let tok_cfg: Option<Value> =
            std::fs::read_to_string(model_dir.join("tokenizer_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        Self::from_template_and_config(jinja.as_deref(), tok_cfg.as_ref(), config_eos_ids)
    }

    pub const fn variant(&self) -> HyV3TemplateVariant {
        self.variant
    }

    fn resolve_hy_v3_effort(options: &ChatOptions) -> Result<&'static str, CoreError> {
        // Real `Hy-MT3` `chat_template.jinja` defaults to `'no_think'` when neither
        // `enable_thinking` nor `reasoning_effort` is requested.
        match (options.enable_thinking, options.reasoning_effort) {
            (None, None) => Ok("no_think"),
            (Some(false), None | Some(ReasoningEffort::Off)) => Ok("no_think"),
            (Some(false), Some(e)) => Err(CoreError::InvalidConfig(format!(
                "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
                e.as_str()
            ))),
            (Some(true), Some(ReasoningEffort::Off)) => Err(CoreError::InvalidConfig(
                "conflicting thinking settings: enable_thinking=true with reasoning_effort=off"
                    .into(),
            )),
            (Some(true), None) => Ok("high"),
            (Some(true), Some(ReasoningEffort::Low)) | (None, Some(ReasoningEffort::Low)) => {
                Ok("low")
            }
            (Some(true), Some(ReasoningEffort::High | ReasoningEffort::XHigh))
            | (None, Some(ReasoningEffort::High | ReasoningEffort::XHigh)) => Ok("high"),
            (None, Some(ReasoningEffort::Off)) => Ok("no_think"),
        }
    }

    fn visible_text(parts: &[ChatPart]) -> String {
        let mut out = String::new();
        for p in parts {
            if let ChatPart::Text(t) = p {
                out.push_str(t);
            }
        }
        out
    }

    fn push_special(
        out: &mut Vec<u32>,
        tag: &str,
        fallback_id: Option<u32>,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(), CoreError> {
        let ids = tokenizer.tokenize_segment(tag, true)?;
        if !ids.is_empty() {
            out.extend_from_slice(&ids);
        } else if let Some(fid) = fallback_id
            && (fid as usize) < tokenizer.vocab_size()
        {
            out.push(fid);
        }
        Ok(())
    }

    fn push_data(out: &mut Vec<u32>, text: &str, tokenizer: &Qwen4Tokenizer) -> Result<(), CoreError> {
        if !text.is_empty() {
            out.extend(tokenizer.tokenize_segment(text, false)?);
        }
        Ok(())
    }
}

impl crate::traits::ModelChatAdapter for HyV3ChatAdapter {
    fn family_name(&self) -> &str {
        match self.variant {
            HyV3TemplateVariant::Unsuffixed => "hy_v3",
            HyV3TemplateVariant::Opensource => "hy_v3_opensource",
        }
    }

    fn stop_token_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    fn image_pad_token_id(&self) -> Option<u32> {
        None
    }

    fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(Vec<u32>, bool), CoreError> {
        let effort = Self::resolve_hy_v3_effort(options)?;
        let v = self.variant;
        let mut out: Vec<u32> = Vec::new();

        // Collect all system/developer messages and record last user index
        let mut system_prompt = String::new();
        let mut last_user_index: Option<usize> = None;
        for (idx, msg) in messages.iter().enumerate() {
            match msg.role {
                ChatRole::System | ChatRole::Developer => {
                    system_prompt.push_str(&Self::visible_text(&msg.parts));
                }
                ChatRole::User => {
                    last_user_index = Some(idx);
                }
                _ => {}
            }
        }

        // BOS + system prompt
        Self::push_special(&mut out, &self.bos_token, Some(HY_V3_BOS_ID), tokenizer)?;
        Self::push_data(&mut out, &system_prompt, tokenizer)?;

        if tools.is_empty() {
            Self::push_special(
                &mut out,
                HY_V3_REASONING_MODE_TOKEN,
                Some(HY_V3_REASONING_MODE_ID),
                tokenizer,
            )?;
            Self::push_data(&mut out, &format!("reasoning_effort:{effort}"), tokenizer)?;
        } else {
            let header = if system_prompt.is_empty() {
                "# Tools\n\nYou may call one or more functions to assist with the user query."
            } else {
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
            };
            Self::push_data(&mut out, header, tokenizer)?;
            Self::push_data(
                &mut out,
                "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                tokenizer,
            )?;
            for (i, tool) in tools.iter().enumerate() {
                if i > 0 {
                    Self::push_data(&mut out, "\n", tokenizer)?;
                }
                let serialized = serde_json::to_string(&tool.to_openai_json())?;
                Self::push_data(&mut out, &serialized, tokenizer)?;
            }
            Self::push_data(
                &mut out,
                "\n</tools>\n\nFor function call returns, you should first print ",
                tokenizer,
            )?;
            Self::push_special(&mut out, v.tool_calls_open(), self.control_ids.tool_calls_open, tokenizer)?;
            Self::push_data(
                &mut out,
                "\nFor each function call, you should return object like:\n",
                tokenizer,
            )?;
            Self::push_special(&mut out, v.tool_call_open(), self.control_ids.tool_call_open, tokenizer)?;
            Self::push_data(&mut out, "{function-name}", tokenizer)?;
            Self::push_special(&mut out, v.tool_sep(), Some(HY_V3_TOOL_SEP_ID), tokenizer)?;
            Self::push_data(&mut out, "\n", tokenizer)?;
            Self::push_special(&mut out, v.arg_key_open(), Some(HY_V3_ARG_KEY_OPEN_ID), tokenizer)?;
            Self::push_data(&mut out, "{arg-key-1}", tokenizer)?;
            Self::push_special(&mut out, v.arg_key_close(), Some(HY_V3_ARG_KEY_CLOSE_ID), tokenizer)?;
            Self::push_data(&mut out, "\n", tokenizer)?;
            Self::push_special(&mut out, v.arg_value_open(), Some(HY_V3_ARG_VALUE_OPEN_ID), tokenizer)?;
            Self::push_data(&mut out, "{arg-value-1}", tokenizer)?;
            Self::push_special(&mut out, v.arg_value_close(), Some(HY_V3_ARG_VALUE_CLOSE_ID), tokenizer)?;
            Self::push_data(&mut out, "\n", tokenizer)?;
            Self::push_special(&mut out, v.arg_key_open(), Some(HY_V3_ARG_KEY_OPEN_ID), tokenizer)?;
            Self::push_data(&mut out, "{arg-key-2}", tokenizer)?;
            Self::push_special(&mut out, v.arg_key_close(), Some(HY_V3_ARG_KEY_CLOSE_ID), tokenizer)?;
            Self::push_data(&mut out, "\n", tokenizer)?;
            Self::push_special(&mut out, v.arg_value_open(), Some(HY_V3_ARG_VALUE_OPEN_ID), tokenizer)?;
            Self::push_data(&mut out, "{arg-value-2}", tokenizer)?;
            Self::push_special(&mut out, v.arg_value_close(), Some(HY_V3_ARG_VALUE_CLOSE_ID), tokenizer)?;
            Self::push_data(&mut out, "\n...\n", tokenizer)?;
            Self::push_special(&mut out, v.tool_calls_close(), self.control_ids.tool_calls_close, tokenizer)?;
            Self::push_data(
                &mut out,
                "\nAt the end of function call returns, you should print ",
                tokenizer,
            )?;
            Self::push_special(&mut out, v.tool_calls_close(), self.control_ids.tool_calls_close, tokenizer)?;
            Self::push_special(
                &mut out,
                HY_V3_REASONING_MODE_TOKEN,
                Some(HY_V3_REASONING_MODE_ID),
                tokenizer,
            )?;
            Self::push_data(&mut out, &format!("reasoning_effort:{effort}"), tokenizer)?;
        }

        let mut prev_is_tool = false;
        let mut is_tool_first = true;
        let mut last_is_assistant = false;
        let n_msgs = messages.len();

        for (idx, msg) in messages.iter().enumerate() {
            let is_last = idx + 1 == n_msgs;
            match msg.role {
                ChatRole::System | ChatRole::Developer => {}
                ChatRole::User => {
                    if prev_is_tool {
                        Self::push_special(
                            &mut out,
                            v.tool_responses_close(),
                            Some(HY_V3_TOOL_RESPONSES_CLOSE_ID),
                            tokenizer,
                        )?;
                    }
                    Self::push_special(&mut out, HY_V3_USER_TOKEN, Some(HY_V3_USER_ID), tokenizer)?;
                    Self::push_data(&mut out, &Self::visible_text(&msg.parts), tokenizer)?;
                    prev_is_tool = false;
                }
                ChatRole::Assistant => {
                    if prev_is_tool {
                        Self::push_special(
                            &mut out,
                            v.tool_responses_close(),
                            Some(HY_V3_TOOL_RESPONSES_CLOSE_ID),
                            tokenizer,
                        )?;
                    }
                    Self::push_special(
                        &mut out,
                        HY_V3_ASSISTANT_TOKEN,
                        Some(HY_V3_ASSISTANT_ID),
                        tokenizer,
                    )?;
                    let include_reasoning = options.preserve_thinking
                        && last_user_index.is_some_and(|lu| idx > lu)
                        && msg.reasoning_content.as_deref().is_some_and(|r| !r.is_empty());
                    Self::push_special(
                        &mut out,
                        v.think_open(),
                        self.control_ids.think_open,
                        tokenizer,
                    )?;
                    if include_reasoning
                        && let Some(ref r) = msg.reasoning_content
                    {
                        Self::push_data(&mut out, r, tokenizer)?;
                    }
                    Self::push_special(
                        &mut out,
                        v.think_close(),
                        self.control_ids.think_close,
                        tokenizer,
                    )?;
                    Self::push_data(&mut out, &Self::visible_text(&msg.parts), tokenizer)?;

                    if !msg.tool_calls.is_empty() {
                        is_tool_first = true;
                        Self::push_special(
                            &mut out,
                            v.tool_calls_open(),
                            self.control_ids.tool_calls_open,
                            tokenizer,
                        )?;
                        Self::push_data(&mut out, "\n", tokenizer)?;
                        for tc in &msg.tool_calls {
                            let pairs = Qwen4ChatEncoder::normalize_tool_call_arguments(&tc.arguments);
                            Self::push_special(
                                &mut out,
                                v.tool_call_open(),
                                self.control_ids.tool_call_open,
                                tokenizer,
                            )?;
                            Self::push_data(&mut out, &tc.name, tokenizer)?;
                            Self::push_special(
                                &mut out,
                                v.tool_sep(),
                                Some(HY_V3_TOOL_SEP_ID),
                                tokenizer,
                            )?;
                            Self::push_data(&mut out, "\n", tokenizer)?;
                            for (k, val) in pairs {
                                Self::push_special(
                                    &mut out,
                                    v.arg_key_open(),
                                    Some(HY_V3_ARG_KEY_OPEN_ID),
                                    tokenizer,
                                )?;
                                Self::push_data(&mut out, &k, tokenizer)?;
                                Self::push_special(
                                    &mut out,
                                    v.arg_key_close(),
                                    Some(HY_V3_ARG_KEY_CLOSE_ID),
                                    tokenizer,
                                )?;
                                Self::push_data(&mut out, "\n", tokenizer)?;
                                Self::push_special(
                                    &mut out,
                                    v.arg_value_open(),
                                    Some(HY_V3_ARG_VALUE_OPEN_ID),
                                    tokenizer,
                                )?;
                                let val_str = match val {
                                    Value::String(s) => s,
                                    other => serde_json::to_string(&other).unwrap_or_default(),
                                };
                                Self::push_data(&mut out, &val_str, tokenizer)?;
                                Self::push_special(
                                    &mut out,
                                    v.arg_value_close(),
                                    Some(HY_V3_ARG_VALUE_CLOSE_ID),
                                    tokenizer,
                                )?;
                                Self::push_data(&mut out, "\n", tokenizer)?;
                            }
                            Self::push_special(
                                &mut out,
                                v.tool_call_close(),
                                self.control_ids.tool_call_close,
                                tokenizer,
                            )?;
                            Self::push_data(&mut out, "\n", tokenizer)?;
                        }
                        Self::push_special(
                            &mut out,
                            v.tool_calls_close(),
                            self.control_ids.tool_calls_close,
                            tokenizer,
                        )?;
                        Self::push_special(
                            &mut out,
                            &self.eos_token,
                            self.stop_ids.first().copied(),
                            tokenizer,
                        )?;
                    } else if !is_last {
                        Self::push_special(
                            &mut out,
                            &self.eos_token,
                            self.stop_ids.first().copied(),
                            tokenizer,
                        )?;
                    }
                    prev_is_tool = false;
                }
                ChatRole::Tool => {
                    prev_is_tool = true;
                    if is_tool_first {
                        Self::push_special(
                            &mut out,
                            v.tool_responses_open(),
                            Some(HY_V3_TOOL_RESPONSES_OPEN_ID),
                            tokenizer,
                        )?;
                        Self::push_data(&mut out, "\n", tokenizer)?;
                        is_tool_first = false;
                    }
                    Self::push_special(
                        &mut out,
                        v.tool_response_open(),
                        Some(HY_V3_TOOL_RESPONSE_OPEN_ID),
                        tokenizer,
                    )?;
                    Self::push_data(&mut out, "\n", tokenizer)?;
                    Self::push_data(&mut out, &Self::visible_text(&msg.parts), tokenizer)?;
                    Self::push_data(&mut out, "\n", tokenizer)?;
                    Self::push_special(
                        &mut out,
                        v.tool_response_close(),
                        Some(HY_V3_TOOL_RESPONSE_CLOSE_ID),
                        tokenizer,
                    )?;
                    Self::push_data(&mut out, "\n", tokenizer)?;
                }
            }
            if is_last && msg.role == ChatRole::Assistant {
                last_is_assistant = true;
            }
        }

        if prev_is_tool {
            Self::push_special(
                &mut out,
                v.tool_responses_close(),
                Some(HY_V3_TOOL_RESPONSES_CLOSE_ID),
                tokenizer,
            )?;
        }

        let mut starts_in_thinking = false;
        if options.add_generation_prompt && !last_is_assistant {
            Self::push_special(
                &mut out,
                HY_V3_ASSISTANT_TOKEN,
                Some(HY_V3_ASSISTANT_ID),
                tokenizer,
            )?;
            if effort == "low" || effort == "high" {
                Self::push_special(
                    &mut out,
                    v.think_open(),
                    self.control_ids.think_open,
                    tokenizer,
                )?;
                starts_in_thinking = true;
            } else {
                Self::push_special(
                    &mut out,
                    v.think_open(),
                    self.control_ids.think_open,
                    tokenizer,
                )?;
                Self::push_special(
                    &mut out,
                    v.think_close(),
                    self.control_ids.think_close,
                    tokenizer,
                )?;
                starts_in_thinking = false;
            }
        }

        Ok((out, starts_in_thinking))
    }

    fn build_response_parser(
        &self,
        in_thinking: bool,
        tools: Vec<ToolDefinition>,
    ) -> Box<dyn crate::traits::ChatResponseParser> {
        Box::new(HyV3ResponseParser::with_config(
            self.variant,
            in_thinking,
            tools,
            self.control_ids.clone(),
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HyV3ParsePhase {
    Thinking,
    Content,
    ToolCallsBlock,
    ToolSingleCall,
}

const HY_V3_ALL_CONTENT_TAGS: &[&str] = &[
    "<think:opensource>",
    "</think:opensource>",
    "<tool_calls:opensource>",
    "</tool_calls:opensource>",
    "<tool_call:opensource>",
    "</tool_call:opensource>",
    "<think>",
    "</think>",
    "<tool_calls>",
    "</tool_calls>",
    "<tool_call>",
    "</tool_call>",
    HY_V3_EOS_TOKEN,
    HY_V3_LEGACY_EOS_TOKEN,
    HY_V3_EOT_TOKEN,
];

const HY_V3_THINK_CLOSE_TAGS: &[&str] = &[
    "</think:opensource>",
    "</think>",
    HY_V3_EOS_TOKEN,
    HY_V3_LEGACY_EOS_TOKEN,
    HY_V3_EOT_TOKEN,
];

const HY_V3_TOOL_CALLS_CLOSE_TAGS: &[&str] = &[
    "</tool_calls:opensource>",
    "</tool_calls>",
    HY_V3_EOS_TOKEN,
    HY_V3_LEGACY_EOS_TOKEN,
    HY_V3_EOT_TOKEN,
];

const HY_V3_TOOL_SINGLE_CLOSE_TAGS: &[&str] = &[
    "</tool_call:opensource>",
    "</tool_call>",
    HY_V3_EOS_TOKEN,
    HY_V3_LEGACY_EOS_TOKEN,
    HY_V3_EOT_TOKEN,
];

fn hy_v3_tool_call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)<tool_call(?::[\w-]+)?>(.*?)<tool_sep(?::[\w-]+)?>(.*?)</tool_call(?::[\w-]+)?>")
            .expect("valid hy_v3 tool_call regex")
    })
}

fn hy_v3_arg_pair_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?s)<arg_key(?::[\w-]+)?>(.*?)</arg_key(?::[\w-]+)?>(?:\\n|\s)*<arg_value(?::[\w-]+)?>(.*?)</arg_value(?::[\w-]+)?>",
        )
        .expect("valid hy_v3 arg_pair regex")
    })
}

fn hy_v3_tool_sep_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)^(?:\s*<tool_call(?::[\w-]+)?>)?(.*?)<tool_sep(?::[\w-]+)?>")
            .expect("valid hy_v3 tool_sep regex")
    })
}

fn hy_v3_arg_key_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<arg_key(?::[\w-]+)?>").expect("valid hy_v3 arg_key regex"))
}

fn hy_v3_is_string_type(tool_name: &str, arg_name: &str, tools: &[ToolDefinition]) -> bool {
    for tool in tools {
        if tool.name != tool_name {
            continue;
        }
        if let Some(ty) = tool
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get(arg_name))
            .and_then(|p| p.get("type"))
            .and_then(Value::as_str)
        {
            return ty == "string";
        }
        return false;
    }
    false
}

fn hy_v3_deserialize_value(raw: &str) -> Value {
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return v;
    }
    match raw {
        "True" => return Value::Bool(true),
        "False" => return Value::Bool(false),
        "None" => return Value::Null,
        _ => {}
    }
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return Value::String(raw[1..raw.len() - 1].to_string());
    }
    Value::String(raw.to_string())
}

fn hy_v3_parse_single_call(text: &str, tools: &[ToolDefinition]) -> Option<ParsedToolCall> {
    let (func_name, body) = if let Some(cap) = hy_v3_tool_sep_regex().captures(text) {
        let name = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let rest = &text[cap.get(0).unwrap().end()..];
        (name, rest)
    } else {
        let m = hy_v3_arg_key_regex().find(text)?;
        (text[..m.start()].trim(), text)
    };

    if func_name.is_empty() {
        return None;
    }
    let mut arguments = Map::new();
    for cap in hy_v3_arg_pair_regex().captures_iter(body) {
        let key = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let val = cap.get(2).map(|m| m.as_str().trim()).unwrap_or("");
        if key.is_empty() {
            continue;
        }
        let parsed = if hy_v3_is_string_type(func_name, key, tools) {
            Value::String(val.to_string())
        } else {
            hy_v3_deserialize_value(val)
        };
        arguments.insert(key.to_string(), parsed);
    }
    Some(ParsedToolCall {
        name: func_name.to_string(),
        arguments,
    })
}

fn hy_v3_parse_tool_calls_block(text: &str, tools: &[ToolDefinition]) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    for cap in hy_v3_tool_call_regex().captures_iter(text) {
        let name = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let body = cap.get(2).map(|m| m.as_str()).unwrap_or("");
        let combined = format!("{name}<tool_sep>{body}");
        if let Some(call) = hy_v3_parse_single_call(&combined, tools) {
            calls.push(call);
        }
    }
    if !calls.is_empty() {
        return calls;
    }
    if let Some(call) = hy_v3_parse_single_call(text.trim(), tools) {
        calls.push(call);
    }
    calls
}

/// Incremental streaming response parser for Hy-V3 / Hy-MT3 supporting both unsuffixed
/// (`<think>` / `<tool_calls>` / `<tool_call>NAME<tool_sep><arg_key>...`) and `:opensource`
/// (`<think:opensource>` / `<tool_calls:opensource>` / `<tool_call:opensource>...`) variants.
#[derive(Debug, Clone)]
pub struct HyV3ResponseParser {
    variant: HyV3TemplateVariant,
    phase: HyV3ParsePhase,
    tools: Vec<ToolDefinition>,
    control_ids: HyV3ControlTokenIds,
    pending: String,
    tool_buf: String,
}

impl HyV3ResponseParser {
    pub fn new(variant: HyV3TemplateVariant, in_thinking: bool, tools: Vec<ToolDefinition>) -> Self {
        let control_ids =
            HyV3ControlTokenIds::from_tokenizer_config(variant, None, &[HY_V3_EOS_ID]);
        Self::with_config(variant, in_thinking, tools, control_ids)
    }

    fn with_config(
        variant: HyV3TemplateVariant,
        in_thinking: bool,
        tools: Vec<ToolDefinition>,
        control_ids: HyV3ControlTokenIds,
    ) -> Self {
        Self {
            variant,
            phase: if in_thinking {
                HyV3ParsePhase::Thinking
            } else {
                HyV3ParsePhase::Content
            },
            tools,
            control_ids,
            pending: String::new(),
            tool_buf: String::new(),
        }
    }

    pub const fn variant(&self) -> HyV3TemplateVariant {
        self.variant
    }

    fn active_tags(&self) -> &'static [&'static str] {
        match self.phase {
            HyV3ParsePhase::Thinking => HY_V3_THINK_CLOSE_TAGS,
            HyV3ParsePhase::Content => HY_V3_ALL_CONTENT_TAGS,
            HyV3ParsePhase::ToolCallsBlock => HY_V3_TOOL_CALLS_CLOSE_TAGS,
            HyV3ParsePhase::ToolSingleCall => HY_V3_TOOL_SINGLE_CLOSE_TAGS,
        }
    }

    fn emit_text(&mut self, s: &str, delta: &mut StreamingDelta) {
        if s.is_empty() {
            return;
        }
        match self.phase {
            HyV3ParsePhase::Thinking => delta.reasoning_delta.push_str(s),
            HyV3ParsePhase::Content => delta.content_delta.push_str(s),
            HyV3ParsePhase::ToolCallsBlock | HyV3ParsePhase::ToolSingleCall => {
                self.tool_buf.push_str(s);
            }
        }
    }

    fn flush_tool_buf(&mut self, delta: &mut StreamingDelta) {
        let raw = std::mem::take(&mut self.tool_buf);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let parsed = hy_v3_parse_tool_calls_block(trimmed, &self.tools);
        if !parsed.is_empty() {
            delta.tool_calls.extend(parsed);
        } else {
            delta.content_delta.push_str(&raw);
        }
    }

    fn apply_tag(&mut self, tag: &str, delta: &mut StreamingDelta) {
        match tag {
            "<think>" | "<think:opensource>" => {
                self.phase = HyV3ParsePhase::Thinking;
            }
            "</think>" | "</think:opensource>" => {
                self.phase = HyV3ParsePhase::Content;
            }
            "<tool_calls>" | "<tool_calls:opensource>" => {
                self.tool_buf.clear();
                self.phase = HyV3ParsePhase::ToolCallsBlock;
            }
            "</tool_calls>" | "</tool_calls:opensource>" => {
                self.flush_tool_buf(delta);
                self.phase = HyV3ParsePhase::Content;
            }
            "<tool_call>" | "<tool_call:opensource>" => {
                if self.phase == HyV3ParsePhase::ToolCallsBlock {
                    self.tool_buf.push_str(tag);
                } else {
                    self.tool_buf.clear();
                    self.tool_buf.push_str(tag);
                    self.phase = HyV3ParsePhase::ToolSingleCall;
                }
            }
            "</tool_call>" | "</tool_call:opensource>" => {
                if self.phase == HyV3ParsePhase::ToolSingleCall {
                    self.tool_buf.push_str(tag);
                    self.flush_tool_buf(delta);
                    self.phase = HyV3ParsePhase::Content;
                } else if self.phase == HyV3ParsePhase::ToolCallsBlock {
                    self.tool_buf.push_str(tag);
                }
            }
            HY_V3_EOS_TOKEN | HY_V3_LEGACY_EOS_TOKEN | HY_V3_EOT_TOKEN => {
                if matches!(
                    self.phase,
                    HyV3ParsePhase::ToolCallsBlock | HyV3ParsePhase::ToolSingleCall
                ) {
                    self.flush_tool_buf(delta);
                    self.phase = HyV3ParsePhase::Content;
                }
            }
            _ => {}
        }
    }

    fn longest_tag_prefix_tail(s: &str, tags: &[&str]) -> usize {
        let bytes = s.as_bytes();
        let max_len = tags
            .iter()
            .map(|t| t.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        let search_start = bytes.len().saturating_sub(max_len);
        for i in search_start..bytes.len() {
            if bytes[i] == b'<' && s.is_char_boundary(i) {
                let tail = &s[i..];
                if tags.iter().any(|tag| tag.starts_with(tail)) {
                    return tail.len();
                }
            }
        }
        0
    }

    fn drain_pending(&mut self, delta: &mut StreamingDelta, flush_all: bool) {
        loop {
            let tags = self.active_tags();
            let mut earliest: Option<(usize, &'static str)> = None;
            for &tag in tags {
                if let Some(pos) = self.pending.find(tag)
                    && earliest.is_none_or(|(best_pos, best_tag)| {
                        pos < best_pos || (pos == best_pos && tag.len() > best_tag.len())
                    })
                {
                    earliest = Some((pos, tag));
                }
            }
            if let Some((pos, tag)) = earliest {
                if pos > 0 {
                    let prefix = self.pending[..pos].to_string();
                    self.emit_text(&prefix, delta);
                }
                self.pending.drain(..pos + tag.len());
                self.apply_tag(tag, delta);
                continue;
            }
            if flush_all {
                let rest = std::mem::take(&mut self.pending);
                self.emit_text(&rest, delta);
                if matches!(
                    self.phase,
                    HyV3ParsePhase::ToolCallsBlock | HyV3ParsePhase::ToolSingleCall
                ) {
                    self.flush_tool_buf(delta);
                    self.phase = HyV3ParsePhase::Content;
                }
            } else {
                let hold = Self::longest_tag_prefix_tail(&self.pending, tags);
                let emit_len = self.pending.len().saturating_sub(hold);
                if emit_len > 0 {
                    let chunk = self.pending[..emit_len].to_string();
                    self.pending.drain(..emit_len);
                    self.emit_text(&chunk, delta);
                }
            }
            break;
        }
    }
}

impl crate::traits::ChatResponseParser for HyV3ResponseParser {
    fn push_token_text(&mut self, token_id: Option<u32>, text: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        if let Some(tid) = token_id {
            let matched_tag = if Some(tid) == self.control_ids.think_open
                && self.phase == HyV3ParsePhase::Content
                && (text.is_empty() || text == self.variant.think_open())
            {
                Some(self.variant.think_open())
            } else if Some(tid) == self.control_ids.think_close
                && matches!(self.phase, HyV3ParsePhase::Thinking | HyV3ParsePhase::Content)
                && (text.is_empty() || text == self.variant.think_close())
            {
                Some(self.variant.think_close())
            } else if Some(tid) == self.control_ids.tool_calls_open
                && self.phase == HyV3ParsePhase::Content
                && (text.is_empty() || text == self.variant.tool_calls_open())
            {
                Some(self.variant.tool_calls_open())
            } else if Some(tid) == self.control_ids.tool_calls_close
                && self.phase == HyV3ParsePhase::ToolCallsBlock
                && (text.is_empty() || text == self.variant.tool_calls_close())
            {
                Some(self.variant.tool_calls_close())
            } else if self.control_ids.eos_ids.contains(&tid)
                && (text.is_empty() || text.starts_with("<eos:") || text == HY_V3_LEGACY_EOS_TOKEN)
            {
                Some(HY_V3_EOS_TOKEN)
            } else {
                None
            };
            if let Some(tag) = matched_tag {
                if !self.pending.is_empty() {
                    let rest = std::mem::take(&mut self.pending);
                    self.emit_text(&rest, &mut delta);
                }
                self.apply_tag(tag, &mut delta);
                return delta;
            }
        }
        self.pending.push_str(text);
        self.drain_pending(&mut delta, false);
        delta
    }

    fn push(&mut self, chunk: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        self.pending.push_str(chunk);
        self.drain_pending(&mut delta, false);
        delta
    }

    fn finish(&mut self) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        self.drain_pending(&mut delta, true);
        delta
    }
}

