//! DeepSeek-V4.1 Flash chat template adapter and DSML streaming response parser.

#[allow(unused_imports)]
use super::*;

// ============================================================================
// DeepSeek-V4.1 Flash Chat Template Adapter & DSML Streaming Response Parser
// (`3rd/omlx/omlx/patches/deepseek_v41/{encoding.py,output_parser.py,tool_parser.py}`)
// ============================================================================

/// Canonical DeepSeek-V4.1 BOS special token (`encoding.py:32`).
pub const DEEPSEEK_V41_BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
/// Canonical DeepSeek-V4.1 EOS special token (`encoding.py:33`).
pub const DEEPSEEK_V41_EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
/// Canonical DeepSeek-V4.1 system turn token (`encoding.py:425`).
pub const DEEPSEEK_V41_SYSTEM_TOKEN: &str = "<｜System｜>";
/// Canonical DeepSeek-V4.1 user turn token (`encoding.py:38`).
pub const DEEPSEEK_V41_USER_TOKEN: &str = "<｜User｜>";
/// Canonical DeepSeek-V4.1 assistant turn token (`encoding.py:39`).
pub const DEEPSEEK_V41_ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
/// Canonical DeepSeek-V4.1 image placeholder token (`encoding.py:42`).
pub const DEEPSEEK_V41_IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// Plain-text sanitization replacement for user-supplied image placeholders (`encoding.py:46`).
pub const DEEPSEEK_V41_IMAGE_SANITIZE_REPLACEMENT: &str = "[image]";
/// Canonical DeepSeek-V4.1 DSML marker (`encoding.py:36`).
pub const DEEPSEEK_V41_DSML_TOKEN: &str = "｜DSML｜";
/// Canonical DeepSeek-V4.1 DSML calls envelope open tag (`tool_parser.py:8`).
pub const DEEPSEEK_V41_TOOL_CALLS_START: &str = "<｜DSML｜ calls>";
/// Canonical DeepSeek-V4.1 DSML calls envelope close tag (`tool_parser.py:9`).
pub const DEEPSEEK_V41_TOOL_CALLS_END: &str = "</｜DSML｜ calls>";
/// Canonical DeepSeek-V4.1 default EOS token ID fallback (independent of Qwen4 IDs).
pub const DEEPSEEK_V41_DEFAULT_EOS_ID: u32 = 1;
/// Canonical DeepSeek-V4.1 default image token ID (`config.py:152`).
pub const DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID: u32 = 129_264;

fn deepseek_v41_sanitize_image_placeholder(text: &str) -> String {
    if text.contains(DEEPSEEK_V41_IMAGE_PLACEHOLDER) {
        text.replace(
            DEEPSEEK_V41_IMAGE_PLACEHOLDER,
            DEEPSEEK_V41_IMAGE_SANITIZE_REPLACEMENT,
        )
    } else {
        text.to_string()
    }
}

fn deepseek_v41_render_tools(tools: &[ToolDefinition]) -> String {
    let schemas: Vec<String> = tools
        .iter()
        .map(|t| {
            let mut func = Map::new();
            func.insert("name".into(), Value::String(t.name.clone()));
            if let Some(desc) = &t.description {
                func.insert("description".into(), Value::String(desc.clone()));
            }
            if let Some(params) = &t.parameters {
                func.insert("parameters".into(), params.clone());
            }
            serde_json::to_string(&Value::Object(func)).unwrap_or_else(|_| "{}".into())
        })
        .collect();
    format!(
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml} calls>\" block like the following:\n\n\
<{dsml} calls>\n\
<{dsml} invoke name=\"$TOOL_NAME\">\n\
<{dsml} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml} parameter>\n\
...\n\
</{dsml} invoke>\n\
<{dsml} invoke name=\"$TOOL_NAME2\">\n\
...\n\
</{dsml} invoke>\n\
</{dsml} calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after </think> with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        dsml = DEEPSEEK_V41_DSML_TOKEN,
        schemas = schemas.join("\n"),
    )
}

fn deepseek_v41_encode_arguments_to_dsml(arguments: &Value) -> String {
    let mut val = arguments.clone();
    // Tolerate JSON strings, including double-encoded ones (`encoding.py:533-544`).
    for _ in 0..2 {
        if let Value::String(s) = &val {
            if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                val = parsed;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    let obj = match val {
        Value::Object(map) => map,
        other => {
            let mut m = Map::new();
            m.insert("arguments".into(), other);
            m
        }
    };
    let mut lines = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let (is_str, rendered) = match v {
            Value::String(s) => ("true", s),
            other => (
                "false",
                serde_json::to_string(&other).unwrap_or_else(|_| "null".into()),
            ),
        };
        lines.push(format!(
            "<{dsml} parameter name=\"{k}\" string=\"{is_str}\">{rendered}</{dsml} parameter>",
            dsml = DEEPSEEK_V41_DSML_TOKEN,
        ));
    }
    lines.join("\n")
}

/// Parses the body inside `<｜DSML｜ calls>...</｜DSML｜ calls>` into validated
/// [`ParsedToolCall`] objects following `encoding.py:882-936` and `tool_parser.py:12-40`.
pub fn parse_deepseek_v41_dsml_tool_calls(body: &str) -> Result<Vec<ParsedToolCall>, CoreError> {
    let invoke_open = format!("<{DEEPSEEK_V41_DSML_TOKEN} invoke");
    let invoke_close = format!("</{DEEPSEEK_V41_DSML_TOKEN} invoke>");
    let param_open = format!("<{DEEPSEEK_V41_DSML_TOKEN} parameter");
    let param_close = format!("</{DEEPSEEK_V41_DSML_TOKEN} parameter>");

    let mut rest = body.trim();
    if rest.is_empty() {
        return Err(CoreError::InvalidConfig(
            "empty DeepSeek-V4.1 DSML tool calls block".into(),
        ));
    }

    let mut calls = Vec::new();
    while !rest.is_empty() {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let Some(after_open) = rest.strip_prefix(&invoke_open) else {
            return Err(CoreError::InvalidConfig(format!(
                "expected `{invoke_open}` in DeepSeek-V4.1 DSML block"
            )));
        };
        let Some(tag_end) = after_open.find('>') else {
            return Err(CoreError::InvalidConfig(
                "unterminated DeepSeek-V4.1 DSML invoke tag".into(),
            ));
        };
        let header = after_open[..tag_end].trim();
        let Some(name_rest) = header.strip_prefix("name=\"") else {
            return Err(CoreError::InvalidConfig(format!(
                "malformed DeepSeek-V4.1 DSML invoke header: `{header}`"
            )));
        };
        let Some(tool_name) = name_rest.strip_suffix('"') else {
            return Err(CoreError::InvalidConfig(format!(
                "unterminated DeepSeek-V4.1 DSML invoke name: `{header}`"
            )));
        };
        if tool_name.is_empty() {
            return Err(CoreError::InvalidConfig(
                "empty DeepSeek-V4.1 DSML tool name".into(),
            ));
        }
        // Validate namespace::name has at most one `::` (`encoding.py:110-120`).
        if tool_name.matches("::").count() > 1 {
            return Err(CoreError::InvalidConfig(format!(
                "invalid DeepSeek-V4.1 qualified tool name `{tool_name}`"
            )));
        }

        let after_header = &after_open[tag_end + 1..];
        let Some(close_pos) = after_header.find(&invoke_close) else {
            return Err(CoreError::InvalidConfig(format!(
                "missing `{invoke_close}` for tool `{tool_name}`"
            )));
        };
        let mut params_str = after_header[..close_pos].trim();
        rest = &after_header[close_pos + invoke_close.len()..];

        let mut args = Map::new();
        while !params_str.is_empty() {
            params_str = params_str.trim_start();
            if params_str.is_empty() {
                break;
            }
            let Some(p_after_open) = params_str.strip_prefix(&param_open) else {
                return Err(CoreError::InvalidConfig(format!(
                    "expected `{param_open}` inside invoke `{tool_name}`"
                )));
            };
            let Some(p_tag_end) = p_after_open.find('>') else {
                return Err(CoreError::InvalidConfig(
                    "unterminated DeepSeek-V4.1 DSML parameter tag".into(),
                ));
            };
            let p_header = &p_after_open[..p_tag_end];
            let p_after_gt = &p_after_open[p_tag_end + 1..];
            let Some(p_close_pos) = p_after_gt.find(&param_close) else {
                return Err(CoreError::InvalidConfig(format!(
                    "missing `{param_close}` inside invoke `{tool_name}`"
                )));
            };
            let raw_val = &p_after_gt[..p_close_pos];
            params_str = &p_after_gt[p_close_pos + param_close.len()..];

            // Expect ` name="..." string="true|false"`
            let p_header_trimmed = p_header.trim();
            let Some(after_pname) = p_header_trimmed.strip_prefix("name=\"") else {
                return Err(CoreError::InvalidConfig(format!(
                    "malformed DSML parameter header `{p_header_trimmed}`"
                )));
            };
            let Some((param_name, flag_part)) = after_pname.split_once("\" string=\"") else {
                return Err(CoreError::InvalidConfig(format!(
                    "missing string flag in DSML parameter header `{p_header_trimmed}`"
                )));
            };
            let Some(flag_str) = flag_part.strip_suffix('"') else {
                return Err(CoreError::InvalidConfig(format!(
                    "unterminated string flag in DSML parameter header `{p_header_trimmed}`"
                )));
            };
            if args.contains_key(param_name) {
                return Err(CoreError::InvalidConfig(format!(
                    "duplicate DSML parameter `{param_name}`"
                )));
            }
            let parsed_val = match flag_str {
                "true" => Value::String(raw_val.to_string()),
                "false" => serde_json::from_str::<Value>(raw_val).map_err(|e| {
                    CoreError::InvalidConfig(format!(
                        "invalid JSON for DSML parameter `{param_name}`: {e}"
                    ))
                })?,
                other => {
                    return Err(CoreError::InvalidConfig(format!(
                        "invalid DSML string flag `{other}`"
                    )));
                }
            };
            args.insert(param_name.to_string(), parsed_val);
        }

        calls.push(ParsedToolCall {
            name: tool_name.to_string(),
            arguments: args,
        });
    }

    if calls.is_empty() {
        return Err(CoreError::InvalidConfig(
            "no complete DeepSeek-V4.1 tool invocation".into(),
        ));
    }
    Ok(calls)
}

/// Independent DeepSeek-V4.1 Flash [`crate::traits::ModelChatAdapter`].
///
/// Faithfully implements `3rd/omlx/omlx/patches/deepseek_v41/encoding.py`,
/// `output_parser.py`, and `tool_parser.py`:
/// - `<｜begin▁of▁sentence｜>` / `<｜end▁of▁sentence｜>` / `<｜System｜>` /
///   `<｜User｜>` / `<｜Assistant｜>` turn framing (including mid-conversation system turns).
/// - Numeric reasoning effort header in thinking mode (`low=50`, `high=75`, `xhigh/max=100`).
/// - Tool results merged into user turns as `<tool_result>...</tool_result>` blocks and
///   ordered to match preceding assistant tool calls.
/// - `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tool call encoding &
///   streaming parsing with zero dependency on Qwen4 token IDs.
#[derive(Debug, Clone)]
pub struct DeepSeekV41ChatAdapter {
    stop_ids: Vec<u32>,
    image_pad_id: Option<u32>,
}

impl Default for DeepSeekV41ChatAdapter {
    fn default() -> Self {
        Self::new(
            vec![DEEPSEEK_V41_DEFAULT_EOS_ID],
            Some(DEEPSEEK_V41_DEFAULT_IMAGE_TOKEN_ID),
        )
    }
}

impl DeepSeekV41ChatAdapter {
    pub fn new(stop_ids: Vec<u32>, image_pad_id: Option<u32>) -> Self {
        let stop_ids = if stop_ids.is_empty() {
            vec![DEEPSEEK_V41_DEFAULT_EOS_ID]
        } else {
            stop_ids
        };
        Self {
            stop_ids,
            image_pad_id,
        }
    }

    /// Resolves stop token IDs and image token ID from `eos_ids` + optional tokenizer dir
    /// (`tokenizer.json` / `tokenizer_config.json`), without ever touching Qwen4 token IDs.
    pub fn from_config_and_dir(
        eos_ids: &[u32],
        image_token_id: Option<u32>,
        model_dir: Option<&Path>,
    ) -> Self {
        let mut stops: Vec<u32> = eos_ids.to_vec();
        if let Some(dir) = model_dir
            && let Ok(tok) = Qwen4Tokenizer::from_dir(dir)
            && let Some(eos_id) = tok.token_to_id(DEEPSEEK_V41_EOS_TOKEN)
            && !stops.contains(&eos_id)
        {
            stops.push(eos_id);
        }
        Self::new(stops, image_token_id)
    }

    fn push_sp(out: &mut Vec<u32>, sp: &str, tokenizer: &Qwen4Tokenizer) -> Result<(), CoreError> {
        if let Some(id) = tokenizer.token_to_id(sp) {
            out.push(id);
            return Ok(());
        }
        let ids = tokenizer.tokenize_segment(sp, true)?;
        out.extend_from_slice(&ids);
        Ok(())
    }

    /// Renders the exact DeepSeek-V4.1 prompt string and `starts_in_thinking` flag
    /// (useful for inspection and unit tests verifying `encoding.py` parity).
    pub fn render_prompt_string(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
    ) -> Result<(String, bool), CoreError> {
        let effort = normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;
        let thinking_mode = !matches!(effort, ReasoningEffort::Off);
        let budget: u32 = match effort {
            ReasoningEffort::Low => 50,
            ReasoningEffort::High => 75,
            ReasoningEffort::XHigh => 100,
            ReasoningEffort::Off => 75,
        };

        // 1. Preprocess: merge `role=tool` messages into user messages as `<tool_result>` blocks
        //    and reorder tool results by preceding assistant tool_call order (`encoding.py:191-270`).
        #[derive(Clone)]
        enum DsBlock {
            Text(String),
            Image(usize),
            ToolResult { tool_use_id: String, content: String },
        }
        struct DsMsg {
            role: ChatRole,
            blocks: Vec<DsBlock>,
            reasoning_content: Option<String>,
            tool_calls: Vec<ChatToolCall>,
        }

        let mut merged: Vec<DsMsg> = Vec::new();
        for msg in messages {
            match msg.role {
                ChatRole::Tool => {
                    let mut text = String::new();
                    for p in &msg.parts {
                        if let ChatPart::Text(t) = p {
                            text.push_str(&deepseek_v41_sanitize_image_placeholder(t));
                        }
                    }
                    let blk = DsBlock::ToolResult {
                        tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                        content: text,
                    };
                    if let Some(last) = merged.last_mut()
                        && last.role == ChatRole::User
                    {
                        last.blocks.push(blk);
                    } else {
                        merged.push(DsMsg {
                            role: ChatRole::User,
                            blocks: vec![blk],
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                        });
                    }
                }
                ChatRole::User => {
                    let mut blks = Vec::new();
                    for p in &msg.parts {
                        match p {
                            ChatPart::Text(t) => {
                                blks.push(DsBlock::Text(deepseek_v41_sanitize_image_placeholder(t)));
                            }
                            ChatPart::Image { num_tokens } => {
                                blks.push(DsBlock::Image(*num_tokens));
                            }
                        }
                    }
                    if let Some(last) = merged.last_mut()
                        && last.role == ChatRole::User
                    {
                        last.blocks.extend(blks);
                    } else {
                        merged.push(DsMsg {
                            role: ChatRole::User,
                            blocks: blks,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                        });
                    }
                }
                ChatRole::System | ChatRole::Developer => {
                    let mut blks = Vec::new();
                    for p in &msg.parts {
                        if let ChatPart::Text(t) = p {
                            blks.push(DsBlock::Text(deepseek_v41_sanitize_image_placeholder(t)));
                        }
                    }
                    merged.push(DsMsg {
                        role: ChatRole::System,
                        blocks: blks,
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                    });
                }
                ChatRole::Assistant => {
                    let mut blks = Vec::new();
                    for p in &msg.parts {
                        if let ChatPart::Text(t) = p {
                            blks.push(DsBlock::Text(deepseek_v41_sanitize_image_placeholder(t)));
                        }
                    }
                    merged.push(DsMsg {
                        role: ChatRole::Assistant,
                        blocks: blks,
                        reasoning_content: msg
                            .reasoning_content
                            .as_deref()
                            .map(deepseek_v41_sanitize_image_placeholder),
                        tool_calls: msg.tool_calls.clone(),
                    });
                }
            }
        }

        // Reorder multiple tool_result blocks within a user message by preceding assistant tool call IDs.
        if options.reorder_tool_results {
            let mut last_order: HashMap<String, usize> = HashMap::new();
            for m in &mut merged {
                if m.role == ChatRole::Assistant && !m.tool_calls.is_empty() {
                    last_order.clear();
                    for (idx, tc) in m.tool_calls.iter().enumerate() {
                        if let Some(cid) = &tc.id
                            && !cid.is_empty()
                        {
                            last_order.insert(cid.clone(), idx);
                        }
                    }
                } else if m.role == ChatRole::User && !last_order.is_empty() {
                    let mut tool_positions = Vec::new();
                    let mut tool_items = Vec::new();
                    for (pos, b) in m.blocks.iter().enumerate() {
                        if matches!(b, DsBlock::ToolResult { .. }) {
                            tool_positions.push(pos);
                            tool_items.push(b.clone());
                        }
                    }
                    if tool_items.len() > 1 {
                        tool_items.sort_by_key(|b| match b {
                            DsBlock::ToolResult { tool_use_id, .. } => {
                                last_order.get(tool_use_id).copied().unwrap_or(0)
                            }
                            _ => 0,
                        });
                        for (pos, sorted_blk) in tool_positions.into_iter().zip(tool_items) {
                            m.blocks[pos] = sorted_blk;
                        }
                    }
                }
            }
        }

        // If tools are supplied and message 0 is not a system message, prepend an empty system
        // message to host the tool schemas (aligned with `encoding.py:613-620`).
        if !tools.is_empty() && merged.first().is_none_or(|m| m.role != ChatRole::System) {
            merged.insert(
                0,
                DsMsg {
                    role: ChatRole::System,
                    blocks: Vec::new(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                },
            );
        }

        // `find_last_user_index`: mid-conversation system messages (`idx > 0`) count as user turns.
        let last_user_idx: isize = merged
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, m)| {
                (m.role == ChatRole::User || (m.role == ChatRole::System && idx > 0))
                    .then_some(idx as isize)
            })
            .unwrap_or(-1);

        let effective_drop_thinking = if !tools.is_empty() {
            false
        } else {
            !options.preserve_thinking
        };

        let mut prompt = String::from(DEEPSEEK_V41_BOS_TOKEN);

        for (idx, m) in merged.iter().enumerate() {
            let effort_prefix = if idx == 0 && thinking_mode {
                format!(
                    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                )
            } else {
                String::new()
            };

            if idx == 0 && (!effort_prefix.is_empty() || m.role == ChatRole::System) {
                prompt.push_str(DEEPSEEK_V41_SYSTEM_TOKEN);
            }
            prompt.push_str(&effort_prefix);

            match m.role {
                ChatRole::System | ChatRole::Developer => {
                    if idx > 0 {
                        prompt.push_str(DEEPSEEK_V41_SYSTEM_TOKEN);
                    }
                    let mut sys_text = String::new();
                    for b in &m.blocks {
                        if let DsBlock::Text(t) = b {
                            sys_text.push_str(t);
                        }
                    }
                    prompt.push_str(&sys_text);
                    if idx == 0 && !tools.is_empty() {
                        prompt.push_str("\n\n");
                        prompt.push_str(&deepseek_v41_render_tools(tools));
                    }
                }
                ChatRole::User => {
                    prompt.push_str(DEEPSEEK_V41_USER_TOKEN);
                    let mut parts_rendered = Vec::with_capacity(m.blocks.len());
                    for b in &m.blocks {
                        match b {
                            DsBlock::Text(t) => parts_rendered.push(t.clone()),
                            DsBlock::Image(n) => {
                                parts_rendered.push(DEEPSEEK_V41_IMAGE_PLACEHOLDER.repeat(*n));
                            }
                            DsBlock::ToolResult { content, .. } => {
                                parts_rendered.push(format!("<tool_result>{content}</tool_result>"));
                            }
                        }
                    }
                    prompt.push_str(&parts_rendered.join("\n\n"));
                }
                ChatRole::Assistant => {
                    if thinking_mode
                        && (!effective_drop_thinking || (idx as isize) > last_user_idx)
                        && let Some(rc) = &m.reasoning_content
                    {
                        prompt.push_str(rc);
                        prompt.push_str("</think>");
                    }
                    for b in &m.blocks {
                        if let DsBlock::Text(t) = b {
                            prompt.push_str(t);
                        }
                    }
                    if !m.tool_calls.is_empty() {
                        let mut invs = Vec::with_capacity(m.tool_calls.len());
                        for tc in &m.tool_calls {
                            let args_dsml = deepseek_v41_encode_arguments_to_dsml(&tc.arguments);
                            invs.push(format!(
                                "<{dsml} invoke name=\"{name}\">\n{args_dsml}\n</{dsml} invoke>",
                                dsml = DEEPSEEK_V41_DSML_TOKEN,
                                name = tc.name,
                            ));
                        }
                        prompt.push_str(&format!(
                            "\n\n<{dsml} calls>\n{}\n</{dsml} calls>",
                            invs.join("\n"),
                            dsml = DEEPSEEK_V41_DSML_TOKEN,
                        ));
                    }
                    prompt.push_str(DEEPSEEK_V41_EOS_TOKEN);
                }
                ChatRole::Tool => unreachable!("tool messages already merged"),
            }

            // Transition tokens when followed by assistant or at end of conversation (`encoding.py:705-734`).
            let followed_by_assistant = merged
                .get(idx + 1)
                .is_some_and(|next| next.role == ChatRole::Assistant);
            let is_last = idx + 1 == merged.len();
            if (followed_by_assistant || (is_last && options.add_generation_prompt))
                && (m.role == ChatRole::User || (m.role == ChatRole::System && idx > 0))
            {
                prompt.push_str(DEEPSEEK_V41_ASSISTANT_TOKEN);
                if (!effective_drop_thinking && thinking_mode)
                    || (effective_drop_thinking
                        && thinking_mode
                        && (idx as isize) >= last_user_idx)
                {
                    prompt.push_str("<think>");
                } else {
                    prompt.push_str("</think>");
                }
            }
        }

        // If the conversation ended with index-0 system or empty and generation prompt was requested:
        let starts_in_thinking = if options.add_generation_prompt {
            let last_is_trigger = merged.last().is_some_and(|m| {
                m.role == ChatRole::User || (m.role == ChatRole::System && merged.len() > 1)
            });
            if !last_is_trigger {
                prompt.push_str(DEEPSEEK_V41_ASSISTANT_TOKEN);
                if thinking_mode {
                    prompt.push_str("<think>");
                } else {
                    prompt.push_str("</think>");
                }
            }
            thinking_mode
        } else {
            false
        };

        Ok((prompt, starts_in_thinking))
    }
}

impl crate::traits::ModelChatAdapter for DeepSeekV41ChatAdapter {
    fn family_name(&self) -> &str {
        "deepseek_v41_flash"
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
        let (rendered, starts_in_thinking) = self.render_prompt_string(messages, tools, options)?;

        // Tokenize preserving exact special-token boundaries (`<｜...｜>`, `<think>`, `</think>`).
        const SPECIALS: &[&str] = &[
            DEEPSEEK_V41_BOS_TOKEN,
            DEEPSEEK_V41_EOS_TOKEN,
            DEEPSEEK_V41_SYSTEM_TOKEN,
            DEEPSEEK_V41_USER_TOKEN,
            DEEPSEEK_V41_ASSISTANT_TOKEN,
            DEEPSEEK_V41_IMAGE_PLACEHOLDER,
            "<think>",
            "</think>",
        ];

        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < rendered.len() {
            let mut next_match: Option<(usize, &str)> = None;
            for &sp in SPECIALS {
                if let Some(rel) = rendered[cursor..].find(sp) {
                    let pos = cursor + rel;
                    if next_match.is_none_or(|(best, _)| pos < best) {
                        next_match = Some((pos, sp));
                    }
                }
            }
            match next_match {
                Some((pos, sp)) => {
                    if pos > cursor {
                        out.extend(tokenizer.tokenize_segment(&rendered[cursor..pos], false)?);
                    }
                    if sp == DEEPSEEK_V41_IMAGE_PLACEHOLDER
                        && let Some(pad_id) = self.image_pad_id
                    {
                        out.push(pad_id);
                    } else {
                        Self::push_sp(&mut out, sp, tokenizer)?;
                    }
                    cursor = pos + sp.len();
                }
                None => {
                    out.extend(tokenizer.tokenize_segment(&rendered[cursor..], false)?);
                    break;
                }
            }
        }

        Ok((out, starts_in_thinking))
    }

    fn build_response_parser(
        &self,
        in_thinking: bool,
        _tools: Vec<ToolDefinition>,
    ) -> Box<dyn crate::traits::ChatResponseParser> {
        Box::new(DeepSeekV41ResponseParser::new(in_thinking))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeepSeekV41ParseState {
    Content,
    Reasoning,
    Tool,
}

/// Incremental streaming response parser for DeepSeek-V4.1 Flash (`output_parser.py` &
/// `tool_parser.py`).
///
/// Splits `<think>...</think>` into `reasoning_delta`, visible text into `content_delta`,
/// and `<｜DSML｜ calls>...</｜DSML｜ calls>` into validated [`ParsedToolCall`] objects
/// with chunk-boundary prefix holdback and zero reliance on Qwen4 control token IDs.
#[derive(Debug, Clone)]
pub struct DeepSeekV41ResponseParser {
    state: DeepSeekV41ParseState,
    buffer: String,
    stopped: bool,
}

impl DeepSeekV41ResponseParser {
    pub fn new(in_thinking: bool) -> Self {
        Self {
            state: if in_thinking {
                DeepSeekV41ParseState::Reasoning
            } else {
                DeepSeekV41ParseState::Content
            },
            buffer: String::new(),
            stopped: false,
        }
    }

    fn longest_marker_prefix_hold(buf: &str, markers: &[&str]) -> usize {
        let mut hold = 0usize;
        for &m in markers {
            for (idx, _) in m.char_indices().skip(1) {
                let prefix = &m[..idx];
                if buf.ends_with(prefix) && prefix.len() > hold {
                    hold = prefix.len();
                }
            }
        }
        hold
    }

    fn consume(&mut self, final_flush: bool, delta: &mut StreamingDelta) {
        if self.stopped {
            self.buffer.clear();
            return;
        }
        while !self.buffer.is_empty() {
            match self.state {
                DeepSeekV41ParseState::Tool => {
                    if let Some(end_pos) = self.buffer.find(DEEPSEEK_V41_TOOL_CALLS_END) {
                        let cutoff = end_pos + DEEPSEEK_V41_TOOL_CALLS_END.len();
                        let block = self.buffer[..cutoff].to_string();
                        let inner = &block[DEEPSEEK_V41_TOOL_CALLS_START.len()..end_pos];
                        match parse_deepseek_v41_dsml_tool_calls(inner) {
                            Ok(calls) => {
                                delta.tool_calls.extend(calls);
                                self.stopped = true;
                                self.buffer.clear();
                                break;
                            }
                            Err(_) => {
                                // Invalid envelope cannot terminate the assistant turn (`output_parser.py:55-60`).
                                delta.content_delta.push_str(&block);
                                self.buffer.drain(..cutoff);
                                self.state = DeepSeekV41ParseState::Content;
                                continue;
                            }
                        }
                    } else if final_flush {
                        let raw = std::mem::take(&mut self.buffer);
                        let inner = raw
                            .strip_prefix(DEEPSEEK_V41_TOOL_CALLS_START)
                            .unwrap_or(&raw)
                            .trim_end_matches(DEEPSEEK_V41_EOS_TOKEN);
                        match parse_deepseek_v41_dsml_tool_calls(inner) {
                            Ok(calls) => {
                                delta.tool_calls.extend(calls);
                                self.stopped = true;
                            }
                            Err(_) => {
                                delta.content_delta.push_str(&raw);
                            }
                        }
                        self.state = DeepSeekV41ParseState::Content;
                        break;
                    } else {
                        break;
                    }
                }
                DeepSeekV41ParseState::Reasoning => {
                    let markers = ["</think>", DEEPSEEK_V41_EOS_TOKEN];
                    let found = markers
                        .iter()
                        .filter_map(|&m| self.buffer.find(m).map(|pos| (pos, m)))
                        .min_by_key(|&(pos, _)| pos);
                    if let Some((pos, marker)) = found {
                        if pos > 0 {
                            delta.reasoning_delta.push_str(&self.buffer[..pos]);
                        }
                        self.buffer.drain(..pos + marker.len());
                        if marker == "</think>" {
                            self.state = DeepSeekV41ParseState::Content;
                        }
                        continue;
                    }
                    let hold = if final_flush {
                        0
                    } else {
                        Self::longest_marker_prefix_hold(&self.buffer, &markers)
                    };
                    let emit = self.buffer.len().saturating_sub(hold);
                    if emit > 0 {
                        delta.reasoning_delta.push_str(&self.buffer[..emit]);
                        self.buffer.drain(..emit);
                    }
                    break;
                }
                DeepSeekV41ParseState::Content => {
                    let markers = [
                        "<think>",
                        DEEPSEEK_V41_TOOL_CALLS_START,
                        DEEPSEEK_V41_EOS_TOKEN,
                    ];
                    let found = markers
                        .iter()
                        .filter_map(|&m| self.buffer.find(m).map(|pos| (pos, m)))
                        .min_by_key(|&(pos, _)| pos);
                    if let Some((pos, marker)) = found {
                        if pos > 0 {
                            delta.content_delta.push_str(&self.buffer[..pos]);
                        }
                        if marker == DEEPSEEK_V41_TOOL_CALLS_START {
                            self.buffer.drain(..pos);
                            self.state = DeepSeekV41ParseState::Tool;
                        } else if marker == "<think>" {
                            self.buffer.drain(..pos + marker.len());
                            self.state = DeepSeekV41ParseState::Reasoning;
                        } else {
                            // EOS token stripped from visible output.
                            self.buffer.drain(..pos + marker.len());
                        }
                        continue;
                    }
                    let hold = if final_flush {
                        0
                    } else {
                        Self::longest_marker_prefix_hold(&self.buffer, &markers)
                    };
                    let emit = self.buffer.len().saturating_sub(hold);
                    if emit > 0 {
                        delta.content_delta.push_str(&self.buffer[..emit]);
                        self.buffer.drain(..emit);
                    }
                    break;
                }
            }
        }
    }
}

impl crate::traits::ChatResponseParser for DeepSeekV41ResponseParser {
    fn push_token_text(&mut self, _token_id: Option<u32>, text: &str) -> StreamingDelta {
        // Deliberately ignores numeric token_id so Qwen4 control IDs can never interfere.
        self.push(text)
    }

    fn push(&mut self, chunk: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        if !self.stopped {
            self.buffer.push_str(chunk);
            self.consume(false, &mut delta);
        }
        delta
    }

    fn finish(&mut self) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        self.consume(true, &mut delta);
        delta
    }

    fn is_stopped(&self) -> bool {
        self.stopped
    }
}

