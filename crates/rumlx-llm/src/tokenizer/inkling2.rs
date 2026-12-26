//! Inkling-2 & Inkling Small chat protocol adapter and streaming response parser.

#[allow(unused_imports)]
use super::*;

// ============================================================================
// Inkling-2 & Inkling Small Chat Protocol Adapter & Streaming Response Parser
// ============================================================================

pub const INKLING2_PAD_ID: u32 = 199_999;
pub const INKLING2_MESSAGE_USER_ID: u32 = 200_000;
pub const INKLING2_MESSAGE_MODEL_ID: u32 = 200_001;
pub const INKLING2_MESSAGE_SYSTEM_ID: u32 = 200_002;
pub const INKLING2_MESSAGE_TOOL_ID: u32 = 200_003;
pub const INKLING2_CONTENT_TEXT_ID: u32 = 200_004;
pub const INKLING2_CONTENT_IMAGE_ID: u32 = 200_005;
pub const INKLING2_EOS_ID: u32 = 200_006;
pub const INKLING2_CONTENT_THINKING_ID: u32 = 200_008;
pub const INKLING2_END_MESSAGE_ID: u32 = 200_010;
pub const INKLING2_CONTENT_TOOL_ERROR_ID: u32 = 200_022;
pub const INKLING2_CONTENT_XML_ID: u32 = 200_024;
pub const INKLING2_BEGIN_OF_TEXT_ID: u32 = 200_028;
pub const INKLING2_CONTENT_INVOKE_TOOL_JSON_ID: u32 = 200_049;
pub const INKLING2_IMAGE_PAD_ID: u32 = 200_054;
pub const INKLING2_CONTENT_INVOKE_TOOL_TEXT_ID: u32 = 200_057;

pub const INKLING2_MESSAGE_USER: &str = "<|message_user|>";
pub const INKLING2_MESSAGE_MODEL: &str = "<|message_model|>";
pub const INKLING2_MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const INKLING2_MESSAGE_TOOL: &str = "<|message_tool|>";
pub const INKLING2_CONTENT_TEXT: &str = "<|content_text|>";
pub const INKLING2_CONTENT_IMAGE: &str = "<|content_image|>";
pub const INKLING2_CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const INKLING2_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const INKLING2_END_MESSAGE: &str = "<|end_message|>";
pub const INKLING2_CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const INKLING2_CONTENT_XML: &str = "<|content_xml|>";
pub const INKLING2_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const INKLING2_IMAGE_PAD: &str = "<|unused_200054|>";
pub const INKLING2_CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";

const INKLING2_CONTROL_TAGS: &[&str] = &[
    INKLING2_MESSAGE_USER,
    INKLING2_MESSAGE_MODEL,
    INKLING2_MESSAGE_SYSTEM,
    INKLING2_MESSAGE_TOOL,
    INKLING2_CONTENT_TEXT,
    INKLING2_CONTENT_IMAGE,
    INKLING2_CONTENT_MODEL_END_SAMPLING,
    INKLING2_CONTENT_THINKING,
    INKLING2_END_MESSAGE,
    INKLING2_CONTENT_TOOL_ERROR,
    INKLING2_CONTENT_XML,
    INKLING2_CONTENT_INVOKE_TOOL_JSON,
    INKLING2_CONTENT_INVOKE_TOOL_TEXT,
    ENDOFTEXT,
];

/// Model-family [`crate::traits::ModelChatAdapter`] for `Inkling-2-Mini` and `Inkling Small`.
///
/// Mirrors the real checkpoint `chat_template.jinja` and `tokenizer_config.json`:
/// - Control tags: `<|message_user|>`, `<|message_model|>`, `<|message_system|>`,
///   `<|message_tool|>`, `<|content_text|>`, `<|content_thinking|>`, `<|content_image|>`,
///   `<|content_invoke_tool_json|>`, `<|end_message|>`, `<|content_model_end_sampling|>`.
/// - Canonical EOS token ID `200006` (`<|content_model_end_sampling|>`, plus `199999` `<|endoftext|>`).
/// - Image placeholder token ID `200054` (`<|unused_200054|>`).
/// - Never enters Qwen4 `Thinking` mode deadlock (`starts_in_thinking_mode == false`).
#[derive(Debug, Clone)]
pub struct Inkling2ChatAdapter {
    family: String,
    stop_ids: Vec<u32>,
    image_pad_id: Option<u32>,
}

impl Default for Inkling2ChatAdapter {
    fn default() -> Self {
        Self::new(
            "inkling2",
            vec![INKLING2_EOS_ID, INKLING2_PAD_ID],
            Some(INKLING2_IMAGE_PAD_ID),
        )
    }
}

impl Inkling2ChatAdapter {
    pub fn new(
        family: impl Into<String>,
        stop_ids: Vec<u32>,
        image_pad_id: Option<u32>,
    ) -> Self {
        let stop_ids = if stop_ids.is_empty() {
            vec![INKLING2_EOS_ID, INKLING2_PAD_ID]
        } else {
            stop_ids
        };
        Self {
            family: family.into(),
            stop_ids,
            image_pad_id,
        }
    }

    pub fn for_inkling_small(stop_ids: Vec<u32>, image_pad_id: Option<u32>) -> Self {
        Self::new("inkling_small", stop_ids, image_pad_id)
    }

    fn effort_str(options: &ChatOptions) -> Result<&'static str, CoreError> {
        let effort = normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;
        Ok(match effort {
            ReasoningEffort::Off => "0",
            ReasoningEffort::Low => "0.2",
            ReasoningEffort::High => "0.9",
            ReasoningEffort::XHigh => "0.99",
        })
    }

    fn push_control(
        out: &mut Vec<u32>,
        tag: &str,
        fallback_id: u32,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(), CoreError> {
        let ids = tokenizer.tokenize_segment(tag, true)?;
        if ids.len() == 1 {
            out.push(ids[0]);
        } else if !ids.is_empty() {
            // Tokenizer may be synthetic without Inkling special strings registered.
            if fallback_id < tokenizer.vocab_size() as u32 {
                out.push(fallback_id);
            } else {
                out.extend_from_slice(&ids);
            }
        }
        Ok(())
    }

    fn emit_thinking_effort(
        out: &mut Vec<u32>,
        effort_num: &str,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(), CoreError> {
        Self::push_control(out, INKLING2_MESSAGE_SYSTEM, INKLING2_MESSAGE_SYSTEM_ID, tokenizer)?;
        Self::push_control(out, INKLING2_CONTENT_TEXT, INKLING2_CONTENT_TEXT_ID, tokenizer)?;
        let body = format!("Thinking effort level: {effort_num}");
        out.extend(tokenizer.tokenize_segment(&body, false)?);
        Self::push_control(out, INKLING2_END_MESSAGE, INKLING2_END_MESSAGE_ID, tokenizer)?;
        Ok(())
    }

    fn canonicalize_json_value(v: &Value) -> Value {
        match v {
            Value::Object(map) => {
                let mut sorted: Vec<(&String, &Value)> = map.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(b.0));
                let mut out = Map::new();
                for (k, val) in sorted {
                    out.insert(k.clone(), Self::canonicalize_json_value(val));
                }
                Value::Object(out)
            }
            Value::Array(arr) => {
                Value::Array(arr.iter().map(Self::canonicalize_json_value).collect())
            }
            other => other.clone(),
        }
    }
}

impl crate::traits::ModelChatAdapter for Inkling2ChatAdapter {
    fn family_name(&self) -> &str {
        &self.family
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
        let effort_num = Self::effort_str(options)?;
        let mut out: Vec<u32> = Vec::new();

        // 1. Tool declarations (`<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`)
        if !tools.is_empty() {
            let specs: Vec<Value> = tools
                .iter()
                .map(|t| {
                    let mut obj = Map::new();
                    obj.insert(
                        "description".into(),
                        Value::String(t.description.clone().unwrap_or_default()),
                    );
                    obj.insert("name".into(), Value::String(t.name.clone()));
                    obj.insert(
                        "parameters".into(),
                        t.parameters
                            .as_ref()
                            .map(Self::canonicalize_json_value)
                            .unwrap_or_else(|| Value::Object(Map::new())),
                    );
                    obj.insert("type".into(), Value::String("function".into()));
                    Value::Object(obj)
                })
                .collect();
            let json_str = serde_json::to_string(&Value::Array(specs))?;
            Self::push_control(
                &mut out,
                INKLING2_MESSAGE_SYSTEM,
                INKLING2_MESSAGE_SYSTEM_ID,
                tokenizer,
            )?;
            out.extend(tokenizer.tokenize_segment("tool_declare", false)?);
            Self::push_control(
                &mut out,
                INKLING2_CONTENT_XML,
                INKLING2_CONTENT_XML_ID,
                tokenizer,
            )?;
            out.extend(tokenizer.tokenize_segment(&json_str, false)?);
            Self::push_control(
                &mut out,
                INKLING2_END_MESSAGE,
                INKLING2_END_MESSAGE_ID,
                tokenizer,
            )?;
        }

        let mut effort_emitted = false;
        let image_pad_id = self.image_pad_id.unwrap_or(INKLING2_IMAGE_PAD_ID);

        for message in messages {
            let is_system = matches!(message.role, ChatRole::System | ChatRole::Developer);
            if !effort_emitted && !is_system {
                Self::emit_thinking_effort(&mut out, effort_num, tokenizer)?;
                effort_emitted = true;
            }

            let (role_tag, role_id) = match message.role {
                ChatRole::System | ChatRole::Developer => {
                    (INKLING2_MESSAGE_SYSTEM, INKLING2_MESSAGE_SYSTEM_ID)
                }
                ChatRole::User => (INKLING2_MESSAGE_USER, INKLING2_MESSAGE_USER_ID),
                ChatRole::Assistant => (INKLING2_MESSAGE_MODEL, INKLING2_MESSAGE_MODEL_ID),
                ChatRole::Tool => (INKLING2_MESSAGE_TOOL, INKLING2_MESSAGE_TOOL_ID),
            };

            // Resolve optional header suffix (tool name or assistant name).
            let resolved_name: Option<String> = match message.role {
                ChatRole::Tool => message.name.clone().or_else(|| {
                    let target_id = message.tool_call_id.as_deref()?;
                    for prev in messages {
                        if prev.role == ChatRole::Assistant {
                            for tc in &prev.tool_calls {
                                if tc.id.as_deref() == Some(target_id) {
                                    return Some(tc.name.clone());
                                }
                            }
                        }
                    }
                    None
                }),
                ChatRole::Assistant => message.name.clone(),
                _ => None,
            };

            let push_header = |buf: &mut Vec<u32>| -> Result<(), CoreError> {
                Self::push_control(buf, role_tag, role_id, tokenizer)?;
                if let Some(ref name) = resolved_name
                    && !name.is_empty()
                {
                    buf.extend(tokenizer.tokenize_segment(name, false)?);
                }
                Ok(())
            };

            // Optional assistant reasoning_content
            if message.role == ChatRole::Assistant
                && let Some(ref reasoning) = message.reasoning_content
                && !reasoning.is_empty()
            {
                push_header(&mut out)?;
                Self::push_control(
                    &mut out,
                    INKLING2_CONTENT_THINKING,
                    INKLING2_CONTENT_THINKING_ID,
                    tokenizer,
                )?;
                out.extend(tokenizer.tokenize_segment(reasoning, false)?);
                Self::push_control(
                    &mut out,
                    INKLING2_END_MESSAGE,
                    INKLING2_END_MESSAGE_ID,
                    tokenizer,
                )?;
            }

            // Content parts (text / image)
            if message.parts.is_empty() {
                let skip_empty_assistant = message.role == ChatRole::Assistant
                    && (!message.tool_calls.is_empty()
                        || message
                            .reasoning_content
                            .as_deref()
                            .is_some_and(|r| !r.is_empty()));
                if !skip_empty_assistant {
                    push_header(&mut out)?;
                    Self::push_control(
                        &mut out,
                        INKLING2_CONTENT_TEXT,
                        INKLING2_CONTENT_TEXT_ID,
                        tokenizer,
                    )?;
                    Self::push_control(
                        &mut out,
                        INKLING2_END_MESSAGE,
                        INKLING2_END_MESSAGE_ID,
                        tokenizer,
                    )?;
                }
            } else {
                for part in &message.parts {
                    match part {
                        ChatPart::Text(text) => {
                            push_header(&mut out)?;
                            Self::push_control(
                                &mut out,
                                INKLING2_CONTENT_TEXT,
                                INKLING2_CONTENT_TEXT_ID,
                                tokenizer,
                            )?;
                            out.extend(tokenizer.tokenize_segment(text, false)?);
                            Self::push_control(
                                &mut out,
                                INKLING2_END_MESSAGE,
                                INKLING2_END_MESSAGE_ID,
                                tokenizer,
                            )?;
                        }
                        ChatPart::Image { num_tokens } => {
                            push_header(&mut out)?;
                            Self::push_control(
                                &mut out,
                                INKLING2_CONTENT_IMAGE,
                                INKLING2_CONTENT_IMAGE_ID,
                                tokenizer,
                            )?;
                            let count = (*num_tokens).max(1);
                            for _ in 0..count {
                                Self::push_control(
                                    &mut out,
                                    INKLING2_IMAGE_PAD,
                                    image_pad_id,
                                    tokenizer,
                                )?;
                            }
                            Self::push_control(
                                &mut out,
                                INKLING2_END_MESSAGE,
                                INKLING2_END_MESSAGE_ID,
                                tokenizer,
                            )?;
                        }
                    }
                }
            }

            // Assistant tool calls
            if message.role == ChatRole::Assistant && !message.tool_calls.is_empty() {
                for tc in &message.tool_calls {
                    Self::push_control(
                        &mut out,
                        INKLING2_MESSAGE_MODEL,
                        INKLING2_MESSAGE_MODEL_ID,
                        tokenizer,
                    )?;
                    out.extend(tokenizer.tokenize_segment(&tc.name, false)?);
                    Self::push_control(
                        &mut out,
                        INKLING2_CONTENT_INVOKE_TOOL_JSON,
                        INKLING2_CONTENT_INVOKE_TOOL_JSON_ID,
                        tokenizer,
                    )?;
                    let args_val = match &tc.arguments {
                        Value::String(s) => serde_json::from_str::<Value>(s)
                            .unwrap_or_else(|_| Value::Object(Map::new())),
                        other => other.clone(),
                    };
                    let canon_args = Self::canonicalize_json_value(&args_val);
                    let payload = format!(
                        "{{\"name\":{},\"args\":{}}}",
                        serde_json::to_string(&tc.name)?,
                        serde_json::to_string(&canon_args)?
                    );
                    out.extend(tokenizer.tokenize_segment(&payload, false)?);
                    Self::push_control(
                        &mut out,
                        INKLING2_END_MESSAGE,
                        INKLING2_END_MESSAGE_ID,
                        tokenizer,
                    )?;
                }
            }

            if message.role == ChatRole::Assistant {
                Self::push_control(
                    &mut out,
                    INKLING2_CONTENT_MODEL_END_SAMPLING,
                    INKLING2_EOS_ID,
                    tokenizer,
                )?;
            }
        }

        if !effort_emitted {
            Self::emit_thinking_effort(&mut out, effort_num, tokenizer)?;
        }

        // Inkling-2 emits its own `<|message_model|><|content_thinking|>` or
        // `<|message_model|><|content_text|>` tags — never start locked in Thinking!
        Ok((out, false))
    }

    fn build_response_parser(
        &self,
        _in_thinking: bool,
        _tools: Vec<ToolDefinition>,
    ) -> Box<dyn crate::traits::ChatResponseParser> {
        Box::new(Inkling2ResponseParser::new())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inkling2ParsePhase {
    Idle,
    Header,
    Thinking,
    Content,
    ToolJson,
}

/// Incremental streaming response parser for Inkling-2 & Inkling Small.
///
/// Parses `<|message_model|>...<|content_thinking|>...<|end_message|>`,
/// `<|content_text|>...<|end_message|>`, and `<|content_invoke_tool_json|>...<|end_message|>`
/// into OpenAI `reasoning_content`, `content`, and `tool_calls`. Plain untagged text streams
/// straight into `content_delta` so non-tagged outputs never deadlock.
#[derive(Debug, Clone)]
pub struct Inkling2ResponseParser {
    phase: Inkling2ParsePhase,
    pending: String,
    tool_json_buf: String,
}

impl Default for Inkling2ResponseParser {
    fn default() -> Self {
        Self::new()
    }
}

impl Inkling2ResponseParser {
    pub fn new() -> Self {
        Self {
            phase: Inkling2ParsePhase::Idle,
            pending: String::new(),
            tool_json_buf: String::new(),
        }
    }

    fn flush_tool_json(&mut self, delta: &mut StreamingDelta) {
        let raw = self.tool_json_buf.trim();
        if raw.is_empty() {
            self.tool_json_buf.clear();
            return;
        }
        if let Ok(val) = serde_json::from_str::<Value>(raw)
            && let Some(name) = val.get("name").and_then(|v| v.as_str())
        {
            let arguments = val
                .get("args")
                .or_else(|| val.get("arguments"))
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            delta.tool_calls.push(ParsedToolCall {
                name: name.to_string(),
                arguments,
            });
            self.tool_json_buf.clear();
            return;
        }
        delta.content_delta.push_str(raw);
        self.tool_json_buf.clear();
    }

    fn emit_text(&mut self, s: &str, delta: &mut StreamingDelta) {
        if s.is_empty() {
            return;
        }
        match self.phase {
            Inkling2ParsePhase::Idle | Inkling2ParsePhase::Content => {
                delta.content_delta.push_str(s);
            }
            Inkling2ParsePhase::Thinking => {
                delta.reasoning_delta.push_str(s);
            }
            Inkling2ParsePhase::ToolJson => {
                self.tool_json_buf.push_str(s);
            }
            Inkling2ParsePhase::Header => {
                // Header name between `<|message_model|>` and `<|content_*|>` is metadata.
            }
        }
    }

    fn apply_tag(&mut self, tag: &str, delta: &mut StreamingDelta) {
        match tag {
            INKLING2_MESSAGE_MODEL => {
                if self.phase == Inkling2ParsePhase::ToolJson {
                    self.flush_tool_json(delta);
                }
                self.phase = Inkling2ParsePhase::Header;
            }
            INKLING2_CONTENT_THINKING => {
                if self.phase == Inkling2ParsePhase::ToolJson {
                    self.flush_tool_json(delta);
                }
                self.phase = Inkling2ParsePhase::Thinking;
            }
            INKLING2_CONTENT_TEXT
            | INKLING2_CONTENT_TOOL_ERROR
            | INKLING2_CONTENT_INVOKE_TOOL_TEXT => {
                if self.phase == Inkling2ParsePhase::ToolJson {
                    self.flush_tool_json(delta);
                }
                self.phase = Inkling2ParsePhase::Content;
            }
            INKLING2_CONTENT_INVOKE_TOOL_JSON => {
                if self.phase == Inkling2ParsePhase::ToolJson {
                    self.flush_tool_json(delta);
                }
                self.tool_json_buf.clear();
                self.phase = Inkling2ParsePhase::ToolJson;
            }
            INKLING2_END_MESSAGE | INKLING2_CONTENT_MODEL_END_SAMPLING | ENDOFTEXT => {
                if self.phase == Inkling2ParsePhase::ToolJson {
                    self.flush_tool_json(delta);
                }
                self.phase = Inkling2ParsePhase::Idle;
            }
            _ => {}
        }
    }

    fn longest_tag_prefix_tail(s: &str) -> usize {
        // Hold back trailing `<` or `<|...` that could begin any Inkling-2 control tag.
        let bytes = s.as_bytes();
        let max_len = INKLING2_CONTROL_TAGS
            .iter()
            .map(|t| t.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        let search_start = bytes.len().saturating_sub(max_len);
        for i in search_start..bytes.len() {
            if bytes[i] == b'<' && s.is_char_boundary(i) {
                let tail = &s[i..];
                if INKLING2_CONTROL_TAGS.iter().any(|tag| tag.starts_with(tail)) {
                    return tail.len();
                }
            }
        }
        0
    }

    fn drain_pending(&mut self, delta: &mut StreamingDelta, flush_all: bool) {
        loop {
            // Find the earliest complete control tag in `self.pending`.
            let mut earliest: Option<(usize, &'static str)> = None;
            for &tag in INKLING2_CONTROL_TAGS {
                if let Some(pos) = self.pending.find(tag)
                    && earliest.is_none_or(|(best_pos, _)| pos < best_pos)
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
                if self.phase == Inkling2ParsePhase::ToolJson {
                    self.flush_tool_json(delta);
                }
            } else {
                let hold = Self::longest_tag_prefix_tail(&self.pending);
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

impl crate::traits::ChatResponseParser for Inkling2ResponseParser {
    fn push_token_text(&mut self, token_id: Option<u32>, text: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        if let Some(tid) = token_id {
            let tag_opt = match tid {
                INKLING2_MESSAGE_MODEL_ID => Some(INKLING2_MESSAGE_MODEL),
                INKLING2_CONTENT_THINKING_ID => Some(INKLING2_CONTENT_THINKING),
                INKLING2_CONTENT_TEXT_ID => Some(INKLING2_CONTENT_TEXT),
                INKLING2_CONTENT_TOOL_ERROR_ID => Some(INKLING2_CONTENT_TOOL_ERROR),
                INKLING2_CONTENT_INVOKE_TOOL_TEXT_ID => Some(INKLING2_CONTENT_INVOKE_TOOL_TEXT),
                INKLING2_CONTENT_INVOKE_TOOL_JSON_ID => Some(INKLING2_CONTENT_INVOKE_TOOL_JSON),
                INKLING2_END_MESSAGE_ID => Some(INKLING2_END_MESSAGE),
                INKLING2_EOS_ID => Some(INKLING2_CONTENT_MODEL_END_SAMPLING),
                INKLING2_PAD_ID => Some(ENDOFTEXT),
                _ => None,
            };
            if let Some(tag) = tag_opt {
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

