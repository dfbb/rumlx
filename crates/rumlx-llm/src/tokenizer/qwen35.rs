//! Qwen3.5 / 3.6 / 3.8 / Qwen3-Next chat adapter and streaming response parser.

#[allow(unused_imports)]
use super::*;

// ============================================================================
// Qwen3.5 / 3.6 / 3.8 / Qwen3-Next Chat Adapter & Streaming Response Parser
// ============================================================================

/// Default Qwen3.5 / Qwen3-Next ChatML EOS token IDs when config omits `eos_token_id`.
pub const QWEN35_DEFAULT_IM_END_ID: u32 = 151_645;
pub const QWEN35_DEFAULT_ENDOFTEXT_ID: u32 = 151_643;

/// Independent [`crate::traits::ModelChatAdapter`] for `Qwen3.5/3.6/3.8` and `Qwen3-Next`.
///
/// Decoupled completely from hardcoded Qwen4 token IDs (`248046`/`248056`/`248069`):
/// stop token IDs and image placeholder IDs are read from checkpoint config/tokenizer,
/// and streaming `<think>`/`<tool_call>` parsing is purely tag-driven.
#[derive(Debug, Clone)]
pub struct Qwen35ChatAdapter {
    family: String,
    stop_ids: Vec<u32>,
    image_pad_id: Option<u32>,
}

impl Default for Qwen35ChatAdapter {
    fn default() -> Self {
        Self::new(
            vec![QWEN35_DEFAULT_IM_END_ID, QWEN35_DEFAULT_ENDOFTEXT_ID],
            None,
        )
    }
}

impl Qwen35ChatAdapter {
    pub fn new(stop_ids: Vec<u32>, image_pad_id: Option<u32>) -> Self {
        Self::with_family("qwen3_5", stop_ids, image_pad_id)
    }

    pub fn with_family(
        family: impl Into<String>,
        stop_ids: Vec<u32>,
        image_pad_id: Option<u32>,
    ) -> Self {
        let stop_ids = if stop_ids.is_empty() {
            vec![QWEN35_DEFAULT_IM_END_ID, QWEN35_DEFAULT_ENDOFTEXT_ID]
        } else {
            stop_ids
        };
        Self {
            family: family.into(),
            stop_ids,
            image_pad_id,
        }
    }

    fn push_tag(out: &mut Vec<u32>, tag: &str, tokenizer: &Qwen4Tokenizer) -> Result<(), CoreError> {
        let ids = tokenizer.tokenize_segment(tag, true)?;
        out.extend_from_slice(&ids);
        Ok(())
    }

    fn render_tool_declarations(tools: &[ToolDefinition]) -> Result<String, CoreError> {
        let mut buf = String::from(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            let obj = serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description.as_deref().unwrap_or(""),
                    "parameters": t.parameters.clone().unwrap_or_else(|| Value::Object(Map::new())),
                }
            });
            buf.push_str(&serde_json::to_string(&obj)?);
            buf.push('\n');
        }
        buf.push_str(
            "</tools>\n\nFor each function call, return a json object with function name and \
             arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
             {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
        Ok(buf)
    }
}

impl crate::traits::ModelChatAdapter for Qwen35ChatAdapter {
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
        let mut out: Vec<u32> = Vec::new();
        let has_system = messages
            .first()
            .is_some_and(|m| matches!(m.role, ChatRole::System | ChatRole::Developer));

        if !has_system && !tools.is_empty() {
            Self::push_tag(&mut out, "<|im_start|>", tokenizer)?;
            let sys = format!("system\n{}", Self::render_tool_declarations(tools)?);
            out.extend(tokenizer.tokenize_segment(&sys, false)?);
            Self::push_tag(&mut out, "<|im_end|>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment("\n", false)?);
        }

        for (idx, msg) in messages.iter().enumerate() {
            let role = match msg.role {
                ChatRole::System | ChatRole::Developer => "system",
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
                ChatRole::Tool => "user",
            };
            Self::push_tag(&mut out, "<|im_start|>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment(&format!("{role}\n"), false)?);

            if msg.role == ChatRole::Tool {
                out.extend(tokenizer.tokenize_segment("<tool_response>\n", false)?);
                for part in &msg.parts {
                    if let ChatPart::Text(t) = part {
                        out.extend(tokenizer.tokenize_segment(t, false)?);
                    }
                }
                out.extend(tokenizer.tokenize_segment("\n</tool_response>", false)?);
            } else {
                if msg.role == ChatRole::Assistant
                    && let Some(ref r) = msg.reasoning_content
                    && !r.is_empty()
                {
                    Self::push_tag(&mut out, "<think>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment(&format!("\n{r}\n"), false)?);
                    Self::push_tag(&mut out, "</think>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("\n\n", false)?);
                }
                for part in &msg.parts {
                    match part {
                        ChatPart::Text(t) => {
                            out.extend(tokenizer.tokenize_segment(t, false)?);
                        }
                        ChatPart::Image { num_tokens } => {
                            Self::push_tag(&mut out, "<|vision_start|>", tokenizer)?;
                            if let Some(pad_id) = self.image_pad_id {
                                out.extend(std::iter::repeat_n(pad_id, *num_tokens));
                            } else {
                                for _ in 0..*num_tokens {
                                    Self::push_tag(&mut out, "<|image_pad|>", tokenizer)?;
                                }
                            }
                            Self::push_tag(&mut out, "<|vision_end|>", tokenizer)?;
                        }
                    }
                }
                if idx == 0 && has_system && !tools.is_empty() {
                    let decl = Self::render_tool_declarations(tools)?;
                    out.extend(tokenizer.tokenize_segment(&decl, false)?);
                }
                if msg.role == ChatRole::Assistant {
                    for tc in &msg.tool_calls {
                        let args_val: Value = match &tc.arguments {
                            Value::String(s) => serde_json::from_str(s)
                                .unwrap_or_else(|_| Value::String(s.clone())),
                            other => other.clone(),
                        };
                        let payload = serde_json::json!({
                            "name": tc.name,
                            "arguments": args_val,
                        });
                        Self::push_tag(&mut out, "<tool_call>", tokenizer)?;
                        out.extend(tokenizer.tokenize_segment(
                            &format!("\n{}\n", serde_json::to_string(&payload)?),
                            false,
                        )?);
                        Self::push_tag(&mut out, "</tool_call>", tokenizer)?;
                    }
                }
            }

            Self::push_tag(&mut out, "<|im_end|>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment("\n", false)?);
        }

        let mut starts_in_thinking = false;
        if options.add_generation_prompt {
            Self::push_tag(&mut out, "<|im_start|>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment("assistant\n", false)?);
            let want_think = match (options.enable_thinking, options.reasoning_effort) {
                (Some(b), _) => b,
                (None, Some(ReasoningEffort::Off)) => false,
                (None, Some(_)) => true,
                (None, None) => false,
            };
            if want_think {
                Self::push_tag(&mut out, "<think>", tokenizer)?;
                out.extend(tokenizer.tokenize_segment("\n", false)?);
                starts_in_thinking = true;
            } else if options.enable_thinking == Some(false) {
                Self::push_tag(&mut out, "<think>", tokenizer)?;
                out.extend(tokenizer.tokenize_segment("\n\n", false)?);
                Self::push_tag(&mut out, "</think>", tokenizer)?;
                out.extend(tokenizer.tokenize_segment("\n\n", false)?);
            }
        }

        Ok((out, starts_in_thinking))
    }

    fn build_response_parser(
        &self,
        in_thinking: bool,
        tools: Vec<ToolDefinition>,
    ) -> Box<dyn crate::traits::ChatResponseParser> {
        Box::new(Qwen35ResponseParser::new(in_thinking, tools))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen35ParsePhase {
    Content,
    Thinking,
    ToolCall,
}

/// Tag-driven streaming response parser for Qwen3.5 / 3.6 / 3.8 / Qwen3-Next.
///
/// Splits `<think>...</think>` into `reasoning_delta`, `<tool_call>...</tool_call>`
/// (JSON or `<function=...><parameter=...>`) into structured `tool_calls`, and normal text
/// into `content_delta` without relying on Qwen4 token IDs.
#[derive(Debug, Clone)]
pub struct Qwen35ResponseParser {
    phase: Qwen35ParsePhase,
    pending: String,
    tool_buf: String,
    tools: Vec<ToolDefinition>,
    call_counter: usize,
}

impl Qwen35ResponseParser {
    pub fn new(in_thinking: bool, tools: Vec<ToolDefinition>) -> Self {
        Self {
            phase: if in_thinking {
                Qwen35ParsePhase::Thinking
            } else {
                Qwen35ParsePhase::Content
            },
            pending: String::new(),
            tool_buf: String::new(),
            tools,
            call_counter: 0,
        }
    }

    fn longest_prefix_tail(buf: &str, markers: &[&str]) -> usize {
        let mut max_hold = 0usize;
        for &m in markers {
            let limit = buf.len().min(m.len().saturating_sub(1));
            for n in (1..=limit).rev() {
                if buf.is_char_boundary(buf.len() - n) && m.starts_with(&buf[buf.len() - n..]) {
                    max_hold = max_hold.max(n);
                    break;
                }
            }
        }
        max_hold
    }

    fn parse_tool_payload(&mut self, raw: &str) -> Option<ParsedToolCall> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed)
            && let Some(name) = val.get("name").and_then(Value::as_str)
        {
            let args_map = match val.get("arguments") {
                Some(Value::Object(m)) => m.clone(),
                Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s)
                    .unwrap_or_default(),
                _ => Map::new(),
            };
            self.call_counter += 1;
            return Some(ParsedToolCall {
                name: name.to_string(),
                arguments: args_map,
            });
        }
        // Fallback: XML `<function=name><parameter=k>v</parameter></function>` syntax.
        if let Some(fstart) = trimmed.find("<function=") {
            let after = &trimmed[fstart + "<function=".len()..];
            if let Some(gt) = after.find('>') {
                let name = after[..gt].trim().to_string();
                let body = &after[gt + 1..];
                let body = body.split("</function>").next().unwrap_or(body);
                let mut map = Map::new();
                let mut rest = body;
                while let Some(pstart) = rest.find("<parameter=") {
                    let pa = &rest[pstart + "<parameter=".len()..];
                    let Some(pgt) = pa.find('>') else { break };
                    let pname = pa[..pgt].trim().to_string();
                    let pval_all = &pa[pgt + 1..];
                    if let Some(pend) = pval_all.find("</parameter>") {
                        let pval = pval_all[..pend].trim();
                        let parsed = serde_json::from_str::<Value>(pval)
                            .unwrap_or_else(|_| Value::String(pval.to_string()));
                        map.insert(pname, parsed);
                        rest = &pval_all[pend + "</parameter>".len()..];
                    } else {
                        break;
                    }
                }
                let _ = &self.tools;
                self.call_counter += 1;
                return Some(ParsedToolCall {
                    name,
                    arguments: map,
                });
            }
        }
        None
    }

    fn emit_text(&mut self, text: &str, delta: &mut StreamingDelta) {
        if text.is_empty() {
            return;
        }
        match self.phase {
            Qwen35ParsePhase::Content => delta.content_delta.push_str(text),
            Qwen35ParsePhase::Thinking => delta.reasoning_delta.push_str(text),
            Qwen35ParsePhase::ToolCall => self.tool_buf.push_str(text),
        }
    }

    fn drain(&mut self, delta: &mut StreamingDelta, final_flush: bool) {
        const MARKERS: &[&str] = &[
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|im_end|>",
            "<|endoftext|>",
        ];
        loop {
            let mut best: Option<(usize, &str)> = None;
            for &m in MARKERS {
                if let Some(idx) = self.pending.find(m)
                    && best.is_none_or(|(bidx, _)| idx < bidx)
                {
                    best = Some((idx, m));
                }
            }
            if let Some((idx, marker)) = best {
                if idx > 0 {
                    let before = self.pending[..idx].to_string();
                    self.emit_text(&before, delta);
                }
                self.pending.drain(..idx + marker.len());
                match marker {
                    "<think>" => self.phase = Qwen35ParsePhase::Thinking,
                    "</think>" => {
                        if self.phase == Qwen35ParsePhase::Thinking {
                            self.phase = Qwen35ParsePhase::Content;
                        }
                    }
                    "<tool_call>" => {
                        self.tool_buf.clear();
                        self.phase = Qwen35ParsePhase::ToolCall;
                    }
                    "</tool_call>" => {
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some(tc) = self.parse_tool_payload(&raw) {
                            delta.tool_calls.push(tc);
                        }
                        self.phase = Qwen35ParsePhase::Content;
                    }
                    "<|im_end|>" | "<|endoftext|>" => {}
                    _ => {}
                }
                continue;
            }
            if final_flush {
                let rest = std::mem::take(&mut self.pending);
                self.emit_text(&rest, delta);
                if self.phase == Qwen35ParsePhase::ToolCall {
                    let raw = std::mem::take(&mut self.tool_buf);
                    if let Some(tc) = self.parse_tool_payload(&raw) {
                        delta.tool_calls.push(tc);
                    }
                    self.phase = Qwen35ParsePhase::Content;
                }
            } else {
                let hold = Self::longest_prefix_tail(&self.pending, MARKERS);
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

impl crate::traits::ChatResponseParser for Qwen35ResponseParser {
    fn push_token_text(&mut self, _token_id: Option<u32>, text: &str) -> StreamingDelta {
        self.push(text)
    }

    fn push(&mut self, chunk: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        self.pending.push_str(chunk);
        self.drain(&mut delta, false);
        delta
    }

    fn finish(&mut self) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        self.drain(&mut delta, true);
        delta
    }
}

