//! Gemma 4 chat adapter and streaming response parser.

#[allow(unused_imports)]
use super::*;

// ============================================================================
// Gemma 4 Chat Adapter & Streaming Response Parser (`omlx/adapter/gemma4.py`)
// ============================================================================

/// Default Gemma 4 EOS (`<eos>`), BOS (`<bos>`), end-of-turn (`<turn|>`) token IDs and channel delimiters.
pub const GEMMA4_DEFAULT_EOS_ID: u32 = 1;
pub const GEMMA4_DEFAULT_BOS_ID: u32 = 2;
pub const GEMMA4_DEFAULT_TURN_END_ID: u32 = 106;
pub const GEMMA4_CHANNEL_OPEN: &str = "<|channel>";
pub const GEMMA4_CHANNEL_CLOSE: &str = "<channel|>";

/// Removes leading `<think>...</think>` or `<|channel>...<channel|>` spans and stray
/// `<|tool_call>` / `<tool_call|>` markers from prior assistant messages, matching
/// `3rd/omlx/omlx/adapter/gemma4.py::{_strip_thinking, _strip_protocol_markers}`.
pub fn strip_gemma4_prior_assistant_markup(text: &str) -> String {
    let mut s = text;
    loop {
        let trimmed = s.trim_start();
        if let Some(after_open) = trimmed.strip_prefix("<think>")
            && let Some(end) = after_open.find("</think>")
        {
            s = &after_open[end + "</think>".len()..];
            continue;
        }
        if let Some(after_open) = trimmed.strip_prefix("<|channel>")
            && let Some(end) = after_open.find("<channel|>")
        {
            s = &after_open[end + "<channel|>".len()..];
            continue;
        }
        s = trimmed;
        break;
    }
    s.replace("<|tool_call>", "").replace("<tool_call|>", "")
}

/// [`crate::traits::ModelChatAdapter`] for `Gemma 4` (`gemma4` / `gemma4_unified`).
///
/// Implements Gemma 4's `<|turn>{role}\n...<turn|>\n` framing, tool-response folding onto the
/// preceding model turn, prior-thought stripping, `<eos>`/`<turn|>` stop IDs, and streaming
/// `<|channel>thought\n...<channel|>` + `<|tool_call>...<tool_call|>` parsing without any
/// Qwen4 token ID dependency or `Thinking` deadlock.
#[derive(Debug, Clone)]
pub struct Gemma4ChatAdapter {
    family: String,
    stop_ids: Vec<u32>,
    image_pad_id: Option<u32>,
}

impl Default for Gemma4ChatAdapter {
    fn default() -> Self {
        Self::new(vec![GEMMA4_DEFAULT_EOS_ID, GEMMA4_DEFAULT_TURN_END_ID], None)
    }
}

impl Gemma4ChatAdapter {
    pub fn new(stop_ids: Vec<u32>, image_pad_id: Option<u32>) -> Self {
        Self::with_family("gemma4", stop_ids, image_pad_id)
    }

    pub fn with_family(
        family: impl Into<String>,
        stop_ids: Vec<u32>,
        image_pad_id: Option<u32>,
    ) -> Self {
        let stop_ids = if stop_ids.is_empty() {
            vec![GEMMA4_DEFAULT_EOS_ID, GEMMA4_DEFAULT_TURN_END_ID]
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
}

impl crate::traits::ModelChatAdapter for Gemma4ChatAdapter {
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
        let bos_id = tokenizer
            .token_to_id("<bos>")
            .unwrap_or(GEMMA4_DEFAULT_BOS_ID);
        let mut out: Vec<u32> = vec![bos_id];

        // Consolidate leading system/developer messages and optional tool declarations.
        let mut system_parts: Vec<String> = Vec::new();
        for m in messages {
            if matches!(m.role, ChatRole::System | ChatRole::Developer) {
                for p in &m.parts {
                    if let ChatPart::Text(t) = p
                        && !t.is_empty()
                    {
                        system_parts.push(t.clone());
                    }
                }
            }
        }
        if !tools.is_empty() {
            let mut decl = String::new();
            for t in tools {
                let params = t
                    .parameters
                    .as_ref()
                    .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".into()))
                    .unwrap_or_else(|| "{}".into());
                decl.push_str(&format!(
                    "<|tool_declaration>declaration:{}{{description:\"{}\",parameters:{}}}<tool_declaration|>",
                    t.name,
                    t.description.as_deref().unwrap_or(""),
                    params
                ));
            }
            system_parts.push(decl);
        }
        if !system_parts.is_empty() {
            Self::push_tag(&mut out, "<|turn>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment("system\n", false)?);
            let body = system_parts.join("\n\n");
            out.extend(tokenizer.tokenize_segment(&body, false)?);
            Self::push_tag(&mut out, "<turn|>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment("\n", false)?);
        }

        // Emit user / model turns, folding consecutive `role=tool` messages onto the preceding
        // assistant turn's `<|tool_response>...<tool_response|>` block (exact `extract_gemma4_messages`).
        let mut i = 0usize;
        while i < messages.len() {
            let msg = &messages[i];
            if matches!(msg.role, ChatRole::System | ChatRole::Developer) {
                i += 1;
                continue;
            }
            match msg.role {
                ChatRole::User => {
                    Self::push_tag(&mut out, "<|turn>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("user\n", false)?);
                    for p in &msg.parts {
                        match p {
                            ChatPart::Text(t) => {
                                out.extend(tokenizer.tokenize_segment(t, false)?);
                            }
                            ChatPart::Image { num_tokens } => {
                                if let Some(pad_id) = self.image_pad_id {
                                    out.extend(std::iter::repeat_n(pad_id, *num_tokens));
                                } else {
                                    for _ in 0..*num_tokens {
                                        Self::push_tag(&mut out, "<|image|>", tokenizer)?;
                                    }
                                }
                            }
                        }
                    }
                    Self::push_tag(&mut out, "<turn|>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("\n", false)?);
                    i += 1;
                }
                ChatRole::Assistant => {
                    Self::push_tag(&mut out, "<|turn>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("model\n", false)?);
                    let mut raw_text = String::new();
                    for p in &msg.parts {
                        if let ChatPart::Text(t) = p {
                            raw_text.push_str(t);
                        }
                    }
                    let cleaned = strip_gemma4_prior_assistant_markup(&raw_text);
                    if !cleaned.is_empty() {
                        out.extend(tokenizer.tokenize_segment(&cleaned, false)?);
                    }
                    let mut id_to_name: HashMap<String, String> = HashMap::new();
                    for tc in &msg.tool_calls {
                        if let Some(ref cid) = tc.id {
                            id_to_name.insert(cid.clone(), tc.name.clone());
                        }
                        Self::push_tag(&mut out, "<|tool_call>", tokenizer)?;
                        let args_str = match &tc.arguments {
                            Value::String(s) => s.clone(),
                            other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                        };
                        let call_str = format!("call:{}{}", tc.name, args_str);
                        out.extend(tokenizer.tokenize_segment(&call_str, false)?);
                        Self::push_tag(&mut out, "<tool_call|>", tokenizer)?;
                    }
                    i += 1;
                    // Fold immediately following `role=tool` messages onto this model turn.
                    while i < messages.len() && messages[i].role == ChatRole::Tool {
                        let tr = &messages[i];
                        let fn_name = tr
                            .name
                            .clone()
                            .or_else(|| {
                                tr.tool_call_id
                                    .as_ref()
                                    .and_then(|cid| id_to_name.get(cid).cloned())
                            })
                            .or_else(|| tr.tool_call_id.clone())
                            .unwrap_or_else(|| "unknown".to_string());
                        let mut tr_text = String::new();
                        for p in &tr.parts {
                            if let ChatPart::Text(t) = p {
                                tr_text.push_str(t);
                            }
                        }
                        Self::push_tag(&mut out, "<|tool_response>", tokenizer)?;
                        let resp_str = format!("response:{fn_name}{{{tr_text}}}");
                        out.extend(tokenizer.tokenize_segment(&resp_str, false)?);
                        Self::push_tag(&mut out, "<tool_response|>", tokenizer)?;
                        i += 1;
                    }
                    Self::push_tag(&mut out, "<turn|>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("\n", false)?);
                }
                ChatRole::Tool => {
                    // Orphaned tool result without preceding assistant turn.
                    Self::push_tag(&mut out, "<|turn>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("model\n", false)?);
                    let fn_name = msg
                        .name
                        .clone()
                        .or_else(|| msg.tool_call_id.clone())
                        .unwrap_or_else(|| "unknown".to_string());
                    let mut tr_text = String::new();
                    for p in &msg.parts {
                        if let ChatPart::Text(t) = p {
                            tr_text.push_str(t);
                        }
                    }
                    Self::push_tag(&mut out, "<|tool_response>", tokenizer)?;
                    let resp_str = format!("response:{fn_name}{{{tr_text}}}");
                    out.extend(tokenizer.tokenize_segment(&resp_str, false)?);
                    Self::push_tag(&mut out, "<tool_response|>", tokenizer)?;
                    Self::push_tag(&mut out, "<turn|>", tokenizer)?;
                    out.extend(tokenizer.tokenize_segment("\n", false)?);
                    i += 1;
                }
                ChatRole::System | ChatRole::Developer => {
                    i += 1;
                }
            }
        }

        let mut starts_in_thinking = false;
        if options.add_generation_prompt {
            Self::push_tag(&mut out, "<|turn>", tokenizer)?;
            out.extend(tokenizer.tokenize_segment("model\n", false)?);
            if options.enable_thinking == Some(true) {
                Self::push_tag(&mut out, GEMMA4_CHANNEL_OPEN, tokenizer)?;
                out.extend(tokenizer.tokenize_segment("thought\n", false)?);
                starts_in_thinking = true;
            } else {
                // Non-thinking mode requires an explicit empty `<|channel>thought\n<channel|>`
                // suppression block so Gemma 4 emits answer content directly.
                Self::push_tag(&mut out, GEMMA4_CHANNEL_OPEN, tokenizer)?;
                out.extend(tokenizer.tokenize_segment("thought\n", false)?);
                Self::push_tag(&mut out, GEMMA4_CHANNEL_CLOSE, tokenizer)?;
            }
        }

        Ok((out, starts_in_thinking))
    }

    fn build_response_parser(
        &self,
        in_thinking: bool,
        tools: Vec<ToolDefinition>,
    ) -> Box<dyn crate::traits::ChatResponseParser> {
        Box::new(Gemma4ResponseParser::new(in_thinking, tools))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gemma4ParsePhase {
    Content,
    Thought,
    ToolCall,
}

/// Streaming response parser for Gemma 4 aligned with `Gemma4OutputParserSession`
/// (`3rd/omlx/omlx/adapter/gemma4.py:304-509`).
#[derive(Debug, Clone)]
pub struct Gemma4ResponseParser {
    phase: Gemma4ParsePhase,
    pending: String,
    tool_buf: String,
    tools: Vec<ToolDefinition>,
    call_counter: usize,
}

impl Gemma4ResponseParser {
    pub fn new(in_thinking: bool, tools: Vec<ToolDefinition>) -> Self {
        Self {
            phase: if in_thinking {
                Gemma4ParsePhase::Thought
            } else {
                Gemma4ParsePhase::Content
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

    fn parse_gemma4_tool_call(&mut self, raw: &str) -> Option<ParsedToolCall> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        let _ = &self.tools;
        // Format 1: JSON `{"name": "...", "arguments": {...}}`
        if let Ok(val) = serde_json::from_str::<Value>(s)
            && let Some(name) = val.get("name").and_then(Value::as_str)
        {
            let args_map = match val.get("arguments") {
                Some(Value::Object(m)) => m.clone(),
                Some(Value::String(st)) => serde_json::from_str::<Map<String, Value>>(st)
                    .unwrap_or_default(),
                _ => Map::new(),
            };
            self.call_counter += 1;
            return Some(ParsedToolCall {
                name: name.to_string(),
                arguments: args_map,
            });
        }
        // Format 2: Gemma 4 native `call:fn_name{...}`
        let body = s.strip_prefix("call:").unwrap_or(s);
        if let Some(brace) = body.find('{') {
            let name = body[..brace].trim();
            let args_raw = body[brace..].trim();
            if !name.is_empty() {
                let args_map = serde_json::from_str::<Map<String, Value>>(args_raw)
                    .unwrap_or_default();
                self.call_counter += 1;
                return Some(ParsedToolCall {
                    name: name.to_string(),
                    arguments: args_map,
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
            Gemma4ParsePhase::Content => delta.content_delta.push_str(text),
            Gemma4ParsePhase::Thought => delta.reasoning_delta.push_str(text),
            Gemma4ParsePhase::ToolCall => self.tool_buf.push_str(text),
        }
    }

    fn drain(&mut self, delta: &mut StreamingDelta, final_flush: bool) {
        const OPEN_CANON: &str = "<|channel>thought\n";
        const OPEN_BARE: &str = "<|channel>";
        const CLOSE_CHAN: &str = "<channel|>";
        const TURN_END: &str = "<turn|>";
        const TC_OPEN: &str = "<|tool_call>";
        const TC_CLOSE_A: &str = "<tool_call|>";
        const TC_CLOSE_B: &str = "</tool_call|>";
        const TR_OPEN: &str = "<|tool_response>";
        const TR_CLOSE: &str = "<tool_response|>";
        const MARKERS: &[&str] = &[
            OPEN_CANON,
            OPEN_BARE,
            CLOSE_CHAN,
            TURN_END,
            TC_OPEN,
            TC_CLOSE_A,
            TC_CLOSE_B,
            TR_OPEN,
            TR_CLOSE,
        ];

        loop {
            let mut best: Option<(usize, &str)> = None;
            for &m in MARKERS {
                if let Some(idx) = self.pending.find(m)
                    && best.is_none_or(|(bidx, bm)| idx < bidx || (idx == bidx && m.len() > bm.len()))
                {
                    best = Some((idx, m));
                }
            }

            if let Some((idx, marker)) = best {
                // Defer bare `<|channel>` at stream end if it could still extend to `<|channel>thought\n`.
                if !final_flush && marker == OPEN_BARE {
                    let suffix = &self.pending[idx..];
                    if suffix.len() < OPEN_CANON.len() && OPEN_CANON.starts_with(suffix) {
                        if idx > 0 {
                            let before = self.pending[..idx].to_string();
                            self.emit_text(&before, delta);
                            self.pending.drain(..idx);
                        }
                        break;
                    }
                }

                if idx > 0 {
                    let before = self.pending[..idx].to_string();
                    self.emit_text(&before, delta);
                }
                let mut advance = idx + marker.len();
                if marker == OPEN_BARE {
                    let after = &self.pending[advance..];
                    if after.starts_with("thought\n") {
                        advance += "thought\n".len();
                    } else if after.starts_with("thought") {
                        advance += "thought".len();
                    }
                }
                self.pending.drain(..advance);

                match marker {
                    OPEN_CANON | OPEN_BARE => {
                        self.phase = Gemma4ParsePhase::Thought;
                    }
                    CLOSE_CHAN => {
                        if self.phase == Gemma4ParsePhase::Thought {
                            self.phase = Gemma4ParsePhase::Content;
                        }
                    }
                    TC_OPEN => {
                        self.tool_buf.clear();
                        self.phase = Gemma4ParsePhase::ToolCall;
                    }
                    TC_CLOSE_A | TC_CLOSE_B => {
                        if self.phase == Gemma4ParsePhase::ToolCall {
                            let raw = std::mem::take(&mut self.tool_buf);
                            if let Some(tc) = self.parse_gemma4_tool_call(&raw) {
                                delta.tool_calls.push(tc);
                            }
                            self.phase = Gemma4ParsePhase::Content;
                        }
                    }
                    TURN_END | TR_OPEN | TR_CLOSE => {
                        // Silent drop of protocol boundary markers.
                    }
                    _ => {}
                }
                continue;
            }

            if final_flush {
                let rest = std::mem::take(&mut self.pending);
                self.emit_text(&rest, delta);
                if self.phase == Gemma4ParsePhase::ToolCall {
                    let raw = std::mem::take(&mut self.tool_buf);
                    if let Some(tc) = self.parse_gemma4_tool_call(&raw) {
                        delta.tool_calls.push(tc);
                    }
                    self.phase = Gemma4ParsePhase::Content;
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

impl crate::traits::ChatResponseParser for Gemma4ResponseParser {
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

