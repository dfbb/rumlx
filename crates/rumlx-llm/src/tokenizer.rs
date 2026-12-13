//! Qwen4 `tiktoken` BPE tokenizer (plus `tokenizer-compat/tokenizer.json` fallback),
//! anti-injection chat template encoder, streaming UTF-8 token decoder, and
//! `<think>...</think>` / `<tool_call>...</tool_call>` response parser.

use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;
use std::sync::OnceLock;

use base64::Engine as _;
use regex::Regex;
use rumlx_core::CoreError;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// ============================================================================
// Qwen4 Vocabulary & Control Token Constants
// ============================================================================

pub const VOCAB_SIZE: usize = 248_320;
pub const NUM_BASE_TOKENS: usize = 248_044;
pub const NUM_RESERVED_SPECIAL_TOKENS: usize = 276;

pub const ENDOFTEXT_ID: u32 = 248_044;
pub const IM_START_ID: u32 = 248_045;
pub const IM_END_ID: u32 = 248_046;
pub const OBJECT_REF_START_ID: u32 = 248_047;
pub const OBJECT_REF_END_ID: u32 = 248_048;
pub const BOX_START_ID: u32 = 248_049;
pub const BOX_END_ID: u32 = 248_050;
pub const QUAD_START_ID: u32 = 248_051;
pub const QUAD_END_ID: u32 = 248_052;
pub const VISION_START_ID: u32 = 248_053;
pub const VISION_END_ID: u32 = 248_054;
pub const VISION_PAD_ID: u32 = 248_055;
pub const IMAGE_PAD_ID: u32 = 248_056;
pub const VIDEO_PAD_ID: u32 = 248_057;
pub const TOOL_CALL_START_ID: u32 = 248_058;
pub const TOOL_CALL_END_ID: u32 = 248_059;
pub const FIM_PREFIX_ID: u32 = 248_060;
pub const FIM_MIDDLE_ID: u32 = 248_061;
pub const FIM_SUFFIX_ID: u32 = 248_062;
pub const FIM_PAD_ID: u32 = 248_063;
pub const REPO_NAME_ID: u32 = 248_064;
pub const FILE_SEP_ID: u32 = 248_065;
pub const TOOL_RESPONSE_START_ID: u32 = 248_066;
pub const TOOL_RESPONSE_END_ID: u32 = 248_067;
pub const THINK_START_ID: u32 = 248_068;
pub const THINK_END_ID: u32 = 248_069;
pub const AUDIO_START_ID: u32 = 248_070;
pub const AUDIO_END_ID: u32 = 248_071;
pub const TTS_PAD_ID: u32 = 248_072;
pub const TTS_TEXT_BOS_ID: u32 = 248_073;
pub const TTS_TEXT_EOD_ID: u32 = 248_074;
pub const TTS_TEXT_BOS_SINGLE_ID: u32 = 248_075;
pub const AUDIO_PAD_ID: u32 = 248_076;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const ENDOFTEXT: &str = "<|endoftext|>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

pub const CANONICAL_SPECIAL_TOKENS: &[(u32, &str)] = &[
    (ENDOFTEXT_ID, "<|endoftext|>"),
    (IM_START_ID, "<|im_start|>"),
    (IM_END_ID, "<|im_end|>"),
    (OBJECT_REF_START_ID, "<|object_ref_start|>"),
    (OBJECT_REF_END_ID, "<|object_ref_end|>"),
    (BOX_START_ID, "<|box_start|>"),
    (BOX_END_ID, "<|box_end|>"),
    (QUAD_START_ID, "<|quad_start|>"),
    (QUAD_END_ID, "<|quad_end|>"),
    (VISION_START_ID, "<|vision_start|>"),
    (VISION_END_ID, "<|vision_end|>"),
    (VISION_PAD_ID, "<|vision_pad|>"),
    (IMAGE_PAD_ID, "<|image_pad|>"),
    (VIDEO_PAD_ID, "<|video_pad|>"),
    (TOOL_CALL_START_ID, "<tool_call>"),
    (TOOL_CALL_END_ID, "</tool_call>"),
    (FIM_PREFIX_ID, "<|fim_prefix|>"),
    (FIM_MIDDLE_ID, "<|fim_middle|>"),
    (FIM_SUFFIX_ID, "<|fim_suffix|>"),
    (FIM_PAD_ID, "<|fim_pad|>"),
    (REPO_NAME_ID, "<|repo_name|>"),
    (FILE_SEP_ID, "<|file_sep|>"),
    (TOOL_RESPONSE_START_ID, "<tool_response>"),
    (TOOL_RESPONSE_END_ID, "</tool_response>"),
    (THINK_START_ID, "<think>"),
    (THINK_END_ID, "</think>"),
    (AUDIO_START_ID, "<|audio_start|>"),
    (AUDIO_END_ID, "<|audio_end|>"),
    (TTS_PAD_ID, "<tts_pad>"),
    (TTS_TEXT_BOS_ID, "<tts_text_bos>"),
    (TTS_TEXT_EOD_ID, "<tts_text_eod>"),
    (TTS_TEXT_BOS_SINGLE_ID, "<tts_text_bos_single>"),
    (AUDIO_PAD_ID, "<|audio_pad|>"),
];

pub fn stop_token_ids() -> Vec<u32> {
    vec![IM_END_ID, ENDOFTEXT_ID]
}

// ============================================================================
// Qwen4 Native Tiktoken BPE & HF Compatibility Tokenizer
// ============================================================================

const QWEN4_BASE_REGEX: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

fn split_qwen4_pieces<'a>(text: &'a str, base_re: &Regex) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    let len = text.len();
    while pos < len {
        let Some(m) = base_re.find_at(text, pos) else {
            let ch = text[pos..].chars().next().unwrap();
            let next = pos + ch.len_utf8();
            pieces.push(&text[pos..next]);
            pos = next;
            continue;
        };
        let mut end = m.end();
        let slice = &text[pos..end];
        if end < len
            && slice
                .chars()
                .all(|c| c.is_whitespace() && c != '\r' && c != '\n')
            && let Some((last_idx, _)) = slice.char_indices().next_back()
            && last_idx > 0
        {
            end = pos + last_idx;
        }
        pieces.push(&text[pos..end]);
        pos = end;
    }
    pieces
}

#[derive(Deserialize)]
struct AddedTokenEntry {
    content: String,
}

#[derive(Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
}

/// Native pure-Rust `tiktoken.model` BPE tokenizer for Qwen4.
#[derive(Debug)]
pub struct TiktokenBpe {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: HashMap<u32, Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    special_decoder: HashMap<u32, String>,
    base_re: Regex,
    special_re: Option<Regex>,
    vocab_size: usize,
}

impl TiktokenBpe {
    pub fn from_files(
        tiktoken_path: &Path,
        tokenizer_config_path: Option<&Path>,
    ) -> Result<Self, CoreError> {
        let raw = std::fs::read_to_string(tiktoken_path)?;
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(NUM_BASE_TOKENS);
        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                CoreError::InvalidConfig(format!("malformed tiktoken line {}", line_no + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                CoreError::InvalidConfig(format!("missing rank on tiktoken line {}", line_no + 1))
            })?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| {
                    CoreError::InvalidConfig(format!(
                        "base64 decode error on tiktoken line {}: {e}",
                        line_no + 1
                    ))
                })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                CoreError::InvalidConfig(format!(
                    "rank parse error on tiktoken line {}: {e}",
                    line_no + 1
                ))
            })?;
            ranks.insert(bytes, rank);
        }

        let mut known_specials: HashMap<u32, String> = CANONICAL_SPECIAL_TOKENS
            .iter()
            .map(|&(id, s)| (id, s.to_string()))
            .collect();
        if let Some(cfg_path) = tokenizer_config_path
            && cfg_path.is_file()
        {
            let cfg_str = std::fs::read_to_string(cfg_path)?;
            let cfg: TokenizerConfigJson = serde_json::from_str(&cfg_str)?;
            for (id_str, entry) in cfg.added_tokens_decoder {
                if let Ok(id) = id_str.parse::<u32>() {
                    known_specials.insert(id, entry.content);
                }
            }
        }

        let first_special = ranks.len() as u32;
        let final_vocab = first_special + NUM_RESERVED_SPECIAL_TOKENS as u32;
        let mut special_tokens = HashMap::with_capacity(NUM_RESERVED_SPECIAL_TOKENS);
        for id in first_special..final_vocab {
            let surface = known_specials
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            special_tokens.insert(surface, id);
        }

        Self::from_parts(ranks, special_tokens)
    }

    pub fn from_parts(
        mergeable_ranks: HashMap<Vec<u8>, u32>,
        special_tokens: HashMap<String, u32>,
    ) -> Result<Self, CoreError> {
        let mut decoder = HashMap::with_capacity(mergeable_ranks.len());
        for (bytes, &rank) in &mergeable_ranks {
            decoder.insert(rank, bytes.clone());
        }
        let mut special_decoder = HashMap::with_capacity(special_tokens.len());
        for (s, &id) in &special_tokens {
            special_decoder.insert(id, s.clone());
        }

        let base_re = Regex::new(QWEN4_BASE_REGEX)
            .map_err(|e| CoreError::Other(format!("failed to compile Qwen4 regex: {e}")))?;

        let special_re = if special_tokens.is_empty() {
            None
        } else {
            let mut keys: Vec<&str> = special_tokens.keys().map(String::as_str).collect();
            keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            let pattern = keys
                .into_iter()
                .map(regex::escape)
                .collect::<Vec<_>>()
                .join("|");
            Some(Regex::new(&pattern).map_err(|e| {
                CoreError::Other(format!("failed to compile special token regex: {e}"))
            })?)
        };

        let max_id = mergeable_ranks
            .values()
            .chain(special_tokens.values())
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        let vocab_size = max_id.max(mergeable_ranks.len() + special_tokens.len());

        Ok(Self {
            encoder: mergeable_ranks,
            decoder,
            special_tokens,
            special_decoder,
            base_re,
            special_re,
            vocab_size,
        })
    }

    /// Builds a compact byte-level BPE tokenizer with canonical Qwen4 special tokens
    /// (for fast unit tests without loading `tiktoken.model`).
    pub fn synthetic(extra_merges: &[&[u8]]) -> Result<Self, CoreError> {
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        for b in 0u8..=255 {
            ranks.insert(vec![b], b as u32);
        }
        let mut next_rank = 256u32;
        for &tok in extra_merges {
            if !ranks.contains_key(tok) {
                ranks.insert(tok.to_vec(), next_rank);
                next_rank += 1;
            }
        }
        let specials: HashMap<String, u32> = CANONICAL_SPECIAL_TOKENS
            .iter()
            .map(|&(id, s)| (s.to_string(), id))
            .collect();
        Self::from_parts(ranks, specials)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), CoreError> {
        if piece.is_empty() {
            return Ok(());
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank);
            return Ok(());
        }
        if piece.len() == 1 {
            return Err(CoreError::Other(format!(
                "byte 0x{:02x} missing from BPE vocabulary",
                piece[0]
            )));
        }

        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let r = self
                .encoder
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if r < min_rank.0 {
                min_rank = (r, i);
            }
            parts.push((i, r));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 3 < parts.len() {
                self.encoder
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1);
            }
            parts[i].1 = get_rank(&parts, i);
            parts.remove(i + 1);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, idx);
                }
            }
        }

        for w in parts.windows(2) {
            let sub = &piece[w[0].0..w[1].0];
            let &rank = self
                .encoder
                .get(sub)
                .ok_or_else(|| CoreError::Other(format!("sub-piece {sub:?} missing from vocab")))?;
            out.push(rank);
        }
        Ok(())
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<(), CoreError> {
        for piece in split_qwen4_pieces(text, &self.base_re) {
            self.bpe_encode_piece(piece.as_bytes(), out)?;
        }
        Ok(())
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, CoreError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        if !allow_special || self.special_re.is_none() {
            self.encode_ordinary(text, &mut ids)?;
            return Ok(ids);
        }

        let special_re = self.special_re.as_ref().unwrap();
        let mut last = 0usize;
        for m in special_re.find_iter(text) {
            if m.start() > last {
                self.encode_ordinary(&text[last..m.start()], &mut ids)?;
            }
            let &sp_id = self.special_tokens.get(m.as_str()).ok_or_else(|| {
                CoreError::Other(format!("matched unknown special token {:?}", m.as_str()))
            })?;
            ids.push(sp_id);
            last = m.end();
        }
        if last < text.len() {
            self.encode_ordinary(&text[last..], &mut ids)?;
        }
        Ok(ids)
    }

    pub fn decode_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>, CoreError> {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if let Some(b) = self.decoder.get(&id) {
                bytes.extend_from_slice(b);
            } else if let Some(s) = self.special_decoder.get(&id) {
                bytes.extend_from_slice(s.as_bytes());
            } else {
                // Unknown token ID in tiny synthetic vocab tests: ignore gracefully
                // if outside canonical range.
                bytes.extend_from_slice(format!("<unk:{id}>").as_bytes());
            }
        }
        Ok(bytes)
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String, CoreError> {
        let bytes = self.decode_bytes(token_ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// HuggingFace `tokenizer-compat/tokenizer.json` fallback tokenizer.
#[derive(Debug)]
pub struct HfCompatTokenizer {
    inner: tokenizers::Tokenizer,
    special_re: Regex,
}

impl HfCompatTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, CoreError> {
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| {
            CoreError::InvalidConfig(format!("failed to load {}: {e}", path.display()))
        })?;
        let mut keys: Vec<&str> = CANONICAL_SPECIAL_TOKENS.iter().map(|&(_, s)| s).collect();
        keys.sort_by_key(|a| std::cmp::Reverse(a.len()));
        let pat = keys
            .into_iter()
            .map(regex::escape)
            .collect::<Vec<_>>()
            .join("|");
        let special_re = Regex::new(&pat)
            .map_err(|e| CoreError::Other(format!("failed to build compat special regex: {e}")))?;
        Ok(Self { inner, special_re })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, CoreError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if allow_special || !self.special_re.is_match(text) {
            let enc = self
                .inner
                .encode(text, false)
                .map_err(|e| CoreError::Other(e.to_string()))?;
            return Ok(enc.get_ids().to_vec());
        }

        let mut ids = Vec::new();
        let mut cursor = 0usize;
        for m in self.special_re.find_iter(text) {
            let split_at = m.start() + 1;
            if split_at > cursor {
                let enc = self
                    .inner
                    .encode(&text[cursor..split_at], false)
                    .map_err(|e| CoreError::Other(e.to_string()))?;
                ids.extend_from_slice(enc.get_ids());
            }
            cursor = split_at;
        }
        if cursor < text.len() {
            let enc = self
                .inner
                .encode(&text[cursor..], false)
                .map_err(|e| CoreError::Other(e.to_string()))?;
            ids.extend_from_slice(enc.get_ids());
        }
        Ok(ids)
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String, CoreError> {
        self.inner
            .decode(token_ids, false)
            .map_err(|e| CoreError::Other(e.to_string()))
    }
}

/// Unified Qwen4 tokenizer supporting native `tiktoken.model` (primary) and
/// `tokenizer-compat/tokenizer.json` (fallback).
#[derive(Debug)]
pub enum Qwen4Tokenizer {
    Tiktoken(Box<TiktokenBpe>),
    HfCompat(Box<HfCompatTokenizer>),
}

impl Qwen4Tokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self, CoreError> {
        let tiktoken_path = model_dir.join("tiktoken.model");
        if tiktoken_path.is_file() {
            let cfg_path = model_dir.join("tokenizer_config.json");
            let cfg_opt = cfg_path.is_file().then_some(cfg_path.as_path());
            return Ok(Self::Tiktoken(Box::new(TiktokenBpe::from_files(
                &tiktoken_path,
                cfg_opt,
            )?)));
        }

        let compat_json = model_dir.join("tokenizer-compat").join("tokenizer.json");
        if compat_json.is_file() {
            return Ok(Self::HfCompat(Box::new(HfCompatTokenizer::from_file(
                &compat_json,
            )?)));
        }

        let root_json = model_dir.join("tokenizer.json");
        if root_json.is_file() {
            return Ok(Self::HfCompat(Box::new(HfCompatTokenizer::from_file(
                &root_json,
            )?)));
        }

        Err(CoreError::NotFound(format!(
            "no tiktoken.model or tokenizer.json found in {}",
            model_dir.display()
        )))
    }

    pub fn synthetic(extra_merges: &[&[u8]]) -> Result<Self, CoreError> {
        Ok(Self::Tiktoken(Box::new(TiktokenBpe::synthetic(
            extra_merges,
        )?)))
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Tiktoken(t) => t.vocab_size(),
            Self::HfCompat(t) => t.vocab_size(),
        }
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, CoreError> {
        match self {
            Self::Tiktoken(t) => t.tokenize_segment(text, allow_special),
            Self::HfCompat(t) => t.tokenize_segment(text, allow_special),
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, CoreError> {
        self.tokenize_segment(text, allow_special)
    }

    pub fn decode_ids(&self, token_ids: &[u32]) -> Result<String, CoreError> {
        match self {
            Self::Tiktoken(t) => t.decode(token_ids),
            Self::HfCompat(t) => t.decode(token_ids),
        }
    }

    pub fn decode_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>, CoreError> {
        match self {
            Self::Tiktoken(t) => t.decode_bytes(token_ids),
            Self::HfCompat(t) => Ok(t.decode(token_ids)?.into_bytes()),
        }
    }
}

/// Incremental UTF-8 safe streaming decoder that buffers incomplete multibyte
/// sequences across BPE tokens so CJK/emoji text streams cleanly without `U+FFFD`.
#[derive(Debug, Default)]
pub struct IncrementalTokenDecoder {
    pending_bytes: Vec<u8>,
}

impl IncrementalTokenDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends bytes for `token_id` and returns any newly completed valid UTF-8 prefix.
    pub fn push_token(&mut self, tokenizer: &Qwen4Tokenizer, token_id: u32) -> String {
        if let Ok(raw) = tokenizer.decode_bytes(&[token_id]) {
            self.pending_bytes.extend_from_slice(&raw);
        }
        self.drain_valid_utf8()
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let s = std::str::from_utf8(&self.pending_bytes[..valid_up_to]).unwrap();
                        out.push_str(s);
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending_bytes.drain(..error_len);
                    } else {
                        // Incomplete trailing multibyte UTF-8 sequence — hold for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flushes any trailing incomplete bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        s
    }
}

// ============================================================================
// Qwen4 Chat Protocol Encoder & Thinking / Tool-Call Response Parser
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    pub fn system_instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.as_str())
    }
}

impl FromStr for ReasoningEffort {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, CoreError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            "off" | "none" => Ok(Self::Off),
            other => Err(CoreError::InvalidConfig(format!(
                "unsupported reasoning_effort '{other}'; expected xhigh | high | low | off"
            ))),
        }
    }
}

pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<ReasoningEffort, CoreError> {
    match (enable_thinking, reasoning_effort) {
        (None, None) => Ok(ReasoningEffort::High),
        (None, Some(e)) => Ok(e),
        (Some(false), None | Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
        (Some(false), Some(e)) => Err(CoreError::InvalidConfig(format!(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
            e.as_str()
        ))),
        (Some(true), None) => Ok(ReasoningEffort::High),
        (Some(true), Some(ReasoningEffort::Off)) => Err(CoreError::InvalidConfig(
            "conflicting thinking settings: enable_thinking=true with reasoning_effort=off".into(),
        )),
        (Some(true), Some(e)) => Ok(e),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatPart {
    Text(String),
    /// Placeholder for one preprocessed image expanding to `num_tokens` `<|image_pad|>` tokens.
    Image { num_tokens: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

impl ToolDefinition {
    pub fn to_openai_json(&self) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(self.name.clone()));
        if let Some(desc) = &self.description {
            func.insert("description".into(), Value::String(desc.clone()));
        }
        if let Some(params) = &self.parameters {
            func.insert("parameters".into(), params.clone());
        }
        let mut root = Map::new();
        root.insert("type".into(), Value::String("function".into()));
        root.insert("function".into(), Value::Object(func));
        Value::Object(root)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub parts: Vec<ChatPart>,
    pub reasoning_content: Option<String>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_call_id: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

/// Anti-injection Qwen4 chat encoder producing exact token IDs.
#[derive(Debug, Default, Clone, Copy)]
pub struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    pub const fn new() -> Self {
        Self
    }

    pub fn encode_segments(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
    ) -> Result<(Vec<EncodeSegment>, ReasoningEffort), CoreError> {
        let effort =
            normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;

        let mut msgs: Vec<ChatMessage> = messages.to_vec();
        for m in &mut msgs {
            if m.role == ChatRole::Developer {
                m.role = ChatRole::System;
            }
        }
        if !options.preserve_thinking
            && let Some(last_user) = msgs.iter().rposition(|m| m.role == ChatRole::User)
        {
            for (i, m) in msgs.iter_mut().enumerate() {
                if i < last_user && m.role == ChatRole::Assistant {
                    m.reasoning_content = None;
                }
            }
        }

        // Prepend Qwen4's reasoning effort system directive.
        msgs.insert(0, ChatMessage::system(effort.system_instruction()));

        let mut segs = Vec::new();
        let thinking_off = effort == ReasoningEffort::Off;

        for (i, m) in msgs.iter().enumerate() {
            match m.role {
                ChatRole::System | ChatRole::Developer => {
                    Self::sp(&mut segs, &format!("{IM_START}system\n"));
                    let has_text = Self::render_parts(&mut segs, &m.parts);
                    if i == 0 && !tools.is_empty() {
                        if has_text {
                            Self::sp(&mut segs, "\n\n");
                        }
                        Self::render_tools(&mut segs, tools);
                    }
                    Self::sp(&mut segs, &format!("{IM_END}\n"));
                }
                ChatRole::User => {
                    Self::sp(&mut segs, &format!("{IM_START}user\n"));
                    Self::render_parts(&mut segs, &m.parts);
                    Self::sp(&mut segs, &format!("{IM_END}\n"));
                }
                ChatRole::Tool => {
                    Self::sp(&mut segs, &format!("{IM_START}tool\n"));
                    Self::render_parts(&mut segs, &m.parts);
                    Self::sp(&mut segs, &format!("\n{IM_END}\n"));
                }
                ChatRole::Assistant => {
                    Self::sp(&mut segs, &format!("{IM_START}assistant\n"));
                    let reasoning = m.reasoning_content.as_deref().unwrap_or("").trim();
                    Self::sp(&mut segs, THINK_OPEN);
                    Self::dt(&mut segs, reasoning);
                    Self::sp(&mut segs, THINK_CLOSE);
                    Self::render_parts(&mut segs, &m.parts);
                    Self::sp(&mut segs, &format!("{IM_END}\n"));
                }
            }
        }

        if options.add_generation_prompt {
            Self::sp(&mut segs, &format!("{IM_START}assistant\n"));
            Self::sp(&mut segs, THINK_OPEN);
            if thinking_off {
                Self::sp(&mut segs, THINK_CLOSE);
            }
        }

        Ok((segs, effort))
    }

    /// Encodes messages + tools directly into exact Qwen4 token IDs (with anti-injection
    /// segment boundaries) and returns `(token_ids, in_thinking_mode)`.
    pub fn render_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: &ChatOptions,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<(Vec<u32>, bool), CoreError> {
        let (segs, effort) = self.encode_segments(messages, tools, options)?;
        let mut ids = Vec::new();
        for seg in segs {
            if !seg.text.is_empty() {
                ids.extend(tokenizer.tokenize_segment(&seg.text, seg.allow_special)?);
            }
        }
        let in_thinking = effort != ReasoningEffort::Off;
        Ok((ids, in_thinking))
    }

    fn sp(segs: &mut Vec<EncodeSegment>, text: &str) {
        if !text.is_empty() {
            segs.push(EncodeSegment {
                text: text.to_string(),
                allow_special: true,
            });
        }
    }

    fn dt(segs: &mut Vec<EncodeSegment>, text: &str) {
        if !text.is_empty() {
            segs.push(EncodeSegment {
                text: text.to_string(),
                allow_special: false,
            });
        }
    }

    fn render_parts(segs: &mut Vec<EncodeSegment>, parts: &[ChatPart]) -> bool {
        let mut non_empty = false;
        for part in parts {
            match part {
                ChatPart::Text(t) => {
                    if !t.is_empty() {
                        non_empty = true;
                        Self::dt(segs, t);
                    }
                }
                ChatPart::Image { num_tokens } => {
                    non_empty = true;
                    Self::sp(segs, VISION_START);
                    if *num_tokens > 0 {
                        let pads = IMAGE_PAD.repeat(*num_tokens);
                        Self::sp(segs, &pads);
                    }
                    Self::sp(segs, VISION_END);
                }
            }
        }
        non_empty
    }

    fn render_tools(segs: &mut Vec<EncodeSegment>, tools: &[ToolDefinition]) {
        Self::sp(
            segs,
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
        );
        for t in tools {
            let line = serde_json::to_string(&t.to_openai_json()).unwrap_or_default();
            Self::dt(segs, &line);
            Self::sp(segs, "\n");
        }
        Self::sp(
            segs,
            "</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>",
        );
    }
}

// ============================================================================
// Streaming & Batch Assistant Response Parser (Reasoning + Content + Tool Calls)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamingDelta {
    pub reasoning_delta: String,
    pub content_delta: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamPhase {
    Thinking,
    Content,
    ToolCalls,
}

fn tool_call_find_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)<tool_call>\s*<function=(?P<name>[^>\n]+)>(?P<body>.*?)</function>\s*</tool_call>")
            .expect("valid tool_call regex")
    })
}

fn param_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)<parameter=(?P<k>[^>\n]+)>\s*(?P<v>.*?)\s*</parameter>")
            .expect("valid parameter regex")
    })
}

fn parse_tool_parameters(body: &str) -> Map<String, Value> {
    let mut map = Map::new();
    for cap in param_regex().captures_iter(body) {
        let Some(k) = cap.name("k").map(|m| m.as_str().trim().to_string()) else {
            continue;
        };
        let raw_v = cap
            .name("v")
            .map(|m| m.as_str().trim())
            .unwrap_or_default();
        let val = serde_json::from_str::<Value>(raw_v)
            .unwrap_or_else(|_| Value::String(raw_v.to_string()));
        map.insert(k, val);
    }
    map
}

fn partial_suffix_len(text: &str, tag: &str) -> usize {
    let max_len = text.len().min(tag.len().saturating_sub(1));
    for size in (1..=max_len).rev() {
        if text.is_char_boundary(text.len() - size) && tag.starts_with(&text[text.len() - size..]) {
            return size;
        }
    }
    0
}

/// Incremental streaming parser that splits Qwen4 output cleanly into
/// `reasoning_content` (`<think>...</think>`), visible `content`, and XML `tool_calls`.
#[derive(Debug)]
pub struct StreamingResponseParser {
    phase: StreamPhase,
    buffer: String,
    emitted_tool_calls: usize,
}

impl StreamingResponseParser {
    pub fn new(in_thinking: bool) -> Self {
        Self {
            phase: if in_thinking {
                StreamPhase::Thinking
            } else {
                StreamPhase::Content
            },
            buffer: String::new(),
            emitted_tool_calls: 0,
        }
    }

    pub fn push(&mut self, chunk: &str) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        if chunk.is_empty() {
            return delta;
        }
        self.buffer.push_str(chunk);

        loop {
            match self.phase {
                StreamPhase::Thinking => {
                    if let Some(close_idx) = self.buffer.find(THINK_CLOSE) {
                        delta.reasoning_delta.push_str(&self.buffer[..close_idx]);
                        let after = close_idx + THINK_CLOSE.len();
                        self.buffer.drain(..after);
                        self.phase = StreamPhase::Content;
                        continue;
                    }
                    let hold = partial_suffix_len(&self.buffer, THINK_CLOSE);
                    let emit_len = self.buffer.len() - hold;
                    if emit_len > 0 {
                        delta.reasoning_delta.push_str(&self.buffer[..emit_len]);
                        self.buffer.drain(..emit_len);
                    }
                    break;
                }
                StreamPhase::Content => {
                    if let Some(open_idx) = self.buffer.find(TOOL_CALL_OPEN) {
                        delta.content_delta.push_str(&self.buffer[..open_idx]);
                        self.buffer.drain(..open_idx);
                        self.phase = StreamPhase::ToolCalls;
                        continue;
                    }
                    let hold = partial_suffix_len(&self.buffer, TOOL_CALL_OPEN);
                    let emit_len = self.buffer.len() - hold;
                    if emit_len > 0 {
                        delta.content_delta.push_str(&self.buffer[..emit_len]);
                        self.buffer.drain(..emit_len);
                    }
                    break;
                }
                StreamPhase::ToolCalls => {
                    let all: Vec<ParsedToolCall> = tool_call_find_regex()
                        .captures_iter(&self.buffer)
                        .filter_map(|cap| {
                            let name = cap.name("name")?.as_str().trim().to_string();
                            if name.is_empty() {
                                return None;
                            }
                            let body = cap
                                .name("body")
                                .map(|m| m.as_str())
                                .unwrap_or("")
                                .replace("\r\n", "\n");
                            Some(ParsedToolCall {
                                name,
                                arguments: parse_tool_parameters(&body),
                            })
                        })
                        .collect();
                    if all.len() > self.emitted_tool_calls {
                        delta
                            .tool_calls
                            .extend(all[self.emitted_tool_calls..].iter().cloned());
                        self.emitted_tool_calls = all.len();
                    }
                    break;
                }
            }
        }
        delta
    }

    pub fn finish(&mut self) -> StreamingDelta {
        let mut delta = StreamingDelta::default();
        match self.phase {
            StreamPhase::Thinking => {
                if !self.buffer.is_empty() {
                    delta.reasoning_delta.push_str(&self.buffer);
                    self.buffer.clear();
                }
            }
            StreamPhase::Content => {
                if !self.buffer.is_empty() {
                    delta.content_delta.push_str(&self.buffer);
                    self.buffer.clear();
                }
            }
            StreamPhase::ToolCalls => {}
        }
        delta
    }
}
