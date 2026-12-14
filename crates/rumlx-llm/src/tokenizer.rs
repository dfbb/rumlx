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
    fn build_special_re(inner: &tokenizers::Tokenizer) -> Result<Regex, CoreError> {
        let mut key_set: std::collections::BTreeSet<String> = CANONICAL_SPECIAL_TOKENS
            .iter()
            .map(|&(_, s)| s.to_string())
            .collect();
        for tok in inner.get_added_tokens_decoder().values() {
            if tok.special && !tok.content.is_empty() {
                key_set.insert(tok.content.clone());
            }
        }
        let mut keys: Vec<String> = key_set.into_iter().collect();
        keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let pat = keys
            .iter()
            .map(|s| regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");
        Regex::new(&pat)
            .map_err(|e| CoreError::Other(format!("failed to build compat special regex: {e}")))
    }

    pub fn from_file(path: &Path) -> Result<Self, CoreError> {
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| {
            CoreError::InvalidConfig(format!("failed to load {}: {e}", path.display()))
        })?;
        Self::from_tokenizer(inner)
    }

    /// Constructs an [`HfCompatTokenizer`] directly from an in-memory `tokenizers::Tokenizer`
    /// (e.g. built from GGUF `tokenizer.ggml.*` metadata via `GgufArchive::build_tokenizer`).
    pub fn from_tokenizer(inner: tokenizers::Tokenizer) -> Result<Self, CoreError> {
        let special_re = Self::build_special_re(&inner)?;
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

    pub fn is_special_token(&self, token_id: u32) -> bool {
        self.inner
            .get_added_tokens_decoder()
            .get(&token_id)
            .is_some_and(|tok| tok.special)
    }

    pub fn id_to_token(&self, token_id: u32) -> Option<String> {
        self.inner.id_to_token(token_id)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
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

        // Native GGUF bundle (single file or directory): construct in-memory tokenizer from KV.
        if let Ok(archive) = rumlx_mlx::GgufArchive::open(model_dir) {
            let tok = archive
                .build_tokenizer()
                .map_err(|e| CoreError::Other(format!("GGUF tokenizer build failed: {e}")))?;
            return Self::from_in_memory(tok);
        }

        Err(CoreError::NotFound(format!(
            "no tiktoken.model, tokenizer.json, or GGUF tokenizer found in {}",
            model_dir.display()
        )))
    }

    /// Constructs a [`Qwen4Tokenizer`] directly from an in-memory `tokenizers::Tokenizer`
    /// (used by GGUF models whose vocabulary lives in `tokenizer.ggml.*` headers).
    pub fn from_in_memory(tokenizer: tokenizers::Tokenizer) -> Result<Self, CoreError> {
        Ok(Self::HfCompat(Box::new(HfCompatTokenizer::from_tokenizer(
            tokenizer,
        )?)))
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

    /// Looks up the raw token surface string for `token_id` (equivalent to HF
    /// `backend_tokenizer.id_to_token(token_id)`), used by DeepSeek-V4.1 Engram
    /// compressed vocabulary construction when decoding yields `U+FFFD`.
    pub fn id_to_token(&self, token_id: u32) -> Option<String> {
        match self {
            Self::Tiktoken(t) => {
                if let Some(sp) = t.special_decoder.get(&token_id) {
                    Some(sp.clone())
                } else {
                    t.decoder.get(&token_id).map(|bytes| {
                        String::from_utf8(bytes.clone())
                            .unwrap_or_else(|_| format!("<0x{}>", hex::encode(bytes)))
                    })
                }
            }
            Self::HfCompat(t) => t.id_to_token(token_id),
        }
    }

    /// Resolves an exact vocabulary token surface string to its token ID when present.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Tiktoken(t) => t
                .special_tokens
                .get(token)
                .copied()
                .or_else(|| t.encoder.get(token.as_bytes()).copied()),
            Self::HfCompat(t) => t.token_to_id(token),
        }
    }
}

/// Incremental UTF-8 safe streaming decoder that buffers incomplete multibyte
/// sequences across BPE tokens so CJK/emoji text streams cleanly without `U+FFFD`.
///
/// - For [`Qwen4Tokenizer::Tiktoken`], accumulates raw decoded bytes and drains valid UTF-8.
/// - For [`Qwen4Tokenizer::HfCompat`] (including GGUF in-memory `tokenizers::Tokenizer`),
///   accumulates a cumulative token window and diffs the decoded UTF-8 prefix while holding
///   back trailing incomplete `U+FFFD` bytes until subsequent tokens complete the codepoint.
#[derive(Debug, Default)]
pub struct IncrementalTokenDecoder {
    pending_bytes: Vec<u8>,
    hf_tokens: Vec<u32>,
    hf_emitted_len: usize,
    hf_pending_tail: String,
}

impl IncrementalTokenDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `token_id` and returns any newly completed valid UTF-8 delta.
    pub fn push_token(&mut self, tokenizer: &Qwen4Tokenizer, token_id: u32) -> String {
        match tokenizer {
            Qwen4Tokenizer::Tiktoken(t) => {
                if let Ok(raw) = t.decode_bytes(&[token_id]) {
                    self.pending_bytes.extend_from_slice(&raw);
                }
                self.drain_valid_utf8()
            }
            Qwen4Tokenizer::HfCompat(t) => {
                self.hf_tokens.push(token_id);
                let Ok(decoded) = t.decode(&self.hf_tokens) else {
                    return String::new();
                };
                let clean = decoded.trim_end_matches('\u{FFFD}');
                let delta = if self.hf_emitted_len <= clean.len()
                    && clean.is_char_boundary(self.hf_emitted_len)
                {
                    let d = clean[self.hf_emitted_len..].to_string();
                    self.hf_emitted_len = clean.len();
                    d
                } else {
                    // Defensive reset if tokenizer normalized prefix length unexpectedly.
                    self.hf_emitted_len = clean.len();
                    clean.to_string()
                };

                if clean.len() == decoded.len() {
                    // Clean UTF-8 boundary reached: flush pending tail, and compact the window
                    // while retaining a non-special anchor prefix token so stateful decoders
                    // (e.g. Metaspace(prepend_scheme="first") / SentencePiece Strip) never reset
                    // back to index 0 and strip inter-word leading spaces.
                    self.hf_pending_tail.clear();
                    if self.hf_tokens.len() > 1
                        && let Some((anchor_tokens, anchor_len)) =
                            Self::select_hf_anchor(t, &self.hf_tokens)
                    {
                        self.hf_tokens = anchor_tokens;
                        self.hf_emitted_len = anchor_len;
                    }
                } else {
                    // Incomplete trailing multibyte UTF-8 sequence — hold back for next token.
                    self.hf_pending_tail = decoded[clean.len()..].to_string();
                }
                delta
            }
        }
    }

    /// Selects a compact non-special anchor token slice from the emitted `hf_tokens`
    /// whose standalone decode is non-empty and free of `U+FFFD`, returning
    /// `(anchor_tokens, anchor_decoded_byte_len)` as the baseline for subsequent diffs.
    fn select_hf_anchor(t: &HfCompatTokenizer, tokens: &[u32]) -> Option<(Vec<u32>, usize)> {
        // Prefer the latest single non-special token that decodes cleanly on its own.
        for &tok in tokens.iter().rev() {
            if t.is_special_token(tok) {
                continue;
            }
            if let Ok(s) = t.decode(&[tok])
                && !s.is_empty()
                && !s.contains('\u{FFFD}')
            {
                return Some((vec![tok], s.len()));
            }
        }
        // Fallback for byte-fallback-only runs (e.g. multi-token CJK): retain the shortest
        // clean non-special trailing slice (2..=4 tokens) once the window grows.
        if tokens.len() > 4 {
            let max_span = tokens.len().min(4);
            for span in 2..=max_span {
                let tail = &tokens[tokens.len() - span..];
                if tail.iter().any(|&tok| t.is_special_token(tok)) {
                    continue;
                }
                if let Ok(s) = t.decode(tail)
                    && !s.is_empty()
                    && !s.contains('\u{FFFD}')
                {
                    return Some((tail.to_vec(), s.len()));
                }
            }
        }
        None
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
        let mut out = String::new();
        if !self.pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
        if !self.hf_pending_tail.is_empty() {
            out.push_str(&self.hf_pending_tail);
            self.hf_pending_tail.clear();
        }
        self.hf_tokens.clear();
        self.hf_emitted_len = 0;
        out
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    /// Tool arguments (JSON object, JSON string encoding an object, or array of objects).
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub parts: Vec<ChatPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant_with_tool_calls(
        text: impl Into<String>,
        tool_calls: Vec<ChatToolCall>,
    ) -> Self {
        let s = text.into();
        let parts = if s.is_empty() {
            Vec::new()
        } else {
            vec![ChatPart::Text(s)]
        };
        Self {
            role: ChatRole::Assistant,
            parts,
            reasoning_content: None,
            tool_calls,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool(tool_call_id: Option<String>, text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            parts: vec![ChatPart::Text(text.into())],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id,
            name: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
    pub reorder_tool_results: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            reorder_tool_results: true,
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
        if options.reorder_tool_results {
            msgs = Self::reorder_tool_results(msgs);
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
                    for tc in &m.tool_calls {
                        Self::render_tool_call(&mut segs, tc);
                    }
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

    /// Reorders consecutive `ChatRole::Tool` results to match the preceding assistant's
    /// `tool_calls[].id` declaration order (P1-13, mirroring `encoding_qwen4`).
    fn reorder_tool_results(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(messages.len());
        let mut id_index: HashMap<String, (usize, String)> = HashMap::new();
        let mut i = 0usize;
        let n = messages.len();

        while i < n {
            match messages[i].role {
                ChatRole::Assistant => {
                    id_index.clear();
                    for (pos, tc) in messages[i].tool_calls.iter().enumerate() {
                        if let Some(cid) = &tc.id {
                            id_index
                                .entry(cid.clone())
                                .or_insert_with(|| (pos + 1, tc.name.clone()));
                        }
                    }
                    out.push(messages[i].clone());
                    i += 1;
                }
                ChatRole::Tool => {
                    let mut run: Vec<(Option<usize>, usize, ChatMessage, Option<String>)> =
                        Vec::new();
                    let mut unresolved = false;
                    let mut off = 0usize;
                    while i < n && messages[i].role == ChatRole::Tool {
                        let tm = messages[i].clone();
                        let matched = tm
                            .tool_call_id
                            .as_ref()
                            .and_then(|cid| id_index.get(cid));
                        match matched {
                            Some((pos, name)) => {
                                run.push((Some(*pos), off, tm, Some(name.clone())));
                            }
                            None => {
                                unresolved = true;
                                run.push((None, off, tm, None));
                            }
                        }
                        off += 1;
                        i += 1;
                    }
                    if unresolved {
                        for (_, _, tm, _) in run {
                            out.push(tm);
                        }
                    } else {
                        run.sort_by_key(|t| (t.0.unwrap(), t.1));
                        for (_, _, mut tm, name) in run {
                            if let Some(resolved_name) = name
                                && tm.name.is_some()
                            {
                                tm.name = Some(resolved_name);
                            }
                            out.push(tm);
                        }
                    }
                }
                _ => {
                    out.push(messages[i].clone());
                    i += 1;
                }
            }
        }
        out
    }

    fn normalize_tool_call_arguments(args: &Value) -> Vec<(String, Value)> {
        match args {
            Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            Value::Array(items) => {
                let mut pairs = Vec::new();
                for item in items {
                    if let Value::Object(map) = item {
                        for (k, v) in map {
                            pairs.push((k.clone(), v.clone()));
                        }
                    }
                }
                pairs
            }
            Value::String(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Vec::new();
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(Value::Object(map)) => map.into_iter().collect(),
                    Ok(Value::Array(items)) => {
                        let mut pairs = Vec::new();
                        for item in items {
                            if let Value::Object(map) = item {
                                pairs.extend(map);
                            }
                        }
                        pairs
                    }
                    _ => Vec::new(),
                }
            }
            _ => Vec::new(),
        }
    }

    fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &ChatToolCall) {
        let pairs = Self::normalize_tool_call_arguments(&tc.arguments);
        // Keep the entire XML function/parameter body in ONE `allow_special = false` data
        // segment for anti-injection protection and exact continuous BPE merges.
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(&tc.name);
        body.push_str(">\n");
        for (k, v) in pairs {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            match v {
                Value::String(s) => body.push_str(&s),
                other => body.push_str(&serde_json::to_string(&other).unwrap_or_default()),
            }
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");

        Self::sp(segs, &format!("{TOOL_CALL_OPEN}\n"));
        Self::dt(segs, &body);
        Self::sp(segs, TOOL_CALL_CLOSE);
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

fn lookup_param_schema_type<'a>(
    tools: &'a [ToolDefinition],
    func_name: &str,
    param_name: &str,
) -> Option<&'a str> {
    let tool = tools.iter().find(|t| t.name == func_name)?;
    let params = tool.parameters.as_ref()?.as_object()?;
    let props = params.get("properties")?.as_object()?;
    let prop = props.get(param_name)?.as_object()?;
    prop.get("type")?.as_str()
}

fn decode_param_value(raw_v: &str, expected_type: Option<&str>) -> Value {
    // Schema-guided typing (P1-13): never coerce `"123"` or `"true"` when the JSON schema
    // explicitly declares `"type": "string"`.
    if matches!(expected_type, Some("string")) {
        return Value::String(raw_v.to_string());
    }
    serde_json::from_str::<Value>(raw_v).unwrap_or_else(|_| Value::String(raw_v.to_string()))
}

fn parse_tool_parameters(
    body: &str,
    func_name: &str,
    tools: &[ToolDefinition],
) -> Map<String, Value> {
    let mut map = Map::new();
    for cap in param_regex().captures_iter(body) {
        let Some(k) = cap.name("k").map(|m| m.as_str().trim().to_string()) else {
            continue;
        };
        let raw_v = cap
            .name("v")
            .map(|m| m.as_str().trim())
            .unwrap_or_default();
        let expected_type = lookup_param_schema_type(tools, func_name, &k);
        let val = decode_param_value(raw_v, expected_type);
        map.insert(k, val);
    }
    map
}

/// Parses one closed `<tool_call>...</tool_call>` block (supporting both Qwen4 XML
/// `<function=...><parameter=...>` and Hermes JSON `{"name":..., "arguments":...}` fallback).
fn parse_single_tool_call_block(
    block: &str,
    tools: &[ToolDefinition],
) -> Option<ParsedToolCall> {
    // 1. Primary Qwen4 XML format
    if let Some(cap) = tool_call_find_regex().captures(block) {
        let name = cap.name("name")?.as_str().trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body = cap
            .name("body")
            .map(|m| m.as_str())
            .unwrap_or("")
            .replace("\r\n", "\n");
        return Some(ParsedToolCall {
            arguments: parse_tool_parameters(&body, &name, tools),
            name,
        });
    }

    // 2. Hermes JSON fallback inside `<tool_call>...</tool_call>`
    let inner = block
        .trim()
        .strip_prefix(TOOL_CALL_OPEN)
        .unwrap_or(block)
        .trim()
        .strip_suffix(TOOL_CALL_CLOSE)
        .unwrap_or(block)
        .trim();
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(inner) {
        let name = obj.get("name")?.as_str()?.trim().to_string();
        if name.is_empty() {
            return None;
        }
        let arguments = match obj.get("arguments") {
            Some(Value::Object(m)) => m.clone(),
            Some(Value::String(s)) => match serde_json::from_str::<Value>(s.trim()) {
                Ok(Value::Object(m)) => m,
                _ => Map::new(),
            },
            _ => Map::new(),
        };
        return Some(ParsedToolCall { name, arguments });
    }
    None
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
/// `reasoning_content` (`<think>...</think>`), visible `content`, and XML/JSON `tool_calls`.
///
/// Key P1-13 properties:
/// - **O(1) amortized `ToolCalls` drain**: scans only for `</tool_call>`, parses the closed
///   block once, drains `..close_end`, and returns to `StreamPhase::Content` (zero O(N²)
///   full-buffer regex rescan and no permanent trap in `ToolCalls`).
/// - **Schema-guided typing**: preserves string parameters when declared `"type": "string"`.
/// - **Control-token-ID gating**: [`Self::push_token_text`] triggers phase transitions ONLY
///   on true Qwen4 control token IDs (`THINK_END_ID`, `TOOL_CALL_START_ID`, `TOOL_CALL_END_ID`),
///   preventing literal tag strings in code from falsely switching phases.
#[derive(Debug)]
pub struct StreamingResponseParser {
    phase: StreamPhase,
    buffer: String,
    tools: Vec<ToolDefinition>,
}

impl StreamingResponseParser {
    pub fn new(in_thinking: bool) -> Self {
        Self::with_tools(in_thinking, Vec::new())
    }

    pub fn with_tools(in_thinking: bool, tools: Vec<ToolDefinition>) -> Self {
        Self {
            phase: if in_thinking {
                StreamPhase::Thinking
            } else {
                StreamPhase::Content
            },
            buffer: String::new(),
            tools,
        }
    }

    /// Control-token-aware incremental step: when `token_id` is `Some(id)`, uses exact Qwen4
    /// special token IDs (`THINK_END_ID`, `TOOL_CALL_START_ID`, `TOOL_CALL_END_ID`) so
    /// literal tags inside code blocks never mis-trigger transitions.
    pub fn push_token_text(&mut self, token_id: Option<u32>, text: &str) -> StreamingDelta {
        let Some(id) = token_id else {
            return self.push(text);
        };
        let mut delta = StreamingDelta::default();
        match self.phase {
            StreamPhase::Thinking => {
                if id == THINK_END_ID {
                    if !self.buffer.is_empty() {
                        delta.reasoning_delta.push_str(&self.buffer);
                        self.buffer.clear();
                    }
                    self.phase = StreamPhase::Content;
                } else if !text.is_empty() {
                    if !self.buffer.is_empty() {
                        delta.reasoning_delta.push_str(&self.buffer);
                        self.buffer.clear();
                    }
                    delta.reasoning_delta.push_str(text);
                }
            }
            StreamPhase::Content => {
                if id == TOOL_CALL_START_ID {
                    if !self.buffer.is_empty() {
                        delta.content_delta.push_str(&self.buffer);
                        self.buffer.clear();
                    }
                    self.buffer.push_str(TOOL_CALL_OPEN);
                    self.phase = StreamPhase::ToolCalls;
                } else if !text.is_empty() {
                    if !self.buffer.is_empty() {
                        delta.content_delta.push_str(&self.buffer);
                        self.buffer.clear();
                    }
                    delta.content_delta.push_str(text);
                }
            }
            StreamPhase::ToolCalls => {
                if id == TOOL_CALL_END_ID {
                    self.buffer.push_str(TOOL_CALL_CLOSE);
                    let block = std::mem::take(&mut self.buffer);
                    if let Some(tc) = parse_single_tool_call_block(&block, &self.tools) {
                        delta.tool_calls.push(tc);
                    } else {
                        delta.content_delta.push_str(&block);
                    }
                    self.phase = StreamPhase::Content;
                } else if !text.is_empty() {
                    self.buffer.push_str(text);
                }
            }
        }
        delta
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
                    if let Some(close_idx) = self.buffer.find(TOOL_CALL_CLOSE) {
                        let block_end = close_idx + TOOL_CALL_CLOSE.len();
                        let block = self.buffer[..block_end].to_string();
                        self.buffer.drain(..block_end);
                        if let Some(tc) = parse_single_tool_call_block(&block, &self.tools) {
                            delta.tool_calls.push(tc);
                        } else {
                            delta.content_delta.push_str(&block);
                        }
                        self.phase = StreamPhase::Content;
                        continue;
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
            StreamPhase::ToolCalls => {
                if !self.buffer.is_empty() {
                    // Best-effort parse if model forgot closing `</tool_call>` after `</function>`.
                    let candidate = format!("{}{TOOL_CALL_CLOSE}", self.buffer);
                    if let Some(tc) = parse_single_tool_call_block(&candidate, &self.tools) {
                        delta.tool_calls.push(tc);
                    } else {
                        delta.content_delta.push_str(&self.buffer);
                    }
                    self.buffer.clear();
                }
            }
        }
        delta
    }
}

impl crate::traits::ChatResponseParser for StreamingResponseParser {
    fn push_token_text(&mut self, token_id: Option<u32>, text: &str) -> StreamingDelta {
        StreamingResponseParser::push_token_text(self, token_id, text)
    }

    fn push(&mut self, chunk: &str) -> StreamingDelta {
        StreamingResponseParser::push(self, chunk)
    }

    fn finish(&mut self) -> StreamingDelta {
        StreamingResponseParser::finish(self)
    }
}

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

#[cfg(test)]
mod p2_carbon_tokenizer_tests {
    use super::*;
    use std::str::FromStr;

    fn assert_stream_equals_batch(tok_json: &str, token_ids: &[u32], expected: &str) {
        let inner = tokenizers::Tokenizer::from_str(tok_json).expect("parse tokenizer json");
        let tok = Qwen4Tokenizer::from_in_memory(inner).expect("wrap HfCompatTokenizer");

        let batch = tok.decode_ids(token_ids).expect("batch decode");
        assert_eq!(batch, expected, "batch decode sanity check");

        let mut dec = IncrementalTokenDecoder::new();
        let mut streamed = String::new();
        for &id in token_ids {
            streamed.push_str(&dec.push_token(&tok, id));
        }
        streamed.push_str(&dec.finish());
        assert_eq!(
            streamed, batch,
            "HfCompat streaming decode MUST match batch decode verbatim (preserving spaces)"
        );
    }

    #[test]
    fn test_p2_carbon_incremental_decoder_hf_compat_preserves_interword_spaces() {
        // 1. Metaspace(prepend_scheme="first") tokenizer.json (strips leading ' ' ONLY at pos 0)
        let metaspace_json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": null,
          "post_processor": null,
          "decoder": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "first",
            "split": true
          },
          "model": {
            "type": "BPE",
            "vocab": {
              "<s>": 0,
              "▁Hello": 1,
              "▁world": 2,
              "▁from": 3,
              "▁rumlx": 4,
              "!": 5,
              "▁": 6
            },
            "merges": []
          }
        }"#;
        assert_stream_equals_batch(metaspace_json, &[1, 2, 3, 4, 5], "Hello world from rumlx!");
        assert_stream_equals_batch(metaspace_json, &[1, 6, 2, 3], "Hello  world from");

        // 2. SentencePiece-style Sequence([Replace("▁"," "), ByteFallback, Fuse, Strip(' ', 1, 0)])
        //    including multi-token UTF-8 CJK byte fallback (<0xE4><0xB8><0xAD> = "中")
        let spm_json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<|bos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": null,
          "post_processor": null,
          "decoder": {
            "type": "Sequence",
            "decoders": [
              {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
              {"type": "ByteFallback"},
              {"type": "Fuse"},
              {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]
          },
          "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": {
              "<|bos|>": 0,
              "▁The": 1,
              "▁quick": 2,
              "▁fox": 3,
              "<0xE4>": 4,
              "<0xB8>": 5,
              "<0xAD>": 6,
              "▁jumps": 7
            },
            "merges": []
          }
        }"#;
        assert_stream_equals_batch(spm_json, &[1, 2, 3, 4, 5, 6, 7], "The quick fox中 jumps");
        assert_stream_equals_batch(spm_json, &[4, 5, 6, 7, 2], "中 jumps quick");
    }
}
