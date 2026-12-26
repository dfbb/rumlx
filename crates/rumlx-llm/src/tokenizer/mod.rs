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

pub mod deepseek_v41;
pub mod gemma4;
pub mod hy_v3;
pub mod inkling2;
pub mod qwen35;

pub use deepseek_v41::*;
pub use gemma4::*;
pub use hy_v3::*;
pub use inkling2::*;
pub use qwen35::*;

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
