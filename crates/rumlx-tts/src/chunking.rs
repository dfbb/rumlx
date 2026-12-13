//! Text validation, speaker-tag normalization, and UTF-8 byte-budget chunking
//! aligned with `3rd/mlx-audio/mlx_audio/tts/models/fish_drama3/chunking.py`.

use std::collections::HashSet;

use crate::config::TtsError;

/// Target maximum UTF-8 bytes per generated text chunk.
pub const CHUNK_BYTES: usize = 300;
/// Maximum distinct speaker tags per chunk.
pub const CHUNK_SPEAKERS: usize = 3;
/// Highest supported speaker ID (`<|speaker:0|>` .. `<|speaker:15|>`).
pub const MAX_SPEAKER_ID: usize = 15;

/// Structural prompt tokens disallowed inside caller-supplied text.
pub const STRUCTURAL_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
];

fn is_unicode_whitespace(c: char) -> bool {
    matches!(
        c as u32,
        0x0009..=0x000D
            | 0x0020
            | 0x0085
            | 0x00A0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn is_sentence_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | ';' | '。' | '！' | '？' | '；' | '…' | '\n')
}

fn is_clause_mark(c: char) -> bool {
    matches!(c, ',' | ':' | '，' | '：' | '、')
}

fn is_space_mark(c: char) -> bool {
    c == ' '
}

fn strip_unicode_whitespace(s: &str) -> &str {
    s.trim_matches(is_unicode_whitespace)
}

fn lstrip_unicode_whitespace(s: &str) -> &str {
    s.trim_start_matches(is_unicode_whitespace)
}

/// Parses a `<|speaker:N|>` tag at the very start of `s`, returning `(digits, total_byte_len)`.
fn match_speaker_tag_prefix(s: &str) -> Option<(&str, usize)> {
    let rest = s.strip_prefix("<|speaker:")?;
    let end = rest.find("|>")?;
    let num = &rest[..end];
    if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((num, "<|speaker:".len() + end + "|>".len()))
}

/// Rejects empty text, structural prompt tokens, and speaker tags outside `0..=15`.
pub fn validate_text(text: &str, location: &str) -> Result<(), TtsError> {
    if strip_unicode_whitespace(text).is_empty() {
        return Err(TtsError::InvalidRequest(format!(
            "{location}: text is empty"
        )));
    }
    for &token in STRUCTURAL_TOKENS {
        if text.contains(token) {
            return Err(TtsError::InvalidRequest(format!(
                "{location}: text must not contain {token}"
            )));
        }
    }
    let needle = "<|speaker";
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find(needle) {
        let pos = search_from + rel;
        let valid = match match_speaker_tag_prefix(&text[pos..]) {
            Some((digits, _)) => match digits.parse::<usize>() {
                Ok(n) => digits == n.to_string() && n <= MAX_SPEAKER_ID,
                Err(_) => false,
            },
            None => false,
        };
        if !valid {
            return Err(TtsError::InvalidRequest(format!(
                "{location}: speaker tags run from <|speaker:0|> to <|speaker:{MAX_SPEAKER_ID}|>"
            )));
        }
        search_from = pos + needle.len();
    }
    Ok(())
}

/// Ensures `text` starts (after leading Unicode whitespace) with a speaker tag;
/// prepends `default_speaker_tag` (canonicalized, defaulting to `<|speaker:0|>`) when absent.
pub fn with_speaker_tag_for(text: &str, default_speaker_tag: &str) -> String {
    let stripped = lstrip_unicode_whitespace(text);
    if match_speaker_tag_prefix(stripped).is_some() {
        text.to_string()
    } else {
        let tag = primary_speaker_tag(Some(default_speaker_tag));
        format!("{tag} {text}")
    }
}

/// Ensures `text` starts (after leading Unicode whitespace) with a speaker tag; defaults to speaker 0.
pub fn with_speaker_tag(text: &str) -> String {
    with_speaker_tag_for(text, "<|speaker:0|>")
}

/// Normalizes a reference transcript so its speaker tag immediately follows `"Text: "`,
/// defaulting to `default_speaker_tag` when the transcript does not carry an inline speaker tag.
pub fn reference_transcript_for(text: &str, default_speaker_tag: &str) -> String {
    let tagged = with_speaker_tag_for(text, default_speaker_tag);
    let body = lstrip_unicode_whitespace(&tagged);
    let leading_len = tagged.len() - body.len();
    let leading = &tagged[..leading_len];
    if let Some((_, tag_len)) = match_speaker_tag_prefix(body) {
        format!("{}{}{}", &body[..tag_len], leading, &body[tag_len..])
    } else {
        tagged
    }
}

/// Normalizes a reference transcript so its speaker tag immediately follows `"Text: "`.
pub fn reference_transcript(text: &str) -> String {
    reference_transcript_for(text, "<|speaker:0|>")
}

/// Replaces each Unicode whitespace run containing a line break with a single space
/// (or removes it at the start/end of the string).
pub fn flatten_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;
    let bytes_len = text.len();
    while idx < bytes_len {
        let ch = text[idx..].chars().next().unwrap();
        if is_unicode_whitespace(ch) {
            let start = idx;
            let mut has_break = false;
            while idx < bytes_len {
                let c = text[idx..].chars().next().unwrap();
                if !is_unicode_whitespace(c) {
                    break;
                }
                if is_line_break(c) {
                    has_break = true;
                }
                idx += c.len_utf8();
            }
            if !has_break {
                out.push_str(&text[start..idx]);
            } else if start > 0 && idx < bytes_len {
                out.push(' ');
            }
        } else {
            out.push(ch);
            idx += ch.len_utf8();
        }
    }
    out
}

/// Finds the next uncuttable span: `<|...|>` special token, paired `<tag ...>...</tag>`, or `[...]`.
fn find_next_uncuttable(text: &str, from: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut i = from;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => {
                // 1. Special token `<|[^|>]*|>`
                if text[i..].starts_with("<|") {
                    let rest = &text[i + 2..];
                    if let Some(close) = rest.find("|>") {
                        let inner = &rest[..close];
                        if !inner.contains('|') && !inner.contains('>') {
                            return Some((i, i + 2 + close + 2));
                        }
                    }
                }
                // 2. Paired XML-like tag `<([A-Za-z][\w-]*)\b[^>]*>.*?</\1>`
                if i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
                    let mut name_end = i + 2;
                    while name_end < bytes.len()
                        && (bytes[name_end].is_ascii_alphanumeric()
                            || bytes[name_end] == b'_'
                            || bytes[name_end] == b'-')
                    {
                        name_end += 1;
                    }
                    let tag_name = &text[i + 1..name_end];
                    // Word boundary check before attributes or `>`
                    if let Some(open_gt_rel) = text[name_end..].find('>') {
                        let after_open = name_end + open_gt_rel + 1;
                        let close_pat = format!("</{tag_name}>");
                        if let Some(close_rel) = text[after_open..].find(&close_pat) {
                            return Some((i, after_open + close_rel + close_pat.len()));
                        }
                    }
                }
                i += 1;
            }
            b'[' => {
                // 3. Bracketed delivery cue `\[[^\[\]]*\]`
                let rest = &text[i + 1..];
                if let Some(close) = rest.find(']') {
                    let inner = &rest[..close];
                    if !inner.contains('[') {
                        return Some((i, i + 1 + close + 1));
                    }
                }
                i += 1;
            }
            _ => {
                let ch = text[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
    }
    None
}

fn cut_after<F: Fn(char) -> bool>(text: &str, pred: F) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for (pos_idx, &(byte_idx, ch)) in chars.iter().enumerate() {
        let decimal = ch == '.'
            && pos_idx > 0
            && pos_idx + 1 < chars.len()
            && chars[pos_idx - 1].1.is_numeric()
            && chars[pos_idx + 1].1.is_numeric();
        if pred(ch) && !decimal {
            let end = byte_idx + ch.len_utf8();
            parts.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        parts.push(&text[start..]);
    }
    parts
}

fn fit_piece(text: &str, limit: usize, stage: usize) -> Vec<String> {
    if text.len() <= limit {
        return vec![text.to_string()];
    }
    match stage {
        0 => cut_after(text, is_clause_mark)
            .into_iter()
            .flat_map(|part| fit_piece(part, limit, 1))
            .collect(),
        1 => cut_after(text, is_space_mark)
            .into_iter()
            .flat_map(|part| fit_piece(part, limit, 2))
            .collect(),
        _ => {
            let mut pieces = Vec::new();
            let mut current = String::new();
            for ch in text.chars() {
                if !current.is_empty() && current.len() + ch.len_utf8() > limit {
                    pieces.push(std::mem::take(&mut current));
                }
                current.push(ch);
            }
            if !current.is_empty() {
                pieces.push(current);
            }
            pieces
        }
    }
}

fn free_pieces(text: &str, limit: usize) -> Vec<String> {
    cut_after(text, is_sentence_end)
        .into_iter()
        .flat_map(|sentence| fit_piece(sentence, limit, 0))
        .collect()
}

fn pieces(text: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut last = 0usize;
    while let Some((start, end)) = find_next_uncuttable(text, last) {
        if start > last {
            out.extend(free_pieces(&text[last..start], limit));
        }
        out.push(text[start..end].to_string());
        last = end;
    }
    if last < text.len() {
        out.extend(free_pieces(&text[last..], limit));
    }
    out
}

/// Splits text into chunks of approximately `limit` UTF-8 bytes without splitting uncuttable spans.
pub fn split_by_length(text: &str, limit: usize) -> Vec<String> {
    if strip_unicode_whitespace(text).is_empty() {
        return Vec::new();
    }
    if text.len() <= limit {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    for piece in pieces(text, limit) {
        if !current.is_empty() && current.len() + piece.len() > limit {
            chunks.push(std::mem::take(&mut current));
        }
        current.push_str(&piece);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
        .into_iter()
        .map(|c| strip_unicode_whitespace(&c).to_string())
        .filter(|c| !c.is_empty())
        .collect()
}

/// Finds all valid `<|speaker:N|>` occurrences in `text` as `(start, end, speaker_digits)`.
fn find_speaker_tags(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut search = 0usize;
    while let Some(rel) = text[search..].find("<|speaker:") {
        let pos = search + rel;
        if let Some((digits, len)) = match_speaker_tag_prefix(&text[pos..]) {
            out.push((pos, pos + len, digits.to_string()));
            search = pos + len;
        } else {
            search = pos + "<|speaker:".len();
        }
    }
    out
}

/// Splits long input into generation chunks in order, preserving speaker tags across splits
/// and assigning `default_speaker_tag` to any untagged leading segment.
pub fn split_text_for_speaker(
    text: &str,
    limit: usize,
    max_speakers: usize,
    default_speaker_tag: &str,
) -> Vec<String> {
    let flat = flatten_lines(text);
    let tags = find_speaker_tags(&flat);
    if tags.is_empty() {
        return split_by_length(&flat, limit);
    }

    let canonical_default = primary_speaker_tag(Some(default_speaker_tag));
    let default_id = match_speaker_tag_prefix(&canonical_default)
        .map(|(digits, _)| digits.to_string())
        .unwrap_or_else(|| "0".to_string());

    let mut turns: Vec<(String, &str)> = Vec::new();
    turns.push((default_id, &flat[..tags[0].0]));
    for i in 0..tags.len() {
        let body_start = tags[i].1;
        let body_end = if i + 1 < tags.len() {
            tags[i + 1].0
        } else {
            flat.len()
        };
        turns.push((tags[i].2.clone(), &flat[body_start..body_end]));
    }

    let mut tagged: Vec<(String, String)> = Vec::new();
    for (speaker, body) in turns {
        for piece in split_by_length(body, limit) {
            tagged.push((speaker.clone(), format!("<|speaker:{speaker}|> {piece}")));
        }
    }

    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut speakers: HashSet<String> = HashSet::new();
    let mut size = 0usize;
    for (speaker, piece) in tagged {
        let new_speaker = !speakers.contains(&speaker);
        if !chunks.is_empty()
            && ((new_speaker && speakers.len() >= max_speakers) || size + piece.len() > limit)
        {
            chunks.push(Vec::new());
            speakers.clear();
            size = 0;
        }
        if chunks.is_empty() {
            chunks.push(Vec::new());
        }
        size += piece.len();
        speakers.insert(speaker);
        chunks.last_mut().unwrap().push(piece);
    }

    chunks.into_iter().map(|c| c.join("\n")).collect()
}

/// Splits long input into generation chunks in order, preserving speaker tags across splits.
pub fn split_text(text: &str, limit: usize, max_speakers: usize) -> Vec<String> {
    split_text_for_speaker(text, limit, max_speakers, "<|speaker:0|>")
}

fn parse_speaker_index(digits: &str) -> Option<usize> {
    let n = digits.parse::<usize>().ok()?;
    if digits == n.to_string() && n <= MAX_SPEAKER_ID {
        Some(n)
    } else {
        None
    }
}

/// Validates and canonicalizes an optional caller-supplied `speaker_tag`/`voice` into
/// `<|speaker:N|>` (`0 <= N <= 15`).
///
/// - `None` or empty/whitespace maps to `<|speaker:0|>`.
/// - Explicit `"<|speaker:N|>"`, `"N"`, `"speaker:N"`, or `"speaker_N"` (`0..=15`) maps to
///   `"<|speaker:N|>"`.
/// - Malformed `<|speaker:...` tags (e.g. out-of-range `<|speaker:99|>`) or structural prompt
///   tokens are rejected with [`TtsError::InvalidRequest`].
/// - Generic OpenAI compatibility voice aliases (e.g. `"alloy"`) normalize to `"<|speaker:0|>"`
///   so they neither corrupt prompt text nor trigger spurious voice-cache misses.
pub fn validate_speaker_tag(text_or_tag: Option<&str>) -> Result<String, TtsError> {
    let Some(raw) = text_or_tag else {
        return Ok("<|speaker:0|>".to_string());
    };
    let trimmed = strip_unicode_whitespace(raw);
    if trimmed.is_empty() {
        return Ok("<|speaker:0|>".to_string());
    }
    for &token in STRUCTURAL_TOKENS {
        if trimmed.contains(token) {
            return Err(TtsError::InvalidRequest(format!(
                "speaker_tag: must not contain structural token {token}"
            )));
        }
    }
    if trimmed.contains("<|speaker") {
        if let Some((digits, len)) = match_speaker_tag_prefix(trimmed)
            && len == trimmed.len()
            && let Some(n) = parse_speaker_index(digits)
        {
            return Ok(format!("<|speaker:{n}|>"));
        }
        return Err(TtsError::InvalidRequest(format!(
            "speaker_tag: speaker tags run from <|speaker:0|> to <|speaker:{MAX_SPEAKER_ID}|>"
        )));
    }
    if let Some(n) = parse_speaker_index(trimmed) {
        return Ok(format!("<|speaker:{n}|>"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower
        .strip_prefix("speaker:")
        .or_else(|| lower.strip_prefix("speaker_"))
        && let Some(n) = parse_speaker_index(rest)
    {
        return Ok(format!("<|speaker:{n}|>"));
    }
    // Generic OpenAI voice names (e.g. "alloy", "nova") do not correspond to Drama 3 speaker
    // slots; normalize them to `<|speaker:0|>` so cache keys and prompt frames stay aligned.
    Ok("<|speaker:0|>".to_string())
}

/// Extracts the canonical `<|speaker:N|>` tag (defaulting to `<|speaker:0|>`) for prompt
/// construction and cache-key normalization.
pub fn primary_speaker_tag(text_or_tag: Option<&str>) -> String {
    validate_speaker_tag(text_or_tag).unwrap_or_else(|_| "<|speaker:0|>".to_string())
}
