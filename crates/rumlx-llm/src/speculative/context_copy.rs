//! 3-gram suffix prompt/context lookup (`ContextCopy-15`) for Lightning MTP & DFlash2.
//!
//! Aligned with `3rd/omlx/omlx/patches/mlx_lm_mtp/context_copy.py`:
//! - Indexes every 3-gram over prompt + committed tokens in O(1) amortized time.
//! - Searches up to `32` most recent occurrences of the trailing 3-gram and finds the
//!   **longest backward match** up to `MAX_MATCH = 64` tokens (breaking ties in favor
//!   of the most recent occurrence).
//! - Proposes narrow copies (`<= NARROW_COPY = 7`) initially, and on targets verifying
//!   16-row windows (`wide_window = true`), automatically expands to **`MAX_COPY = 15`**
//!   once the previous copy was accepted in full (`observe(accepted, drafted)` sees
//!   `accepted == drafted`) and the match length meets `wide_match`.
//! - Suppresses proposals for `QUIET_CYCLES = 8` cycles after `MISSES_BEFORE_QUIET = 4`
//!   consecutive zero-accept rounds.
//!
//! **Timing contract (fixes warm MTP/DFlash2 dead-gate bug)**:
//! Callers MUST feed newly committed tokens and probe `ContextCopy` **BEFORE** launching
//! the next round's MTP draft or DFlash2 `predraft` (never gated on `!has_pending_draft`).

use std::collections::{HashMap, VecDeque};

/// Maximum tokens proposed by a wide verbatim copy (16-row target verify window: 1 anchor + 15).
pub const MAX_COPY: usize = 15;
/// Narrow copy cap prior to verbatim full-accept confirmation.
pub const NARROW_COPY: usize = 7;
/// Maximum backward match extension checked per candidate occurrence.
pub const MAX_MATCH: usize = 64;
/// Default minimum match length for production chat/code prompts (`12`).
pub const ENTER_MATCH: usize = 12;
/// Minimum tokens proposed to justify replacing a draft pass.
pub const MIN_COPY: usize = 2;
/// Maximum recent candidate occurrences checked per trailing 3-gram.
pub const MAX_CANDIDATES: usize = 32;
/// Consecutive zero-accept rounds before entering quiet cooldown.
pub const MISSES_BEFORE_QUIET: usize = 4;
/// Number of quiet cycles skipped after hitting `MISSES_BEFORE_QUIET`.
pub const QUIET_CYCLES: usize = 8;

/// Suffix-lookup prompt/context copy proposer supporting both legacy short-match
/// lookup and full `ContextCopy-15` wide verbatim expansion.
#[derive(Debug, Clone)]
pub struct ContextCopy {
    tokens: Vec<u32>,
    /// Maps 3-gram `[t_{end-2}, t_{end-1}, t_{end}]` -> ascending end positions `end`.
    trigrams: HashMap<[u32; 3], VecDeque<usize>>,
    enter_match: usize,
    wide_window: bool,
    wide_match: usize,
    misses: usize,
    quiet: usize,
    wide: bool,
}

impl ContextCopy {
    /// Creates a backward-compatible `ContextCopy` (`enter_match = 3`, narrow window)
    /// preserving legacy 3-gram lookup behavior.
    pub fn new(prompt_ids: &[u32]) -> Self {
        Self::with_config(prompt_ids, false, 3, false)
    }

    /// Creates a Qwen4 `ContextCopy-15` proposer supporting 16-row verify windows
    /// (`MAX_COPY = 15` on verbatim full-accept runs).
    pub fn new_wide_15(
        prompt_ids: &[u32],
        enter_match: usize,
        wide_after_one_window: bool,
    ) -> Self {
        Self::with_config(prompt_ids, true, enter_match, wide_after_one_window)
    }

    /// Creates a configurable `ContextCopy` instance.
    pub fn with_config(
        prompt_ids: &[u32],
        wide_window: bool,
        enter_match: usize,
        wide_after_one_window: bool,
    ) -> Self {
        let mut cc = Self {
            tokens: Vec::with_capacity(prompt_ids.len() + 64),
            trigrams: HashMap::new(),
            enter_match: enter_match.max(3),
            wide_window,
            wide_match: if wide_after_one_window {
                MAX_COPY + 1
            } else {
                MAX_MATCH
            },
            misses: 0,
            quiet: 0,
            wide: false,
        };
        cc.push_tokens(prompt_ids);
        cc
    }

    pub fn wide_window(&self) -> bool {
        self.wide_window
    }

    pub fn is_wide(&self) -> bool {
        self.wide
    }

    pub fn quiet_remaining(&self) -> usize {
        self.quiet
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Appends one committed token to the suffix index.
    pub fn push_token(&mut self, tok: u32) {
        self.tokens.push(tok);
        let n = self.tokens.len();
        if n >= 3 {
            let end = n - 1;
            let key = [self.tokens[end - 2], self.tokens[end - 1], tok];
            let entry = self.trigrams.entry(key).or_default();
            entry.push_back(end);
            if entry.len() > MAX_CANDIDATES {
                entry.pop_front();
            }
        }
    }

    /// Appends a slice of committed tokens to the suffix index.
    pub fn push_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            self.push_token(t);
        }
    }

    /// Core longest-backward-match lookup without mutating `quiet` state.
    fn lookup(&self, limit: usize, wide_limit: Option<usize>) -> Option<Vec<u32>> {
        if self.quiet > 0 {
            return None;
        }
        let n = self.tokens.len();
        if limit < MIN_COPY || n <= self.enter_match || n < 3 {
            return None;
        }
        let tail = n - 1;
        let key = [
            self.tokens[tail - 2],
            self.tokens[tail - 1],
            self.tokens[tail],
        ];
        let positions = self.trigrams.get(&key)?;

        let mut best_end: Option<usize> = None;
        let mut best_len = 0usize;

        // Inspect newest occurrences first so ties favor the most recent occurrence.
        for &end in positions.iter().rev().take(MAX_CANDIDATES) {
            if end >= tail {
                continue;
            }
            let avail_after = tail.saturating_sub(end);
            if avail_after < MIN_COPY {
                continue;
            }
            let mut length = 3usize;
            let cap = MAX_MATCH.min(end + 1);
            while length < cap && self.tokens[end - length] == self.tokens[tail - length] {
                length += 1;
            }
            if length > best_len {
                best_end = Some(end);
                best_len = length;
                if length == MAX_MATCH {
                    break;
                }
            }
        }

        let end = best_end?;
        if best_len < self.enter_match {
            return None;
        }

        let verbatim = self.wide_window && self.wide && best_len >= self.wide_match;
        let take = if verbatim {
            wide_limit.unwrap_or(limit).min(MAX_COPY)
        } else if self.wide_window {
            limit.min(NARROW_COPY)
        } else {
            limit
        };
        let copy_start = end + 1;
        let avail = n.saturating_sub(copy_start).min(tail.saturating_sub(end));
        let count = avail.min(take);
        if count < MIN_COPY {
            return None;
        }
        Some(self.tokens[copy_start..copy_start + count].to_vec())
    }

    /// Proposes up to `max_draft` continuation tokens (immutable lookup for backward compatibility).
    pub fn propose(&self, max_draft: usize) -> Option<Vec<u32>> {
        self.lookup(max_draft, None)
    }

    /// Proposes continuation tokens for a verify cycle, ticking down any active quiet cooldown
    /// and expanding up to `wide_limit.unwrap_or(limit).min(MAX_COPY)` on confirmed verbatim runs.
    pub fn propose_window(
        &mut self,
        limit: usize,
        wide_limit: Option<usize>,
    ) -> Option<Vec<u32>> {
        if self.quiet > 0 {
            self.quiet -= 1;
            return None;
        }
        self.lookup(limit, wide_limit)
    }

    /// Records the outcome of verifying a `ContextCopy` proposal:
    /// - Full accept (`accepted == drafted`) unlocks wide 15-token copy expansion.
    /// - `MISSES_BEFORE_QUIET` (4) consecutive zero-accept rounds pause lookups for 8 cycles.
    pub fn observe(&mut self, accepted: usize, drafted: usize) {
        self.wide = drafted > 0 && accepted == drafted;
        if accepted > 0 {
            self.misses = 0;
            return;
        }
        self.misses += 1;
        if self.misses >= MISSES_BEFORE_QUIET {
            self.misses = 0;
            self.quiet = QUIET_CYCLES;
        }
    }
}
