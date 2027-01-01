//! Stage 3 — Post-Filter & Myers/LCS Token-Level Diff Guardrail ("Preserve My Tone").
//!
//! Computes an exact token-level diff between original and candidate spans, enforcing:
//! - Maximum token change ratio (default <= 0.30 when "Preserve my tone" is locked)
//! - Contraction preservation (rejects expanding casual contractions like "don't" -> "do not")
//! - Edit span size bounds (rejects full-sentence rewrites)
//! - Minimal targeted edit span extraction from sentence-level SLM outputs

use crate::tokenizer::{tokenize, TokenKind};
use crate::types::{Diagnostic, DiagnosticSource, DiffSegment, EditKind, GuardrailConfig, Severity, TextSpan};

/// Result of evaluating a candidate rewrite against Platen's voice-preservation guardrail.
#[derive(Debug, Clone, PartialEq)]
pub enum GuardrailVerdict {
    Accepted {
        token_change_ratio: f64,
    },
    Rejected {
        reason: String,
        token_change_ratio: f64,
    },
}

impl GuardrailVerdict {
    pub fn is_accepted(&self) -> bool {
        matches!(self, Self::Accepted { .. })
    }
}

/// Casual English contractions that must NOT be expanded to formal prose when tone is locked.
const PROTECTED_CONTRACTIONS: &[(&str, &str)] = &[
    ("don't", "do not"),
    ("can't", "cannot"),
    ("can't", "can not"),
    ("won't", "will not"),
    ("didn't", "did not"),
    ("doesn't", "does not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("haven't", "have not"),
    ("hasn't", "has not"),
    ("hadn't", "had not"),
    ("wouldn't", "would not"),
    ("couldn't", "could not"),
    ("shouldn't", "should not"),
    ("i'm", "i am"),
    ("i've", "i have"),
    ("i'll", "i will"),
    ("i'd", "i would"),
    ("we're", "we are"),
    ("we've", "we have"),
    ("we'll", "we will"),
    ("you're", "you are"),
    ("you've", "you have"),
    ("you'll", "you will"),
    ("they're", "they are"),
    ("they've", "they have"),
    ("they'll", "they will"),
    ("it's", "it is"),
    ("that's", "that is"),
    ("there's", "there is"),
    ("let's", "let us"),
    ("what's", "what is"),
];

/// Check whether replacing `original` -> `replacement` expands a protected casual contraction.
pub fn is_contraction_expansion(original: &str, replacement: &str) -> bool {
    let orig_lower = original.to_ascii_lowercase().replace('\u{2019}', "'");
    let cand_lower = replacement.to_ascii_lowercase().replace('\u{2019}', "'");
    for &(contraction, expanded) in PROTECTED_CONTRACTIONS {
        if contains_word_phrase(&orig_lower, contraction)
            && !contains_word_phrase(&cand_lower, contraction)
            && contains_word_phrase(&cand_lower, expanded)
        {
            return true;
        }
    }
    false
}

/// Evaluate whether transforming `original` -> `candidate` respects the user's voice guardrail.
pub fn passes_voice_guardrail(
    original: &str,
    candidate: &str,
    config: &GuardrailConfig,
) -> GuardrailVerdict {
    if original == candidate {
        return GuardrailVerdict::Accepted {
            token_change_ratio: 0.0,
        };
    }

    let orig_words = word_sequence(original);
    let cand_words = word_sequence(candidate);

    if orig_words.is_empty() {
        return GuardrailVerdict::Rejected {
            reason: "Refused empty-source insertion.".to_string(),
            token_change_ratio: 1.0,
        };
    }

    // Hard safety invariant (always enforced): never corrupt numbers, currency figures, or code spans.
    if numeric_tokens(original) != numeric_tokens(candidate) {
        return GuardrailVerdict::Rejected {
            reason: "Safety guard blocked altering numeric values or metrics.".to_string(),
            token_change_ratio: 1.0,
        };
    }
    if backtick_spans(original) != backtick_spans(candidate) {
        return GuardrailVerdict::Rejected {
            reason: "Safety guard blocked modifying inline code spans.".to_string(),
            token_change_ratio: 1.0,
        };
    }

    let lcs_len = lcs_length(&orig_words, &cand_words);
    let denom = orig_words.len().max(cand_words.len()).max(1) as f64;
    let changed = (orig_words.len() - lcs_len) + (cand_words.len() - lcs_len);
    // Normalize single-word substitution (1 del + 1 ins) as 1 token change rather than 2.
    let effective_changed = (orig_words.len().max(cand_words.len()) - lcs_len) as f64;
    let ratio = effective_changed / denom;

    if !config.preserve_tone {
        // Even with tone unlocked, still reject wild hallucinations (>80% token churn).
        if ratio > 0.80 {
            return GuardrailVerdict::Rejected {
                reason: format!(
                    "Edit changed {:.0}% of words (exceeds 80% safety cap).",
                    ratio * 100.0
                ),
                token_change_ratio: ratio,
            };
        }
        return GuardrailVerdict::Accepted {
            token_change_ratio: ratio,
        };
    }

    // 1. Protect casual contractions from being expanded into stiff formal prose.
    if config.protect_contractions {
        let orig_lower = original.to_ascii_lowercase().replace('\u{2019}', "'");
        let cand_lower = candidate.to_ascii_lowercase().replace('\u{2019}', "'");
        for &(contraction, expanded) in PROTECTED_CONTRACTIONS {
            if contains_word_phrase(&orig_lower, contraction)
                && !contains_word_phrase(&cand_lower, contraction)
                && contains_word_phrase(&cand_lower, expanded)
            {
                return GuardrailVerdict::Rejected {
                    reason: format!(
                        "Tone lock blocked expanding casual contraction \"{contraction}\" → \"{expanded}\"."
                    ),
                    token_change_ratio: ratio,
                };
            }
        }
    }

    // 2. Enforce strict token-change ratio budget (default <= 30%, relaxed slightly for <= 3 word spans).
    let effective_budget = if orig_words.len() <= 3 {
        // Allow fixing 1 word in a 2-3 word message ("recieved it" -> "received it").
        (1.0 / orig_words.len() as f64).max(config.max_token_change_ratio)
    } else {
        config.max_token_change_ratio
    };

    if ratio > effective_budget + f64::EPSILON {
        return GuardrailVerdict::Rejected {
            reason: format!(
                "Tone lock blocked rewrite: {:.0}% of words changed (budget: {:.0}%).",
                ratio * 100.0,
                effective_budget * 100.0
            ),
            token_change_ratio: ratio,
        };
    }

    // 3. Reject structural clause additions/deletions when sentence length shifts sharply.
    if config.reject_sentence_restructuring && orig_words.len() >= 5 {
        let len_delta = orig_words.len().abs_diff(cand_words.len());
        if len_delta > 2 && (len_delta as f64 / orig_words.len() as f64) > 0.25 {
            return GuardrailVerdict::Rejected {
                reason: format!(
                    "Tone lock blocked structural rewrite (sentence length shifted by {len_delta} words)."
                ),
                token_change_ratio: ratio,
            };
        }
        // Also guard against excessive edit churn across scattered words.
        if changed > config.max_span_words * 2 {
            return GuardrailVerdict::Rejected {
                reason: "Tone lock blocked wide multi-clause rewrite.".to_string(),
                token_change_ratio: ratio,
            };
        }
    }

    GuardrailVerdict::Accepted {
        token_change_ratio: ratio,
    }
}

/// Extract minimal targeted `Diagnostic` byte-spans from an original sentence and a Stage 2 corrected sentence.
///
/// Uses Myers/LCS token alignment so even if an SLM outputs a full corrected sentence, Platen
/// converts it into minimal word/phrase edits rather than replacing the entire sentence.
pub fn extract_minimal_edits(
    base_offset: usize,
    original_sentence: &str,
    corrected_sentence: &str,
    rule_id: &str,
    reason: &str,
    config: &GuardrailConfig,
) -> Vec<Diagnostic> {
    if original_sentence == corrected_sentence {
        return Vec::new();
    }

    let orig_tokens = tokenize(original_sentence);
    let cand_tokens = tokenize(corrected_sentence);
    let orig_strs: Vec<&str> = orig_tokens.iter().map(|t| t.text).collect();
    let cand_strs: Vec<&str> = cand_tokens.iter().map(|t| t.text).collect();

    let ops = lcs_diff_ops(&orig_strs, &cand_strs);

    // Group contiguous Delete/Insert ops into minimal replacement hunks.
    let mut diagnostics = Vec::new();
    let mut i = 0;
    let mut orig_idx = 0usize;
    let mut cand_idx = 0usize;

    while i < ops.len() {
        match ops[i] {
            DiffOp::Equal => {
                orig_idx += 1;
                cand_idx += 1;
                i += 1;
            }
            DiffOp::Delete | DiffOp::Insert => {
                let hunk_orig_start = orig_idx;
                let hunk_cand_start = cand_idx;
                while i < ops.len() && ops[i] != DiffOp::Equal {
                    match ops[i] {
                        DiffOp::Delete => orig_idx += 1,
                        DiffOp::Insert => cand_idx += 1,
                        DiffOp::Equal => unreachable!(),
                    }
                    i += 1;
                }
                let hunk_orig_end = orig_idx;
                let hunk_cand_end = cand_idx;

                // Determine exact byte span in `original_sentence`.
                let (byte_start, byte_end) = if hunk_orig_start < hunk_orig_end {
                    (
                        orig_tokens[hunk_orig_start].span.start,
                        orig_tokens[hunk_orig_end - 1].span.end,
                    )
                } else if hunk_orig_start < orig_tokens.len() {
                    let pos = orig_tokens[hunk_orig_start].span.start;
                    (pos, pos)
                } else {
                    (original_sentence.len(), original_sentence.len())
                };

                let replacement: String = cand_tokens[hunk_cand_start..hunk_cand_end]
                    .iter()
                    .map(|t| t.text)
                    .collect();
                let original_slice = &original_sentence[byte_start..byte_end];

                // Skip empty no-op or spans exceeding max_span_words when tone-locked.
                let orig_word_count = original_slice.split_whitespace().count();
                let rep_word_count = replacement.split_whitespace().count();
                if original_slice == replacement {
                    continue;
                }
                if config.preserve_tone
                    && orig_word_count.max(rep_word_count) > config.max_span_words
                {
                    continue;
                }

                let abs_span = TextSpan::new(base_offset + byte_start, base_offset + byte_end);
                let kind = classify_slm_edit(original_slice, &replacement);
                diagnostics.push(Diagnostic {
                    id: format!("s2:{}:{}:{}", abs_span.start, abs_span.end, rule_id),
                    span: abs_span,
                    original: original_slice.to_string(),
                    replacement,
                    kind,
                    severity: Severity::Warning,
                    message: reason.to_string(),
                    rule_id: rule_id.to_string(),
                    source: DiagnosticSource::Stage2Slm,
                    confidence_bps: 880,
                });
            }
        }
    }

    diagnostics
}

fn classify_slm_edit(original: &str, replacement: &str) -> EditKind {
    let o = original.to_ascii_lowercase();
    let r = replacement.to_ascii_lowercase();
    if matches!(
        (o.as_str(), r.as_str()),
        ("your", "you're")
            | ("you're", "your")
            | ("their", "there")
            | ("there", "their")
            | ("their", "they're")
            | ("they're", "their")
            | ("its", "it's")
            | ("it's", "its")
            | ("then", "than")
            | ("than", "then")
            | ("affect", "effect")
            | ("effect", "affect")
    ) {
        return EditKind::Homophone;
    }
    if o.replace('\'', "") == r.replace('\'', "") {
        return EditKind::Contraction;
    }
    if o == r {
        return EditKind::Capitalization;
    }
    if !original.contains(' ') && !replacement.contains(' ') && original.chars().all(|c| c.is_alphabetic())
    {
        return EditKind::Grammar;
    }
    EditKind::Grammar
}

/// Apply non-overlapping diagnostics to `text` and return the corrected string.
///
/// Diagnostics are sorted by span start and deduplicated so overlapping spans never corrupt indices.
pub fn apply_diagnostics(text: &str, diagnostics: &[Diagnostic]) -> String {
    if diagnostics.is_empty() {
        return text.to_string();
    }
    let mut sorted: Vec<&Diagnostic> = diagnostics
        .iter()
        .filter(|d| d.span.start <= d.span.end && d.span.end <= text.len())
        .collect();
    sorted.sort_by_key(|d| (d.span.start, d.span.end));

    let mut out = String::with_capacity(text.len() + 32);
    let mut cursor = 0usize;
    for diag in sorted {
        if diag.span.start < cursor {
            continue;
        }
        out.push_str(&text[cursor..diag.span.start]);
        out.push_str(&diag.replacement);
        cursor = diag.span.end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Compute a merged token-level diff between `original` and `corrected` for CLI and UI diff views.
pub fn compute_token_diff(original: &str, corrected: &str) -> Vec<DiffSegment> {
    if original == corrected {
        return if original.is_empty() {
            Vec::new()
        } else {
            vec![DiffSegment::Equal(original.to_string())]
        };
    }

    let orig_tokens: Vec<&str> = tokenize(original).into_iter().map(|t| t.text).collect();
    let cand_tokens: Vec<&str> = tokenize(corrected).into_iter().map(|t| t.text).collect();
    let ops = lcs_diff_ops(&orig_tokens, &cand_tokens);

    let mut segments: Vec<DiffSegment> = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;

    for op in ops {
        match op {
            DiffOp::Equal => {
                push_diff_segment(&mut segments, DiffSegment::Equal(orig_tokens[i].to_string()));
                i += 1;
                j += 1;
            }
            DiffOp::Delete => {
                push_diff_segment(&mut segments, DiffSegment::Delete(orig_tokens[i].to_string()));
                i += 1;
            }
            DiffOp::Insert => {
                push_diff_segment(&mut segments, DiffSegment::Insert(cand_tokens[j].to_string()));
                j += 1;
            }
        }
    }

    segments
}

fn push_diff_segment(segments: &mut Vec<DiffSegment>, next: DiffSegment) {
    match (segments.last_mut(), next) {
        (Some(DiffSegment::Equal(acc)), DiffSegment::Equal(s)) => acc.push_str(&s),
        (Some(DiffSegment::Delete(acc)), DiffSegment::Delete(s)) => acc.push_str(&s),
        (Some(DiffSegment::Insert(acc)), DiffSegment::Insert(s)) => acc.push_str(&s),
        (_, seg) => segments.push(seg),
    }
}

fn word_sequence(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|t| matches!(t.kind, TokenKind::Word | TokenKind::Number))
        .map(|t| t.text.to_ascii_lowercase().replace('\u{2019}', "'"))
        .collect()
}

fn numeric_tokens(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|t| t.kind == TokenKind::Number || t.text.chars().any(|c| c.is_ascii_digit()))
        .map(|t| t.text.to_string())
        .collect()
}

fn backtick_spans(text: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        if let Some(end) = after.find('`') {
            spans.push(&after[..end]);
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    spans
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + phrase.len();
        let left_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '\'');
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || c == '\'');
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal,
    Delete,
    Insert,
}

fn lcs_length<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let m = a.len();
    let n = b.len();
    if m == 0 || n == 0 {
        return 0;
    }
    let mut prev = vec![0usize; n + 1];
    let mut curr = vec![0usize; n + 1];
    for x in a {
        for (j, y) in b.iter().enumerate() {
            curr[j + 1] = if x == y {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    prev[n]
}

/// Myers / LCS exact diff operation sequence over token slices.
fn lcs_diff_ops<'a>(a: &[&'a str], b: &[&'a str]) -> Vec<DiffOp> {
    // Strip common prefix and suffix first for O(1) fast path on minimal edits.
    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (a.len() - prefix)
        && suffix < (b.len() - prefix)
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_a = &a[prefix..a.len() - suffix];
    let mid_b = &b[prefix..b.len() - suffix];
    let m = mid_a.len();
    let n = mid_b.len();

    let mut ops = Vec::with_capacity(a.len() + b.len());
    ops.extend(std::iter::repeat_n(DiffOp::Equal, prefix));

    if m == 0 {
        ops.extend(std::iter::repeat_n(DiffOp::Insert, n));
    } else if n == 0 {
        ops.extend(std::iter::repeat_n(DiffOp::Delete, m));
    } else {
        // Guard table size for very large documents: fall back to direct hunk replace if huge.
        if m * n > 250_000 {
            ops.extend(std::iter::repeat_n(DiffOp::Delete, m));
            ops.extend(std::iter::repeat_n(DiffOp::Insert, n));
        } else {
            let mut dp = vec![vec![0u32; n + 1]; m + 1];
            for i in (0..m).rev() {
                for j in (0..n).rev() {
                    dp[i][j] = if mid_a[i] == mid_b[j] {
                        dp[i + 1][j + 1] + 1
                    } else {
                        dp[i + 1][j].max(dp[i][j + 1])
                    };
                }
            }
            let mut i = 0;
            let mut j = 0;
            while i < m && j < n {
                if mid_a[i] == mid_b[j] {
                    ops.push(DiffOp::Equal);
                    i += 1;
                    j += 1;
                } else if dp[i + 1][j] >= dp[i][j + 1] {
                    ops.push(DiffOp::Delete);
                    i += 1;
                } else {
                    ops.push(DiffOp::Insert);
                    j += 1;
                }
            }
            while i < m {
                ops.push(DiffOp::Delete);
                i += 1;
            }
            while j < n {
                ops.push(DiffOp::Insert);
                j += 1;
            }
        }
    }

    ops.extend(std::iter::repeat_n(DiffOp::Equal, suffix));
    ops
}
