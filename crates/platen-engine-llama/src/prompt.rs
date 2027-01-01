//! Prompt templates (including Qwen3 `/no_think`), taxonomy-grounded minimal-edit few-shot
//! prompting, GBNF grammar for strict JSON edit spans, and response parsers.

use platen_core::{BackendError, EditKind, SlmEditCandidate, SlmRequest, SlmResponse, TextSpan};
use serde::Deserialize;

use crate::config::{DecodingMode, LlamaModelConfig, ModelPreset};

/// GBNF grammar strictly constraining the local SLM to emit ONLY a JSON object containing
/// targeted edit spans: `{"edits":[{"original":"...","replacement":"...","kind":"...","reason":"..."}]}`.
pub const EDIT_ARRAY_GBNF: &str = r#"root   ::= "{" ws "\"edits\"" ws ":" ws array ws "}"
array  ::= "[" ws (edit (ws "," ws edit)*)? ws "]"
edit   ::= "{" ws "\"original\"" ws ":" ws string ws "," ws "\"replacement\"" ws ":" ws string ws "," ws "\"kind\"" ws ":" ws kind ws "," ws "\"reason\"" ws ":" ws string ws "}"
kind   ::= "\"spelling\"" | "\"grammar\"" | "\"homophone\"" | "\"contraction\"" | "\"punctuation\"" | "\"capitalization\"" | "\"style\""
char   ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
string ::= "\"" char* "\""
ws     ::= [ \t\n\r]*
"#;

/// Format a chat prompt tailored to both the model family and decoding strategy.
pub fn format_prompt(request: &SlmRequest<'_>, config: &LlamaModelConfig) -> String {
    match config.decoding_mode {
        DecodingMode::MinimalEditSentence => format_minimal_edit_prompt(request, config),
        DecodingMode::GbnfJson => format_gbnf_json_prompt(request, config),
    }
}

/// Taxonomy-grounded minimal-edit prompt with clean identity few-shot examples (Karpov & Chernodub
/// 2026; Davis et al. 2024). Including clean casual and technical examples sharply cuts LLM
/// over-correction and contraction expansion while maximizing GEC F0.5.
fn format_minimal_edit_prompt(request: &SlmRequest<'_>, config: &LlamaModelConfig) -> String {
    let system = if request.preserve_tone {
        "You are Platen, a minimal-edit English proofreader. STRICT VOICE LOCK IS ON.\n\
         Allowed error types ONLY: spelling typos, real-word homophones (your/you're, their/there, affect/effect, lose/loose, accept/except, whose/who's, principle/principal, complement/compliment, than/then), missing contraction apostrophes, subject-verb agreement, verb tense/form, articles (a/an), wrong prepositions, uncountable plurals, pronoun case, doubled words, and obvious punctuation errors.\n\
         STRICT RULES:\n\
         1. Keep the author's exact tone, casual phrasing, slang (gonna, yep, lgtm, fyi), and ALL contractions (never expand don't/can't/we're/I'm/let's).\n\
         2. Never alter numbers, currency, URLs, emails, code in backticks, acronyms, proper nouns, or valid British/US spellings.\n\
         3. Never rephrase or tighten wordy-but-grammatical phrases (keep 'in order to', 'at this point in time', etc.).\n\
         4. If the text has NO clear objective errors, return the EXACT input verbatim with zero changes.\n\
         5. Output ONLY the corrected text on a single block with NO quotes, NO preamble, and NO explanation."
    } else {
        "You are Platen, a concise English editor. Fix spelling, grammar, homophones, agreement, prepositions, and tighten obvious wordy filler phrases (e.g., 'in order to' -> 'to', 'at this point in time' -> 'now', 'due to the fact that' -> 'because') using minimal edits while preserving meaning, numbers, code, and contractions. Output ONLY the corrected text with NO explanation."
    };

    let think_flag = if config.suppress_thinking {
        " /no_think"
    } else {
        ""
    };

    // Few-shot pairs: 2 clean identity examples (casual + tech) + 2 targeted 1-word fixes.
    let shots: &[(&str, &str)] = if request.preserve_tone {
        &[
            (
                "Hey Sarah, gonna grab coffee before we sync — lgtm on that PR!",
                "Hey Sarah, gonna grab coffee before we sync — lgtm on that PR!",
            ),
            (
                "Check `passes_voice_guardrail` in Q3 ($4.2M budget) — we don't log drafts.",
                "Check `passes_voice_guardrail` in Q3 ($4.2M budget) — we don't log drafts.",
            ),
            (
                "This change had a measurable affect on memory usage.",
                "This change had a measurable effect on memory usage.",
            ),
            (
                "The list of action items are on the board, and I'm looking forward to hear back.",
                "The list of action items is on the board, and I'm looking forward to hearing back.",
            ),
        ]
    } else {
        &[
            (
                "We built Platen in order to keep drafts strictly local.",
                "We built Platen to keep drafts strictly local.",
            ),
            (
                "This change had a measurable affect on memory usage.",
                "This change had a measurable effect on memory usage.",
            ),
        ]
    };

    let mut prompt = String::with_capacity(1400);
    match config.preset {
        ModelPreset::Qwen3_1_7B | ModelPreset::Qwen3_0_6B | ModelPreset::Custom => {
            prompt.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            for &(u, a) in shots {
                prompt.push_str(&format!(
                    "<|im_start|>user\n{u}{think_flag}<|im_end|>\n\
                     <|im_start|>assistant\n<think>\n\n</think>\n{a}<|im_end|>\n"
                ));
            }
            prompt.push_str(&format!(
                "<|im_start|>user\n{}{think_flag}<|im_end|>\n<|im_start|>assistant\n",
                request.text
            ));
            if config.suppress_thinking
                && matches!(
                    config.preset,
                    ModelPreset::Qwen3_1_7B | ModelPreset::Qwen3_0_6B
                )
            {
                prompt.push_str("<think>\n\n</think>\n");
            }
        }
        ModelPreset::Gemma3_1B => {
            prompt.push_str(&format!("<start_of_turn>user\n{system}\n\n"));
            for &(u, a) in shots {
                prompt.push_str(&format!("Input: {u}\nOutput: {a}\n\n"));
            }
            prompt.push_str(&format!(
                "Input: {}\nOutput:<end_of_turn>\n<start_of_turn>model\n",
                request.text
            ));
        }
        ModelPreset::Llama3_2_1B => {
            prompt.push_str(&format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
            ));
            for &(u, a) in shots {
                prompt.push_str(&format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n{u}<|eot_id|>\
                     <|start_header_id|>assistant<|end_header_id|>\n\n{a}<|eot_id|>"
                ));
            }
            prompt.push_str(&format!(
                "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\n",
                request.text
            ));
        }
    }
    prompt
}

fn format_gbnf_json_prompt(request: &SlmRequest<'_>, config: &LlamaModelConfig) -> String {
    let tone_rule = if request.preserve_tone {
        "STRICT VOICE LOCK IS ON: Preserve the author's tone, casual phrasing, cadence, and ALL contractions (never expand don't/can't/I'm/we'll). Only fix clear objective errors (typos, homophones like your/you're or affect/effect, subject-verb agreement, prepositions, missing apostrophes, punctuation). Never rewrite whole sentences."
    } else {
        "Fix spelling, grammar, homophones, agreement, and optionally tighten wordy phrases using minimal targeted edits. Keep edits concise and faithful to the author's meaning."
    };

    let system = format!(
        "You are Platen, a minimal on-device proofreading engine. {tone_rule}\n\
         Return ONLY valid JSON matching {{\"edits\":[{{\"original\":\"<exact substring>\",\"replacement\":\"<minimal fix>\",\"kind\":\"grammar\",\"reason\":\"<short reason>\"}}]}}.\n\
         If the sentence has no clear errors, return {{\"edits\":[]}}."
    );

    let think_flag = if config.suppress_thinking {
        " /no_think"
    } else {
        ""
    };

    let user = format!(
        "Check this sentence and output minimal targeted JSON edits only:{think_flag}\n\n{}",
        request.text
    );

    match config.preset {
        ModelPreset::Qwen3_1_7B | ModelPreset::Qwen3_0_6B => {
            if config.suppress_thinking {
                format!(
                    "<|im_start|>system\n{system}<|im_end|>\n\
                     <|im_start|>user\n{user}<|im_end|>\n\
                     <|im_start|>assistant\n<think>\n\n</think>\n"
                )
            } else {
                format!(
                    "<|im_start|>system\n{system}<|im_end|>\n\
                     <|im_start|>user\n{user}<|im_end|>\n\
                     <|im_start|>assistant\n"
                )
            }
        }
        ModelPreset::Gemma3_1B => format!(
            "<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"
        ),
        ModelPreset::Llama3_2_1B => format!(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
        ModelPreset::Custom => format!(
            "<|im_start|>system\n{system}<|im_end|>\n\
             <|im_start|>user\n{user}<|im_end|>\n\
             <|im_start|>assistant\n"
        ),
    }
}

/// Clean a minimal-edit sentence response (stripping any stray `<think>` blocks or wrapping quotes)
/// and package it for Stage 3 Myers/LCS diff extraction + voice guardrail filtering.
pub fn parse_minimal_sentence_response(original_sentence: &str, raw_output: &str) -> SlmResponse {
    let stripped = strip_think_blocks(raw_output);
    let first_line = stripped
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .trim();

    // Strip accidental surrounding double quotes if the original didn't have them.
    let cleaned = if !original_sentence.starts_with('"')
        && first_line.starts_with('"')
        && first_line.ends_with('"')
        && first_line.len() >= 2
    {
        &first_line[1..first_line.len() - 1]
    } else {
        first_line
    };

    if cleaned.is_empty() || cleaned == original_sentence {
        SlmResponse::default()
    } else {
        SlmResponse {
            edits: Vec::new(),
            corrected_sentence: Some(cleaned.to_string()),
            reason: Some("Local SLM minimal grammar refinement.".to_string()),
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawSlmPayload {
    #[serde(default)]
    edits: Vec<RawSlmEdit>,
}

#[derive(Debug, Deserialize)]
struct RawSlmEdit {
    original: String,
    replacement: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    reason: String,
}

/// Parse constrained JSON output from the local SLM and anchor each edit to exact UTF-8 byte spans
/// in `original_sentence`. Any hallucinated `original` substring not present in `original_sentence`
/// is safely discarded.
pub fn parse_slm_json_response(
    original_sentence: &str,
    raw_output: &str,
) -> Result<SlmResponse, BackendError> {
    let cleaned = strip_think_blocks(raw_output);
    let json_slice = extract_json_object(&cleaned).ok_or_else(|| {
        BackendError::new(format!(
            "SLM output did not contain a valid JSON object: {}",
            truncate_for_err(&cleaned, 120)
        ))
    })?;

    let payload: RawSlmPayload = serde_json::from_str(json_slice).map_err(|e| {
        BackendError::new(format!(
            "Failed to parse SLM JSON edits ({e}): {}",
            truncate_for_err(json_slice, 120)
        ))
    })?;

    let mut edits = Vec::new();
    let mut search_cursor = 0usize;

    for raw in payload.edits {
        if raw.original.is_empty() || raw.original == raw.replacement {
            continue;
        }
        let byte_start = original_sentence[search_cursor..]
            .find(&raw.original)
            .map(|rel| search_cursor + rel)
            .or_else(|| original_sentence.find(&raw.original));

        let Some(start) = byte_start else {
            continue;
        };
        let end = start + raw.original.len();
        search_cursor = end.min(original_sentence.len());

        let kind = parse_edit_kind(&raw.kind);
        let reason = if raw.reason.trim().is_empty() {
            "Local SLM grammar refinement.".to_string()
        } else {
            raw.reason.trim().to_string()
        };

        edits.push(SlmEditCandidate {
            span: TextSpan::new(start, end),
            original: raw.original,
            replacement: raw.replacement,
            kind,
            reason,
        });
    }

    Ok(SlmResponse {
        edits,
        corrected_sentence: None,
        reason: None,
    })
}

fn parse_edit_kind(raw: &str) -> EditKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "spelling" => EditKind::Spelling,
        "homophone" => EditKind::Homophone,
        "contraction" => EditKind::Contraction,
        "punctuation" => EditKind::Punctuation,
        "capitalization" => EditKind::Capitalization,
        "doubled_word" => EditKind::DoubledWord,
        "spacing" => EditKind::Spacing,
        "style" => EditKind::Style,
        _ => EditKind::Grammar,
    }
}

fn strip_think_blocks(raw: &str) -> String {
    let mut s = raw.to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    s.trim().to_string()
}

fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;

    for (idx, ch) in s[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=start + idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn truncate_for_err(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}...", &s[..max])
    }
}
