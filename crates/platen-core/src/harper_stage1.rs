//! Harper (`harper-core 3.2.0`, Apache-2.0) Stage 1 deterministic spellcheck & grammar adapter.
//!
//! Runs 100% locally in memory with zero network dependencies, converting Harper's Unicode
//! character spans (`Span<char>`) into Platen's UTF-8 byte spans while strictly respecting
//! protected spans (URLs, emails, code, acronyms) and Platen's "Preserve my tone" lock.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};

use harper_core::linting::{LintGroup, LintKind, Linter, Suggestion};
use harper_core::spell::{Dictionary, FstDictionary, MergedDictionary, MutableDictionary};
use harper_core::{Dialect, DictWordMetadata, Document};

use crate::guardrail::is_contraction_expansion;
use crate::tokenizer::find_protected_spans;
use crate::types::{CheckOptions, Diagnostic, DiagnosticSource, EditKind, Severity, TextSpan};

/// Modern technical, workplace, and casual chat terms that should never be flagged as typos.
const DEFAULT_TECH_AND_CHAT_WORDS: &[&str] = &[
    "Platen",
    "Tauri",
    "Qwen",
    "Qwen3",
    "Gemma",
    "Llama",
    "CoEdIT",
    "SymSpell",
    "Harper",
    "GGUF",
    "WASM",
    "ONNX",
    "UniFFI",
    "macOS",
    "iOS",
    "iMessage",
    "WhatsApp",
    "LinkedIn",
    "GitHub",
    "ChatGPT",
    "lgtm",
    "fyi",
    "tbh",
    "eod",
    "wfh",
    "asap",
    "btw",
    "tbd",
    "imo",
    "gonna",
    "wanna",
    "kinda",
    "gotta",
    "yep",
    "nope",
    "tokenization",
    "hyperparameter",
    "hyperparameters",
    "indemnification",
    "pLDDT",
    "SOC2",
    "EBITDA",
    "ARR",
    "NDA",
    "PR",
    "CLI",
    "SLM",
    "LLM",
    "GEC",
    "ERRANT",
    "JFLEG",
    "CWEB",
    "GLEU",
    "GBNF",
    "Sajad",
    "Clara",
    "Marcus",
    "Sarah",
    "hotfix",
    "redline",
    "redlines",
];

/// Harper rules disabled because they either clash with Platen's voice-preserving / precision-first
/// guardrails, duplicate a safer Platen rule, or emit upstream debug stdout in 3.2.0.
const DISABLED_HARPER_RULES: &[&str] = &[
    "AvoidContractions",
    "OxfordComma",
    "NoOxfordComma",
    "PassiveVoice",
    "SentenceCapitalization", // Handled by Platen's abbreviation-aware rule
    "RepeatedWords",          // Handled by Platen's doubled-word rule (exempts valid "had had" / "that that")
    "SplitWords",             // Avoids corrupting uncountable plurals like "informations" -> "in formations"
    "Spaces",                 // Handled by Platen's indentation-safe spacing rule
    "CompoundNouns",          // Avoids over-merging phrases like "under tone" -> "undertone"
    "ClosedCompounds",        // Avoids rewriting hyphenated terms like "over-corrections"
    "LookingForwardTo",       // Upstream harper-core 3.2.0 prints debug `gerund_form:` to stdout
    "BoringWords",
    "FillerWords",
    "LongSentences",
    "UnclosedQuotes",
    "OrthographicConsistency",
    "Readability",
];

fn base_dictionary() -> &'static Arc<MergedDictionary> {
    static DICT: OnceLock<Arc<MergedDictionary>> = OnceLock::new();
    DICT.get_or_init(|| {
        let mut merged = MergedDictionary::new();
        merged.add_dictionary(FstDictionary::curated());

        let mut custom = MutableDictionary::new();
        for &w in DEFAULT_TECH_AND_CHAT_WORDS {
            custom.append_word_str(w, DictWordMetadata::default());
        }
        merged.add_dictionary(Arc::new(custom));
        Arc::new(merged)
    })
}

fn default_linter() -> &'static Mutex<LintGroup> {
    static LINTER: OnceLock<Mutex<LintGroup>> = OnceLock::new();
    LINTER.get_or_init(|| {
        let mut group = LintGroup::new_curated(base_dictionary().clone(), Dialect::American);
        configure_harper_group(&mut group);
        Mutex::new(group)
    })
}

fn configure_harper_group(group: &mut LintGroup) {
    for &rule in DISABLED_HARPER_RULES {
        group.config.set_rule_enabled(rule, false);
    }
}

/// Run `harper-core` deterministic linting over `text` and convert accepted lints to `Diagnostic`.
pub fn run_harper_stage1(text: &str, options: &CheckOptions) -> Vec<Diagnostic> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let protected = find_protected_spans(text);
    let char_offsets = char_to_byte_offsets(text);
    let personal_lower: HashSet<String> = options
        .personal_dictionary
        .iter()
        .map(|w| w.to_ascii_lowercase())
        .collect();

    let lints = if options.personal_dictionary.is_empty() {
        let dict = base_dictionary();
        let doc = Document::new_plain_english(text, dict.as_ref());
        let Ok(mut guard) = default_linter().lock() else {
            return Vec::new();
        };
        guard.lint(&doc)
    } else {
        let mut merged = MergedDictionary::new();
        merged.add_dictionary(base_dictionary().clone());
        let mut user_dict = MutableDictionary::new();
        for w in &options.personal_dictionary {
            user_dict.append_word_str(w, DictWordMetadata::default());
        }
        merged.add_dictionary(Arc::new(user_dict));
        let dict = Arc::new(merged);
        let doc = Document::new_plain_english(text, dict.as_ref());
        let mut group = LintGroup::new_curated(dict, Dialect::American);
        configure_harper_group(&mut group);
        group.lint(&doc)
    };

    let mut out = Vec::with_capacity(lints.len());

    for lint in lints {
        if !lint_kind_allowed(lint.lint_kind, options.preserve_tone) {
            continue;
        }
        let Some(first_suggestion) = lint.suggestions.first() else {
            continue;
        };

        let Some(&start_b) = char_offsets.get(lint.span.start) else {
            continue;
        };
        let Some(&end_b) = char_offsets.get(lint.span.end) else {
            continue;
        };
        if start_b > end_b || end_b > text.len() {
            continue;
        }
        let span = TextSpan::new(start_b, end_b);

        if protected.iter().any(|p| p.overlaps(&span)) {
            continue;
        }

        let original = &text[span.start..span.end];
        if original.is_empty() {
            continue;
        }

        // Skip personal dictionary words, code identifiers, ALL-CAPS acronyms, dotted abbreviations/
        // domains (`Ph.D.`, `U.S.`, `Salon.com`), and any alphanumeric version/target token
        // containing digits (`v2`, `v0.1.161`, `rc1`, `aarch64-apple-darwin`).
        let orig_lower = original.to_ascii_lowercase();
        let surrounding_chunk = surrounding_non_ws_chunk(text, span);
        let chunk_trimmed = surrounding_chunk.trim_matches(|c: char| {
            matches!(c, '(' | ')' | '[' | ']' | '"' | '\'' | ',' | ';' | ':' | '!' | '?')
        });
        let has_internal_dot = chunk_trimmed
            .strip_suffix('.')
            .unwrap_or(chunk_trimmed)
            .contains('.');
        if personal_lower.contains(&orig_lower)
            || original.contains('_')
            || is_camel_case(original)
            || is_acronym(original)
            || has_internal_dot
            || surrounding_chunk.chars().any(|c| c.is_ascii_digit())
            || surrounding_chunk.matches('-').count() >= 2
        {
            continue;
        }

        // Never collapse valid English doubled words ("had had", "that that").
        if matches!(orig_lower.as_str(), "had had" | "that that") {
            continue;
        }

        // Precision guards for Harper's context-blind fuzzy `Spelling` linter:
        // - Never warp single-letter fragments (`there s` -> `there so`)
        // - Never flag mid-sentence proper nouns
        // - Never corrupt valid productive compounds/prefixes (`subword`, `hotfix`, `workpapers`)
        // - Never rewrite valid British/Canadian/Australian/Indian English spellings when tone is locked
        if matches!(lint.lint_kind, LintKind::Spelling) {
            if original.chars().count() <= 1 {
                continue;
            }
            if span.start > 0 && is_proper_noun_like(text, span) {
                continue;
            }
            if is_productive_compound(&orig_lower) {
                continue;
            }
            if options.preserve_tone && is_valid_other_english_dialect(&orig_lower) {
                continue;
            }
        }

        // Avoid opinionated mid-sentence brand capitalization (e.g. "markdown" -> "Markdown")
        // when tone is locked; sentence-initial caps and pronoun "I" are handled by Platen rules.
        if options.preserve_tone && matches!(lint.lint_kind, LintKind::Capitalization) {
            continue;
        }

        // Avoid altering valid UK/CA/AU spellings when tone is locked (covers non-Spelling lints too).
        if options.preserve_tone && is_valid_other_english_dialect(&orig_lower) {
            continue;
        }

        let replacement = match first_suggestion {
            Suggestion::ReplaceWith(chars) => chars.iter().collect::<String>(),
            Suggestion::Remove => String::new(),
            Suggestion::InsertAfter(chars) => {
                let mut s = original.to_string();
                s.extend(chars.iter());
                s
            }
        };

        if replacement == original {
            continue;
        }

        // Precision guard: never let Harper's spellchecker turn a non-apostrophe word into a
        // possessive (`informations` -> `information's`, `feedbacks` -> `feedback's`, `redlines` -> `redline's`),
        // and never warp an unfamiliar capitalized sentence-initial proper noun (`Chimamanda` -> `Command`,
        // edit distance >= 2) into an unrelated English word.
        if matches!(lint.lint_kind, LintKind::Spelling) {
            if !original.contains('\'')
                && (replacement.contains('\'') || replacement.contains('\u{2019}'))
            {
                continue;
            }
            let starts_upper = original.chars().next().is_some_and(|c| c.is_uppercase());
            if starts_upper
                && damerau_levenshtein(&orig_lower, &replacement.to_ascii_lowercase()) >= 2
            {
                continue;
            }
        }

        // Never expand casual contractions ("don't" -> "do not") when voice is locked.
        if options.preserve_tone && is_contraction_expansion(original, &replacement) {
            continue;
        }

        // Avoid empty deletion leaving double spaces behind when Remove targets a standalone word.
        let (final_span, final_orig, final_rep) =
            if matches!(first_suggestion, Suggestion::Remove)
                && span.end < text.len()
                && text.as_bytes()[span.end] == b' '
                && (span.start == 0 || text.as_bytes()[span.start - 1] == b' ')
            {
                let adj = TextSpan::new(span.start, span.end + 1);
                (adj, text[adj.start..adj.end].to_string(), String::new())
            } else {
                (span, original.to_string(), replacement)
            };

        let (kind, severity) = map_lint_kind(lint.lint_kind);
        let rule_tag = format!("harper.{}", lint.lint_kind.to_string_key().to_ascii_lowercase());
        let id = format!("h1:{}:{}:{}", final_span.start, final_span.end, rule_tag);

        let confidence_bps = confidence_for_lint(lint.lint_kind, &final_orig, &final_rep);

        out.push(Diagnostic {
            id,
            span: final_span,
            original: final_orig,
            replacement: final_rep,
            kind,
            severity,
            message: lint.message,
            rule_id: rule_tag,
            source: DiagnosticSource::Stage1Harper,
            confidence_bps,
        });
    }

    out.sort_by_key(|d| (d.span.start, d.span.end));
    out
}

fn char_to_byte_offsets(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(b, _)| b)
        .chain(std::iter::once(text.len()))
        .collect()
}

fn lint_kind_allowed(kind: LintKind, preserve_tone: bool) -> bool {
    if !preserve_tone {
        return !matches!(kind, LintKind::Regionalism);
    }
    matches!(
        kind,
        LintKind::Spelling
            | LintKind::Typo
            | LintKind::Grammar
            | LintKind::Agreement
            | LintKind::Punctuation
            | LintKind::Capitalization
            | LintKind::BoundaryError
            | LintKind::Repetition
            | LintKind::Eggcorn
            | LintKind::Malapropism
            | LintKind::WordOrder
    )
}

fn map_lint_kind(kind: LintKind) -> (EditKind, Severity) {
    match kind {
        LintKind::Spelling | LintKind::Typo => (EditKind::Spelling, Severity::Error),
        LintKind::Repetition => (EditKind::DoubledWord, Severity::Error),
        LintKind::Capitalization => (EditKind::Capitalization, Severity::Warning),
        LintKind::Punctuation | LintKind::BoundaryError => (EditKind::Punctuation, Severity::Warning),
        LintKind::Eggcorn | LintKind::Malapropism => (EditKind::Homophone, Severity::Error),
        LintKind::Grammar | LintKind::Agreement | LintKind::WordOrder => {
            (EditKind::Grammar, Severity::Error)
        }
        LintKind::Style
        | LintKind::Readability
        | LintKind::Redundancy
        | LintKind::Enhancement
        | LintKind::WordChoice
        | LintKind::Usage
        | LintKind::Formatting
        | LintKind::Regionalism
        | LintKind::Nonstandard
        | LintKind::Miscellaneous => (EditKind::Style, Severity::Suggestion),
    }
}

/// Confidence score (basis points, 0–1000) encoding our three-tier arbitration policy:
/// - `>= 900` (Tier 1A): deterministic structural/grammar rules — Stage 1 authoritative
/// - `800..900` (Tier 1B): Harper edit-distance-1 fuzzy spelling — Stage 2 arbitrates in context,
///   with Harper fallback if Stage 2 leaves the misspelled word untouched
/// - `< 800` (Tier 1C): Harper edit-distance >= 2 fuzzy spelling — Stage 2 arbitrates completely
///   when available (avoids context-blind ESL warps like `cigarrets` -> `garrets`)
fn confidence_for_lint(kind: LintKind, original: &str, replacement: &str) -> u16 {
    match kind {
        LintKind::Spelling => {
            let dist = damerau_levenshtein(
                &original.to_ascii_lowercase(),
                &replacement.to_ascii_lowercase(),
            );
            if dist <= 1 {
                840
            } else {
                760
            }
        }
        LintKind::Typo | LintKind::Repetition => 950,
        LintKind::Grammar | LintKind::Agreement | LintKind::Eggcorn | LintKind::Malapropism => 920,
        LintKind::Capitalization | LintKind::Punctuation | LintKind::BoundaryError => 900,
        _ => 830,
    }
}

/// Optimal string alignment (restricted Damerau-Levenshtein) distance for ASCII/Unicode chars.
fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut d = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in d.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = val;
        }
    }
    d[m][n]
}

fn is_camel_case(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_lowercase() && chars.any(|c| c.is_uppercase())
}

fn is_acronym(s: &str) -> bool {
    let alpha_count = s.chars().filter(|c| c.is_alphabetic()).count();
    alpha_count >= 2 && s.chars().filter(|c| c.is_alphabetic()).all(|c| c.is_uppercase())
}

fn is_proper_noun_like(text: &str, span: TextSpan) -> bool {
    let slice = &text[span.start..span.end];
    let Some(first) = slice.chars().next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    // Check if preceded by sentence-ending punctuation (if so, it's sentence-initial, not necessarily a proper noun).
    let before = text[..span.start].trim_end();
    !before.is_empty() && !before.ends_with(['.', '!', '?', '\n'])
}

fn surrounding_non_ws_chunk(text: &str, span: TextSpan) -> &str {
    let mut start = span.start;
    while start > 0 {
        let prev = text[..start].chars().next_back().unwrap();
        if prev.is_whitespace() {
            break;
        }
        start -= prev.len_utf8();
    }
    let mut end = span.end;
    while end < text.len() {
        let next = text[end..].chars().next().unwrap();
        if next.is_whitespace() {
            break;
        }
        end += next.len_utf8();
    }
    &text[start..end]
}

/// Detect productive English prefix+root or noun+noun compounds (e.g. `subword`, `hotfix`,
/// `workpapers`, `redlines`, `nonfluoridated`) using Harper's curated FST dictionary so the
/// spellchecker doesn't warp valid modern/technical compounds into unrelated words.
fn is_productive_compound(lower: &str) -> bool {
    if lower.len() < 6 || !lower.is_ascii() || !lower.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let fst = FstDictionary::curated();

    // 1. Standard productive prefix + known root word (length >= 4).
    const PREFIXES: &[&str] = &[
        "sub", "non", "over", "under", "pre", "post", "re", "un", "multi", "auto", "micro",
        "macro", "meta", "pseudo", "inter", "intra", "trans", "anti", "counter", "semi",
    ];
    for pre in PREFIXES {
        if let Some(rest) = lower.strip_prefix(pre) {
            if rest.len() >= 4 && fst.contains_word_str(rest) {
                return true;
            }
        }
    }

    // 2. Two known standalone words (>= 4 chars each) joined together (e.g. `work`+`papers`, `over`+`correction`).
    //    Requiring >= 4 chars per side avoids matching genuine typos like `per`+`sue` ("persue").
    if lower.len() >= 8 {
        for split_idx in 4..=(lower.len() - 4) {
            let left = &lower[..split_idx];
            let right = &lower[split_idx..];
            if fst.contains_word_str(left) && fst.contains_word_str(right) {
                return true;
            }
        }
    }
    false
}

/// Check Harper's full curated dictionary metadata to see whether `lower` is a valid word
/// in British, Canadian, Australian, or Indian English (so `paralysed`, `harbours`, `colour`,
/// `optimise`, `travelled`, etc. are never rewritten into American spelling when tone is locked).
fn is_valid_other_english_dialect(lower: &str) -> bool {
    let fst = FstDictionary::curated();
    if let Some(md) = fst.get_word_metadata_str(lower) {
        if md.dialects.is_dialect_enabled_strict(Dialect::British)
            || md.dialects.is_dialect_enabled_strict(Dialect::Canadian)
            || md.dialects.is_dialect_enabled_strict(Dialect::Australian)
            || md.dialects.is_dialect_enabled_strict(Dialect::Indian)
        {
            return true;
        }
    }
    matches!(
        lower,
        "colour"
            | "colours"
            | "coloured"
            | "behaviour"
            | "behaviours"
            | "favour"
            | "favours"
            | "favourite"
            | "honour"
            | "labour"
            | "neighbour"
            | "neighbourhood"
            | "optimise"
            | "optimised"
            | "optimising"
            | "organise"
            | "organised"
            | "organisation"
            | "realise"
            | "realised"
            | "analyse"
            | "analysed"
            | "paralysed"
            | "harbours"
            | "centre"
            | "centres"
            | "defence"
            | "licence"
            | "programme"
            | "travelled"
            | "travelling"
            | "cancelled"
            | "cancelling"
            | "grey"
    )
}
