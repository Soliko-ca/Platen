//! Stage 1 — Ultra-Fast Deterministic Rust Rule Engine (<5 ms, <20 MB RAM, zero hallucination).
//!
//! Runs continuously on every keystroke with zero weights and near-zero false positives:
//! - Exact typo dictionary & precision-first SymSpell distance-1 fallback
//! - Missing apostrophes in contractions (preserving casual user tone)
//! - Doubled consecutive words ("the the" -> "the")
//! - Standalone lowercase pronoun "i" & contractions ("i'm" -> "I'm")
//! - Contextual homophones & phrase grammar ("you're schedule" -> "your schedule", "could of" -> "could have", "a/an")
//! - High-precision subject-verb & tense agreement ("we was", "he don't", "we discuss yesterday")
//! - Whitespace & punctuation cleanup (double spaces, space before punctuation, sentence caps)
//! - Opt-in clarity/style nudges (ONLY surfaced when `preserve_tone == false`)

use std::collections::HashSet;

use crate::dictionary::Lexicon;
use crate::tokenizer::{
    ends_with_abbreviation, find_protected_spans, match_casing, tokenize, Token, TokenKind,
};
use crate::types::{CheckOptions, Diagnostic, DiagnosticSource, EditKind, Severity, TextSpan};

/// Contractions missing an apostrophe (`lowercase -> corrected`).
const MISSING_APOSTROPHE: &[(&str, &str)] = &[
    ("dont", "don't"),
    ("cant", "can't"),
    ("wont", "won't"),
    ("didnt", "didn't"),
    ("doesnt", "doesn't"),
    ("isnt", "isn't"),
    ("arent", "aren't"),
    ("wasnt", "wasn't"),
    ("werent", "weren't"),
    ("havent", "haven't"),
    ("hasnt", "hasn't"),
    ("hadnt", "hadn't"),
    ("wouldnt", "wouldn't"),
    ("couldnt", "couldn't"),
    ("shouldnt", "shouldn't"),
    ("youre", "you're"),
    ("theyre", "they're"),
    ("weve", "we've"),
    ("theyve", "they've"),
    ("youve", "you've"),
    ("ive", "I've"),
    ("im", "I'm"),
    ("thats", "that's"),
    ("whats", "what's"),
    ("heres", "here's"),
    ("theres", "there's"),
    ("whos", "who's"),
    ("wheres", "where's"),
    ("shouldve", "should've"),
    ("couldve", "could've"),
    ("wouldve", "would've"),
    ("mightve", "might've"),
    ("mustve", "must've"),
];

/// High-confidence nouns that after "you're" almost certainly indicate "your".
const POSSESSED_NOUNS: &[&str] = &[
    "schedule",
    "calendar",
    "team",
    "email",
    "message",
    "draft",
    "note",
    "notes",
    "memo",
    "time",
    "feedback",
    "reply",
    "response",
    "availability",
    "help",
    "support",
    "project",
    "proposal",
    "plan",
    "plans",
    "product",
    "company",
    "work",
    "paper",
    "document",
    "doc",
    "report",
    "deck",
    "slides",
    "thoughts",
    "ideas",
    "opinion",
    "question",
    "questions",
    "update",
    "updates",
    "goal",
    "goals",
    "roadmap",
    "budget",
    "quote",
    "price",
    "rate",
    "account",
    "profile",
    "phone",
    "laptop",
    "computer",
    "browser",
    "app",
    "results",
    "findings",
    "data",
    "approach",
    "voice",
    "tone",
    "style",
    "writing",
    "name",
    "address",
    "link",
    "file",
    "files",
    "inbox",
    "meeting",
    "call",
    "demo",
    "side",
    "end",
    "part",
    "turn",
    "choice",
    "decision",
    "priority",
    "priorities",
    "timeline",
    "deadline",
    "attention",
    "patience",
    "review",
    "input",
    "perspective",
    "request",
    "offer",
    "permission",
    "privacy",
];

/// High-confidence predicates that after "your" indicate "you're".
const YOURE_PREDICATES: &[&str] = &[
    "welcome",
    "right",
    "wrong",
    "going",
    "doing",
    "looking",
    "working",
    "making",
    "getting",
    "trying",
    "saying",
    "thinking",
    "planning",
    "hoping",
    "building",
    "shipping",
    "sending",
    "writing",
    "reading",
    "running",
    "using",
    "seeing",
    "finding",
    "feeling",
    "free",
    "available",
    "interested",
    "ready",
    "sure",
    "able",
    "happy",
    "glad",
    "busy",
    "here",
    "there",
    "still",
    "already",
    "almost",
    "probably",
    "definitely",
    "always",
    "never",
];

/// High-precision multi-word grammar & homophone phrase rules (`pattern -> (replacement, kind, message, rule_id)`).
struct PhraseRule {
    tokens: &'static [&'static str],
    replacement: &'static str,
    kind: EditKind,
    severity: Severity,
    message: &'static str,
    rule_id: &'static str,
    requires_tone_unlocked: bool,
}

const PHRASE_RULES: &[PhraseRule] = &[
    // Modal + "of" -> "have"
    PhraseRule {
        tokens: &["could", "of"],
        replacement: "could have",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use \"could have\" instead of \"could of\".",
        rule_id: "grammar.modal_of",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["would", "of"],
        replacement: "would have",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use \"would have\" instead of \"would of\".",
        rule_id: "grammar.modal_of",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["should", "of"],
        replacement: "should have",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use \"should have\" instead of \"should of\".",
        rule_id: "grammar.modal_of",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["must", "of"],
        replacement: "must have",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use \"must have\" instead of \"must of\".",
        rule_id: "grammar.modal_of",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["might", "of"],
        replacement: "might have",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use \"might have\" instead of \"might of\".",
        rule_id: "grammar.modal_of",
        requires_tone_unlocked: false,
    },
    // Subject-verb & tense agreement
    PhraseRule {
        tokens: &["we", "was"],
        replacement: "we were",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: use \"we were\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["they", "was"],
        replacement: "they were",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: use \"they were\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["you", "was"],
        replacement: "you were",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: use \"you were\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["he", "don't"],
        replacement: "he doesn't",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: use \"he doesn't\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["she", "don't"],
        replacement: "she doesn't",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: use \"she doesn't\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["it", "don't"],
        replacement: "it doesn't",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: use \"it doesn't\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["there", "is", "many"],
        replacement: "there are many",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Plural agreement: use \"there are many\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["there", "is", "several"],
        replacement: "there are several",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Plural agreement: use \"there are several\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["the", "results", "shows"],
        replacement: "the results show",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: plural \"results\" takes \"show\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["the", "findings", "shows"],
        replacement: "the findings show",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: plural \"findings\" takes \"show\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["our", "metrics", "shows"],
        replacement: "our metrics show",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Subject-verb agreement: plural \"metrics\" takes \"show\".",
        rule_id: "grammar.subject_verb",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["we", "discuss", "yesterday"],
        replacement: "we discussed yesterday",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Past tense mismatch with \"yesterday\": use \"discussed\".",
        rule_id: "grammar.tense",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["has", "went"],
        replacement: "has gone",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use past participle \"has gone\".",
        rule_id: "grammar.participle",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["have", "went"],
        replacement: "have gone",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use past participle \"have gone\".",
        rule_id: "grammar.participle",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["was", "wrote"],
        replacement: "was written",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use past participle \"was written\".",
        rule_id: "grammar.participle",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["did", "went"],
        replacement: "went",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Redundant auxiliary: use \"went\" (or \"did go\").",
        rule_id: "grammar.auxiliary",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["didn't", "went"],
        replacement: "didn't go",
        kind: EditKind::Grammar,
        severity: Severity::Error,
        message: "Use base verb after \"didn't\": \"didn't go\".",
        rule_id: "grammar.auxiliary",
        requires_tone_unlocked: false,
    },
    // Contextual "lets" -> "let's"
    PhraseRule {
        tokens: &["lets", "make"],
        replacement: "let's make",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe in contraction \"let's\".",
        rule_id: "contraction.lets",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["lets", "meet"],
        replacement: "let's meet",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe in contraction \"let's\".",
        rule_id: "contraction.lets",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["lets", "go"],
        replacement: "let's go",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe in contraction \"let's\".",
        rule_id: "contraction.lets",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["lets", "sync"],
        replacement: "let's sync",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe in contraction \"let's\".",
        rule_id: "contraction.lets",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["lets", "chat"],
        replacement: "let's chat",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe in contraction \"let's\".",
        rule_id: "contraction.lets",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["lets", "connect"],
        replacement: "let's connect",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe in contraction \"let's\".",
        rule_id: "contraction.lets",
        requires_tone_unlocked: false,
    },
    // Contextual "their / there / they're" & "its / it's"
    PhraseRule {
        tokens: &["their", "is"],
        replacement: "there is",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Homophone: use \"there is\".",
        rule_id: "grammar.homophone.their_there",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["their", "are"],
        replacement: "there are",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Homophone: use \"there are\".",
        rule_id: "grammar.homophone.their_there",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["their", "was"],
        replacement: "there was",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Homophone: use \"there was\".",
        rule_id: "grammar.homophone.their_there",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["their", "were"],
        replacement: "there were",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Homophone: use \"there were\".",
        rule_id: "grammar.homophone.their_there",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["their", "going"],
        replacement: "they're going",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Homophone: use \"they're going\".",
        rule_id: "grammar.homophone.their_theyre",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["their", "working"],
        replacement: "they're working",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Homophone: use \"they're working\".",
        rule_id: "grammar.homophone.their_theyre",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["its", "been"],
        replacement: "it's been",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe: \"it's been\" (it has been).",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["its", "going"],
        replacement: "it's going",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe: \"it's going\" (it is going).",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["its", "important"],
        replacement: "it's important",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe: \"it's important\".",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["its", "great"],
        replacement: "it's great",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe: \"it's great\".",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["its", "ready"],
        replacement: "it's ready",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe: \"it's ready\".",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["its", "clear"],
        replacement: "it's clear",
        kind: EditKind::Contraction,
        severity: Severity::Error,
        message: "Missing apostrophe: \"it's clear\".",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["it's", "own"],
        replacement: "its own",
        kind: EditKind::Homophone,
        severity: Severity::Error,
        message: "Possessive \"its\" does not take an apostrophe.",
        rule_id: "grammar.homophone.its",
        requires_tone_unlocked: false,
    },
    PhraseRule {
        tokens: &["then", "expected"],
        replacement: "than expected",
        kind: EditKind::Homophone,
        severity: Severity::Warning,
        message: "Comparison uses \"than expected\".",
        rule_id: "grammar.homophone.then_than",
        requires_tone_unlocked: false,
    },
    // Opt-in clarity & wordiness nudges (ONLY shown when Preserve My Tone is OFF)
    PhraseRule {
        tokens: &["in", "order", "to"],
        replacement: "to",
        kind: EditKind::Style,
        severity: Severity::Suggestion,
        message: "Conciseness: \"in order to\" can be shortened to \"to\".",
        rule_id: "style.concise",
        requires_tone_unlocked: true,
    },
    PhraseRule {
        tokens: &["at", "this", "point", "in", "time"],
        replacement: "now",
        kind: EditKind::Style,
        severity: Severity::Suggestion,
        message: "Conciseness: \"at this point in time\" can be shortened to \"now\".",
        rule_id: "style.concise",
        requires_tone_unlocked: true,
    },
    PhraseRule {
        tokens: &["due", "to", "the", "fact", "that"],
        replacement: "because",
        kind: EditKind::Style,
        severity: Severity::Suggestion,
        message: "Conciseness: replace with \"because\".",
        rule_id: "style.concise",
        requires_tone_unlocked: true,
    },
    // Note: "for the purpose of" before gerunds ("measuring") cannot blindly become "to",
    // so leave gerund phrases for Stage 2 SLM and only keep unambiguous adverbial phrases.
    PhraseRule {
        tokens: &["in", "the", "event", "that"],
        replacement: "if",
        kind: EditKind::Style,
        severity: Severity::Suggestion,
        message: "Conciseness: replace with \"if\".",
        rule_id: "style.concise",
        requires_tone_unlocked: true,
    },
    PhraseRule {
        tokens: &["very", "unique"],
        replacement: "unique",
        kind: EditKind::Style,
        severity: Severity::Suggestion,
        message: "\"Unique\" is absolute; consider dropping \"very\".",
        rule_id: "style.redundant_modifier",
        requires_tone_unlocked: true,
    },
];

/// Run all Stage 1 deterministic rules over `text` and return raw diagnostics (sorted by span).
pub fn run_stage1_rules(text: &str, options: &CheckOptions) -> Vec<Diagnostic> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let lexicon = Lexicon::global();
    let personal_dict: HashSet<String> = options
        .personal_dictionary
        .iter()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let protected = find_protected_spans(text);
    let tokens = tokenize(text);
    let mut out = Vec::new();

    // Index of word tokens for fast neighbor & phrase matching.
    let word_indices: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| t.kind == TokenKind::Word)
        .map(|(idx, _)| idx)
        .collect();

    // 1. Whitespace & punctuation spacing rules.
    check_spacing_and_punctuation(text, &tokens, &protected, &mut out);

    // 2. Sentence-initial capitalization.
    check_sentence_capitalization(text, &tokens, &protected, &mut out);

    // 3. Multi-word phrase rules (modal "of", agreement, contextual homophones, optional style).
    check_phrase_rules(text, &tokens, &word_indices, &protected, options, &mut out);

    // 4. Contextual pair rules ("you're <noun>", "your <predicate>", "there <noun>", "a/an", doubled words).
    check_word_pair_rules(text, &tokens, &word_indices, &protected, &mut out);

    // 5. Single-word rules (lowercase "i", missing apostrophe contractions, exact typos, SymSpell).
    check_single_word_rules(
        text,
        &tokens,
        &word_indices,
        &protected,
        lexicon,
        &personal_dict,
        &mut out,
    );

    out.sort_by_key(|d| (d.span.start, d.span.end));
    out
}

/// Heuristic: does this sentence contain semantic homophones, preposition traps, or long-range
/// agreement structures that benefit from selective Stage 2 local SLM checking?
pub fn needs_selective_stage2(text: &str, stage1_diags: &[Diagnostic]) -> bool {
    if text.split_whitespace().count() < 4 {
        return false;
    }
    if !stage1_diags.is_empty() {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    let padded = format!(" {lower} ");

    // 1. Semantic homophones & real-word confusables that rules cannot disambiguate reliably.
    const HOMOPHONE_CUES: &[&str] = &[
        " your ",
        " you're ",
        " their ",
        " there ",
        " they're ",
        " its ",
        " it's ",
        " affect ",
        " effect ",
        " then ",
        " than ",
        " accept ",
        " except ",
        " who's ",
        " whose ",
        " loose ",
        " lose ",
        " advice ",
        " advise ",
        " principal ",
        " principle ",
        " complement ",
        " compliment ",
        " stationary ",
        " stationery ",
        " ensure ",
        " insure ",
        " fewer ",
        " less ",
        " weather ",
        " whether ",
        " quiet ",
        " quite ",
        " passed ",
        " past ",
        " cite ",
        " site ",
        " brake ",
        " break ",
        " form ",
        " manger ",
        " trail ",
        " causal ",
        " statue ",
    ];
    if HOMOPHONE_CUES.iter().any(|cue| padded.contains(cue)) {
        return true;
    }

    // 2. Syntactic / preposition / long-range subject-verb agreement & verb-form cues.
    const GRAMMAR_CUES: &[&str] = &[
        " forward to ",
        " good in ",
        " bad in ",
        " interested on ",
        " discussed about ",
        " suggested me ",
        " suggested him ",
        " suggested her ",
        " suggested us ",
        " thanks for ",
        " since ",
        " each of ",
        " neither of ",
        " either of ",
        " none of ",
        " one of the ",
        " list of ",
        " group of ",
        " number of ",
        " a lot of ",
        " between you and ",
        " didn't ",
        " doesn't ",
        " used to ",
        " informations",
        " feedbacks",
        " equipments",
        " advices",
        " she have ",
        " he have ",
        " it have ",
    ];
    GRAMMAR_CUES.iter().any(|cue| padded.contains(cue))
}

fn is_protected(span: TextSpan, protected: &[TextSpan]) -> bool {
    protected.iter().any(|p| p.overlaps(&span))
}

#[allow(clippy::too_many_arguments)]
fn make_diag(
    span: TextSpan,
    original: &str,
    replacement: String,
    kind: EditKind,
    severity: Severity,
    message: impl Into<String>,
    rule_id: impl Into<String>,
    confidence_bps: u16,
) -> Diagnostic {
    let rule_id = rule_id.into();
    let id = format!("s1:{}:{}:{}", span.start, span.end, rule_id);
    Diagnostic {
        id,
        span,
        original: original.to_string(),
        replacement,
        kind,
        severity,
        message: message.into(),
        rule_id,
        source: DiagnosticSource::Stage1Rules,
        confidence_bps,
    }
}

fn check_spacing_and_punctuation(
    text: &str,
    tokens: &[Token<'_>],
    protected: &[TextSpan],
    out: &mut Vec<Diagnostic>,
) {
    for (idx, tok) in tokens.iter().enumerate() {
        if is_protected(tok.span, protected) {
            continue;
        }
        // Multiple spaces between tokens on the same line (preserve leading indentation).
        if tok.kind == TokenKind::Whitespace
            && !tok.text.contains('\n')
            && tok.text.len() > 1
            && tok.text.chars().all(|c| c == ' ')
            && idx > 0
            && idx + 1 < tokens.len()
            && tokens[idx - 1].kind != TokenKind::Whitespace
        {
            out.push(make_diag(
                tok.span,
                tok.text,
                " ".to_string(),
                EditKind::Spacing,
                Severity::Warning,
                "Extra space between words.",
                "spacing.double_space",
                980,
            ));
        }

        // Stray space right before closing sentence/clause punctuation: "hello ," -> "hello,"
        if tok.kind == TokenKind::Punctuation
            && matches!(tok.text, "," | "." | "!" | "?" | ";" | ":")
            && idx >= 2
            && tokens[idx - 1].kind == TokenKind::Whitespace
            && !tokens[idx - 1].text.contains('\n')
            && matches!(tokens[idx - 2].kind, TokenKind::Word | TokenKind::Number)
        {
            let span = TextSpan::new(tokens[idx - 1].span.start, tok.span.end);
            if !is_protected(span, protected) {
                out.push(make_diag(
                    span,
                    &text[span.start..span.end],
                    tok.text.to_string(),
                    EditKind::Punctuation,
                    Severity::Warning,
                    format!("Remove space before \"{}\".", tok.text),
                    "punctuation.space_before",
                    960,
                ));
            }
        }
    }
}

fn check_sentence_capitalization(
    text: &str,
    tokens: &[Token<'_>],
    protected: &[TextSpan],
    out: &mut Vec<Diagnostic>,
) {
    let mut expect_cap = false;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind == TokenKind::Whitespace {
            continue;
        }
        if tok.kind == TokenKind::Punctuation && matches!(tok.text, "." | "!" | "?") {
            // Check not an abbreviation like e.g. or Dr. or ellipsis `...`.
            let prev_is_dot = idx > 0 && tokens[idx - 1].text == ".";
            let next_is_dot = idx + 1 < tokens.len() && tokens[idx + 1].text == ".";
            if !prev_is_dot && !next_is_dot && !ends_with_abbreviation(&text[..tok.span.end]) {
                expect_cap = true;
            }
            continue;
        }
        if expect_cap {
            if tok.kind == TokenKind::Word
                && !is_protected(tok.span, protected)
                && tok.text.chars().next().is_some_and(|c| c.is_ascii_lowercase())
                && !tok.text.contains('_')
                && tok.text.len() >= 2
            {
                // Require at least one whitespace token between the sentence terminator and this word
                // (avoids flagging file extensions like `foo.rs` or domains like `platen.dev`).
                let preceded_by_space = idx > 0 && tokens[idx - 1].kind == TokenKind::Whitespace;
                if preceded_by_space {
                    let mut chars = tok.text.chars();
                    if let Some(first) = chars.next() {
                        let rep = format!("{}{}", first.to_ascii_uppercase(), chars.as_str());
                        out.push(make_diag(
                            tok.span,
                            tok.text,
                            rep,
                            EditKind::Capitalization,
                            Severity::Warning,
                            "Capitalize the start of the sentence.",
                            "capitalization.sentence_start",
                            920,
                        ));
                    }
                }
            }
            expect_cap = false;
        }
    }
}

fn check_phrase_rules(
    text: &str,
    tokens: &[Token<'_>],
    word_indices: &[usize],
    protected: &[TextSpan],
    options: &CheckOptions,
    out: &mut Vec<Diagnostic>,
) {
    let lower_words: Vec<String> = word_indices
        .iter()
        .map(|&idx| normalize_apostrophe(tokens[idx].text).to_ascii_lowercase())
        .collect();

    for rule in PHRASE_RULES {
        if rule.requires_tone_unlocked && options.preserve_tone {
            continue;
        }
        let n = rule.tokens.len();
        if word_indices.len() < n {
            continue;
        }
        for w_pos in 0..=word_indices.len() - n {
            let mut matched = true;
            for k in 0..n {
                if lower_words[w_pos + k] != rule.tokens[k] {
                    matched = false;
                    break;
                }
                // Ensure consecutive words are separated only by horizontal whitespace (no punctuation/newlines).
                if k + 1 < n {
                    let t_a = word_indices[w_pos + k];
                    let t_b = word_indices[w_pos + k + 1];
                    if t_b != t_a + 2
                        || tokens[t_a + 1].kind != TokenKind::Whitespace
                        || tokens[t_a + 1].text.contains('\n')
                    {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                let first_tok = tokens[word_indices[w_pos]];
                let last_tok = tokens[word_indices[w_pos + n - 1]];
                let span = TextSpan::new(first_tok.span.start, last_tok.span.end);
                if is_protected(span, protected) {
                    continue;
                }
                let orig = &text[span.start..span.end];
                let rep = match_casing(first_tok.text, rule.replacement);
                if rep != orig {
                    out.push(make_diag(
                        span,
                        orig,
                        rep,
                        rule.kind,
                        rule.severity,
                        rule.message,
                        rule.rule_id,
                        if rule.requires_tone_unlocked { 820 } else { 950 },
                    ));
                }
            }
        }
    }
}

fn check_word_pair_rules(
    text: &str,
    tokens: &[Token<'_>],
    word_indices: &[usize],
    protected: &[TextSpan],
    out: &mut Vec<Diagnostic>,
) {
    if word_indices.len() < 2 {
        return;
    }

    for pair in word_indices.windows(2) {
        let idx_a = pair[0];
        let idx_b = pair[1];
        // Must be directly separated by single horizontal whitespace token (no punctuation between).
        if idx_b != idx_a + 2
            || tokens[idx_a + 1].kind != TokenKind::Whitespace
            || tokens[idx_a + 1].text.contains('\n')
        {
            continue;
        }
        let tok_a = tokens[idx_a];
        let tok_b = tokens[idx_b];
        let pair_span = TextSpan::new(tok_a.span.start, tok_b.span.end);
        if is_protected(pair_span, protected) {
            continue;
        }

        let a_low = normalize_apostrophe(tok_a.text).to_ascii_lowercase();
        let b_low = normalize_apostrophe(tok_b.text).to_ascii_lowercase();

        // 1. Doubled consecutive words ("the the" -> "the").
        if a_low == b_low && !matches!(a_low.as_str(), "had" | "that" | "very" | "ha" | "no" | "yes") {
            out.push(make_diag(
                pair_span,
                &text[pair_span.start..pair_span.end],
                tok_a.text.to_string(),
                EditKind::DoubledWord,
                Severity::Error,
                format!("Repeated word \"{}\".", tok_a.text),
                "grammar.doubled_word",
                970,
            ));
            continue;
        }

        // 2. "you're <possessed_noun>" -> "your <possessed_noun>"
        if a_low == "you're" && POSSESSED_NOUNS.contains(&b_low.as_str()) {
            let rep = match_casing(tok_a.text, "your");
            out.push(make_diag(
                tok_a.span,
                tok_a.text,
                rep,
                EditKind::Homophone,
                Severity::Error,
                format!("Use possessive \"your\" before \"{}\".", tok_b.text),
                "grammar.homophone.your_youre",
                950,
            ));
            continue;
        }

        // 3. "your <predicate>" -> "you're <predicate>"
        if a_low == "your" && YOURE_PREDICATES.contains(&b_low.as_str()) {
            let rep = match_casing(tok_a.text, "you're");
            out.push(make_diag(
                tok_a.span,
                tok_a.text,
                rep,
                EditKind::Homophone,
                Severity::Error,
                format!("Use contraction \"you're\" before \"{}\".", tok_b.text),
                "grammar.homophone.your_youre",
                930,
            ));
            continue;
        }

        // 4. "there <possessed_noun>" -> "their <possessed_noun>" (when not preceded by "is/are/was/were")
        if a_low == "there" && POSSESSED_NOUNS.contains(&b_low.as_str()) {
            let prev_is_copula = idx_a >= 2
                && tokens[idx_a - 2].kind == TokenKind::Word
                && matches!(
                    tokens[idx_a - 2].text.to_ascii_lowercase().as_str(),
                    "is" | "are" | "was" | "were" | "be" | "been" | "out" | "over" | "hi" | "hello" | "hey"
                );
            if !prev_is_copula {
                let rep = match_casing(tok_a.text, "their");
                out.push(make_diag(
                    tok_a.span,
                    tok_a.text,
                    rep,
                    EditKind::Homophone,
                    Severity::Error,
                    format!("Use possessive \"their\" before \"{}\".", tok_b.text),
                    "grammar.homophone.there_their",
                    910,
                ));
                continue;
            }
        }

        // 5. Indefinite article "a" vs "an" agreement.
        if (a_low == "a" || a_low == "an") && b_low.len() >= 2 && b_low.is_ascii() {
            if let Some(expected) = expected_indefinite_article(tok_b.text, &b_low) {
                if expected != a_low {
                    let rep = match_casing(tok_a.text, expected);
                    out.push(make_diag(
                        tok_a.span,
                        tok_a.text,
                        rep,
                        EditKind::Grammar,
                        Severity::Error,
                        format!("Use \"{expected}\" before \"{}\".", tok_b.text),
                        "grammar.article_a_an",
                        940,
                    ));
                }
            }
        }
    }
}

fn check_single_word_rules(
    _text: &str,
    tokens: &[Token<'_>],
    word_indices: &[usize],
    protected: &[TextSpan],
    lexicon: &Lexicon,
    personal_dict: &HashSet<String>,
    out: &mut Vec<Diagnostic>,
) {
    for &idx in word_indices {
        let tok = tokens[idx];
        if is_protected(tok.span, protected) {
            continue;
        }
        // Skip code identifiers (`snake_case`, `camelCase`) and ALL-CAPS acronyms (`API`, `MVP`).
        if tok.text.contains('_') || is_camel_case(tok.text) || is_acronym(tok.text) {
            continue;
        }

        let norm = normalize_apostrophe(tok.text);
        let lower = norm.to_ascii_lowercase();

        if personal_dict.contains(&lower) {
            continue;
        }

        // 1. Lowercase pronoun "i" and contractions "i'm", "i've", "i'll", "i'd".
        if matches!(tok.text, "i" | "i'm" | "i've" | "i'll" | "i'd" | "i\u{2019}m" | "i\u{2019}ve" | "i\u{2019}ll" | "i\u{2019}d") {
            let mut chars = tok.text.chars();
            let _ = chars.next();
            let rep = format!("I{}", chars.as_str());
            out.push(make_diag(
                tok.span,
                tok.text,
                rep,
                EditKind::Capitalization,
                Severity::Error,
                "Capitalize the pronoun \"I\".",
                "capitalization.pronoun_i",
                990,
            ));
            continue;
        }

        // 2. Missing apostrophes in contractions.
        if let Some(&(_, fixed)) = MISSING_APOSTROPHE.iter().find(|&&(w, _)| w == lower) {
            // Avoid false positive on capitalized "Im" (e.g., Korean surname) unless sentence-initial.
            if lower == "im" && tok.text == "Im" && idx > 0 {
                continue;
            }
            let rep = if fixed.starts_with("I'") {
                fixed.to_string()
            } else {
                match_casing(tok.text, fixed)
            };
            out.push(make_diag(
                tok.span,
                tok.text,
                rep,
                EditKind::Contraction,
                Severity::Error,
                format!("Missing apostrophe in \"{fixed}\"."),
                "contraction.apostrophe",
                975,
            ));
            continue;
        }

        // 3. Exact unambiguous typo dictionary.
        if let Some(fixed) = lexicon.exact_typo(&lower) {
            let rep = match_casing(tok.text, fixed);
            if rep != tok.text {
                out.push(make_diag(
                    tok.span,
                    tok.text,
                    rep,
                    EditKind::Spelling,
                    Severity::Error,
                    format!("Spelling: \"{}\" → \"{}\".", tok.text, fixed),
                    "spelling.exact_typo",
                    970,
                ));
                continue;
            }
        }

        // 4. Precision-first SymSpell distance-1 fallback ONLY when Harper FST dictionary is disabled
        //    (`--no-default-features`). When `harper` is enabled, Harper's 100k+ FST dictionary
        //    handles open-vocabulary spellchecking without false-positiving common words like
        //    "world", "media", or "chance".
        #[cfg(not(feature = "harper"))]
        {
            let starts_upper = tok.text.chars().next().is_some_and(|c| c.is_uppercase());
            if !starts_upper && !tok.text.contains('\'') && !tok.text.contains('-') {
                if let Some((cand, conf)) = lexicon.suggest_symspell(&lower, personal_dict) {
                    let rep = match_casing(tok.text, cand);
                    if rep != tok.text {
                        out.push(make_diag(
                            tok.span,
                            tok.text,
                            rep,
                            EditKind::Spelling,
                            Severity::Error,
                            format!("Possible typo: \"{}\" → \"{}\".", tok.text, cand),
                            "spelling.symspell",
                            conf,
                        ));
                    }
                }
            }
        }
        #[cfg(feature = "harper")]
        let _ = (lexicon, personal_dict);
    }
}

fn normalize_apostrophe(s: &str) -> String {
    if s.contains('\u{2019}') {
        s.replace('\u{2019}', "'")
    } else {
        s.to_string()
    }
}

fn is_camel_case(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_lowercase() && chars.any(|c| c.is_uppercase())
}

fn is_acronym(s: &str) -> bool {
    s.len() >= 2 && s.chars().filter(|c| c.is_alphabetic()).all(|c| c.is_uppercase())
}

/// Determine whether `word` clearly takes `"a"` or `"an"`, returning `None` for ambiguous abbreviations/cases.
fn expected_indefinite_article(raw: &str, lower: &str) -> Option<&'static str> {
    // Evaluate the first component of hyphenated modifiers ("one-click", "hour-long", "user-facing").
    let head_raw = raw.split('-').next().unwrap_or(raw);
    let head = lower.split('-').next().unwrap_or(lower);
    // Skip ALL-CAPS acronyms (e.g. "an MVP", "a URL") to avoid pronunciation edge cases unless well-known.
    if is_acronym(head_raw) {
        return None;
    }
    // Silent 'h' words that take "an".
    const AN_EXCEPTIONS: &[&str] = &[
        "hour", "hours", "hourly", "honest", "honestly", "honesty", "honor", "honorable", "heir",
        "herb",
    ];
    if AN_EXCEPTIONS.iter().any(|&w| head == w || head.starts_with("hour")) {
        return Some("an");
    }
    // Vowel-initial words pronounced with consonant /j/ or /w/ sound that take "a".
    const A_EXCEPTIONS: &[&str] = &[
        "user",
        "users",
        "use",
        "used",
        "useful",
        "useless",
        "usual",
        "usually",
        "unique",
        "unit",
        "units",
        "unified",
        "uniform",
        "union",
        "university",
        "universal",
        "utility",
        "one",
        "once",
        "euro",
        "european",
        "ubiquitous",
        "ukulele",
    ];
    if A_EXCEPTIONS.contains(&head) {
        return Some("a");
    }
    // Skip words starting with `eu-`, `uni-`, `u` followed by tricky patterns we didn't enumerate.
    if head.starts_with("eu") || head.starts_with("uni") || head.starts_with("ut") {
        return None;
    }
    let first = head.bytes().next()?;
    if matches!(first, b'a' | b'e' | b'i' | b'o' | b'u') {
        Some("an")
    } else if first.is_ascii_alphabetic() {
        Some("a")
    } else {
        None
    }
}
