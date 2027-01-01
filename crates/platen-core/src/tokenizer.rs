//! Fast zero-copy UTF-8 byte-span tokenizer for words, punctuation, and sentences.

use crate::types::TextSpan;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Word,
    Number,
    Whitespace,
    Punctuation,
    Symbol,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    pub text: &'a str,
    pub span: TextSpan,
    pub kind: TokenKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sentence<'a> {
    pub text: &'a str,
    pub span: TextSpan,
}

/// Tokenize input into exact UTF-8 byte spans while keeping contractions (e.g. `don't`, `we're`)
/// and hyphenated words intact as single word tokens, and skipping code/URL spans safely.
pub fn tokenize(text: &str) -> Vec<Token<'_>> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut tokens = Vec::with_capacity(len / 4 + 8);
    let mut i = 0;

    while i < len {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch.is_whitespace() {
            let start = i;
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(Token {
                text: &text[start..i],
                span: TextSpan::new(start, i),
                kind: TokenKind::Whitespace,
            });
            continue;
        }

        if ch.is_alphabetic() {
            let start = i;
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphanumeric() || c == '_' {
                    i += c.len_utf8();
                } else if (c == '\'' || c == '\u{2019}' || c == '-') && i + c.len_utf8() < len {
                    // Keep internal apostrophes (don't, we've) and internal hyphens (on-device).
                    let next_c = text[i + c.len_utf8()..].chars().next().unwrap();
                    if next_c.is_alphabetic() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            tokens.push(Token {
                text: &text[start..i],
                span: TextSpan::new(start, i),
                kind: TokenKind::Word,
            });
            continue;
        }

        if ch.is_ascii_digit() {
            let start = i;
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphanumeric() || (c == '.' && i + 1 < len && bytes[i + 1].is_ascii_digit())
                {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(Token {
                text: &text[start..i],
                span: TextSpan::new(start, i),
                kind: TokenKind::Number,
            });
            continue;
        }

        if is_punctuation(ch) {
            tokens.push(Token {
                text: &text[i..i + ch_len],
                span: TextSpan::new(i, i + ch_len),
                kind: TokenKind::Punctuation,
            });
            i += ch_len;
            continue;
        }

        tokens.push(Token {
            text: &text[i..i + ch_len],
            span: TextSpan::new(i, i + ch_len),
            kind: TokenKind::Symbol,
        });
        i += ch_len;
    }

    tokens
}

fn is_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '.' | ','
            | '!'
            | '?'
            | ';'
            | ':'
            | '"'
            | '\''
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '-'
            | '\u{2014}'
            | '\u{2013}'
            | '\u{201C}'
            | '\u{201D}'
            | '\u{2018}'
            | '\u{2019}'
            | '/'
    )
}

/// Returns byte spans that should not be spellchecked (inline code `` `...` ``, URLs, emails).
pub fn find_protected_spans(text: &str) -> Vec<TextSpan> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    // 1. Backtick inline/fenced code spans.
    while i < len {
        if bytes[i] == b'`' {
            let tick_start = i;
            let mut ticks = 0;
            while i < len && bytes[i] == b'`' {
                ticks += 1;
                i += 1;
            }
            if let Some(rel_end) = find_closing_ticks(&text[i..], ticks) {
                let end = i + rel_end + ticks;
                spans.push(TextSpan::new(tick_start, end));
                i = end;
                continue;
            }
        }
        i += 1;
    }

    // 2. URLs and email addresses (whitespace-delimited chunks).
    let mut start = 0;
    for part in text.split_inclusive(char::is_whitespace) {
        let trimmed = part.trim_end_matches(char::is_whitespace);
        let chunk_end = start + trimmed.len();
        if !trimmed.is_empty() && (is_url_like(trimmed) || is_email_like(trimmed)) {
            spans.push(TextSpan::new(start, chunk_end));
        }
        start += part.len();
    }

    spans
}

fn find_closing_ticks(haystack: &str, ticks: usize) -> Option<usize> {
    let pattern: String = std::iter::repeat_n('`', ticks).collect();
    haystack.find(&pattern)
}

fn is_url_like(chunk: &str) -> bool {
    let clean = chunk.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '<' | '>' | '.' | ',' | ';'));
    clean.starts_with("http://")
        || clean.starts_with("https://")
        || clean.starts_with("www.")
        || clean.contains("://")
}

fn is_email_like(chunk: &str) -> bool {
    let clean = chunk.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '<' | '>' | '.' | ',' | ';'));
    if let Some((local, domain)) = clean.split_once('@') {
        !local.is_empty() && domain.contains('.') && !domain.starts_with('.') && !domain.ends_with('.')
    } else {
        false
    }
}

/// Split text into sentences with exact byte offsets for Stage 2 selective SLM checks and guardrails.
pub fn split_sentences(text: &str) -> Vec<Sentence<'_>> {
    let mut sentences = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let b = bytes[i];
        let is_para_break = b == b'\n' && i + 1 < len && bytes[i + 1] == b'\n';
        let is_line_break = b == b'\n';
        let is_terminal = matches!(b, b'.' | b'!' | b'?');

        if is_para_break || is_line_break {
            push_trimmed_sentence(text, start, i, &mut sentences);
            i += 1;
            while i < len && bytes[i] == b'\n' {
                i += 1;
            }
            start = i;
            continue;
        }

        if is_terminal {
            // Skip abbreviations like e.g., i.e., Dr., Mr., Ms., Fig., vs.
            let next_is_boundary = i + 1 == len || bytes[i + 1].is_ascii_whitespace();
            if next_is_boundary && !ends_with_abbreviation(&text[start..=i]) {
                let mut end = i + 1;
                while end < len && matches!(bytes[end], b'"' | b'\'' | b')' | b']') {
                    end += 1;
                }
                push_trimmed_sentence(text, start, end, &mut sentences);
                start = end;
                i = end;
                continue;
            }
        }

        i += 1;
    }

    if start < len {
        push_trimmed_sentence(text, start, len, &mut sentences);
    }

    sentences
}

fn push_trimmed_sentence<'a>(text: &'a str, raw_start: usize, raw_end: usize, out: &mut Vec<Sentence<'a>>) {
    let slice = &text[raw_start..raw_end];
    let lead = slice.len() - slice.trim_start().len();
    let trimmed = slice.trim();
    if !trimmed.is_empty() {
        let s = raw_start + lead;
        let e = s + trimmed.len();
        out.push(Sentence {
            text: &text[s..e],
            span: TextSpan::new(s, e),
        });
    }
}

pub(crate) fn ends_with_abbreviation(prefix: &str) -> bool {
    let trimmed = prefix.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    let last_token = trimmed
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\''))
        .next()
        .unwrap_or("");
    let lower = last_token.to_ascii_lowercase();

    // Multi-dot initialisms and degrees: `U.S.`, `U.K.`, `Ph.D.`, `M.D.`, `B.A.`, `a.m.`, `p.m.`, `e.g.`, `i.e.`
    if lower.ends_with('.') && lower.matches('.').count() >= 2 {
        return true;
    }

    // Single capital initial followed by period (`J.`, `A.`, `F.`)
    if last_token.len() == 2
        && last_token.as_bytes()[0].is_ascii_uppercase()
        && last_token.as_bytes()[1] == b'.'
    {
        return true;
    }

    const ABBREVS: &[&str] = &[
        "e.g.", "i.e.", "dr.", "mr.", "mrs.", "ms.", "prof.", "sr.", "jr.", "vs.", "etc.", "fig.",
        "eq.", "al.", "st.", "no.", "inc.", "ltd.", "corp.", "jan.", "feb.", "mar.", "apr.",
        "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "ph.d.", "m.d.", "u.s.", "u.k.", "u.n.",
        "rev.", "gen.", "sen.", "rep.", "gov.", "dept.", "est.", "approx.", "vol.", "ch.", "pp.",
    ];
    ABBREVS.iter().any(|abbr| {
        lower == *abbr
            || (lower.ends_with(abbr)
                && !lower.as_bytes()[lower.len() - abbr.len() - 1].is_ascii_alphabetic())
    })
}

/// Preserve original casing pattern (UPPERCASE, Title Case, or lowercase) on a replacement.
pub fn match_casing(original: &str, replacement: &str) -> String {
    if original.is_empty() || replacement.is_empty() {
        return replacement.to_string();
    }
    let alpha_chars: Vec<char> = original.chars().filter(|c| c.is_alphabetic()).collect();
    if alpha_chars.len() > 1 && alpha_chars.iter().all(|c| c.is_uppercase()) {
        return replacement.to_uppercase();
    }
    let mut orig_chars = original.chars();
    if let Some(first) = orig_chars.next() {
        if first.is_uppercase() {
            let mut rep_chars = replacement.chars();
            if let Some(rep_first) = rep_chars.next() {
                let mut out = String::with_capacity(replacement.len());
                for u in rep_first.to_uppercase() {
                    out.push(u);
                }
                out.push_str(rep_chars.as_str());
                return out;
            }
        }
    }
    replacement.to_string()
}
