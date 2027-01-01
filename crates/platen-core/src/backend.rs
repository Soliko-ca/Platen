//! Pluggable Stage 2 local inference backend trait (`InferenceBackend`).
//!
//! `platen-core` intentionally contains zero ML or networking dependencies. Stage 2 engines
//! (such as `platen-engine-llama` using `llama-cpp-2` + Metal, or a future `platen-engine-ort`)
//! implement `InferenceBackend` and pass candidate edits through Platen's Stage 3 diff guardrail.

use std::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::types::{EditKind, TextSpan};

/// Request passed to a Stage 2 local SLM backend for a single sentence or short paragraph.
#[derive(Debug, Clone)]
pub struct SlmRequest<'a> {
    pub text: &'a str,
    pub preserve_tone: bool,
}

/// Candidate edit emitted by a Stage 2 backend before Stage 3 guardrail filtering.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SlmEditCandidate {
    /// Byte span inside the request's `text`.
    pub span: TextSpan,
    pub original: String,
    pub replacement: String,
    pub kind: EditKind,
    pub reason: String,
}

/// Response from a Stage 2 local SLM backend.
#[derive(Debug, Clone, Default)]
pub struct SlmResponse {
    /// Targeted span edits (preferred — e.g. from GBNF-constrained JSON output).
    pub edits: Vec<SlmEditCandidate>,
    /// Optional full corrected sentence (will be decomposed into minimal spans & guardrail-checked).
    pub corrected_sentence: Option<String>,
    /// Human-readable reason for sentence-level corrections.
    pub reason: Option<String>,
}

/// Runtime status reported to CLI & Desktop UI.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BackendInfo {
    pub name: String,
    pub model_name: Option<String>,
    pub ready: bool,
    pub hardware_accelerator: String,
    pub supports_gbnf: bool,
}

/// Error returned by a Stage 2 inference backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendError {
    pub message: String,
}

impl BackendError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for BackendError {}

/// Pluggable local on-device inference trait for Stage 2 grammar correction.
pub trait InferenceBackend: Send + Sync {
    /// Metadata describing this backend (engine name, loaded model, Metal/CPU status).
    fn info(&self) -> BackendInfo;

    /// Returns true if a local model is loaded and ready to process requests.
    fn is_ready(&self) -> bool {
        self.info().ready
    }

    /// Run strictly on-device grammar checking on a single sentence or short text chunk.
    fn check_sentence(&self, request: &SlmRequest<'_>) -> Result<SlmResponse, BackendError>;
}

/// Default zero-dependency no-op backend (Stage 1 deterministic rules only).
#[derive(Debug, Default, Clone)]
pub struct NoopBackend;

impl InferenceBackend for NoopBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: "Stage 1 Deterministic Only (NoopBackend)".to_string(),
            model_name: None,
            ready: false,
            hardware_accelerator: "CPU (Pure Rust)".to_string(),
            supports_gbnf: false,
        }
    }

    fn check_sentence(&self, _request: &SlmRequest<'_>) -> Result<SlmResponse, BackendError> {
        Ok(SlmResponse::default())
    }
}

/// Deterministic mock Stage 2 SLM backend for unit/integration tests and guardrail verification.
///
/// Simulates both targeted grammar fixes (e.g. subtle homophones/agreement) and optionally an
/// overly aggressive corporate rewrite so tests can verify that Stage 3 blocks voice drift.
#[derive(Debug, Default, Clone)]
pub struct MockSlmBackend {
    pub simulate_aggressive_rewrite: bool,
}

impl InferenceBackend for MockSlmBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: "MockSlmBackend (Test Double)".to_string(),
            model_name: Some("mock-qwen3-1.7b-q4_k_m".to_string()),
            ready: true,
            hardware_accelerator: "In-Memory Mock".to_string(),
            supports_gbnf: true,
        }
    }

    fn check_sentence(&self, request: &SlmRequest<'_>) -> Result<SlmResponse, BackendError> {
        let text = request.text;
        let mut edits = Vec::new();

        // Subtle homophone / agreement fixes that Stage 2 handles contextually.
        let patterns: &[(&str, &str, EditKind, &str)] = &[
            (
                "affect on",
                "effect on",
                EditKind::Homophone,
                "Noun form \"effect\" follows \"an/the\" before \"on\".",
            ),
            (
                "loose track",
                "lose track",
                EditKind::Homophone,
                "Use verb \"lose\" instead of \"loose\".",
            ),
            (
                "accept for",
                "except for",
                EditKind::Homophone,
                "Use \"except for\" to indicate exclusion.",
            ),
            (
                "who's laptop",
                "whose laptop",
                EditKind::Homophone,
                "Use possessive \"whose\" before \"laptop\".",
            ),
        ];

        let lower = text.to_ascii_lowercase();
        for &(needle, replacement, kind, reason) in patterns {
            if let Some(pos) = lower.find(needle) {
                edits.push(SlmEditCandidate {
                    span: TextSpan::new(pos, pos + needle.len()),
                    original: text[pos..pos + needle.len()].to_string(),
                    replacement: replacement.to_string(),
                    kind,
                    reason: reason.to_string(),
                });
            }
        }

        // Optional aggressive corporate rewrite simulation to test Stage 3 voice guardrail.
        let corrected_sentence = if self.simulate_aggressive_rewrite
            && text.to_ascii_lowercase().contains("don't")
        {
            Some(
                text.replace("don't", "do not")
                    .replace("Hey", "Dear Valued Colleague")
                    .replace("quick", "expeditious"),
            )
        } else {
            None
        };

        Ok(SlmResponse {
            edits,
            corrected_sentence,
            reason: Some("Local SLM grammar refinement.".to_string()),
        })
    }
}
