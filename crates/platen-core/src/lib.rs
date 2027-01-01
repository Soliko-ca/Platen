//! `platen-core` — Shared pure-Rust engine for Platen.
//!
//! 100% On-Device • Zero Telemetry • Zero Network Dependencies • Voice-Preserving.

pub mod backend;
pub mod dictionary;
pub mod guardrail;
#[cfg(feature = "harper")]
pub mod harper_stage1;
pub mod pipeline;
pub mod rules;
pub mod tokenizer;
pub mod types;

pub use backend::{
    BackendError, BackendInfo, InferenceBackend, MockSlmBackend, NoopBackend, SlmEditCandidate,
    SlmRequest, SlmResponse,
};
pub use guardrail::{
    apply_diagnostics, compute_token_diff, extract_minimal_edits, is_contraction_expansion,
    passes_voice_guardrail, GuardrailVerdict,
};
pub use pipeline::PlatenPipeline;
pub use types::{
    BlockedRewrite, CheckOptions, CheckResult, Diagnostic, DiagnosticSource, DiffSegment, EditKind,
    GuardrailConfig, PipelineMetrics, PipelineMode, Severity, TextSpan,
};
