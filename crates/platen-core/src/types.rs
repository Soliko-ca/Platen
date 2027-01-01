//! Core domain types for Platen's two-stage local writing pipeline.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Byte-offset span `[start, end)` within the UTF-8 source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TextSpan {
    pub start: usize,
    pub end: usize,
}

impl TextSpan {
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    pub const fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Which pipeline stage produced a diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum DiagnosticSource {
    /// Ultra-fast deterministic Platen rules (<1 ms, zero weights).
    Stage1Rules,
    /// Harper (`harper-core`) deterministic FST spellchecker & Brill POS linter (<5 ms).
    Stage1Harper,
    /// On-device quantized SLM (`llama-cpp-2` / GGUF), filtered by Stage 3 guardrail.
    Stage2Slm,
}

/// Execution mode for comparing Stage 1 (Harper + Rules), Stage 2 (Pure SLM), and Hybrid pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum PipelineMode {
    /// Recommended: Stage 1 (Harper + Platen rules) -> Stage-1-cleaned text -> Selective Stage 2 SLM -> Stage 3 Guardrail.
    #[default]
    Hybrid,
    /// Stage 1 deterministic rules & Harper spellchecker only (0 LLM).
    Stage1Only,
    /// Pure Stage 2 local SLM with ZERO Stage 1 spellchecker/rules (for ablations & benchmarking).
    Stage2Only,
}

/// Semantic category of a writing issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum EditKind {
    Spelling,
    Grammar,
    Homophone,
    Contraction,
    Punctuation,
    Capitalization,
    DoubledWord,
    Spacing,
    Style,
}

impl EditKind {
    /// Whether this edit kind is safe to apply automatically when "Preserve my tone" is locked.
    pub const fn is_voice_safe(&self) -> bool {
        !matches!(self, Self::Style)
    }
}

/// Severity shown in inline underlines and CLI output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Severity {
    Error,
    Warning,
    Suggestion,
}

/// A single minimal, targeted replacement suggested by Platen.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Diagnostic {
    /// Stable deterministic identifier for accept/dismiss UI actions.
    pub id: String,
    /// UTF-8 byte span in the original document.
    pub span: TextSpan,
    /// Exact original text slice covered by `span`.
    pub original: String,
    /// Minimal replacement string.
    pub replacement: String,
    /// Category of fix.
    pub kind: EditKind,
    /// Display severity.
    pub severity: Severity,
    /// Human-readable short explanation.
    pub message: String,
    /// Rule or model tag (e.g. `spelling.exact_typo`, `grammar.homophone`, `slm.qwen3`).
    pub rule_id: String,
    /// Which stage produced this suggestion.
    pub source: DiagnosticSource,
    /// Confidence score in `[0.0, 1.0]` stored as basis points (0..=1000) for Eq/Ord friendliness.
    pub confidence_bps: u16,
}

impl Diagnostic {
    pub fn confidence(&self) -> f32 {
        f32::from(self.confidence_bps) / 1000.0
    }
}

/// Record of a candidate Stage 2 suggestion that the voice guardrail blocked.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BlockedRewrite {
    pub original: String,
    pub proposed: String,
    pub reason: String,
    pub token_change_ratio: f64,
}

/// Configuration for Stage 3 voice preservation.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GuardrailConfig {
    /// "Preserve my tone" lock — enabled by default.
    pub preserve_tone: bool,
    /// Maximum fraction of tokens allowed to change in a sentence/span (default 0.30).
    pub max_token_change_ratio: f64,
    /// Block edits that expand casual contractions ("don't" -> "do not").
    pub protect_contractions: bool,
    /// Maximum number of words allowed in a single Stage 2 edit span while tone-locked.
    pub max_span_words: usize,
    /// Reject structural rewrites that reorder or insert/delete whole clauses.
    pub reject_sentence_restructuring: bool,
}

impl Default for GuardrailConfig {
    fn default() -> Self {
        Self {
            preserve_tone: true,
            max_token_change_ratio: 0.30,
            protect_contractions: true,
            max_span_words: 4,
            reject_sentence_restructuring: true,
        }
    }
}

/// Options controlling a Platen check or fix run.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CheckOptions {
    /// Pipeline execution mode (`Hybrid`, `Stage1Only`, or `Stage2Only`).
    pub mode: PipelineMode,
    /// Strict voice lock ("Preserve my tone"). Defaults to `true`.
    pub preserve_tone: bool,
    /// Whether Stage 2 (local SLM) may run if a backend is configured.
    pub enable_stage2: bool,
    /// Force Stage 2 on every sentence (skipping selective trigger heuristics).
    pub force_stage2: bool,
    /// Whether Stage 3 Voice-Preservation Guardrail filters Stage 2 outputs (default `true`).
    pub enable_guardrail: bool,
    /// Optional personal dictionary words (case-insensitive) that should never be flagged.
    pub personal_dictionary: Vec<String>,
    /// Stage 3 guardrail configuration.
    pub guardrail: GuardrailConfig,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            mode: PipelineMode::Hybrid,
            preserve_tone: true,
            enable_stage2: true,
            force_stage2: false,
            enable_guardrail: true,
            personal_dictionary: Vec::new(),
            guardrail: GuardrailConfig::default(),
        }
    }
}

impl CheckOptions {
    pub fn with_preserve_tone(mut self, preserve_tone: bool) -> Self {
        self.preserve_tone = preserve_tone;
        self.guardrail.preserve_tone = preserve_tone;
        self
    }

    pub fn stage1_only(mut self) -> Self {
        self.mode = PipelineMode::Stage1Only;
        self.enable_stage2 = false;
        self.force_stage2 = false;
        self
    }

    pub fn stage2_only(mut self) -> Self {
        self.mode = PipelineMode::Stage2Only;
        self.enable_stage2 = true;
        self.force_stage2 = true;
        self
    }
}

/// Timing and telemetry metrics — always strictly local (0 bytes sent).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PipelineMetrics {
    pub stage1_ms: f64,
    pub stage2_ms: f64,
    pub guardrail_ms: f64,
    pub total_ms: f64,
    pub stage2_invoked: bool,
    pub stage2_backend_name: String,
    pub bytes_sent: u64,
    pub offline_verified: bool,
}

/// Token-level diff segment for visual comparison between original and corrected text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "op", content = "text", rename_all = "snake_case"))]
pub enum DiffSegment {
    Equal(String),
    Delete(String),
    Insert(String),
}

/// Full output of running `PlatenPipeline::check`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CheckResult {
    pub original_text: String,
    pub corrected_text: String,
    pub diagnostics: Vec<Diagnostic>,
    pub blocked_rewrites: Vec<BlockedRewrite>,
    pub diff: Vec<DiffSegment>,
    pub preserve_tone: bool,
    pub metrics: PipelineMetrics,
}

impl CheckResult {
    /// Returns true if there are zero active diagnostics.
    pub fn is_clean(&self) -> bool {
        self.diagnostics.is_empty()
    }
}
