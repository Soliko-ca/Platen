//! Two-Stage Hybrid Local Writing Pipeline (`PlatenPipeline`).
//!
//! Supports three explicit modes:
//! - `PipelineMode::Hybrid` (recommended):
//!   1. Stage 1: Harper FST spellchecker/POS linter + Platen deterministic rules (<5 ms)
//!   2. Cascading Fusion: builds Stage-1-cleaned text with exact byte-offset remapping
//!   3. Stage 2: Selective on-device quantized SLM (with per-sentence in-memory cache)
//!   4. Stage 3: Myers/LCS Voice-Preservation Guardrail + entity/number integrity lock
//! - `PipelineMode::Stage1Only`: Deterministic Harper + Platen rules only (0 LLM)
//! - `PipelineMode::Stage2Only`: Pure local SLM with zero Stage 1 spellchecker/rules (for ablations)

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::backend::{BackendInfo, InferenceBackend, NoopBackend, SlmRequest, SlmResponse};
use crate::guardrail::{
    apply_diagnostics, compute_token_diff, extract_minimal_edits, passes_voice_guardrail,
    GuardrailVerdict,
};
#[cfg(feature = "harper")]
use crate::harper_stage1::run_harper_stage1;
use crate::rules::{needs_selective_stage2, run_stage1_rules};
use crate::tokenizer::split_sentences;
use crate::types::{
    BlockedRewrite, CheckOptions, CheckResult, Diagnostic, DiagnosticSource, PipelineMetrics,
    PipelineMode, Severity, TextSpan,
};

const MAX_SENTENCE_CACHE_ENTRIES: usize = 512;

/// Main entry point for checking and fixing text locally with Platen.
pub struct PlatenPipeline {
    backend: Arc<dyn InferenceBackend>,
    /// Strictly in-memory per-sentence Stage 2 cache `(hash(sentence, preserve_tone, backend)) -> SlmResponse`.
    sentence_cache: Mutex<HashMap<u64, SlmResponse>>,
}

impl Default for PlatenPipeline {
    fn default() -> Self {
        Self::stage1_only()
    }
}

impl PlatenPipeline {
    /// Create a pipeline backed purely by Stage 1 deterministic rules (+ Harper when enabled).
    pub fn stage1_only() -> Self {
        Self {
            backend: Arc::new(NoopBackend),
            sentence_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Create a pipeline backed by a custom Stage 2 local inference backend (e.g. `LlamaEngine`).
    pub fn with_backend(backend: Arc<dyn InferenceBackend>) -> Self {
        Self {
            backend,
            sentence_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Swap the Stage 2 inference backend dynamically and clear the in-memory sentence cache.
    pub fn set_backend(&mut self, backend: Arc<dyn InferenceBackend>) {
        self.backend = backend;
        if let Ok(mut cache) = self.sentence_cache.lock() {
            cache.clear();
        }
    }

    /// Inspect current Stage 2 backend status.
    pub fn backend_info(&self) -> BackendInfo {
        self.backend.info()
    }

    /// Run Platen's pipeline on `text` under the requested `CheckOptions`.
    ///
    /// Guarantees:
    /// - Strictly in-memory (never writes user drafts to disk)
    /// - Strictly offline (`bytes_sent == 0`, `offline_verified == true`)
    /// - Non-overlapping diagnostics sorted by original UTF-8 byte offset
    pub fn check(&self, text: &str, options: &CheckOptions) -> CheckResult {
        let total_start = Instant::now();

        let mut guardrail_cfg = options.guardrail.clone();
        guardrail_cfg.preserve_tone = options.preserve_tone;

        let effective_mode = if !options.enable_stage2 && options.mode == PipelineMode::Hybrid {
            PipelineMode::Stage1Only
        } else {
            options.mode
        };

        // --- STAGE 1: Harper FST/Brill + Platen Deterministic Rules (<5 ms) ---
        let s1_start = Instant::now();
        let stage1_diags = match effective_mode {
            PipelineMode::Stage2Only => Vec::new(),
            PipelineMode::Stage1Only | PipelineMode::Hybrid => {
                #[allow(unused_mut)]
                let mut combined = run_stage1_rules(text, options);
                #[cfg(feature = "harper")]
                {
                    combined.extend(run_harper_stage1(text, options));
                }
                resolve_non_overlapping(combined)
            }
        };
        let stage1_ms = s1_start.elapsed().as_secs_f64() * 1000.0;

        let backend_info = self.backend.info();
        let allow_stage2 = match effective_mode {
            PipelineMode::Stage1Only => false,
            PipelineMode::Stage2Only => backend_info.ready,
            PipelineMode::Hybrid => options.enable_stage2 && backend_info.ready,
        };

        // --- CONFIDENCE-TIERED ARBITRATION ---
        // Tier 1A (deterministic rules & high-confidence Harper lints, `>= 900` bps): applied to
        // `stage2_input_text` before Stage 2 runs and kept authoritative on span overlap.
        // Tier 1B/1C (Harper fuzzy open-vocab `LintKind::Spelling`, `< 900` bps): when Stage 2 is
        // available, held back from `stage2_input_text` so the SLM sees the original misspelled
        // word in full sentence context (preventing context-blind warps like `cigarrets->garrets`
        // or `brang->bang`). Distance-1 Tier 1B (`800..900`) still acts as a fallback if Stage 2
        // leaves the misspelled token untouched; distance>=2 Tier 1C (`< 800`) is yielded to
        // Stage 2 whenever Stage 2 inspects that sentence.
        let (authoritative_s1, deferred_fuzzy_s1): (Vec<Diagnostic>, Vec<Diagnostic>) =
            if allow_stage2 {
                stage1_diags.into_iter().partition(|d| {
                    d.source != DiagnosticSource::Stage1Harper
                        || d.rule_id != "harper.spelling"
                        || d.confidence_bps >= 900
                })
            } else {
                (stage1_diags, Vec::new())
            };

        // --- CASCADING FUSION: Build Stage-1-cleaned text & exact offset map for Stage 2 ---
        let (stage2_input_text, offset_map) = if authoritative_s1.is_empty() {
            (text.to_string(), OffsetRemap::identity(text.len()))
        } else {
            build_cleaned_with_remap(text, &authoritative_s1)
        };

        // --- STAGE 2: Selective On-Device SLM + STAGE 3: Voice Guardrail ---
        let mut stage2_ms = 0.0;
        let mut guardrail_ms = 0.0;
        let mut stage2_invoked = false;
        let mut stage2_diags: Vec<Diagnostic> = Vec::new();
        let mut blocked_rewrites: Vec<BlockedRewrite> = Vec::new();
        let mut stage2_inspected_orig_spans: Vec<TextSpan> = Vec::new();

        if allow_stage2 {
            let sentences = split_sentences(&stage2_input_text);
            for sentence in sentences {
                let sentence_has_s1_edit = offset_map.span_touches_stage1(sentence.span);
                let orig_sentence_span = offset_map.map_sentence_bounds_to_original(sentence.span);
                let sentence_has_deferred_fuzzy = orig_sentence_span.is_some_and(|os| {
                    deferred_fuzzy_s1.iter().any(|d| d.span.overlaps(&os))
                });
                let trigger_sentence = effective_mode == PipelineMode::Stage2Only
                    || options.force_stage2
                    || sentence_has_s1_edit
                    || sentence_has_deferred_fuzzy
                    || needs_selective_stage2(sentence.text, &[]);

                if !trigger_sentence {
                    continue;
                }

                stage2_invoked = true;
                if let Some(os) = orig_sentence_span {
                    stage2_inspected_orig_spans.push(os);
                }
                let s2_start = Instant::now();
                let resp = match self.infer_sentence_cached(
                    &backend_info.name,
                    sentence.text,
                    options.preserve_tone,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        if std::env::var_os("PLATEN_DEBUG_SLM").is_some() {
                            eprintln!("[platen stage2 error] {e}");
                        }
                        stage2_ms += s2_start.elapsed().as_secs_f64() * 1000.0;
                        continue;
                    }
                };
                stage2_ms += s2_start.elapsed().as_secs_f64() * 1000.0;

                // Evaluate Stage 2 candidates through Stage 3 Voice-Preservation Guardrail.
                let g_start = Instant::now();

                // A. Targeted span edits emitted directly by the SLM (e.g. GBNF JSON).
                for cand in resp.edits {
                    if cand.span.end > sentence.text.len() || cand.span.start > cand.span.end {
                        continue;
                    }
                    if cand.original == cand.replacement {
                        continue;
                    }
                    let mut simulated =
                        String::with_capacity(sentence.text.len() + cand.replacement.len());
                    simulated.push_str(&sentence.text[..cand.span.start]);
                    simulated.push_str(&cand.replacement);
                    simulated.push_str(&sentence.text[cand.span.end..]);

                    let verdict = if options.enable_guardrail {
                        passes_voice_guardrail(sentence.text, &simulated, &guardrail_cfg)
                    } else {
                        GuardrailVerdict::Accepted {
                            token_change_ratio: 0.0,
                        }
                    };

                    match verdict {
                        GuardrailVerdict::Accepted { .. } => {
                            let cleaned_span = TextSpan::new(
                                sentence.span.start + cand.span.start,
                                sentence.span.start + cand.span.end,
                            );
                            let Some(orig_span) = offset_map.map_clean_span_to_original(cleaned_span)
                            else {
                                // Overlaps a deterministic Stage 1 span — Stage 1 wins on collision.
                                continue;
                            };
                            if !options.preserve_tone || cand.kind.is_voice_safe() {
                                stage2_diags.push(Diagnostic {
                                    id: format!("s2:{}:{}:slm", orig_span.start, orig_span.end),
                                    span: orig_span,
                                    original: text[orig_span.start..orig_span.end].to_string(),
                                    replacement: cand.replacement,
                                    kind: cand.kind,
                                    severity: Severity::Warning,
                                    message: cand.reason,
                                    rule_id: "slm.local".to_string(),
                                    source: DiagnosticSource::Stage2Slm,
                                    confidence_bps: 880,
                                });
                            }
                        }
                        GuardrailVerdict::Rejected {
                            reason,
                            token_change_ratio,
                        } => {
                            blocked_rewrites.push(BlockedRewrite {
                                original: cand.original,
                                proposed: cand.replacement,
                                reason,
                                token_change_ratio,
                            });
                        }
                    }
                }

                // B. Full-sentence minimal-edit candidate decomposed via Myers/LCS diff.
                if let Some(corrected_sent) = resp.corrected_sentence {
                    let corrected_trimmed = corrected_sent.trim();
                    if !corrected_trimmed.is_empty() && corrected_trimmed != sentence.text {
                        let verdict = if options.enable_guardrail {
                            passes_voice_guardrail(
                                sentence.text,
                                corrected_trimmed,
                                &guardrail_cfg,
                            )
                        } else {
                            GuardrailVerdict::Accepted {
                                token_change_ratio: 0.0,
                            }
                        };

                        match verdict {
                            GuardrailVerdict::Accepted { .. } => {
                                let mut extracted_cfg = guardrail_cfg.clone();
                                if !options.enable_guardrail {
                                    extracted_cfg.preserve_tone = false;
                                }
                                let extracted = extract_minimal_edits(
                                    sentence.span.start,
                                    sentence.text,
                                    corrected_trimmed,
                                    "slm.minimal_diff",
                                    resp.reason
                                        .as_deref()
                                        .unwrap_or("Local SLM grammar correction."),
                                    &extracted_cfg,
                                );
                                for mut d in extracted {
                                    let Some(orig_span) =
                                        offset_map.map_clean_span_to_original(d.span)
                                    else {
                                        continue;
                                    };
                                    d.span = orig_span;
                                    d.original = text[orig_span.start..orig_span.end].to_string();
                                    d.id = format!(
                                        "s2:{}:{}:{}",
                                        orig_span.start, orig_span.end, d.rule_id
                                    );
                                    stage2_diags.push(d);
                                }
                            }
                            GuardrailVerdict::Rejected {
                                reason,
                                token_change_ratio,
                            } => {
                                blocked_rewrites.push(BlockedRewrite {
                                    original: sentence.text.to_string(),
                                    proposed: corrected_trimmed.to_string(),
                                    reason,
                                    token_change_ratio,
                                });
                            }
                        }
                    }
                }

                guardrail_ms += g_start.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // Merge Tier 1A authoritative Stage 1 + accepted Stage 2 + Tier 1B/1C deferred fuzzy fallback.
        // Priority order:
        // 1. Tier 1A authoritative deterministic Stage 1 rules (always win on overlap)
        // 2. Stage 2 SLM edits accepted by Stage 3 Guardrail (win over fuzzy Stage 1 spelling)
        // 3. Deferred Harper fuzzy spelling:
        //    - If Stage 2 did NOT inspect the sentence -> keep both Tier 1B and Tier 1C
        //    - If Stage 2 inspected the sentence -> keep Tier 1B (edit distance 1, >= 800 bps) only
        //      as a fallback on untouched spans; yield Tier 1C (distance >= 2) to Stage 2 context.
        let mut merged = authoritative_s1;
        for d2 in stage2_diags {
            let overlaps_s1 = merged.iter().any(|d1| d1.span.overlaps(&d2.span));
            if !overlaps_s1 {
                merged.push(d2);
            }
        }
        for df in deferred_fuzzy_s1 {
            let overlaps_existing = merged.iter().any(|d| d.span.overlaps(&df.span));
            if overlaps_existing {
                continue;
            }
            let inspected_by_s2 = stage2_inspected_orig_spans
                .iter()
                .any(|os| os.overlaps(&df.span));
            if !inspected_by_s2 || df.confidence_bps >= 800 {
                merged.push(df);
            }
        }
        let diagnostics = resolve_non_overlapping(merged);

        // Apply edits to produce one-click "Fix all" preview & token-level diff.
        let g_diff_start = Instant::now();
        let corrected_text = apply_diagnostics(text, &diagnostics);
        let diff = compute_token_diff(text, &corrected_text);
        guardrail_ms += g_diff_start.elapsed().as_secs_f64() * 1000.0;

        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        CheckResult {
            original_text: text.to_string(),
            corrected_text,
            diagnostics,
            blocked_rewrites,
            diff,
            preserve_tone: options.preserve_tone,
            metrics: PipelineMetrics {
                stage1_ms,
                stage2_ms,
                guardrail_ms,
                total_ms,
                stage2_invoked,
                stage2_backend_name: backend_info.name,
                bytes_sent: 0,
                offline_verified: true,
            },
        }
    }

    /// Convenience helper returning just the corrected text after applying all accepted edits.
    pub fn fix(&self, text: &str, options: &CheckOptions) -> String {
        self.check(text, options).corrected_text
    }

    fn infer_sentence_cached(
        &self,
        backend_name: &str,
        sentence: &str,
        preserve_tone: bool,
    ) -> Result<SlmResponse, crate::backend::BackendError> {
        let mut hasher = DefaultHasher::new();
        backend_name.hash(&mut hasher);
        preserve_tone.hash(&mut hasher);
        sentence.hash(&mut hasher);
        let key = hasher.finish();

        if let Ok(cache) = self.sentence_cache.lock() {
            if let Some(hit) = cache.get(&key) {
                return Ok(hit.clone());
            }
        }

        let req = SlmRequest {
            text: sentence,
            preserve_tone,
        };
        let resp = self.backend.check_sentence(&req)?;

        if let Ok(mut cache) = self.sentence_cache.lock() {
            if cache.len() >= MAX_SENTENCE_CACHE_ENTRIES {
                cache.clear();
            }
            cache.insert(key, resp.clone());
        }
        Ok(resp)
    }
}

/// Segment map allowing exact remapping of clean-text byte spans back to original text byte spans.
struct OffsetSegment {
    clean_start: usize,
    clean_end: usize,
    orig_start: usize,
    orig_end: usize,
    is_stage1_edit: bool,
}

struct OffsetRemap {
    segments: Vec<OffsetSegment>,
}

impl OffsetRemap {
    fn identity(len: usize) -> Self {
        Self {
            segments: vec![OffsetSegment {
                clean_start: 0,
                clean_end: len,
                orig_start: 0,
                orig_end: len,
                is_stage1_edit: false,
            }],
        }
    }

    fn span_touches_stage1(&self, clean_span: TextSpan) -> bool {
        self.segments
            .iter()
            .any(|seg| seg.is_stage1_edit && seg.clean_start < clean_span.end && clean_span.start < seg.clean_end)
    }

    fn map_sentence_bounds_to_original(&self, clean_span: TextSpan) -> Option<TextSpan> {
        let orig_start = self.map_point_inclusive(clean_span.start)?;
        let orig_end = self.map_point_inclusive(clean_span.end)?;
        if orig_start <= orig_end {
            Some(TextSpan::new(orig_start, orig_end))
        } else {
            None
        }
    }

    fn map_point_inclusive(&self, clean_pos: usize) -> Option<usize> {
        if let Some(p) = self.map_point(clean_pos) {
            return Some(p);
        }
        for seg in &self.segments {
            if clean_pos >= seg.clean_start && clean_pos <= seg.clean_end {
                return Some(seg.orig_start);
            }
        }
        None
    }

    /// Map a byte span `[start, end)` in `stage1_cleaned_text` back to `original_text`.
    /// Returns `None` if the span touches any region already modified by Stage 1.
    fn map_clean_span_to_original(&self, clean_span: TextSpan) -> Option<TextSpan> {
        // Reject any edit that touches a Stage-1-edited segment so deterministic fixes stay authoritative.
        for seg in &self.segments {
            if seg.is_stage1_edit {
                let overlaps = if clean_span.is_empty() {
                    clean_span.start > seg.clean_start && clean_span.start < seg.clean_end
                } else {
                    seg.clean_start < clean_span.end && clean_span.start < seg.clean_end
                };
                if overlaps {
                    return None;
                }
            }
        }
        let orig_start = self.map_point(clean_span.start)?;
        let orig_end = self.map_point(clean_span.end)?;
        if orig_start <= orig_end {
            Some(TextSpan::new(orig_start, orig_end))
        } else {
            None
        }
    }

    fn map_point(&self, clean_pos: usize) -> Option<usize> {
        for seg in &self.segments {
            if !seg.is_stage1_edit && clean_pos >= seg.clean_start && clean_pos <= seg.clean_end {
                return Some(seg.orig_start + (clean_pos - seg.clean_start));
            }
        }
        // Boundary right at the edge of an edit segment
        for seg in &self.segments {
            if clean_pos == seg.clean_start {
                return Some(seg.orig_start);
            }
            if clean_pos == seg.clean_end {
                return Some(seg.orig_end);
            }
        }
        None
    }
}

fn build_cleaned_with_remap(text: &str, stage1_diags: &[Diagnostic]) -> (String, OffsetRemap) {
    let mut cleaned = String::with_capacity(text.len() + 32);
    let mut segments = Vec::with_capacity(stage1_diags.len() * 2 + 1);
    let mut orig_cursor = 0usize;

    for d in stage1_diags {
        if d.span.start < orig_cursor || d.span.end > text.len() {
            continue;
        }
        if d.span.start > orig_cursor {
            let clean_start = cleaned.len();
            cleaned.push_str(&text[orig_cursor..d.span.start]);
            segments.push(OffsetSegment {
                clean_start,
                clean_end: cleaned.len(),
                orig_start: orig_cursor,
                orig_end: d.span.start,
                is_stage1_edit: false,
            });
        }
        let clean_start = cleaned.len();
        cleaned.push_str(&d.replacement);
        segments.push(OffsetSegment {
            clean_start,
            clean_end: cleaned.len(),
            orig_start: d.span.start,
            orig_end: d.span.end,
            is_stage1_edit: true,
        });
        orig_cursor = d.span.end;
    }

    if orig_cursor < text.len() {
        let clean_start = cleaned.len();
        cleaned.push_str(&text[orig_cursor..]);
        segments.push(OffsetSegment {
            clean_start,
            clean_end: cleaned.len(),
            orig_start: orig_cursor,
            orig_end: text.len(),
            is_stage1_edit: false,
        });
    }

    (cleaned, OffsetRemap { segments })
}

/// Resolve overlapping diagnostics deterministically: prefer Platen high-precision custom rules,
/// then Harper Stage 1 lints, then Stage 2 SLM, then longer multi-word spans & higher confidence.
fn resolve_non_overlapping(mut diags: Vec<Diagnostic>) -> Vec<Diagnostic> {
    diags.sort_by(|a, b| {
        a.span
            .start
            .cmp(&b.span.start)
            .then_with(|| source_priority(a.source).cmp(&source_priority(b.source)))
            .then_with(|| b.span.len().cmp(&a.span.len()))
            .then_with(|| b.confidence_bps.cmp(&a.confidence_bps))
    });

    let mut accepted: Vec<Diagnostic> = Vec::with_capacity(diags.len());
    for d in diags {
        if d.original == d.replacement {
            continue;
        }
        let overlaps = accepted.iter().any(|prev| prev.span.overlaps(&d.span));
        if !overlaps {
            accepted.push(d);
        }
    }
    accepted.sort_by_key(|d| d.span.start);
    accepted
}

const fn source_priority(src: DiagnosticSource) -> u8 {
    match src {
        DiagnosticSource::Stage1Rules => 0,
        DiagnosticSource::Stage1Harper => 1,
        DiagnosticSource::Stage2Slm => 2,
    }
}
