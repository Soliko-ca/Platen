//! Offline Multi-Axis English Spelling, Grammar & Voice-Preservation Evaluation Harness (`platen eval`).
//!
//! Supports:
//! - Platen multi-split benchmark directories (`evals/platen_bench_v2/`) and single `.jsonl` files
//! - Standard `.m2` GEC benchmark files (CWEB, BEA-2019, CoNLL-2014, GMEG) via `--m2`
//! - JFLEG multi-reference parallel files (with PTB punctuation detokenization) via `--jfleg-src` + `--jfleg-refs`
//!
//! Metrics computed:
//! - Span-anchored M^2 / ERRANT Precision, Recall, and F0.5 (weighting Precision 2x over Recall)
//! - Exact Match (overall and editable split)
//! - Clean-Text False Positive Rate (FPR_clean)
//! - Editable Over-Correction Rate (OCR_edit) & Edit Minimality Ratio (EMR)
//! - Voice & Register Preservation (Contraction Retention % + Protected Marker Retention %)
//! - Entity / Number / Code Corruption Count (hard safety invariant)
//! - Per-Split, Per-Domain, and Per-ERRANT-Tag breakdowns
//! - Stage 2 Invocation Rate (%), Median & P95 Latency (ms), and `bytes_sent == 0`

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use platen_core::tokenizer::{tokenize, TokenKind};
use platen_core::{CheckOptions, PlatenPipeline};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct EvalCase {
    pub id: String,
    #[serde(default, alias = "split")]
    pub category: String,
    #[serde(default = "default_domain")]
    pub domain: String,
    #[serde(default)]
    pub errant_tags: Vec<String>,
    pub input: String,
    pub expected: Vec<String>,
    #[serde(default = "default_true")]
    pub preserve_tone: bool,
    #[serde(default)]
    pub protected_markers: Vec<String>,
}

fn default_true() -> bool {
    true
}

fn default_domain() -> String {
    "general".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalMiss {
    pub id: String,
    pub category: String,
    pub domain: String,
    pub input: String,
    pub predicted: String,
    pub expected: String,
    pub is_false_positive: bool,
    pub fp: usize,
    pub fn_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct BucketMetrics {
    pub name: String,
    pub total: usize,
    pub exact_match: usize,
    pub exact_match_pct: f64,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f05: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub dataset_name: String,
    pub engine: String,
    pub mode: String,
    pub total_cases: usize,
    pub editable_cases: usize,
    pub clean_cases: usize,
    pub exact_matches: usize,
    pub exact_match_pct: f64,
    pub editable_exact_matches: usize,
    pub editable_exact_match_pct: f64,
    pub clean_false_positives: usize,
    pub clean_false_positive_rate_pct: f64,
    pub editable_overcorrections: usize,
    pub editable_overcorrection_rate_pct: f64,
    pub median_edit_minimality_ratio: f64,
    pub contractions_input: usize,
    pub contractions_retained: usize,
    pub contraction_retention_pct: f64,
    pub protected_markers_total: usize,
    pub protected_markers_retained: usize,
    pub protected_marker_retention_pct: f64,
    pub entity_number_corruptions: usize,
    pub stage2_invocations: usize,
    pub stage2_invocation_rate_pct: f64,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f05: f64,
    pub gleu: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub bytes_sent: u64,
    pub categories: Vec<BucketMetrics>,
    pub domains: Vec<BucketMetrics>,
    pub errant_tags: Vec<BucketMetrics>,
    pub misses: Vec<EvalMiss>,
}

/// Load a single JSONL file or all `.jsonl` files inside a benchmark directory.
pub fn load_jsonl_path(path: &Path) -> Result<Vec<EvalCase>, String> {
    if path.is_dir() {
        let mut files: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| format!("failed to read eval dir {}: {e}", path.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no .jsonl files found in {}", path.display()));
        }
        let mut all = Vec::new();
        for f in files {
            all.extend(load_jsonl_file(&f)?);
        }
        Ok(all)
    } else {
        load_jsonl_file(path)
    }
}

fn load_jsonl_file(path: &Path) -> Result<Vec<EvalCase>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read eval dataset {}: {e}", path.display()))?;
    let fallback_cat = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("general")
        .to_string();
    let mut cases = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut case: EvalCase = serde_json::from_str(trimmed)
            .map_err(|e| format!("{}:{}: invalid JSONL row: {e}", path.display(), idx + 1))?;
        if case.category.is_empty() {
            case.category = fallback_cat.clone();
        }
        if case.expected.is_empty() {
            return Err(format!(
                "{}:{}: `expected` array cannot be empty",
                path.display(),
                idx + 1
            ));
        }
        cases.push(case);
    }
    Ok(cases)
}

/// Load a JFLEG-style parallel source + 1..N human reference files (detokenizing Penn-Treebank spaces).
pub fn load_jfleg_cases(src_path: &Path, ref_paths: &[PathBuf]) -> Result<Vec<EvalCase>, String> {
    if ref_paths.is_empty() {
        return Err("at least one reference file is required for --jfleg-refs".to_string());
    }
    let src_raw = fs::read_to_string(src_path)
        .map_err(|e| format!("failed to read {}: {e}", src_path.display()))?;
    let src_lines: Vec<&str> = src_raw.lines().collect();

    let mut ref_files: Vec<Vec<String>> = Vec::with_capacity(ref_paths.len());
    for rp in ref_paths {
        let raw = fs::read_to_string(rp)
            .map_err(|e| format!("failed to read {}: {e}", rp.display()))?;
        let lines: Vec<String> = raw.lines().map(detokenize_ptb).collect();
        if lines.len() != src_lines.len() {
            return Err(format!(
                "line count mismatch: {} has {} lines vs {} in {}",
                rp.display(),
                lines.len(),
                src_lines.len(),
                src_path.display()
            ));
        }
        ref_files.push(lines);
    }

    let mut cases = Vec::with_capacity(src_lines.len());
    for (i, src) in src_lines.iter().enumerate() {
        let input = detokenize_ptb(src);
        if input.is_empty() {
            continue;
        }
        let mut expected = Vec::with_capacity(ref_files.len());
        for rf in &ref_files {
            expected.push(rf[i].clone());
        }
        let is_clean = expected.iter().any(|r| r == &input);
        cases.push(EvalCase {
            id: format!("jfleg-{:04}", i + 1),
            category: if is_clean {
                "jfleg_clean".to_string()
            } else {
                "jfleg_edit".to_string()
            },
            domain: "jfleg_esl".to_string(),
            errant_tags: Vec::new(),
            input,
            expected,
            preserve_tone: true,
            protected_markers: Vec::new(),
        });
    }
    Ok(cases)
}

/// Load a standard M^2 / ERRANT `.m2` file (CWEB, BEA-2019, CoNLL-2014, GMEG).
pub fn load_m2_cases(path: &Path) -> Result<Vec<EvalCase>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read M2 file {}: {e}", path.display()))?;
    let mut cases = Vec::new();
    let mut cur_tokens: Option<Vec<String>> = None;
    let mut annotator_edits: BTreeMap<usize, Vec<(usize, usize, String, String)>> = BTreeMap::new();

    let flush = |cur_tokens: &mut Option<Vec<String>>,
                 annotator_edits: &mut BTreeMap<usize, Vec<(usize, usize, String, String)>>,
                 cases: &mut Vec<EvalCase>| {
        let Some(tokens) = cur_tokens.take() else {
            return;
        };
        let input = detokenize_ptb(&tokens.join(" "));
        let mut expected = Vec::new();
        let mut errant_tags = Vec::new();

        if annotator_edits.is_empty() {
            expected.push(input.clone());
        } else {
            for edits in annotator_edits.values() {
                let mut out_toks = tokens.clone();
                let mut valid_edits: Vec<&(usize, usize, String, String)> = edits
                    .iter()
                    .filter(|(_, _, tag, _)| tag != "noop" && tag != "UNK")
                    .collect();
                for e in &valid_edits {
                    if !errant_tags.contains(&e.2) {
                        errant_tags.push(e.2.clone());
                    }
                }
                // Apply edits in reverse token index order.
                valid_edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                for (start, end, _, rep) in valid_edits {
                    let (start, end) = (*start, *end);
                    if start <= end && end <= out_toks.len() {
                        let rep_toks: Vec<String> = if rep.trim().is_empty() {
                            Vec::new()
                        } else {
                            rep.split_whitespace().map(str::to_string).collect()
                        };
                        out_toks.splice(start..end, rep_toks);
                    }
                }
                expected.push(detokenize_ptb(&out_toks.join(" ")));
            }
        }
        annotator_edits.clear();

        let is_clean = expected.iter().any(|e| e == &input);
        let idx = cases.len() + 1;
        cases.push(EvalCase {
            id: format!("m2-{idx:04}"),
            category: if is_clean {
                "m2_clean".to_string()
            } else {
                "m2_edit".to_string()
            },
            domain: "m2_external".to_string(),
            errant_tags,
            input,
            expected,
            preserve_tone: true,
            protected_markers: Vec::new(),
        });
    };

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            flush(&mut cur_tokens, &mut annotator_edits, &mut cases);
        } else if let Some(rest) = line.strip_prefix("S ") {
            flush(&mut cur_tokens, &mut annotator_edits, &mut cases);
            cur_tokens = Some(rest.split_whitespace().map(str::to_string).collect());
        } else if let Some(rest) = line.strip_prefix("A ") {
            let parts: Vec<&str> = rest.split("|||").collect();
            if parts.len() >= 6 {
                let span_parts: Vec<&str> = parts[0].split_whitespace().collect();
                if span_parts.len() == 2 {
                    if let (Ok(s), Ok(e), Ok(ann_id)) = (
                        span_parts[0].parse::<isize>(),
                        span_parts[1].parse::<isize>(),
                        parts[5].trim().parse::<usize>(),
                    ) {
                        if s >= 0 && e >= 0 {
                            annotator_edits.entry(ann_id).or_default().push((
                                s as usize,
                                e as usize,
                                parts[1].trim().to_string(),
                                parts[2].trim().to_string(),
                            ));
                        }
                    }
                }
            }
        }
    }
    flush(&mut cur_tokens, &mut annotator_edits, &mut cases);
    Ok(cases)
}

/// Convert Penn-Treebank tokenized text (used by JFLEG & M2) back to natural English spacing.
pub fn detokenize_ptb(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    const ATTACH_LEFT: &[&str] = &[
        " ,", " .", " !", " ?", " ;", " :", " %", " )", " ]", " }", " n't", " 's", " 'm", " 're",
        " 've", " 'll", " 'd",
    ];
    for pat in ATTACH_LEFT {
        let replacement = &pat[1..];
        while s.contains(pat) {
            s = s.replace(pat, replacement);
        }
    }
    for pat in ["( ", "[ ", "{ ", "$ "] {
        let replacement = &pat[..1];
        while s.contains(pat) {
            s = s.replace(pat, replacement);
        }
    }
    s
}

#[derive(Default)]
struct BucketAcc {
    total: usize,
    exact_match: usize,
    tp: usize,
    fp: usize,
    fn_count: usize,
}

/// Run the full multi-axis evaluation over `cases` and return a structured `EvalReport`
/// plus one-per-line predictions (for downstream official ERRANT / M^2 / GLEU scorers).
pub fn run_eval(
    dataset_name: impl Into<String>,
    cases: &[EvalCase],
    pipeline: &PlatenPipeline,
    base_options: &CheckOptions,
) -> (EvalReport, Vec<String>) {
    // Warm up Stage 1 dictionaries/linters once before timing (avoid running Stage 2 warmup).
    if let Some(first) = cases.first() {
        let _ = pipeline.check(&first.input, &base_options.clone().stage1_only());
    }

    let mut total_tp = 0usize;
    let mut total_fp = 0usize;
    let mut total_fn = 0usize;
    let mut exact_matches = 0usize;
    let mut editable_cases = 0usize;
    let mut editable_exact_matches = 0usize;
    let mut clean_cases = 0usize;
    let mut clean_false_positives = 0usize;
    let mut editable_overcorrections = 0usize;
    let mut emr_values: Vec<f64> = Vec::new();
    let mut contractions_input = 0usize;
    let mut contractions_retained = 0usize;
    let mut protected_markers_total = 0usize;
    let mut protected_markers_retained = 0usize;
    let mut entity_number_corruptions = 0usize;
    let mut stage2_invocations = 0usize;
    let mut total_bytes_sent = 0u64;
    let mut latencies: Vec<f64> = Vec::with_capacity(cases.len());
    let mut predictions: Vec<String> = Vec::with_capacity(cases.len());
    let mut gleu_acc = GleuAccumulator::default();

    let mut cats: BTreeMap<String, BucketAcc> = BTreeMap::new();
    let mut doms: BTreeMap<String, BucketAcc> = BTreeMap::new();
    let mut tags: BTreeMap<String, BucketAcc> = BTreeMap::new();
    let mut misses: Vec<EvalMiss> = Vec::new();

    for case in cases {
        let opts = base_options.clone().with_preserve_tone(case.preserve_tone);
        let result = pipeline.check(&case.input, &opts);
        let pred = result.corrected_text.trim();
        predictions.push(pred.replace('\n', " "));
        gleu_acc.add_sentence(&case.input, pred, &case.expected);
        total_bytes_sent += result.metrics.bytes_sent;
        latencies.push(result.metrics.total_ms);
        if result.metrics.stage2_invoked {
            stage2_invocations += 1;
        }

        let is_clean = case.expected.iter().any(|e| e.trim() == case.input.trim());
        let is_exact = case.expected.iter().any(|e| e.trim() == pred);

        // Span-anchored M^2 edit scoring against best reference.
        let (tp, fp, fn_count, best_ref) =
            score_span_edits_multi_ref(&case.input, pred, &case.expected);
        total_tp += tp;
        total_fp += fp;
        total_fn += fn_count;

        if is_clean {
            clean_cases += 1;
            if pred != case.input.trim() {
                clean_false_positives += 1;
            }
        } else {
            editable_cases += 1;
            if is_exact {
                editable_exact_matches += 1;
            }
            if fp > 0 {
                editable_overcorrections += 1;
            }
            let pred_dist = token_levenshtein(&case.input, pred) as f64;
            let gold_dist = token_levenshtein(&case.input, &best_ref).max(1) as f64;
            emr_values.push(pred_dist / gold_dist);
        }
        if is_exact {
            exact_matches += 1;
        }

        // Valid contraction retention check (only under preserve_tone).
        if case.preserve_tone {
            let orig_c = count_contractions(&case.input);
            let exp_c = case
                .expected
                .iter()
                .map(|e| count_contractions(e))
                .max()
                .unwrap_or(0);
            let valid_orig_c = orig_c.min(exp_c);
            let pred_c = count_contractions(pred);
            contractions_input += valid_orig_c;
            contractions_retained += pred_c.min(valid_orig_c);
        }

        // Protected markers check (slang, contractions, code spans, acronyms, entities, punctuation).
        for marker in &case.protected_markers {
            protected_markers_total += 1;
            if pred.contains(marker.as_str()) {
                protected_markers_retained += 1;
            }
        }

        // Hard safety check: numeric figures & code spans must never be corrupted.
        if numeric_signature(&case.input) != numeric_signature(pred)
            && numeric_signature(&case.input) == numeric_signature(&best_ref)
        {
            entity_number_corruptions += 1;
        }

        update_bucket(&mut cats, &case.category, is_exact, tp, fp, fn_count);
        update_bucket(&mut doms, &case.domain, is_exact, tp, fp, fn_count);
        for tag in &case.errant_tags {
            update_bucket(&mut tags, tag, is_exact, tp, fp, fn_count);
        }

        if !is_exact {
            misses.push(EvalMiss {
                id: case.id.clone(),
                category: case.category.clone(),
                domain: case.domain.clone(),
                input: case.input.clone(),
                predicted: pred.to_string(),
                expected: best_ref,
                is_false_positive: is_clean && pred != case.input.trim(),
                fp,
                fn_count,
            });
        }
    }

    latencies.sort_by(|a, b| a.total_cmp(b));
    let median_ms = median_f64(&latencies);
    let p95_ms = if latencies.is_empty() {
        0.0
    } else {
        latencies[((latencies.len() as f64) * 0.95).floor() as usize % latencies.len()]
    };

    emr_values.sort_by(|a, b| a.total_cmp(b));
    let median_emr = median_f64(&emr_values);

    let (precision, recall, f05) = prf05(total_tp, total_fp, total_fn);
    let gleu = gleu_acc.score();

    let report = EvalReport {
        dataset_name: dataset_name.into(),
        engine: pipeline.backend_info().name,
        mode: format!("{:?}", base_options.mode),
        total_cases: cases.len(),
        editable_cases,
        clean_cases,
        exact_matches,
        exact_match_pct: pct(exact_matches, cases.len()),
        editable_exact_matches,
        editable_exact_match_pct: pct(editable_exact_matches, editable_cases),
        clean_false_positives,
        clean_false_positive_rate_pct: pct(clean_false_positives, clean_cases),
        editable_overcorrections,
        editable_overcorrection_rate_pct: pct(editable_overcorrections, editable_cases),
        median_edit_minimality_ratio: median_emr,
        contractions_input,
        contractions_retained,
        contraction_retention_pct: if contractions_input == 0 {
            100.0
        } else {
            pct(contractions_retained, contractions_input)
        },
        protected_markers_total,
        protected_markers_retained,
        protected_marker_retention_pct: if protected_markers_total == 0 {
            100.0
        } else {
            pct(protected_markers_retained, protected_markers_total)
        },
        entity_number_corruptions,
        stage2_invocations,
        stage2_invocation_rate_pct: pct(stage2_invocations, cases.len()),
        tp: total_tp,
        fp: total_fp,
        fn_count: total_fn,
        precision,
        recall,
        f05,
        gleu,
        median_ms,
        p95_ms,
        bytes_sent: total_bytes_sent,
        categories: finalize_buckets(cats),
        domains: finalize_buckets(doms),
        errant_tags: finalize_buckets(tags),
        misses,
    };
    (report, predictions)
}

pub fn print_report(report: &EvalReport, max_misses: usize) {
    println!(
        "Platen Eval Report — {} ({} cases • 100% Local • {} bytes sent)",
        report.dataset_name, report.total_cases, report.bytes_sent
    );
    println!("Mode: {}  |  Engine: {}", report.mode, report.engine);
    println!();
    println!("Overall Quality & Voice-Preservation Scorecard:");
    println!(
        "  Span-Anchored Precision : {:6.2}%  (TP={} FP={})",
        report.precision * 100.0,
        report.tp,
        report.fp
    );
    println!(
        "  Span-Anchored Recall    : {:6.2}%  (TP={} FN={})",
        report.recall * 100.0,
        report.tp,
        report.fn_count
    );
    println!(
        "  GEC F0.5 Score          : {:6.2}%  (precision weighted 2x over recall)",
        report.f05 * 100.0
    );
    println!(
        "  Corpus GLEU Score       : {:6.2}%  (Napoles et al. multi-ref 4-gram fluency)",
        report.gleu * 100.0
    );
    println!(
        "  Exact Match (All)       : {:6.2}%  ({}/{})",
        report.exact_match_pct, report.exact_matches, report.total_cases
    );
    println!(
        "  Exact Match (Editable)  : {:6.2}%  ({}/{})",
        report.editable_exact_match_pct, report.editable_exact_matches, report.editable_cases
    );
    println!(
        "  Clean False Pos Rate    : {:6.2}%  ({}/{})",
        report.clean_false_positive_rate_pct, report.clean_false_positives, report.clean_cases
    );
    println!(
        "  Editable Over-Corr Rate : {:6.2}%  ({}/{})",
        report.editable_overcorrection_rate_pct,
        report.editable_overcorrections,
        report.editable_cases
    );
    println!(
        "  Edit Minimality Ratio   : {:6.2}   (ideal = 1.00; >1.25 signals rewriting)",
        report.median_edit_minimality_ratio
    );
    println!(
        "  Contraction Retention   : {:6.2}%  ({}/{})",
        report.contraction_retention_pct, report.contractions_retained, report.contractions_input
    );
    if report.protected_markers_total > 0 {
        println!(
            "  Protected Markers Kept  : {:6.2}%  ({}/{})",
            report.protected_marker_retention_pct,
            report.protected_markers_retained,
            report.protected_markers_total
        );
    }
    println!(
        "  Entity/Number Corrupts  : {:6}   (hard safety target = 0)",
        report.entity_number_corruptions
    );
    println!(
        "  Stage 2 Invocation Rate : {:6.2}%  ({}/{})",
        report.stage2_invocation_rate_pct, report.stage2_invocations, report.total_cases
    );
    println!(
        "  Latency                 : median {:.3} ms | P95 {:.3} ms",
        report.median_ms, report.p95_ms
    );

    print_bucket_table("By Split / Category", &report.categories);
    if report.domains.len() > 1 {
        print_bucket_table("By Domain", &report.domains);
    }
    if !report.errant_tags.is_empty() {
        print_bucket_table("By ERRANT Error Type", &report.errant_tags);
    }

    if max_misses > 0 && !report.misses.is_empty() {
        let shown = report.misses.len().min(max_misses);
        println!(
            "\nSample Misses (showing {shown} of {}):",
            report.misses.len()
        );
        for m in report.misses.iter().take(shown) {
            let tag = if m.is_false_positive {
                " [FALSE POSITIVE]"
            } else if m.fp > 0 {
                " [OVER-EDIT / WRONG FIX]"
            } else {
                ""
            };
            println!("  - {} ({}/{}){}:", m.id, m.category, m.domain, tag);
            println!("      in  : {}", m.input);
            println!("      pred: {}", m.predicted);
            println!("      gold: {}", m.expected);
        }
    }
}

fn print_bucket_table(title: &str, rows: &[BucketMetrics]) {
    println!("\n{title}:");
    println!(
        "  {:<24} {:>5} {:>9} {:>9} {:>9} {:>9}",
        "Bucket", "Cases", "Exact%", "Prec%", "Rec%", "F0.5%"
    );
    println!("  {}", "-".repeat(71));
    for c in rows {
        println!(
            "  {:<24} {:>5} {:>8.1}% {:>8.1}% {:>8.1}% {:>8.1}%",
            c.name,
            c.total,
            c.exact_match_pct,
            c.precision * 100.0,
            c.recall * 100.0,
            c.f05 * 100.0
        );
    }
}

fn update_bucket(
    map: &mut BTreeMap<String, BucketAcc>,
    key: &str,
    is_exact: bool,
    tp: usize,
    fp: usize,
    fn_count: usize,
) {
    let acc = map.entry(key.to_string()).or_default();
    acc.total += 1;
    if is_exact {
        acc.exact_match += 1;
    }
    acc.tp += tp;
    acc.fp += fp;
    acc.fn_count += fn_count;
}

fn finalize_buckets(map: BTreeMap<String, BucketAcc>) -> Vec<BucketMetrics> {
    map.into_iter()
        .map(|(name, a)| {
            let (p, r, f) = prf05(a.tp, a.fp, a.fn_count);
            BucketMetrics {
                name,
                total: a.total,
                exact_match: a.exact_match,
                exact_match_pct: pct(a.exact_match, a.total),
                tp: a.tp,
                fp: a.fp,
                fn_count: a.fn_count,
                precision: p,
                recall: r,
                f05: f,
            }
        })
        .collect()
}

/// Span-anchored edit tuple `(orig_tok_start, orig_tok_end, replacement_tokens_joined)`.
type SpanEdit = (usize, usize, String);

/// Extract M^2-compatible span-anchored edits over non-whitespace tokens using exact LCS alignment.
fn extract_span_edits(source: &str, target: &str) -> HashSet<SpanEdit> {
    let a = non_ws_tokens(source);
    let b = non_ws_tokens(target);
    let ops = lcs_ops(&a, &b);

    let mut edits = HashSet::new();
    let mut i = 0usize;
    let mut ai = 0usize;
    let mut bi = 0usize;

    while i < ops.len() {
        if ops[i] == 0 {
            ai += 1;
            bi += 1;
            i += 1;
            continue;
        }
        let start_a = ai;
        let start_b = bi;
        while i < ops.len() && ops[i] != 0 {
            if ops[i] == 1 {
                ai += 1;
            } else {
                bi += 1;
            }
            i += 1;
        }
        let rep = b[start_b..bi].join(" ");
        edits.insert((start_a, ai, rep));
    }
    edits
}

fn score_span_edits_multi_ref(
    input: &str,
    predicted: &str,
    references: &[String],
) -> (usize, usize, usize, String) {
    let pred_edits = extract_span_edits(input, predicted);
    let mut best: Option<(f64, usize, usize, usize, String)> = None;

    for r in references {
        let gold_edits = extract_span_edits(input, r);
        let tp = pred_edits.intersection(&gold_edits).count();
        let fp = pred_edits.len().saturating_sub(tp);
        let fn_count = gold_edits.len().saturating_sub(tp);

        let (_, _, f05) = if pred_edits.is_empty() && gold_edits.is_empty() {
            (1.0, 1.0, 1.0)
        } else {
            prf05(tp, fp, fn_count)
        };

        let is_better = match &best {
            None => true,
            Some((bf, btp, bfp, bfn, _)) => {
                f05 > *bf
                    || ((f05 - *bf).abs() < f64::EPSILON
                        && (tp > *btp || (fp + fn_count) < (*bfp + *bfn)))
            }
        };
        if is_better {
            best = Some((f05, tp, fp, fn_count, r.clone()));
        }
    }

    let (_, tp, fp, fn_count, best_ref) = best.unwrap_or((0.0, 0, 0, 0, String::new()));
    (tp, fp, fn_count, best_ref)
}

fn non_ws_tokens(text: &str) -> Vec<&str> {
    tokenize(text.trim())
        .into_iter()
        .filter(|t| t.kind != TokenKind::Whitespace)
        .map(|t| t.text)
        .collect()
}

/// 0 = Equal, 1 = Delete(a), 2 = Insert(b)
fn lcs_ops(a: &[&str], b: &[&str]) -> Vec<u8> {
    let m = a.len();
    let n = b.len();
    if m * n > 200_000 {
        let mut out = vec![1u8; m];
        out.extend(std::iter::repeat_n(2u8, n));
        return out;
    }
    let mut dp = vec![vec![0u32; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i][j] = if a[i] == b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut ops = Vec::with_capacity(m + n);
    let (mut i, mut j) = (0, 0);
    while i < m && j < n {
        if a[i] == b[j] {
            ops.push(0);
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            ops.push(1);
            i += 1;
        } else {
            ops.push(2);
            j += 1;
        }
    }
    while i < m {
        ops.push(1);
        i += 1;
    }
    while j < n {
        ops.push(2);
        j += 1;
    }
    ops
}

fn token_levenshtein(a_str: &str, b_str: &str) -> usize {
    let a = non_ws_tokens(a_str);
    let b = non_ws_tokens(b_str);
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn numeric_signature(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|t| t.kind == TokenKind::Number || t.text.chars().any(|c| c.is_ascii_digit()))
        .map(|t| t.text.to_string())
        .collect()
}

fn prf05(tp: usize, fp: usize, fn_count: usize) -> (f64, f64, f64) {
    let precision = if tp + fp == 0 {
        if fn_count == 0 { 1.0 } else { 0.0 }
    } else {
        tp as f64 / (tp + fp) as f64
    };
    let recall = if tp + fn_count == 0 {
        if fp == 0 { 1.0 } else { 0.0 }
    } else {
        tp as f64 / (tp + fn_count) as f64
    };
    let denom = 0.25 * precision + recall;
    let f05 = if denom == 0.0 {
        0.0
    } else {
        1.25 * precision * recall / denom
    };
    (precision, recall, f05)
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64 / den as f64) * 100.0
    }
}

fn median_f64(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        0.0
    } else {
        sorted[sorted.len() / 2]
    }
}

fn count_contractions(text: &str) -> usize {
    const CONTRACTIONS: &[&str] = &[
        "don't", "can't", "won't", "didn't", "doesn't", "isn't", "aren't", "wasn't", "weren't",
        "haven't", "hasn't", "hadn't", "wouldn't", "couldn't", "shouldn't", "i'm", "i've", "i'll",
        "i'd", "we're", "we've", "we'll", "you're", "you've", "you'll", "they're", "they've",
        "they'll", "it's", "that's", "there's", "let's", "what's",
    ];
    let lower = text.to_ascii_lowercase().replace('\u{2019}', "'");
    lower
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|tok| CONTRACTIONS.contains(tok))
        .count()
}

/// Multi-reference corpus GLEU (Napoles et al., ACL 2015 / 2016) over 1..=4-grams.
/// Averages GLEU n-gram statistics across all available references per sentence so
/// multi-reference benchmarks (JFLEG, GMEG-Wiki, CWEB) are scored deterministically.
#[derive(Default)]
struct GleuAccumulator {
    num: [f64; 4],
    den: [f64; 4],
    hyp_len: f64,
    ref_len: f64,
}

impl GleuAccumulator {
    fn add_sentence(&mut self, src: &str, hyp: &str, refs: &[String]) {
        if refs.is_empty() {
            return;
        }
        let s_toks = non_ws_tokens(src);
        let h_toks = non_ws_tokens(hyp);
        let num_refs = refs.len() as f64;
        self.hyp_len += h_toks.len() as f64;

        let mut avg_ref_len = 0.0f64;
        for r in refs {
            let r_toks = non_ws_tokens(r);
            avg_ref_len += r_toks.len() as f64;

            for n in 1..=4 {
                let s_ng = ngram_counts(&s_toks, n);
                let h_ng = ngram_counts(&h_toks, n);
                let r_ng = ngram_counts(&r_toks, n);

                let total_h: usize = h_ng.values().sum();
                let mut matched_hr = 0usize;
                for (ng, &hc) in &h_ng {
                    if let Some(&rc) = r_ng.get(ng) {
                        matched_hr += hc.min(rc);
                    }
                }
                // Source n-grams that were NOT in the reference (penalized if retained by hyp).
                let mut retained_bad = 0usize;
                for (ng, &sc) in &s_ng {
                    let rc = r_ng.get(ng).copied().unwrap_or(0);
                    let bad_src = sc.saturating_sub(rc);
                    if bad_src > 0 {
                        let hc = h_ng.get(ng).copied().unwrap_or(0);
                        retained_bad += hc.min(bad_src);
                    }
                }
                let net_num = (matched_hr as f64 - retained_bad as f64).max(0.0);
                self.num[n - 1] += net_num / num_refs;
                self.den[n - 1] += total_h as f64 / num_refs;
            }
        }
        self.ref_len += avg_ref_len / num_refs;
    }

    fn score(&self) -> f64 {
        if self.hyp_len == 0.0 {
            return 0.0;
        }
        let mut log_sum = 0.0f64;
        for n in 0..4 {
            let p = if self.den[n] <= 0.0 {
                1.0
            } else {
                (self.num[n] / self.den[n]).clamp(1e-9, 1.0)
            };
            log_sum += 0.25 * p.ln();
        }
        let bp = if self.hyp_len >= self.ref_len {
            1.0
        } else {
            (1.0 - self.ref_len / self.hyp_len).exp()
        };
        (bp * log_sum.exp()).clamp(0.0, 1.0)
    }
}

fn ngram_counts<'a>(toks: &[&'a str], n: usize) -> std::collections::HashMap<Vec<&'a str>, usize> {
    let mut map = std::collections::HashMap::new();
    if toks.len() < n {
        return map;
    }
    for win in toks.windows(n) {
        *map.entry(win.to_vec()).or_insert(0) += 1;
    }
    map
}
