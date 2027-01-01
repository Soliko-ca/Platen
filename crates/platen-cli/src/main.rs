mod eval;

use std::fs;
use std::io::{self, IsTerminal, Read};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use platen_core::{
    CheckOptions, CheckResult, DiagnosticSource, DiffSegment, MockSlmBackend, PipelineMode,
    PlatenPipeline,
};
use platen_engine_llama::{
    default_models_dir, discover_local_models, DecodingMode, LlamaEngine, LlamaModelConfig,
    ModelPreset,
};

#[derive(Debug, Parser)]
#[command(
    name = "platen",
    version,
    about = "Platen — 100% Local • Offline • Zero Telemetry • Voice-Preserving Writing Assistant"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect text from a file or stdin and report minimal spelling/grammar diagnostics.
    Check(CheckArgs),
    /// Apply accepted local fixes to a file or stdin and output the corrected text.
    Fix(FixArgs),
    /// List local GGUF models discovered on disk (strictly offline, zero downloads).
    Models,
    /// Benchmark Stage 1 deterministic latency against Platen's <5 ms target.
    Bench(BenchArgs),
    /// Run offline English spelling, grammar & voice-preservation evaluation suite.
    Eval(EvalArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDecodingMode {
    Minimal,
    Gbnf,
}

#[derive(Debug, Args)]
struct SharedEngineArgs {
    /// Keep author's voice, cadence, and casual contractions locked (default: true).
    #[arg(long, default_value_t = true, action = clap::ArgAction::SetTrue, conflicts_with = "no_preserve_tone")]
    preserve_tone: bool,

    /// Unlock optional clarity & conciseness suggestions in addition to spelling/grammar.
    #[arg(long, default_value_t = false)]
    no_preserve_tone: bool,

    /// Path to a local `.gguf` model file for Stage 2 inference (e.g. Qwen3-1.7B-Q4_K_M.gguf).
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Run Stage 1 deterministic rules + Harper spellchecker only (skip Stage 2 SLM).
    #[arg(long, default_value_t = false, conflicts_with = "stage2_only")]
    stage1_only: bool,

    /// Run Stage 2 local SLM ONLY with ZERO Stage 1 spellchecker/rules (for pure-LLM ablations).
    #[arg(long, default_value_t = false)]
    stage2_only: bool,

    /// Force Stage 2 SLM check on all sentences (skipping selective trigger heuristics).
    #[arg(long, default_value_t = false)]
    force_stage2: bool,

    /// Disable Stage 3 Voice-Preservation Guardrail (for raw-LLM ablation comparisons).
    #[arg(long, default_value_t = false)]
    no_guardrail: bool,

    /// Stage 2 SLM decoding strategy (`minimal` sentence minimal-edit + diff vs `gbnf` JSON spans).
    #[arg(long, value_enum, default_value_t = CliDecodingMode::Minimal)]
    decoding: CliDecodingMode,

    /// Use the built-in MockSlmBackend (useful for testing Stage 2 + Stage 3 guardrail locally).
    #[arg(long, default_value_t = false)]
    mock_slm: bool,

    /// Additional personal dictionary words (comma-separated) to ignore.
    #[arg(long, value_delimiter = ',')]
    dict: Vec<String>,
}

#[derive(Debug, Args)]
struct CheckArgs {
    /// Input text file path (omit or pass `-` to read from stdin).
    file: Option<PathBuf>,

    /// Emit full structured JSON report.
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Show inline token-level diff against original text.
    #[arg(long, default_value_t = false)]
    diff: bool,

    #[command(flatten)]
    engine: SharedEngineArgs,
}

#[derive(Debug, Args)]
struct FixArgs {
    /// Input text file path (omit or pass `-` to read from stdin).
    file: Option<PathBuf>,

    /// Write corrected text back to the input file in place.
    #[arg(long, short = 'i', default_value_t = false)]
    in_place: bool,

    /// Emit full structured JSON report (including corrected_text).
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Show inline token-level diff instead of raw fixed text.
    #[arg(long, default_value_t = false)]
    diff: bool,

    #[command(flatten)]
    engine: SharedEngineArgs,
}

#[derive(Debug, Args)]
struct BenchArgs {
    /// Optional input file to benchmark (defaults to built-in multi-paragraph email corpus).
    file: Option<PathBuf>,

    /// Number of timed iterations after lexicon warmup.
    #[arg(long, default_value_t = 100)]
    iterations: usize,
}

#[derive(Debug, Args)]
struct EvalArgs {
    /// Path to a Platen JSONL eval file or benchmark directory (defaults to `evals/platen_bench_v2`).
    dataset: Option<PathBuf>,

    /// Optional standard M^2 / ERRANT `.m2` file (e.g. CWEB, BEA-2019, CoNLL-2014).
    #[arg(long, value_name = "M2_FILE")]
    m2: Option<PathBuf>,

    /// Optional JFLEG-format source file (one sentence per line).
    #[arg(long, value_name = "SRC_FILE")]
    jfleg_src: Option<PathBuf>,

    /// Comma-separated JFLEG reference files (e.g. `dev.ref0,dev.ref1,dev.ref2,dev.ref3`).
    #[arg(long, value_delimiter = ',', value_name = "REF_FILES")]
    jfleg_refs: Vec<PathBuf>,

    /// Emit full structured JSON eval report.
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Number of sample misses to display in human summary (0 hides misses).
    #[arg(long, default_value_t = 15)]
    show_misses: usize,

    /// Optional cap on number of cases to evaluate (takes the first N cases deterministically).
    #[arg(long, value_name = "N")]
    limit: Option<usize>,

    /// Optional file path to write 1-per-line corrected predictions (for official ERRANT/M^2/GLEU tools).
    #[arg(long, value_name = "FILE")]
    predictions_out: Option<PathBuf>,

    #[command(flatten)]
    engine: SharedEngineArgs,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("platen error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Commands::Check(args) => {
            let input = read_input(args.file.as_ref())?;
            let (pipeline, options) = build_pipeline(&args.engine)?;
            let result = pipeline.check(&input, &options);

            if args.json {
                let json = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
                println!("{json}");
            } else {
                print_human_check(&result, args.diff);
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Fix(args) => {
            let input = read_input(args.file.as_ref())?;
            let (pipeline, options) = build_pipeline(&args.engine)?;
            let result = pipeline.check(&input, &options);

            if args.in_place {
                let Some(ref path) = args.file else {
                    return Err("--in-place requires a file path argument".to_string());
                };
                if path.as_os_str() == "-" {
                    return Err("--in-place cannot be used with stdin (`-`)".to_string());
                }
                fs::write(path, &result.corrected_text)
                    .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
                eprintln!(
                    "Platen • 100% Local • 0 bytes sent | Applied {} fix(es) to {} in {:.2} ms",
                    result.diagnostics.len(),
                    path.display(),
                    result.metrics.total_ms
                );
            } else if args.json {
                let json = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
                println!("{json}");
            } else if args.diff {
                println!("{}", render_diff(&result.diff, io::stdout().is_terminal()));
                print_footer_stderr(&result);
            } else {
                print!("{}", result.corrected_text);
                if !result.corrected_text.ends_with('\n') && io::stdout().is_terminal() {
                    println!();
                }
                print_footer_stderr(&result);
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Models => {
            let dir = default_models_dir();
            let models = discover_local_models();
            println!("Platen Local Models (100% Offline • 0 bytes sent)");
            println!("Default local models directory: {}", dir.display());
            println!(
                "Recommended Desktop Stage 2 model: {} ({})",
                ModelPreset::Qwen3_1_7B.display_name(),
                ModelPreset::Qwen3_1_7B.recommended_filename()
            );
            println!();
            if models.is_empty() {
                println!("No local .gguf files found yet.");
                println!("Stage 1 deterministic Rust rules work immediately with zero model files.");
                println!("To enable Stage 2 local SLM, place a .gguf file in the directory above or pass `--model /path/to/model.gguf`.");
            } else {
                println!("Discovered {} local model(s):", models.len());
                for m in models {
                    let mb = m.size_bytes as f64 / (1024.0 * 1024.0);
                    println!(
                        "  - {} ({:.1} MB) [{}]\n    {}",
                        m.name,
                        mb,
                        m.preset.display_name(),
                        m.path.display()
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Bench(args) => {
            let sample = match args.file {
                Some(ref p) => read_input(Some(p))?,
                None => "Hi Clara,\n\nI recieved you're email about the proposal we discuss yesterday. \
                         I dont want to miss teh deadline on our side, and we could of sent a update \
                         earlier. Lets make sure the the timeline aligns with you're priorities before \
                         we share it with the broader team.\n\nBest,\nJames\n"
                    .to_string(),
            };

            let pipeline = PlatenPipeline::stage1_only();
            let opts = CheckOptions::default().stage1_only();

            // Warmup static SymSpell lexicon.
            let warmup = pipeline.check(&sample, &opts);

            let iters = args.iterations.max(1);
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let res = pipeline.check(&sample, &opts);
                times.push(res.metrics.stage1_ms);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let median = times[iters / 2];
            let p95 = times[((iters as f64) * 0.95).floor() as usize % iters];
            let max = *times.last().unwrap_or(&0.0);

            println!("Platen Stage 1 Benchmark ({iters} iterations • 100% Local • 0 bytes sent)");
            println!("  Input size:    {} bytes ({} words)", sample.len(), sample.split_whitespace().count());
            println!("  Issues caught: {}", warmup.diagnostics.len());
            println!("  Median:        {median:.3} ms  (target: <5.000 ms)");
            println!("  P95:           {p95:.3} ms");
            println!("  Max:           {max:.3} ms");
            println!(
                "  Status:        {}",
                if median < 5.0 { "PASS (<5 ms target met)" } else { "SLOW (>=5 ms)" }
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Eval(args) => {
            let (dataset_name, mut cases) = if let Some(ref m2_path) = args.m2 {
                let cases = eval::load_m2_cases(m2_path)?;
                (format!("M2 ({})", m2_path.display()), cases)
            } else if let Some(ref src) = args.jfleg_src {
                let cases = eval::load_jfleg_cases(src, &args.jfleg_refs)?;
                (format!("JFLEG ({})", src.display()), cases)
            } else {
                let path = args
                    .dataset
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("evals/platen_bench_v2"));
                let cases = eval::load_jsonl_path(&path)?;
                (path.display().to_string(), cases)
            };

            if let Some(n) = args.limit {
                cases.truncate(n);
            }

            let (pipeline, options) = build_pipeline(&args.engine)?;
            let (report, predictions) = eval::run_eval(dataset_name, &cases, &pipeline, &options);

            if let Some(ref out_path) = args.predictions_out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)
                            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
                    }
                }
                let mut body = predictions.join("\n");
                body.push('\n');
                fs::write(out_path, body)
                    .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
            }

            if args.json {
                let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                println!("{json}");
            } else {
                eval::print_report(&report, args.show_misses);
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn build_pipeline(args: &SharedEngineArgs) -> Result<(PlatenPipeline, CheckOptions), String> {
    let preserve_tone = !args.no_preserve_tone && args.preserve_tone;
    let mut options = CheckOptions::default().with_preserve_tone(preserve_tone);
    options.enable_guardrail = !args.no_guardrail;
    options.personal_dictionary = args.dict.clone();

    if args.stage2_only {
        options.mode = PipelineMode::Stage2Only;
        options.enable_stage2 = true;
        options.force_stage2 = true;
    } else if args.stage1_only {
        options.mode = PipelineMode::Stage1Only;
        options.enable_stage2 = false;
        options.force_stage2 = false;
    } else {
        options.mode = PipelineMode::Hybrid;
        options.enable_stage2 = true;
        options.force_stage2 = args.force_stage2;
    }

    if args.mock_slm {
        let pipeline = PlatenPipeline::with_backend(Arc::new(MockSlmBackend::default()));
        return Ok((pipeline, options));
    }

    if let Some(ref model_path) = args.model {
        let mut cfg = LlamaModelConfig::from_path(model_path);
        cfg.decoding_mode = match args.decoding {
            CliDecodingMode::Minimal => DecodingMode::MinimalEditSentence,
            CliDecodingMode::Gbnf => DecodingMode::GbnfJson,
        };
        let engine = LlamaEngine::from_config(cfg).map_err(|e| e.to_string())?;
        return Ok((PlatenPipeline::with_backend(Arc::new(engine)), options));
    }

    if args.stage2_only {
        return Err("--stage2-only requires `--model <PATH.gguf>` or `--mock-slm`".to_string());
    }

    Ok((PlatenPipeline::stage1_only(), options))
}

fn read_input(file: Option<&PathBuf>) -> Result<String, String> {
    match file {
        Some(path) if path.as_os_str() != "-" => {
            fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))
        }
        _ => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("failed to read stdin: {e}"))?;
            Ok(buf)
        }
    }
}

fn print_human_check(result: &CheckResult, show_diff: bool) {
    let color = io::stdout().is_terminal();
    let tone_label = if result.preserve_tone {
        "Preserve my tone: LOCKED"
    } else {
        "Preserve my tone: UNLOCKED (clarity nudges enabled)"
    };

    println!(
        "Platen • 100% Local • Offline • {} bytes sent  |  {}",
        result.metrics.bytes_sent, tone_label
    );

    if result.diagnostics.is_empty() {
        println!("No issues found — your draft looks clean.");
    } else {
        println!("\nFound {} suggestion(s):", result.diagnostics.len());
        for (i, d) in result.diagnostics.iter().enumerate() {
            let stage = match d.source {
                DiagnosticSource::Stage1Rules => "Stage 1 Rules",
                DiagnosticSource::Stage1Harper => "Stage 1 Harper",
                DiagnosticSource::Stage2Slm => "Stage 2 SLM",
            };
            println!(
                "  {}. [{stage} • {:?}] \"{}\" -> \"{}\"  ({})",
                i + 1,
                d.kind,
                d.original,
                d.replacement,
                d.message
            );
        }
    }

    if !result.blocked_rewrites.is_empty() {
        println!(
            "\nVoice guardrail blocked {} heavy rewrite(s):",
            result.blocked_rewrites.len()
        );
        for b in &result.blocked_rewrites {
            println!("  - Blocked ({:.0}% change): {}", b.token_change_ratio * 100.0, b.reason);
        }
    }

    if show_diff && !result.diagnostics.is_empty() {
        println!("\nMinimal diff:");
        println!("{}", render_diff(&result.diff, color));
    }

    println!(
        "\nLatency: total {:.2} ms (Stage 1: {:.2} ms, Stage 2: {:.2} ms, Guardrail: {:.2} ms) | Engine: {}",
        result.metrics.total_ms,
        result.metrics.stage1_ms,
        result.metrics.stage2_ms,
        result.metrics.guardrail_ms,
        result.metrics.stage2_backend_name
    );
}

fn print_footer_stderr(result: &CheckResult) {
    eprintln!(
        "Platen • 100% Local • {} bytes sent | {} fix(es) in {:.2} ms (Stage 1: {:.2} ms)",
        result.metrics.bytes_sent,
        result.diagnostics.len(),
        result.metrics.total_ms,
        result.metrics.stage1_ms
    );
}

fn render_diff(segments: &[DiffSegment], ansi_color: bool) -> String {
    let mut out = String::new();
    for seg in segments {
        match seg {
            DiffSegment::Equal(s) => out.push_str(s),
            DiffSegment::Delete(s) => {
                if ansi_color {
                    out.push_str("\x1b[31;9m");
                    out.push_str(s);
                    out.push_str("\x1b[0m");
                } else {
                    out.push_str("[-");
                    out.push_str(s);
                    out.push_str("-]");
                }
            }
            DiffSegment::Insert(s) => {
                if ansi_color {
                    out.push_str("\x1b[32;1m");
                    out.push_str(s);
                    out.push_str("\x1b[0m");
                } else {
                    out.push_str("[+");
                    out.push_str(s);
                    out.push_str("+]");
                }
            }
        }
    }
    out
}
