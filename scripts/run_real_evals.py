#!/usr/bin/env python3
"""Run Platen across the real-world multi-benchmark suite (`evals/external/suites/`)
and produce a unified Markdown + JSON comparison leaderboard.

Examples:
  # 1. Run Stage 1 (Harper + Platen rules) across ALL ~14,500 full real-world sentences (~15s):
  python3 scripts/run_real_evals.py --suite full --arms stage1

  # 2. Compare Stage 1 vs Pure LLM vs Selective Hybrid vs Full Hybrid on standard_1200:
  python3 scripts/run_real_evals.py --suite standard_1200 \
      --model /tmp/platen-models/Qwen3-1.7B-Q4_K_M.gguf \
      --arms stage1,stage2_only,hybrid_selective,hybrid_full

  # 3. Compare multiple local GGUF models head-to-head on Full Hybrid:
  python3 scripts/run_real_evals.py --suite standard_1200 \
      --models qwen3_1.7b=/path/Qwen3-1.7B-Q4_K_M.gguf,gemma3_1b=/path/gemma-3-1b-it-Q4_K_M.gguf \
      --arms hybrid_full
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITES_DIR = REPO_ROOT / "evals" / "external" / "suites"
REPORTS_DIR = REPO_ROOT / "evals" / "reports"
DEFAULT_BIN = REPO_ROOT / "target" / "release" / "platen"

BENCHMARK_ORDER = [
    ("bea19_locness_native", "BEA-2019 LOCNESS (Native English Essays)"),
    ("cweb_g_test", "CWEB-G (Real General Websites, 2-Ref)"),
    ("cweb_s_test", "CWEB-S (Real Formal Gov/Edu, 2-Ref)"),
    ("gmeg_wiki_test", "GMEG-Wiki (Grammarly Native Wiki, 4-Ref)"),
    ("iterater_test", "IteraTeR (ArXiv/Wiki/News Fluency vs Voice-Lock)"),
    ("bea19_wi_abc", "BEA-2019 W&I (CEFR A/B/C Learner Essays)"),
    ("conll14_test", "CoNLL-2014 Official Test (2-Ref)"),
    ("jfleg_test", "JFLEG Official Test (4-Ref Heavy Spelling/Fluency)"),
]


def run_single(
    platen_bin: Path,
    dataset_path: Path,
    arm: str,
    model_path: str | None,
    pred_out: Path | None,
) -> dict:
    cmd = [str(platen_bin), "eval", str(dataset_path), "--json"]
    if arm == "stage1":
        cmd.append("--stage1-only")
    elif arm == "stage2_only":
        if not model_path:
            raise ValueError("stage2_only requires --model")
        cmd.extend(["--model", model_path, "--stage2-only"])
    elif arm == "hybrid_selective":
        if not model_path:
            raise ValueError("hybrid_selective requires --model")
        cmd.extend(["--model", model_path])
    elif arm == "hybrid_full":
        if not model_path:
            raise ValueError("hybrid_full requires --model")
        cmd.extend(["--model", model_path, "--force-stage2"])
    else:
        raise ValueError(f"unknown arm: {arm}")

    if pred_out is not None:
        cmd.extend(["--predictions-out", str(pred_out)])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"platen eval failed ({proc.returncode}) on {dataset_path.name} [{arm}]:\n{proc.stderr}"
        )
    report = json.loads(proc.stdout)
    report["wall_seconds"] = round(elapsed, 2)
    # Trim full miss dump from aggregate leaderboard file to keep committed reports compact
    report["miss_count"] = len(report.get("misses", []))
    report["sample_misses"] = report.get("misses", [])[:10]
    report.pop("misses", None)
    return report


def summarize_arm(arm_results: dict[str, dict]) -> dict:
    items = list(arm_results.values())
    n = len(items)
    if n == 0:
        return {}
    clean_items = [r for r in items if r.get("clean_cases", 0) > 0]
    total_clean = sum(r["clean_cases"] for r in items)
    total_clean_fp = sum(r["clean_false_positives"] for r in items)
    total_contr_in = sum(r["contractions_input"] for r in items)
    total_contr_kept = sum(r["contractions_retained"] for r in items)
    total_tp = sum(r["tp"] for r in items)
    total_fp = sum(r["fp"] for r in items)
    total_fn = sum(r["fn_count"] for r in items)
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f05 = (1.25 * micro_p * micro_r / (0.25 * micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    return {
        "total_cases": sum(r["total_cases"] for r in items),
        "macro_f05": sum(r["f05"] for r in items) / n,
        "macro_precision": sum(r["precision"] for r in items) / n,
        "macro_recall": sum(r["recall"] for r in items) / n,
        "macro_gleu": sum(r["gleu"] for r in items) / n,
        "micro_f05": micro_f05,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "clean_cases": total_clean,
        "clean_false_positives": total_clean_fp,
        "clean_fpr_pct": (100.0 * total_clean_fp / total_clean) if total_clean else 0.0,
        "macro_clean_fpr_pct": (
            sum(r["clean_false_positive_rate_pct"] for r in clean_items) / len(clean_items)
            if clean_items
            else 0.0
        ),
        "contraction_retention_pct": (
            100.0 * total_contr_kept / total_contr_in if total_contr_in else 100.0
        ),
        "entity_number_corruptions": sum(r["entity_number_corruptions"] for r in items),
        "mean_median_ms": sum(r["median_ms"] for r in items) / n,
        "wall_seconds": round(sum(r.get("wall_seconds", 0.0) for r in items), 2),
    }


def format_markdown(suite: str, all_runs: dict[str, dict]) -> str:
    lines = [
        f"# Platen Real-World Multi-Benchmark Report (`{suite}`)",
        "",
        "Zero synthetic sentences — evaluated strictly on 8 real human-written, human-annotated public benchmarks (`BEA-2019 LOCNESS Native`, `CWEB-G`, `CWEB-S`, `GMEG-Wiki`, `IteraTeR`, `BEA-2019 W&I A/B/C`, `CoNLL-2014`, `JFLEG Test`).",
        "",
        "## Aggregate Scorecard (Macro & Micro Across All Benchmarks)",
        "",
        "| Run | Cases | Macro F0.5 | Micro F0.5 | Macro P | Macro R | Macro GLEU | Real Clean FPR | Contr. Ret. | Num Corrupt | Avg Med ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run_name, payload in all_runs.items():
        agg = payload["aggregate"]
        lines.append(
            f"| **{run_name}** | {agg['total_cases']} | **{agg['macro_f05']*100:.2f}%** | "
            f"{agg['micro_f05']*100:.2f}% | {agg['macro_precision']*100:.2f}% | "
            f"{agg['macro_recall']*100:.2f}% | {agg['macro_gleu']*100:.2f}% | "
            f"{agg['clean_fpr_pct']:.2f}% ({agg['clean_false_positives']}/{agg['clean_cases']}) | "
            f"{agg['contraction_retention_pct']:.1f}% | {agg['entity_number_corruptions']} | "
            f"{agg['mean_median_ms']:.1f} |"
        )

    lines.extend(["", "## Per-Benchmark Breakdown (F0.5 / GLEU / Clean FPR)", ""])
    for bkey, blabel in BENCHMARK_ORDER:
        present = [(rn, pl["benchmarks"][bkey]) for rn, pl in all_runs.items() if bkey in pl["benchmarks"]]
        if not present:
            continue
        sample_b = present[0][1]
        lines.extend([
            f"### {blabel} (`{bkey}` — {sample_b['total_cases']} cases: {sample_b['clean_cases']} clean, {sample_b['editable_cases']} editable)",
            "",
            "| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for rn, b in present:
            cfpr = f"{b['clean_false_positive_rate_pct']:.2f}%" if b["clean_cases"] > 0 else "—"
            lines.append(
                f"| {rn} | {b['precision']*100:.2f}% | {b['recall']*100:.2f}% | **{b['f05']*100:.2f}%** | "
                f"{b['gleu']*100:.2f}% | {b['exact_match_pct']:.2f}% | {cfpr} | "
                f"{b['editable_overcorrection_rate_pct']:.2f}% | {b['entity_number_corruptions']} | "
                f"{b['stage2_invocation_rate_pct']:.1f}% | {b['median_ms']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Platen on real-world GEC & writing benchmarks")
    parser.add_argument("--suite", default="standard_1600", choices=["standard_1600", "full"])
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to compiled platen binary")
    parser.add_argument("--model", type=str, default=None, help="Single GGUF model path")
    parser.add_argument("--model-label", type=str, default=None, help="Label for --model")
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated label=path pairs to compare multiple models",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="stage1",
        help="Comma-separated arms: stage1,stage2_only,hybrid_selective,hybrid_full",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=None,
        help="Optional comma-separated subset of benchmark keys",
    )
    parser.add_argument("--out-prefix", type=str, default=None, help="Output file prefix under evals/reports/")
    parser.add_argument("--save-predictions", action="store_true", help="Save 1-per-line predictions under evals/external/predictions/")
    args = parser.parse_args()

    suite_dir = SUITES_DIR / args.suite
    if not suite_dir.exists():
        print(f"ERROR: {suite_dir} does not exist. Run `python3 scripts/fetch_real_evals.py` first.", file=sys.stderr)
        return 1
    if not args.bin.exists():
        print(f"ERROR: {args.bin} not found. Run `cargo build --release -p platen-cli` first.", file=sys.stderr)
        return 1

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    selected_bkeys = (
        [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        if args.benchmarks
        else [k for k, _ in BENCHMARK_ORDER]
    )

    model_entries: list[tuple[str, str]] = []
    if args.models:
        for pair in args.models.split(","):
            label, path = pair.split("=", 1)
            model_entries.append((label.strip(), path.strip()))
    elif args.model:
        label = args.model_label or Path(args.model).stem
        model_entries.append((label, args.model))

    run_specs: list[tuple[str, str, str | None]] = []
    for arm in arms:
        if arm == "stage1":
            run_specs.append(("Stage1_Harper", "stage1", None))
        else:
            if not model_entries:
                print(f"ERROR: arm '{arm}' requires --model or --models", file=sys.stderr)
                return 1
            for mlabel, mpath in model_entries:
                run_specs.append((f"{mlabel}__{arm}", arm, mpath))

    all_runs: dict[str, dict] = {}
    for run_name, arm, mpath in run_specs:
        print(f"\n=== Running {run_name} ({args.suite}) ===", flush=True)
        bench_results: dict[str, dict] = {}
        for bkey in selected_bkeys:
            ds_path = suite_dir / f"{bkey}.jsonl"
            if not ds_path.exists():
                continue
            pred_out = (
                REPO_ROOT / "evals" / "external" / "predictions" / args.suite / run_name / f"{bkey}.pred.txt"
                if args.save_predictions
                else None
            )
            print(f"  [{bkey}] evaluating...", end=" ", flush=True)
            res = run_single(args.bin, ds_path, arm, mpath, pred_out)
            bench_results[bkey] = res
            print(
                f"F0.5={res['f05']*100:5.2f}% P={res['precision']*100:5.2f}% R={res['recall']*100:5.2f}% "
                f"GLEU={res['gleu']*100:5.2f}% CleanFPR={res['clean_false_positive_rate_pct']:5.2f}% "
                f"Med={res['median_ms']:5.1f}ms ({res['wall_seconds']}s)",
                flush=True,
            )
        all_runs[run_name] = {
            "arm": arm,
            "model": mpath,
            "aggregate": summarize_arm(bench_results),
            "benchmarks": bench_results,
        }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix or f"real_world_{args.suite}"
    json_path = REPORTS_DIR / f"{prefix}.json"
    md_path = REPORTS_DIR / f"{prefix}.md"
    json_path.write_text(json.dumps({"suite": args.suite, "runs": all_runs}, indent=2) + "\n", encoding="utf-8")
    md_text = format_markdown(args.suite, all_runs)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"Saved JSON: {json_path.relative_to(REPO_ROOT)}")
    print(f"Saved MD  : {md_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
