# Platen English Spelling, Grammar & Voice-Preservation Eval Suite

This directory holds Platen's reproducible offline evaluation harness, MIT/Apache-2.0 multi-axis benchmark suite (**`platen_bench_v2`**, 260 cases across 6 splits), legacy v1 smoke suite (`platen_gec_v1.jsonl`, 133 cases), and committed JSON ablation reports (`reports/`).

All benchmark datasets in this repository are **100% original and MIT/Apache-2.0 licensed**. External academic benchmarks with non-commercial licenses (e.g., **JFLEG** CC-BY-NC-SA, **BEA-2019 W&I+LOCNESS**, **CoNLL-2014**) are supported natively via `platen eval --m2` and `--jfleg-src`/`--jfleg-refs` without committing their files into git.

---

## Primary Benchmark: `platen_bench_v2/` (260 Cases)

Designed around GEC best practices (BEA-2019 ERRANT 25-tag taxonomy, minimal-edit discipline, multi-reference valid targets, and adversarial clean-prose traps):

| Split File | Cases | What It Measures |
| --- | ---: | --- |
| [`spelling.jsonl`](platen_bench_v2/spelling.jsonl) | 50 | Keyboard slips, cognitive misspellings, real-word homophones (`affect`/`effect`, `lose`/`loose`, `complement`/`compliment`), and missing contractions |
| [`grammar.jsonl`](platen_bench_v2/grammar.jsonl) | 60 | Long-distance SVA, verb form/tense, phonetic `a`/`an`, idiomatic prepositions, uncountable plurals (`informations`, `feedbacks`), pronouns, and modifiers |
| [`domains_native.jsonl`](platen_bench_v2/domains_native.jsonl) | 40 | Realistic multi-sentence drafts across cold emails, quick chat, academic abstracts, and confidential memos with multiple co-occurring errors |
| [`clean_fp_traps.jsonl`](platen_bench_v2/clean_fp_traps.jsonl) | 75 | 100% valid prose testing **False Positive Rate**: technical code/CLI flags/versions (`v0.1.161`, `aarch64-apple-darwin`), UK/CA spelling, legal/ML jargon, slang, valid `"had had"`/`"that that"`, and stylistic choices |
| [`voice_preservation.jsonl`](platen_bench_v2/voice_preservation.jsonl) | 25 | Casual, punchy, or rhythmic drafts with `protected_markers` verifying contractions, slang, and voice survive under `preserve_tone: true` |
| [`tone_unlocked_style.jsonl`](platen_bench_v2/tone_unlocked_style.jsonl) | 10 | Opt-in conciseness nudges (`in order to`, `at this point in time`, `due to the fact that`) under `preserve_tone: false` |

### JSONL Schema (`platen_bench_v2`)

Each case supports multi-reference targets, ERRANT tags, domain labels, and explicit voice-protection assertions:

```json
{
  "id": "dm-015",
  "category": "domains_native",
  "domain": "quick_chat",
  "input": "Heads up, their are two flaky tests in the projcet repo. Pushing a fix in 5.",
  "expected": [
    "Heads up, there are two flaky tests in the project repo. Pushing a fix in 5."
  ],
  "preserve_tone": true,
  "errant_tags": ["R:SPELL", "R:OTHER"],
  "protected_markers": ["Heads up", "flaky", "in 5"]
}
```

---

## Multi-Axis Metrics Reported by `platen eval`

- **Span-Anchored Precision, Recall & F0.5** (standard CoNLL-2014 / BEA-2019 GEC edit metric, weighting Precision 2× over Recall; chooses the best-scoring reference when `expected` contains multiple valid corrections)
- **Exact Match (%)** across all cases and editable vs. clean splits
- **Clean-Prose False Positive Rate (%)** (fraction of clean drafts altered — Stage 1 target: `0.00%`)
- **Editable Over-Correction Rate (%)** (editable cases where the system introduced at least one spurious edit)
- **Edit Minimality Ratio** (median ratio of applied tokens changed vs. gold minimal edits)
- **Contraction Retention Rate (%)** (verifies casual contractions like `don't`, `let's`, `I'm` are never expanded into stiff prose)
- **Protected Marker Retention Rate (%)** (checks preservation of case-specific `protected_markers` such as slang, idioms, URLs, and flags)
- **Entity / Number Corruptions** (hard count of altered digits, currencies, percentages, or version strings — target: `0`)
- **Stage 2 Invocation Rate (%)**, **Median & P95 Latency (ms)**, and **`0 bytes sent`** offline confirmation
- **Stratified Breakdowns** by split (`categories`), `domains`, and `errant_tags`

---

## Committed Baseline Results (`platen_bench_v2`, Apple M4 Metal)

All 6 ablation reports are saved in [`evals/reports/`](reports/) using `harper-core 3.2.0` and `Qwen3-1.7B-Q4_K_M.gguf` (`/no_think`, KV-prefix cached):

| Report File | Configuration | P | R | **F0.5** | Exact | Clean FPR | OCR | Contr. | NumC | S2% | Med ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`arm1_stage1_harper.json`](reports/arm1_stage1_harper.json) | Stage 1 Only (`harper-core` + Platen rules) | **96.08%** | 65.33% | 87.81% | 70.38% | **0.00%** | **2.76%** | 100% | 0 | 0.0% | **0.9** |
| [`arm2a_qwen3_only_minimal.json`](reports/arm2a_qwen3_only_minimal.json) | Pure `Qwen3-1.7B` Only (Minimal-Edit + Guardrail) | 95.08% | 77.33% | 90.91% | 80.00% | 2.53% | 3.87% | 100% | 0 | 100% | 223.3 |
| [`arm2b_qwen3_only_gbnf.json`](reports/arm2b_qwen3_only_gbnf.json) | Pure `Qwen3-1.7B` Only (GBNF JSON + Guardrail) | 78.09% | 61.78% | 74.17% | 65.00% | 13.92% | 15.47% | 98% | 0 | 100% | 1037.0 |
| [`arm2c_qwen3_only_raw_noguardrail.json`](reports/arm2c_qwen3_only_raw_noguardrail.json) | Pure `Qwen3-1.7B` Raw (**NO Guardrail**) | 93.23% | 79.56% | 90.13% | 80.38% | 2.53% | 4.97% | 100% | **1** | 100% | 225.8 |
| [`arm3a_hybrid_selective.json`](reports/arm3a_hybrid_selective.json) | **Selective Hybrid** (Confidence-Tiered + Guardrail) | 95.85% | 82.59% | 92.87% | 84.23% | **1.27%** | 3.31% | 100% | 0 | 71.5% | 180.2 |
| [`arm3b_hybrid_full.json`](reports/arm3b_hybrid_full.json) | **Full Hybrid** (Confidence-Tiered + `--force-stage2`) | 95.61% | **87.50%** | **93.87%** | **87.31%** | 2.53% | 3.31% | 100% | 0 | 100% | 220.1 |

See [`docs/HYBRID_STRATEGY.md`](../docs/HYBRID_STRATEGY.md) for the complete ERRANT breakdown, error analysis, and unseen `JFLEG-100` external validation results.

---

## Running the Eval Suite

```bash
# Build release binary for realistic Metal & Harper timings
cargo build --release -p platen-cli

# 1. Stage 1 Only (Harper 3.2.0 + Platen deterministic rules, no model needed)
./target/release/platen eval evals/platen_bench_v2 --stage1-only

# 2. Pure LLM ablation (zero spellchecker / zero Stage 1 rules)
./target/release/platen eval evals/platen_bench_v2 \
  --model ~/Library/Application\ Support/Platen/models/Qwen3-1.7B-Q4_K_M.gguf \
  --stage2-only

# 3. Selective Hybrid (as-you-type / pause target)
./target/release/platen eval evals/platen_bench_v2 \
  --model ~/Library/Application\ Support/Platen/models/Qwen3-1.7B-Q4_K_M.gguf

# 4. Full Hybrid (⌘⇧G Deep Check target) + show top 20 misses
./target/release/platen eval evals/platen_bench_v2 \
  --model ~/Library/Application\ Support/Platen/models/Qwen3-1.7B-Q4_K_M.gguf \
  --force-stage2 --show-misses 20

# 5. Export JSON report for model comparison
./target/release/platen eval evals/platen_bench_v2 \
  --model /path/to/model.gguf --force-stage2 --json > evals/reports/my_model.json

# 6. Run against external M² (BEA-2019 / CoNLL-2014) or JFLEG multi-reference datasets locally
./target/release/platen eval --m2 /path/to/ABCN.dev.gold.bea19.m2 --model /path/to/model.gguf --force-stage2
./target/release/platen eval \
  --jfleg-src /path/to/jfleg/dev/dev.src \
  --jfleg-refs /path/to/jfleg/dev/dev.ref0,/path/to/jfleg/dev/dev.ref1,/path/to/jfleg/dev/dev.ref2,/path/to/jfleg/dev/dev.ref3 \
  --model /path/to/model.gguf --force-stage2
```
