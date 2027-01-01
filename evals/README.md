# Platen English Spelling, Grammar & Voice-Preservation Eval Suite

This directory holds Platen's reproducible offline evaluation harness, MIT/Apache-2.0 multi-axis benchmark suite (**`platen_bench_v2`**, 260 cases across 6 splits), legacy v1 smoke suite (`platen_gec_v1.jsonl`, 133 cases), and committed JSON ablation reports (`reports/`).

All benchmark datasets in this repository are **100% original and MIT/Apache-2.0 licensed**. External academic benchmarks with non-commercial licenses (e.g., **JFLEG** CC-BY-NC-SA, **BEA-2019 W&I+LOCNESS**, **CoNLL-2014**) are supported natively via `platen eval --m2` and `--jfleg-src`/`--jfleg-refs` without committing their files into git.

---

## Real-World Multi-Benchmark Suite (14,411 Real Human Sentences — Zero Synthetic Data)

In addition to `platen_bench_v2` (a fast 260-case unit/regression gate), Platen ships a reproducible fetcher ([`scripts/fetch_real_evals.py`](../scripts/fetch_real_evals.py)) and unified leaderboard runner ([`scripts/run_real_evals.py`](../scripts/run_real_evals.py)) covering **8 peer-reviewed, real-world human-annotated benchmarks** downloaded into gitignored `evals/external/`:

| Benchmark | Source | Real Cases (Clean / Edit) | Refs | What It Stress-Tests |
| --- | --- | ---: | ---: | --- |
| **`bea19_locness_native`** | Cambridge BEA-2019 (`N.dev.gold.bea19.m2`) | 988 (482 / 506) | 1 | 100% Native English university essays (minimal-edit precision) |
| **`cweb_g_test`** | EMNLP 2020 (`SimonHFL/CWEB`) | 3,981 (3,370 / 611) | 2 | Real general websites (low error density, real-world FPR) |
| **`cweb_s_test`** | EMNLP 2020 (`SimonHFL/CWEB`) | 2,864 (2,485 / 379) | 2 | Formal edu/gov/museum prose (extreme Clean-Prose FPR test) |
| **`gmeg_wiki_test`** | Grammarly TACL 2019 (`grammarly/GMEG`) | 992 (348 / 644) | 4 | Native Wikipedia prose with 4 human references |
| **`iterater_test`** | ACL 2022 (`wanyu/IteraTeR_human_sent`) | 131 (65 / 66) | 1 | ArXiv/Wiki/News fluency fixes vs. style/coherence voice-lock |
| **`bea19_wi_abc`** | Cambridge BEA-2019 (`A/B/C.dev.gold.bea19.m2`) | 3,396 (1,089 / 2,307) | 1 | CEFR A/B/C learner essays w/ official ERRANT error tags |
| **`conll14_test`** | NUS Official (`official-2014.combined.m2`) | 1,312 (411 / 901) | 2 | Universal 12-year GEC comparison standard |
| **`jfleg_test`** | EACL 2017 (`keisks/jfleg`) | 747 (182 / 565) | 4 | Heavy real-world spelling & fluency (GLEU + F0.5) |
| **Total (`full`)** | **8 real-world benchmarks** | **14,411** (8,432 clean) | 1–4 | Balanced `standard_1600` (1,531 cases) for fast SLM comparisons |

### Real-World 4-Arm Leaderboard (`standard_1600` — 1,531 Real Sentences, Apple M4 Metal)

Full per-benchmark breakdowns are saved in [`evals/reports/real_world_standard_1600.md`](reports/real_world_standard_1600.md) and [`evals/reports/real_world_full_stage1.md`](reports/real_world_full_stage1.md):

| Configuration | Cases | **Macro F0.5** | Micro F0.5 | Macro P | Macro R | Macro GLEU | Real Clean FPR | Num Corrupt | Avg Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage1_Harper` (full 14,411, post-fix) | 14,411 | 23.35% | 22.40% | 37.78% | 10.50% | 74.15% | **6.32%** (533/8432) | 0 | **1.6** |
| `Stage1_Harper` (`standard_1600` baseline) | 1,531 | 21.65% | 27.48% | 33.08% | 11.10% | 74.58% | 9.97% (75/752) | 0 | **1.6** |
| **`Qwen3-1.7B__stage2_only`** (0 spellchecker) | 1,531 | **44.46%** | **47.19%** | **56.64%** | 25.68% | 76.87% | 9.97% (75/752) | 0 | 392.0 |
| `Qwen3-1.7B__hybrid_selective` | 1,531 | 34.12% | 40.95% | 45.50% | 18.90% | 76.11% | **8.51%** (64/752) | 0 | 70.0 |
| `Qwen3-1.7B__hybrid_full` | 1,531 | 40.27% | 45.23% | 47.67% | **27.56%** | **77.03%** | 14.76% (111/752) | 0 | 388.8 |

```bash
# 1. Fetch all 8 real-world benchmarks into gitignored evals/external/ (~10 MB total)
python3 scripts/fetch_real_evals.py

# 2. Run Stage 1 across all 14,411 real sentences (~30 seconds)
python3 scripts/run_real_evals.py --suite full --arms stage1

# 3. Compare any local GGUF model(s) across the balanced 1,531-sentence real-world suite
python3 scripts/run_real_evals.py --suite standard_1600 \
  --models qwen3_1.7b=/path/Qwen3-1.7B-Q4_K_M.gguf,qwen3_4b=/path/Qwen3-4B-Q4_K_M.gguf \
  --arms stage2_only,hybrid_full
```

---

## Primary Unit/Regression Gate: `platen_bench_v2/` (260 Cases)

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
