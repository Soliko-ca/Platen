# Platen Hybrid Writing-Correction Strategy

**How to combine deterministic rules (`harper-core` + Platen rules), an on-device small language model (`Qwen3-1.7B-Q4_K_M`), and a voice-preservation guardrail for instant, zero-telemetry, minimal-edit writing assistance.**

This document records the empirical findings and architectural decisions behind Platen's three-stage hybrid pipeline, grounded in a 6-arm ablation study on [`evals/platen_bench_v2`](../evals/platen_bench_v2/) (260 native workplace/academic/chat cases across 6 splits) and an external out-of-domain validation on unseen ESL learner essays (`JFLEG` dev, first 100 sentences).

---

## 1. Executive Findings

Testing on Apple Silicon (M4 Metal, `Qwen3-1.7B-Q4_K_M.gguf` in `/no_think` mode, **0 bytes sent** over any network):

| Arm | Strategy | P | R | **F0.5** | Exact | Clean FPR | Editable OCR | Contr. Ret. | Num Corrupt | S2 Rate | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **Stage 1 Only** (`harper-core 3.2.0` + Platen rules) | **96.08%** | 65.33% | 87.81% | 70.38% | **0.00%** (0/79) | **2.76%** | **100.0%** | **0** | 0.0% | **0.9 ms** | **2.2 ms** |
| **2A** | **Pure LLM Only** (`Qwen3-1.7B`, Minimal-Edit + Guardrail, 0 spellchecker) | 95.08% | 77.33% | 90.91% | 80.00% | 2.53% (2/79) | 3.87% | **100.0%** | **0** | 100% | 223.3 ms | 438.5 ms |
| **2B** | **Pure LLM Only** (`Qwen3-1.7B`, GBNF JSON spans + Guardrail) | 78.09% | 61.78% | 74.17% | 65.00% | 13.92% (11/79) | 15.47% | 98.0% | 0 | 100% | 1037.0 ms | 2173.1 ms |
| **2C** | **Pure LLM Raw** (`Qwen3-1.7B`, Minimal-Edit, **NO Guardrail**) | 93.23% | 79.56% | 90.13% | 80.38% | 2.53% (2/79) | 4.97% | **100.0%** | **1** | 100% | 225.8 ms | 447.6 ms |
| **3A** | **Selective Hybrid** (Confidence-Tiered Harper + Selective Qwen3 + Guardrail) | 95.85% | 82.59% | 92.87% | 84.23% | **1.27%** (1/79) | 3.31% | **100.0%** | **0** | 71.5% | **180.2 ms** | **404.6 ms** |
| **3B** | **Full Hybrid** (Confidence-Tiered Harper + Full Qwen3 + Guardrail) | 95.61% | **87.50%** | **93.87%** | **87.31%** | 2.53% (2/79) | 3.31% | **100.0%** | **0** | 100% | 220.1 ms | 435.6 ms |

### Four Core Takeaways

1. **A 1.7B local LLM alone (`Arm 2A`, 90.91% F0.5) is surprisingly strong without a spellchecker—but leaves clear, systematic gaps.**
   - *Where pure `Qwen3-1.7B` shines:* semantic homophones (`R:NOUN` **94.9%** vs Harper 64.5%), uncountable plurals (`R:NOUN:NUM` **92.6%** vs 0.0%), idiomatic prepositions (`R:PREP` **87.2%** vs 46.3%), and long-distance subject-verb agreement (`R:VERB:SVA` **88.7%** vs 78.7%).
   - *Where pure `Qwen3-1.7B` fails:* under a conservative minimal-edit prompt, a 1.7B model misses deterministic mechanical errors that rules catch in `<1 ms`—including missing contraction apostrophes (`Dont`, `lets`), common keyboard typos in casual drafts (`teh`, `tommorow`, `Unfortunatly`), phonetic `a`/`an` exceptions (`an university`, `an one-click`, `an useful`, `an European`), and basic agreement/tense (`We was`, `He don't`, `There is many`, `we discuss yesterday`). It also costs **~240× higher latency** (`223 ms` vs `0.9 ms`) and triggers 2 clean-prose false positives (`fp-008` deleting an Oxford comma; `fp-031` collapsing valid `"had had"`).
2. **Confidence-Tiered Hybrid (`Arm 3A` / `Arm 3B`) decisively beats both components on native writing.**
   - Full Hybrid (`Arm 3B`) hits **93.87% F0.5 / 87.31% exact** (**+2.96 F0.5** over pure `Qwen3-1.7B`, **+6.06 F0.5** over Harper alone).
   - On realistic multi-sentence workplace/academic/chat drafts (`domains_native`, 40 cases), Full Hybrid reaches **96.15% F0.5 / 87.5% exact** (vs 93.0% / 70.0% pure Qwen3 and 90.0% / 52.5% Harper alone).
   - Selective Hybrid (`Arm 3A`) cuts Clean FPR in half (**1.27%**, 1/79), skips Stage 2 on 28.5% of sentences (instant `<1 ms` return on clean sentences without trigger cues), and still achieves **92.87% F0.5** at **180.2 ms** median latency.
3. **Minimal-Edit sentence decoding + Myers/LCS diff crushes GBNF JSON span decoding on sub-2B SLMs.**
   - Switching from GBNF JSON (`Arm 2B`) to taxonomy-grounded 4-shot Minimal-Edit decoding + Myers/LCS span extraction (`Arm 2A`) boosted F0.5 by **+16.74 points** (`74.17% → 90.91%`), slashed Clean FPR from `13.92% → 2.53%`, and reduced median latency by **4.6×** (`1037 ms → 223 ms`). This matches findings in Tam et al. (EMNLP 2024) that rigid JSON schema constraints degrade reasoning in small language models.
4. **Stage 3 Voice-Preservation Guardrail is mandatory for safety.**
   - Removing the guardrail (`Arm 2C`) caused `Qwen3-1.7B` to delete a numeric time estimate (`"Pushing a fix in 5."` → `"Pushing a fix."`, `NumC = 1`), dropped F0.5 (`90.91% → 90.13%`), and raised editable over-correction (`3.87% → 4.97%`).

---

## 2. Complementarity Matrix (ERRANT Error Taxonomy)

Per-ERRANT-tag F0.5 (and Recall) across `evals/platen_bench_v2` shows *why* neither rules nor a 1.7B SLM alone is sufficient:

| ERRANT Tag | Cases | Stage 1 Harper | Pure `Qwen3-1.7B` | Selective Hybrid (`3A`) | Full Hybrid (`3B`) | Primary Owner |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `R:CONTR` (contractions) | 11 | 99.1% (96% R) | 95.0% (79% R) | **100.0%** (100% R) | **100.0%** (100% R) | **Stage 1 (Tier 1A)** |
| `R:DET` (`a`/`an`, determiners) | 26 | 98.2% (92% R) | 89.3% (69% R) | **98.8%** (94% R) | **98.8%** (94% R) | **Stage 1 (Tier 1A)** |
| `R:VERB:TENSE` (past markers) | 3 | **93.8%** (75% R) | 62.5% (25% R) | **93.8%** (75% R) | **93.8%** (75% R) | **Stage 1 (Tier 1A)** |
| `R:SPELL` (typos + open vocab) | 60 | 93.5% (85% R) | 95.7% (89% R) | **97.4%** (96% R) | **97.4%** (96% R) | **Tier 1A + Tier 1B/1C ↔ Stage 2** |
| `R:NOUN` (semantic homophones) | 11 | 64.5% (27% R) | **94.9%** (100% R) | **94.9%** (100% R) | **94.9%** (100% R) | **Stage 2 SLM** |
| `R:NOUN:INFL` (irregular plurals) | 7 | 95.2% (80% R) | 97.8% (90% R) | **100.0%** (100% R) | **100.0%** (100% R) | **Hybrid** |
| `R:NOUN:NUM` (uncountable plurals) | 5 | 0.0% (0% R) | **92.6%** (71% R) | 45.5% (14% R) | **92.6%** (71% R) | **Stage 2 SLM** |
| `R:PREP` (idiomatic prepositions) | 20 | 46.3% (19% R) | **87.2%** (58% R) | 67.6% (38% R) | 79.8% (58% R) | **Stage 2 SLM** |
| `R:VERB:FORM` (aux + participle) | 18 | 89.9% (64% R) | 95.2% (80% R) | 96.3% (84% R) | **97.3%** (88% R) | **Hybrid** |
| `R:VERB:SVA` (agreement) | 22 | 78.7% (53% R) | 88.7% (69% R) | 90.3% (81% R) | **92.1%** (88% R) | **Hybrid** |
| `R:OTHER` (idioms / style) | 12 | 88.6% (93% R) | 78.3% (87% R) | **90.4%** (100% R) | **90.4%** (100% R) | **Hybrid** |

---

## 3. Optimal Architecture: Confidence-Tiered Three-Stage Pipeline

Naive cascading—applying *all* Stage 1 edits before Stage 2 runs and locking Stage 1 on every overlap—works well on clean typos, **but fails badly on heavy or ambiguous misspellings** because context-blind edit-distance spellcheckers rewrite unknown words into plausible-looking wrong words before the SLM ever sees them (e.g., `cigarrets → garrets`, `brang → bang`, `succeded → succeed`).

Platen resolves this with **Confidence-Tiered Stage 1 → Stage 2 Arbitration** (implemented in [`crates/platen-core/src/harper_stage1.rs`](../crates/platen-core/src/harper_stage1.rs) and [`crates/platen-core/src/pipeline.rs`](../crates/platen-core/src/pipeline.rs)):

```
Input Draft
   │
   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ STAGE 1 (<1 ms release, 100% Deterministic Rust + harper-core 3.2.0) │
│                                                                      │
│ • Tier 1A (confidence >= 900 bps) — ALWAYS AUTHORITATIVE             │
│   - Curated exact typo table (recieved, teh, tommorow, ...)          │
│   - Missing contraction apostrophes (dont, lets, im, ...)            │
│   - Phonological a/an (an university, a offline, an hour)            │
│   - Doubled words (exempting valid "had had", "that that"), spacing  │
│   - High-precision grammar (we was, he don't, could of, you're + N)  │
│   - Harper non-spelling structural lints (with precision guards)     │
│                                                                      │
│ • Tier 1B (800..900 bps) — Harper fuzzy spelling, edit distance <= 1 │
│ • Tier 1C (< 800 bps)    — Harper fuzzy spelling, edit distance >= 2 │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
             ┌──────────────────┴──────────────────┐
             │ Stage 2 NOT active / not triggered  │ Stage 2 active & triggered
             ▼                                     ▼
   Apply Tier 1A + 1B + 1C             Build `stage2_input_text` using ONLY
   Return in <1 ms (0.00% Clean FPR)   Tier 1A edits + byte-exact `OffsetRemap`
                                       (Tier 1B/1C raw tokens stay visible!)
                                                   │
                                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ STAGE 2 (180–220 ms median on M4 Metal, KV-Prefix Cached)            │
│ • Qwen3-1.7B-Q4_K_M (/no_think), 4-shot minimal-edit prompt          │
│   (2 clean identity examples + 2 minimal correction examples)        │
│ • Persistent LlamaContext reusing ~330-token system+few-shot KV cache│
│ • In-memory per-sentence hash cache (keystroke re-checks = ~0 ms)    │
│ • Selective routing cues: Tier 1A/1B/1C hit, homophones, uncountable │
│   plurals, irregular auxiliaries, prepositional agreement patterns   │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ STAGE 3 (<0.1 ms, Myers/LCS Voice-Preservation Guardrail)            │
│ • Hard-blocks contraction expansions (don't → do not)                │
│ • Hard-blocks numeric, currency, version, URL, email, code changes   │
│ • Rejects edits exceeding max_token_change_ratio (0.30) or >4 words  │
│ • Decomposes accepted sentence into minimal byte-anchored diff spans │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ CONFIDENCE-TIERED FUSION                                             │
│ 1. Tier 1A authoritative Stage 1 edits (never overwritten)           │
│ 2. Stage 2 SLM edits accepted by Stage 3 (override fuzzy Tier 1B/1C) │
│ 3. Tier 1B fallback (distance-1 Harper spelling on untouched spans)  │
│ 4. Tier 1C (distance>=2) yielded to Stage 2 whenever SLM ran         │
└──────────────────────────────────────────────────────────────────────┘
```

### Empirical Validation of Confidence-Tiered Arbitration

Comparing naive Stage-1-authoritative fusion against Confidence-Tiered Arbitration on the exact same `Qwen3-1.7B-Q4_K_M` weights:

| Benchmark | Naive Hybrid (`Arm 3B`) | Confidence-Tiered Hybrid (`Arm 3B`) | Delta |
| --- | ---: | ---: | ---: |
| `platen_bench_v2` Overall F0.5 (260 cases) | 93.39% | **93.87%** | **+0.48 F0.5** |
| `platen_bench_v2` `spelling` split F0.5 (50 cases) | 94.00% | **96.15%** | **+2.15 F0.5** |
| `platen_bench_v2` `R:SPELL` tag F0.5 (60 tags) | 96.20% | **97.40%** | **+1.20 F0.5** |
| `platen_bench_v2` Editable Over-Correction Rate | 3.87% | **3.31%** | **-0.56%** |
| External unseen `JFLEG-100` (Heavy ESL) F0.5 | 44.25% | **53.02%** | **+8.77 F0.5** |
| External unseen `JFLEG-100` Precision / Recall | 52.29% / 27.40% | **63.73% / 31.71%** | **+11.44 P / +4.31 R** |

---

## 4. Large-Scale Real-World Validation (8 Benchmarks, 14,411 Real Human Sentences)

Synthetic benchmarks inevitably over-estimate rule-based engines because hand-written test cases mirror the rule set. To get an honest signal on messy real-world English, we built a reproducible multi-benchmark harness ([`scripts/fetch_real_evals.py`](../scripts/fetch_real_evals.py) + [`scripts/run_real_evals.py`](../scripts/run_real_evals.py)) spanning **8 peer-reviewed human-annotated benchmarks**: `BEA-2019 LOCNESS Native`, `CWEB-G`, `CWEB-S`, Grammarly `GMEG-Wiki`, `IteraTeR` (ArXiv/Wiki/News), `BEA-2019 W&I A/B/C`, `CoNLL-2014`, and `JFLEG Test`.

### Real-World 4-Arm Scorecard (`standard_1600` — 1,531 Real Sentences, Apple M4 Metal)

| Run | **Macro F0.5** | Micro F0.5 | Macro P | Macro R | Macro GLEU | Real Clean FPR | Num Corrupt | Avg Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage1_Harper` (pre-fix baseline) | 21.65% | 27.48% | 33.08% | 11.10% | 74.58% | 9.97% (75/752) | 0 | **1.6** |
| **`Qwen3-1.7B__stage2_only`** (0 spellchecker) | **44.46%** | **47.19%** | **56.64%** | 25.68% | 76.87% | 9.97% (75/752) | **0** | 392.0 |
| `Qwen3-1.7B__hybrid_selective` | 34.12% | 40.95% | 45.50% | 18.90% | 76.11% | **8.51%** (64/752) | 0 | 70.0 |
| `Qwen3-1.7B__hybrid_full` | 40.27% | 45.23% | 47.67% | **27.56%** | **77.03%** | 14.76% (111/752) | 0 | 388.8 |

*(Full per-benchmark table in [`evals/reports/real_world_standard_1600.md`](../evals/reports/real_world_standard_1600.md).)*

### Critical Real-World Lessons (Why Synthetic Alone Misleads)

1. **On real human prose, Pure `Qwen3-1.7B` (`44.46%` Macro F0.5) beat Full Hybrid (`40.27%`) on 7 of 8 benchmarks:**
   - **GMEG-Wiki (Grammarly 4-Ref):** Pure Qwen3 **63.02% F0.5 (81.7% P)** vs Hybrid 58.75% vs Harper 33.23%.
   - **CWEB-S (Formal Gov/Edu):** Pure Qwen3 **48.39% F0.5 (5.17% Clean FPR)** vs Hybrid 37.27% vs Harper 3.45%.
   - **BEA-2019 LOCNESS Native:** Pure Qwen3 **42.60% F0.5** vs Hybrid 39.45% vs Harper 32.88%.
   - **Why:** Unioning Stage 1 Harper's false positives (`9.97%` Clean FPR) with Stage 2's false positives (`9.97%`) pushed Hybrid's real Clean FPR up to `14.76%` (`111/752`), costing `-8.97` precision points even though Hybrid achieved the highest Recall (`27.56%`) and highest Macro GLEU (`77.03%`).
2. **Real-world error analysis immediately caught 4 Stage 1 bugs and cut full 14,411-sentence Clean FPR by 27%:**
   - Fixing dotted abbreviations (`Ph.D. in` → `Ph.Do In`, `U.S. and` → `U.S. And`), sentence-initial proper nouns (`Chimamanda` → `Command`), full multi-dialect UK/CA/AU/IN support via Harper's `DialectFlags` (`paralysed`, `harbours`), and single-letter fragments cut full 14,411-case Stage 1 Clean FPR from **8.66% → 6.32%** (`730 → 533` across 8,432 real clean sentences) and lifted `BEA-2019 LOCNESS Native` precision from **40.56% → 50.50%** (**2.90% Clean FPR**).
3. **Why a general-purpose 1.7B Q4 `/no_think` model caps at ~44.5% real-world Macro F0.5 (and next steps to reach 60–70%+):**
   - Zero-shot/4-shot `Qwen3-1.7B-Q4_K_M` is intentionally conservative under strict voice lock, catching only **25.7% Recall** on messy real essays (`BEA-2019`, `CoNLL-2014`) while still making ~10% clean-sentence false edits.
   - **Highest-leverage path to SOTA on-device quality:**
     1. **Benchmark stronger local base models** on `standard_1600`: `Qwen3-4B-Q4_K_M`, `Gemma-3-4B-it-Q4_K_M`, or `Qwen2.5-3B/7B`.
     2. **Task-specific minimal-edit GEC fine-tuning (LoRA on BEA-2019 W&I+LOCNESS + CWEB clean negative sampling)** — per *Adapting LLMs for Minimal-edit GEC* (BEA 2025/2026), minimal-edit fine-tuning of a 1.7B–4B local model boosts real-world F0.5 by **+15–25 points** while slashing Clean FPR below 3%.
     3. **Invert Hybrid authority when a strong Stage 2 SLM is loaded:** Keep Stage 1 strictly for `<1 ms` live typing feedback (and only high-precision unambiguous typos/contractions/spacing as authoritative), letting Stage 2 own final grammar & open-vocab arbitration on typing pauses instead of forcing noisy Harper grammar lints over the LLM.

---

## 5. UX Deployment Policy: Matching Latency to Interaction Mode

Platen exposes two complementary operating modes using the same core pipeline:

1. **As-You-Type / Instant Mode (`Stage 1` live + `Selective Hybrid` on pause):**
   - While typing, Stage 1 (`harper-core` + Platen rules) provides **0.9 ms** (`2.2 ms` P95) zero-FPR feedback (0.00% Clean FPR).
   - On sentence pause (`~350 ms` debounce), **Selective Hybrid (`Arm 3A`)** runs Stage 2 only on sentences with routing cues (71.5% of benchmark sentences; `<30%` of clean prose), delivering **92.87% F0.5**, **1.27% Clean FPR**, and **180 ms** median latency.
2. **Global Hotkey Popover (`⌘⇧G`) / Explicit "Deep Check" (`Full Hybrid`, `Arm 3B`):**
   - When the user intentionally invokes `⌘⇧G` on a selected paragraph or clicks **Deep Check**, Platen passes `--force-stage2` (`Full Hybrid`), inspecting every sentence with the KV-cached local SLM to reach peak **93.87% F0.5 / 87.31% exact** (**96.2% F0.5** on realistic workplace drafts) in **~220 ms/sentence**.

---

## 6. How to Benchmark Future Local Models

Use `platen eval` to compare any new `.gguf` model (`Qwen3-0.6B`, `Gemma 3 1B`, `Llama 3.2 1B`, `Qwen3-4B`, etc.) under identical controls:

```bash
# Pure LLM capability (zero spellchecker)
./target/release/platen eval evals/platen_bench_v2 \
  --model /path/to/candidate.gguf --stage2-only --json > evals/reports/candidate_stage2_only.json

# Selective Hybrid (as-you-type / pause target)
./target/release/platen eval evals/platen_bench_v2 \
  --model /path/to/candidate.gguf --json > evals/reports/candidate_hybrid_selective.json

# Full Hybrid (⌘⇧G Deep Check target)
./target/release/platen eval evals/platen_bench_v2 \
  --model /path/to/candidate.gguf --force-stage2 --json > evals/reports/candidate_hybrid_full.json
```

**Promotion bar for shipping a new default Stage 2 model:**
- `platen_bench_v2` Full Hybrid **F0.5 ≥ 93.5%**
- Clean-Prose False Positive Rate **≤ 2.5%** (Selective Hybrid **≤ 1.5%**)
- Contraction Retention **= 100.0%** and Entity/Number Corruptions **= 0**
- Apple Silicon Metal median latency **≤ 250 ms/sentence** and quantized footprint **≤ 1.2 GB**
