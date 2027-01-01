# Platen Real-World Multi-Benchmark Report (`standard_1600`)

Zero synthetic sentences — evaluated strictly on 8 real human-written, human-annotated public benchmarks (`BEA-2019 LOCNESS Native`, `CWEB-G`, `CWEB-S`, `GMEG-Wiki`, `IteraTeR`, `BEA-2019 W&I A/B/C`, `CoNLL-2014`, `JFLEG Test`).

## Aggregate Scorecard (Macro & Micro Across All Benchmarks)

| Run | Cases | Macro F0.5 | Micro F0.5 | Macro P | Macro R | Macro GLEU | Real Clean FPR | Contr. Ret. | Num Corrupt | Avg Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage1_Harper** | 1531 | **21.65%** | 27.48% | 33.08% | 11.10% | 74.58% | 9.97% (75/752) | 98.1% | 0 | 1.6 |
| **Qwen3-1.7B__stage2_only** | 1531 | **44.46%** | 47.19% | 56.64% | 25.68% | 76.87% | 9.97% (75/752) | 99.1% | 0 | 392.0 |
| **Qwen3-1.7B__hybrid_selective** | 1531 | **34.12%** | 40.95% | 45.50% | 18.90% | 76.11% | 8.51% (64/752) | 98.1% | 0 | 70.0 |
| **Qwen3-1.7B__hybrid_full** | 1531 | **40.27%** | 45.23% | 47.67% | 27.56% | 77.03% | 14.76% (111/752) | 98.1% | 0 | 388.8 |

## Per-Benchmark Breakdown (F0.5 / GLEU / Clean FPR)

### BEA-2019 LOCNESS (Native English Essays) (`bea19_locness_native` — 200 cases: 98 clean, 102 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 47.06% | 14.91% | **32.88%** | 85.16% | 52.50% | 3.06% | 17.65% | 0 | 0.0% | 1.5 |
| Qwen3-1.7B__stage2_only | 50.60% | 26.09% | **42.60%** | 86.63% | 56.00% | 9.18% | 23.53% | 0 | 100.0% | 375.5 |
| Qwen3-1.7B__hybrid_selective | 50.70% | 22.36% | **40.45%** | 86.22% | 57.00% | 3.06% | 22.55% | 0 | 45.5% | 3.3 |
| Qwen3-1.7B__hybrid_full | 44.79% | 26.71% | **39.45%** | 86.64% | 55.00% | 10.20% | 31.37% | 0 | 100.0% | 374.3 |

### CWEB-G (Real General Websites, 2-Ref) (`cweb_g_test` — 200 cases: 169 clean, 31 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 19.05% | 10.53% | **16.39%** | 92.36% | 80.00% | 7.10% | 9.68% | 0 | 0.0% | 1.5 |
| Qwen3-1.7B__stage2_only | 46.15% | 25.00% | **39.47%** | 92.92% | 82.50% | 7.10% | 6.45% | 0 | 100.0% | 362.4 |
| Qwen3-1.7B__hybrid_selective | 40.00% | 21.74% | **34.25%** | 92.85% | 82.00% | 7.10% | 12.90% | 0 | 42.5% | 2.7 |
| Qwen3-1.7B__hybrid_full | 35.14% | 27.08% | **33.16%** | 92.58% | 79.50% | 10.65% | 16.13% | 0 | 100.0% | 370.4 |

### CWEB-S (Real Formal Gov/Edu, 2-Ref) (`cweb_s_test` — 200 cases: 174 clean, 26 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 3.45% | 3.45% | **3.45%** | 93.05% | 78.00% | 10.92% | 15.38% | 0 | 0.0% | 1.7 |
| Qwen3-1.7B__stage2_only | 52.17% | 37.50% | **48.39%** | 94.69% | 87.00% | 5.17% | 15.38% | 0 | 100.0% | 429.3 |
| Qwen3-1.7B__hybrid_selective | 20.00% | 10.34% | **16.85%** | 94.04% | 85.50% | 3.45% | 23.08% | 0 | 36.0% | 3.0 |
| Qwen3-1.7B__hybrid_full | 37.50% | 36.36% | **37.27%** | 94.15% | 84.00% | 8.62% | 23.08% | 0 | 100.0% | 425.6 |

### GMEG-Wiki (Grammarly Native Wiki, 4-Ref) (`gmeg_wiki_test` — 200 cases: 70 clean, 130 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 41.00% | 18.89% | **33.23%** | 71.88% | 31.00% | 25.71% | 26.15% | 0 | 0.0% | 2.3 |
| Qwen3-1.7B__stage2_only | 81.72% | 32.90% | **63.02%** | 74.84% | 47.00% | 10.00% | 11.54% | 0 | 100.0% | 485.4 |
| Qwen3-1.7B__hybrid_selective | 64.49% | 30.26% | **52.59%** | 74.25% | 39.50% | 17.14% | 19.23% | 0 | 57.5% | 306.2 |
| Qwen3-1.7B__hybrid_full | 67.67% | 38.46% | **58.75%** | 75.54% | 44.00% | 22.86% | 22.31% | 0 | 100.0% | 476.8 |

### IteraTeR (ArXiv/Wiki/News Fluency vs Voice-Lock) (`iterater_test` — 131 cases: 65 clean, 66 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 22.22% | 11.59% | **18.78%** | 91.12% | 46.56% | 12.31% | 25.76% | 0 | 0.0% | 1.9 |
| Qwen3-1.7B__stage2_only | 36.59% | 21.74% | **32.19%** | 91.94% | 48.85% | 18.46% | 21.21% | 0 | 100.0% | 494.1 |
| Qwen3-1.7B__hybrid_selective | 27.03% | 14.49% | **23.04%** | 91.17% | 47.33% | 13.85% | 21.21% | 0 | 35.9% | 3.5 |
| Qwen3-1.7B__hybrid_full | 26.32% | 21.74% | **25.25%** | 90.83% | 44.27% | 26.15% | 30.30% | 0 | 100.0% | 478.3 |

### BEA-2019 W&I (CEFR A/B/C Learner Essays) (`bea19_wi_abc` — 200 cases: 64 clean, 136 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 34.38% | 3.12% | **11.46%** | 58.03% | 30.00% | 9.38% | 8.82% | 0 | 0.0% | 1.2 |
| Qwen3-1.7B__stage2_only | 48.68% | 10.51% | **28.20%** | 61.83% | 35.50% | 7.81% | 20.59% | 0 | 100.0% | 292.8 |
| Qwen3-1.7B__hybrid_selective | 40.35% | 6.53% | **19.83%** | 59.84% | 32.50% | 10.94% | 15.44% | 0 | 39.5% | 1.9 |
| Qwen3-1.7B__hybrid_full | 44.57% | 11.65% | **28.47%** | 61.77% | 33.00% | 15.62% | 23.53% | 0 | 100.0% | 291.0 |

### CoNLL-2014 Official Test (2-Ref) (`conll14_test` — 200 cases: 63 clean, 137 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 40.00% | 3.50% | **12.95%** | 57.21% | 29.50% | 7.94% | 8.76% | 0 | 0.0% | 1.4 |
| Qwen3-1.7B__stage2_only | 59.57% | 16.72% | **39.38%** | 60.56% | 27.00% | 20.63% | 19.71% | 0 | 100.0% | 388.1 |
| Qwen3-1.7B__hybrid_selective | 52.63% | 9.68% | **27.88%** | 58.47% | 28.00% | 14.29% | 12.41% | 0 | 48.5% | 5.9 |
| Qwen3-1.7B__hybrid_full | 55.77% | 17.31% | **38.62%** | 60.66% | 26.00% | 23.81% | 22.63% | 0 | 100.0% | 387.9 |

### JFLEG Official Test (4-Ref Heavy Spelling/Fluency) (`jfleg_test` — 200 cases: 49 clean, 151 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 57.46% | 22.78% | **44.05%** | 47.83% | 33.00% | 8.16% | 28.48% | 0 | 0.0% | 1.3 |
| Qwen3-1.7B__stage2_only | 77.64% | 35.01% | **62.44%** | 51.57% | 41.50% | 16.33% | 19.21% | 0 | 100.0% | 308.5 |
| Qwen3-1.7B__hybrid_selective | 68.82% | 35.75% | **58.08%** | 52.07% | 41.00% | 12.24% | 28.48% | 0 | 64.0% | 233.1 |
| Qwen3-1.7B__hybrid_full | 69.63% | 41.16% | **61.17%** | 54.06% | 43.00% | 20.41% | 31.13% | 0 | 100.0% | 306.3 |

