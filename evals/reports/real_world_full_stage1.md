# Platen Real-World Multi-Benchmark Report (`full`)

Zero synthetic sentences — evaluated strictly on 8 real human-written, human-annotated public benchmarks (`BEA-2019 LOCNESS Native`, `CWEB-G`, `CWEB-S`, `GMEG-Wiki`, `IteraTeR`, `BEA-2019 W&I A/B/C`, `CoNLL-2014`, `JFLEG Test`).

## Aggregate Scorecard (Macro & Micro Across All Benchmarks)

| Run | Cases | Macro F0.5 | Micro F0.5 | Macro P | Macro R | Macro GLEU | Real Clean FPR | Contr. Ret. | Num Corrupt | Avg Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage1_Harper** | 14411 | **23.35%** | 22.40% | 37.78% | 10.50% | 74.15% | 6.32% (533/8432) | 99.4% | 0 | 1.6 |

## Per-Benchmark Breakdown (F0.5 / GLEU / Clean FPR)

### BEA-2019 LOCNESS (Native English Essays) (`bea19_locness_native` — 988 cases: 482 clean, 506 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 50.50% | 11.43% | **29.99%** | 83.74% | 51.11% | 2.90% | 13.44% | 0 | 0.0% | 1.5 |

### CWEB-G (Real General Websites, 2-Ref) (`cweb_g_test` — 3981 cases: 3370 clean, 611 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 23.84% | 9.96% | **18.64%** | 90.58% | 80.98% | 6.14% | 7.69% | 0 | 0.0% | 1.3 |

### CWEB-S (Real Formal Gov/Edu, 2-Ref) (`cweb_s_test` — 2864 cases: 2485 clean, 379 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 6.56% | 3.77% | **5.72%** | 93.25% | 81.04% | 6.96% | 8.97% | 0 | 0.0% | 1.6 |

### GMEG-Wiki (Grammarly Native Wiki, 4-Ref) (`gmeg_wiki_test` — 992 cases: 348 clean, 644 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 54.52% | 18.48% | **39.22%** | 71.13% | 37.50% | 13.79% | 17.70% | 0 | 0.0% | 2.4 |

### IteraTeR (ArXiv/Wiki/News Fluency vs Voice-Lock) (`iterater_test` — 131 cases: 65 clean, 66 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 25.81% | 11.59% | **20.73%** | 91.31% | 46.56% | 12.31% | 19.70% | 0 | 0.0% | 1.9 |

### BEA-2019 W&I (CEFR A/B/C Learner Essays) (`bea19_wi_abc` — 3396 cases: 1089 clean, 2307 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 37.17% | 3.89% | **13.72%** | 58.90% | 32.10% | 3.76% | 11.27% | 0 | 0.0% | 1.2 |

### CoNLL-2014 Official Test (2-Ref) (`conll14_test` — 1312 cases: 411 clean, 901 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 49.52% | 5.39% | **18.77%** | 57.74% | 30.18% | 7.79% | 9.54% | 0 | 0.0% | 1.4 |

### JFLEG Official Test (4-Ref Heavy Spelling/Fluency) (`jfleg_test` — 747 cases: 182 clean, 565 editable)

| Run | P | R | **F0.5** | GLEU | Exact | Clean FPR | Edit OCR | NumC | S2% | Med ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage1_Harper | 54.32% | 19.49% | **40.01%** | 46.60% | 29.99% | 5.49% | 27.61% | 0 | 0.0% | 1.4 |

