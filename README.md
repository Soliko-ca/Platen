# Platen

**Local-First AI Writing Assistant** — 100% On-Device • Zero Telemetry • Voice-Preserving.

In mechanical typewriters, the *platen* is the rubber roller behind the sheet of paper that absorbs every keystroke and keeps the page steady without altering a single letter the author strikes. Platen brings that same philosophy to modern writing: instant, error-free spell check and grammar correction that keeps your exact tone, cadence, and contractions—with **0 bytes sent** to any server.

## Architecture (Desktop MVP — Milestones 1–3)

```
Platen/
├── Cargo.toml                     # Rust workspace (platen-core, platen-engine-llama, platen-cli)
├── crates/
│   ├── platen-core/               # Stage 1 Harper 3.2.0 FST linter + Platen deterministic rules +
│   │                              # Confidence-tiered fusion + Stage 3 Myers/LCS voice guardrail
│   │                              # (ZERO HTTP/socket/TLS crates; 0 external crates w/ --no-default-features)
│   ├── platen-engine-llama/       # Stage 2 local SLM engine via llama-cpp-2 (Apple Metal + KV prefix
│   │                              # caching + Minimal-Edit & GBNF decoding + Qwen3 /no_think)
│   └── platen-cli/                # Working `platen` CLI (`check`, `fix`, `models`, `bench`, `eval`)
├── apps/
│   └── desktop/                   # Tauri v2 Desktop App (Global Hotkey Popover ⌘⇧G + Standalone
│                                  # Scratchpad + Tray Menu + macOS Accessibility onboarding)
├── docs/
│   └── HYBRID_STRATEGY.md         # Empirical 6-arm ablation study & confidence-tiered hybrid design
├── evals/
│   ├── platen_bench_v2/           # 260-case MIT/Apache-2.0 multi-axis GEC, spelling & voice suite
│   ├── reports/                   # Committed JSON ablation reports (Apple M4 Metal + Qwen3-1.7B)
│   └── platen_gec_v1.jsonl        # 133-case v1 regression suite
├── scripts/
│   └── verify_offline.sh          # Automated 4-check zero-telemetry & dependency audit
└── examples/
    ├── cold_email.txt
    ├── quick_message.txt
    └── paper_excerpt.txt
```

### Confidence-Tiered Three-Stage Pipeline

1. **Stage 1 — Deterministic Rust + Harper (`harper-core 3.2.0`, Apache-2.0, ~0.9 ms median release):**
   - **Tier 1A (Authoritative):** Curated exact typo table, contraction apostrophes (`dont` → `don't`, `lets` → `let's`), phonological `a`/`an` (`an university` → `a university`), doubled words (exempting valid `"had had"` / `"that that"`), spacing, sentence capitalization, high-precision agreement/tense (`we was`, `he don't`, `could of`, `you're schedule`, `we discuss yesterday`), and precision-guarded Harper structural lints.
   - **Tier 1B/1C (Open-Vocab Fuzzy Spelling):** Harper's 100k+ FST dictionary catches arbitrary misspellings instantly when Stage 2 is offline, and yields to Stage 2 contextual disambiguation when a local SLM is loaded (preventing context-blind warps like `cigarrets → garrets`).
   - Precision guards protect URLs, emails, inline code, version strings (`v0.1.161`), acronyms, UK/CA variants, and proper nouns—achieving **0.00% clean-prose false positive rate** (0/79).
2. **Stage 2 — Quantized Local SLM (`llama-cpp-2` + Apple Metal + KV Prefix Caching):**
   - Default model preset: **`Qwen3-1.7B-Q4_K_M.gguf`** (`/no_think`), with presets for `Qwen3-0.6B`, `Gemma 3 1B`, and `Llama 3.2 1B` loaded strictly from local disk (never auto-downloaded).
   - Uses taxonomy-grounded 4-shot **Minimal-Edit sentence decoding** + Myers/LCS span extraction (default; +16.74 F0.5 and 4.6× faster than GBNF JSON on 1.7B SLMs), with optional `--decoding gbnf`.
   - Reuses a persistent `LlamaContext` with **KV prefix caching** (`~180–220 ms` median per sentence on Apple M4 Metal) plus an in-memory per-sentence hash cache.
3. **Stage 3 — Myers/LCS Voice-Preservation Guardrail ("Preserve my tone"):**
   - Locked ON by default (`max_token_change_ratio: 0.30`, max 4-word contiguous rewrite).
   - Hard-blocks expanding casual contractions (`don't` → `do not`) and hard-blocks altering digits, currencies, percentages, or code spans (`0` entity/number corruptions across all benchmarks).

## Empirical Evaluation (`evals/platen_bench_v2`, 260 Cases, Apple M4 Metal)

| Configuration | Precision | Recall | **F0.5** | Exact Match | Clean FPR | Contractions | Num Corrupt | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 Only (`harper-core` + Platen rules) | **96.08%** | 65.33% | 87.81% | 70.38% | **0.00%** | 100.0% | 0 | **0.9 ms** |
| Pure `Qwen3-1.7B` Only (0 spellchecker + Guardrail) | 95.08% | 77.33% | 90.91% | 80.00% | 2.53% | 100.0% | 0 | 223.3 ms |
| Pure `Qwen3-1.7B` Only (GBNF JSON) | 78.09% | 61.78% | 74.17% | 65.00% | 13.92% | 98.0% | 0 | 1037.0 ms |
| **Selective Hybrid** (Confidence-Tiered + Guardrail) | 95.85% | 82.59% | 92.87% | 84.23% | **1.27%** | 100.0% | 0 | 180.2 ms |
| **Full Hybrid** (Confidence-Tiered + `--force-stage2`) | 95.61% | **87.50%** | **93.87%** | **87.31%** | 2.53% | 100.0% | 0 | 220.1 ms |

See [`docs/HYBRID_STRATEGY.md`](docs/HYBRID_STRATEGY.md) and [`evals/README.md`](evals/README.md) for the full 6-arm ablation, per-ERRANT-tag breakdown, and unseen `JFLEG-100` out-of-domain results.

## Quick Start

### 1. CLI, Tests & Evaluation Harness

```bash
# Run all unit & integration tests (including 260-case platen_bench_v2 regression gate)
cargo test --workspace

# Verify zero-dependency pure-Rust build of platen-core
cargo test -p platen-core --no-default-features

# Check a draft with minimal diff & latency report
cargo run -p platen-cli -- check examples/cold_email.txt --diff

# Fix a draft from stdin
echo "I recieved you're schedule and dont want to miss teh call." | cargo run -p platen-cli -- fix

# Output structured JSON (includes `bytes_sent: 0` & `offline_verified: true`)
cargo run -p platen-cli -- check examples/cold_email.txt --json

# Unlock optional clarity nudges (--no-preserve-tone)
cargo run -p platen-cli -- fix examples/paper_excerpt.txt --no-preserve-tone

# Benchmark Stage 1 warm latency against the <5 ms target
cargo run -p platen-cli -- bench --iterations 100

# Run the 260-case multi-axis writing evaluation suite
cargo run --release -p platen-cli -- eval evals/platen_bench_v2 --stage1-only
```

### 2. Optional Stage 2 Local SLM (`.gguf`)

Platen works immediately out of the box using Stage 1 (`harper-core` + Platen rules). To enable Stage 2 local SLM checking with Apple Metal acceleration, place a quantized `.gguf` model (recommended: `Qwen3-1.7B-Q4_K_M.gguf`) in:

- **macOS:** `~/Library/Application Support/Platen/models/`
- **Linux:** `~/.local/share/platen/models/`
- Or pass `--model /path/to/Qwen3-1.7B-Q4_K_M.gguf` in the CLI, or click **Load .gguf…** inside the Desktop Scratchpad.

```bash
# Inspect discovered local models
cargo run -p platen-cli -- models

# Check a draft with Confidence-Tiered Hybrid (Stage 1 + Stage 2 Metal SLM + Stage 3 Guardrail)
cargo run --release -p platen-cli -- check examples/cold_email.txt \
  --model ~/Library/Application\ Support/Platen/models/Qwen3-1.7B-Q4_K_M.gguf \
  --force-stage2 --diff

# Benchmark any local .gguf model on platen_bench_v2 (Hybrid vs Pure LLM)
cargo run --release -p platen-cli -- eval evals/platen_bench_v2 \
  --model ~/Library/Application\ Support/Platen/models/Qwen3-1.7B-Q4_K_M.gguf \
  --force-stage2
```

### 3. Desktop App (Tauri v2 Global Hotkey Popover + Scratchpad)

```bash
cd apps/desktop
pnpm install

# Launch desktop app in dev mode (Scratchpad + Tray Icon + ⌘⇧G Global Popover)
pnpm tauri dev

# Build production desktop bundle (or standalone release binary with embedded UI)
pnpm tauri build
# Or build & launch the standalone release binary directly:
# cargo build --release --features custom-protocol --manifest-path src-tauri/Cargo.toml
# ./src-tauri/target/release/platen-desktop
```

**macOS Permissions:** On first launch, Platen prompts for **System Settings → Privacy & Security → Accessibility** so the global hotkey (`⌘⇧G`) can non-destructively capture selected text from any app and paste fixes back while preserving your clipboard. The standalone Scratchpad works immediately even without Accessibility access.

## Privacy & Zero-Telemetry Verification

Run `./scripts/verify_offline.sh` at any time to verify all four offline guarantees:

- **`platen-core` zero-dependency mode:** `cargo tree -p platen-core --no-default-features` contains **0 external crates**.
- **`platen-core` default features (`harper` + `serde`):** Zero HTTP, socket, TLS, or async-network crates (`reqwest`, `hyper`, `tokio`, `ureq`, `curl`, `rustls`, `socket2`, `mio`).
- **Desktop CSP:** `apps/desktop/src-tauri/tauri.conf.json` enforces `connect-src ipc: http://ipc.localhost` (local Tauri IPC only; zero external hosts).
- **macOS Entitlements:** `apps/desktop/src-tauri/Entitlements.plist` intentionally omits `com.apple.security.network.client` and `com.apple.security.network.server`.
- **Memory-only drafts:** User text is never logged or written to disk by default.
