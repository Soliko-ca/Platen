#!/usr/bin/env python3
"""Fetch and normalize 8 real-world, peer-reviewed, human-annotated English GEC,
spelling, fluency, and voice-preservation benchmarks into `evals/external/` (gitignored).

Benchmarks (ZERO synthetic sentences — >15,500 real human-written sentences):
  1. BEA-2019 LOCNESS Native (N)   — Cambridge official `N.dev.gold.bea19.m2` (Native English essays)
  2. BEA-2019 W&I Learner (A/B/C)  — Cambridge official `A/B/C.dev.gold.bea19.m2` (CEFR-stratified)
  3. CoNLL-2014 Official Test      — NUS official `official-2014.combined.m2` (1,312 sentences x 2 refs)
  4. CWEB-G Test (EMNLP 2020)      — SimonHFL/CWEB (3,981 general web sentences x 2 refs, untokenized)
  5. CWEB-S Test (EMNLP 2020)      — SimonHFL/CWEB (2,864 formal edu/gov sentences x 2 refs, untokenized)
  6. GMEG-Wiki Test (TACL 2019)    — Grammarly Research (992 native Wikipedia sentences x 4 refs)
  7. JFLEG Test (EACL 2017)        — JHU CLSP / keisks/jfleg (747 heavy spelling/fluency x 4 refs)
  8. IteraTeR Human Sent (ACL 2022)— wanyu/IteraTeR_human_sent (ArXiv/Wiki/News fluency vs voice-lock)

Why external & gitignored?
  These academic corpora carry CC-BY-NC-SA or research-only license terms, so Platen never commits
  third-party corpus text into its MIT/Apache-2.0 repository.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = REPO_ROOT / "evals" / "external"
RAW_DIR = EXTERNAL_DIR / "raw"
NORM_DIR = EXTERNAL_DIR / "normalized"
SUITES_DIR = EXTERNAL_DIR / "suites"

USER_AGENT = "Platen-Benchmark-Fetcher/2.0"


def fetch_bytes(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    print(f"  downloading {url} -> {dest.relative_to(REPO_ROOT)}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def detokenize_ptb(text: str) -> str:
    """Clean Penn-Treebank / SpaCy tokenized text into natural English prose."""
    s = text.strip()
    if not s:
        return s
    # Re-attach contractions & possessives (`do n't` -> `don't`, `it 's` -> `it's`, `I 'm` -> `I'm`)
    s = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m|’s|’re|’ve|’ll|’d|’m|n’t)\b", r"\1", s)
    s = re.sub(
        r"\b(can|ca|wo|sha|do|does|did|is|are|was|were|have|has|had|would|could|should|might|must)\s+n't\b",
        r"\1n't",
        s,
        flags=re.I,
    )
    # Remove spaces before closing punctuation
    s = re.sub(r"\s+([,.;:!?%)\]}])", r"\1", s)
    # Remove spaces after opening brackets/currency
    s = re.sub(r"([(\[{#$£€])\s+", r"\1", s)
    # Fix Penn-Treebank quotes & straight quotes
    s = s.replace("`` ", '"').replace(" ''", '"').replace("``", '"').replace("''", '"')
    s = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', s)
    s = re.sub(r"'\s+([^']*?)\s+'", r"'\1'", s)
    # Fix hyphenated words tokenized with spaces around `-` only when surrounded by letters on both sides?
    # Keep ` - ` as spaced dash when originally spaced.
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_m2_text(
    m2_text: str,
    prefix: str,
    domain: str,
    category_prefix: str,
) -> list[dict]:
    """Parse official M^2 / ERRANT `.m2` file into multi-reference detokenized EvalCase rows,
    preserving official gold ERRANT error tags (`R:SPELL`, `R:VERB:SVA`, `R:PREP`, etc.)."""
    blocks = m2_text.strip().split("\n\n")
    rows: list[dict] = []

    for idx, block in enumerate(blocks, 1):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if not lines or not lines[0].startswith("S "):
            continue
        src_toks = lines[0][2:].split()
        if not src_toks:
            continue

        # Group edits by annotator ID
        ann_edits: dict[int, list[tuple[int, int, str, str]]] = {}
        all_tags: list[str] = []
        for ln in lines[1:]:
            if not ln.startswith("A "):
                continue
            parts = ln[2:].split("|||")
            if len(parts) < 6:
                continue
            span_parts = parts[0].strip().split()
            if len(span_parts) != 2:
                continue
            s_idx, e_idx = int(span_parts[0]), int(span_parts[1])
            err_type = parts[1].strip()
            corr = parts[2]
            ann_id = int(parts[5].strip())
            ann_edits.setdefault(ann_id, [])
            if err_type == "noop" or s_idx == -1:
                continue
            ann_edits[ann_id].append((s_idx, e_idx, corr, err_type))
            if err_type not in all_tags and not err_type.startswith("UNK"):
                all_tags.append(err_type)

        if not ann_edits:
            ann_edits[0] = []

        src_detok = detokenize_ptb(" ".join(src_toks))
        refs: list[str] = []
        for ann_id in sorted(ann_edits.keys()):
            edits = sorted(ann_edits[ann_id], key=lambda x: (x[0], x[1]))
            out_toks: list[str] = []
            cursor = 0
            for s_idx, e_idx, corr, _ in edits:
                if s_idx < cursor:
                    continue
                out_toks.extend(src_toks[cursor:s_idx])
                if corr:
                    out_toks.extend(corr.split())
                cursor = e_idx
            out_toks.extend(src_toks[cursor:])
            ref_detok = detokenize_ptb(" ".join(out_toks))
            if ref_detok and ref_detok not in refs:
                refs.append(ref_detok)

        if not refs:
            refs = [src_detok]

        is_clean = any(r == src_detok for r in refs)
        row = {
            "id": f"{prefix}-{idx:04d}",
            "category": f"{category_prefix}_{'clean' if is_clean else 'edit'}",
            "domain": domain,
            "input": src_detok,
            "expected": refs,
            "preserve_tone": True,
        }
        if all_tags:
            row["errant_tags"] = all_tags
        rows.append(row)

    return rows


def fetch_bea19_official(force: bool) -> dict[str, list[dict]]:
    """Download official Cambridge BEA-2019 W&I+LOCNESS archive (`wi+locness_v2.1.bea19.tar.gz`)
    and split into:
      - `bea19_locness_native`: Native English university essays (`N.dev.gold.bea19.m2`)
      - `bea19_wi_abc`: CEFR-stratified learner essays (`A`, `B`, `C` dev gold M2)
    """
    url = "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz"
    archive_path = fetch_bytes(url, RAW_DIR / "bea19" / "wi+locness_v2.1.bea19.tar.gz", force)
    extract_dir = RAW_DIR / "bea19" / "extracted"
    if force or not (extract_dir / "wi+locness" / "m2" / "N.dev.gold.bea19.m2").exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_dir, filter="data")

    m2_dir = extract_dir / "wi+locness" / "m2"
    n_rows = parse_m2_text(
        (m2_dir / "N.dev.gold.bea19.m2").read_text(encoding="utf-8"),
        prefix="locness-n",
        domain="native_essay_locness",
        category_prefix="locness_native",
    )
    write_jsonl(NORM_DIR / "bea19_locness_native.jsonl", n_rows)

    abc_rows: list[dict] = []
    for level, dom in [("A", "wi_cefr_a"), ("B", "wi_cefr_b"), ("C", "wi_cefr_c")]:
        p = m2_dir / f"{level}.dev.gold.bea19.m2"
        if p.exists():
            abc_rows.extend(
                parse_m2_text(
                    p.read_text(encoding="utf-8"),
                    prefix=f"wi-{level.lower()}",
                    domain=dom,
                    category_prefix=f"wi_{level.lower()}",
                )
            )
    write_jsonl(NORM_DIR / "bea19_wi_abc.jsonl", abc_rows)

    return {
        "bea19_locness_native": n_rows,
        "bea19_wi_abc": abc_rows,
    }


def fetch_conll14_official(force: bool) -> list[dict]:
    """Download official NUS CoNLL-2014 Shared Task test set (1,312 sentences, 2 human annotators)."""
    url = "https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz"
    archive_path = fetch_bytes(url, RAW_DIR / "conll14" / "conll14st-test-data.tar.gz", force)
    extract_dir = RAW_DIR / "conll14" / "extracted"
    m2_rel = Path("conll14st-test-data/noalt/official-2014.combined.m2")
    if force or not (extract_dir / m2_rel).exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_dir, filter="data")

    m2_path = extract_dir / m2_rel
    if not m2_path.exists():
        candidates = list(extract_dir.rglob("official-2014.combined.m2"))
        if not candidates:
            raise FileNotFoundError(f"official-2014.combined.m2 not found under {extract_dir}")
        m2_path = candidates[0]

    rows = parse_m2_text(
        m2_path.read_text(encoding="utf-8"),
        prefix="conll14",
        domain="conll14_essay",
        category_prefix="conll14",
    )
    write_jsonl(NORM_DIR / "conll14_test.jsonl", rows)
    return rows


def fetch_cweb(force: bool) -> dict[str, list[dict]]:
    base = "https://raw.githubusercontent.com/SimonHFL/CWEB/master/data/raw"
    results: dict[str, list[dict]] = {}
    for split, key, domain in [
        ("CWEB-G.test", "cweb_g_test", "web_general"),
        ("CWEB-S.test", "cweb_s_test", "web_formal"),
    ]:
        src_p = fetch_bytes(f"{base}/{split}.source", RAW_DIR / "cweb" / f"{split}.source", force)
        a1_p = fetch_bytes(f"{base}/{split}.ann1", RAW_DIR / "cweb" / f"{split}.ann1", force)
        a2_p = fetch_bytes(f"{base}/{split}.ann2", RAW_DIR / "cweb" / f"{split}.ann2", force)

        srcs = src_p.read_text(encoding="utf-8").splitlines()
        a1s = a1_p.read_text(encoding="utf-8").splitlines()
        a2s = a2_p.read_text(encoding="utf-8").splitlines()

        rows = []
        for idx, (s, r1, r2) in enumerate(zip(srcs, a1s, a2s), 1):
            s = s.strip()
            if not s:
                continue
            refs = []
            for r in (r1.strip(), r2.strip()):
                if r and r not in refs:
                    refs.append(r)
            if not refs:
                refs = [s]
            is_clean = any(r == s for r in refs)
            rows.append({
                "id": f"{key}-{idx:04d}",
                "category": f"{key}_{'clean' if is_clean else 'edit'}",
                "domain": domain,
                "input": s,
                "expected": refs,
                "preserve_tone": True,
            })
        write_jsonl(NORM_DIR / f"{key}.jsonl", rows)
        results[key] = rows
    return results


def fetch_gmeg_wiki(force: bool) -> list[dict]:
    base = "https://raw.githubusercontent.com/grammarly/GMEG/master/data/test/wiki"
    src_p = fetch_bytes(f"{base}/source", RAW_DIR / "gmeg_wiki" / "source", force)
    ref_ps = [
        fetch_bytes(f"{base}/ref{i}", RAW_DIR / "gmeg_wiki" / f"ref{i}", force)
        for i in range(4)
    ]
    srcs = src_p.read_text(encoding="utf-8").splitlines()
    ref_cols = [p.read_text(encoding="utf-8").splitlines() for p in ref_ps]

    rows = []
    for idx, s_raw in enumerate(srcs, 1):
        s = detokenize_ptb(s_raw)
        if not s:
            continue
        refs = []
        for col in ref_cols:
            if idx - 1 < len(col):
                r = detokenize_ptb(col[idx - 1])
                if r and r not in refs:
                    refs.append(r)
        if not refs:
            refs = [s]
        is_clean = any(r == s for r in refs)
        rows.append({
            "id": f"gmeg-wiki-{idx:04d}",
            "category": f"gmeg_wiki_{'clean' if is_clean else 'edit'}",
            "domain": "wikipedia_native",
            "input": s,
            "expected": refs,
            "preserve_tone": True,
        })
    write_jsonl(NORM_DIR / "gmeg_wiki_test.jsonl", rows)
    return rows


def fetch_jfleg_test(force: bool) -> list[dict]:
    base = "https://raw.githubusercontent.com/keisks/jfleg/master/test"
    src_p = fetch_bytes(f"{base}/test.src", RAW_DIR / "jfleg" / "test.src", force)
    ref_ps = [
        fetch_bytes(f"{base}/test.ref{i}", RAW_DIR / "jfleg" / f"test.ref{i}", force)
        for i in range(4)
    ]
    srcs = src_p.read_text(encoding="utf-8").splitlines()
    ref_cols = [p.read_text(encoding="utf-8").splitlines() for p in ref_ps]

    rows = []
    for idx, s_raw in enumerate(srcs, 1):
        s = detokenize_ptb(s_raw)
        if not s:
            continue
        refs = []
        for col in ref_cols:
            if idx - 1 < len(col):
                r = detokenize_ptb(col[idx - 1])
                if r and r not in refs:
                    refs.append(r)
        if not refs:
            refs = [s]
        is_clean = any(r == s for r in refs)
        rows.append({
            "id": f"jfleg-test-{idx:04d}",
            "category": f"jfleg_{'clean' if is_clean else 'edit'}",
            "domain": "esl_fluency",
            "input": s,
            "expected": refs,
            "preserve_tone": True,
        })
    write_jsonl(NORM_DIR / "jfleg_test.jsonl", rows)
    return rows


def fetch_iterater_test(force: bool) -> list[dict]:
    url = "https://huggingface.co/datasets/wanyu/IteraTeR_human_sent/resolve/main/test.json"
    p = fetch_bytes(url, RAW_DIR / "iterater" / "test.json", force)

    rows = []
    seen: set[tuple[str, str]] = set()
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        before = detokenize_ptb(obj.get("before_sent", ""))
        after = detokenize_ptb(obj.get("after_sent", ""))
        labels = [str(x).lower() for x in obj.get("labels", [])]
        domain = str(obj.get("domain", "iterater")).lower()
        if not before or len(before) < 20 or len(before) > 350:
            continue

        intent = ""
        m = re.match(r"\s*<([a-z\-]+)>", str(obj.get("before_sent_with_intent", "")))
        if m:
            intent = m.group(1).lower()
        elif labels:
            intent = labels[0]

        key = (before, intent)
        if key in seen:
            continue
        seen.add(key)

        if intent == "fluency" and after and after != before:
            rows.append({
                "id": f"iterater-flu-{idx:04d}",
                "category": "iterater_fluency",
                "domain": f"iterater_{domain}",
                "input": before,
                "expected": [after],
                "preserve_tone": True,
            })
        elif intent in ("style", "coherence", "meaning-changed") and after != before:
            # Valid ArXiv/Wikipedia/News prose where humans only did stylistic/structural edits:
            # under `preserve_tone: true`, Platen must preserve the author's voice (no rewrite!).
            rows.append({
                "id": f"iterater-voice-{idx:04d}",
                "category": "iterater_voice_lock_no_edit",
                "domain": f"iterater_{domain}",
                "input": before,
                "expected": [before],
                "preserve_tone": True,
            })
    write_jsonl(NORM_DIR / "iterater_test.jsonl", rows)
    return rows


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic stratified sample preserving clean vs. editable proportions."""
    if len(rows) <= n:
        return list(rows)
    rng = random.Random(seed)
    clean = [r for r in rows if any(e.strip() == r["input"].strip() for e in r["expected"])]
    edit = [r for r in rows if not any(e.strip() == r["input"].strip() for e in r["expected"])]
    clean_ratio = len(clean) / len(rows)
    n_clean = min(len(clean), round(n * clean_ratio))
    n_edit = min(len(edit), n - n_clean)
    if n_clean + n_edit < n:
        if len(clean) - n_clean >= n - (n_clean + n_edit):
            n_clean += n - (n_clean + n_edit)
        else:
            n_edit = min(len(edit), n - n_clean)
    picked = rng.sample(clean, n_clean) + rng.sample(edit, n_edit)
    picked.sort(key=lambda r: r["id"])
    return picked


def build_suites(datasets: dict[str, list[dict]]) -> None:
    """Build two ready-to-run suites:
      - `standard_1600`: 1,600 stratified real-world sentences (200 per benchmark) across all 8
        real-world benchmarks — balanced across native, web, Wikipedia, ArXiv, and learner ESL.
      - `full`: all ~15,500+ real-world human-annotated sentences.
    """
    quotas = {
        "bea19_locness_native": 200,
        "bea19_wi_abc": 200,
        "conll14_test": 200,
        "cweb_g_test": 200,
        "cweb_s_test": 200,
        "gmeg_wiki_test": 200,
        "jfleg_test": 200,
        "iterater_test": 200,
    }

    std_dir = SUITES_DIR / "standard_1600"
    full_dir = SUITES_DIR / "full"

    total_std = 0
    total_full = 0
    for idx, (name, rows) in enumerate(datasets.items()):
        write_jsonl(full_dir / f"{name}.jsonl", rows)
        total_full += len(rows)

        sample = stratified_sample(rows, quotas.get(name, 200), seed=42 + idx)
        write_jsonl(std_dir / f"{name}.jsonl", sample)
        total_std += len(sample)

    manifest = {
        "standard_1600_total": total_std,
        "full_total": total_full,
        "datasets": {
            name: {
                "full_cases": len(rows),
                "standard_cases": min(len(rows), quotas.get(name, 200)),
                "clean_cases": sum(
                    1 for r in rows if any(e.strip() == r["input"].strip() for e in r["expected"])
                ),
                "editable_cases": sum(
                    1 for r in rows if not any(e.strip() == r["input"].strip() for e in r["expected"])
                ),
            }
            for name, rows in datasets.items()
        },
    }
    (EXTERNAL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== Real-World Multi-Benchmark Suite Ready (evals/external/) ===")
    for name, info in manifest["datasets"].items():
        print(
            f"  {name:22s} | full={info['full_cases']:5d} (clean={info['clean_cases']:4d}, edit={info['editable_cases']:4d}) | standard_1600={info['standard_cases']:3d}"
        )
    print(f"  TOTAL                  | full={total_full:5d} | standard_1600={total_std:4d}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch 8 real-world GEC & writing benchmarks into evals/external/")
    parser.add_argument("--force", action="store_true", help="Re-download all files even if cached")
    args = parser.parse_args()

    print("Fetching 8 real-world human-annotated writing & GEC benchmarks...", flush=True)
    datasets: dict[str, list[dict]] = {}
    datasets.update(fetch_bea19_official(args.force))
    datasets["conll14_test"] = fetch_conll14_official(args.force)
    datasets.update(fetch_cweb(args.force))
    datasets["gmeg_wiki_test"] = fetch_gmeg_wiki(args.force)
    datasets["jfleg_test"] = fetch_jfleg_test(args.force)
    datasets["iterater_test"] = fetch_iterater_test(args.force)

    build_suites(datasets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
