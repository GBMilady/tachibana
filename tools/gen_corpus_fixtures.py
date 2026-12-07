#!/usr/bin/env python3
"""Expected values for tests/corpus.rs, taken from the training side itself.

  filter_expected.json   every line of the fixture corpus through the training filter
                         (`teachers/filter_slop.py::filter_jsonl`, imported from --train-dir):
                         the reason each line is rejected for, the object the filter keeps,
                         and the whole-file result (exact duplicates included).
  route_expected.json    the fixture prompts scored by the cartridge's router: the real
                         `lain_lora_score()` of --lm-src/lain_lora.c, compiled here.

    python3 tools/gen_corpus_fixtures.py \
        --train-dir <Lain-Language-Model/tools/train> \
        --lm-src <Lain-Language-Model/src> \
        --tokenizer <models root>/tokenizers/lain16k.tok

Nothing is written outside tests/fixtures/corpus/. The paths are arguments only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent
FX = CRATE / "tests" / "fixtures" / "corpus"
MAX_TOKENS = 200
FILES = ("raw/lora_fx_wired_raw.jsonl", "raw/lora_fx_tech_raw.jsonl", "mixed.jsonl", "repairable.jsonl", "repairs.jsonl")


def run_filter(filter_slop, lines: list[str], tok: Path, tmp: Path) -> tuple[dict, list[dict]]:
    src, dst = tmp / "in.jsonl", tmp / "out.jsonl"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stats = filter_slop.filter_jsonl([src], dst, tokenizer_path=tok, max_tokens=MAX_TOKENS)
    kept = [json.loads(s) for s in dst.read_text(encoding="utf-8").splitlines() if s.strip()]
    return stats, kept


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", type=Path, required=True, help="Lain-Language-Model/tools/train")
    ap.add_argument("--lm-src", type=Path, required=True, help="Lain-Language-Model/src (lain_lora.c)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="lain16k.tok")
    ap.add_argument("--cc", default="cc")
    args = ap.parse_args()

    teachers = args.train_dir.resolve() / "teachers"
    sys.path.insert(0, str(teachers))
    sys.path.insert(0, str(args.train_dir.resolve()))
    import filter_slop  # the training filter, not a copy

    expected: dict = {"max_tokens": MAX_TOKENS, "files": {}}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name in FILES:
            lines = [s for s in (FX / name).read_text(encoding="utf-8").splitlines() if s.strip()]
            per_line = []
            for s in lines:
                stats, kept = run_filter(filter_slop, [s], args.tokenizer, tmp)
                reasons = stats["reject_reasons"]
                assert len(reasons) <= 1 and stats["kept"] + sum(reasons.values()) == 1
                per_line.append({"reason": next(iter(reasons), None), "kept": kept[0] if kept else None})
            stats, kept = run_filter(filter_slop, lines, args.tokenizer, tmp)
            expected["files"][name] = {
                "lines": per_line,
                "whole_file": {"reject_reasons": stats["reject_reasons"], "kept_ids": [k.get("id") for k in kept]},
            }
            print(f"{name}: {len(lines)} lines, kept {stats['kept']}, reasons {stats['reject_reasons']}")
    (FX / "filter_expected.json").write_text(json.dumps(expected, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # the cartridge's router on the fixture registry
    registry = json.loads((FX / "registry.json").read_text(encoding="utf-8"))
    feed = []
    for b in registry["banks"]:
        # keyword field as export-lnlr.py pack_header() stores it (strip, lower, join, 64 bytes)
        kw = ",".join(p.strip().lower() for p in b["keywords"].split(",") if p.strip()).encode()[:64].decode()
        feed.append(f"B\t{b['aff_min']}\t{b['aff_max']}\t{b['wired_min']}\t{kw}")
    queries = [json.loads(s) for s in (FX / "route_queries.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    for q in queries:
        feed.append(f"Q\t{q['aff']}\t{q['wired']}\t{q['prompt']}")
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "route_harness"
        subprocess.run([args.cc, "-std=c99", "-O1", "-Wall", f"-I{args.lm_src}", str(CRATE / "tools" / "corpus_route_harness.c"), str(args.lm_src / "lain_lora.c"), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], input="\n".join(feed) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(queries), (len(out), len(queries))
    routed = []
    for q, line in zip(queries, out):
        head, scores = line.split("|")
        best, best_score = (int(x) for x in head.split())
        routed.append({**q, "best": best, "best_score": best_score, "scores": [int(x) for x in scores.split()]})
    (FX / "route_expected.json").write_text(json.dumps({"banks": [b["id"] for b in registry["banks"]], "queries": routed}, indent=1) + "\n", encoding="utf-8")
    print(f"route_expected.json: {len(routed)} prompts scored by lain_lora_score()")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
