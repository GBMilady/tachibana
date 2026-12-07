#!/usr/bin/env python3
"""Reference results for the chat-lab gates (src/chat/gates.rs), produced by the training code.

    tools/gen_gate_fixtures.py <training-tools dir>      e.g. .../Lain-Language-Model/tools/train

Reads the hand-written replies in tests/fixtures/chat_lab/replies.jsonl, runs each through
`scan_turn_tags` of `validate_lain_dataset.py` *imported from the directory given* (nothing is
re-implemented here), and writes tests/fixtures/chat_lab/validator_expected.json with the
error codes, warning codes and turn flags per reply. When `eval_lain.py` can be imported
(it needs torch), each reply also records whether `ASSISTANT_SLOP_RE` matches.

The directory is a command-line argument only; no machine path is written into the crate.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

# The training tools live in another repository: importing them must leave nothing behind there.
sys.dont_write_bytecode = True

CRATE = Path(__file__).resolve().parent.parent
FIXTURES = CRATE / "tests" / "fixtures" / "chat_lab"


def load(train_dir: Path, name: str):
    path = train_dir / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    train_dir = Path(sys.argv[1]).expanduser().resolve()
    sys.path.insert(0, str(train_dir))
    val = load(train_dir, "validate_lain_dataset")
    slop_re = None
    try:
        slop_re = load(train_dir, "eval_lain").ASSISTANT_SLOP_RE
    except Exception as exc:  # torch or a checkpoint dependency is missing
        print(f"note: eval_lain not importable ({exc.__class__.__name__}); slop results left out", file=sys.stderr)

    out = []
    with (FIXTURES / "replies.jsonl").open(encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            rec = json.loads(raw)
            report = val.ValidationReport()
            flags = val.scan_turn_tags(rec["reply"], line_no, "<|lain|>", report)
            row = {
                "id": rec["id"],
                "errors": [e.code for e in report.errors],
                "warnings": [w.code for w in report.warnings],
                "flags": flags,
            }
            if slop_re is not None:
                row["slop"] = bool(slop_re.search(rec["reply"]))
            out.append(row)

    payload = {
        "source": "validate_lain_dataset.scan_turn_tags(reply, line, '<|lain|>', report)"
        + (" + eval_lain.ASSISTANT_SLOP_RE" if slop_re is not None else ""),
        "replies": out,
    }
    (FIXTURES / "validator_expected.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    codes = sorted({c for r in out for c in r["errors"]})
    print(f"{len(out)} replies; error codes covered: {', '.join(codes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
