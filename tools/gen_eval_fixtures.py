#!/usr/bin/env python3
"""Generate the reference fixtures of the eval suite v2 (tests/fixtures/eval/).

The expected numbers come from the training code itself, imported from the directory given
on the command line (Lain-Language-Model/tools/train); nothing is re-implemented here:

  eval_lain_val_ce      (ablate_codesign.py)  all-token CE and the special / post_special /
                                              plain buckets of the held-out Lain split
  build_sft_examples,
  collate_sft           (train_lain.py)       the Lain-turn mask and the action-token weight
  compute_eval_ppl      (eval_lain.py)        the masked PPL of the G-QAT gate
  eval_validation_ce,
  ShardStreamer         (ablate_codesign.py,
                         train_lain.py)       val CE over windows sampled from uint16 shards
  render_jsonl_record   (train_lain.py)       `messages` -> text

The model is one of the tiny random-init fixtures (vocab 512, seq_len 128), so the documents
are token IDs, not text: role and action specials are placed by hand so that every mask and
bucket has members, and some documents are longer than seq_len + 1 to exercise truncation.

    python3 tools/gen_eval_fixtures.py <Lain-Language-Model/tools/train> [--model tiny-l1]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

CRATE = Path(__file__).resolve().parent.parent
OUT = CRATE / "tests" / "fixtures" / "eval"

BOS, EOS, SYS, USER, LAIN, END = 0, 1, 2, 3, 4, 5
CARD_U, CARD_B, CARD_M, CARD_CLOSE, CARD_E = 6, 7, 8, 9, 23
MOOD, TAG_CLOSE = 20, 22
ACTIONS = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 24]


def make_docs(rng: np.random.Generator, vocab: int) -> list[list[int]]:
    def text(lo: int, hi: int) -> list[int]:
        return [int(t) for t in rng.integers(32, vocab, size=int(rng.integers(lo, hi)))]

    docs: list[list[int]] = []
    for i in range(30):
        ids = [BOS]
        if i % 5 != 4:  # most records open with a system card
            ids += [SYS, CARD_U] + text(1, 3) + [CARD_B] + text(2, 5)
            if i % 2 == 0:
                ids += [CARD_M] + text(2, 8)
            if i % 3 == 0:
                ids += [CARD_E] + text(2, 6)
            ids += [CARD_CLOSE, END] + text(1, 2)
        turns = 1 + int(rng.integers(0, 4)) if i % 7 != 6 else 5
        long = i % 6 == 3  # some records run past seq_len + 1
        for _ in range(turns):
            ids += [USER] + text(2, 30 if long else 12) + [END] + text(1, 2)
            ids += [LAIN, MOOD] + text(1, 2) + [TAG_CLOSE] + text(3, 60 if long else 20)
            for _ in range(int(rng.integers(0, 3))):
                ids += [ACTIONS[int(rng.integers(0, len(ACTIONS)))]] + text(1, 5) + [TAG_CLOSE]
            ids += [END] + text(1, 2)
        if i == 11:  # a record with no Lain turn at all: outside the SFT mask entirely
            ids = [BOS, USER] + text(6, 12) + [END]
        ids.append(EOS)
        docs.append(ids)
    return docs


class IdTok:
    """Stands in for the tokenizer in build_sft_examples: the 'text' is the token IDs."""

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        return [int(t) for t in text.split()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_dir", type=Path, help="Lain-Language-Model/tools/train (imported from, never written to)")
    ap.add_argument("--model", default="tiny-l1", help="tiny fixture model under tests/fixtures/tiny/")
    args = ap.parse_args()
    train_dir = args.train_dir.expanduser().resolve()
    sys.path.insert(0, str(train_dir))
    import ablate_codesign  # noqa: E402
    import eval_lain  # noqa: E402
    import train_lain  # noqa: E402
    from lain_model import LainModel, LainModelConfig  # noqa: E402

    torch.set_num_threads(1)
    device = torch.device("cpu")
    mdir = CRATE / "tests" / "fixtures" / "tiny" / args.model
    cfg = LainModelConfig(**json.loads((mdir / "config.json").read_text())["model_config"])
    model = LainModel(cfg)
    model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
    model.eval()
    model.set_qat(q4=False, kv_int8=False)
    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261207)
    docs = make_docs(rng, cfg.vocab_size)
    (OUT / "docs.json").write_text(json.dumps({"docs": [{"id": f"d{i:02d}", "tokens": d} for i, d in enumerate(docs)]}) + "\n")

    # all-token CE and buckets: the ablation's held-out Lain metric
    seqs = [d[: cfg.seq_len + 1] for d in docs]
    buckets = ablate_codesign.eval_lain_val_ce(model, seqs, device)
    model.eval()

    # Lain-turn CE: the SFT mask, through the training example builder
    with tempfile.TemporaryDirectory() as tmp:
        jsonl = Path(tmp) / "ids.jsonl"
        jsonl.write_text("".join(json.dumps({"text": " ".join(map(str, d))}) + "\n" for d in docs))
        ex10 = train_lain.build_sft_examples([jsonl], IdTok(), cfg.seq_len, action_weight=1.0)
        ex15 = train_lain.build_sft_examples([jsonl], IdTok(), cfg.seq_len, action_weight=1.5)
    lain_ce = math.log(eval_lain.compute_eval_ppl(model, ex10, device))
    model.eval()
    with torch.no_grad():
        x, y, w = train_lain.collate_sft(ex15, device)
        logits = model(x).float()
        tok_ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view_as(y)
        lain_ce_15 = float(((tok_ce * w).sum() / w.sum().clamp_min(1.0)).item())  # the SFT loss of train_lain.py
        lain_weight_15 = float(w.sum().item())
        lain_targets = int((w > 0).sum().item())

    # uint16 shards and training's validation CE over windows drawn by training's sampler
    shard_dir = OUT / "shards"
    shard_dir.mkdir(exist_ok=True)
    sizes = {"train_0000.bin": 2048, "val_0000.bin": 3000, "val_0001.bin": 1500}
    for name, n in sizes.items():
        ids = rng.integers(32, cfg.vocab_size, size=n).astype(np.uint16)
        ids[rng.integers(0, n, size=n // 40)] = rng.integers(0, 32, size=n // 40).astype(np.uint16)
        (shard_dir / name).write_bytes(ids.astype("<u2").tobytes())
    (shard_dir / "manifest.json").write_text(json.dumps({
        "tokenizer": "tiny512",
        "vocab_size": cfg.vocab_size,
        "dtype": "uint16",
        "documents": 3,
        "train_tokens": sizes["train_0000.bin"],
        "val_tokens": sizes["val_0000.bin"] + sizes["val_0001.bin"],
        "train_shards": ["train_0000.bin"],
        "val_shards": ["val_0000.bin", "val_0001.bin"],
    }, indent=2) + "\n")

    class Recorder:
        """Training's own ShardStreamer, with the windows it hands out written down."""

        def __init__(self) -> None:
            self.inner = train_lain.ShardStreamer(shard_dir, "val", cfg.seq_len, seed=1337)
            self.windows: list[list[int]] = []

        def sample_batch(self, batch_size, dev):
            vx, vy = self.inner.sample_batch(batch_size, dev)
            for b in range(batch_size):
                self.windows.append([int(t) for t in vx[b].tolist()] + [int(vy[b, -1])])
            return vx, vy

    rec = Recorder()
    val_ce = ablate_codesign.eval_validation_ce(model, rec, batches=4, batch_size=4, device=device)
    model.eval()
    (OUT / "shard_windows.json").write_text(json.dumps({"docs": [{"id": f"w{i:02d}", "tokens": t} for i, t in enumerate(rec.windows)]}) + "\n")

    # messages -> text, as SFT renders it
    records = [
        {"messages": [{"role": "system", "content": "[U:Kirt|B:close(a+52,t+38,p+28,w68)|M:likes N64]"}, {"role": "user", "content": "hi"}, {"role": "lain", "content": "<mood:smile>hello."}]},
        {"messages": [{"role": "sys", "content": "[U:?|B:stranger(a+0,t+0,p+0,w0)]"}, {"role": "User", "content": "who are you?"}, {"role": "assistant", "content": "<mood:idle>...Lain."}]},
        {"messages": [{"role": "user", "content": "line one\nline two"}, {"role": "tool", "content": "skipped: not a known role"}, {"role": "LAIN", "content": "<mood:blush>w-wait...<rel:aff=+2><mem:name=Kirt>"}, {"role": "user", "content": "again"}, {"role": "lain", "content": "<mood:smirk>fine."}]},
        {"text": "<|sys|>[U:Al|B:friend(a+30,t+20,p+10,w5)]<|end|>\n<|user|>hey<|end|>\n<|lain|><mood:smile>hey.<|end|>"},
        {"messages": []},
    ]
    (OUT / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (OUT / "messages_rendered.json").write_text(json.dumps([train_lain.render_jsonl_record(r) for r in records], indent=1) + "\n")

    expected = {
        "model": args.model,
        "seq_len": cfg.seq_len,
        "vocab_size": cfg.vocab_size,
        "docs": len(docs),
        "docs_longer_than_context": sum(len(d) > cfg.seq_len + 1 for d in docs),
        "all_ce": buckets["total"],
        "buckets": {k: buckets[k] for k in ("plain", "post_special", "special")},
        "lain_ce": lain_ce,
        "lain_examples": len(ex10),
        "lain_targets": lain_targets,
        "lain_ce_action_1p5": lain_ce_15,
        "lain_weight_action_1p5": lain_weight_15,
        "val_ce_shard_windows": val_ce,
        "shard_windows": len(rec.windows),
        "sources": {
            "all_ce, buckets": "ablate_codesign.eval_lain_val_ce (rounded to 4 decimals there)",
            "lain_ce": "log(eval_lain.compute_eval_ppl) over train_lain.build_sft_examples(action_weight=1.0)",
            "lain_ce_action_1p5": "the SFT loss expression of train_lain.py over collate_sft(build_sft_examples(action_weight=1.5))",
            "val_ce_shard_windows": "ablate_codesign.eval_validation_ce over train_lain.ShardStreamer(seed=1337), 4 batches of 4",
        },
        "precision": "fp32 (set_qat(q4=False, kv_int8=False))",
        "torch": torch.__version__,
    }
    (OUT / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    print(json.dumps({k: v for k, v in expected.items() if k not in ("sources",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
