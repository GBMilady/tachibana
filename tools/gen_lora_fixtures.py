#!/usr/bin/env python3
"""Reference dumps for LNLR adapter inference (src/lora.rs), from reference/lain_model.py.

    python3 tools/gen_lora_fixtures.py <models root> [--training-repo <Lain-Language-Model>]

For some tiny fixture models (tests/fixtures/tiny) and the first two real models under
<models root>/models, this attaches a random non-zero LoRA adapter with the reference's own
`attach_lora`, and records the logits in FP32 and with full QAT, the adapter itself as a
safetensors state dict (`export_lnlr_state_dict` keys, rank / alpha in the metadata), and
the delta each adapted linear of layer 0 adds in FP32.

With --training-repo it also runs that repo's own `tools/export-lnlr.py` on the adapter to
write LNLR v1 images in fp32, int8 and q4_0 into the fixtures, so the Rust LNLR reader is
tested on files the real exporter produced. Nothing is written outside tests/fixtures/lora,
and both paths come from the command line only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True  # importing the reference must not leave a __pycache__ beside it

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

CRATE = Path(__file__).resolve().parent.parent
TINY = (
    "tiny-qknorm-embfactor-sf",   # dense ReLU^2: main FFN w1/w2 under BF8, anchor untouched, 4Q/2KV
    "tiny-p2-siliconmax",         # MoE: the adapter's w1/w2 land on the shared expert, BF8
    "tiny-smoke",                 # dense SwiGLU: w3 target, Q4-g32
    "tiny-l1",                    # dense ReLU^2 Q4, sliding window, no BF8
)
RANK, ALPHA = 4, 8.0
NAMES = ("q", "k", "v", "o", "w1", "w2", "w3")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(model, x, qat: bool) -> torch.Tensor:
    model.set_qat(q4=qat, kv_int8=qat)
    with torch.no_grad():
        return model(x)[0].float()


def targets_of(lm, model) -> dict[str, object]:
    """The linears `attach_lora` adapts in layer 0, by target name."""
    blk = model.layers[0]
    ffn = blk.ffn if blk.ffn is not None else blk.moe.shared
    m = {"q": blk.attn.wq, "k": blk.attn.wk, "v": blk.attn.wv, "o": blk.attn.wo}
    if ffn is not None:
        m["w1"], m["w2"] = ffn.w1, ffn.w2
        if hasattr(ffn, "w3"):
            m["w3"] = ffn.w3
    return m


def dump(lm, model, ids: list[int], logit_pos: list[int], stem: str, out: Path, seed: int, export: Path | None, std: float | None) -> None:
    cfg = model.cfg
    model.eval()
    x = torch.tensor([ids], dtype=torch.long)
    i64 = lambda v: torch.tensor(v, dtype=torch.int64)
    base_fp, base_q = run(model, x, False), run(model, x, True)

    has_w3 = cfg.ffn_type == "swiglu"
    has_ffn = (not cfg.is_moe) or cfg.shared_hidden_dim > 0
    targets = ["q", "k", "v", "o"] + (["w1", "w2"] if has_ffn else []) + (["w3"] if has_w3 and has_ffn else [])
    n = model.attach_lora(rank=RANK, alpha=ALPHA, targets=targets, dropout=0.0)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("lora_A") or name.endswith("lora_B"):
                s = std if std is not None else 0.6 / (p.shape[1] ** 0.5)
                p.copy_(torch.randn(p.shape, generator=g) * s)

    # the delta each adapted linear of layer 0 adds, in FP32 (no activation quant)
    deltas: dict[str, torch.Tensor] = {}
    hooks = []
    for tname, lin in targets_of(lm, model).items():
        if lin.lora_A is None:
            continue

        def hook(m, a, out_, tname=tname):
            scale = m.lora_alpha / float(m.lora_rank)
            deltas[tname] = (F.linear(F.linear(a[0], m.lora_A), m.lora_B) * scale).reshape(-1, out_.shape[-1]).detach().clone()

        hooks.append(lin.register_forward_hook(hook))
    lora_fp = run(model, x, False)
    for h in hooks:
        h.remove()
    lora_q = run(model, x, True)
    model.set_qat(q4=False, kv_int8=False)

    sd = {k: v.detach().float().contiguous().clone() for k, v in model.export_lnlr_state_dict().items()}
    meta = {"rank": str(RANK), "alpha": str(ALPHA), "name": stem, "domain_tag": "fixture", "keywords": "wired,navi", "aff_min": "-100", "aff_max": "100", "wired_min": "40"}
    save_file(sd, str(out / f"{stem}.adapter.safetensors"), metadata=meta)
    tensors = {
        "tokens": i64(ids),
        "logit_pos": i64(logit_pos),
        "base_fp32": base_fp[logit_pos].contiguous(),
        "base_qat": base_q[logit_pos].contiguous(),
        "lora_fp32": lora_fp[logit_pos].contiguous(),
        "lora_qat": lora_q[logit_pos].contiguous(),
        "targets": i64([NAMES.index(t) for t in targets]),
    }
    for tname, d in deltas.items():
        # MoE shared-expert linears see every token as one flat batch: same row order
        tensors[f"delta0_{tname}"] = d.contiguous()
    save_file({k: v.detach().contiguous().clone() for k, v in tensors.items()}, str(out / f"{stem}.expect.safetensors"))
    moved = float((lora_fp - base_fp).abs().mean())
    print(f"[lora] {stem}: {n} modules, targets {','.join(targets)}; mean |logit change| {moved:.3f} (fp32)", flush=True)

    if export is not None:
        hidden = cfg.shared_hidden_dim if cfg.is_moe else cfg.hidden_dim
        # the intermediate .pt lives (briefly) in the fixture directory, not in the system's
        with tempfile.TemporaryDirectory(dir=out, prefix=".tmp-") as tmp:
            pt = Path(tmp) / "lora.pt"
            torch.save(model.export_lnlr_state_dict(), pt)
            for fmt in ("fp32", "int8", "q4_0"):
                dst = out / f"{stem}.{fmt}.lnlr"
                cmd = [
                    sys.executable, "-B", str(export), "--from-torch", str(pt), "--name", stem[:24], "--domain", "fixture",
                    "--keywords", "wired,navi", "--aff-min", "-100", "--aff-max", "100", "--wired-min", "40",
                    "--n-layers", str(cfg.n_layers), "--dim", str(cfg.dim), "--kv-dim", str(cfg.kv_dim),
                    "--hidden-dim", str(hidden), "--rank", str(RANK), "--alpha", str(ALPHA),
                    "--targets", ",".join(targets), "--fmt", fmt, "-o", str(dst),
                ]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"  export-lnlr {fmt} failed: {r.stderr.strip() or r.stdout.strip()}", flush=True)
                else:
                    print(f"  {dst.name}: {dst.stat().st_size} bytes", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="models root (reference/lain_model.py, models/<id>/)")
    ap.add_argument("--training-repo", type=Path, help="Lain-Language-Model checkout; its tools/export-lnlr.py writes the LNLR images")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    lm = load_module(root / "reference" / "lain_model.py", "lain_model")
    torch.set_num_threads(1)
    out = CRATE / "tests" / "fixtures" / "lora"
    out.mkdir(parents=True, exist_ok=True)
    export = None
    if args.training_repo is not None:
        export = args.training_repo.expanduser().resolve() / "tools" / "export-lnlr.py"
        if not export.is_file():
            raise SystemExit(f"no export-lnlr.py under {args.training_repo}")

    def load(mdir: Path):
        cfg = lm.LainModelConfig(**json.loads((mdir / "config.json").read_text())["model_config"])
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
        return model

    for i, name in enumerate(TINY):
        model = load(CRATE / "tests" / "fixtures" / "tiny" / name)
        g = torch.Generator().manual_seed(7000 + i)
        ids = torch.randint(0, model.cfg.vocab_size, (40,), generator=g).tolist()
        dump(lm, model, ids, list(range(len(ids))), f"tiny__{name}", out, 8000 + i, export, None)

    real = sorted(p for p in (root / "models").iterdir() if (p / "model.safetensors").is_file() and (p / "golden_check.json").is_file())
    for j, mdir in enumerate(real[:2]):
        ids = json.loads((mdir / "golden_check.json").read_text())["fp32"]["prompt_ids"]
        dump(lm, load(mdir), ids, sorted({0, 1, len(ids) // 2, len(ids) - 1}), f"real__{mdir.name}", out, 9000 + j, export, 0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
