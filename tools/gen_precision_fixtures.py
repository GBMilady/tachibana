#!/usr/bin/env python3
"""Reference fixtures for the precision suite (src/precision), from reference/lain_model.py.

    python3 tools/gen_precision_fixtures.py <models root> [--train-tools <Lain-Language-Model/tools/train>]

For every tiny fixture model (tests/fixtures/tiny) this writes, under tests/fixtures/precision/:

  <name>.json         the role map: every quantized weight tensor with the reference's module
                      role, the plan component it is filed under, its trained quantizer and the
                      SHA-256 of its fake-quantized values; and the what-if table: for each
                      what-if role and candidate quantizer, the SHA-256 of
                      fake_quant_weight_ste(weight, ...) per tensor, or the reason the
                      reference would not accept it.
  <name>.safetensors  (a subset of models) logits of a short sequence with one role isolated:
                      only that role quantized, every weight role but that one quantized (no
                      activation or KV rounding in either, so they are exact), and the full
                      N64-QAT plan without that component.

A role is isolated by setting the reference's own switches on that role's modules after
set_qat (emb, attn and anchor_shared all read cfg.qat_bits_attn, so the config alone cannot
separate them).

With --train-tools it also writes hot_rdram.json: estimate_hot_rdram_mib (ablate_codesign.py),
imported from that directory, for every tiny config and every model under <models root>/models.

Paths come from the command line only; nothing is written outside tests/fixtures/precision/.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

CRATE = Path(__file__).resolve().parent.parent
LOGIT_MODELS = (
    "tiny-qknorm-embfactor-sf",   # dense: anchor, scale-free gain, BF8, emb_proj
    "tiny-p2-siliconmax",         # MoE: shared expert, Q4 router, scale-free experts, BF8
    "tiny-untied-parallel-t3qk",  # untied wcls, ternary Q/K (attn mixes two quantizers)
    "tiny-l3",                    # pareto4 block-sparse
    "tiny-smoke-moe",             # SwiGLU MoE
    "tiny-fp16attn-global",       # qat_bits_attn = 0: emb / attn absent
)
COMPONENTS = ("emb", "attn", "ffn", "anchor_shared", "router", "act_bf8", "kv_int8")
WEIGHT_ROLES = ("emb", "attn", "ffn", "anchor_shared", "router")
SKIP_GROUP = "columns not divisible by the group size"
SKIP_GAIN = "scale-free ternary needs expert_gain"
SKIP_HEAD = "rows not divisible by head_dim"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def label(bits: int, group: int, alphabet: str, mode: str) -> str:
    """WeightQuant::label of the quantizer these fake_quant_weight_ste arguments select."""
    if bits == 4:
        return f"Q4-g{group}"
    if bits == 2:
        if alphabet == "ternary3":
            return {"row": "T3-row", "col": "T3-col", "head": "T3-head"}.get(mode, f"T3-g{group}")
        return f"P4-g{group}"
    return "FP"


def plan_role(name: str) -> str | None:
    """The plan component a module name is filed under (src/precision/roles.rs)."""
    if name in ("emb_proj", "wcls"):
        return "emb"
    if re.search(r"\.attn\.w[qkvo]$", name):
        return "attn"
    if re.search(r"\.ffn\.w[123]$", name) or re.search(r"\.moe\.experts\.\d+\.w[123]$", name):
        return "ffn"
    if re.search(r"\.ffn\.anchor_w[12]$", name) or re.search(r"\.moe\.shared\.w[123]$", name):
        return "anchor_shared"
    return None


def whatif_role(name: str) -> str | None:
    r = plan_role(name)
    if r == "attn":
        return "attn_qk" if re.search(r"\.w[qk]$", name) else "attn_vo"
    return r


def lins(lm, model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, lm.QatLoraLinear)]


def weight_table(lm, model):
    """(state-dict key, what-if role, torch role, weight, canonical quantizer args, has_gain, side)."""
    cfg = model.cfg
    out = [("tok_emb.weight", "emb", "functional", model.tok_emb.weight, (cfg.qat_bits_attn, cfg.qat_group_size, cfg.q2_alphabet, "g64", 64), False, None)]
    gains = {n: getattr(m, "expert_gain", None) is not None for n, m in model.named_modules() if isinstance(m, lm.ReLU2FFN)}
    for n, m in lins(lm, model):
        parent, leaf = n.rsplit(".", 1) if "." in n else ("", n)
        side = None
        if leaf in ("w1", "w3", "anchor_w1"):
            side = "up"
        elif leaf in ("w2", "anchor_w2"):
            side = "down"
        gain = gains.get(parent, False) and leaf in ("w1", "w2")
        out.append((n + ".weight", whatif_role(n), m.role, m.weight, (m.qat_bits, m.qat_group_size, m.q2_alphabet, m.ternary_mode, m.head_dim), gain, side))
    for n, m in model.named_modules():
        if isinstance(m, lm.RdramMoE):
            bits = 4 if m.router_qat_q4 else 0
            out.append((n + ".router_w", "router", "router", m.router_w, (bits, m.qat_group_size, "pareto4", "g64", 64), False, None))
    return out


def fq(lm, w, args):
    bits, group, alphabet, mode, head_dim = args
    if bits == 0:
        return w
    return lm.fake_quant_weight_ste(w, bits, group, alphabet, ternary_mode=mode, head_dim=head_dim)


def role_map(lm, model) -> dict:
    out = {}
    for key, wrole, trole, w, args, _, _ in weight_table(lm, model):
        prole = "attn" if wrole in ("attn_qk", "attn_vo") else wrole
        out[key] = {"plan_role": prole, "whatif_role": wrole, "torch_role": trole, "quantizer": label(*args[:4]), "sha256": sha(fq(lm, w, args))}
    return out


def whatif_table(lm, model) -> dict:
    cfg = model.cfg
    table = weight_table(lm, model)
    out: dict[str, dict] = {}
    for role in ("emb", "attn_qk", "attn_vo", "ffn", "anchor_shared", "router"):
        ts = [t for t in table if t[1] == role]
        if not ts:
            continue
        cands = [
            ("FP", lambda side: (0, 64, "pareto4", "g64", 64)),
            ("Q4-g32", lambda side: (4, 32, "pareto4", "g64", 64)),
            ("Q4-g64", lambda side: (4, 64, "pareto4", "g64", 64)),
            ("P4-g64", lambda side: (2, 64, "pareto4", "g64", 64)),
            ("T3-g64", lambda side: (2, 64, "ternary3", "g64", 64)),
        ]
        if role == "ffn":
            cands.append(("T3-row/col", lambda side: (2, 64, "ternary3", "col" if side == "down" else "row", 64)))
        if role == "attn_qk":
            cands.append(("T3-head", lambda side: (2, 64, "ternary3", "head", cfg.head_dim)))
        out[role] = {}
        for name, mk in cands:
            entry: dict = {}
            skipped = None
            for key, _, _, w, _, gain, side in ts:
                args = mk(side)
                if args[0] != 0 and args[3] == "g64" and w.shape[-1] % args[1] != 0:
                    skipped = SKIP_GROUP          # the reference asserts cols % group == 0
                    break
                if args[3] in ("row", "col") and not gain:
                    skipped = SKIP_GAIN           # ReLU2FFN only has expert_gain when trained scale-free
                    break
                if args[3] == "head" and w.shape[0] % args[4] != 0:
                    skipped = SKIP_HEAD
                    break
                entry[key] = sha(fq(lm, w, args))
            out[role][name] = {"skipped": skipped} if skipped else entry
    return out


def apply_plan(lm, model, plan: dict, canon: dict) -> None:
    """Sets the reference's own switches so exactly the components in `plan` are on."""
    model.set_qat(q4=False, kv_int8=False)
    model.cfg.qat_q4 = bool(plan["emb"])  # tok_emb and the factorized head follow the config switch
    for n, m in lins(lm, model):
        bits, act = canon[n]
        w_on = bool(plan[plan_role(n)])
        a_on = bool(plan["act_bf8"]) and act
        m.qat_q4 = w_on or a_on
        m.qat_bits = bits if w_on else 0
        m.act_bf8_qat = a_on
    for m in model.modules():
        if isinstance(m, lm.RdramMoE):
            m.qat_q4 = bool(plan["router"])
        elif isinstance(m, lm.LainAttention):
            m.qat_kv_int8 = bool(plan["kv_int8"])


def restore(lm, model, canon: dict) -> None:
    model.set_qat(q4=False, kv_int8=False)
    for n, m in lins(lm, model):
        m.act_bf8_qat = canon[n][1]


def run(model, x):
    with torch.no_grad():
        return model(x)[0].float()


def dump_logits(lm, model, out_path: Path, seed: int) -> None:
    model.set_qat(q4=True, kv_int8=True)  # canonical qat_bits per role
    canon = {n: (int(m.qat_bits), bool(m.act_bf8_qat)) for n, m in lins(lm, model)}
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.cfg.vocab_size, (12,), generator=g)
    x = ids[None]
    t = {"tokens": ids.to(torch.int64)}
    off = {c: False for c in COMPONENTS}
    weights_on = {c: c in WEIGHT_ROLES for c in COMPONENTS}
    full = {c: True for c in COMPONENTS}
    for c in COMPONENTS:
        apply_plan(lm, model, {**off, c: True}, canon)
        t[f"only_{c}"] = run(model, x)
        apply_plan(lm, model, {**full, c: False}, canon)
        t[f"without_{c}"] = run(model, x)
        if c in WEIGHT_ROLES:
            apply_plan(lm, model, {**weights_on, c: False}, canon)
            t[f"weights_without_{c}"] = run(model, x)
    apply_plan(lm, model, off, canon)
    t["all_off"] = run(model, x)
    apply_plan(lm, model, full, canon)
    t["all_on"] = run(model, x)
    restore(lm, model, canon)
    save_file({k: v.contiguous() for k, v in t.items()}, str(out_path))


def hot_rdram(train_tools: Path, configs: dict[str, dict]) -> dict:
    sys.path.insert(0, str(train_tools))
    ab = load_module(train_tools / "ablate_codesign.py", "ablate_codesign_for_precision")
    fields = {f.name for f in dataclasses.fields(ab.LainModelConfig)}
    out = {}
    for name, cfg in configs.items():
        c = ab.LainModelConfig(**{k: v for k, v in cfg.items() if k in fields})
        out[name] = {"hot_rdram_mib": ab.estimate_hot_rdram_mib(c), "config": cfg}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="models root (reference/lain_model.py, models/<id>/)")
    ap.add_argument("--train-tools", type=Path, help="Lain-Language-Model/tools/train, for estimate_hot_rdram_mib")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    lm = load_module(root / "reference" / "lain_model.py", "lain_model")
    torch.set_num_threads(1)  # column reductions change summation order with the thread count
    out = CRATE / "tests" / "fixtures" / "precision"
    out.mkdir(parents=True, exist_ok=True)

    configs: dict[str, dict] = {}
    tiny = sorted(p for p in (CRATE / "tests" / "fixtures" / "tiny").iterdir() if (p / "model.safetensors").is_file())
    for i, mdir in enumerate(tiny):
        cfg_json = json.loads((mdir / "config.json").read_text())["model_config"]
        configs[mdir.name] = cfg_json
        cfg = lm.LainModelConfig(**cfg_json)
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
        model.eval()
        model.set_qat(q4=True, kv_int8=True)
        doc = {"model": mdir.name, "roles": role_map(lm, model), "whatif": whatif_table(lm, model)}
        (out / f"{mdir.name}.json").write_text(json.dumps(doc, indent=1))
        if mdir.name in LOGIT_MODELS:
            dump_logits(lm, model, out / f"{mdir.name}.safetensors", 7000 + i)
        print(f"[precision] {mdir.name}: {len(doc['roles'])} tensors, what-if roles {list(doc['whatif'])}", flush=True)

    if args.train_tools:
        models_dir = root / "models"
        if models_dir.is_dir():
            for mdir in sorted(models_dir.iterdir()):
                if (mdir / "config.json").is_file():
                    configs[f"real:{mdir.name}"] = json.loads((mdir / "config.json").read_text())["model_config"]
        table = hot_rdram(args.train_tools.expanduser().resolve(), configs)
        (out / "hot_rdram.json").write_text(json.dumps(table, indent=1))
        print(f"[precision] hot_rdram.json: {len(table)} configs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
