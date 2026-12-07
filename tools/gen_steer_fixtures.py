#!/usr/bin/env python3
"""Reference results for the neuron steerer (src/steer/), from reference/lain_model.py.

    python3 tools/gen_steer_fixtures.py <models root> [--out <dir>]

For tiny fixture models (tests/fixtures/tiny), in FP32, this applies each kind of
intervention to the reference with torch hooks and records the logits at every position:

  * ablate / boost / clamp: a forward_pre_hook on `w2` of the chosen FFN, anchor, shared
    expert or routed expert that edits its input (so the value is the one multiplied into
    W2: after ReLU^2, the block top-K mask and expert_gain);
  * forced / banned experts: `torch.topk` is wrapped for the router call of one layer;
  * a residual add: a forward hook on one block adding a vector to its output;

and, for `steer::find`, the per-unit mean and firing frequency of every hidden site over a
small document set, taken from pre-hooks on the same `w2` modules.

Every sequence stays under 32 tokens: from 32 flat tokens on, the reference MoE takes a fused
path that never calls the expert modules, so hooks on them would silently not fire.

The interventions are written to <name>.json in the serde form of `steer::edit::Intervention`;
tensors go to <name>.safetensors. The models root is taken from the command line only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

CRATE = Path(__file__).resolve().parent.parent
DENSE = ("tiny-qknorm-embfactor-sf", "tiny-l3", "tiny-smoke", "tiny-blocksparse-anchor")
MOE = ("tiny-moe-logitbias-sf-bf8", "tiny-smoke-moe", "tiny-moe-nobias", "tiny-p2-siliconmax")
T = 24            # < 32 flat tokens, so the MoE runs the per-expert path
DOCS, DOC_T = 3, 20


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def logits_of(model, x):
    with torch.no_grad():
        return model(x)[0].float().contiguous()


def w2_module(model, iv):
    """The `w2` whose input the intervention edits."""
    blk = model.layers[iv["layer"]]
    target = iv.get("target", "ffn")
    if blk.is_moe:
        if target == "shared":
            return blk.moe.shared.w2
        return blk.moe.experts[iv["expert"]].w2
    if target == "anchor":
        return blk.ffn.anchor_w2
    return blk.ffn.w2


class Patch:
    """Applies a list of interventions to the reference for the duration of a `with`."""

    def __init__(self, model, interventions, resid=None):
        self.model, self.ivs, self.resid = model, interventions, resid
        self.hooks, self.real_topk, self.call = [], torch.topk, 0

    def __enter__(self):
        route = {}
        for iv in self.ivs:
            kind = iv["kind"]
            if kind in ("force_experts", "ban_experts"):
                route[iv["layer"]] = iv
                continue
            idx = torch.tensor(iv["indices"], dtype=torch.long)

            def pre(m, a, kind=kind, idx=idx, iv=iv):
                x = a[0].clone()
                if kind == "ablate":
                    x[..., idx] = 0.0
                elif kind == "boost":
                    x[..., idx] = x[..., idx] * iv["factor"]
                elif kind == "clamp":
                    x[..., idx] = iv["value"]
                return (x,)

            self.hooks.append(w2_module(self.model, iv).register_forward_pre_hook(pre))
        if self.resid is not None:
            layer, vec, scale = self.resid

            def post(m, a, out):
                return (out[0] + scale * vec, out[1])

            self.hooks.append(self.model.layers[layer].register_forward_hook(post))
        if route:
            # MoE fixture models have no block-sparse FFN, so every topk call in the forward
            # is a router's, one per layer in layer order.
            real = self.real_topk

            def topk(inp, k, dim=-1, largest=True, sorted=True):
                layer = self.call
                self.call += 1
                iv = route.get(layer)
                if iv is None:
                    return real(inp, k=k, dim=dim, largest=largest, sorted=sorted)
                if iv["kind"] == "force_experts":
                    idx = torch.tensor(iv["experts"], dtype=torch.long).expand(inp.shape[0], -1)
                    return inp.gather(-1, idx), idx
                banned = inp.clone()
                banned[..., torch.tensor(iv["experts"], dtype=torch.long)] = float("-inf")
                _, idx = real(banned, k=k, dim=dim, largest=largest, sorted=sorted)
                return inp.gather(-1, idx), idx

            torch.topk = topk
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        torch.topk = self.real_topk


def hidden_modules(model):
    """(site label, w2 module) for every hidden site of the model."""
    out = []
    for l, blk in enumerate(model.layers):
        if blk.is_moe:
            if blk.moe.shared is not None:
                out.append((f"ffn_hidden.{l}", blk.moe.shared.w2))
            for e, ex in enumerate(blk.moe.experts):
                out.append((f"expert_hidden.{l}.{e}", ex.w2))
        else:
            out.append((f"ffn_hidden.{l}", blk.ffn.w2))
            if getattr(blk.ffn, "anchor_w2", None) is not None:
                out.append((f"anchor_hidden.{l}", blk.ffn.anchor_w2))
    return out


def capture_hidden(model, x):
    """site label -> [rows, hidden] input of that w2 for one sequence (rows = positions that
    reached it; for a routed expert only the tokens routed to it)."""
    got, hooks = {}, []
    for label, mod in hidden_modules(model):
        def pre(m, a, label=label):
            got[label] = a[0].reshape(-1, a[0].shape[-1]).detach().clone()
        hooks.append(mod.register_forward_pre_hook(pre))
    logits_of(model, x)
    for h in hooks:
        h.remove()
    return got


def top_units(act, n):
    """The n units with the largest mean activation."""
    return [int(i) for i in torch.topk(act.mean(dim=0), k=n).indices.tolist()]


def gen_model(lm, name: str, out_dir: Path, seed: int) -> None:
    mdir = CRATE / "tests" / "fixtures" / "tiny" / name
    cfg = lm.LainModelConfig(**json.loads((mdir / "config.json").read_text())["model_config"])
    model = lm.LainModel(cfg)
    model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
    model.eval()
    model.set_qat(q4=False, kv_int8=False)
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(32, cfg.vocab_size, (1, T), generator=g)
    for p, tok in ((3, 3), (9, 4), (10, 20), (12, 22), (13, 11), (17, 22), (18, 5)):
        x[0, p] = tok       # some role and action specials, for the class selectors
    tensors = {"tokens": x[0].to(torch.int64), "base": logits_of(model, x)}
    hidden = capture_hidden(model, x)
    cases = []

    def add_case(case: str, ivs, resid=None):
        with Patch(model, ivs, resid):
            tensors[f"logits.{case}"] = logits_of(model, x)
        entry = {"name": case, "interventions": ivs}
        if resid is not None:
            tensors[f"vector.{case}"] = resid[1].float().contiguous()
            entry["resid"] = {"layer": resid[0], "scale": resid[2]}
        cases.append(entry)

    mid = min(1, cfg.n_layers - 1)
    last = cfg.n_layers - 1
    if not cfg.is_moe:
        u = top_units(hidden[f"ffn_hidden.{mid}"], 3)
        u2 = top_units(hidden[f"ffn_hidden.{last}"], 2)
        add_case("ablate", [{"kind": "ablate", "layer": mid, "indices": u}])
        add_case("boost", [{"kind": "boost", "layer": mid, "indices": u[:2], "factor": 3.0}])
        add_case("clamp", [{"kind": "clamp", "layer": mid, "indices": u[:2], "value": 0.75}])
        add_case("multi", [{"kind": "ablate", "layer": 0, "indices": top_units(hidden["ffn_hidden.0"], 4)},
                           {"kind": "boost", "layer": last, "indices": u2, "factor": 0.25},
                           {"kind": "clamp", "layer": mid, "indices": [u[2]], "value": 2.0}])
        if f"anchor_hidden.{mid}" in hidden:
            ua = top_units(hidden[f"anchor_hidden.{mid}"], 2)
            add_case("anchor", [{"kind": "ablate", "layer": mid, "target": "anchor", "indices": ua},
                                {"kind": "clamp", "layer": last, "target": "anchor", "indices": [ua[0]], "value": 1.5}])
    else:
        ne, k = cfg.n_experts, cfg.n_experts_active
        # the expert that saw the most tokens in the middle layer
        rows = {e: hidden.get(f"expert_hidden.{mid}.{e}", torch.zeros(0, 1)).shape[0] for e in range(ne)}
        e_busy = max(rows, key=rows.get)
        u = top_units(hidden[f"expert_hidden.{mid}.{e_busy}"], 3)
        add_case("ablate", [{"kind": "ablate", "layer": mid, "expert": e_busy, "indices": u}])
        add_case("boost", [{"kind": "boost", "layer": mid, "expert": e_busy, "indices": u[:2], "factor": 3.0}])
        add_case("clamp", [{"kind": "clamp", "layer": mid, "expert": e_busy, "indices": u[:2], "value": 0.75}])
        if f"ffn_hidden.{mid}" in hidden:
            us = top_units(hidden[f"ffn_hidden.{mid}"], 2)
            add_case("shared", [{"kind": "ablate", "layer": mid, "target": "shared", "indices": us},
                                {"kind": "boost", "layer": 0, "target": "shared", "indices": us[:1], "factor": 2.0}])
        forced = [(e_busy + 1 + i) % ne for i in range(k)]
        add_case("force", [{"kind": "force_experts", "layer": mid, "experts": forced}])
        add_case("force_one", [{"kind": "force_experts", "layer": 0, "experts": [ne - 1]}])
        add_case("ban", [{"kind": "ban_experts", "layer": mid, "experts": [e_busy]}])
        if ne - 2 >= k:
            add_case("ban_two", [{"kind": "ban_experts", "layer": 0, "experts": [0, e_busy if e_busy != 0 else 1]},
                                 {"kind": "ablate", "layer": last, "expert": e_busy, "indices": [0, 1, 2]}])
    vec = torch.randn(cfg.dim, generator=g)
    add_case("resid", [], resid=(mid, vec, 0.5))

    # steer::find: per-unit statistics over a document set
    docs = torch.randint(32, cfg.vocab_size, (DOCS, DOC_T), generator=g)
    docs[0, 4], docs[0, 9], docs[1, 2], docs[1, 11], docs[2, 7], docs[2, 15] = 4, 20, 22, 12, 5, 3
    tensors["find.docs"] = docs.to(torch.int64)
    rows: dict[str, list] = {}
    special_rows: dict[str, list] = {}
    plain_rows: dict[str, list] = {}
    for d in range(DOCS):
        xd = docs[d : d + 1]
        got = capture_hidden(model, xd)
        is_special = xd[0] < 32
        for label, act in got.items():
            rows.setdefault(label, []).append(act)
            # sites every position reaches (a routed expert only sees the tokens routed to
            # it, and the hook does not say which, so it has no class split here)
            if not label.startswith("expert_hidden"):
                special_rows.setdefault(label, []).append(act[is_special])
                plain_rows.setdefault(label, []).append(act[~is_special])
    for label, parts in rows.items():
        act = torch.cat(parts)
        tensors[f"find.mean.{label}"] = act.mean(dim=0).float().contiguous()
        tensors[f"find.freq.{label}"] = (act > 0).float().mean(dim=0).contiguous()
        tensors[f"find.n.{label}"] = torch.tensor([act.shape[0]], dtype=torch.int64)
    for label, parts in special_rows.items():
        a_in, a_out = torch.cat(parts), torch.cat(plain_rows[label])
        tensors[f"find.special.mean_in.{label}"] = a_in.mean(dim=0).float().contiguous()
        tensors[f"find.special.mean_out.{label}"] = a_out.mean(dim=0).float().contiguous()
        tensors[f"find.special.freq_in.{label}"] = (a_in > 0).float().mean(dim=0).contiguous()
        tensors[f"find.special.n.{label}"] = torch.tensor([a_in.shape[0], a_out.shape[0]], dtype=torch.int64)

    save_file(tensors, str(out_dir / f"{name}.safetensors"))
    (out_dir / f"{name}.json").write_text(json.dumps({"model": name, "is_moe": cfg.is_moe, "cases": cases}, indent=1))
    print(f"[steer] {name}: {len(cases)} edit cases, {len(rows)} hidden sites", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="models root holding reference/lain_model.py")
    ap.add_argument("--out", type=Path, default=CRATE / "tests" / "fixtures" / "steer")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    lm = load_module(root / "reference" / "lain_model.py", "lain_model")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(DENSE + MOE):
        gen_model(lm, name, args.out, 4100 + i)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
