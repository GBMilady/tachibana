#!/usr/bin/env python3
"""Reference values for residual stream tracing (src/trace), from reference/lain_model.py.

    python3 tools/gen_trace_fixtures.py <reference dir> <fixtures dir>

<reference dir> holds lain_model.py; <fixtures dir> is normally tests/fixtures/trace. Both
come from the command line only. The models are three tiny fixtures of this crate
(tests/fixtures/tiny): an MoE with the x0 blend and U-Net skips, a parallel attention+FFN
model with an untied classifier, and a dense model with a factorized head. FP32, 28 tokens
(under 32, so the reference MoE dispatches expert by expert and each expert's output can be
hooked). Written per model: <name>.safetensors and <name>.json.

  lens    forward hooks on every block output (and the stream between attention and FFN),
          read out through final_norm and the model's own head: target log-prob per cell.
  dla     hooks on blk.attn, blk.ffn / blk.moe (and moe.shared / each expert) outputs,
          carried through the reference's x0 blend and U-Net skip scalars, final norm
          frozen at its observed scale, read through the head. Gates of the routed experts
          are solved from moe_out = shared + sum gate_e * expert_e, not recomputed.
  attn    F.scaled_dot_product_attention returns no weights, so it is replaced, in the
          reference module's namespace only, by the same computation written out; the
          script asserts the logits move by less than 1e-4 (no written-out form matches
          torch's kernel to the last bit), then stores the weights. A 44-token run
          is added so the 32-token sliding window is engaged.
  patch   a hook overwrites one site at one position of the corrupt run with its clean
          value on the full-sequence forward; the metric after each patch is stored.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

CRATE = Path(__file__).resolve().parent.parent
TINY = ("tiny-p2-siliconmax", "tiny-untied-parallel-t3qk", "tiny-qknorm-embfactor-sf")
T = 28
T_LONG = 44
PATTERNS: list[torch.Tensor] = []


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
    """scaled_dot_product_attention written out the way torch computes it, recording the weights."""
    s = math.sqrt(1.0 / math.sqrt(q.shape[-1]))
    att = (q * s) @ (k.transpose(-2, -1) * s)
    t, n = att.shape[-2:]
    mask = torch.ones(t, n, dtype=torch.bool).tril() if is_causal else attn_mask
    if mask is not None:
        att = att + torch.zeros(t, n, dtype=att.dtype).masked_fill(~mask, float("-inf"))
    att = torch.softmax(att, dim=-1)
    PATTERNS.append(att[0].detach().clone())
    return att @ v


class RecordingF(types.SimpleNamespace):
    """torch.nn.functional with one function replaced; only the reference module sees it."""

    def __getattr__(self, name):
        return getattr(F, name)


def run(model, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return model(torch.tensor([ids], dtype=torch.long))[0].float()


def classify(model, h: torch.Tensor) -> torch.Tensor:
    """The tail of LainModel.forward after final_norm, FP32."""
    if model.wcls is not None:
        return F.linear(h, model.wcls.weight)
    if model.emb_proj is not None:
        return F.linear(F.linear(h, model.emb_proj.weight.t()), model.tok_emb.weight)
    return F.linear(h, model.tok_emb.weight)


def head(model, resid: torch.Tensor) -> torch.Tensor:
    return classify(model, model.final_norm(resid))


def capture(model, ids: list[int]) -> tuple[torch.Tensor, dict]:
    """One FP32 forward with hooks: per layer [T, d] tensors, plus the MoE parts."""
    got: dict[str, list] = {k: [] for k in ("resid_pre", "resid_post", "attn_out", "ffn_out", "resid_mid", "shared_out", "moe_in")}
    experts: list[list[tuple[int, torch.Tensor, torch.Tensor]]] = []
    hooks = []
    for li, blk in enumerate(model.layers):
        hooks.append(blk.register_forward_pre_hook(lambda m, a: got["resid_pre"].append(a[0][0].detach().clone())))
        hooks.append(blk.register_forward_hook(lambda m, a, out: got["resid_post"].append(out[0][0].detach().clone())))
        hooks.append(blk.attn.register_forward_hook(lambda m, a, out: got["attn_out"].append(out[0][0].detach().clone())))
        if blk.ffn_norm is not None:
            hooks.append(blk.ffn_norm.register_forward_pre_hook(lambda m, a: got["resid_mid"].append(a[0][0].detach().clone())))
        if blk.is_moe:
            experts.append([])
            moe = blk.moe
            hooks.append(moe.register_forward_pre_hook(lambda m, a: got["moe_in"].append(a[0].reshape(-1, a[0].shape[-1]).detach().clone())))
            hooks.append(moe.register_forward_hook(lambda m, a, out: got["ffn_out"].append(out[0].detach().clone())))
            if moe.shared is not None:
                hooks.append(moe.shared.register_forward_hook(lambda m, a, out: got["shared_out"].append(out.detach().clone())))
            for e, ex in enumerate(moe.experts):
                hooks.append(ex.register_forward_hook(lambda m, a, out, li=len(experts) - 1, e=e: experts[li].append((e, a[0].detach().clone(), out.detach().clone()))))
        else:
            hooks.append(blk.ffn.register_forward_hook(lambda m, a, out: got["ffn_out"].append(out[0].detach().clone())))
    logits = run(model, ids)
    for h in hooks:
        h.remove()
    cap = {k: torch.stack(v) for k, v in got.items() if v}
    cap["embed"] = cap["resid_pre"][0].clone()
    cap["experts"] = experts
    return logits, cap


def expert_parts(cap: dict, layer: int, pos: int, tol: float = 1e-4):
    """Routed experts at (layer, pos): [(expert, gate, output [d])] ascending by expert.
    Rows are matched by input equality; gates solved by least squares in float64."""
    flat = cap["moe_in"][layer]
    assert flat.shape[0] < 32, "the reference batches experts from 32 tokens on; hooks would not fire"
    parts = []
    for e, inp, out in cap["experts"][layer]:
        hit = (inp == flat[pos]).all(dim=1).nonzero().flatten()
        if len(hit):
            parts.append((e, out[int(hit[0])].double()))
    parts.sort(key=lambda p: p[0])
    shared = cap["shared_out"][layer][pos].double() if "shared_out" in cap else torch.zeros_like(parts[0][1])
    rhs = cap["ffn_out"][layer][pos].double() - shared
    a = torch.stack([p[1] for p in parts], dim=1)
    gates = torch.linalg.lstsq(a, rhs.unsqueeze(1)).solution.flatten()
    assert float((a @ gates - rhs).abs().max()) < tol, "gates do not rebuild the MoE output"
    return [(e, float(g), o) for (e, o), g in zip(parts, gates)], shared


def dla(model, cap: dict, pos: int, target: int, baseline: int | None):
    """Component logits by carrying each component through the reference's linear residual
    operations (lain_model.py forward loop) with the final norm frozen."""
    cfg = model.cfg
    n = cfg.n_layers
    n_skips = model.n_unet_skips
    x0 = cap["embed"][pos].double()
    names, vecs = ["embed"], [x0.clone()]
    snaps: list[list[torch.Tensor]] = []
    for i in range(n):
        if model.x_resid_weights is not None and i > 0:
            xr, x0r = float(model.x_resid_weights[i]), float(model.x0_resid_weights[i])
            vecs = [v * xr for v in vecs]
            vecs[0] = vecs[0] + x0r * x0
        if model.unet_skip_weights is not None and i >= n - n_skips:
            w = float(model.unet_skip_weights[(n - 1) - i])
            snap = snaps[(n - 1) - i]
            vecs = [v + w * snap[j] if j < len(snap) else v for j, v in enumerate(vecs)]
        if model.unet_skip_weights is not None and i < n_skips:
            snaps.append([v.clone() for v in vecs])
        names.append(f"attn_out.{i}")
        vecs.append(cap["attn_out"][i][pos].double())
        if cfg.is_moe:
            parts, shared = expert_parts(cap, i, pos)
            if "shared_out" in cap:
                names.append(f"shared.{i}")
                vecs.append(shared)
            for e, g, o in parts:
                names.append(f"expert.{i}.{e}")
                vecs.append(g * o)
        else:
            names.append(f"ffn_out.{i}")
            vecs.append(cap["ffn_out"][i][pos].double())
    x_last = cap["resid_post"][n - 1][pos].double()
    assert float((torch.stack(vecs).sum(0) - x_last).abs().max()) < 1e-4, "components do not sum to the residual"
    scale = 1.0 / math.sqrt(float((x_last * x_last).mean()) + cfg.rms_eps)
    gain = model.final_norm.weight.double()
    logits = []
    for v in vecs:
        out = classify(model, (v * scale * gain).float()).double()
        logits.append(float(out[target] - (out[baseline] if baseline is not None else 0.0)))
    return names, logits, scale


def patched_metric(model, ids, site: str, layer: int, pos: int, clean_value: torch.Tensor, metric) -> float:
    blk = model.layers[layer]
    if site == "resid_pre":
        def pre(m, a):
            x = a[0].clone()
            x[0, pos] = clean_value
            return (x,) + tuple(a[1:])
        h = blk.register_forward_pre_hook(pre)
    elif site == "resid_post":
        def post(m, a, out):
            x = out[0].clone()
            x[0, pos] = clean_value
            return (x, out[1])
        h = blk.register_forward_hook(post)
    elif site == "attn_out":
        def attn(m, a, out):
            x = out[0].clone()
            x[0, pos] = clean_value
            return (x, out[1])
        h = blk.attn.register_forward_hook(attn)
    else:
        def ffn(m, a, out):
            x = out.clone()
            x[0, pos] = clean_value
            return x
        h = (blk.moe if blk.is_moe else blk.ffn).register_forward_hook(ffn)
    logits = run(model, ids)
    h.remove()
    return metric(logits[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path, help="directory containing lain_model.py")
    ap.add_argument("fixtures", type=Path, help="output directory (tests/fixtures/trace)")
    args = ap.parse_args()
    lm = load_module(args.reference.expanduser().resolve() / "lain_model.py", "lain_model")
    out_dir = args.fixtures.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    i64 = lambda v: torch.tensor(v, dtype=torch.int64)

    for mi, name in enumerate(TINY):
        mdir = CRATE / "tests" / "fixtures" / "tiny" / name
        cfg = lm.LainModelConfig(**json.loads((mdir / "config.json").read_text())["model_config"])
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
        model.eval()
        model.set_qat(q4=False, kv_int8=False)
        g = torch.Generator().manual_seed(7000 + mi)
        ids = torch.randint(0, cfg.vocab_size, (T,), generator=g).tolist()
        n = cfg.n_layers
        tensors: dict[str, torch.Tensor] = {"tokens": i64(ids)}
        meta: dict = {"model": name, "tokens": T}

        # ---- lens
        logits, cap = capture(model, ids)
        with torch.no_grad():
            assert float((head(model, cap["resid_post"][n - 1]) - logits).abs().max()) < 1e-5
        depth, resid = ["embed"], [cap["embed"]]
        for i in range(n):
            if "resid_mid" in cap:
                depth.append(f"resid_mid.{i}")
                resid.append(cap["resid_mid"][i])
            depth.append(f"resid_post.{i}")
            resid.append(cap["resid_post"][i])
        final_top = int(logits[-1].argmax())
        targets = ids[1:] + [final_top]
        with torch.no_grad():
            lp = torch.stack([torch.log_softmax(head(model, r).double(), dim=-1) for r in resid])  # [depth, T, V]
        tensors["lens_target_logprob"] = lp.gather(-1, i64(targets).view(1, T, 1).expand(len(depth), T, 1)).squeeze(-1).float().contiguous()
        tensors["lens_top1"] = lp.argmax(-1).to(torch.int64).contiguous()
        tensors["lens_targets"] = i64(targets)
        meta["lens_depth"] = depth

        # ---- dla
        order = logits[-1].argsort(descending=True)
        cases = [
            {"position": T - 1, "target": final_top, "baseline": None},
            {"position": T // 2, "target": ids[T // 2 + 1], "baseline": None},
            {"position": T - 1, "target": int(order[0]), "baseline": int(order[1])},
        ]
        with torch.no_grad():
            for ci, c in enumerate(cases):
                names, comp, scale = dla(model, cap, c["position"], c["target"], c["baseline"])
                actual = float(logits[c["position"]][c["target"]] - (logits[c["position"]][c["baseline"]] if c["baseline"] is not None else 0.0))
                assert abs(sum(comp) - actual) < 1e-4, (name, ci, sum(comp), actual)
                tensors[f"dla{ci}_logits"] = torch.tensor(comp, dtype=torch.float32)
                c.update({"names": names, "logit": actual, "frozen_norm_scale": scale})
        meta["dla"] = cases

        # ---- attention patterns (swap scaled_dot_product_attention in the reference's namespace only)
        real_f = lm.F
        lm.F = RecordingF(scaled_dot_product_attention=sdpa)
        try:
            PATTERNS.clear()
            swapped = run(model, ids)
            drift = float((swapped - logits).abs().max())
            # No written-out form is bit-identical to torch's kernel (the outputs differ in the
            # last bit), and four layers of O(1) random weights amplify that to ~1e-5 on the
            # logits. The swap is accepted when the logits move by less than 1e-4.
            assert drift < 1e-4, f"{name}: logits moved by {drift} with the written-out attention"
            tensors["attn"] = torch.stack(PATTERNS).float().contiguous()  # [L, H, T, T]
            long_ids = torch.randint(0, cfg.vocab_size, (T_LONG,), generator=g).tolist()
            PATTERNS.clear()
            swapped_long = run(model, long_ids)
            tensors["attn_long_tokens"] = i64(long_ids)
            tensors["attn_long"] = torch.stack(PATTERNS).float().contiguous()
        finally:
            lm.F = real_f
        assert float((run(model, long_ids) - swapped_long).abs().max()) < 1e-4
        meta["attn_drift"] = drift

        # ---- activation patching
        corrupt = list(ids)
        for p in (3, 11, 20):
            corrupt[p] = (corrupt[p] + 1 + int(torch.randint(0, cfg.vocab_size - 1, (1,), generator=g))) % cfg.vocab_size
        c_logits, c_cap = capture(model, corrupt)
        a_tok = final_top
        c_order = c_logits[-1].argsort(descending=True)
        b_tok = int(c_order[0]) if int(c_order[0]) != a_tok else int(c_order[1])
        metric = lambda last: float(last[a_tok] - last[b_tok])
        sites = [f"{s}.{i}" for i in range(n) for s in ("resid_pre", "attn_out", "ffn_out", "resid_post")]
        grid = torch.zeros(len(sites), T, dtype=torch.float32)
        for si, sname in enumerate(sites):
            kind, layer = sname.rsplit(".", 1)
            for p in range(T):
                grid[si, p] = patched_metric(model, corrupt, kind, int(layer), p, cap[kind][int(layer)][p], metric)
        tensors["corrupt_tokens"] = i64(corrupt)
        tensors["patch_metric"] = grid
        meta["patch"] = {"sites": sites, "a": a_tok, "b": b_tok, "clean": metric(logits[-1]), "corrupt": metric(c_logits[-1])}

        save_file(tensors, str(out_dir / f"{name}.safetensors"))
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"[trace] {name}: depth {len(depth)}, dla components {[len(c['names']) for c in cases]}, attn drift {drift:.1e}, "
              f"patch clean {meta['patch']['clean']:.4f} corrupt {meta['patch']['corrupt']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
