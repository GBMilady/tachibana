#!/usr/bin/env python3
"""Reference dumps for the engine probes (src/model/probe.rs), from reference/lain_model.py.

    python3 tools/gen_probe_fixtures.py <models root>

For some tiny fixture models (tests/fixtures/tiny) and the first real model under
<models root>/models, in FP32, this records with torch hooks what each probe site should
see (residual stream before / between / after every block, attention and FFN outputs,
hidden activations, attention patterns, router logits and selection) and the logits after
one steering edit of each kind. It also records the logits with one quantization component
switched on at a time, by setting the matching attributes on the reference modules.

Engine pass 2 adds: the per-head attention output before `wo`; `Scale`, `Set` and `Replace`
edits at several sites; a zeroed head; the same edits with full QAT on (the hooks sit where
the engine's sites sit relative to the activation rounding: a `w2` / `wo` pre-hook sees its
input before the BF8 fake-quant inside `QatLoraLinear.forward`); and finer plans: the two
attention halves separately, and one component in one layer only. It also dumps what the
down projection is given (the hidden activation after `expert_gain`), a `Set` edit there, the
block-sparse top-K mask and the dense per-expert gate weights.

Attention patterns need the attention weights, which F.scaled_dot_product_attention does not
return, so this script replaces it with the same computation written out. Everything is
written to tests/fixtures/probe/. The models root is taken from the command line only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # importing the reference must not leave a __pycache__ beside it

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

CRATE = Path(__file__).resolve().parent.parent
TINY = (
    "tiny-qknorm-embfactor-sf",   # dense: anchor, scale-free gain, BF8, emb_proj, gained QK-Norm, 4Q/2KV
    "tiny-p2-siliconmax",         # MoE: shared expert, logit bias, Q4 router, BF8
    "tiny-smoke-moe",             # SwiGLU MoE, probability-space router bias
    "tiny-l3",                    # block-sparse top-K
    "tiny-untied-parallel-t3qk",  # parallel attn+ffn (no resid_mid), untied wcls, ternary Q/K
    "tiny-smoke",                 # dense SwiGLU
)
PATTERNS: list[torch.Tensor] = []


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
    """scaled_dot_product_attention written out, recording the weights."""
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
    t, s = att.shape[-2:]
    mask = torch.ones(t, s, dtype=torch.bool).tril() if is_causal else attn_mask
    if mask is not None:
        att = att.masked_fill(~mask, float("-inf"))
    att = torch.softmax(att, dim=-1)
    PATTERNS.append(att[0].detach().clone())
    return att @ v


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(model, x):
    PATTERNS.clear()
    with torch.no_grad():
        return model(x)[0].float()


def route(lm, moe, flat):
    """The reference routing rule: (raw logits, top indices, gate weights)."""
    rw = lm.fake_quant_q4_0_ste(moe.router_w, group_size=moe.qat_group_size) if (moe.router_qat_q4 and moe.qat_q4) else moe.router_w
    raw = F.linear(flat.float(), rw.float())
    if moe.router_logit_bias:
        sel = raw + moe.router_b.float() if moe.router_b is not None else raw
        _, top = torch.topk(sel, k=moe.top_k, dim=-1)
        w = F.softmax(raw.gather(-1, top), dim=-1)
    else:
        probs = F.softmax(raw, dim=-1)
        sel = probs + moe.router_b.float() if moe.router_b is not None else probs
        _, top = torch.topk(sel, k=moe.top_k, dim=-1)
        w = probs.gather(-1, top)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return raw, top, w


def expert_hidden(lm, expert, flat):
    if isinstance(expert, lm.ReLU2FFN):
        a = F.relu(F.linear(flat, expert.w1.weight))
        return a * a
    return F.silu(F.linear(flat, expert.w1.weight)) * F.linear(flat, expert.w3.weight)


def capture(lm, model, x):
    """One clean FP32 forward with a hook on every probe site."""
    cfg = model.cfg
    got: dict[str, list] = {k: [] for k in ("resid_pre", "resid_post", "attn_out", "ffn_out", "resid_mid", "ffn_hidden", "anchor_hidden", "expert_hidden", "router_logits", "router_top", "router_wts", "head_out", "ffn_gained", "expert_gained", "expert_gates", "sparse_mask")}
    final = {}
    hooks = []
    for blk in model.layers:
        hooks.append(blk.register_forward_pre_hook(lambda m, a: got["resid_pre"].append(a[0][0].detach().clone())))
        hooks.append(blk.register_forward_hook(lambda m, a, out: got["resid_post"].append(out[0][0].detach().clone())))
        hooks.append(blk.attn.register_forward_hook(lambda m, a, out: got["attn_out"].append(out[0][0].detach().clone())))
        # wo's input is the concatenation of the per-head outputs: [T, heads * head_dim]
        hooks.append(blk.attn.wo.register_forward_pre_hook(lambda m, a: got["head_out"].append(a[0][0].detach().clone())))
        if blk.ffn_norm is not None:
            hooks.append(blk.ffn_norm.register_forward_pre_hook(lambda m, a: got["resid_mid"].append(a[0][0].detach().clone())))
        if blk.is_moe:
            moe = blk.moe

            def moe_pre(m, a):
                flat = a[0].reshape(-1, a[0].shape[-1])
                raw, top, w = route(lm, m, flat)
                got["router_logits"].append(raw.detach().clone())
                got["router_top"].append(top.detach().clone())
                got["router_wts"].append(w.detach().clone())
                got["expert_hidden"].append(torch.stack([expert_hidden(lm, e, flat) for e in m.experts], dim=1).detach().clone())
                # what each expert's w2 would be given: the hidden activation times its gain
                gains = [getattr(e, "expert_gain", None) for e in m.experts]
                got["expert_gained"].append(torch.stack([expert_hidden(lm, e, flat) * (g if g is not None else 1.0) for e, g in zip(m.experts, gains)], dim=1).detach().clone())
                # the reference's dense gate vector (RdramMoE.forward, fused dispatch)
                got["expert_gates"].append(torch.zeros(flat.shape[0], m.n_experts).scatter_add_(1, top, w.float()).detach().clone())

            hooks.append(moe.register_forward_pre_hook(moe_pre))
            hooks.append(moe.register_forward_hook(lambda m, a, out: got["ffn_out"].append(out[0].detach().clone())))
            if moe.shared is not None:
                hooks.append(moe.shared.w2.register_forward_pre_hook(lambda m, a: got["ffn_hidden"].append(a[0].reshape(-1, a[0].shape[-1]).detach().clone())))
                # the shared expert has no expert_gain: w2's input is the hidden activation
                hooks.append(moe.shared.w2.register_forward_pre_hook(lambda m, a: got["ffn_gained"].append(a[0].reshape(-1, a[0].shape[-1]).detach().clone())))
        else:
            ffn = blk.ffn
            hooks.append(ffn.register_forward_hook(lambda m, a, out: got["ffn_out"].append(out[0].detach().clone())))
            gain = getattr(ffn, "expert_gain", None)

            def w2_pre(m, a, gain=gain):
                h = a[0][0].detach().clone()
                # the site sits before expert_gain; w2's input is after it
                got["ffn_hidden"].append(h / gain.detach() if gain is not None else h)
                got["ffn_gained"].append(h)

            hooks.append(ffn.w2.register_forward_pre_hook(w2_pre))
            if getattr(ffn, "sparse_block_size", 0) > 0:

                def ffn_pre(m, a):
                    # ReLU2FFN.forward's block cap, written out: 1 for a kept block
                    act = F.relu(F.linear(a[0][0], m.w1.weight))
                    act = act * act
                    n_blk = m.hidden_dim // m.sparse_block_size
                    bnorm = torch.sqrt(act.view(-1, n_blk, m.sparse_block_size).float().pow(2).sum(dim=-1) + 1e-12)
                    mask = torch.ones_like(bnorm)
                    if 0 < m.sparse_max_active < n_blk:
                        _, top_i = torch.topk(bnorm, k=m.sparse_max_active, dim=-1, largest=True, sorted=False)
                        mask = torch.zeros_like(bnorm).scatter_(-1, top_i, 1.0)
                    got["sparse_mask"].append(mask.detach().clone())

                hooks.append(ffn.register_forward_pre_hook(ffn_pre))
            if getattr(ffn, "anchor_w2", None) is not None:
                hooks.append(ffn.anchor_w2.register_forward_pre_hook(lambda m, a: got["anchor_hidden"].append(a[0][0].detach().clone())))
    hooks.append(model.final_norm.register_forward_hook(lambda m, a, out: final.__setitem__("h", out[0].detach().clone())))
    logits = run(model, x)
    for h in hooks:
        h.remove()
    out = {k: torch.stack(v).float().contiguous() for k, v in got.items() if v and k != "router_top"}
    if got["router_top"]:
        out["router_top"] = torch.stack(got["router_top"]).to(torch.int64).contiguous()
    if "sparse_mask" in out:
        # the written-out mask is the one the forward applied: a dropped block reaches w2 as zeros
        bs = out["ffn_gained"].shape[-1] // out["sparse_mask"].shape[-1]
        blocks = out["ffn_gained"].view(*out["sparse_mask"].shape, bs)
        assert bool((blocks[out["sparse_mask"] == 0] == 0).all()), "sparse mask does not match the forward"
    out["final_norm"] = final["h"].float().contiguous()
    out["embed"] = out["resid_pre"][0].clone()
    # [layers][heads, T, T] in call order
    out["attn_pattern"] = torch.stack(PATTERNS).float().contiguous()
    return logits, out


def lins(lm, model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, lm.QatLoraLinear)]


def plan_logits(lm, model, x, component: str, act_flags: dict[str, bool]) -> torch.Tensor:
    """FP32 with one quantization component on, by setting the reference's own switches."""
    model.set_qat(q4=False, kv_int8=False)
    for n, m in lins(lm, model):
        m.act_bf8_qat = False
    pick = {
        "attn": lambda n: ".attn.w" in n,
        "ffn": lambda n: re.search(r"\.ffn\.w[123]$", n) or re.search(r"\.moe\.experts\.\d+\.w[123]$", n),
        "anchor_shared": lambda n: re.search(r"\.ffn\.anchor_w[12]$", n) or re.search(r"\.moe\.shared\.w[123]$", n),
        "emb": lambda n: n in ("emb_proj", "wcls"),
    }
    if component == "emb":
        model.cfg.qat_q4 = True  # tok_emb (and the factorized head) follow the config switch
    if component in pick:
        for n, m in lins(lm, model):
            if pick[component](n):
                m.qat_q4 = True
    elif component == "router":
        for m in model.modules():
            if isinstance(m, lm.RdramMoE):
                m.qat_q4 = True
    elif component == "act_bf8":
        for n, m in lins(lm, model):
            if act_flags[n]:
                m.qat_q4, m.qat_bits, m.act_bf8_qat = True, 0, True
    elif component == "kv_int8":
        for m in model.modules():
            if isinstance(m, lm.LainAttention):
                m.qat_kv_int8 = True
    logits = run(model, x)
    model.set_qat(q4=False, kv_int8=False)  # also restores qat_bits by role
    for n, m in lins(lm, model):
        m.act_bf8_qat = act_flags[n]
    return logits


def dump(lm, model, ids: list[int], logit_pos: list[int], out_path: Path, seed: int) -> None:
    cfg = model.cfg
    model.eval()
    model.set_qat(q4=True, kv_int8=True)  # canonical qat_bits per role
    act_flags = {n: bool(m.act_bf8_qat) for n, m in lins(lm, model)}
    model.set_qat(q4=False, kv_int8=False)
    x = torch.tensor([ids], dtype=torch.long)
    t, nl, d = len(ids), cfg.n_layers, cfg.dim
    g = torch.Generator().manual_seed(seed)
    i64 = lambda v: torch.tensor(v, dtype=torch.int64)

    logits, cap = capture(lm, model, x)
    tensors: dict[str, torch.Tensor] = {"tokens": i64(ids), "logit_pos": i64(logit_pos), "logits": logits[logit_pos].contiguous(), **cap}

    # 1. steering vector added to the residual stream after a block, everywhere and at one position
    la, p0 = nl // 2, t // 3
    vec = torch.randn(d, generator=g) * 0.5
    h = model.layers[la].register_forward_hook(lambda m, a, out: (out[0] + vec, out[1]))
    tensors["logits_edit_resid"] = run(model, x)[logit_pos].contiguous()
    h.remove()

    def at(m, a, out):
        y = out[0].clone()
        y[:, p0] += vec
        return (y, out[1])

    h = model.layers[la].register_forward_hook(at)
    tensors["logits_edit_resid_at"] = run(model, x)[logit_pos].contiguous()
    h.remove()
    tensors["edit_resid"] = i64([la, p0])
    tensors["edit_resid_vec"] = vec

    def zero_col(u):
        def pre(m, a):
            y = a[0].clone()
            y[..., u] = 0.0
            return (y,)
        return pre

    # 2. one FFN hidden unit zeroed (the main FFN, or a MoE layer's shared expert)
    lz = min(1, nl - 1)
    if "ffn_hidden" in cap:
        u = int(cap["ffn_hidden"][lz].abs().mean(dim=0).argmax())
        blk = model.layers[lz]
        w2 = blk.moe.shared.w2 if blk.is_moe else blk.ffn.w2
        h = w2.register_forward_pre_hook(zero_col(u))
        tensors["logits_edit_zero"] = run(model, x)[logit_pos].contiguous()
        h.remove()
        tensors["edit_zero"] = i64([lz, u])
    if "anchor_hidden" in cap:
        u = int(cap["anchor_hidden"][lz].abs().mean(dim=0).argmax())
        h = model.layers[lz].ffn.anchor_w2.register_forward_pre_hook(zero_col(u))
        tensors["logits_edit_anchor_zero"] = run(model, x)[logit_pos].contiguous()
        h.remove()
        tensors["edit_anchor_zero"] = i64([lz, u])

    if cfg.is_moe:
        moe = model.layers[lz].moe
        # 3. one unit of a routed expert zeroed. Under 32 tokens the reference dispatches
        #    per expert through the module, so a hook on its w2 sees every token routed to it.
        t2 = min(t, 24)
        e0 = int(torch.bincount(cap["router_top"][lz][:t2].reshape(-1), minlength=cfg.n_experts).argmax())
        u = int(cap["expert_hidden"][lz][:t2, e0].abs().mean(dim=0).argmax())
        h = moe.experts[e0].w2.register_forward_pre_hook(zero_col(u))
        short = run(model, x[:, :t2])
        h.remove()
        tensors["logits_edit_expert_zero"] = (short[[p for p in logit_pos if p < t2]] if t2 == t else short).contiguous()
        tensors["edit_expert_zero"] = i64([lz, e0, u, t2])

        def set_expert(m, a):
            y = a[0].clone()
            y[..., u] = 0.8
            return (y,)

        # the same unit set to a value where w2 reads it (after expert_gain)
        h = moe.experts[e0].w2.register_forward_pre_hook(set_expert)
        short = run(model, x[:, :t2])
        h.remove()
        tensors["logits_edit_expert_set_gained"] = (short[[p for p in logit_pos if p < t2]] if t2 == t else short).contiguous()
        if moe.router_b is not None:
            # 4. forced / banned experts: a huge bias decides the selection, the gate weights
            #    still come from the un-biased scores of the chosen set
            forced = [0, cfg.n_experts - 1]
            saved_b, saved_k = moe.router_b.data.clone(), moe.top_k
            moe.router_b.data[forced] += 1e9
            moe.top_k = len(forced)
            tensors["logits_edit_force"] = run(model, x)[logit_pos].contiguous()
            moe.router_b.data.copy_(saved_b)
            moe.top_k = saved_k
            banned = [int(torch.bincount(cap["router_top"][lz].reshape(-1), minlength=cfg.n_experts).argmax())]
            moe.router_b.data[banned] -= 1e9
            tensors["logits_edit_ban"] = run(model, x)[logit_pos].contiguous()
            moe.router_b.data.copy_(saved_b)
            tensors["edit_force"] = i64([lz] + forced)
            tensors["edit_ban"] = i64([lz] + banned)

    # ---- engine pass 2 -------------------------------------------------------------------
    hd, nh = cfg.dim // cfg.n_heads, cfg.n_heads
    j, fct, val = d // 3, -1.75, 0.8
    hsel = nh - 1
    vec2 = torch.randn(d, generator=g) * 0.7
    blk_a, blk_z = model.layers[la], model.layers[lz]
    has_hidden = "ffn_hidden" in cap
    ffn_z = (blk_z.moe.shared if blk_z.is_moe else blk_z.ffn) if has_hidden else None
    w2 = ffn_z.w2 if has_hidden else None
    gain = getattr(ffn_z, "expert_gain", None) if has_hidden else None
    uh = int(cap["ffn_hidden"][lz].abs().mean(dim=0).argmax()) if has_hidden else 0

    def scale_resid(m, a, out):
        y = out[0].clone()
        y[..., j] *= fct
        return (y, out[1])

    def set_attn(m, a, out):
        y = out[0].clone()
        y[..., j] = val
        return (y, out[1])

    def scale_hidden(m, a):
        y = a[0].clone()
        y[..., uh] *= fct
        return (y,)

    def set_hidden(m, a):
        # the engine's site sits before expert_gain, w2's input after it
        y = a[0].clone()
        y[..., uh] = val * (float(gain[uh]) if gain is not None else 1.0)
        return (y,)

    def set_gained(m, a):
        # ExtSite::FfnGained is w2's input itself
        y = a[0].clone()
        y[..., uh] = val
        return (y,)

    def replace_pre(m, a):
        xx = a[0].clone()
        xx[:, p0] = vec2
        return (xx,) + tuple(a[1:])

    def head_zero(m, a):
        y = a[0].clone()
        y[..., hsel * hd:(hsel + 1) * hd] = 0.0
        return (y,)

    def set_final(m, a, out):
        y = out.clone()
        y[..., j] = val
        return y

    def with_hook(reg, fn, qat=False):
        h = reg(fn)
        model.set_qat(q4=qat, kv_int8=qat)
        y = run(model, x)[logit_pos].contiguous()
        model.set_qat(q4=False, kv_int8=False)
        h.remove()
        return y

    edits2 = [
        ("scale_resid", blk_a.register_forward_hook, scale_resid),
        ("set_attn", blk_a.attn.register_forward_hook, set_attn),
        ("replace_pre", blk_a.register_forward_pre_hook, replace_pre),
        ("head_zero", blk_a.attn.wo.register_forward_pre_hook, head_zero),
        ("set_final", model.final_norm.register_forward_hook, set_final),
    ]
    if has_hidden:
        edits2 += [("scale_hidden", w2.register_forward_pre_hook, scale_hidden), ("set_hidden", w2.register_forward_pre_hook, set_hidden), ("zero_hidden", w2.register_forward_pre_hook, zero_col(uh)), ("set_gained", w2.register_forward_pre_hook, set_gained)]
    add_resid = lambda m, a, out: (out[0] + vec, out[1])
    for name, reg, fn in edits2:
        if name != "zero_hidden":
            tensors[f"logits_edit2_{name}"] = with_hook(reg, fn)
        # the same edit under full QAT
        tensors[f"logits_qat_edit_{name}"] = with_hook(reg, fn, qat=True)
    tensors["logits_qat_edit_resid"] = with_hook(blk_a.register_forward_hook, add_resid, qat=True)
    model.set_qat(q4=True, kv_int8=True)
    tensors["logits_qat"] = run(model, x)[logit_pos].contiguous()
    model.set_qat(q4=False, kv_int8=False)
    tensors["edit2"] = i64([la, lz, j, p0, hsel, uh])
    tensors["edit2_vals"] = torch.tensor([fct, val], dtype=torch.float32)
    tensors["edit2_vec"] = vec2

    # finer plans: each attention half alone, and one component in one layer only
    def fine_plan(lin_pred=None, kv_layers=()):
        model.set_qat(q4=False, kv_int8=False)
        for n, m in lins(lm, model):
            m.act_bf8_qat = False
            if lin_pred is not None and lin_pred(n):
                m.qat_q4 = True
        for li in kv_layers:
            model.layers[li].attn.qat_kv_int8 = True
        y = run(model, x)[logit_pos].contiguous()
        model.set_qat(q4=False, kv_int8=False)
        for n, m in lins(lm, model):
            m.act_bf8_qat = act_flags[n]
        return y

    tensors["logits_plan_attn_qk"] = fine_plan(lambda n: re.search(r"\.attn\.w[qk]$", n))
    tensors["logits_plan_attn_vo"] = fine_plan(lambda n: re.search(r"\.attn\.w[vo]$", n))
    tensors["logits_grid_attn_layer"] = fine_plan(lambda n: re.search(rf"^layers\.{la}\.attn\.w[qkvo]$", n))
    tensors["logits_grid_ffn_layer"] = fine_plan(lambda n: re.search(rf"^layers\.{lz}\.ffn\.w[123]$", n) or re.search(rf"^layers\.{lz}\.moe\.experts\.\d+\.w[123]$", n))
    tensors["logits_grid_kv_layer"] = fine_plan(None, kv_layers=(la,))

    # one quantization component at a time
    for comp in ("emb", "attn", "ffn", "anchor_shared", "router", "act_bf8", "kv_int8"):
        tensors[f"logits_plan_{comp}"] = plan_logits(lm, model, x, comp, act_flags)[logit_pos].contiguous()
    check = run(model, x)
    assert torch.equal(check, logits), "model state was not restored"

    save_file({k: v.detach().contiguous().clone() for k, v in tensors.items()}, str(out_path))
    print(f"[probe] {out_path.name}: T={t} sites={sorted(cap)} edits={sorted(k for k in tensors if k.startswith('logits_edit'))}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="models root (reference/lain_model.py, models/<id>/)")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    lm = load_module(root / "reference" / "lain_model.py", "lain_model")
    lm.F.scaled_dot_product_attention = sdpa
    torch.set_num_threads(1)
    out = CRATE / "tests" / "fixtures" / "probe"
    out.mkdir(parents=True, exist_ok=True)

    def load(mdir: Path):
        cfg = lm.LainModelConfig(**json.loads((mdir / "config.json").read_text())["model_config"])
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
        return model

    for i, name in enumerate(TINY):
        mdir = CRATE / "tests" / "fixtures" / "tiny" / name
        model = load(mdir)
        g = torch.Generator().manual_seed(4000 + i)
        ids = torch.randint(0, model.cfg.vocab_size, (40,), generator=g).tolist()
        dump(lm, model, ids, list(range(len(ids))), out / f"tiny__{name}.safetensors", 5000 + i)

    real = sorted(p for p in (root / "models").iterdir() if (p / "model.safetensors").is_file() and (p / "golden_check.json").is_file())
    if real:
        mdir = real[0]
        ids = json.loads((mdir / "golden_check.json").read_text())["fp32"]["prompt_ids"]
        dump(lm, load(mdir), ids, sorted({0, len(ids) // 2, len(ids) - 1}), out / f"real__{mdir.name}.safetensors", 6000)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
