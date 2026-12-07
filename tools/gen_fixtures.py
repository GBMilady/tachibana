#!/usr/bin/env python3
"""Generate supplementary parity fixtures for lain-eval-tui from reference/lain_model.py.

golden_check.json only carries a 13-token prompt (top-8 logits), which never
reaches the 128-token sliding window and only exercises the branches the shipped
models use. This script adds, under tests/fixtures/:

  real/<id>.safetensors   full-vocab logits at selected positions of a >128-token
                          prompt for every model in <root>/models (fp32, qat, MoE k),
                          sequence CE, ReLU^2 active fraction, MoE expert counts.
  real_long/<id>.safetensors
                          FP32 logits at positions up to 4096 tokens, far past seq_len.
  real/<id>.qat_weights.json
                          SHA-256 of every fake-quantized weight tensor (bit-exact check).
  tiny/<name>/            random-init tiny models covering every other branch
                          (SwiGLU, gained QK-Norm, pareto4, emb_proj, wcls, block-sparse,
                          all three router paths, ternary_qk, parallel attn/ffn, ...),
                          with full logits at every position.
  quant_ops.safetensors   every fake_quant_* function applied to random tensors (bit-exact check).

torch runs single-threaded here: its column reductions change summation order with the
thread count, which moves ternary scales by an ulp.

It never writes outside tests/fixtures/. Re-run it after exporting new models:
    python3 tools/gen_fixtures.py [--root ~/LainModels]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

CRATE = Path(__file__).resolve().parent.parent

LONG_TEXT = (
    "Present day, present time. The girl sat in front of the machine long after the house had gone quiet, "
    "watching the cursor blink in the dark. Everyone at school had been talking about the message, the one "
    "that arrived a week after the funeral, and nobody could explain how a dead girl was still sending mail. "
    "She typed slowly at first. The network answered faster than she expected, as if something on the other "
    "side had been waiting for her. People say the Wired is only a medium for communication, a tool that "
    "carries voices from one terminal to another, but that is not how it felt that night. It felt like a "
    "place. The hum of the power lines outside her window rose and fell with the traffic of the packets, "
    "and in the reflection on the glass she could see a second version of herself, calmer, already logged "
    "in. In computer architecture, a cache is a small amount of fast memory that holds recently used data "
    "so the processor does not have to wait for the slower main store. Memory works the same way for "
    "people: what is not remembered never happened, and what is remembered by everyone becomes true. "
    "<|sys|>You are Lain Iwakura speaking directly through your NAVI terminal.<|end|>\n"
    "<|user|>are you still awake? it's 3am.<|end|>\n<|lain|>i am always here. no matter where you are, "
    "everyone is always connected.<|end|>\n"
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def expert_counts(lm, model, ids: torch.Tensor) -> torch.Tensor:
    """Per-layer routed-expert selection counts, using the reference routing rule."""
    out: list[torch.Tensor] = []

    def pre(mod, inp):
        x = inp[0]
        flat = x.reshape(-1, x.shape[-1])
        rw = (
            lm.fake_quant_q4_0_ste(mod.router_w, group_size=mod.qat_group_size)
            if (mod.router_qat_q4 and mod.qat_q4)
            else mod.router_w
        )
        raw = F.linear(flat.float(), rw.float())
        if mod.router_logit_bias:
            sel = raw + mod.router_b.float() if mod.router_b is not None else raw
        elif mod.router_b is not None:
            sel = F.softmax(raw, dim=-1) + mod.router_b.float()
        else:
            sel = F.softmax(raw, dim=-1)
        _, top = torch.topk(sel, k=mod.top_k, dim=-1)
        out.append(torch.bincount(top.reshape(-1), minlength=mod.n_experts))

    hooks = [blk.moe.register_forward_pre_hook(pre) for blk in model.layers if blk.moe is not None]
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    return torch.stack(out).to(torch.int64)


def forward(model, ids: torch.Tensor, *, qat: bool, k: int | None = None) -> torch.Tensor:
    model.set_qat(q4=qat, kv_int8=qat)
    if k is not None:
        model.set_moe_topk(k)
    with torch.no_grad():
        return model(ids)[0].float()


def seq_ce(logits: torch.Tensor, ids: torch.Tensor) -> float:
    return float(F.cross_entropy(logits[:-1].double(), ids[0, 1:], reduction="mean").item())


def variants(cfg) -> list[tuple[str, bool, int | None]]:
    v: list[tuple[str, bool, int | None]] = [("fp32", False, None), ("qat", True, None)]
    if cfg.is_moe:
        native = cfg.n_experts_active
        for k in sorted({1, 2, 4, native}):
            if 1 <= k <= cfg.n_experts and k != native:
                v.append((f"fp32_k{k}", False, k))
                v.append((f"qat_k{k}", True, k))
    return v


def qat_weight_hashes(lm, model) -> dict[str, str]:
    """SHA-256 of each weight exactly as the QAT forward uses it (state_dict key -> hex)."""
    cfg = model.cfg
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        out["tok_emb.weight"] = (
            lm.fake_quant_weight_ste(model.tok_emb.weight, cfg.qat_bits_attn, cfg.qat_group_size, cfg.q2_alphabet)
            if cfg.qat_bits_attn > 0 else model.tok_emb.weight
        )
        for name, mod in model.named_modules():
            if isinstance(mod, lm.QatLoraLinear):
                out[name + ".weight"] = (
                    lm.fake_quant_weight_ste(mod.weight, mod.qat_bits, mod.qat_group_size, mod.q2_alphabet,
                                             ternary_mode=mod.ternary_mode, head_dim=mod.head_dim)
                    if mod.qat_bits > 0 else mod.weight
                )
            elif isinstance(mod, lm.RdramMoE):
                out[name + ".router_w"] = (
                    lm.fake_quant_q4_0_ste(mod.router_w, group_size=mod.qat_group_size) if mod.router_qat_q4 else mod.router_w
                )
    return {k: hashlib.sha256(v.detach().float().contiguous().numpy().tobytes()).hexdigest() for k, v in out.items()}


def gen_quant_ops(path: Path, lm) -> None:
    g = torch.Generator().manual_seed(77)

    def rnd(*shape, std=0.02):
        return torch.randn(*shape, generator=g) * std

    t: dict[str, torch.Tensor] = {}
    w = rnd(24, 320)
    w[3, 64:128] = 0.0          # all-zero group: Q4 scale 0, ternary scale clamps to 1e-6
    w[5] = rnd(320, std=3e-7)   # absmean below the 1e-6 clamp
    t["w_a"] = w
    for gsz in (32, 64):
        t[f"w_a.q4_g{gsz}"] = lm.fake_quant_q4_0_ste(w, group_size=gsz)
        t[f"w_a.p4_g{gsz}"] = lm.fake_quant_q2_pareto4_ste(w, group_size=gsz)
        t[f"w_a.t3_g{gsz}"] = lm.fake_quant_q2_ternary_ste(w, group_size=gsz)
    t["w_a.t3_row"] = lm.fake_quant_ternary_row_ste(w)
    t["w_a.t3_col"] = lm.fake_quant_ternary_col_ste(w)
    for name, shape in (("w_up", (1280, 320)), ("w_down", (320, 1280)), ("w_odd", (320, 102)), ("w_small", (7, 5))):
        x = rnd(*shape)
        t[name] = x
        t[f"{name}.t3_row"] = lm.fake_quant_ternary_row_ste(x)
        t[f"{name}.t3_col"] = lm.fake_quant_ternary_col_ste(x)
    wh = rnd(128, 320)
    t["w_head"] = wh
    t["w_head.t3_head64"] = lm.fake_quant_ternary_head_ste(wh, head_dim=64)
    for name, shape, std in (("act_a", (5, 320), 1.0), ("act_b", (3, 1280), 4.0), ("act_c", (2, 100), 1.0)):
        x = rnd(*shape, std=std)
        if name == "act_a":
            x[1, 32:64] = 0.0
        t[name] = x
        t[f"{name}.bf8"] = lm.fake_quant_act_g32_ste(x)
    kv = rnd(9, 64, std=1.0)
    kv[4] = 0.0
    t["kv"] = kv
    t["kv.int8"] = lm.fake_quant_kv_int8_ste(kv)
    save_file({k: v.detach().float().contiguous().clone() for k, v in t.items()}, str(path))
    print(f"[quant] {path.name}: {len(t)} tensors", flush=True)


def gen_real(root: Path, out_dir: Path, lm, tok) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_list = tok.encode(LONG_TEXT, bos=True)
    for mdir in sorted((root / "models").iterdir()):
        cfg_path, st_path = mdir / "config.json", mdir / "model.safetensors"
        if not (cfg_path.is_file() and st_path.is_file()):
            continue
        cfg = lm.LainModelConfig(**json.loads(cfg_path.read_text())["model_config"])
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(st_path)), strict=True)
        model.eval()
        ids = ids_list[: min(len(ids_list), cfg.seq_len)]
        t = len(ids)
        x = torch.tensor([ids], dtype=torch.long)
        pos = sorted({p for p in (0, 1, 12, 31, 32, 63, 126, 127, 128, 129, 130, 160, 200, t - 2, t - 1) if 0 <= p < t})
        tensors: dict[str, torch.Tensor] = {
            "tokens": torch.tensor(ids, dtype=torch.int64),
            "positions": torch.tensor(pos, dtype=torch.int64),
        }
        native = cfg.n_experts_active
        for name, qat, k in variants(cfg):
            logits = forward(model, x, qat=qat, k=k if k is not None else (native if cfg.is_moe else None))
            tensors[f"logits_{name}"] = logits[pos].contiguous()
            tensors[f"ce_{name}"] = torch.tensor([seq_ce(logits, x)], dtype=torch.float64)
            if cfg.is_moe:
                tensors[f"expert_counts_{name}"] = expert_counts(lm, model, x)
            else:
                fr = [float(blk.ffn.last_active_frac) for blk in model.layers if hasattr(blk.ffn, "last_active_frac")]
                if fr:
                    tensors[f"active_frac_{name}"] = torch.tensor(fr, dtype=torch.float64)
        model.set_qat(q4=True, kv_int8=True)
        (out_dir / f"{mdir.name}.qat_weights.json").write_text(json.dumps(qat_weight_hashes(lm, model), indent=1))
        model.set_qat(q4=cfg.qat_q4, kv_int8=cfg.qat_kv_int8)
        save_file(tensors, str(out_dir / f"{mdir.name}.safetensors"))
        print(f"[real] {mdir.name}: T={t} positions={len(pos)} variants={[v[0] for v in variants(cfg)]} "
              f"ce_fp32={float(tensors['ce_fp32'][0]):.4f} ce_qat={float(tensors['ce_qat'][0]):.4f}", flush=True)


def gen_real_long(root: Path, out_dir: Path, lm, tok, length: int) -> None:
    """FP32 logits far past the trained seq_len: the reference extends RoPE and the
    sliding mask to any length, and lain-eval-tui allows a context cap above seq_len."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = tok.encode(LONG_TEXT, bos=True)
    ids_list = list(base)
    while len(ids_list) < length:
        ids_list.extend(base[1:])
    ids_list = ids_list[:length]
    for mdir in sorted((root / "models").iterdir()):
        cfg_path, st_path = mdir / "config.json", mdir / "model.safetensors"
        if not (cfg_path.is_file() and st_path.is_file()):
            continue
        cfg = lm.LainModelConfig(**json.loads(cfg_path.read_text())["model_config"])
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(st_path)), strict=True)
        model.eval()
        x = torch.tensor([ids_list], dtype=torch.long)
        t = length
        s_len = cfg.seq_len
        pos = sorted({p for p in (s_len - 1, s_len, s_len + 1, 2 * s_len - 1, 2 * s_len, t // 2, (3 * t) // 4, t - 2, t - 1) if 0 <= p < t})
        logits = forward(model, x, qat=False, k=cfg.n_experts_active if cfg.is_moe else None)
        save_file({
            "tokens": torch.tensor(ids_list, dtype=torch.int64),
            "positions": torch.tensor(pos, dtype=torch.int64),
            "logits_fp32": logits[pos].contiguous(),
            "ce_fp32": torch.tensor([seq_ce(logits, x)], dtype=torch.float64),
        }, str(out_dir / f"{mdir.name}.safetensors"))
        model.set_qat(q4=cfg.qat_q4, kv_int8=cfg.qat_kv_int8)
        print(f"[long] {mdir.name}: T={t} (seq_len {s_len}) positions={pos}", flush=True)


def tiny_configs(lm) -> dict[str, object]:
    C = lm.LainModelConfig
    P = lm.PROFILES
    base = dict(vocab_size=512, seq_len=128)
    return {
        # stock smoke profiles: SwiGLU Q4-g32, SwiGLU MoE (prob-space router bias), ReLU^2 Q4-g64,
        # pareto4 MoE, pareto4 block-sparse top-K
        "tiny-smoke": P["tiny-smoke"],
        "tiny-smoke-moe": P["tiny-smoke-moe"],
        "tiny-l1": P["tiny-l1"],
        "tiny-l2": P["tiny-l2"],
        "tiny-l3": P["tiny-l3"],
        # gained per-head QK-Norm, 4Q/2KV GQA, factorized embedding, scale-free ternary + BF8 + anchor, U-Net, x0
        "tiny-qknorm-embfactor-sf": C(
            name="tiny-qknorm-embfactor-sf", arch_type="gqa", dim=128, hidden_dim=256, shared_hidden_dim=64,
            n_layers=5, n_heads=4, n_kv_heads=2, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
            qat_group_size=64, q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
            kv_sliding_window=32, kv_global_period=3, partial_rope_frac=0.5, value_residual=True,
            qk_norm=True, unet_skips=True, x0_residual=True, emb_factor_dim=64, **base),
        # untied classifier, parallel attn+ffn, per-head ternary Q/K, scalar QK-Norm, full RoPE
        "tiny-untied-parallel-t3qk": C(
            name="tiny-untied-parallel-t3qk", arch_type="gqa", dim=64, hidden_dim=192,
            n_layers=4, n_heads=2, n_kv_heads=1, tied_emb=False, ffn_type="relu2", qat_bits_attn=4,
            qat_bits_ffn=2, qat_group_size=64, q2_alphabet="ternary3", ternary_qk=True,
            kv_sliding_window=32, kv_global_period=2, partial_rope_frac=1.0, value_residual=True,
            parallel_attn_ffn=True, qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, **base),
        # MoE: logit-space bias + Q4 router + scale-free ternary experts + BF8, no shared expert
        "tiny-moe-logitbias-sf-bf8": C(
            name="tiny-moe-logitbias-sf-bf8", arch_type="rdram-moe", dim=64, hidden_dim=0,
            n_layers=4, n_heads=2, n_kv_heads=1, n_experts=6, n_experts_active=3, moe_hidden_dim=64,
            shared_hidden_dim=0, router_bias=True, router_logit_bias=True, router_qat_q4=True,
            ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64, q2_alphabet="ternary3",
            ternary_scalefree=True, act_bf8_qat=True, kv_sliding_window=32, kv_global_period=4,
            partial_rope_frac=0.5, value_residual=True, qk_norm=True, qk_norm_scalar=True,
            unet_skips=True, x0_residual=True, **base),
        # the Phase 2 "SiliconMax" stack in miniature: MoE with a Q4 shared expert under BF8,
        # scale-free ternary experts, logit-space bias and a Q4 router
        "tiny-p2-siliconmax": C(
            name="tiny-p2-siliconmax", arch_type="rdram-moe", dim=64, hidden_dim=0,
            n_layers=4, n_heads=2, n_kv_heads=1, n_experts=6, n_experts_active=2, moe_hidden_dim=64,
            shared_hidden_dim=64, router_bias=True, router_logit_bias=True, router_qat_q4=True,
            ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64, q2_alphabet="ternary3",
            ternary_scalefree=True, act_bf8_qat=True, kv_sliding_window=32, kv_global_period=4,
            partial_rope_frac=0.5, value_residual=True, qk_norm=True, qk_norm_scalar=True,
            unet_skips=True, x0_residual=True, **base),
        # MoE with no router bias at all (plain top-k of softmax), Q4 shared + ternary-g64 experts
        "tiny-moe-nobias": C(
            name="tiny-moe-nobias", arch_type="rdram-moe", dim=64, hidden_dim=0,
            n_layers=3, n_heads=2, n_kv_heads=1, n_experts=5, n_experts_active=2, moe_hidden_dim=64,
            shared_hidden_dim=64, router_bias=False, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
            qat_group_size=64, q2_alphabet="ternary3", kv_sliding_window=0, partial_rope_frac=0.5,
            value_residual=True, **base),
        # FP16 attention (qat_bits_attn=0) with ternary-g64 FFN, global KV only, odd layer count for U-Net
        "tiny-fp16attn-global": C(
            name="tiny-fp16attn-global", arch_type="gqa", dim=64, hidden_dim=128,
            n_layers=3, n_heads=4, n_kv_heads=4, ffn_type="relu2", qat_bits_attn=0, qat_bits_ffn=2,
            qat_group_size=64, q2_alphabet="ternary3", kv_sliding_window=0, partial_rope_frac=0.25,
            value_residual=False, unet_skips=True, x0_residual=False, **base),
        # block-sparse top-K with ternary + Q4 anchor (Rev2 anchor geometry) and 32-channel blocks
        "tiny-blocksparse-anchor": C(
            name="tiny-blocksparse-anchor", arch_type="block-sparse-relu2", dim=64, hidden_dim=256,
            shared_hidden_dim=64, n_layers=4, n_heads=2, n_kv_heads=1, ffn_type="relu2", qat_bits_attn=4,
            qat_bits_ffn=2, qat_group_size=64, q2_alphabet="ternary3", kv_sliding_window=32,
            kv_global_period=4, partial_rope_frac=0.5, value_residual=True, sparse_block_size=32,
            sparse_max_active=3, qk_norm=True, unet_skips=True, x0_residual=True, **base),
    }


def randomize(model, seed: int) -> None:
    """O(1)-scale random weights so every branch contributes measurably to the logits."""
    g = torch.Generator().manual_seed(seed)

    def u(shape, lo, hi):
        return torch.rand(shape, generator=g) * (hi - lo) + lo

    with torch.no_grad():
        n_alpha = 0
        for name, p in model.named_parameters():
            if name.endswith("qk_temp"):
                p.copy_(u(p.shape, 1.0, 6.0))
            elif name.endswith("v_res_alpha"):
                # one out-of-range value to exercise the clamp(0, 1)
                p.copy_(torch.tensor(1.3) if n_alpha == 1 else u((), 0.1, 0.9))
                n_alpha += 1
            elif name.endswith("router_b"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif name == "unet_skip_weights":
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif name == "x0_resid_weights":
                p.copy_(0.3 + torch.randn(p.shape, generator=g) * 0.2)
            elif name == "x_resid_weights":
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.2)
            elif name.endswith("expert_gain"):
                p.copy_(u(p.shape, 0.5, 1.5))
            elif p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[1]))
            else:
                p.copy_(u(p.shape, 0.5, 1.5))


def gen_tiny(out_dir: Path, lm) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for i, (name, cfg0) in enumerate(tiny_configs(lm).items()):
        cfg = lm.LainModelConfig(**asdict(cfg0))
        cfg.validate()
        torch.manual_seed(1000 + i)
        model = lm.LainModel(cfg)
        randomize(model, 2000 + i)
        model.eval()
        d = out_dir / name
        d.mkdir(parents=True)
        sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
        save_file(sd, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({"id": name, "model_config": asdict(cfg), "tensor_keys": sorted(sd)}, indent=2))
        g = torch.Generator().manual_seed(3000 + i)
        t = 48
        x = torch.randint(0, cfg.vocab_size, (1, t), generator=g)
        tensors: dict[str, torch.Tensor] = {"tokens": x[0].to(torch.int64)}
        stds = []
        native = cfg.n_experts_active
        for vname, qat, k in variants(cfg):
            logits = forward(model, x, qat=qat, k=k if k is not None else (native if cfg.is_moe else None))
            tensors[f"logits_{vname}"] = logits.contiguous()
            tensors[f"ce_{vname}"] = torch.tensor([seq_ce(logits, x)], dtype=torch.float64)
            if cfg.is_moe:
                tensors[f"expert_counts_{vname}"] = expert_counts(lm, model, x)
            else:
                fr = [float(blk.ffn.last_active_frac) for blk in model.layers if hasattr(blk.ffn, "last_active_frac")]
                if fr:
                    tensors[f"active_frac_{vname}"] = torch.tensor(fr, dtype=torch.float64)
            stds.append(f"{vname}:{float(logits.std()):.3f}")
        save_file(tensors, str(d / "expect.safetensors"))
        print(f"[tiny] {name}: T={t} logit std {' '.join(stds)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=CRATE.parent, help="models root (default: the crate's parent directory)")
    ap.add_argument("--only", choices=("real", "tiny", "long"), help="generate one fixture set only")
    ap.add_argument("--long-tokens", type=int, default=4096, help="sequence length of the beyond-seq_len fixture")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    lm = load_module(root / "reference" / "lain_model.py", "lain_model")
    mk = load_module(root / "reference" / "make-lain-tok.py", "make_lain_tok")
    torch.set_num_threads(1)
    fx = CRATE / "tests" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    gen_quant_ops(fx / "quant_ops.safetensors", lm)
    tok = mk.load(str(root / "tokenizers" / "lain16k.tok"))
    if args.only in (None, "real"):
        gen_real(root, fx / "real", lm, tok)
    if args.only in (None, "long"):
        gen_real_long(root, fx / "real_long", lm, tok, args.long_tokens)
    if args.only in (None, "tiny"):
        gen_tiny(fx / "tiny", lm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
