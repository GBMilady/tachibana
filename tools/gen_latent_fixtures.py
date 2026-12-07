#!/usr/bin/env python3
"""Reference values for the latent space explorer (tests/latent.rs), from PyTorch.

For each tiny fixture model listed below, in FP32:
  * hooked activations over a fixed document set: the layer-0 input (`embed`, which is x0,
    after emb_proj), every block output (`resid_post.L`) and the final norm (`final_norm`);
  * the sample covariance (n - 1) of the last block output in float64 and its
    `torch.linalg.eigh` decomposition;
  * top-k neighbours, as index lists, with ties to the lower index: cosine and dot among
    the token embedding rows (factor space, and after emb_proj when the model has one),
    and cosine among the stored rows of the last block output.

    python3 tools/gen_latent_fixtures.py <models root> [--out tests/fixtures/latent]

`<models root>` holds `reference/lain_model.py`. The tiny models are read from this
crate's tests/fixtures/tiny. Nothing is written outside --out.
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
MODELS = ["tiny-l1", "tiny-qknorm-embfactor-sf", "tiny-moe-nobias"]
DOC_LENS = [40, 64, 25, 100, 50, 33]
QUERY_TOKENS = [3, 17, 100, 300, 511]
QUERY_ROWS = [0, 57, 200, 311]
K = 8


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def topk_lower_index(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest scores; among equal scores the lower index first."""
    order = torch.sort(scores, descending=True, stable=True).indices
    return order[..., :k]


def neighbours(matrix: torch.Tensor, queries: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    m = matrix.double()
    q = m[queries]
    dot = q @ m.T
    norms = m.norm(dim=1)
    cos = dot / (norms[queries][:, None] * norms[None, :])
    return topk_lower_index(cos, K), topk_lower_index(dot, K)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="models root holding reference/lain_model.py")
    ap.add_argument("--out", type=Path, default=CRATE / "tests" / "fixtures" / "latent")
    args = ap.parse_args()
    lm = load_module(args.root.expanduser().resolve() / "reference" / "lain_model.py", "lain_model")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(MODELS):
        mdir = CRATE / "tests" / "fixtures" / "tiny" / name
        cfg = lm.LainModelConfig(**json.loads((mdir / "config.json").read_text())["model_config"])
        model = lm.LainModel(cfg)
        model.load_state_dict(load_file(str(mdir / "model.safetensors")), strict=True)
        model.eval()
        model.set_qat(q4=False, kv_int8=False)
        g = torch.Generator().manual_seed(9100 + i)
        docs = [torch.randint(0, cfg.vocab_size, (n,), generator=g) for n in DOC_LENS]
        rows: dict[str, list[torch.Tensor]] = {}

        def keep(site):
            def hook(_mod, _inp, out):
                x = out[0] if isinstance(out, tuple) else out
                rows.setdefault(site, []).append(x[0].detach().float().clone())
            return hook

        def keep_input(site):
            def hook(_mod, inp):
                rows.setdefault(site, []).append(inp[0][0].detach().float().clone())
            return hook

        hooks = [model.layers[0].register_forward_pre_hook(keep_input("embed")), model.final_norm.register_forward_hook(keep("final_norm"))]
        hooks += [blk.register_forward_hook(keep(f"resid_post.{l}")) for l, blk in enumerate(model.layers)]
        with torch.no_grad():
            for d in docs:
                assert len(d) <= cfg.seq_len
                model(d[None])
        for h in hooks:
            h.remove()
        out: dict[str, torch.Tensor] = {
            "doc_lens": torch.tensor(DOC_LENS, dtype=torch.int64),
            "tokens": torch.cat(docs).to(torch.int64),
            "query_tokens": torch.tensor(QUERY_TOKENS, dtype=torch.int64),
            "query_rows": torch.tensor(QUERY_ROWS, dtype=torch.int64),
        }
        for site, parts in rows.items():
            out[f"rows.{site}"] = torch.cat(parts).contiguous()
        last = f"resid_post.{cfg.n_layers - 1}"
        x = out[f"rows.{last}"].double()
        cov = torch.cov(x.T)  # n - 1
        vals, vecs = torch.linalg.eigh(cov)
        order = torch.argsort(vals, descending=True)
        out["cov"] = cov.contiguous()
        out["eigvals"] = vals[order].contiguous()
        out["eigvecs"] = vecs[:, order].T.contiguous()  # rows are unit eigenvectors
        emb = model.tok_emb.weight.detach().float()
        out["nn.emb.cos"], out["nn.emb.dot"] = neighbours(emb, QUERY_TOKENS)
        if model.emb_proj is not None:
            proj = torch.nn.functional.linear(emb, model.emb_proj.weight.detach().float())
            out["nn.proj.cos"], out["nn.proj.dot"] = neighbours(proj, QUERY_TOKENS)
        out["nn.resid.cos"], out["nn.resid.dot"] = neighbours(out[f"rows.{last}"], QUERY_ROWS)
        save_file({k: v.contiguous() for k, v in out.items()}, str(args.out / f"{name}.safetensors"))
        print(f"[latent] {name}: {sum(DOC_LENS)} rows, sites {sorted(rows)}, top eigenvalues {[round(float(v), 4) for v in vals[order][:3]]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
