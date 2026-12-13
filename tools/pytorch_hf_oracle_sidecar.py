#!/usr/bin/env python3
"""PyTorch + HuggingFace `transformers` external reference oracle speaking `tachibana-sidecar/v1`.

Usage:
  1. Export deterministic tiny SafeTensors checkpoints (Llama, Qwen2, Gemma2, Mixtral):
       python3 tools/pytorch_hf_oracle_sidecar.py --export-dir /tmp/oracle_models
  2. Run as a `SidecarProvider` stdio JSON-RPC 2.0 server serving those checkpoints:
       python3 tools/pytorch_hf_oracle_sidecar.py --models-dir /tmp/oracle_models

Used by `tests/external_oracle.rs` to verify Tachibana's `StandardTransformerArch` logits AND
per-site activations (`embed`, `resid_post`, `final_norm`) against official PyTorch / HF
implementations rather than self-checking.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    Gemma2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)


def _init_deterministic(model: torch.nn.Module, seed: int) -> None:
    """Fills every parameter (including biases and norms) with reproducible non-trivial values."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                if model.config.model_type.startswith("gemma"):
                    # Gemma RMSNorm uses (1 + weight), so small offsets around 0 exercise both +/- signs.
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.15)
                else:
                    param.copy_(1.0 + torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.15)
            elif name.endswith(".bias"):
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1)
            else:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.08)


def export_oracle_models(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "llama",
            101,
            LlamaForCausalLM,
            LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                rms_norm_eps=1e-5,
                rope_theta=10000.0,
                tie_word_embeddings=False,
            ),
        ),
        (
            "qwen2",
            202,
            Qwen2ForCausalLM,
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                rms_norm_eps=1e-6,
                rope_theta=1000000.0,
                tie_word_embeddings=False,
            ),
        ),
        (
            "gemma2",
            303,
            Gemma2ForCausalLM,
            Gemma2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=64,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                query_pre_attn_scalar=8,
                attn_logit_softcapping=50.0,
                final_logit_softcapping=30.0,
                sliding_window=4,
                hidden_activation="gelu_pytorch_tanh",
                tie_word_embeddings=True,
            ),
        ),
        (
            "mixtral",
            404,
            MixtralForCausalLM,
            MixtralConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                rms_norm_eps=1e-5,
                rope_theta=1000000.0,
                num_local_experts=4,
                num_experts_per_tok=2,
                tie_word_embeddings=False,
            ),
        ),
    ]
    for name, seed, cls, cfg in specs:
        model = cls(cfg).to(torch.float32).eval()
        _init_deterministic(model, seed)
        # Re-tie lm_head if tied so embed_tokens and lm_head share identical values.
        if getattr(cfg, "tie_word_embeddings", False):
            model.tie_weights()
        sub = out_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(sub, safe_serialization=True)


def run_oracle_forward(model: torch.nn.Module, tokens: list[int], requested_sites: list) -> tuple[list[float], list[dict]]:
    """Runs PyTorch/HF forward pass capturing requested sites across every token position."""
    input_ids = torch.tensor([tokens], dtype=torch.long)
    captured: dict[str, torch.Tensor] = {}
    hooks = []

    def save(key: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[key] = t.detach().to(torch.float32).cpu()
        return _hook

    base = model.model
    hooks.append(base.embed_tokens.register_forward_hook(save("embed_raw")))
    for i, layer in enumerate(base.layers):
        hooks.append(layer.register_forward_hook(save(f"resid_post:{i}")))
    hooks.append(base.norm.register_forward_hook(save("final_norm")))

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0].detach().to(torch.float32).cpu()
    finally:
        for h in hooks:
            h.remove()

    # transformers v5 Gemma2TextScaledWordEmbedding already multiplies by sqrt(hidden_size) inside embed_tokens.
    embed_t = captured["embed_raw"][0]

    traces = []
    for pos, tok in enumerate(tokens):
        site_pairs = []
        for s in requested_sites:
            if s == "embed":
                site_pairs.append([s, embed_t[pos].tolist()])
            elif s == "final_norm":
                site_pairs.append([s, captured["final_norm"][0, pos].tolist()])
            elif s == "logits":
                site_pairs.append([s, logits[pos].tolist()])
            elif isinstance(s, dict) and "resid_post" in s:
                li = int(s["resid_post"])
                site_pairs.append([s, captured[f"resid_post:{li}"][0, pos].tolist()])
        traces.append({"pos": pos, "token": int(tok), "sites": site_pairs})

    return logits[-1].tolist(), traces


def serve_sidecar(models_dir: Path) -> None:
    loaded: dict[str, torch.nn.Module] = {}
    model_ids = sorted(p.name for p in models_dir.iterdir() if p.is_dir() and (p / "config.json").is_file())

    def get_model(model_id: str) -> torch.nn.Module:
        if model_id not in loaded:
            m = AutoModelForCausalLM.from_pretrained(models_dir / model_id, dtype=torch.float32).eval()
            loaded[model_id] = m
        return loaded[model_id]

    caps = {
        "text_generation": True,
        "logits": True,
        "whitebox_probes": True,
        "activation_edits": False,
        "weight_introspection": False,
        "quant_grid": False,
        "adapter_hotswap": False,
        "cow_state_fork": False,
        "batched_prefill": False,
        "batched_decode": False,
    }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        try:
            if method == "handshake":
                res = {"protocol": "tachibana-sidecar/v1", "capabilities": caps}
            elif method == "health":
                res = {"ok": True, "detail": f"pytorch {torch.__version__} oracle ready ({len(model_ids)} models)"}
            elif method == "discover":
                res = {
                    "models": [
                        {
                            "id": mid,
                            "display_name": f"PyTorch HF Oracle ({mid})",
                            "family": mid,
                            "format": "pytorch-hf-oracle",
                            "capabilities": caps,
                        }
                        for mid in model_ids
                    ]
                }
            elif method == "logits":
                m = get_model(params["model_id"])
                logits, _ = run_oracle_forward(m, [int(t) for t in params["tokens"]], [])
                res = {"logits": logits}
            elif method == "probe_step":
                m = get_model(params["model_id"])
                probe = params.get("probe") or {}
                requested = probe.get("capture") or []
                logits, traces = run_oracle_forward(m, [int(t) for t in params["tokens"]], requested)
                res = {"logits": logits, "traces": traces}
            else:
                raise ValueError(f"unsupported method `{method}`")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(exc)}}) + "\n")
            sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path)
    ap.add_argument("--models-dir", type=Path)
    args = ap.parse_args()
    if args.export_dir:
        export_oracle_models(args.export_dir)
    if args.models_dir:
        serve_sidecar(args.models_dir)


if __name__ == "__main__":
    main()
