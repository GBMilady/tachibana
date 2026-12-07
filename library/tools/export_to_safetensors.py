#!/usr/bin/env python3
"""Convert any Lain64 PyTorch .pt checkpoint in library/checkpoints/ into a
zero-Python, Rust-native model bundle in library/models/<model_id>/:
  - model.safetensors : FP32 tensors (exact state_dict keys matching reference/lain_model.py)
  - config.json       : full LainModelConfig + hardware/eval metadata
  - golden_check.json : deterministic token IDs + top-8 next-token logits & hidden checksum
                        from PyTorch (both unquantized FP32 and N64-simulated QAT) for
                        exact Rust `cargo test` parity verification!
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent  # library/ (this file is library/tools/)
sys.path.insert(0, str(ROOT / "reference"))

from fast_tok import FastLainTok  # noqa: E402
from lain_model import LainModel, LainModelConfig  # noqa: E402


def load_any_checkpoint(pt_path: Path) -> tuple[LainModel, dict[str, Any]]:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = LainModelConfig(**ckpt["config"])
    model = LainModel(cfg)
    sd = ckpt.get("model_state") or ckpt.get("model") or ckpt.get("state_dict")
    if sd is None:
        raise KeyError(f"No model weights key in {pt_path}: {list(ckpt.keys())}")
    # Strip torch.compile `_orig_mod.` prefix if present
    cleaned = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model.load_state_dict(cleaned, strict=True)
    return model, ckpt

KNOWN_META: dict[str, dict[str, Any]] = {
    "A10-R2C-k4-MoE": {
        "display_name": "k4-MoE (Phase 1 A10)",
        "family": "Mixture-of-Experts",
        "n64_tps": 42.1,
        "rdram_mb": 5.04,
        "val_ce": 3.1078,
        "plain_lain_ce": 4.7930,
        "notes": "10L d=320 5Q/1KV MQA · 10x128ch (top-4) + 128ch Q4 shared · T3-g64 + RSP Q4 Router + Scalar QK-Norm · #1 Plain Lain dialogue in Phase 1.",
    },
    "A10-R2F-BF8-ScaleFree": {
        "display_name": "T3Dense-BF8-ScaleFree (Phase 1 A10)",
        "family": "Dense Ternary",
        "n64_tps": 28.3,
        "rdram_mb": 4.80,
        "val_ce": 3.1015,
        "plain_lain_ce": 4.8570,
        "notes": "10L d=320 5Q/1KV MQA · 1280ch Scale-Free 2bpw Ternary3 + 128ch Q4 anchor · Per-32 BF8 Act QAT + Scalar QK-Norm · Best silicon-ready PPL in Phase 1.",
    },
    "A10-R2F-8L-Wide1600": {
        "display_name": "T3Dense-8L-Wide1600 (Phase 1 A10)",
        "family": "Dense Ternary",
        "n64_tps": 28.7,
        "rdram_mb": 4.84,
        "val_ce": 3.1072,
        "plain_lain_ce": 4.8041,
        "notes": "8L d=320 5Q/1KV MQA · 1600ch Ternary3-g64 + 192ch Q4 anchor · Scalar QK-Norm, U-Net, x0 · #2 Plain Lain dialogue in Phase 1.",
    },
    "A10-R2F-NoAnchor-1408": {
        "display_name": "T3Dense-NoAnchor-1408 (Phase 1 A10 Ablation)",
        "family": "Dense Ternary",
        "n64_tps": 28.2,
        "rdram_mb": 4.85,
        "val_ce": 3.1199,
        "plain_lain_ce": 4.8585,
        "notes": "10L d=320 5Q/1KV MQA · 1408ch pure Ternary3-g64 (0 Q4 anchor ablation) · Great A/B demo showing why the 128ch 4-bit anchor spine matters.",
    },
}


def compute_golden(model: torch.nn.Module, token_ids: list[int]) -> dict[str, Any]:
    x = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)[0, -1, :].float()
    topv, topi = torch.topk(logits, k=8)
    return {
        "prompt_ids": token_ids,
        "logit_mean": round(float(logits.mean().item()), 6),
        "logit_std": round(float(logits.std().item()), 6),
        "top8_ids": [int(i) for i in topi.tolist()],
        "top8_logits": [round(float(v), 5) for v in topv.tolist()],
    }


def main() -> int:
    ckpt_dir = ROOT / "checkpoints"
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ROOT / "tokenizers" / "lain16k.tok"
    tok = FastLainTok(tok_path)

    test_prompt = "The Wired is not merely a network of computers, it is"
    prompt_ids = tok.encode(test_prompt, bos=True, eos=False)

    # Export tokenizer golden test vector for Rust LNKT v1 parser verification
    tok_golden = {
        "tokenizer_file": "tokenizers/lain16k.tok",
        "vocab_size": tok.vocab_size,
        "test_cases": [
            {"text": s, "ids_bos": tok.encode(s, bos=True, eos=False), "decoded": tok._py_tok.decode(tok.encode(s, bos=True, eos=False)).decode("utf-8", errors="replace")}
            for s in [
                test_prompt,
                "<|sys|>You are Lain.<|end|>\n<|user|>hello lain<|end|>\n<|lain|>",
                "Present day, present time. Hahaha!",
            ]
        ],
    }
    (ROOT / "tokenizers" / "tokenizer_golden.json").write_text(json.dumps(tok_golden, indent=2), encoding="utf-8")

    manifest: list[dict[str, Any]] = []
    for pt_path in sorted(ckpt_dir.glob("*.pt")):
        mid = pt_path.stem
        print(f"[EXPORT] {pt_path.name} ...", flush=True)
        model, ckpt = load_any_checkpoint(pt_path)
        model.eval()

        out_dir = models_dir / mid
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save contiguous FP32 safetensors with exact PyTorch state_dict keys
        tensors = {k: v.detach().float().contiguous().cpu() for k, v in model.state_dict().items()}
        save_file(tensors, str(out_dir / "model.safetensors"))

        # Compute golden parity vectors (current checkpoint QAT state AND unquantized FP32)
        orig_q4, orig_kv = model.cfg.qat_q4, model.cfg.qat_kv_int8
        model.set_qat(q4=True, kv_int8=True)
        golden_qat = compute_golden(model, prompt_ids)
        model.set_qat(q4=False, kv_int8=False)
        golden_fp32 = compute_golden(model, prompt_ids)
        model.set_qat(q4=orig_q4, kv_int8=orig_kv)

        golden: dict[str, Any] = {
            "prompt_text": test_prompt,
            "fp32": golden_fp32,
            "qat_sim": golden_qat,
        }
        if model.cfg.is_moe and model.cfg.n_experts >= 4:
            orig_k = model.cfg.n_experts_active
            model.set_qat(q4=False, kv_int8=False)
            model.set_moe_topk(2)
            golden["fp32_k2"] = compute_golden(model, prompt_ids)
            model.set_moe_topk(4)
            golden["fp32_k4"] = compute_golden(model, prompt_ids)
            model.set_moe_topk(orig_k)
            model.set_qat(q4=orig_q4, kv_int8=orig_kv)

        (out_dir / "golden_check.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")

        meta = KNOWN_META.get(mid, {})
        cfg_payload = {
            "id": mid,
            "display_name": meta.get("display_name", model.cfg.name),
            "family": meta.get("family", model.cfg.arch_type),
            "stage": (ckpt.get("meta") or {}).get("stage", "phase1_pretrain_393m"),
            "param_count": model.param_count(),
            "trunk_param_count": model.trunk_param_count(),
            "n64_tps": meta.get("n64_tps"),
            "rdram_mb": meta.get("rdram_mb"),
            "val_ce": meta.get("val_ce"),
            "plain_lain_ce": meta.get("plain_lain_ce"),
            "notes": meta.get("notes", ""),
            "model_config": asdict(model.cfg),
            "tensor_keys": sorted(tensors.keys()),
        }
        (out_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
        manifest.append({
            "id": mid,
            "display_name": cfg_payload["display_name"],
            "family": cfg_payload["family"],
            "stage": cfg_payload["stage"],
            "path": f"models/{mid}",
            "n64_tps": cfg_payload["n64_tps"],
            "rdram_mb": cfg_payload["rdram_mb"],
            "val_ce": cfg_payload["val_ce"],
            "is_moe": model.cfg.is_moe,
            "n_experts": model.cfg.n_experts,
            "n_experts_active": model.cfg.n_experts_active,
        })
        mb = (out_dir / "model.safetensors").stat().st_size / 1048576.0
        print(f"  -> {out_dir}/model.safetensors ({mb:.1f} MiB, {len(tensors)} tensors) + golden_check.json OK", flush=True)

    (ROOT / "manifest.json").write_text(json.dumps({"models": manifest}, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {len(manifest)} models -> {ROOT / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
