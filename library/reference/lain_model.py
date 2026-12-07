#!/usr/bin/env python3
"""PyTorch reference model matching Lain N64 LNM2 v1/v2 + LNLR v1 bit-for-bit.

Supports both LNM2 v1 (Track L0 zero-kernel baseline, 100% bit-exact with src/lain_arch.c)
and all N64 Silicon × Model Co-Design Tracks (L1 Dense, L2 Mixed-Bit RDRAM-MoE,
L3 Block-Sparse ReLU^2) + orthogonal multipliers from docs/LAIN-SILICON-MODEL-CODESIGN-TRACKS.md:
  - Pre-norm RMSNorm (FP32 weight, zero bias)
  - Meta interleaved RoPE pairs (2i, 2i+1), with optional 50% Partial RoPE
  - Grouped-Query / Multi-Query Attention (GQA / MQA), optional 3:1 Hybrid Sliding+Global KV
  - Optional ResFormer Value Residual (V_0 -> V_l learnable scalar blend)
  - Optional Parallel Attention + FFN (1 RMSNorm per layer)
  - SwiGLU OR ReLU^2 FFN (with L3 32/64-ch Group-L1 sparsity & deterministic top-K_max block cap)
  - RDRAM-MoE (optional shared expert + routed experts + auxiliary-loss-free router_b)
  - Hardware-matched QAT: Q4-g32, Q4-g64, Mixed Q4-g64 + Q2_G64 (Pareto4 {-3,-1,+1,+3} / Ternary3),
    and symmetric per-head-pos INT8 KV cache fake-quantization
  - Native Cart-LoRA (LNLR v1) injection on Q, K, V, O, W1, W2, (W3)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Named Silicon-Verified Profiles (L0-L3 Co-Design Tracks & Legacy R-series) ----


@dataclass
class LainModelConfig:
    name: str = "Lain-R2-8K"
    arch_type: str = "gqa"  # "dense" | "gqa" | "rdram-moe" | "block-sparse-relu2"
    dim: int = 288
    hidden_dim: int = 768
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    vocab_size: int = 8192
    seq_len: int = 512
    tied_emb: bool = True
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0
    # RDRAM-MoE fields (only when arch_type == "rdram-moe")
    n_experts: int = 0
    n_experts_active: int = 0
    moe_hidden_dim: int = 0
    shared_hidden_dim: int = 0
    router_bias: bool = False
    # Hardware-matched QAT toggles (LNM2 v1 defaults = Q4-g32 when qat_q4=True)
    qat_q4: bool = False
    qat_kv_int8: bool = False
    # Co-Design Track Extensions (§8.2 of LAIN-SILICON-MODEL-CODESIGN-TRACKS.md; defaults = L0 / LNM2 v1!)
    ffn_type: str = "swiglu"          # "swiglu" | "relu2"
    qat_bits_attn: int = 4            # 4 (Q4) | 0 (FP16)
    qat_bits_ffn: int = 4             # 4 (Q4) | 2 (Q2.25 ParetoQ/Ternary) | 0 (FP16)
    qat_group_size: int = 32          # 32 (L0) | 64 (L1/L2/L3)
    q2_alphabet: str = "pareto4"      # "pareto4" {-3,-1,+1,+3} | "ternary3" {-1,0,+1}
    kv_sliding_window: int = 0        # 0 (full global) | 128 (3:1 hybrid)
    kv_global_period: int = 4         # layer % kv_global_period == kv_global_period - 1 is global
    partial_rope_frac: float = 1.0    # 1.0 (full) | 0.5 (50% partial RoPE)
    value_residual: bool = False      # ResFormer V_0 residual blend (28 B total)
    parallel_attn_ffn: bool = False   # Multiplier A: Attn(Norm(x)) + FFN(Norm(x))
    sparse_block_size: int = 0        # 0 (off) | 32 | 64 (L3 Block-Sparse ReLU^2)
    sparse_max_active: int = 0        # deterministic top-K_max active blocks per layer (Stage C)
    sparse_l1_weight: float = 0.0     # group-L1 penalty lambda (Stage B)
    sparse_schedule: str = "v1"       # "v1" (75% snap) | "v2" (25% early QAT + smooth K anneal)
    # Rev 2 Zero-RDRAM Silicon Multipliers (<4 KiB RDRAM, ~0% TPS cost)
    qk_norm: bool = False             # per-head RMSNorm on Q and K before RoPE
    qk_norm_scalar: bool = False      # gainless QK-Norm + 1 scalar temp/head (folds into K scales)
    unet_skips: bool = False          # Modded-NanoGPT U-Net encoder->decoder residual skips
    x0_residual: bool = False         # Modded-NanoGPT per-layer x0 input-embedding residual blend
    # A9 Silicon-Lock Upgrades (Fable audit: 2.00-bpw ReLU^2 ternary, RSP router, factorized head, T3 Q/K)
    ternary_scalefree: bool = False   # 2.00 bpw per-row W1 + per-col W2 ternary (folded into ReLU^2 gain!)
    router_logit_bias: bool = False   # apply router_b in logit space + softmax over top-K only
    router_qat_q4: bool = False       # Q4-g64 QAT on MoE router (fuses into RSP shared.W_up!)
    emb_factor_dim: int = 0           # 0 (standard) | 128 (factorized tied emb/classifier, frees ~387 KiB)
    ternary_qk: bool = False          # per-head absmean Ternary3 on Wq/Wk (cancels inside QK-Norm!)
    act_bf8_qat: bool = False         # per-32 symmetric activation fake-quant matching N64 BF8 runtime
    stochastic_topk: str = ""         # e.g. "2,4" for native Dual-Gear MoE training (alternates top-k per step)
    hot_vocab_rows: int = 0           # metadata for LNM2 v2 Hot-4K/5K RDRAM classifier split

    @property
    def head_dim(self) -> int:
        assert self.dim % self.n_heads == 0
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def rope_dim(self) -> int:
        rd = int(round(self.head_dim * self.partial_rope_frac))
        rd = max(2, min(self.head_dim, rd & ~1))
        return rd

    @property
    def is_moe(self) -> bool:
        return self.arch_type == "rdram-moe"

    @property
    def is_lnm2_v2(self) -> bool:
        return (
            self.arch_type == "block-sparse-relu2"
            or self.ffn_type != "swiglu"
            or self.qat_group_size != 32
            or self.qat_bits_ffn == 2
            or self.kv_sliding_window > 0
            or self.partial_rope_frac < 1.0
            or self.value_residual
            or self.parallel_attn_ffn
            or self.sparse_block_size > 0
            or self.qk_norm
            or self.qk_norm_scalar
            or self.unet_skips
            or self.x0_residual
            or self.ternary_scalefree
            or self.router_logit_bias
            or self.router_qat_q4
            or self.emb_factor_dim > 0
            or self.ternary_qk
        )

    def validate(self) -> None:
        g = self.qat_group_size
        if g not in (32, 64):
            raise ValueError(f"qat_group_size must be 32 or 64, got {g}")
        if self.dim % g != 0:
            raise ValueError(f"dim {self.dim} must be a multiple of qat_group_size={g}")
        if self.dim % self.n_heads != 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"invalid head geometry dim={self.dim} Q={self.n_heads} KV={self.n_kv_heads}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim {self.head_dim} must be even for RoPE")
        if self.ffn_type not in ("swiglu", "relu2"):
            raise ValueError(f"unknown ffn_type {self.ffn_type!r}")
        if self.q2_alphabet not in ("pareto4", "ternary3"):
            raise ValueError(f"unknown q2_alphabet {self.q2_alphabet!r}")
        if not self.is_moe:
            if self.hidden_dim % g != 0:
                raise ValueError(f"hidden_dim {self.hidden_dim} must be a multiple of {g}")
            if self.shared_hidden_dim and self.shared_hidden_dim % g != 0:
                raise ValueError(f"shared_hidden_dim {self.shared_hidden_dim} must be a multiple of {g}")
            if self.sparse_block_size > 0:
                if self.ffn_type != "relu2":
                    raise ValueError("Block sparsity requires ffn_type='relu2'")
                if self.hidden_dim % self.sparse_block_size != 0:
                    raise ValueError(f"hidden_dim {self.hidden_dim} must be divisible by sparse_block_size={self.sparse_block_size}")
        else:
            if self.n_experts < 2 or self.n_experts > 16 or not (1 <= self.n_experts_active <= self.n_experts):
                raise ValueError("invalid MoE expert counts")
            if self.moe_hidden_dim % g != 0 or (self.shared_hidden_dim and self.shared_hidden_dim % g != 0):
                raise ValueError(f"MoE hidden dims must be multiples of {g}")

    def to_lnm2_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "arch_type": self.arch_type,
            "dim": self.dim,
            "hidden_dim": 0 if self.is_moe else self.hidden_dim,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "tied_emb": self.tied_emb,
            "n_experts": self.n_experts if self.is_moe else 0,
            "n_experts_active": self.n_experts_active if self.is_moe else 0,
            "moe_hidden_dim": self.moe_hidden_dim if self.is_moe else 0,
            "shared_hidden_dim": self.shared_hidden_dim if self.is_moe else 0,
            "shared_expert": bool(self.is_moe and self.shared_hidden_dim > 0),
            "router_bias": bool(self.is_moe and self.router_bias),
            "rope_theta": self.rope_theta,
            "rms_eps": self.rms_eps,
        }
        if self.is_lnm2_v2:
            out.update({
                "lnm2_version": 2,
                "ffn_type": self.ffn_type,
                "qat_bits_attn": self.qat_bits_attn,
                "qat_bits_ffn": self.qat_bits_ffn,
                "qat_group_size": self.qat_group_size,
                "q2_alphabet": self.q2_alphabet,
                "kv_sliding_window": self.kv_sliding_window,
                "kv_global_period": self.kv_global_period,
                "partial_rope_frac": self.partial_rope_frac,
                "value_residual": self.value_residual,
                "parallel_attn_ffn": self.parallel_attn_ffn,
                "sparse_block_size": self.sparse_block_size,
                "sparse_max_active": self.sparse_max_active,
                "anchor_hidden_dim": 0 if self.is_moe else self.shared_hidden_dim,
                "qk_norm": self.qk_norm,
                "qk_norm_scalar": self.qk_norm_scalar,
                "unet_skips": self.unet_skips,
                "x0_residual": self.x0_residual,
                "ternary_scalefree": self.ternary_scalefree,
                "router_logit_bias": self.router_logit_bias,
                "router_qat_q4": self.router_qat_q4,
                "emb_factor_dim": self.emb_factor_dim,
                "ternary_qk": self.ternary_qk,
                "act_bf8_qat": self.act_bf8_qat,
                "stochastic_topk": self.stochastic_topk,
                "hot_vocab_rows": self.hot_vocab_rows,
            })
        return out


PROFILES: dict[str, LainModelConfig] = {
    # ---- Track L0: Zero-Kernel-Change Control Baselines (ROM 70 d288 h768 RSP exact match) ----
    "l0-r0-16k": LainModelConfig(
        name="Lain-L0-R0-16K", arch_type="gqa", dim=288, hidden_dim=768,
        n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=16384, seq_len=512,
        hot_vocab_rows=5120,
    ),
    "l0-r7-16k": LainModelConfig(
        name="Lain-L0-R7-16K", arch_type="gqa", dim=288, hidden_dim=768,
        n_layers=7, n_heads=6, n_kv_heads=2, vocab_size=16384, seq_len=512,
        hot_vocab_rows=5120,
    ),
    "l0-r2-16k": LainModelConfig(
        name="Lain-L0-R2-16K", arch_type="gqa", dim=288, hidden_dim=768,
        n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=16384, seq_len=512,
        hot_vocab_rows=4096,
    ),

    # ---- Track L1: Clean N64-Native Dense (8L d320 h1024 5Q/1KV hd64, Q4-g64, ReLU^2, 3:1 KV) ----
    "l1-dense-16k": LainModelConfig(
        name="Lain-L1-Dense-16K", arch_type="gqa", dim=320, hidden_dim=1024,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=4, qat_group_size=64,
        kv_sliding_window=128, kv_global_period=4, partial_rope_frac=0.5,
        value_residual=True, hot_vocab_rows=5120,
    ),
    "l1-parallel-16k": LainModelConfig(
        name="Lain-L1-Parallel-16K", arch_type="gqa", dim=320, hidden_dim=1024,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=4, qat_group_size=64,
        kv_sliding_window=128, kv_global_period=4, partial_rope_frac=0.5,
        value_residual=True, parallel_attn_ffn=True, hot_vocab_rows=5120,
    ),

    # ---- Track L2: Mixed-Bit RDRAM-MoE (Q4-g64 Attn/Shared + 2.25b ParetoQ Routed Experts) ----
    "l2-balanced-16k": LainModelConfig(
        name="Lain-L2-Balanced-16K", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=6, n_experts_active=2, moe_hidden_dim=256, shared_hidden_dim=256,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=64, q2_alphabet="pareto4", kv_sliding_window=128,
        kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        hot_vocab_rows=4096,
    ),
    "l2-balanced-t3-16k": LainModelConfig(
        name="Lain-L2-Balanced-T3-16K", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=6, n_experts_active=2, moe_hidden_dim=256, shared_hidden_dim=256,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=64, q2_alphabet="ternary3", kv_sliding_window=128,
        kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        hot_vocab_rows=4096,
    ),
    "l2-fast-16k": LainModelConfig(
        name="Lain-L2-Fast-16K", arch_type="rdram-moe", dim=288, hidden_dim=0,
        n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=16384, seq_len=512,
        n_experts=8, n_experts_active=2, moe_hidden_dim=256, shared_hidden_dim=256,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=32, q2_alphabet="pareto4", kv_sliding_window=128,
        kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        hot_vocab_rows=4096,
    ),
    "l2-wide-16k": LainModelConfig(
        name="Lain-L2-Wide-16K", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=8, n_experts_active=3, moe_hidden_dim=256, shared_hidden_dim=0,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=64, q2_alphabet="pareto4", kv_sliding_window=128,
        kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        hot_vocab_rows=4096,
    ),

    # ---- Track L3: Block-Sparse ReLU^2 (Q4-g64 Attn + 2.25b Wide FFN + 64-Ch Zero-Block Skip) ----
    "l3-fast-16k": LainModelConfig(
        name="Lain-L3-Fast-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=1536,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="pareto4", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=9, sparse_l1_weight=3e-4, hot_vocab_rows=4096,
    ),
    "l3-max-16k": LainModelConfig(
        name="Lain-L3-Max-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=2048,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="pareto4", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=13, sparse_l1_weight=3e-4, hot_vocab_rows=4096,
    ),
    "l3-deep-16k": LainModelConfig(
        name="Lain-L3-Deep-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=1536,
        n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="pareto4", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=9, sparse_l1_weight=3e-4, hot_vocab_rows=4096,
    ),

    # ---- Track L3-v2: Anti-Cliff Ternary3 + Protected Q4-g64 Anchor + Smooth Early QAT/K-Anneal ----
    "l3-v2-sched-16k": LainModelConfig(
        name="Lain-L3v2-Sched-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=2048,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=13, sparse_l1_weight=1.5e-4, sparse_schedule="v2",
        hot_vocab_rows=4096,
    ),
    "l3-v2-anchor-16k": LainModelConfig(
        name="Lain-L3v2-Anchor-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=1792,
        shared_hidden_dim=192, n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=10, sparse_l1_weight=1.5e-4, sparse_schedule="v2",
        hot_vocab_rows=4096,
    ),
    "l3-v2-fast-16k": LainModelConfig(
        name="Lain-L3v2-Fast-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=1536,
        shared_hidden_dim=256, n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=8, sparse_l1_weight=1.5e-4, sparse_schedule="v2",
        hot_vocab_rows=4096,
    ),

    # ---- Rev 2 (A8): Zero-RDRAM Core (QK-Norm + U-Net Skips + x0 Residual) + Depth/FG-MoE/Wide Geometries ----
    "rev2-anchor192-16k": LainModelConfig(
        name="Lain-Rev2-Anchor192-16K", arch_type="block-sparse-relu2", dim=320, hidden_dim=1792,
        shared_hidden_dim=192, n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=10, sparse_l1_weight=1.5e-4, sparse_schedule="v2",
        qk_norm=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "rev2-fgmoe-8l-12e3-16k": LainModelConfig(
        name="Lain-Rev2-FGMoE-8L-12E3", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=12, n_experts_active=3, moe_hidden_dim=128, shared_hidden_dim=192,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=64, q2_alphabet="ternary3", kv_sliding_window=128,
        kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "rev2-fgmoe-10l-10e2-16k": LainModelConfig(
        name="Lain-Rev2-FGMoE-10L-10E2", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=10, n_experts_active=2, moe_hidden_dim=128, shared_hidden_dim=128,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=64, q2_alphabet="ternary3", kv_sliding_window=128,
        kv_global_period=5, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "rev2-deep10-l3v2-16k": LainModelConfig(
        name="Lain-Rev2-Deep10-L3v2", arch_type="block-sparse-relu2", dim=320, hidden_dim=1280,
        shared_hidden_dim=128, n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=5,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=8, sparse_l1_weight=1.5e-4, sparse_schedule="v2",
        qk_norm=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "rev2-wide-d384-7l-16k": LainModelConfig(
        name="Lain-Rev2-Wide-d384-7L", arch_type="block-sparse-relu2", dim=384, hidden_dim=1408,
        shared_hidden_dim=192, n_layers=7, n_heads=6, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=8, sparse_l1_weight=1.5e-4, sparse_schedule="v2",
        qk_norm=True, unet_skips=True, x0_residual=True, hot_vocab_rows=3072,
    ),
    "rev2-t3dense-10l-16k": LainModelConfig(
        name="Lain-Rev2-T3Dense-10L", arch_type="gqa", dim=320, hidden_dim=1280,
        shared_hidden_dim=128, n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", kv_sliding_window=128, kv_global_period=5,
        partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),

    # ---- Phase 2 Production Profiles (A9 Silicon-Ready Stack + Pure/Stochastic Dual-Gear + Diversity) ----
    "p2-siliconmax-k2": LainModelConfig(
        name="Lain-P2-SiliconMax-k2", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=10, n_experts_active=2, moe_hidden_dim=128, shared_hidden_dim=128,
        router_bias=True, router_logit_bias=True, router_qat_q4=True,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=5, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-siliconmax-k4": LainModelConfig(
        name="Lain-P2-SiliconMax-k4", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=10, n_experts_active=4, moe_hidden_dim=128, shared_hidden_dim=128,
        router_bias=True, router_logit_bias=True, router_qat_q4=True,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=5, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-siliconmax-dualgear": LainModelConfig(
        name="Lain-P2-DualGear-SiliconMax", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=10, n_experts_active=2, moe_hidden_dim=128, shared_hidden_dim=128,
        router_bias=True, router_logit_bias=True, router_qat_q4=True, stochastic_topk="2,4",
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=5, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-t3dense-10l-sf": LainModelConfig(
        name="Lain-P2-T3Dense-BF8-ScaleFree", arch_type="gqa", dim=320, hidden_dim=1280,
        shared_hidden_dim=128, n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=5, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-dense-q4-8l-core": LainModelConfig(
        name="Lain-P2-Dense-Q4-8L-Core", arch_type="gqa", dim=320, hidden_dim=1024,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=4, qat_group_size=64,
        act_bf8_qat=True, kv_sliding_window=128, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=5120,
    ),
    "p2-t3dense-8l-wide1600-sf": LainModelConfig(
        name="Lain-P2-T3Dense-8L-Wide1600-SF", arch_type="gqa", dim=320, hidden_dim=1600,
        shared_hidden_dim=192, n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-fgmoe-8l-12e3-sf": LainModelConfig(
        name="Lain-P2-FGMoE-8L-12E3-SF", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=12, n_experts_active=3, moe_hidden_dim=128, shared_hidden_dim=192,
        router_bias=True, router_logit_bias=True, router_qat_q4=True,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-balanced-moe-t3-sf": LainModelConfig(
        name="Lain-P2-Balanced-MoE-T3-SF", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=6, n_experts_active=2, moe_hidden_dim=256, shared_hidden_dim=256,
        router_bias=True, router_logit_bias=True, router_qat_q4=True,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=True, act_bf8_qat=True,
        kv_sliding_window=128, kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),
    "p2-ctrl-k4-moe": LainModelConfig(
        name="Lain-P2-Ctrl-k4-MoE", arch_type="rdram-moe", dim=320, hidden_dim=0,
        n_layers=10, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
        n_experts=10, n_experts_active=4, moe_hidden_dim=128, shared_hidden_dim=128,
        router_bias=True, router_logit_bias=True, router_qat_q4=True,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="ternary3", ternary_scalefree=False, act_bf8_qat=False,
        kv_sliding_window=128, kv_global_period=5, partial_rope_frac=0.5, value_residual=True,
        qk_norm=True, qk_norm_scalar=True, unet_skips=True, x0_residual=True, hot_vocab_rows=4096,
    ),

    # ---- Legacy LNM2 v1 Profiles (100% preserved for existing scripts & C parity tests) ----
    "r1-8k": LainModelConfig(
        name="Lain-R1-8K", arch_type="gqa", dim=320, hidden_dim=768,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=8192, seq_len=512,
    ),
    "r1-16k": LainModelConfig(
        name="Lain-R1-16K", arch_type="gqa", dim=320, hidden_dim=768,
        n_layers=8, n_heads=5, n_kv_heads=1, vocab_size=16384, seq_len=512,
    ),
    "r2-8k": LainModelConfig(
        name="Lain-R2-8K", arch_type="gqa", dim=288, hidden_dim=768,
        n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=8192, seq_len=512,
    ),
    "r2-16k": LainModelConfig(
        name="Lain-R2-16K", arch_type="gqa", dim=288, hidden_dim=768,
        n_layers=8, n_heads=6, n_kv_heads=2, vocab_size=16384, seq_len=512,
    ),
    "r3-8k": LainModelConfig(
        name="Lain-R3-8K", arch_type="gqa", dim=384, hidden_dim=1024,
        n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=8192, seq_len=512,
    ),
    "r3-16k": LainModelConfig(
        name="Lain-R3-16K", arch_type="gqa", dim=384, hidden_dim=1024,
        n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=16384, seq_len=512,
    ),
    "r4-moe-8k": LainModelConfig(
        name="Lain-R4-MoE-8K", arch_type="rdram-moe", dim=288, hidden_dim=0,
        n_layers=6, n_heads=6, n_kv_heads=2, vocab_size=8192, seq_len=512,
        n_experts=8, n_experts_active=2, moe_hidden_dim=192, shared_hidden_dim=256,
        router_bias=True,
    ),

    # ---- Track B Same-Vocab Bridge Teachers (149M / 302M / 359M params, Colab A100/H100) ----
    "bridge-200m-8k": LainModelConfig(
        name="Lain-Bridge-200M-8K", arch_type="gqa", dim=896, hidden_dim=2432,
        n_layers=16, n_heads=14, n_kv_heads=2, vocab_size=8192, seq_len=512,
    ),
    "bridge-200m-16k": LainModelConfig(
        name="Lain-Bridge-200M-16K", arch_type="gqa", dim=896, hidden_dim=2432,
        n_layers=16, n_heads=14, n_kv_heads=2, vocab_size=16384, seq_len=512,
    ),
    "bridge-300m-16k": LainModelConfig(
        name="Lain-Bridge-300M-16K", arch_type="gqa", dim=1152, hidden_dim=3072,
        n_layers=20, n_heads=18, n_kv_heads=6, vocab_size=16384, seq_len=512,
    ),
    "bridge-350m-16k": LainModelConfig(
        name="Lain-Bridge-350M-16K", arch_type="gqa", dim=1152, hidden_dim=3072,
        n_layers=24, n_heads=18, n_kv_heads=6, vocab_size=16384, seq_len=512,
    ),

    # ---- Fast Local CPU Smoke-Test Profiles (L0-L3) ----
    "tiny-smoke": LainModelConfig(
        name="Lain-Smoke", arch_type="gqa", dim=64, hidden_dim=128,
        n_layers=2, n_heads=2, n_kv_heads=1, vocab_size=512, seq_len=128,
    ),
    "tiny-smoke-moe": LainModelConfig(
        name="Lain-Smoke-MoE", arch_type="rdram-moe", dim=64, hidden_dim=0,
        n_layers=2, n_heads=2, n_kv_heads=1, vocab_size=512, seq_len=128,
        n_experts=4, n_experts_active=2, moe_hidden_dim=64, shared_hidden_dim=64,
        router_bias=True,
    ),
    "tiny-l1": LainModelConfig(
        name="Lain-Smoke-L1", arch_type="gqa", dim=64, hidden_dim=192,
        n_layers=4, n_heads=2, n_kv_heads=1, vocab_size=512, seq_len=128,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=4, qat_group_size=64,
        kv_sliding_window=32, kv_global_period=4, partial_rope_frac=0.5,
        value_residual=True, hot_vocab_rows=256,
    ),
    "tiny-l2": LainModelConfig(
        name="Lain-Smoke-L2", arch_type="rdram-moe", dim=64, hidden_dim=0,
        n_layers=4, n_heads=2, n_kv_heads=1, vocab_size=512, seq_len=128,
        n_experts=4, n_experts_active=2, moe_hidden_dim=64, shared_hidden_dim=64,
        router_bias=True, ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2,
        qat_group_size=64, q2_alphabet="pareto4", kv_sliding_window=32,
        kv_global_period=4, partial_rope_frac=0.5, value_residual=True,
        hot_vocab_rows=256,
    ),
    "tiny-l3": LainModelConfig(
        name="Lain-Smoke-L3", arch_type="block-sparse-relu2", dim=64, hidden_dim=256,
        n_layers=4, n_heads=2, n_kv_heads=1, vocab_size=512, seq_len=128,
        ffn_type="relu2", qat_bits_attn=4, qat_bits_ffn=2, qat_group_size=64,
        q2_alphabet="pareto4", kv_sliding_window=32, kv_global_period=4,
        partial_rope_frac=0.5, value_residual=True, sparse_block_size=64,
        sparse_max_active=2, sparse_l1_weight=3e-4, hot_vocab_rows=256,
    ),
}


def get_profile(name: str, **overrides: Any) -> LainModelConfig:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; available: {', '.join(sorted(PROFILES))}")
    data = asdict(PROFILES[name])
    for k, v in overrides.items():
        if v is not None:
            data[k] = v
    cfg = LainModelConfig(**data)
    cfg.validate()
    return cfg


# ---- Hardware-Matched Straight-Through Fake Quantization ----


def fake_quant_q4_0_ste(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Group-32/64 symmetric Q4 STE matching export-lnm2.py & L1-L3 Q4-g64 verbatim."""
    orig_shape = w.shape
    cols = orig_shape[-1]
    assert cols % group_size == 0, f"Q4-g{group_size} requires cols % {group_size} == 0, got {cols}"
    groups = w.reshape(-1, cols // group_size, group_size)
    max_abs = groups.detach().abs().amax(dim=-1, keepdim=True)
    scale = max_abs / 7.0
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(groups / safe_scale), -8.0, 7.0)
    deq = (q * scale).reshape(orig_shape)
    return w + (deq - w).detach()


def fake_quant_q2_pareto4_ste(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Group-64 2.25-bit ParetoQ 4-level {-3, -1, +1, +3} STE (Option 2B)."""
    orig_shape = w.shape
    cols = orig_shape[-1]
    assert cols % group_size == 0, f"Q2-g{group_size} requires cols % {group_size} == 0, got {cols}"
    groups = w.reshape(-1, cols // group_size, group_size)
    max_abs = groups.detach().abs().amax(dim=-1, keepdim=True)
    scale = max_abs / 3.0
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    u = groups / safe_scale
    q = torch.where(u < -2.0, -3.0, torch.where(u < 0.0, -1.0, torch.where(u < 2.0, 1.0, 3.0)))
    deq = (q * scale).reshape(orig_shape)
    return w + (deq - w).detach()


def fake_quant_q2_ternary_ste(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Group-64 2.25-bit BitNet b1.58 ternary {-1, 0, +1} STE (Option 2A)."""
    orig_shape = w.shape
    cols = orig_shape[-1]
    assert cols % group_size == 0, f"Q2-g{group_size} requires cols % {group_size} == 0, got {cols}"
    groups = w.reshape(-1, cols // group_size, group_size)
    scale = groups.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    q = torch.clamp(torch.round(groups / scale), -1.0, 1.0)
    deq = (q * scale).reshape(orig_shape)
    return w + (deq - w).detach()


def fake_quant_ternary_row_ste(w: torch.Tensor) -> torch.Tensor:
    """2.00-bpw scale-free ternary for W_up: 1 absmean scale per output row (folds into ReLU^2 gain)."""
    scale = w.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    deq = q * scale
    return w + (deq - w).detach()


def fake_quant_ternary_col_ste(w: torch.Tensor) -> torch.Tensor:
    """2.00-bpw scale-free ternary for W_down: 1 absmean scale per input column (folds into ReLU^2 gain)."""
    scale = w.detach().abs().mean(dim=0, keepdim=True).clamp_min(1e-6)
    q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    deq = q * scale
    return w + (deq - w).detach()


def fake_quant_ternary_head_ste(w: torch.Tensor, head_dim: int) -> torch.Tensor:
    """2.00-bpw per-head absmean ternary for Wq/Wk (head scale cancels identically inside QK-Norm)."""
    out_dim, in_dim = w.shape
    n_h = max(1, out_dim // head_dim)
    h = w.reshape(n_h, head_dim, in_dim)
    scale = h.detach().abs().mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    q = torch.clamp(torch.round(h / scale), -1.0, 1.0)
    deq = (q * scale).reshape(out_dim, in_dim)
    return w + (deq - w).detach()


def fake_quant_act_g32_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-32 symmetric activation fake-quant STE matching N64 per-32 BF8 activation packets."""
    orig = x.shape
    last = orig[-1]
    if last % 32 != 0:
        return x
    g = x.reshape(-1, last // 32, 32)
    max_abs = g.detach().abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(g / scale), -127.0, 127.0)
    deq = (q * scale).reshape(orig)
    return x + (deq - x).detach()


def fake_quant_weight_ste(
    w: torch.Tensor,
    bits: int,
    group_size: int,
    q2_alphabet: str,
    *,
    ternary_mode: str = "g64",
    head_dim: int = 64,
) -> torch.Tensor:
    if bits == 4:
        return fake_quant_q4_0_ste(w, group_size=group_size)
    if bits == 2:
        if q2_alphabet == "ternary3":
            if ternary_mode == "row":
                return fake_quant_ternary_row_ste(w)
            if ternary_mode == "col":
                return fake_quant_ternary_col_ste(w)
            if ternary_mode == "head":
                return fake_quant_ternary_head_ste(w, head_dim=head_dim)
            return fake_quant_q2_ternary_ste(w, group_size=group_size)
        return fake_quant_q2_pareto4_ste(w, group_size=group_size)
    return w


def fake_quant_kv_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-head-position symmetric INT8 STE matching src/lain_arch.c KV cache."""
    max_abs = x.detach().abs().amax(dim=-1, keepdim=True)
    scale = max_abs / 127.0
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(x / safe_scale), -127.0, 127.0)
    deq = q * scale
    return x + (deq - x).detach()


# ---- Building Blocks ----


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).type_as(x) * self.weight.type_as(x)


class QatLoraLinear(nn.Module):
    """Zero-bias linear layer supporting Q4-g32/64, Q2-g64 (Pareto4/Ternary3) STE QAT & LNLR v1 LoRA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        qat_q4: bool = False,
        qat_bits: int = 4,
        qat_group_size: int = 32,
        q2_alphabet: str = "pareto4",
        role: str = "attn",  # "attn" | "ffn" | "shared" | "expert"
        ternary_mode: str = "g64",  # "g64" | "row" | "col" | "head"
        head_dim: int = 64,
        act_bf8_qat: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qat_q4 = qat_q4
        self.qat_bits = qat_bits
        self.qat_group_size = qat_group_size
        self.q2_alphabet = q2_alphabet
        self.role = role
        self.ternary_mode = ternary_mode
        self.head_dim = head_dim
        self.act_bf8_qat = act_bf8_qat
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.lora_rank: int = 0
        self.lora_alpha: float = 0.0
        self.lora_A: nn.Parameter | None = None
        self.lora_B: nn.Parameter | None = None
        self.lora_dropout: nn.Dropout | None = None

    def attach_lora(self, rank: int, alpha: float, dropout: float = 0.05) -> None:
        self.lora_rank = rank
        self.lora_alpha = alpha
        device, dtype = self.weight.device, self.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else None

    def clear_lora(self) -> None:
        self.lora_rank = 0
        self.lora_alpha = 0.0
        self.lora_A = None
        self.lora_B = None
        self.lora_dropout = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_q4 and self.act_bf8_qat:
            x = fake_quant_act_g32_ste(x)
        if self.qat_q4 and self.qat_bits > 0:
            w = fake_quant_weight_ste(
                self.weight,
                self.qat_bits,
                self.qat_group_size,
                self.q2_alphabet,
                ternary_mode=self.ternary_mode,
                head_dim=self.head_dim,
            )
        else:
            w = self.weight
        out = F.linear(x, w)
        if self.lora_A is not None and self.lora_B is not None:
            lx = self.lora_dropout(x) if (self.lora_dropout is not None and self.training) else x
            scale = self.lora_alpha / float(self.lora_rank)
            delta = F.linear(F.linear(lx, self.lora_A), self.lora_B) * scale
            out = out + delta
        return out


def precompute_rope_freqs(seq_len: int, rope_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (idx / float(rope_dim)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [seq_len, rope_dim // 2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Meta/N64 interleaved RoPE on pairs (2i, 2i+1). Supports 50% Partial RoPE when cos.shape[-1]*2 < head_dim."""
    rot_dim = cos.shape[-1] * 2
    if rot_dim == x.shape[-1]:
        x_f = x.float()
        x_even = x_f[..., 0::2]
        x_odd = x_f[..., 1::2]
        c = cos.unsqueeze(0).unsqueeze(0)
        s = sin.unsqueeze(0).unsqueeze(0)
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2).type_as(x)
    x_rot = x[..., :rot_dim].float()
    x_pass = x[..., rot_dim:]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    rot_out = torch.stack((out_even, out_odd), dim=-1).flatten(-2).type_as(x)
    return torch.cat((rot_out, x_pass), dim=-1)


class LainAttention(nn.Module):
    def __init__(self, cfg: LainModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_mul = cfg.n_heads // cfg.n_kv_heads
        self.qat_kv_int8 = cfg.qat_kv_int8
        self.dropout = cfg.dropout
        # 3:1 Hybrid Sliding+Global KV: layers with (idx % period) == (period - 1) are global
        self.is_global_kv = (
            cfg.kv_sliding_window <= 0
            or (layer_idx % max(1, cfg.kv_global_period)) == (max(1, cfg.kv_global_period) - 1)
        )
        self.sliding_window = 0 if self.is_global_kv else cfg.kv_sliding_window
        self.use_value_residual = bool(cfg.value_residual and layer_idx > 0)
        if self.use_value_residual:
            self.v_res_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.v_res_alpha = None

        qkw = dict(
            qat_q4=cfg.qat_q4,
            qat_bits=cfg.qat_bits_attn,
            qat_group_size=cfg.qat_group_size,
            q2_alphabet=cfg.q2_alphabet,
            role="attn",
            act_bf8_qat=cfg.act_bf8_qat,
        )
        qk_qkw = dict(
            qat_q4=cfg.qat_q4,
            qat_bits=(2 if cfg.ternary_qk else cfg.qat_bits_attn),
            qat_group_size=cfg.qat_group_size,
            q2_alphabet=("ternary3" if cfg.ternary_qk else cfg.q2_alphabet),
            role=("attn_qk_t3" if cfg.ternary_qk else "attn"),
            ternary_mode=("head" if cfg.ternary_qk else "g64"),
            head_dim=cfg.head_dim,
            act_bf8_qat=cfg.act_bf8_qat,
        )
        self.wq = QatLoraLinear(cfg.dim, cfg.dim, **qk_qkw)
        self.wk = QatLoraLinear(cfg.dim, cfg.kv_dim, **qk_qkw)
        self.wv = QatLoraLinear(cfg.dim, cfg.kv_dim, **qkw)
        self.wo = QatLoraLinear(cfg.dim, cfg.dim, **qkw)
        self.qk_norm_scalar = bool(cfg.qk_norm_scalar)
        self.rms_eps = cfg.rms_eps
        self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_eps) if (cfg.qk_norm and not cfg.qk_norm_scalar) else None
        self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_eps) if (cfg.qk_norm and not cfg.qk_norm_scalar) else None
        self.qk_temp = nn.Parameter(torch.ones(1, cfg.n_heads, 1, 1, dtype=torch.float32)) if cfg.qk_norm_scalar else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        v0: torch.Tensor | None = None,
        sliding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq, dim = x.shape
        q = self.wq(x).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.wv(x).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm_scalar and self.qk_temp is not None:
            qf = q.float()
            kf = k.float()
            q = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * self.qk_temp).type_as(q)
            k = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)).type_as(k)
        elif self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        v = v_raw
        if self.use_value_residual and v0 is not None and self.v_res_alpha is not None:
            alpha = self.v_res_alpha.clamp(0.0, 1.0).type_as(v)
            v = (1.0 - alpha) * v + alpha * v0

        q = apply_rope_interleaved(q, cos, sin)
        k = apply_rope_interleaved(k, cos, sin)

        if self.qat_kv_int8:
            k = fake_quant_kv_int8_ste(k)
            v = fake_quant_kv_int8_ste(v)

        if self.kv_mul > 1:
            k = k.repeat_interleave(self.kv_mul, dim=1)
            v = v.repeat_interleave(self.kv_mul, dim=1)

        p_drop = self.dropout if self.training else 0.0
        if sliding_mask is not None and self.sliding_window > 0:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=sliding_mask, dropout_p=p_drop, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p_drop, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.wo(y), v_raw


class SwiGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        qat_q4: bool = False,
        qat_bits: int = 4,
        qat_group_size: int = 32,
        q2_alphabet: str = "pareto4",
        role: str = "ffn",
    ):
        super().__init__()
        qkw = dict(qat_q4=qat_q4, qat_bits=qat_bits, qat_group_size=qat_group_size, q2_alphabet=q2_alphabet, role=role)
        self.w1 = QatLoraLinear(dim, hidden_dim, **qkw)
        self.w2 = QatLoraLinear(hidden_dim, dim, **qkw)
        self.w3 = QatLoraLinear(dim, hidden_dim, **qkw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ReLU2FFN(nn.Module):
    """2-matrix ReLU^2 FFN with optional L3 32/64-channel Group-L1 sparsity, top-K_max cap, and Q4 anchor."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        qat_q4: bool = False,
        qat_bits: int = 4,
        qat_group_size: int = 64,
        q2_alphabet: str = "pareto4",
        role: str = "ffn",
        sparse_block_size: int = 0,
        sparse_max_active: int = 0,
        anchor_dim: int = 0,
        anchor_bits: int = 4,
        ternary_scalefree: bool = False,
        act_bf8_qat: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.sparse_block_size = sparse_block_size
        self.sparse_max_active = sparse_max_active
        self.anchor_dim = anchor_dim
        self.ternary_scalefree = bool(ternary_scalefree and qat_bits == 2 and q2_alphabet == "ternary3")
        w1_mode = "row" if self.ternary_scalefree else "g64"
        w2_mode = "col" if self.ternary_scalefree else "g64"
        qkw1 = dict(qat_q4=qat_q4, qat_bits=qat_bits, qat_group_size=qat_group_size, q2_alphabet=q2_alphabet, role=role, ternary_mode=w1_mode, act_bf8_qat=act_bf8_qat)
        qkw2 = dict(qat_q4=qat_q4, qat_bits=qat_bits, qat_group_size=qat_group_size, q2_alphabet=q2_alphabet, role=role, ternary_mode=w2_mode, act_bf8_qat=act_bf8_qat)
        self.w1 = QatLoraLinear(dim, hidden_dim, **qkw1)  # W_up
        self.w2 = QatLoraLinear(hidden_dim, dim, **qkw2)  # W_down
        self.expert_gain = nn.Parameter(torch.ones(hidden_dim, dtype=torch.float32)) if self.ternary_scalefree else None
        if anchor_dim > 0:
            akw = dict(qat_q4=qat_q4, qat_bits=anchor_bits, qat_group_size=qat_group_size, q2_alphabet=q2_alphabet, role="shared", act_bf8_qat=act_bf8_qat)
            self.anchor_w1: QatLoraLinear | None = QatLoraLinear(dim, anchor_dim, **akw)
            self.anchor_w2: QatLoraLinear | None = QatLoraLinear(anchor_dim, dim, **akw)
        else:
            self.anchor_w1 = None
            self.anchor_w2 = None
        self.last_sparsity_loss: torch.Tensor | None = None
        self.last_active_frac: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = F.relu(self.w1(x))
        a = a * a  # ReLU^2
        compiling = torch.compiler.is_compiling() if hasattr(torch, "compiler") else False
        if self.sparse_block_size > 0:
            bs = self.sparse_block_size
            n_blk = self.hidden_dim // bs
            a_blk = a.view(*a.shape[:-1], n_blk, bs)
            # Group-L2 norm per 32/64-channel block (Stage B Group-L1 regularizer)
            bnorm = torch.sqrt(a_blk.float().pow(2).sum(dim=-1) + 1e-12)
            self.last_sparsity_loss = bnorm.mean()
            # Stage C / Inference: deterministic top-K_max block cap matching rsp_q2_g64_idx.S
            if 0 < self.sparse_max_active < n_blk:
                _, top_i = torch.topk(bnorm, k=self.sparse_max_active, dim=-1, largest=True, sorted=False)
                mask = torch.zeros_like(bnorm, dtype=a.dtype)
                mask.scatter_(-1, top_i, 1.0)
                a = (a_blk * mask.unsqueeze(-1)).reshape_as(a)
                if not compiling:
                    with torch.no_grad():
                        self.last_active_frac = float(
                            ((a.view(*a.shape[:-1], n_blk, bs).detach().amax(dim=-1) > 0.0).float().mean().item())
                        )
            elif not compiling:
                with torch.no_grad():
                    self.last_active_frac = float((a_blk.detach().amax(dim=-1) > 0.0).float().mean().item())
        else:
            self.last_sparsity_loss = None
            if not compiling:
                with torch.no_grad():
                    self.last_active_frac = float((a.detach() > 0.0).float().mean().item())
        if self.expert_gain is not None:
            a = a * self.expert_gain.type_as(a)
        out = self.w2(a)
        if self.anchor_w1 is not None and self.anchor_w2 is not None:
            ha = F.relu(self.anchor_w1(x))
            out = out + self.anchor_w2(ha * ha)
        return out


def _make_ffn(
    cfg: LainModelConfig,
    hidden_dim: int,
    *,
    qat_bits: int,
    role: str,
    allow_block_sparse: bool = False,
) -> nn.Module:
    if cfg.ffn_type == "relu2":
        return ReLU2FFN(
            cfg.dim,
            hidden_dim,
            qat_q4=cfg.qat_q4,
            qat_bits=qat_bits,
            qat_group_size=cfg.qat_group_size,
            q2_alphabet=cfg.q2_alphabet,
            role=role,
            sparse_block_size=cfg.sparse_block_size if allow_block_sparse else 0,
            sparse_max_active=cfg.sparse_max_active if allow_block_sparse else 0,
            anchor_dim=(cfg.shared_hidden_dim if (not cfg.is_moe and role == "ffn") else 0),
            anchor_bits=cfg.qat_bits_attn,
            ternary_scalefree=(cfg.ternary_scalefree and role in ("ffn", "expert")),
            act_bf8_qat=cfg.act_bf8_qat,
        )
    return SwiGLU(
        cfg.dim,
        hidden_dim,
        qat_q4=cfg.qat_q4,
        qat_bits=qat_bits,
        qat_group_size=cfg.qat_group_size,
        q2_alphabet=cfg.q2_alphabet,
        role=role,
    )


class RdramMoE(nn.Module):
    """Matches LAIN_ARCH_RDRAM_MOE (L0 SwiGLU Q4 OR L2 Mixed-Bit Q4-Shared + 2.25b ReLU^2 Experts)."""

    def __init__(self, cfg: LainModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.n_experts_active
        self.router_logit_bias = bool(cfg.router_logit_bias)
        self.router_qat_q4 = bool(cfg.router_qat_q4)
        self.qat_q4 = bool(cfg.qat_q4)
        self.qat_group_size = cfg.qat_group_size
        self.router_w = nn.Parameter(torch.empty(cfg.n_experts, cfg.dim))
        nn.init.normal_(self.router_w, mean=0.0, std=0.02)
        self.router_b = nn.Parameter(torch.zeros(cfg.n_experts)) if cfg.router_bias else None
        self.shared = (
            _make_ffn(cfg, cfg.shared_hidden_dim, qat_bits=cfg.qat_bits_attn, role="shared")
            if cfg.shared_hidden_dim > 0
            else None
        )
        self.experts = nn.ModuleList(
            [_make_ffn(cfg, cfg.moe_hidden_dim, qat_bits=cfg.qat_bits_ffn, role="expert") for _ in range(cfg.n_experts)]
        )
        self.register_buffer("expert_load", torch.full((cfg.n_experts,), 1.0 / cfg.n_experts), persistent=False)
        self.last_z_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        flat = x.reshape(-1, dim)
        rw = (
            fake_quant_q4_0_ste(self.router_w, group_size=self.qat_group_size)
            if (self.router_qat_q4 and self.qat_q4)
            else self.router_w
        )
        raw_logits = F.linear(flat.float(), rw.float())
        self.last_z_loss = torch.logsumexp(raw_logits, dim=-1).pow(2).mean()

        if self.router_logit_bias:
            # Fable Idea #4: logit-space bias -> top-K -> softmax ONLY over top-K winning logits!
            sel_scores = raw_logits + self.router_b.float() if self.router_b is not None else raw_logits
            _, top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1, largest=True, sorted=True)
            top_logits = raw_logits.gather(-1, top_idx)
            top_vals = F.softmax(top_logits, dim=-1).type_as(x)
        elif self.router_b is not None:
            # DeepSeek-V3 auxiliary-loss-free selection: biased selection, unbiased gating weights
            sel_scores = F.softmax(raw_logits, dim=-1) + self.router_b.float()
            _, top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1, largest=True, sorted=True)
            unbiased_probs = F.softmax(raw_logits, dim=-1)
            top_vals = unbiased_probs.gather(-1, top_idx)
            top_vals = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).type_as(x)
        else:
            probs = F.softmax(raw_logits, dim=-1)
            top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1, largest=True, sorted=True)
            top_vals = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).type_as(x)

        if self.training:
            counts = F.one_hot(top_idx.reshape(-1), num_classes=self.n_experts).float().sum(dim=0)
            self.expert_load.mul_(0.95).add_(counts / max(1, flat.shape[0] * self.top_k), alpha=0.05)

        out = self.shared(flat) if self.shared is not None else torch.zeros_like(flat)
        e0 = self.experts[0]
        use_fast_batched = (
            flat.shape[0] >= 32
            and isinstance(e0, ReLU2FFN)
            and e0.sparse_block_size == 0
            and e0.anchor_w1 is None
            and all(e.w1.lora_A is None and e.w2.lora_A is None for e in self.experts)
        )
        if use_fast_batched:
            # Zero-sync, zero-graph-break fused TensorCore dispatch:
            # Mathematically identical to per-expert masked dispatch (zero gradients on unselected experts)
            # while eliminating all 100+ GPU->CPU `.any()` / `torch.where()` stalls per forward pass!
            def _q_w(lin: QatLoraLinear) -> torch.Tensor:
                if lin.qat_q4 and lin.qat_bits > 0:
                    return fake_quant_weight_ste(
                        lin.weight,
                        lin.qat_bits,
                        lin.qat_group_size,
                        lin.q2_alphabet,
                        ternary_mode=lin.ternary_mode,
                        head_dim=lin.head_dim,
                    )
                return lin.weight

            w1_cat = torch.cat([_q_w(e.w1) for e in self.experts], dim=0)  # [E*H, D]
            w2_cat = torch.cat([_q_w(e.w2) for e in self.experts], dim=1)  # [D, E*H]
            x_in = fake_quant_act_g32_ste(flat) if (e0.w1.act_bf8_qat and e0.w1.qat_q4) else flat
            h = F.relu(F.linear(x_in, w1_cat))
            a = (h * h).view(flat.shape[0], self.n_experts, e0.hidden_dim)
            if e0.expert_gain is not None:
                gains = torch.stack([e.expert_gain for e in self.experts], dim=0).type_as(a)  # [E, H]
                a = a * gains.unsqueeze(0)
            if e0.w2.act_bf8_qat and e0.w2.qat_q4:
                a = fake_quant_act_g32_ste(a)
            gate_w = torch.zeros(flat.shape[0], self.n_experts, device=flat.device, dtype=a.dtype)
            gate_w.scatter_add_(1, top_idx, top_vals.to(a.dtype))
            a = (a * gate_w.unsqueeze(-1)).reshape(flat.shape[0], -1)
            out = out + F.linear(a, w2_cat).to(out.dtype)
            return out.reshape(bsz, seq, dim)

        for e_idx, expert in enumerate(self.experts):
            mask = top_idx == e_idx
            if not mask.any():
                continue
            tok_pos, slot_pos = torch.where(mask)
            w_e = top_vals[tok_pos, slot_pos].unsqueeze(-1)
            out.index_add_(0, tok_pos, (expert(flat[tok_pos]) * w_e).to(out.dtype))
        return out.reshape(bsz, seq, dim)

    @torch.no_grad()
    def update_router_bias(self, rate: float = 1e-3) -> None:
        if self.router_b is None:
            return
        step_rate = (rate * 10.0) if self.router_logit_bias else rate
        target = 1.0 / float(self.n_experts)
        diff = target - self.expert_load
        self.router_b.add_(torch.sign(diff) * step_rate)


class LainBlock(nn.Module):
    def __init__(self, cfg: LainModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.parallel_attn_ffn = cfg.parallel_attn_ffn
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.rms_eps)
        self.attn = LainAttention(cfg, layer_idx=layer_idx)
        self.ffn_norm = None if cfg.parallel_attn_ffn else RMSNorm(cfg.dim, eps=cfg.rms_eps)
        self.is_moe = cfg.is_moe
        if cfg.is_moe:
            self.moe = RdramMoE(cfg)
            self.ffn = None
        else:
            self.ffn = _make_ffn(cfg, cfg.hidden_dim, qat_bits=cfg.qat_bits_ffn, role="ffn", allow_block_sparse=True)
            self.moe = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        v0: torch.Tensor | None = None,
        sliding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.parallel_attn_ffn:
            h = self.attn_norm(x)
            attn_out, v_raw = self.attn(h, cos, sin, v0=v0, sliding_mask=sliding_mask)
            ffn_out = self.moe(h) if self.is_moe else self.ffn(h)
            return x + attn_out + ffn_out, v_raw
        attn_out, v_raw = self.attn(self.attn_norm(x), cos, sin, v0=v0, sliding_mask=sliding_mask)
        x = x + attn_out
        assert self.ffn_norm is not None
        h = self.ffn_norm(x)
        x = x + (self.moe(h) if self.is_moe else self.ffn(h))
        return x, v_raw


class LainModel(nn.Module):
    def __init__(self, cfg: LainModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        emb_d = cfg.emb_factor_dim if cfg.emb_factor_dim > 0 else cfg.dim
        self.tok_emb = nn.Embedding(cfg.vocab_size, emb_d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.emb_proj: QatLoraLinear | None = (
            QatLoraLinear(
                emb_d,
                cfg.dim,
                qat_q4=cfg.qat_q4,
                qat_bits=cfg.qat_bits_attn,
                qat_group_size=cfg.qat_group_size,
                role="attn",
                act_bf8_qat=cfg.act_bf8_qat,
            )
            if cfg.emb_factor_dim > 0
            else None
        )
        self.layers = nn.ModuleList([LainBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)])
        self.n_unet_skips = (cfg.n_layers // 2) if cfg.unet_skips else 0
        self.unet_skip_weights = (
            nn.Parameter(torch.zeros(self.n_unet_skips, dtype=torch.float32)) if cfg.unet_skips else None
        )
        self.x_resid_weights = (
            nn.Parameter(torch.ones(cfg.n_layers, dtype=torch.float32)) if cfg.x0_residual else None
        )
        self.x0_resid_weights = (
            nn.Parameter(torch.full((cfg.n_layers,), 0.05, dtype=torch.float32)) if cfg.x0_residual else None
        )
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.rms_eps)
        self.wcls = (
            None
            if cfg.tied_emb
            else QatLoraLinear(
                cfg.dim,
                cfg.vocab_size,
                qat_q4=cfg.qat_q4,
                qat_bits=cfg.qat_bits_attn,
                qat_group_size=cfg.qat_group_size,
                role="attn",
            )
        )
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._sliding_mask: torch.Tensor | None = None
        self._sliding_mask_seq: int = 0
        # Scale residual output projections by 1/sqrt(2*n_layers) (GPT-2/Llama stability)
        res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for blk in self.layers:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=res_std)
            if blk.ffn is not None:
                nn.init.normal_(blk.ffn.w2.weight, mean=0.0, std=res_std)
                if getattr(blk.ffn, "anchor_w2", None) is not None:
                    nn.init.normal_(blk.ffn.anchor_w2.weight, mean=0.0, std=res_std)
            elif blk.moe is not None:
                if blk.moe.shared is not None:
                    nn.init.normal_(blk.moe.shared.w2.weight, mean=0.0, std=res_std)
                for exp in blk.moe.experts:
                    nn.init.normal_(exp.w2.weight, mean=0.0, std=res_std)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cos is None or self._rope_cos.shape[0] < seq_len or self._rope_cos.device != device:
            cap = max(seq_len, self.cfg.seq_len)
            self._rope_cos, self._rope_sin = precompute_rope_freqs(cap, self.cfg.rope_dim, self.cfg.rope_theta, device)
        return self._rope_cos[:seq_len], self._rope_sin[:seq_len]

    def _get_sliding_mask(self, seq_len: int, device: torch.device) -> torch.Tensor | None:
        w = self.cfg.kv_sliding_window
        if w <= 0 or seq_len <= w:
            return None
        if self._sliding_mask is None or self._sliding_mask_seq < seq_len or self._sliding_mask.device != device:
            cap = max(seq_len, self.cfg.seq_len)
            q_pos = torch.arange(cap, device=device).unsqueeze(1)
            k_pos = torch.arange(cap, device=device).unsqueeze(0)
            # True where attention is ALLOWED: causal (k <= q) AND within window (q - k < w)
            allowed = (k_pos <= q_pos) & ((q_pos - k_pos) < w)
            self._sliding_mask = allowed
            self._sliding_mask_seq = cap
        return self._sliding_mask[:seq_len, :seq_len]

    def set_qat(self, *, q4: bool, kv_int8: bool) -> None:
        self.cfg.qat_q4 = q4
        self.cfg.qat_kv_int8 = kv_int8
        for mod in self.modules():
            if isinstance(mod, QatLoraLinear):
                mod.qat_q4 = q4
                mod.qat_group_size = self.cfg.qat_group_size
                if mod.role == "attn_qk_t3":
                    mod.q2_alphabet = "ternary3"
                    mod.qat_bits = 2
                elif mod.role in ("attn", "shared"):
                    mod.q2_alphabet = self.cfg.q2_alphabet
                    mod.qat_bits = self.cfg.qat_bits_attn
                else:
                    mod.q2_alphabet = self.cfg.q2_alphabet
                    mod.qat_bits = self.cfg.qat_bits_ffn
            elif isinstance(mod, LainAttention):
                mod.qat_kv_int8 = kv_int8
            elif isinstance(mod, RdramMoE):
                mod.qat_q4 = q4

    def set_sparsity(self, *, l1_weight: float | None = None, max_active: int | None = None) -> None:
        """Dynamically adjust L3 Stage A -> Stage B -> Stage C block-sparsity schedule."""
        if l1_weight is not None:
            self.cfg.sparse_l1_weight = float(l1_weight)
        if max_active is not None:
            self.cfg.sparse_max_active = int(max_active)
            for mod in self.modules():
                if isinstance(mod, ReLU2FFN):
                    mod.sparse_max_active = int(max_active)

    def aux_sparsity_loss(self) -> torch.Tensor:
        """Sum of L3 Group-L1 block-sparsity regularizer across ReLU^2 layers."""
        device = self.tok_emb.weight.device
        if self.cfg.sparse_l1_weight <= 0.0:
            return torch.zeros((), device=device)
        losses = [
            m.last_sparsity_loss
            for m in self.modules()
            if isinstance(m, ReLU2FFN) and m.last_sparsity_loss is not None
        ]
        if not losses:
            return torch.zeros((), device=device)
        return self.cfg.sparse_l1_weight * torch.stack(losses).mean()

    def moe_z_loss(self, weight: float = 1e-4) -> torch.Tensor:
        device = self.tok_emb.weight.device
        if not self.cfg.is_moe or weight <= 0.0:
            return torch.zeros((), device=device)
        zs = [blk.moe.last_z_loss for blk in self.layers if blk.moe is not None and blk.moe.last_z_loss is not None]
        if not zs:
            return torch.zeros((), device=device)
        return weight * torch.stack(zs).mean()

    def moe_health_report(self) -> dict[str, Any]:
        if not self.cfg.is_moe:
            return {}
        mins, maxs = [], []
        for blk in self.layers:
            if blk.moe is not None:
                ld = blk.moe.expert_load.detach().cpu()
                mins.append(float(ld.min().item()))
                maxs.append(float(ld.max().item()))
        lo, hi = min(mins), max(maxs)
        return {"min_share": round(lo, 4), "max_share": round(hi, 4), "healthy": bool(lo >= 0.03 and hi <= 0.30)}

    def block_sparsity_report(self) -> dict[str, float]:
        fracs = [m.last_active_frac for m in self.modules() if isinstance(m, ReLU2FFN)]
        if not fracs:
            return {}
        return {"mean_active_frac": round(sum(fracs) / len(fracs), 4)}

    def attach_lora(self, rank: int, alpha: float, targets: list[str], dropout: float = 0.05) -> int:
        """Freeze base model and attach LNLR v1 LoRA adapters to selected targets."""
        for p in self.parameters():
            p.requires_grad = False
        target_set = {t.strip().lower() for t in targets}
        n_attached = 0
        for blk in self.layers:
            mapping: dict[str, QatLoraLinear] = {
                "q": blk.attn.wq,
                "k": blk.attn.wk,
                "v": blk.attn.wv,
                "o": blk.attn.wo,
            }
            ffn = blk.ffn if blk.ffn is not None else (blk.moe.shared if blk.moe is not None else None)
            if ffn is not None:
                mapping["w1"] = ffn.w1
                mapping["w2"] = ffn.w2
                if hasattr(ffn, "w3"):
                    mapping["w3"] = ffn.w3
            for name, lin in mapping.items():
                if name in target_set:
                    lin.attach_lora(rank=rank, alpha=alpha, dropout=dropout)
                    n_attached += 1
        return n_attached

    def param_count(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))

    def trunk_param_count(self) -> int:
        emb = self.tok_emb.weight.numel() + (self.wcls.weight.numel() if self.wcls is not None else 0)
        return self.param_count() - emb

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, seq = tokens.shape
        cos, sin = self._get_rope(seq, tokens.device)
        sliding_mask = self._get_sliding_mask(seq, tokens.device)
        if self.cfg.qat_q4 and self.cfg.qat_bits_attn > 0:
            emb_w = fake_quant_weight_ste(
                self.tok_emb.weight, self.cfg.qat_bits_attn, self.cfg.qat_group_size, self.cfg.q2_alphabet
            )
        else:
            emb_w = self.tok_emb.weight
        x = F.embedding(tokens, emb_w)
        if self.emb_proj is not None:
            x = self.emb_proj(x)
        x0 = x
        v0: torch.Tensor | None = None
        n_layers = len(self.layers)
        n_skips = self.n_unet_skips
        enc_skips: list[torch.Tensor] = []
        for i, blk in enumerate(self.layers):
            if self.x_resid_weights is not None and self.x0_resid_weights is not None and i > 0:
                x = self.x_resid_weights[i].type_as(x) * x + self.x0_resid_weights[i].type_as(x) * x0
            if self.unet_skip_weights is not None and i >= n_layers - n_skips:
                skip_idx = (n_layers - 1) - i
                x = x + self.unet_skip_weights[skip_idx].type_as(x) * enc_skips[skip_idx]
            if self.unet_skip_weights is not None and i < n_skips:
                enc_skips.append(x)
            x, v_raw = blk(x, cos, sin, v0=v0, sliding_mask=sliding_mask)
            if i == 0 and self.cfg.value_residual:
                v0 = v_raw
        x = self.final_norm(x)
        if self.wcls is not None:
            return self.wcls(x)
        if self.emb_proj is not None:
            proj_w = (
                fake_quant_weight_ste(self.emb_proj.weight, self.cfg.qat_bits_attn, self.cfg.qat_group_size, self.cfg.q2_alphabet)
                if (self.cfg.qat_q4 and self.cfg.qat_bits_attn > 0)
                else self.emb_proj.weight
            )
            h_low = F.linear(x, proj_w.t())
            return F.linear(h_low, emb_w)
        return F.linear(x, emb_w)

    def set_moe_topk(self, k: int) -> None:
        """Dynamically switch active MoE experts per token (used for native Dual-Gear training & eval)."""
        if not self.cfg.is_moe:
            return
        if not (1 <= k <= self.cfg.n_experts):
            raise ValueError(f"invalid MoE top_k={k} for n_experts={self.cfg.n_experts}")
        for blk in self.layers:
            if blk.moe is not None:
                blk.moe.top_k = k

    def update_moe_biases(self, rate: float = 1e-3) -> None:
        if not self.cfg.is_moe:
            return
        for blk in self.layers:
            if blk.moe is not None:
                blk.moe.update_router_bias(rate)

    def export_lnm2_state_dict(self) -> dict[str, torch.Tensor]:
        """Produce exact key names expected by tools/export-lnm2.py --from-torch (v1 & v2)."""
        sd: dict[str, torch.Tensor] = {"tok_emb": self.tok_emb.weight.detach().float().cpu()}
        for i, blk in enumerate(self.layers):
            sd[f"layers.{i}.attn_norm"] = blk.attn_norm.weight.detach().float().cpu()
            sd[f"layers.{i}.wq"] = blk.attn.wq.weight.detach().float().cpu()
            sd[f"layers.{i}.wk"] = blk.attn.wk.weight.detach().float().cpu()
            sd[f"layers.{i}.wv"] = blk.attn.wv.weight.detach().float().cpu()
            sd[f"layers.{i}.wo"] = blk.attn.wo.weight.detach().float().cpu()
            if blk.attn.v_res_alpha is not None:
                sd[f"layers.{i}.v_res_alpha"] = blk.attn.v_res_alpha.detach().float().cpu()
            if blk.attn.q_norm is not None:
                sd[f"layers.{i}.q_norm"] = blk.attn.q_norm.weight.detach().float().cpu()
            if blk.attn.k_norm is not None:
                sd[f"layers.{i}.k_norm"] = blk.attn.k_norm.weight.detach().float().cpu()
            if blk.ffn_norm is not None:
                sd[f"layers.{i}.ffn_norm"] = blk.ffn_norm.weight.detach().float().cpu()
            if not self.cfg.is_moe:
                assert blk.ffn is not None
                sd[f"layers.{i}.w1"] = blk.ffn.w1.weight.detach().float().cpu()
                sd[f"layers.{i}.w2"] = blk.ffn.w2.weight.detach().float().cpu()
                if hasattr(blk.ffn, "w3"):
                    sd[f"layers.{i}.w3"] = blk.ffn.w3.weight.detach().float().cpu()
                if getattr(blk.ffn, "anchor_w1", None) is not None and getattr(blk.ffn, "anchor_w2", None) is not None:
                    sd[f"layers.{i}.anchor.w1"] = blk.ffn.anchor_w1.weight.detach().float().cpu()
                    sd[f"layers.{i}.anchor.w2"] = blk.ffn.anchor_w2.weight.detach().float().cpu()
            else:
                assert blk.moe is not None
                sd[f"layers.{i}.router_w"] = blk.moe.router_w.detach().float().cpu()
                if blk.moe.router_b is not None:
                    sd[f"layers.{i}.router_b"] = blk.moe.router_b.detach().float().cpu()
                if blk.moe.shared is not None:
                    sd[f"layers.{i}.shared.w1"] = blk.moe.shared.w1.weight.detach().float().cpu()
                    sd[f"layers.{i}.shared.w2"] = blk.moe.shared.w2.weight.detach().float().cpu()
                    if hasattr(blk.moe.shared, "w3"):
                        sd[f"layers.{i}.shared.w3"] = blk.moe.shared.w3.weight.detach().float().cpu()
                for e, exp in enumerate(blk.moe.experts):
                    sd[f"layers.{i}.experts.{e}.w1"] = exp.w1.weight.detach().float().cpu()
                    sd[f"layers.{i}.experts.{e}.w2"] = exp.w2.weight.detach().float().cpu()
                    if hasattr(exp, "w3"):
                        sd[f"layers.{i}.experts.{e}.w3"] = exp.w3.weight.detach().float().cpu()
        sd["final_norm"] = self.final_norm.weight.detach().float().cpu()
        if self.unet_skip_weights is not None:
            sd["unet_skip_weights"] = self.unet_skip_weights.detach().float().cpu()
        if self.x_resid_weights is not None:
            sd["x_resid_weights"] = self.x_resid_weights.detach().float().cpu()
        if self.x0_resid_weights is not None:
            sd["x0_resid_weights"] = self.x0_resid_weights.detach().float().cpu()
        if self.wcls is not None:
            sd["wcls"] = self.wcls.weight.detach().float().cpu()
        return sd

    def export_lnlr_state_dict(self) -> dict[str, torch.Tensor]:
        """Produce exact key names expected by tools/export-lnlr.py."""
        sd: dict[str, torch.Tensor] = {}
        for i, blk in enumerate(self.layers):
            mapping: dict[str, QatLoraLinear] = {
                "q": blk.attn.wq, "k": blk.attn.wk, "v": blk.attn.wv, "o": blk.attn.wo,
            }
            ffn = blk.ffn if blk.ffn is not None else (blk.moe.shared if blk.moe is not None else None)
            if ffn is not None:
                mapping["w1"] = ffn.w1
                mapping["w2"] = ffn.w2
                if hasattr(ffn, "w3"):
                    mapping["w3"] = ffn.w3
            for name, lin in mapping.items():
                if lin.lora_A is not None and lin.lora_B is not None:
                    sd[f"layers.{i}.{name}.lora_A"] = lin.lora_A.detach().float().cpu()
                    sd[f"layers.{i}.{name}.lora_B"] = lin.lora_B.detach().float().cpu()
        return sd

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_ids: tuple[int, ...] = (1, 5),
    ) -> list[int]:
        self.eval()
        device = self.tok_emb.weight.device
        seq = list(prompt_ids)
        out: list[int] = []
        for _ in range(max_new_tokens):
            ctx = seq[-self.cfg.seq_len :]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self(inp)[0, -1, :].float()
            if temperature <= 0.0:
                nxt = int(logits.argmax().item())
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_i = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    mask = cdf - sorted_p > top_p
                    sorted_p[mask] = 0.0
                    sorted_p /= sorted_p.sum().clamp_min(1e-9)
                    nxt = int(sorted_i[torch.multinomial(sorted_p, 1)].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())
            out.append(nxt)
            seq.append(nxt)
            if nxt in stop_ids:
                break
        return out


def save_checkpoint(path: Any, model: LainModel, optimizer: Any = None, extra: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {
        "config": asdict(model.cfg),
        "lnm2_config": model.cfg.to_lnm2_json(),
        "model_state": model.state_dict(),
        "lnm2_state": model.export_lnm2_state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if extra:
        payload["meta"] = extra
    torch.save(payload, path)


def load_checkpoint(path: Any, device: str | torch.device = "cpu") -> tuple[LainModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = LainModelConfig(**ckpt["config"])
    model = LainModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model, ckpt
