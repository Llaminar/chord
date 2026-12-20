# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Thin CLI facade for Chord v8.0 Matched-Budget Backbone-vs-Vocab Allocation & LRS Vocab (`VAS01`–`VAS10`)."""

from __future__ import annotations

import os

# AGENTS.md Rule 5 (#1361/#1372 B14): enforce cuBLAS Ozaki FP64 Tensor-Core emulation BEFORE importing torch!
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from chord_v80.minimax_vocab.config import CANONICAL_DOMAINS_V80  # noqa: E402
from chord_v80.minimax_vocab.taxonomy import build_vocab_taxonomy_v80  # noqa: E402
from chord_v80.vocab_allocation.ledgers import (  # noqa: E402
    AllocationPointSpecV80,
    verify_vas_lean_ledgers_v80,
)
from chord_v80.vocab_allocation.sweep_pipeline import (  # noqa: E402
    run_live_hf_vocab_allocation_v80,
    run_vocab_allocation_sweep_v80,
    save_strict_rfc8259_json_v80,
)


class _SyntheticSwiGluLayer(nn.Module):
    def __init__(self, d_model: int, inter: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, inter, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        g = torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
        return x + self.mlp.down_proj(g)


class _SyntheticCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, inter: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_SyntheticSwiGluLayer(d_model, inter) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

        def _inner_fwd(
            input_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> tuple[torch.Tensor]:
            _ = (use_cache, return_dict)
            x = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            for layer in self.model.layers:
                x = layer(x)
            return (x,)

        self.model.forward = _inner_fwd  # type: ignore[method-assign]

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        (h,) = self.model(input_ids=input_ids, use_cache=use_cache)
        return self.lm_head(h)


def _run_synthetic_verification(device: str, *, is_smoke: bool) -> dict[str, Any]:
    dev = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(20260801)
    v_sz, d_m, inter, g_sz = 128, 32, 64, 16
    model = _SyntheticCausalLM(vocab_size=v_sz, d_model=d_m, inter=inter, n_layers=2).to(dev).eval()
    tokens = [
        f"tok_{i}" if i < 80 else (f"мир_{i}" if i < 96 else (f"عرب_{i}" if i < 112 else f"漢字_{i}"))
        for i in range(v_sz)
    ]
    tax = build_vocab_taxonomy_v80(v_sz, token_strings=tokens, device=dev)
    cal_b = {
        dom: [torch.randint(0, v_sz, (2, 16), dtype=torch.int64) for _ in range(2)]
        for dom in CANONICAL_DOMAINS_V80
    }
    eval_b = {
        dom: [torch.randint(0, v_sz, (2, 16), dtype=torch.int64)]
        for dom in CANONICAL_DOMAINS_V80
    }
    grid = (
        AllocationPointSpecV80("Syn_A", 1, 2048, 4096, 0.125, 0.50, 8, 256, 32, 8, 192, False),
        AllocationPointSpecV80("Syn_B", 2, 3072, 6144, 0.250, 0.25, 16, 128, 48, 12, 128, False),
        AllocationPointSpecV80("Syn_C", 3, 4096, 8192, 0.375, 0.00, 24, 64, 64, 16, 64, True),
    )
    modes = ("lowrank_only", "lrs_csr", "lrs_hybrid", "exact") if not is_smoke else ("lrs_csr", "lrs_hybrid")
    rep = run_vocab_allocation_sweep_v80(
        model, cal_b, eval_b, tax, grid,
        vocab_modes=modes, group_size=g_sz, chunk_v=32, row_tile=32,
        latency_batch_tokens=32, latency_iters=2, seeds=(20260801,),
        model_id="synthetic_swiglu_v80", synthetic_verification_only=True,
    )
    rep["passed"] = bool(rep["lean_vas_ledger_verified"]["verified"]) and len(rep["allocation_sweep"]) == len(grid)
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 Vocab Allocation & Low-Rank-Sparse Vocab CLI (VAS01-VAS10)."
    )
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--self-test", action="store_true", help="Run synthetic verification suite (CPU/CUDA).")
    mode_grp.add_argument("--smoke", action="store_true", help="Run compact synthetic smoke sweep (CPU/CUDA).")
    mode_grp.add_argument(
        "--live-hf", action="store_true", help="Run live HF matched-budget sweep (CUDA required; fail-closed on CPU)."
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="HF model id for --live-hf.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="Execution device.")
    parser.add_argument("--corpus-jsonl", default=None, help="Optional real 5-domain JSONL manifest.")
    parser.add_argument(
        "--vocab-modes", default="lowrank_only,lrs_csr,lrs_hybrid,exact", help="Comma-separated vocab modes."
    )
    parser.add_argument("--arms", default=None, help="Optional comma-separated allocation arm names.")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--cal-tokens-per-domain", type=int, default=8192)
    parser.add_argument("--eval-tokens-per-domain", type=int, default=4096)
    parser.add_argument("--chunk-v", type=int, default=16384)
    parser.add_argument("--output-json", default=None, help="Optional path for strict RFC-8259 JSON report.")
    args = parser.parse_args(argv)

    if args.self_test or args.smoke:
        _ = verify_vas_lean_ledgers_v80(verify_hashes=True)
        res = _run_synthetic_verification(args.device, is_smoke=bool(args.smoke))
        if args.output_json:
            save_strict_rfc8259_json_v80(args.output_json, res)
        summary = {"passed": res["passed"], "synthetic_verification_only": True, "arms": len(res["allocation_sweep"])}
        print(json.dumps(summary, allow_nan=False))
        return 0 if res["passed"] else 1

    if args.device != "cuda" or not torch.cuda.is_available():
        print(
            "ERROR: AGENTS.md Rule 1 CPU fail-closed — --live-hf requires a physical CUDA GPU.",
            file=sys.stderr,
        )
        return 1

    modes = tuple(m.strip() for m in str(args.vocab_modes).split(",") if m.strip())
    arm_names = None if args.arms is None else tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
    rep = run_live_hf_vocab_allocation_v80(
        args.model,
        device=args.device,
        corpus_jsonl=args.corpus_jsonl,
        vocab_modes=modes,
        seq_len=args.seq_len,
        cal_tokens_per_domain=args.cal_tokens_per_domain,
        eval_tokens_per_domain=args.eval_tokens_per_domain,
        chunk_v=args.chunk_v,
        output_json=args.output_json,
        arm_names=arm_names,
    )
    print(json.dumps({"ok": True, "model": args.model, "arms": len(rep["allocation_sweep"])}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
