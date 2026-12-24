# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fast Triton Bit-Plane SwiGLU Competency Runner (`MMLU-400`, `ARC-Challenge-1172`, `GSM8K-200`).

Evaluates zero-data, zero-backprop Split-Nibble Bit-Plane SwiGLU (Lean Module #65) on any
UniversalHub SwiGLU causal LM using the canonical ``chord_v80.competency_eval`` datasets,
graders, KV-cached ``dense_bridge_decode`` backend, paired McNemar statistics, and strict
RFC-8259 provenance.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    SyntheticByteTokenizerV80,
    resolve_decode_backend_v80,
)
from chord_v80.competency_eval.hf_loaders import (
    load_arc_challenge_dataset_v80,
    load_gsm8k_dataset_v80,
    load_hf_model_and_tokenizer_v80,
    load_mmlu_dataset_v80,
)
from chord_v80.competency_eval.math_eval import evaluate_gsm8k_v80, make_smoke_math_problems_v80
from chord_v80.competency_eval.mc_eval import MultipleChoiceItemV80, evaluate_multiple_choice_v80
from chord_v80.competency_eval.stats_and_gates import compute_paired_binary_summary_v80
from chord_v80.hub.provenance import build_run_provenance_v80, validate_run_provenance_v80
from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import (
    BitPlaneSwiGLUConfigV80,
    transpile_dense_to_bitplane_swiglu_v80,
)
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    DEFAULT_QWEN25_7B_MODEL_ID_V80,
    DEFAULT_QWEN25_7B_REV_V80,
)
from chord_v80.qwen25_7b_moe_transpile.eval_and_runner import (
    check_ozaki_fp64_env_v80,
    write_strict_json_v80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

__all__ = [
    "BITPLANE_COMPETENCY_ARMS_V80",
    "BITPLANE_COMPETENCY_PILLARS_V80",
    "BITPLANE_COMPETENCY_SCHEMA_V80",
    "QWEN25_7B_ARCHIVED_DENSE_BASELINES_V80",
    "build_bitplane_competency_parser_v80",
    "main",
    "resolve_bitplane_arm_configs_v80",
    "run_bitplane_competency_suite_v80",
]

BITPLANE_COMPETENCY_SCHEMA_V80: str = "chord_v80_step1_bitplane_competency_v2"
BITPLANE_COMPETENCY_PILLARS_V80: tuple[str, ...] = ("mmlu", "arc_challenge", "gsm8k")
BITPLANE_COMPETENCY_ARMS_V80: dict[str, tuple[str, float, str]] = {
    "bp_fullint8_hist_p0.50": ("full_int8", 0.50, "hist_512"),
    "bp_fullint8_hist_p0.34": ("full_int8", 0.34, "hist_512"),
    "bp_signed_hist_p0.50": ("signed", 0.50, "hist_512"),
    "bp_signed_hist_p0.34": ("signed", 0.34, "hist_512"),
    "bp_fullint8_exact_p0.50": ("full_int8", 0.50, "exact_topk"),
    "bp_fullint8_exact_p0.34": ("full_int8", 0.34, "exact_topk"),
}

# Canonical archived live L4 Dense BF16 baselines for Qwen/Qwen2.5-7B-Instruct (optional --skip-dense).
QWEN25_7B_ARCHIVED_DENSE_BASELINES_V80: dict[str, dict[str, Any]] = {
    "mmlu": {
        "num_correct": 296,
        "num_items": 400,
        "accuracy": 296.0 / 400.0,
        "artifact": "benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m64_mmlu400.json",
    },
    "arc_challenge": {
        "num_correct": 625,
        "num_items": 1172,
        "accuracy": 625.0 / 1172.0,
        "artifact": "benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m64_arc_challenge.json",
    },
    "gsm8k": {
        "num_correct": 160,
        "num_problems": 200,
        "accuracy": 160.0 / 200.0,
        "artifact": "benchmarks/v7_0_transport/l4_v80_qwen25_7b_p1_m64_gsm8k.json",
    },
}


def resolve_bitplane_arm_configs_v80(
    arm_names: Sequence[str],
    *,
    group_size: int = 128,
    triton_max_batch: int = 32,
) -> list[tuple[str, BitPlaneSwiGLUConfigV80]]:
    """Resolve named Bit-Plane arms into validated ``BitPlaneSwiGLUConfigV80`` specs."""
    if not arm_names:
        raise ValueError("At least one Bit-Plane arm must be requested")
    out: list[tuple[str, BitPlaneSwiGLUConfigV80]] = []
    for raw in arm_names:
        name = str(raw).strip()
        if name not in BITPLANE_COMPETENCY_ARMS_V80:
            raise ValueError(f"Unknown Bit-Plane arm {name!r}; expected one of {sorted(BITPLANE_COMPETENCY_ARMS_V80)}")
        scheme, frac, selector = BITPLANE_COMPETENCY_ARMS_V80[name]
        cfg = BitPlaneSwiGLUConfigV80(
            scheme=scheme,
            active_frac=frac,
            selector=selector,
            group_size=int(group_size),
            triton_max_batch=int(triton_max_batch),
        )
        cfg.validate()
        out.append((name, cfg))
    return out


def _parse_csv_list_v80(raw: str) -> list[str]:
    return [tok.strip() for tok in str(raw).split(",") if tok.strip()]


def _validate_pillars_v80(pillars: Sequence[str]) -> list[str]:
    if not pillars:
        raise ValueError("At least one benchmark pillar must be requested")
    out: list[str] = []
    for p in pillars:
        key = str(p).strip().lower()
        if key not in BITPLANE_COMPETENCY_PILLARS_V80:
            raise ValueError(f"Unknown pillar {p!r}; expected one of {BITPLANE_COMPETENCY_PILLARS_V80}")
        if key not in out:
            out.append(key)
    return out


def _empty_device_cache_v80(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _eval_pillars_for_model_v80(
    model: Any,
    tok: Any,
    *,
    pillars: Sequence[str],
    mmlu_items: Sequence[MultipleChoiceItemV80],
    arc_items: Sequence[MultipleChoiceItemV80],
    gsm_items: Sequence[Any],
    tag: str,
    dev: torch.device,
    batch_size: int,
    gsm_max_new: int,
    pad_id: int,
    vocab_chunk: int,
    backend: Any,
) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}
    if "mmlu" in pillars:
        t0 = time.perf_counter()
        mm = evaluate_multiple_choice_v80(
            model, tok, mmlu_items, benchmark_name="mmlu", score_choices_fn=backend.score_choices_fn,
            batch_size=batch_size, length_normalize=False, device=dev, pad_token_id=pad_id,
            vocab_chunk_size=vocab_chunk,
        )
        res["mmlu"] = mm
        print(
            f"[BP_COMP] {tag:22s} | MMLU={mm['num_correct']}/{mm['num_items']} "
            f"({100.0 * mm['accuracy']:.2f}%) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    if "arc_challenge" in pillars:
        t0 = time.perf_counter()
        ar = evaluate_multiple_choice_v80(
            model, tok, arc_items, benchmark_name="arc_challenge", score_choices_fn=backend.score_choices_fn,
            batch_size=batch_size, length_normalize=True, device=dev, pad_token_id=pad_id,
            vocab_chunk_size=vocab_chunk,
        )
        res["arc_challenge"] = ar
        print(
            f"[BP_COMP] {tag:22s} | ARC-C={ar['num_correct']}/{ar['num_items']} "
            f"({100.0 * ar['accuracy']:.2f}%) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    if "gsm8k" in pillars:
        t0 = time.perf_counter()
        gm = evaluate_gsm8k_v80(
            model, tok, gsm_items, generate_fn=backend.generate_fn, batch_size=batch_size,
            max_new_tokens=gsm_max_new, device=dev, pad_token_id=pad_id, vocab_chunk_size=vocab_chunk,
        )
        res["gsm8k"] = gm
        print(
            f"[BP_COMP] {tag:22s} | GSM8K={gm['num_correct']}/{gm['num_problems']} "
            f"({100.0 * gm['accuracy']:.2f}%) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return res


def _summarize_pillar_vs_dense_v80(
    pillar: str,
    arm_metrics: dict[str, Any],
    dense_metrics: dict[str, Any],
    dense_outcomes: list[bool] | None,
) -> dict[str, Any]:
    paired = (
        compute_paired_binary_summary_v80(dense_outcomes, [bool(x) for x in arm_metrics["outcomes"]])
        if dense_outcomes is not None
        else None
    )
    n_key = "num_problems" if pillar == "gsm8k" else "num_items"
    arm_acc = float(arm_metrics["accuracy"])
    dense_acc = float(dense_metrics["accuracy"])
    ret_pct = (
        100.0 * float(paired["retention_ratio"] or 0.0)
        if paired is not None
        else (100.0 * arm_acc / dense_acc if dense_acc > 0.0 else 0.0)
    )
    out: dict[str, Any] = {
        "accuracy": arm_acc,
        "num_correct": int(arm_metrics["num_correct"]),
        n_key: int(arm_metrics[n_key]),
        "dense_accuracy": dense_acc,
        "delta_pp": 100.0 * (arm_acc - dense_acc),
        "retention_pct": ret_pct,
        "elapsed_sec": float(arm_metrics.get("elapsed_sec", 0.0)),
        "paired_vs_dense": paired,
    }
    for extra_k in ("by_category", "extraction_rate", "decode_ms_total", "prefill_ms_total"):
        if extra_k in arm_metrics:
            out[extra_k] = arm_metrics[extra_k]
    return out


def _build_smoke_suite_v80(
    dev: torch.device, dt: torch.dtype
) -> tuple[Any, Any, list[MultipleChoiceItemV80], list[MultipleChoiceItemV80], list[Any]]:
    m_cfg = MiniQwen2ConfigV80(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    model = build_mini_qwen2_v80(m_cfg, device=dev, dtype=dt, seed=20260880)
    tok = SyntheticByteTokenizerV80()
    mmlu_items = [
        MultipleChoiceItemV80("sm_mmlu/0", "mmlu", "Q1: 1+1=?", (" 2", " 3", " 4", " 5"), 0, "math", "STEM"),
        MultipleChoiceItemV80("sm_mmlu/1", "mmlu", "Q2: 2+2=?", (" 3", " 4", " 5", " 6"), 1, "math", "STEM"),
    ]
    arc_items = [
        MultipleChoiceItemV80(
            "sm_arc/0", "arc_challenge", "Q: Sky color?\nAnswer:", (" blue", " green"), 0, "sci", "STEM"
        ),
        MultipleChoiceItemV80(
            "sm_arc/1", "arc_challenge", "Q: Ice state?\nAnswer:", (" gas", " solid"), 1, "sci", "STEM"
        ),
    ]
    gsm_items, _ = make_smoke_math_problems_v80()
    return model, tok, mmlu_items, arc_items, gsm_items


def run_bitplane_competency_suite_v80(
    *,
    smoke: bool = False,
    model_id: str = DEFAULT_QWEN25_7B_MODEL_ID_V80,
    revision: str = DEFAULT_QWEN25_7B_REV_V80,
    device: str = "cpu",
    dtype_str: str = "bfloat16",
    pillars: Sequence[str] = BITPLANE_COMPETENCY_PILLARS_V80,
    arms: Sequence[str] = ("bp_fullint8_hist_p0.50", "bp_fullint8_hist_p0.34"),
    mmlu_items_n: int = 400,
    arc_items_n: int = 1172,
    gsm8k_items_n: int = 200,
    batch_size: int = 16,
    triton_max_batch: int = 32,
    group_size: int = 128,
    gsm8k_max_new_tokens: int = 512,
    skip_dense: bool = False,
    out_json: str | Path | None = None,
    hf_loader_fn: Callable[..., tuple[Any, Any, str]] | None = None,
    dataset_loaders: dict[str, Callable[..., list[Any]]] | None = None,
) -> dict[str, Any]:
    """Run Bit-Plane SwiGLU competency suite across MMLU, ARC-Challenge & GSM8K with strict provenance."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    if not smoke and dev.type != "cuda":
        raise RuntimeError(f"--live-hf requires a CUDA device (got {device!r}); CPU execution fails closed")

    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32, "float64": torch.float64}
    if str(dtype_str) not in dt_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected one of {sorted(dt_map)}")
    dt = dt_map[str(dtype_str)]

    pillars_norm = _validate_pillars_v80(pillars)
    eff_gs = min(int(group_size), 16) if smoke else int(group_size)
    arm_specs = resolve_bitplane_arm_configs_v80(arms, group_size=eff_gs, triton_max_batch=int(triton_max_batch))
    ds_revs: dict[str, str] = {}

    if smoke:
        model, tok, mmlu_items, arc_items, gsm_items = _build_smoke_suite_v80(dev, dt)
        resolved_model_id, resolved_rev = "mini_qwen2_bitplane_competency_smoke", "synthetic"
        eff_bsz, eff_gsm_new, vocab_chunk = min(2, max(1, int(batch_size))), 8, 128
    else:
        loader = hf_loader_fn if hf_loader_fn is not None else load_hf_model_and_tokenizer_v80
        model, tok, resolved_rev = loader(
            str(model_id), model_revision=str(revision), device=str(dev), dtype_str=str(dtype_str)
        )
        dloaders = dataset_loaders or {}
        mmlu_ld = dloaders.get("mmlu", load_mmlu_dataset_v80)
        arc_ld = dloaders.get("arc_challenge", load_arc_challenge_dataset_v80)
        gsm_ld = dloaders.get("gsm8k", load_gsm8k_dataset_v80)
        mmlu_items = mmlu_ld(max_items=int(mmlu_items_n), revisions_out=ds_revs) if "mmlu" in pillars_norm else []
        arc_items = arc_ld(max_items=int(arc_items_n), revisions_out=ds_revs) if "arc_challenge" in pillars_norm else []
        gsm_items = gsm_ld(max_problems=int(gsm8k_items_n), revisions_out=ds_revs) if "gsm8k" in pillars_norm else []
        resolved_model_id = str(model_id)
        eff_bsz, eff_gsm_new, vocab_chunk = int(batch_size), int(gsm8k_max_new_tokens), 4096

    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", 0) or 0)
    backend = resolve_decode_backend_v80(require_live=(not smoke and dev.type == "cuda"))

    if skip_dense:
        dense_source = "archived_baseline"
        dense_res = {p: dict(QWEN25_7B_ARCHIVED_DENSE_BASELINES_V80[p]) for p in pillars_norm}
        dense_outcomes: dict[str, list[bool] | None] = {p: None for p in pillars_norm}
    else:
        dense_source = "live_eval"
        dense_raw = _eval_pillars_for_model_v80(
            model, tok, pillars=pillars_norm, mmlu_items=mmlu_items, arc_items=arc_items, gsm_items=gsm_items,
            tag="dense_reference", dev=dev, batch_size=eff_bsz, gsm_max_new=eff_gsm_new,
            pad_id=pad_id, vocab_chunk=vocab_chunk, backend=backend,
        )
        dense_outcomes = {p: [bool(x) for x in dense_raw[p]["outcomes"]] for p in pillars_norm}
        dense_res = {p: {k: v for k, v in dense_raw[p].items() if k != "outcomes"} for p in pillars_norm}

    arms_out: list[dict[str, Any]] = []
    for arm_name, bp_cfg in arm_specs:
        t_arm = time.perf_counter()
        with transpile_dense_to_bitplane_swiglu_v80(model, bp_cfg) as hdl:
            _empty_device_cache_v80(dev)
            alloc_gb = (
                float(torch.cuda.memory_allocated(dev)) / (1024.0**3)
                if (dev.type == "cuda" and torch.cuda.is_available())
                else 0.0
            )
            arm_raw = _eval_pillars_for_model_v80(
                model, tok, pillars=pillars_norm, mmlu_items=mmlu_items, arc_items=arc_items, gsm_items=gsm_items,
                tag=arm_name, dev=dev, batch_size=eff_bsz, gsm_max_new=eff_gsm_new,
                pad_id=pad_id, vocab_chunk=vocab_chunk, backend=backend,
            )
            pillar_reports = {
                p: _summarize_pillar_vs_dense_v80(p, arm_raw[p], dense_res[p], dense_outcomes[p])
                for p in pillars_norm
            }
            arms_out.append(
                {
                    "arm": arm_name,
                    "transpile_summary": hdl.summary_dict(),
                    "allocated_vram_gb": alloc_gb,
                    "pillars": pillar_reports,
                    "wall_seconds": time.perf_counter() - t_arm,
                }
            )
        _empty_device_cache_v80(dev)

    prov = build_run_provenance_v80(
        source_paths=(Path(__file__).resolve(),),
        model_id=resolved_model_id,
        model_revision=resolved_rev,
        entrypoint="chord_v80.qwen25_7b_moe_transpile.bitplane_competency_runner",
        seeds={"bitplane_competency_seed": 20260880},
        extra={
            "smoke": bool(smoke),
            "pillars": pillars_norm,
            "arms": [a for a, _ in arm_specs],
            "dense_source": dense_source,
            "dataset_revisions": ds_revs,
            "device": str(dev),
            "dtype": str(dtype_str),
        },
        probe_packages=(dev.type == "cuda"),
    )
    validate_run_provenance_v80(prov)

    payload: dict[str, Any] = {
        "schema_version": BITPLANE_COMPETENCY_SCHEMA_V80,
        "ok": True,
        "synthetic_verification_only": bool(smoke),
        "backend": backend.name,
        "model_id": resolved_model_id,
        "resolved_revision": resolved_rev,
        "pillars_requested": pillars_norm,
        "dense_source": dense_source,
        "dense_reference": dense_res,
        "arms": arms_out,
        "dataset_revisions": ds_revs,
        "ozaki_env": check_ozaki_fp64_env_v80(),
        "wall_seconds": time.perf_counter() - t0,
        "provenance": prov,
    }
    if out_json is not None:
        write_strict_json_v80(Path(out_json), payload)
    return payload


def build_bitplane_competency_parser_v80() -> argparse.ArgumentParser:
    """Build strict CLI parser for fast Triton Bit-Plane SwiGLU downstream competency evaluation."""
    p = argparse.ArgumentParser(
        prog="chord_v80.qwen25_7b_moe_transpile.bitplane_competency_runner",
        description="Fast Batched-Triton Bit-Plane SwiGLU Competency Suite (MMLU-400, ARC-Challenge-1172, GSM8K-200).",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run synthetic MiniQwen2 competency smoke test.")
    mode.add_argument("--live-hf", action="store_true", help="Run live HuggingFace CUDA competency suite.")
    p.add_argument("--model-id", default=DEFAULT_QWEN25_7B_MODEL_ID_V80)
    p.add_argument("--revision", default=DEFAULT_QWEN25_7B_REV_V80)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32", "float64"))
    p.add_argument("--pillars", default="mmlu,arc_challenge,gsm8k", help="CSV of pillars to evaluate.")
    p.add_argument("--arms", default="bp_fullint8_hist_p0.50,bp_fullint8_hist_p0.34", help="CSV of Bit-Plane arms.")
    p.add_argument("--mmlu-items", type=int, default=400)
    p.add_argument("--arc-items", type=int, default=1172)
    p.add_argument("--gsm8k-items", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--triton-max-batch", type=int, default=32)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--gsm8k-max-new-tokens", type=int, default=512)
    p.add_argument("--skip-dense", action="store_true", help="Reuse canonical archived Dense BF16 baselines.")
    p.add_argument("--out-json", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on fail-closed errors."""
    args = build_bitplane_competency_parser_v80().parse_args(list(argv) if argv is not None else None)
    try:
        res = run_bitplane_competency_suite_v80(
            smoke=bool(args.smoke),
            model_id=str(args.model_id),
            revision=str(args.revision),
            device=str(args.device),
            dtype_str=str(args.dtype),
            pillars=_parse_csv_list_v80(args.pillars),
            arms=_parse_csv_list_v80(args.arms),
            mmlu_items_n=int(args.mmlu_items),
            arc_items_n=int(args.arc_items),
            gsm8k_items_n=int(args.gsm8k_items),
            batch_size=int(args.batch_size),
            triton_max_batch=int(args.triton_max_batch),
            group_size=int(args.group_size),
            gsm8k_max_new_tokens=int(args.gsm8k_max_new_tokens),
            skip_dense=bool(args.skip_dense),
            out_json=args.out_json,
        )
        print(json.dumps({"ok": res["ok"], "arms": len(res["arms"]), "wall_seconds": res["wall_seconds"]}, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
