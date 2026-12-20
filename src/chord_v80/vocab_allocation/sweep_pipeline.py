# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Matched-budget backbone-vs-vocab sweep + `D_interaction` + `VAS02` + live HF runner (`VAS01`–`VAS10`)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.triton_design_d import clear_cuda_graph_cache_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.minimax_vocab.config import NUM_FREQ_DECILES_V80
from chord_v80.minimax_vocab.four_arm_gates import _get_embed_and_head_refs_v80
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80, build_vocab_taxonomy_v80
from chord_v80.vocab_allocation.backbone_obs import (
    collect_swiglu_grams_gpu_v80,
    compile_global_group_obs_backbone_v80,
    discover_swiglu_mlps_v80,
    restore_swiglu_backbone_v80,
    snapshot_swiglu_backbone_v80,
)
from chord_v80.vocab_allocation.corpus_eval import (
    collect_vocab_row_weights_gpu_v80,
    collect_vocab_token_counts_gpu_v80,
    evaluate_model_5domain_gpu_v80,
    extract_teacher_lm_head_v80,
    load_real_5domain_disjoint_corpora_v80,
    pack_5domain_splits_v80,
)
from chord_v80.vocab_allocation.ledgers import (
    QWEN35_0P8B_HIDDEN_SIZE_V80,
    QWEN35_0P8B_VOCAB_SIZE_V80,
    VOCAB_ALLOCATION_SCHEMA_V80,
    AllocationPointSpecV80,
    _check_int,
    build_qwen35_0p8b_allocation_grid_v80,
    compute_component_interaction_v80,
    fit_convex_allocation_curve_v80,
    verify_vas_lean_ledgers_v80,
)
from chord_v80.vocab_allocation.lrs_compiler import (
    benchmark_lrs_latency_gpu_v80,
    compile_lrs_vocab_gpu_v80,
)
from chord_v80.vocab_allocation.triton_lrs_kernels import clear_lrs_cuda_graph_cache_v80


def _release_device_graph_caches_v80(dev: torch.device) -> None:
    """Release cached Cholesky + LRS CUDA Graphs and free unused CUDA allocator blocks."""
    clear_cuda_graph_cache_v80()
    clear_lrs_cuda_graph_cache_v80()
    if dev.type == "cuda" and not _is_fake_mode_active() and torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_strict_rfc8259_json_v80(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write strict RFC-8259 JSON (``allow_nan=False``)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.write("\n")
        os.replace(tmp_name, out_p)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_p


def _compute_per_domain_interactions_v80(
    teacher_eval: Mapping[str, Any],
    backbone_eval: Mapping[str, Any],
    vocab_eval: Mapping[str, Any],
    combined_eval: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact ``VAS01`` ``D_interaction`` on KL AND delta-NLL across all 5 domains + macro."""
    per_dom_kl: dict[str, dict[str, float]] = {}
    per_dom_nll: dict[str, dict[str, float]] = {}
    for dom in teacher_eval["per_domain"]:
        t_nll = float(teacher_eval["per_domain"][dom]["nll"])
        per_dom_kl[dom] = compute_component_interaction_v80(
            float(combined_eval["per_domain"][dom]["kl_vs_teacher"]),
            float(backbone_eval["per_domain"][dom]["kl_vs_teacher"]),
            float(vocab_eval["per_domain"][dom]["kl_vs_teacher"]),
        )
        per_dom_nll[dom] = compute_component_interaction_v80(
            float(combined_eval["per_domain"][dom]["nll"]) - t_nll,
            float(backbone_eval["per_domain"][dom]["nll"]) - t_nll,
            float(vocab_eval["per_domain"][dom]["nll"]) - t_nll,
        )
    t_macro = float(teacher_eval["macro_nll"])
    return {
        "macro_kl": compute_component_interaction_v80(
            float(combined_eval["macro_kl_vs_teacher"]),
            float(backbone_eval["macro_kl_vs_teacher"]),
            float(vocab_eval["macro_kl_vs_teacher"]),
        ),
        "macro_delta_nll": compute_component_interaction_v80(
            float(combined_eval["macro_nll"]) - t_macro,
            float(backbone_eval["macro_nll"]) - t_macro,
            float(vocab_eval["macro_nll"]) - t_macro,
        ),
        "per_domain_kl": per_dom_kl,
        "per_domain_delta_nll": per_dom_nll,
    }


def _compute_script_decile_deltas_v80(
    teacher_eval: Mapping[str, Any],
    arm_eval: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute excess NLL (``arm - teacher``) across all 6 scripts and 10 frequency deciles."""
    out: dict[str, dict[str, Any]] = {"by_script_delta_nll": {}, "by_decile_delta_nll": {}}
    for key, out_key in (("by_script", "by_script_delta_nll"), ("by_freq_decile", "by_decile_delta_nll")):
        for bucket, t_rec in teacher_eval[key].items():
            a_rec = arm_eval[key][bucket]
            t_v = t_rec["nll"]
            a_v = a_rec["nll"]
            out[out_key][bucket] = {
                "tokens": int(a_rec["tokens"]),
                "teacher_nll": t_v,
                "arm_nll": a_v,
                "delta_nll": (None if (t_v is None or a_v is None) else float(a_v) - float(t_v)),
            }
    return out


def _point_savings_pair(pt: AllocationPointSpecV80, dense_vocab_params: int) -> tuple[float, float]:
    """Return true ``(s_backbone, s_vocab)`` savings from dense baseline (exact even on 2-arm subsets, `B03`)."""
    if pt.core_pruned_params > 0 or pt.vocab_saved_params > 0:
        return float(pt.core_pruned_params), float(pt.vocab_saved_params)
    s_b = float(pt.core_cut_fraction)
    s_v = max(0.0, float(dense_vocab_params - pt.vocab_budget_params)) / float(max(1, dense_vocab_params))
    return s_b, s_v


@torch.no_grad()
def run_vocab_allocation_sweep_v80(
    model: nn.Module,
    cal_batches: Mapping[str, Sequence[Tensor]],
    eval_batches: Mapping[str, Sequence[Tensor]],
    taxonomy: VocabTaxonomyV80,
    allocation_grid: Sequence[AllocationPointSpecV80],
    *,
    vocab_modes: Sequence[str] = ("lowrank_only", "lrs_csr", "lrs_hybrid"),
    group_size: int = 128,
    ridge_frac: float = 1e-2,
    chunk_v: int = 8192,
    row_tile: int = 8192,
    latency_batch_tokens: int = 256,
    latency_iters: int = 5,
    seeds: Sequence[int] = (20260801,),
    model_id: str = "synthetic",
    model_revision: str | None = None,
    corpus_provenance: Mapping[str, Any] | None = None,
    synthetic_verification_only: bool = False,
) -> dict[str, Any]:
    """Run controlled matched-budget backbone-vs-vocab sweep with exact ``VAS01``/``VAS02``/``VAS03`` analysis."""
    if not allocation_grid:
        raise ValueError("allocation_grid must be non-empty")
    if not vocab_modes:
        raise ValueError("vocab_modes must be non-empty")
    valid_vm = frozenset({"lowrank_only", "lrs_csr", "lrs_hybrid", "exact"})
    for vm in vocab_modes:
        if vm not in valid_vm:
            raise ValueError(f"Unsupported vocab_mode {vm!r}; expected one of {sorted(valid_vm)}")

    t0 = time.perf_counter()
    snap = snapshot_swiglu_backbone_v80(model)
    arm_results: list[dict[str, Any]] = []
    curve_inputs_by_mode: dict[str, list[dict[str, float]]] = {vm: [] for vm in vocab_modes}

    try:
        model.eval()
        w_teacher, b_teacher = extract_teacher_lm_head_v80(model)
        dev = w_teacher.device
        v_sz = int(w_teacher.size(0))
        dense_vocab_params = v_sz * int(w_teacher.size(1))

        # 1. Exact Teacher evaluation + hidden-state cache
        teacher_eval, teacher_h_cache = evaluate_model_5domain_gpu_v80(
            model, w_teacher, b_teacher, eval_batches, taxonomy,
            vocab_mod=None, teacher_hidden_cache=None, chunk_v=chunk_v,
        )

        # 2. Collect GPU SwiGLU activation Grams (base decoder only!) & vocab behavioral row weights once
        flat_cal = [b for batches in cal_batches.values() for b in batches]
        grams = collect_swiglu_grams_gpu_v80(model, flat_cal)
        row_weights = collect_vocab_row_weights_gpu_v80(v_sz, cal_batches, device=dev)

        for pt in allocation_grid:
            restore_swiglu_backbone_v80(model, snap)
            model.eval()
            bb_cert = compile_global_group_obs_backbone_v80(
                model, grams, n_groups_prune=pt.ffn_groups_pruned, group_size=group_size, ridge_frac=ridge_frac
            )
            pruned_snap = snapshot_swiglu_backbone_v80(model)
            _release_device_graph_caches_v80(dev)
            backbone_eval, _ = evaluate_model_5domain_gpu_v80(
                model, w_teacher, b_teacher, eval_batches, taxonomy,
                vocab_mod=None, teacher_hidden_cache=teacher_h_cache, chunk_v=chunk_v,
            )

            mode_entries: dict[str, Any] = {}
            s_b, s_v = _point_savings_pair(pt, dense_vocab_params)
            for vm in vocab_modes:
                if vm == "exact":
                    if not pt.allow_full_exact_vocab:
                        continue
                    c_mode, c_rank, c_k, c_head = "exact", int(w_teacher.size(1)), 0, 0
                elif vm == "lowrank_only":
                    c_mode, c_rank, c_k, c_head = "csr", pt.lrs_csr_rank, 0, 0
                elif vm == "lrs_csr":
                    c_mode, c_rank, c_k, c_head = "csr", pt.lrs_csr_rank, pt.lrs_csr_k_nnz, 0
                else:
                    c_mode, c_rank, c_k, c_head = "hybrid", pt.lrs_hybrid_rank, pt.lrs_hybrid_k_nnz, pt.lrs_hybrid_head

                vocab_mod, vocab_cert = compile_lrs_vocab_gpu_v80(
                    w_teacher, row_weights, mode=c_mode, rank=c_rank, k_nnz=c_k, head_exact=c_head,
                    bias=b_teacher, row_tile=row_tile,
                )
                if not bool(vocab_cert.get("vas03_monotone_ok", True)):
                    raise RuntimeError(f"VAS03 monotonicity failed on {pt.name}/{vm}: {vocab_cert}")

                # Combined arm (pruned backbone active + compiled vocab)
                restore_swiglu_backbone_v80(model, pruned_snap)
                model.eval()
                combined_eval, _ = evaluate_model_5domain_gpu_v80(
                    model, w_teacher, b_teacher, eval_batches, taxonomy,
                    vocab_mod=vocab_mod, teacher_hidden_cache=teacher_h_cache, chunk_v=chunk_v,
                )

                # VocabOnly arm (exact teacher backbone + compiled vocab)
                restore_swiglu_backbone_v80(model, snap)
                model.eval()
                vocab_eval, _ = evaluate_model_5domain_gpu_v80(
                    model, w_teacher, b_teacher, eval_batches, taxonomy,
                    vocab_mod=vocab_mod, teacher_hidden_cache=teacher_h_cache, chunk_v=chunk_v,
                )

                interactions = _compute_per_domain_interactions_v80(
                    teacher_eval, backbone_eval, vocab_eval, combined_eval
                )
                lat_runs = [
                    benchmark_lrs_latency_gpu_v80(
                        vocab_mod, w_teacher, batch_tokens=latency_batch_tokens,
                        lmhead_tile=chunk_v, warmup=2, iters=latency_iters, seed=int(s),
                    )
                    for s in seeds
                ]
                mode_entries[vm] = {
                    "vocab_compile_cert": vocab_cert,
                    "vocab_only_eval": vocab_eval,
                    "combined_eval": combined_eval,
                    "interactions_vas01": interactions,
                    "vocab_only_script_decile_deltas": _compute_script_decile_deltas_v80(teacher_eval, vocab_eval),
                    "combined_script_decile_deltas": _compute_script_decile_deltas_v80(teacher_eval, combined_eval),
                    "latency_gpu": lat_runs[0],
                    "latency_multi_seed": lat_runs,
                }
                curve_inputs_by_mode[vm].append(
                    {
                        "s_backbone": s_b,
                        "s_vocab": s_v,
                        "d_backbone": max(0.0, float(backbone_eval["macro_kl_vs_teacher"])),
                        "d_vocab": max(0.0, float(vocab_eval["macro_kl_vs_teacher"])),
                    }
                )
                del vocab_mod
                _release_device_graph_caches_v80(dev)
                print(
                    f"[vocab_allocation] {pt.name}/{vm} done: "
                    f"bb_kl={backbone_eval['macro_kl_vs_teacher']:.4f} "
                    f"v_kl={vocab_eval['macro_kl_vs_teacher']:.4f} "
                    f"comb_kl={combined_eval['macro_kl_vs_teacher']:.4f}",
                    flush=True,
                )

            arm_results.append(
                {
                    "allocation_point": asdict(pt),
                    "backbone_obs_cert": bb_cert,
                    "backbone_only_eval": backbone_eval,
                    "vocab_modes": mode_entries,
                }
            )
    finally:
        restore_swiglu_backbone_v80(model, snap)
        _release_device_graph_caches_v80(dev)

    # B03: fit VAS02 convex curve using exact common matched-budget total savings (scale-invariant!)
    vas02_curves: dict[str, Any] = {}
    for vm, pts in curve_inputs_by_mode.items():
        if len(pts) >= 2:
            sums = [p["s_backbone"] + p["s_vocab"] for p in pts]
            b_common = min(sums)
            tol = 1e-6 * max(b_common, 1.0)
            matched = [p for p, s_tot in zip(pts, sums, strict=True) if abs(s_tot - b_common) <= tol]
            fit_pts = matched if len(matched) >= 2 else pts
            b_tot = b_common if len(matched) >= 2 else max(sums)
            if b_tot > 0.0:
                vas02_curves[vm] = fit_convex_allocation_curve_v80(fit_pts, total_budget=b_tot)

    prov = build_run_provenance_v80(
        source_paths=["src/chord_v80/vocab_allocation"],
        model_id=model_id,
        model_revision=model_revision,
        dataset_splits={"domains": sorted(eval_batches.keys()), "corpus": dict(corpus_provenance or {})},
        seeds={f"seed_{i}": int(s) for i, s in enumerate(seeds)},
        extra={
            "schema": VOCAB_ALLOCATION_SCHEMA_V80,
            "synthetic_verification_only": bool(synthetic_verification_only),
        },
    )
    return {
        "schema": VOCAB_ALLOCATION_SCHEMA_V80,
        "synthetic_verification_only": bool(synthetic_verification_only),
        "elapsed_s": time.perf_counter() - t0,
        "lean_vas_ledger_verified": verify_vas_lean_ledgers_v80(verify_hashes=True),
        "run_provenance": prov,
        "teacher_eval": teacher_eval,
        "allocation_sweep": arm_results,
        "convex_allocation_fits_vas02": vas02_curves,
    }


def _validate_default_0p8b_model_compat(model: nn.Module, v_sz: int, d_h: int, group_size: int) -> None:
    """Enforce exact Qwen3.5-0.8B geometry, weight tying, and bias-free head for default VAS09 grid (`N05`)."""
    refs = discover_swiglu_mlps_v80(model)
    e_parent, e_attr, h_parent, h_attr = _get_embed_and_head_refs_v80(model)
    emb = getattr(e_parent, e_attr)
    head = getattr(h_parent, h_attr)
    is_tied = emb.weight is head.weight
    has_bias = getattr(head, "bias", None) is not None
    if (
        v_sz != QWEN35_0P8B_VOCAB_SIZE_V80
        or d_h != QWEN35_0P8B_HIDDEN_SIZE_V80
        or len(refs) != 24
        or any(r.intermediate_size != 3584 for r in refs)
        or group_size != 128
        or (not is_tied)
        or has_bias
    ):
        raise ValueError(
            "Default VAS09 Qwen3.5-0.8B allocation grid requires V=248320, D=1024, 24 SwiGLU layers (I=3584), "
            f"group_size=128, tied embed/lm_head, and no lm_head bias; got V={v_sz}, D={d_h}, L={len(refs)}, "
            f"group_size={group_size}, tied={is_tied}, head_bias={has_bias}. "
            "Pass an explicit `allocation_grid` for other architectures."
        )


def _apply_empirical_freq_deciles_gpu_v80(tax: VocabTaxonomyV80, emp_counts: Tensor) -> VocabTaxonomyV80:
    """Assign empirical frequency deciles on device via ``torch.argsort`` (ZERO 248K CPU transfer, `B08`/`B11`)."""
    v_sz = int(emp_counts.size(0))
    order = torch.argsort(emp_counts.to(torch.float64), descending=True, stable=True)
    ranks = torch.argsort(order, descending=False, stable=True)
    freq_bins = torch.div(ranks * NUM_FREQ_DECILES_V80, v_sz, rounding_mode="floor").clamp_max(NUM_FREQ_DECILES_V80 - 1)
    joint_ids = NUM_FREQ_DECILES_V80 * tax.script_id.to(emp_counts.device) + freq_bins
    return replace(tax, frequency_bin=freq_bins, joint_group_id=joint_ids)


@torch.no_grad()
def run_live_hf_vocab_allocation_v80(
    hf_model: str = "Qwen/Qwen3.5-0.8B",
    *,
    device: str = "cuda",
    corpus_jsonl: str | Path | None = None,
    vocab_modes: Sequence[str] = ("lowrank_only", "lrs_csr", "lrs_hybrid", "exact"),
    seq_len: int = 256,
    cal_tokens_per_domain: int = 8192,
    eval_tokens_per_domain: int = 4096,
    group_size: int = 128,
    chunk_v: int = 16384,
    row_tile: int = 8192,
    seeds: Sequence[int] = (20260801, 20260802),
    output_json: str | Path | None = None,
    arm_names: Sequence[str] | None = None,
    allocation_grid: Sequence[AllocationPointSpecV80] | None = None,
    model_revision: str | None = None,
) -> dict[str, Any]:
    """Live CUDA HuggingFace matched-budget sweep + LRS vocab runner (STRICT Rule 1 CPU fail-closed!)."""
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "AGENTS.md Rule 1 CPU fail-closed: --live-hf requires a physical CUDA GPU "
            f"(requested device={device!r}, cuda_available={torch.cuda.is_available()})"
        )
    if not isinstance(hf_model, str) or not hf_model.strip() or "\x00" in hf_model:
        raise ValueError(f"hf_model must be a clean non-empty locator, got {hf_model!r}")
    _check_int(seq_len, "seq_len", min_val=8)
    _check_int(cal_tokens_per_domain, "cal_tokens_per_domain", min_val=16)
    _check_int(eval_tokens_per_domain, "eval_tokens_per_domain", min_val=16)

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    dev = torch.device("cuda")
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    hf_kw: dict[str, Any] = {"trust_remote_code": False}
    if model_revision is not None:
        hf_kw["revision"] = model_revision
    tok = AutoTokenizer.from_pretrained(hf_model, **hf_kw)
    model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=dt, **hf_kw).to(dev).eval()
    w_t, _ = extract_teacher_lm_head_v80(model)
    v_sz, d_h = int(w_t.size(0)), int(w_t.size(1))

    if allocation_grid is None:
        _validate_default_0p8b_model_compat(model, v_sz, d_h, group_size)
        grid = build_qwen35_0p8b_allocation_grid_v80()
    else:
        grid = tuple(allocation_grid)

    if arm_names is not None:
        wanted = set(arm_names)
        grid = tuple(pt for pt in grid if pt.name in wanted)
        if not grid:
            raise ValueError(f"No allocation arms matched arm_names={sorted(wanted)}")

    splits, corpus_prov = load_real_5domain_disjoint_corpora_v80(corpus_jsonl=corpus_jsonl)
    cal_b, eval_b = pack_5domain_splits_v80(
        tok, splits, seq_len=seq_len,
        cal_tokens_per_domain=cal_tokens_per_domain,
        eval_tokens_per_domain=eval_tokens_per_domain,
    )
    # B08/B11: empirical frequency deciles ranked purely on device (zero 248K CPU transfer!)
    emp_counts = collect_vocab_token_counts_gpu_v80(v_sz, cal_b, device=dev)
    tax = _apply_empirical_freq_deciles_gpu_v80(build_vocab_taxonomy_v80(v_sz, tokenizer=tok, device=dev), emp_counts)
    resolved_rev = getattr(getattr(model, "config", None), "_commit_hash", None) or model_revision

    report = run_vocab_allocation_sweep_v80(
        model, cal_b, eval_b, tax, grid,
        vocab_modes=vocab_modes,
        group_size=group_size,
        chunk_v=chunk_v,
        row_tile=row_tile,
        seeds=seeds,
        model_id=hf_model,
        model_revision=str(resolved_rev) if resolved_rev else None,
        corpus_provenance=corpus_prov,
        synthetic_verification_only=False,
    )
    report["run_provenance"]["extra"]["requested_model_revision"] = model_revision
    cfg_rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    report["run_provenance"]["extra"]["resolved_commit_hash"] = cfg_rev
    if output_json is not None:
        save_strict_rfc8259_json_v80(output_json, report)
    return report
