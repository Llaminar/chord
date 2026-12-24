# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""3-Tier Real-Prose Long-Context Retrieval Observatory: strict graders, multi-arm runner & RFC-8259 JSON (#2749)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.competency_eval.backend import (
    decode_generated_until_eos_v80,
    left_pad_token_batches_v80,
)
from chord_v80.competency_eval.long_context_tasks import MultiDocQaSourceV80
from chord_v80.competency_eval.retrieval_observatory_tasks import (
    OBSERVATORY_REGIMES_V80,
    ObservatoryProbeItemV80,
    build_observatory_suite_v80,
    load_high_entropy_haystack_corpus_v80,
)
from chord_v80.competency_eval.stats_and_gates import compute_qa_em_f1_v80
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80, validate_run_provenance_v80

__all__ = [
    "DEFAULT_OBSERVATORY_LENGTHS_V80",
    "OBSERVATORY_REGIMES_V80",
    "RETRIEVAL_OBSERVATORY_SCHEMA_V80",
    "ObservatoryProbeItemV80",
    "build_observatory_suite_v80",
    "evaluate_observatory_arm_v80",
    "load_high_entropy_haystack_corpus_v80",
    "run_retrieval_observatory_v80",
    "score_observatory_prediction_v80",
]

RETRIEVAL_OBSERVATORY_SCHEMA_V80 = "chord.v8_0.retrieval_observatory.v1"
DEFAULT_OBSERVATORY_LENGTHS_V80: tuple[int, ...] = (8192, 16384, 32768, 65536, 131072)

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)")
_CODE_TAG_RE = re.compile(r"\bCODE_[A-Z]+\b")


def score_observatory_prediction_v80(item: ObservatoryProbeItemV80, prediction: str) -> dict[str, Any]:
    """Strict grader across all 5 regimes (multi-needle recall, hard-negative decoy rejection, QA EM/F1)."""
    pred_clean = str(prediction).strip()
    if item.sub_task == "multidoc_qa":
        first_line = pred_clean.splitlines()[0].strip() if pred_clean else ""
        qa = compute_qa_em_f1_v80(first_line, item.expected_answers)
        em = bool(qa["exact_match"])
        return {
            "exact_match": em,
            "recall": 1.0 if em else float(qa["f1"]),
            "f1": float(qa["f1"]),
            "decoy_leak": False,
            "matched_count": int(em),
            "expected_count": 1,
        }

    if item.sub_task == "fwe":
        exp = item.expected_answers[0].strip().upper()
        found = [m.upper() for m in _CODE_TAG_RE.findall(pred_clean.upper())]
        decoy_set = {d.strip().upper() for d in item.decoy_answers}
        decoy_leak = any(tok in decoy_set for tok in found)
        em = bool(found) and (found[0] == exp) and (set(found) == {exp}) and (not decoy_leak)
        return {
            "exact_match": em,
            "recall": 1.0 if em else 0.0,
            "f1": 1.0 if em else 0.0,
            "decoy_leak": decoy_leak,
            "matched_count": int(em),
            "expected_count": 1,
        }

    pred_norm = pred_clean.replace("−", "-").replace("–", "-").replace("—", "-")
    nums = [n.lstrip("+") for n in _NUM_RE.findall(pred_norm)]
    found_set = set(nums)
    decoy_set = {str(d).strip() for d in item.decoy_answers}
    decoy_leak = any(n in decoy_set for n in found_set)
    exp_list = [str(e).strip() for e in item.expected_answers]

    if item.regime == "mk_niah":
        matched = sum(1 for e in exp_list if e in found_set)
        n_exp = max(1, len(exp_list))
        recall = float(matched) / float(n_exp)
        prec = float(matched) / float(max(1, len(found_set)))
        f1 = (2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0.0 else 0.0
        em = (matched == len(exp_list)) and (not decoy_leak)
        return {
            "exact_match": em,
            "recall": recall,
            "f1": f1,
            "decoy_leak": decoy_leak,
            "matched_count": matched,
            "expected_count": len(exp_list),
        }

    exp0 = exp_list[0]
    em = bool(nums) and (nums[0] == exp0) and (found_set == {exp0}) and (not decoy_leak)
    return {
        "exact_match": em,
        "recall": 1.0 if em else 0.0,
        "f1": 1.0 if em else 0.0,
        "decoy_leak": decoy_leak,
        "matched_count": int(em),
        "expected_count": 1,
    }


def evaluate_observatory_arm_v80(
    arm_name: str,
    generate_fn: Callable[..., dict[str, Any]],
    tokenizer: Any,
    suite: Mapping[str, Sequence[ObservatoryProbeItemV80]],
    *,
    context_len: int,
    batch_size: int = 1,
    max_new_tokens: int = 64,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    record_predictions: bool = False,
) -> dict[str, Any]:
    """Evaluate one backend arm across all regimes in ``suite`` and aggregate accuracy + efficiency."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    bsz = max(1, int(batch_size))
    eos_ids: tuple[int, ...] = (
        ()
        if eos_token_id is None
        else ((int(eos_token_id),) if isinstance(eos_token_id, int) else tuple(int(e) for e in eos_token_id))
    )
    flat: list[tuple[str, int, ObservatoryProbeItemV80]] = [
        (reg, idx, it) for reg, items in suite.items() for idx, it in enumerate(items)
    ]
    scores_by_reg: dict[str, list[dict[str, Any]]] = {reg: [{} for _ in items] for reg, items in suite.items()}
    eff_samples: dict[str, list[float]] = {
        k: [] for k in ("prefill_ms", "decode_ms", "decode_tok_per_s", "peak_vram_gib", "state_vram_gib")
    }
    launches_seen: list[int] = []
    graph_nodes_seen: list[int] = []

    for start in range(0, len(flat), bsz):
        chunk = flat[start : start + bsz]
        tok_seqs = [list(it.prompt_token_ids) for _r, _i, it in chunk]
        input_ids, attn_mask = left_pad_token_batches_v80(tok_seqs, pad_token_id=int(pad_token_id), device=dev)
        out = generate_fn(
            input_ids,
            attn_mask,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=int(pad_token_id),
        )
        gen_t = out["generated_ids"]
        gen_rows = gen_t.detach().to("cpu").tolist()
        if "gen_lengths" in out and isinstance(out["gen_lengths"], Tensor):
            gen_lens = [int(x) for x in out["gen_lengths"].detach().to("cpu").tolist()]
        else:
            gen_lens = [len(r) for r in gen_rows]
        for k in eff_samples:
            if k in out and isinstance(out[k], (int, float)) and type(out[k]) is not bool:
                eff_samples[k].append(float(out[k]))
        if isinstance(out.get("launches_per_layer"), int):
            launches_seen.append(int(out["launches_per_layer"]))
        if isinstance(out.get("total_graph_nodes"), int):
            graph_nodes_seen.append(int(out["total_graph_nodes"]))
        for (reg, idx, it), raw_ids, g_len in zip(chunk, gen_rows, gen_lens, strict=True):
            pred = decode_generated_until_eos_v80(tokenizer, raw_ids[:g_len], eos_token_ids=eos_ids)
            sc = score_observatory_prediction_v80(it, pred)
            if record_predictions:
                sc = {**sc, "item_id": it.item_id, "prediction": pred}
            scores_by_reg[reg][idx] = sc

    regime_reports: dict[str, Any] = {}
    all_em: list[bool] = []
    all_rec: list[float] = []
    all_f1: list[float] = []
    all_dec: list[bool] = []
    for reg, items in suite.items():
        scs = scores_by_reg[reg]
        n_r = len(scs)
        ems = [bool(s["exact_match"]) for s in scs]
        recs = [float(s["recall"]) for s in scs]
        f1s = [float(s["f1"]) for s in scs]
        decs = [bool(s["decoy_leak"]) for s in scs]
        by_depth: dict[str, dict[str, int]] = {}
        for it, ok in zip(items, ems, strict=True):
            if len(it.depths) == 1:
                dk = f"{int(round(it.depths[0] * 100))}%"
                slot = by_depth.setdefault(dk, {"correct": 0, "total": 0})
                slot["total"] += 1
                slot["correct"] += int(ok)
        rep_r: dict[str, Any] = {
            "num_items": n_r,
            "exact_match": float(sum(ems)) / float(max(1, n_r)),
            "recall": float(sum(recs)) / float(max(1, n_r)),
            "f1": float(sum(f1s)) / float(max(1, n_r)),
            "decoy_leak_rate": float(sum(decs)) / float(max(1, n_r)),
            "outcomes": ems,
        }
        if by_depth:
            rep_r["by_depth"] = {
                k: {**v, "exact_match": float(v["correct"]) / float(v["total"])} for k, v in sorted(by_depth.items())
            }
        if record_predictions:
            rep_r["item_scores"] = scs
        regime_reports[reg] = rep_r
        all_em.extend(ems)
        all_rec.extend(recs)
        all_f1.extend(f1s)
        all_dec.extend(decs)

    eff_summary: dict[str, Any] = {}
    for k in ("prefill_ms", "decode_ms", "decode_tok_per_s"):
        if eff_samples[k]:
            eff_summary[f"mean_{k}"] = sum(eff_samples[k]) / float(len(eff_samples[k]))
    for k in ("peak_vram_gib", "state_vram_gib"):
        if eff_samples[k]:
            eff_summary[f"max_{k}"] = max(eff_samples[k])
    if launches_seen:
        eff_summary["launches_per_layer"] = max(launches_seen)
    if graph_nodes_seen:
        eff_summary["total_graph_nodes"] = max(graph_nodes_seen)

    n_all = max(1, len(all_em))
    return {
        "arm_name": str(arm_name),
        "context_len": int(context_len),
        "regimes": regime_reports,
        "overall_exact_match": float(sum(all_em)) / float(n_all),
        "overall_recall": float(sum(all_rec)) / float(n_all),
        "overall_f1": float(sum(all_f1)) / float(n_all),
        "overall_decoy_leak_rate": float(sum(all_dec)) / float(n_all),
        "efficiency": eff_summary,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def run_retrieval_observatory_v80(
    arm_runners: Mapping[str, Callable[..., dict[str, Any]]],
    tokenizer: Any,
    *,
    context_lengths: Sequence[int] = DEFAULT_OBSERVATORY_LENGTHS_V80,
    regimes: Sequence[str] = OBSERVATORY_REGIMES_V80,
    n_per_regime: int = 5,
    mk_num_needles: int = 4,
    decoy_count: int = 9,
    vt_num_hops: int = 4,
    batch_size: int = 1,
    max_new_tokens: int = 64,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    corpus_texts: Sequence[str] | None = None,
    corpus_source: str | None = None,
    multidoc_sources: Sequence[MultiDocQaSourceV80] | None = None,
    diagnostic_fn: Callable[[ObservatoryProbeItemV80], dict[str, Any]] | None = None,
    diagnostic_max_probes_per_regime: int = 1,
    record_predictions: bool = False,
    output_json: str | Path | None = None,
    provenance_kwargs: Mapping[str, Any] | None = None,
    synthetic_verification_only: bool = False,
    seed: int = 20260917,
) -> dict[str, Any]:
    """Run the 3-tier Real-Prose Retrieval Observatory across lengths/arms with strict RFC-8259 provenance."""
    if not arm_runners:
        raise ValueError("arm_runners must contain at least one named backend runner")
    lens = [int(c) for c in context_lengths]
    if not lens or any(c < 64 for c in lens):
        raise ValueError(f"context_lengths must be non-empty integers >= 64, got {context_lengths!r}")

    t_start = time.perf_counter()
    results_by_length: dict[str, Any] = {}
    diagnostics_by_length: dict[str, Any] = {}
    corpus_tag = ""

    prov_kw = dict(provenance_kwargs or {})
    prov_kw.setdefault(
        "source_paths",
        [
            "src/chord_v80/competency_eval/retrieval_observatory_tasks.py",
            "src/chord_v80/competency_eval/retrieval_observatory.py",
            "src/chord_v80/competency_eval/retrieval_diagnostics.py",
        ],
    )
    prov_kw.setdefault("seeds", {"observatory_seed": int(seed)})
    extra = dict(prov_kw.get("extra", {}))
    extra.update(
        {
            "corpus_source": corpus_tag,
            "context_lengths": lens,
            "regimes": list(regimes),
            "n_per_regime": int(n_per_regime),
            "mk_num_needles": int(mk_num_needles),
            "decoy_count": int(decoy_count),
            "vt_num_hops": int(vt_num_hops),
            "arms": list(arm_runners.keys()),
        }
    )
    prov_kw["extra"] = extra
    provenance = build_run_provenance_v80(**prov_kw)
    validate_run_provenance_v80(provenance)

    completed_lens: list[int] = []

    def _assemble_report(status: str) -> dict[str, Any]:
        return {
            "schema_version": RETRIEVAL_OBSERVATORY_SCHEMA_V80,
            "status": status,
            "synthetic_verification_only": bool(synthetic_verification_only),
            "corpus_source": corpus_tag,
            "context_lengths": lens,
            "completed_context_lengths": list(completed_lens),
            "regimes": list(regimes),
            "arms": list(arm_runners.keys()),
            "results_by_length": results_by_length,
            "retrieval_diagnostics": diagnostics_by_length,
            "elapsed_sec": float(time.perf_counter() - t_start),
            "run_provenance": provenance,
        }

    for c_len in lens:
        suite, corpus_tag = build_observatory_suite_v80(
            tokenizer,
            context_len=c_len,
            regimes=regimes,
            n_per_regime=n_per_regime,
            mk_num_needles=mk_num_needles,
            decoy_count=decoy_count,
            vt_num_hops=vt_num_hops,
            corpus_texts=corpus_texts,
            corpus_source=corpus_source,
            multidoc_sources=multidoc_sources,
            seed=seed,
        )
        arm_reps = {
            arm_nm: evaluate_observatory_arm_v80(
                arm_nm,
                arm_fn,
                tokenizer,
                suite,
                context_len=c_len,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                device=device,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                record_predictions=record_predictions,
            )
            for arm_nm, arm_fn in arm_runners.items()
        }
        deltas: dict[str, Any] = {}
        for ref_nm in ("exact_bf16", "exact_int8_kv"):
            if ref_nm in arm_reps:
                ref_r = arm_reps[ref_nm]
                deltas[f"vs_{ref_nm}"] = {
                    nm: {
                        "overall_em_delta": float(rep["overall_exact_match"] - ref_r["overall_exact_match"]),
                        "overall_recall_delta": float(rep["overall_recall"] - ref_r["overall_recall"]),
                        "by_regime_em_delta": {
                            rg: float(rep["regimes"][rg]["exact_match"] - ref_r["regimes"][rg]["exact_match"])
                            for rg in suite
                        },
                    }
                    for nm, rep in arm_reps.items()
                    if nm != ref_nm
                }
        results_by_length[str(c_len)] = {"arms": arm_reps, "deltas": deltas}
        if output_json is not None:
            atomic_write_text(
                Path(output_json), dumps_strict_rfc8259(_assemble_report("in_progress"), indent=2) + "\n"
            )

        if diagnostic_fn is not None and int(diagnostic_max_probes_per_regime) > 0:
            cap = int(diagnostic_max_probes_per_regime)
            diag_reg: dict[str, list[dict[str, Any]]] = {}
            for reg, items in suite.items():
                diag_reg[reg] = [{"item_id": it.item_id, "diagnostics": diagnostic_fn(it)} for it in items[:cap]]
            diagnostics_by_length[str(c_len)] = diag_reg

        completed_lens.append(int(c_len))
        if output_json is not None:
            st_lbl = "completed" if len(completed_lens) == len(lens) else "in_progress"
            atomic_write_text(Path(output_json), dumps_strict_rfc8259(_assemble_report(st_lbl), indent=2) + "\n")

    return _assemble_report("completed")
