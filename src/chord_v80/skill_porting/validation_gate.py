# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Parallel isolated sandbox batch execution, batched task evaluation, and validation acceptance gates."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.nn as nn

from chord_v80.skill_porting.batched_decode import (
    batched_greedy_decode_v80,
    reconstruct_mbpp_stop_ids_v80,
)
from chord_v80.skill_porting.config import NineArmTrialConfigV80
from chord_v80.skill_porting.mbpp_sandbox import (
    extract_python_completion_v73,
    run_python_unittest_sandboxed_v73,
)
from chord_v80.skill_porting.prompts import _format_mbpp_prompt, _normalize_mbpp_test_setup
from chord_v80.skill_porting.stats_eval import exact_mcnemar_test_v80


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _align_two_result_lists(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Align two task-result lists strictly by ``task_id`` (N02: order-invariant gating!)."""
    if len(rows_a) != len(rows_b):
        raise ValueError(f"Result lengths differ ({len(rows_a)} vs {len(rows_b)})")
    if len(rows_a) == 0:
        return [], []
    map_a: dict[Any, Mapping[str, Any]] = {}
    order: list[Any] = []
    for idx, r in enumerate(rows_a):
        tid = r.get("task_id", idx)
        if tid in map_a:
            raise ValueError(f"Duplicate task_id {tid!r} in first result list")
        map_a[tid] = r
        order.append(tid)
    map_b: dict[Any, Mapping[str, Any]] = {}
    for idx, r in enumerate(rows_b):
        tid = r.get("task_id", idx)
        if tid in map_b:
            raise ValueError(f"Duplicate task_id {tid!r} in second result list")
        map_b[tid] = r
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError("Task ID sets do not match between compared result lists")
    return [map_a[tid] for tid in order], [map_b[tid] for tid in order]


def execute_sandbox_batch_v80(
    candidates: Sequence[tuple[str, Sequence[str], str]],
    *,
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Run isolated Python unit-test sandboxes concurrently with deterministic result ordering."""
    if len(candidates) == 0:
        return []
    n_workers = max(1, min(int(max_workers), len(candidates)))

    def _run_one(item: tuple[str, Sequence[str], str]) -> dict[str, Any]:
        code, tests, setup = item
        return run_python_unittest_sandboxed_v73(
            code, tests, test_setup_code=setup, timeout_sec=timeout_sec, memory_mb=memory_mb
        )

    if n_workers == 1:
        return [_run_one(c) for c in candidates]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(_run_one, candidates))


@torch.no_grad()
def evaluate_tasks_batched_v80(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    adapter: Any | None = None,
    max_new_tokens: int = 256,
    batch_size: int = 32,
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
    vocab_chunk_size: int = 16384,
    sync_check_interval: int = 16,
    sandbox_workers: int = 8,
    use_cuda_graph: bool = True,
) -> list[dict[str, Any]]:
    """Batched GPU greedy decoding + parallel isolated sandbox evaluation with exact stop-boundary
    per-step validity gating (B09: later nonfinite steps after a clean stop boundary never poison!)."""
    if len(tasks) == 0:
        return []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0]) if len(eos_id) > 0 else None
    elif eos_id is not None:
        eos_id = int(eos_id)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = int(pad_id) if isinstance(pad_id, int) and pad_id >= 0 else eos_id

    headers: list[str] = []
    prompt_tensors: list[torch.Tensor] = []
    for task in tasks:
        hdr, _ = _format_mbpp_prompt(task)
        headers.append(hdr)
        prompt_tensors.append(tokenizer(hdr, return_tensors="pt", add_special_tokens=False)["input_ids"])

    decoded = batched_greedy_decode_v80(
        model, prompt_tensors, max_new_tokens=max_new_tokens, batch_size=batch_size, adapter=adapter,
        eos_token_id=eos_id, pad_token_id=pad_id, vocab_chunk_size=vocab_chunk_size,
        sync_check_interval=sync_check_interval, use_cuda_graph=use_cuda_graph,
    )

    sandbox_jobs: list[tuple[int, str, list[str], str]] = []
    out_rows: list[dict[str, Any] | None] = [None] * len(tasks)
    for idx, (task, hdr, dec) in enumerate(zip(tasks, headers, decoded, strict=True)):
        tid = task.get("task_id", idx)
        valid_full = bool(dec["valid"].item())
        emitted_len = int(dec["length"].item())
        tok_row = [int(t) for t in dec["tokens"][0].detach().to("cpu").tolist()]
        step_v_t = dec.get("step_valid", None)
        step_v = (
            [bool(x) for x in step_v_t.detach().to("cpu").tolist()]
            if step_v_t is not None
            else [valid_full] * len(tok_row)
        )

        # B09: Extract finite emitted prefix and check whether a clean MBPP stop boundary occurred BEFORE any NaN step
        valid_prefix_ids = [t for t in tok_row[:emitted_len] if t >= 0]
        stop_ids = reconstruct_mbpp_stop_ids_v80(tokenizer, valid_prefix_ids)
        stopped_before_err = (not valid_full) and (len(stop_ids) > 0) and (len(stop_ids) <= emitted_len) and (
            len(stop_ids) < len(tok_row) and all(step_v[: len(stop_ids)]) and (
                len(reconstruct_mbpp_stop_ids_v80(tokenizer, stop_ids + [0])) == len(stop_ids)
            )
        )
        if (not valid_full) and (not stopped_before_err):
            out_rows[idx] = {
                "task_id": tid,
                "prompt_sha256": _sha256_text(hdr),
                "completion_sha256": _sha256_text(hdr),
                "code": hdr,
                "syntax_valid": False,
                "passed": False,
                "timed_out": False,
                "error_type": "NonfiniteDecodeLogits",
                "error_msg": "Nonfinite logits during batched greedy decode",
                "generated_tokens": emitted_len,
                "elapsed_sec": 0.0,
            }
            continue
        gen_str = tokenizer.decode(stop_ids, skip_special_tokens=True)
        cand_code = extract_python_completion_v73(hdr, gen_str)
        sandbox_jobs.append((idx, cand_code, list(task.get("test_list", ())), _normalize_mbpp_test_setup(task)))
        out_rows[idx] = {
            "task_id": tid,
            "prompt_sha256": _sha256_text(hdr),
            "completion_sha256": _sha256_text(cand_code),
            "code": cand_code,
            "generated_tokens": len(stop_ids),
        }

    sb_outputs = execute_sandbox_batch_v80(
        [(c, t, s) for _, c, t, s in sandbox_jobs],
        timeout_sec=timeout_sec, memory_mb=memory_mb, max_workers=sandbox_workers,
    )
    for (idx, _, _, _), sb in zip(sandbox_jobs, sb_outputs, strict=True):
        row = out_rows[idx]
        if row is not None:
            row.update(sb)
    return [r for r in out_rows if r is not None]


def evaluate_donor_eligibility_v80(
    donor_val_results: Sequence[Mapping[str, Any]],
    before_val_results: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Preregistered donor-advantage eligibility screen aligned strictly by ``task_id`` (N02)."""
    if len(donor_val_results) == 0:
        return {
            "num_tasks": 0, "donor_passed": 0, "before_passed": 0,
            "exact_p_greater": 1.0, "donor_eligible": False,
        }
    al_d, al_b = _align_two_result_lists(donor_val_results, before_val_results)
    d_pass = [bool(r["passed"]) for r in al_d]
    b_pass = [bool(r["passed"]) for r in al_b]
    mc = exact_mcnemar_test_v80(d_pass, b_pass)
    eligible = bool(sum(d_pass) > sum(b_pass) and mc["exact_p_greater"] <= alpha)
    return {
        "num_tasks": len(d_pass),
        "donor_passed": sum(d_pass),
        "before_passed": sum(b_pass),
        "delta_pp": mc["delta_pp"],
        "exact_p_greater": mc["exact_p_greater"],
        "exact_p_two_sided": mc["exact_p_two_sided"],
        "donor_eligible": eligible,
    }


def evaluate_validation_acceptance_gate_v80(
    *,
    before_val_results: Sequence[Mapping[str, Any]],
    candidate_val_results: Sequence[Mapping[str, Any]],
    combined_prose_kl: float,
    before_prose_ppl: float,
    candidate_prose_ppl: float,
    before_code_ppl: float,
    candidate_code_ppl: float,
    ur12_verified: bool,
    trial_cfg: NineArmTrialConfigV80,
) -> dict[str, Any]:
    """Preregistered validation acceptance gate aligned by ``task_id`` and rejecting nonfinite/<=0 PPLs (N02)."""
    if len(before_val_results) == 0:
        return {"evaluated": False, "accepted": False, "rejection_reasons": ["empty_functional_val"]}
    al_b, al_c = _align_two_result_lists(before_val_results, candidate_val_results)
    n_val = len(al_b)
    b_pass = [bool(r["passed"]) for r in al_b]
    c_pass = [bool(r["passed"]) for r in al_c]
    b_syn = [bool(r["syntax_valid"]) for r in al_b]
    c_syn = [bool(r["syntax_valid"]) for r in al_c]
    newly_invalid = sum(1 for bs, cs in zip(b_syn, c_syn, strict=True) if bs and not cs)

    prose_ppls_ok = (
        math.isfinite(before_prose_ppl) and before_prose_ppl > 0.0
        and math.isfinite(candidate_prose_ppl) and candidate_prose_ppl > 0.0
    )
    code_ppls_ok = (
        math.isfinite(before_code_ppl) and before_code_ppl > 0.0
        and math.isfinite(candidate_code_ppl) and candidate_code_ppl > 0.0
    )
    prose_ratio = (candidate_prose_ppl / before_prose_ppl) if prose_ppls_ok else float("nan")
    code_ratio = (candidate_code_ppl / before_code_ppl) if code_ppls_ok else float("nan")

    reasons: list[str] = []
    if trial_cfg.require_val_pass_gain and not (sum(c_pass) > sum(b_pass)):
        reasons.append(f"val_pass_not_improved({sum(b_pass)}->{sum(c_pass)})")
    if newly_invalid > trial_cfg.max_syntax_regressions:
        reasons.append(f"syntax_regression({newly_invalid}>{trial_cfg.max_syntax_regressions})")
    kl_ok = (
        math.isfinite(combined_prose_kl)
        and combined_prose_kl >= 0.0
        and combined_prose_kl <= trial_cfg.max_combined_prose_kl
    )
    if not kl_ok:
        reasons.append(f"combined_prose_kl({combined_prose_kl:.6g}>{trial_cfg.max_combined_prose_kl})")
    if not (prose_ppls_ok and math.isfinite(prose_ratio) and prose_ratio <= trial_cfg.max_prose_ppl_ratio):
        reasons.append(f"prose_ppl_ratio({prose_ratio:.4f}>{trial_cfg.max_prose_ppl_ratio})")
    if not (code_ppls_ok and math.isfinite(code_ratio) and code_ratio <= trial_cfg.max_code_ppl_ratio):
        reasons.append(f"code_ppl_ratio({code_ratio:.4f}>{trial_cfg.max_code_ppl_ratio})")
    if not ur12_verified:
        reasons.append("ur12_unverified")

    return {
        "evaluated": True,
        "num_val_tasks": n_val,
        "before_passed": sum(b_pass),
        "candidate_passed": sum(c_pass),
        "before_syntax_valid": sum(b_syn),
        "candidate_syntax_valid": sum(c_syn),
        "newly_invalid_syntax": newly_invalid,
        "combined_prose_kl": float(combined_prose_kl) if math.isfinite(combined_prose_kl) else None,
        "prose_ppl_ratio": float(prose_ratio) if math.isfinite(prose_ratio) else None,
        "code_ppl_ratio": float(code_ratio) if math.isfinite(code_ratio) else None,
        "ur12_verified": bool(ur12_verified),
        "accepted": len(reasons) == 0,
        "rejection_reasons": reasons,
    }


@torch.no_grad()
def run_live_hf_nine_arm_trial_v80(
    source_hf: str,
    target_hf: str,
    *,
    cfg: Any,
    trial_cfg: NineArmTrialConfigV80,
    n_fit: int = 128,
    n_val: int = 64,
    eval_ppl_tokens: int = 8192,
    output_json: str | None = None,
    seed: int = 20260703,
) -> dict[str, Any]:
    """Fail-closed GPU-exclusive live HF loader & launcher with Rule 3 GPU telemetry monitoring."""
    import time
    from pathlib import Path

    from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
    from chord_v80.skill_porting.config import _MAX_VALID_SEED, _select_live_cuda_dtype, load_v73_transport_deps
    from chord_v80.skill_porting.dataset_splits import MBPP_PINNED_REVISION_V80
    from chord_v80.skill_porting.trial_runner import run_nine_arm_skill_trial_v80

    usp73, _ = load_v73_transport_deps()
    source_hf = usp73._validate_model_locator(source_hf, "source_hf")
    target_hf = usp73._validate_model_locator(target_hf, "target_hf")
    usp73._check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    cfg.validate()
    trial_cfg.validate()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Live HF 9-arm skill transfer requires a CUDA GPU (AGENTS.md Rule 1: CPU live execution is prohibited)."
        )

    from datasets import load_dataset  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

    dev = torch.device("cuda")
    load_dt = _select_live_cuda_dtype(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    with GPUMonitorThreadV80(interval_s=30.0, low_gpu_util_threshold_pct=20.0) as monitor:
        t0 = time.perf_counter()
        tok_a = AutoTokenizer.from_pretrained(source_hf, trust_remote_code=False)
        tok_b = AutoTokenizer.from_pretrained(target_hf, trust_remote_code=False)
        mod_a = AutoModelForCausalLM.from_pretrained(
            source_hf, torch_dtype=load_dt, trust_remote_code=False
        ).to(dev).eval()
        mod_b = AutoModelForCausalLM.from_pretrained(
            target_hf, torch_dtype=load_dt, trust_remote_code=False
        ).to(dev).eval()
        t_load = time.perf_counter() - t0

        def _mbpp(subset: str, split: str) -> list[Any]:
            return list(
                load_dataset("google-research-datasets/mbpp", subset, split=split, revision=MBPP_PINNED_REVISION_V80)
            )

        def _wt(split: str) -> list[str]:
            rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            return [str(r["text"]) for r in rows if len(str(r["text"]).strip()) > 80]

        rep = run_nine_arm_skill_trial_v80(
            mod_a, mod_b, tok_a, tok_b,
            mbpp_full_train=_mbpp("full", "train"), mbpp_full_val=_mbpp("full", "validation"),
            mbpp_san_val=_mbpp("sanitized", "validation"), mbpp_san_test=_mbpp("sanitized", "test"),
            mbpp_full_test=_mbpp("full", "test"), wt_train=_wt("train"), wt_val=_wt("validation"),
            source_hf=source_hf, target_hf=target_hf, cfg=cfg, trial_cfg=trial_cfg,
            n_fit=n_fit, n_val=n_val, eval_ppl_tokens=eval_ppl_tokens,
            output_json=None, seed=seed, load_sec=t_load, load_dtype=load_dt,
        )
    avail = [s for s in monitor.samples if s.get("available")]
    low_streak = 0
    max_low_streak = 0
    explicit_alert = bool(getattr(monitor, "stop_and_fix_triggered", False))
    for s in avail:
        if bool(s.get("stop_and_fix_triggered", False)):
            explicit_alert = True
        stage = str(s.get("stage", ""))
        # Exclude monitor_start/monitor_stop boundary ticks so cold model/dataset loading never false-triggers
        if stage in ("monitor_start", "monitor_stop"):
            continue
        if float(s.get("gpu_util_pct", 100.0)) < 20.0:
            low_streak += 1
            max_low_streak = max(max_low_streak, low_streak)
        else:
            low_streak = 0
    stop_and_fix = explicit_alert or (max_low_streak >= 3)
    rep["gpu_telemetry"] = {
        "n_samples": len(monitor.samples),
        "n_available_samples": len(avail),
        "peak_vram_mib": max((float(s["vram_used_mib"]) for s in avail), default=0.0),
        "mean_gpu_util_pct": (sum(float(s["gpu_util_pct"]) for s in avail) / float(len(avail))) if avail else 0.0,
        "max_gpu_util_pct": max((float(s["gpu_util_pct"]) for s in avail), default=0.0),
        "max_low_util_streak": max_low_streak,
        "stop_and_fix_triggered": stop_and_fix,
        "samples": list(monitor.samples),
    }
    if stop_and_fix and not trial_cfg.allow_unqualified_diagnostic_eval:
        raise RuntimeError(
            "Rule 3 stop-and-fix triggered: sustained low GPU utilization detected during live HF trial"
        )
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(rep, indent=2) + "\n")
    return rep
