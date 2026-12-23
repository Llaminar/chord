# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI & fail-closed live-HF entrypoint for Chord v8.0 Neural Upscaling (Layer-27 / 5-Layer / Full-T2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.hf_unwrap import select_runtime_dtype_v80, unwrap_text_backbone_v80
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.neural_upscaling.corpus import (
    STRATUM_NAMES_V80,
    UpscalingItemV80,
    _check_locked_panel_quotas_v80,
    build_locked_disjoint_splits_with_world_facts_v80,
)
from chord_v80.neural_upscaling.pipeline import (
    run_neural_upscaling_experiment_v80,
    run_neural_upscaling_smoke_v80,
)
from chord_v80.neural_upscaling.self_test import run_neural_upscaling_self_test_v80
from chord_v80.neural_upscaling.stats_and_gates import _mint_live_execution_token_v80
from chord_v80.neural_upscaling.streaming_fit import VALID_STAGES_V80

__all__ = [
    "DEFAULT_QWEN25_7B_MODEL_ID_V80",
    "DEFAULT_QWEN25_7B_REVISION_V80",
    "GPUMonitorThreadV80",
    "build_neural_upscaling_arg_parser_v80",
    "check_ozaki_fp64_env_v80",
    "main_neural_upscaling_v80",
    "run_live_hf_neural_upscaling_v80",
    "sample_nvidia_smi_v80",
]

DEFAULT_QWEN25_7B_MODEL_ID_V80: str = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_QWEN25_7B_REVISION_V80: str = "a09a35458c702b33eeacc393d103063234e8bc28"


def _host_cpu_time_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def sample_nvidia_smi_v80(
    stage_tag: str,
    *,
    host_cpu_util_pct: float = 0.0,
    step_time_s: float | None = None,
) -> dict[str, Any]:
    """Self-contained Rule 3 GPU/CPU telemetry sampler (0 ``chord_v80.numerics`` imports)."""
    rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    base: dict[str, Any] = {
        "stage": str(stage_tag),
        "host_max_rss_mib": rss_mib,
        "host_cpu_util_pct": float(host_cpu_util_pct),
        "step_time_s": None if step_time_s is None else float(step_time_s),
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {**base, "available": False}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {**base, "available": False}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return {**base, "available": False}
    return {
        **base,
        "available": True,
        "gpu_util_pct": float(parts[0]),
        "mem_util_pct": float(parts[1]),
        "vram_used_mib": float(parts[2]),
        "vram_total_mib": float(parts[3]),
        "power_w": float(parts[4]),
    }


class GPUMonitorThreadV80:
    """Self-contained Rule 3 background GPU/CPU monitor with stop-and-fix enforcement."""

    def __init__(
        self,
        *,
        interval_s: float = 60.0,
        low_gpu_util_threshold_pct: float = 50.0,
        high_cpu_util_threshold_pct: float = 50.0,
        max_consecutive_low_gpu_ticks: int = 3,
        strict_stop_and_fix: bool = False,
    ) -> None:
        self.interval_s = max(0.05, float(interval_s))
        self.low_gpu_util_threshold_pct = float(low_gpu_util_threshold_pct)
        self.high_cpu_util_threshold_pct = float(high_cpu_util_threshold_pct)
        self.max_consecutive_low_gpu_ticks = max(1, int(max_consecutive_low_gpu_ticks))
        self.strict_stop_and_fix = bool(strict_stop_and_fix)
        self.samples: list[dict[str, Any]] = []
        self.step_timings: list[dict[str, Any]] = []
        self.stop_and_fix_alerts: list[dict[str, Any]] = []
        self.stop_and_fix_triggered: bool = False
        self._consecutive_low_gpu: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._t0 = 0.0
        self._last_wall = 0.0
        self._last_cpu = 0.0

    def _cpu_util_pct(self, now_wall: float, now_cpu: float) -> float:
        dw = max(1e-6, now_wall - self._last_wall)
        dc = max(0.0, now_cpu - self._last_cpu)
        self._last_wall = now_wall
        self._last_cpu = now_cpu
        return float(100.0 * dc / dw)

    def _evaluate(self, sample: dict[str, Any]) -> None:
        if not sample.get("available"):
            return
        gpu_u = float(sample.get("gpu_util_pct", 0.0))
        cpu_u = float(sample.get("host_cpu_util_pct") or 0.0)
        is_low = gpu_u < self.low_gpu_util_threshold_pct and (cpu_u >= self.high_cpu_util_threshold_pct or gpu_u < 20.0)
        if is_low:
            self._consecutive_low_gpu += 1
            if self._consecutive_low_gpu >= self.max_consecutive_low_gpu_ticks:
                alert = {
                    "stage": str(sample.get("stage", "")),
                    "gpu_util_pct": gpu_u,
                    "host_cpu_util_pct": cpu_u,
                    "consecutive_ticks": self._consecutive_low_gpu,
                }
                self.stop_and_fix_alerts.append(alert)
                self.stop_and_fix_triggered = True
        else:
            self._consecutive_low_gpu = 0

    def record_step(self, stage_name: str, step_time_s: float) -> dict[str, Any]:
        with self._lock:
            now_w = time.perf_counter()
            cpu_u = self._cpu_util_pct(now_w, _host_cpu_time_s())
            sample = sample_nvidia_smi_v80(stage_name, host_cpu_util_pct=cpu_u, step_time_s=step_time_s)
            sample["elapsed_s"] = float(now_w - self._t0)
            self.samples.append(sample)
            self.step_timings.append(
                {
                    "stage": str(stage_name),
                    "step_time_s": float(step_time_s),
                    "gpu_util_pct": sample.get("gpu_util_pct"),
                    "host_cpu_util_pct": cpu_u,
                }
            )
            self._evaluate(sample)
            if self.strict_stop_and_fix and self.stop_and_fix_triggered:
                raise RuntimeError(f"Rule 3 stop-and-fix triggered at {stage_name!r}: {self.stop_and_fix_alerts[-1]}")
            return sample

    def _run(self) -> None:
        tick = 0
        while not self._stop.wait(self.interval_s):
            tick += 1
            with self._lock:
                now_w = time.perf_counter()
                cpu_u = self._cpu_util_pct(now_w, _host_cpu_time_s())
                s = sample_nvidia_smi_v80(f"periodic_tick_{tick}", host_cpu_util_pct=cpu_u)
                s["elapsed_s"] = float(now_w - self._t0)
                self.samples.append(s)
                self._evaluate(s)

    def __enter__(self) -> GPUMonitorThreadV80:
        self._t0 = time.perf_counter()
        self._last_wall = self._t0
        self._last_cpu = _host_cpu_time_s()
        s0 = sample_nvidia_smi_v80("monitor_start", host_cpu_util_pct=0.0)
        s0["elapsed_s"] = 0.0
        self.samples.append(s0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            now_w = time.perf_counter()
            cpu_u = self._cpu_util_pct(now_w, _host_cpu_time_s())
            s_end = sample_nvidia_smi_v80("monitor_stop", host_cpu_util_pct=cpu_u)
            s_end["elapsed_s"] = float(now_w - self._t0)
            self.samples.append(s_end)


def check_ozaki_fp64_env_v80() -> dict[str, Any]:
    """Verify Ozaki FP64 cuBLAS emulation env vars are active."""
    emul = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION", "")
    strat = os.environ.get("CUBLAS_EMULATION_STRATEGY", "")
    return {
        "ok": (emul == "1") and (strat == "performant"),
        "CUBLAS_EMULATE_DOUBLE_PRECISION": emul,
        "CUBLAS_EMULATION_STRATEGY": strat,
    }


def _tokenize_split_items_v80(
    items: Sequence[UpscalingItemV80],
    tokenizer: Any,
    *,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, Tensor]:
    """Tokenize prompt+answer items into exact causal next-token prediction positions (F12!).

    For prompt tokens ``p_ids`` of length ``P >= 1`` and answer tokens ``a_ids`` of length ``A >= 1``:
    - Truncated/empty-answer items (``P == 0``, ``A == 0``, or ``P >= max_seq_len``) are EXCLUDED.
    - Scored hidden-state indices are ``[P - 1, ..., P + n_kept_ans - 2]``, predicting ``a_ids[:n_kept_ans]``.
    - Emits explicit ``problem_ids`` so variable answer lengths preserve equal per-problem weighting.
    """
    if not items:
        raise ValueError("Cannot tokenize an empty split")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 2:
        raise ValueError(f"max_seq_len must be an int >= 2, got {max_seq_len!r}")
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    pad_i = 0 if pad_id is None else int(pad_id)
    stratum_map = {name: idx for idx, name in enumerate(STRATUM_NAMES_V80)}

    seqs: list[list[int]] = []
    score_ranges: list[tuple[int, int]] = []
    strata_list: list[int] = []
    group_to_prob_id: dict[str, int] = {}
    prob_ids_list: list[int] = []
    kept_indices: list[int] = []
    for item_idx, it in enumerate(items):
        if not it.prompt.strip() or not it.reference_answer.strip():
            continue
        p_ids = list(tokenizer.encode(it.prompt, add_special_tokens=False))
        a_ids = list(tokenizer.encode(f" {it.reference_answer}", add_special_tokens=False))
        # Exclude empty or partially truncated answers so every scored target is complete!
        if len(p_ids) == 0 or len(a_ids) == 0 or (len(p_ids) + len(a_ids)) > max_seq_len:
            continue
        full = p_ids + a_ids
        n_kept_ans = len(a_ids)
        # Causal hidden positions predicting full[P : P + n_kept_ans] are [P - 1 : P - 1 + n_kept_ans]
        pred_start = len(p_ids) - 1
        pred_end = pred_start + n_kept_ans
        seqs.append(full)
        score_ranges.append((pred_start, pred_end))
        strata_list.append(stratum_map[it.stratum])
        pid = group_to_prob_id.setdefault(it.group_id, len(group_to_prob_id))
        prob_ids_list.append(pid)
        kept_indices.append(item_idx)

    if not seqs:
        raise ValueError("All items had empty prompt/answer or exceeded max_seq_len (0 valid scored tokens)")

    max_len = max(len(s) for s in seqs)
    b_sz = len(seqs)
    ids_t = torch.full((b_sz, max_len), pad_i, dtype=torch.long)
    mask_t = torch.zeros((b_sz, max_len), dtype=torch.bool)
    doc_t = torch.zeros((b_sz, max_len), dtype=torch.bool)
    doc_t[:, 0].fill_(True)
    for row_i, (s_ids, (st_pos, en_pos)) in enumerate(zip(seqs, score_ranges, strict=True)):
        s_len = len(s_ids)
        ids_t[row_i, :s_len] = torch.tensor(s_ids, dtype=torch.long)
        mask_t[row_i, st_pos:en_pos].fill_(True)

    scored_idx = torch.nonzero(mask_t.reshape(-1), as_tuple=False).reshape(-1)
    return {
        "input_ids": ids_t.to(device),
        "strata_ids": torch.tensor(strata_list, dtype=torch.long, device=device),
        "problem_ids": torch.tensor(prob_ids_list, dtype=torch.long, device=device),
        "doc_starts": doc_t.to(device),
        "answer_mask": mask_t.to(device),
        "scored_indices": scored_idx.to(device),
        "kept_item_indices": torch.tensor(kept_indices, dtype=torch.long, device=device),
    }


def _load_hf_model_and_tokenizer_v80(
    model_id: str,
    revision: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[nn.Module, Any]:
    """Lazy-import HuggingFace AutoModelForCausalLM & AutoTokenizer strictly inside live GPU mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tok


def _load_manifest_raw_v80(
    manifest_path: str | Path,
) -> tuple[list[UpscalingItemV80], list[tuple[str, str, str]], str]:
    """Load locked JSON corpus manifest returning ``(items, world_facts, manifest_sha256)``."""
    raw_bytes = Path(manifest_path).read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Corpus manifest root must be a JSON object")
    items: list[UpscalingItemV80] = []
    for entry in raw.get("items", ()):
        items.append(
            UpscalingItemV80(
                item_id=str(entry["item_id"]),
                group_id=str(entry["group_id"]),
                stratum=str(entry["stratum"]),
                dataset=str(entry["dataset"]),
                prompt=str(entry["prompt"]),
                reference_answer=str(entry["reference_answer"]),
                condition=str(entry.get("condition", "standard")),
            )
        )
    facts: list[tuple[str, str, str]] = [
        (str(f["entity"]), str(f["attribute"]), str(f["value"])) for f in raw.get("world_facts", ())
    ]
    if not items and not facts:
        raise ValueError(f"Corpus manifest {manifest_path} yielded zero items and zero world_facts")
    return items, facts, manifest_sha


def run_live_hf_neural_upscaling_v80(
    *,
    model_id: str = DEFAULT_QWEN25_7B_MODEL_ID_V80,
    model_revision: str = DEFAULT_QWEN25_7B_REVISION_V80,
    corpus_manifest: str | Path,
    stage: str = "layer27",
    budget_mode: str = "total",
    eps_pct: int = 2,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    max_seq_len: int = 512,
    n_cal_groups_per_stratum: int = 32,
    n_val_groups_per_stratum: int = 8,
    n_eval_groups_per_stratum: int = 16,
    n_boot: int = 2000,
    seed: int = 202654,
    enforce_locked_quotas: bool = False,
    monitor_interval_s: float = 20.0,
    output_json: str | Path | None = None,
    model_loader: Callable[..., tuple[nn.Module, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed live GPU runner for Neural Upscaling (hard-blocks CPU execution!)."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(
            f"--live-hf requires a CUDA GPU (--device cuda); refusing live checkpoint execution on {dev}"
        )
    if model_loader is None and not torch.cuda.is_available():
        raise RuntimeError("--live-hf requires an available CUDA GPU (torch.cuda.is_available() is False)")

    ozaki = check_ozaki_fp64_env_v80()
    if not ozaki["ok"]:
        raise RuntimeError(
            "Ozaki FP64 env must be exported before importing torch: "
            "CUBLAS_EMULATE_DOUBLE_PRECISION=1 and CUBLAS_EMULATION_STRATEGY=performant"
        )

    items, world_facts, manifest_sha = _load_manifest_raw_v80(corpus_manifest)
    split_bundle = build_locked_disjoint_splits_with_world_facts_v80(
        items,
        world_facts,
        n_cal_groups_per_stratum=n_cal_groups_per_stratum,
        n_val_groups_per_stratum=n_val_groups_per_stratum,
        n_eval_groups_per_stratum=n_eval_groups_per_stratum,
        enforce_locked_quotas=enforce_locked_quotas,
    )
    if not split_bundle["disjoint_ok"]:
        raise RuntimeError("Corpus split disjointness check failed")

    dt = select_runtime_dtype_v80(dev, requested=dtype_name)
    loader = _load_hf_model_and_tokenizer_v80 if model_loader is None else model_loader
    with GPUMonitorThreadV80(interval_s=monitor_interval_s, strict_stop_and_fix=True) as mon:
        t_ld = time.perf_counter()
        model, tokenizer = loader(model_id, model_revision, device=dev, dtype=dt)
        mon.record_step("load_hf_model", time.perf_counter() - t_ld)
        batches = {
            s_name: _tokenize_split_items_v80(
                split_bundle["splits"][s_name], tokenizer, max_seq_len=max_seq_len, device=dev
            )
            for s_name in ("calibration", "validation", "evaluation")
        }
        # Re-verify locked panel quotas strictly on items surviving tokenization exclusions (R3-08!)
        eval_kept_idx = batches["evaluation"]["kept_item_indices"].to("cpu").tolist()
        kept_eval_items = [split_bundle["splits"]["evaluation"][i] for i in eval_kept_idx]
        post_tok_quota = _check_locked_panel_quotas_v80(kept_eval_items)
        if enforce_locked_quotas and not post_tok_quota["satisfied"]:
            raise ValueError(f"Post-tokenization locked panel quotas unsatisfied: {post_tok_quota['missing']}")
        live_prov: dict[str, Any] = {
            "model_id": model_id,
            "revision": model_revision,
            "manifest_sha256": manifest_sha,
            "split_sha256": split_bundle["split_sha256"],
            "post_tokenization_quotas_satisfied": bool(post_tok_quota["satisfied"]),
            "corpus_disjoint_ok": bool(split_bundle["disjoint_ok"]),
            "ozaki_fp64_env_ok": bool(ozaki["ok"]),
        }
        if model_loader is None:
            uw_live = unwrap_text_backbone_v80(model)
            tok_live = _mint_live_execution_token_v80(
                model_id=model_id,
                revision=model_revision,
                manifest_sha256=manifest_sha,
                split_sha256=split_bundle["split_sha256"],
                vocab_size=int(uw_live.lm_head.weight.shape[0]),
                d_model=int(uw_live.lm_head.weight.shape[1]),
                n_layers=len(uw_live.decoder_layers),
                post_tokenization_quotas_satisfied=bool(post_tok_quota["satisfied"]),
                corpus_disjoint_ok=bool(split_bundle["disjoint_ok"]),
                ozaki_fp64_env_ok=bool(ozaki["ok"]),
            )
            if tok_live is not None:
                live_prov["runtime_attestation_token"] = tok_live
        report = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage=stage,
            budget_mode=budget_mode,
            eps_pct=eps_pct,
            n_boot=n_boot,
            seed=seed,
            synthetic_verification_only=False,
            enforce_memory_admission=True,
            live_evidence_provenance=live_prov,
            monitor=mon,
            output_json=None,
            extra_provenance={
                "model_id": model_id,
                "model_revision": model_revision,
                "dtype": str(dt),
                "ozaki_fp64_env": ozaki,
                "manifest_sha256": manifest_sha,
                "split_sha256": split_bundle["split_sha256"],
                "corpus_disjoint_ok": split_bundle["disjoint_ok"],
                "locked_quota_check": post_tok_quota,
            },
        )
        report["gpu_monitor"] = {
            "samples_count": len(mon.samples),
            "stop_and_fix_triggered": bool(mon.stop_and_fix_triggered),
            "step_timings": list(mon.step_timings),
        }
        if output_json is not None:
            atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def build_neural_upscaling_arg_parser_v80() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 DLSS-Style Neural Model Upscaling Suite",
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--self-test", action="store_true", help="Run mathematical, ledger & 4-dtype FakeCUDA self-test.")
    mode.add_argument("--smoke", action="store_true", help="Run fast synthetic multi-stratum smoke pipeline.")
    mode.add_argument("--live-hf", action="store_true", help="Run live CUDA HF experiment (fail-closed on CPU).")
    parser.add_argument("--stage", type=str, choices=VALID_STAGES_V80, default="layer27")
    parser.add_argument("--budget-mode", type=str, choices=("total", "mlp", "mlp_total_inc"), default="total")
    parser.add_argument("--eps-pct", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--model-id", type=str, default=DEFAULT_QWEN25_7B_MODEL_ID_V80)
    parser.add_argument("--model-revision", type=str, default=DEFAULT_QWEN25_7B_REVISION_V80)
    parser.add_argument("--corpus-manifest", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=202654)
    parser.add_argument("--output-json", type=str, default=None)
    return parser


def main_neural_upscaling_v80(argv: Sequence[str] | None = None) -> int:
    parser = build_neural_upscaling_arg_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_neural_upscaling_self_test_v80(output_json=args.output_json)
        print(dumps_strict_rfc8259({"passed": res["passed"], "checks": res["checks"]}))
        return 0 if bool(res["passed"]) else 1

    if args.smoke:
        res = run_neural_upscaling_smoke_v80(
            stage=str(args.stage),
            budget_mode=str(args.budget_mode),
            eps_pct=int(args.eps_pct),
            device=str(args.device),
            seed=int(args.seed),
            output_json=args.output_json,
        )
        print(
            dumps_strict_rfc8259(
                {
                    "ok": res["ok"],
                    "stage": res["stage"],
                    "three_way_matched": res["ledgers"]["three_way_match_c5_vs_direct"]["matched"],
                    "verdict": res["gates"]["verdict"],
                }
            )
        )
        return 0 if bool(res["ok"]) else 1

    if args.live_hf:
        try:
            if not args.corpus_manifest:
                raise ValueError("--live-hf requires --corpus-manifest pointing to a locked JSON manifest")
            res = run_live_hf_neural_upscaling_v80(
                model_id=str(args.model_id),
                model_revision=str(args.model_revision),
                corpus_manifest=str(args.corpus_manifest),
                stage=str(args.stage),
                budget_mode=str(args.budget_mode),
                eps_pct=int(args.eps_pct),
                device=str(args.device),
                dtype_name=str(args.dtype),
                max_seq_len=int(args.max_seq_len),
                seed=int(args.seed),
                output_json=args.output_json,
            )
            print(dumps_strict_rfc8259({"ok": res["ok"], "stage": res["stage"], "verdict": res["gates"]["verdict"]}))
            return 0 if bool(res["ok"]) else 1
        except (RuntimeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    parser.print_help()
    return 2
