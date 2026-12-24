# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Live Qwen3.5-4B streaming loader, topology validation, GDN sharing, Rule 3 GPU/CPU monitor & provenance."""

from __future__ import annotations

import gc
import hashlib
import inspect
import os
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from chord_v80.reasoning_anatomy.gsm8k_parser import (
    prompt_initial_think_depth_v80,
    resolve_eos_token_ids_v80,
)
from chord_v80.reasoning_anatomy.pipeline import run_observatory_pipeline_v80
from chord_v80.reasoning_anatomy.types import (
    ReasoningObservatoryConfigV80,
    _unwrap_vocab_head,
    extract_hybrid_layers_v80,
    resolve_vocab_components_v80,
    unwrap_attn_mixer_v80,
)


def _host_cpu_times_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def _host_load1() -> float | None:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return None


def sample_nvidia_smi_v80(
    stage_tag: str,
    *,
    host_cpu_util_pct: float | None = None,
    step_time_s: float | None = None,
) -> dict[str, Any]:
    """Sample live GPU SM/HBM util, host CPU util, load1, step time & RSS (Rule 3 telemetry; safe on CPU)."""
    rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    base: dict[str, Any] = {
        "stage": stage_tag,
        "host_max_rss_mib": rss_mib,
        "host_cpu_util_pct": host_cpu_util_pct,
        "host_load1": _host_load1(),
        "step_time_s": step_time_s,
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
    first = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    if len(first) < 5:
        return {**base, "available": False}
    return {
        **base,
        "available": True,
        "gpu_util_pct": float(first[0]),
        "mem_util_pct": float(first[1]),
        "vram_used_mib": float(first[2]),
        "vram_total_mib": float(first[3]),
        "power_w": float(first[4]),
    }


class GPUMonitorThreadV80:
    """Periodic Rule 3 GPU + host CPU + step-time monitor with stop-and-fix threshold enforcement (`B18`)."""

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

    def _compute_cpu_util_pct(self, now_wall: float, now_cpu: float) -> float:
        dw = max(1e-6, now_wall - self._last_wall)
        dc = max(0.0, now_cpu - self._last_cpu)
        self._last_wall = now_wall
        self._last_cpu = now_cpu
        return float(100.0 * dc / dw)

    def _evaluate_sample(self, sample: dict[str, Any]) -> None:
        if not sample.get("available"):
            return
        gpu_u = float(sample.get("gpu_util_pct", 0.0))
        cpu_u = float(sample.get("host_cpu_util_pct") or 0.0)
        is_low = gpu_u < self.low_gpu_util_threshold_pct and (
            cpu_u >= self.high_cpu_util_threshold_pct or gpu_u < 20.0
        )
        if is_low:
            self._consecutive_low_gpu += 1
            if self._consecutive_low_gpu >= self.max_consecutive_low_gpu_ticks:
                alert = {
                    "stage": str(sample.get("stage", "")),
                    "gpu_util_pct": gpu_u,
                    "host_cpu_util_pct": cpu_u,
                    "consecutive_ticks": self._consecutive_low_gpu,
                    "action": "stop_and_fix_required",
                }
                self.stop_and_fix_alerts.append(alert)
                self.stop_and_fix_triggered = True
                print(
                    f"[Rule 3 STOP-AND-FIX] Low GPU util ({gpu_u:.1f}%) / host CPU ({cpu_u:.1f}%) "
                    f"for {self._consecutive_low_gpu} ticks at {alert['stage']}",
                    file=sys.stderr,
                )
        else:
            self._consecutive_low_gpu = 0

    def record_step(self, stage_name: str, step_time_s: float) -> dict[str, Any]:
        """Record a measured pipeline stage/step duration alongside GPU/CPU util & enforce stop-and-fix (`B18`)."""
        with self._lock:
            if self.strict_stop_and_fix and self.stop_and_fix_triggered:
                raise RuntimeError(
                    f"AGENTS.md Rule 3 stop-and-fix already triggered before {stage_name!r}: "
                    f"{self.stop_and_fix_alerts[-1]}"
                )
            now_w = time.perf_counter()
            cpu_u = self._compute_cpu_util_pct(now_w, _host_cpu_times_s())
            sample = sample_nvidia_smi_v80(stage_name, host_cpu_util_pct=cpu_u, step_time_s=float(step_time_s))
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
            self._evaluate_sample(sample)
            if self.strict_stop_and_fix and self.stop_and_fix_triggered:
                raise RuntimeError(
                    f"AGENTS.md Rule 3 stop-and-fix triggered at {stage_name!r}: {self.stop_and_fix_alerts[-1]}"
                )
            return sample

    def _run(self) -> None:
        tick = 0
        while not self._stop.wait(self.interval_s):
            tick += 1
            with self._lock:
                now_w = time.perf_counter()
                cpu_u = self._compute_cpu_util_pct(now_w, _host_cpu_times_s())
                s = sample_nvidia_smi_v80(f"periodic_tick_{tick}", host_cpu_util_pct=cpu_u)
                s["elapsed_s"] = float(now_w - self._t0)
                self.samples.append(s)
                self._evaluate_sample(s)

    def __enter__(self) -> GPUMonitorThreadV80:
        self._t0 = time.perf_counter()
        self._last_wall = self._t0
        self._last_cpu = _host_cpu_times_s()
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
            cpu_u = self._compute_cpu_util_pct(now_w, _host_cpu_times_s())
            s_end = sample_nvidia_smi_v80("monitor_stop", host_cpu_util_pct=cpu_u)
            s_end["elapsed_s"] = float(now_w - self._t0)
            self.samples.append(s_end)


def sha256_file_v80(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of an artifact file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def resolve_immutable_model_revision_v80(model_id: str, load_meta: dict[str, Any]) -> str:
    """Require an immutable HF commit hash or deterministic local-dir SHA-256 (never ``'unknown'``, ``B19``)."""
    raw_rev = str(load_meta.get("hf_commit_hash") or "").strip()
    if raw_rev and raw_rev.lower() != "unknown":
        return raw_rev
    local_dir = Path(model_id)
    if local_dir.is_dir():
        files = sorted(p for p in local_dir.rglob("*") if p.is_file())
        if files:
            h = hashlib.sha256()
            for fp in files:
                rel = fp.relative_to(local_dir).as_posix()
                h.update(f"{rel}:{fp.stat().st_size}:{sha256_file_v80(fp)}\n".encode())
            return f"local_dir_sha256:{h.hexdigest()}"
    raise RuntimeError(
        "AGENTS.md provenance fail-closed: live HF run requires an immutable hf_commit_hash "
        f"(or non-empty local checkpoint directory), got model_id={model_id!r}, hf_commit_hash={raw_rev!r}."
    )


def validate_student_topology_v80(teacher_model: nn.Module, student_model: nn.Module) -> dict[str, Any]:
    """Validate Student compatibility against Teacher and record exact Iter-5 FFN/Attn/Vocab topology (`B02`)."""
    t_lays = extract_hybrid_layers_v80(teacher_model)
    s_lays = extract_hybrid_layers_v80(student_model)
    if len(t_lays) != len(s_lays):
        raise ValueError(f"Teacher layers ({len(t_lays)}) != Student layers ({len(s_lays)})")
    _, _, t_head, t_v, t_d = resolve_vocab_components_v80(teacher_model)
    _, _, s_head, s_v, s_d = resolve_vocab_components_v80(student_model)
    if t_v != s_v or t_d != s_d:
        raise ValueError(f"Vocab/hidden mismatch: Teacher ({t_v}, {t_d}) vs Student ({s_v}, {s_d})")

    n_gdn = 0
    n_attn = 0
    narrowed_ffn_layers: list[int] = []
    attn_head_changes: list[dict[str, int]] = []
    for tl, sl in zip(t_lays, s_lays, strict=True):
        if tl.kind != sl.kind:
            raise ValueError(f"Layer {tl.layer_idx} kind mismatch: Teacher {tl.kind!r} vs Student {sl.kind!r}")
        if tl.kind == "gdn":
            n_gdn += 1
            for attr in ("num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim", "qkv_dim", "conv_kernel_size"):
                if int(getattr(tl.mixer, attr)) != int(getattr(sl.mixer, attr)):
                    raise ValueError(f"GDN layer {tl.layer_idx} {attr} mismatch between Teacher and Student")
        else:
            n_attn += 1
            t_mx = unwrap_attn_mixer_v80(tl.mixer)
            s_mx = unwrap_attn_mixer_v80(sl.mixer)
            if int(t_mx.head_dim) != int(s_mx.head_dim):
                raise ValueError(f"Attn layer {tl.layer_idx} head_dim mismatch: {t_mx.head_dim} vs {s_mx.head_dim}")
            if int(t_mx.num_q_heads) != int(s_mx.num_q_heads) or int(t_mx.num_kv_heads) != int(s_mx.num_kv_heads):
                attn_head_changes.append(
                    {
                        "layer_idx": tl.layer_idx,
                        "teacher_q_heads": int(t_mx.num_q_heads),
                        "student_q_heads": int(s_mx.num_q_heads),
                        "teacher_kv_heads": int(t_mx.num_kv_heads),
                        "student_kv_heads": int(s_mx.num_kv_heads),
                    }
                )
        wt_d = getattr(getattr(tl.mlp, "down_proj", None), "weight", None)
        ws_d = getattr(getattr(sl.mlp, "down_proj", None), "weight", None)
        if wt_d is not None and ws_d is not None and int(wt_d.shape[1]) != int(ws_d.shape[1]):
            narrowed_ffn_layers.append(tl.layer_idx)

    def _unique_params(mod: nn.Module) -> int:
        seen: set[int] = set()
        tot = 0
        for p in mod.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                tot += int(p.numel())
        return tot

    return {
        "n_layers": len(t_lays),
        "n_gdn_layers": n_gdn,
        "n_attn_layers": n_attn,
        "vocab_size": t_v,
        "hidden_size": t_d,
        "teacher_head_class": type(_unwrap_vocab_head(t_head)).__name__,
        "student_head_class": type(_unwrap_vocab_head(s_head)).__name__,
        "n_physically_narrowed_ffn_layers": len(narrowed_ffn_layers),
        "physically_narrowed_ffn_layers": narrowed_ffn_layers,
        "attn_head_changes": attn_head_changes,
        "teacher_unique_params": _unique_params(teacher_model),
        "student_unique_params": _unique_params(student_model),
    }


def share_unmodified_gdn_weights_v80(teacher_model: nn.Module, student_model: nn.Module) -> int:
    """Pointer-share unmodified Teacher GDN mixers into Student and release duplicate Student GDN storage (``B02``)."""
    t_lays = extract_hybrid_layers_v80(teacher_model)
    s_lays = extract_hybrid_layers_v80(student_model)
    if len(t_lays) != len(s_lays):
        raise ValueError(f"Teacher layers ({len(t_lays)}) != Student layers ({len(s_lays)})")
    shared = 0
    for tl, sl in zip(t_lays, s_lays, strict=True):
        if tl.kind == "gdn" and hasattr(sl.module, "mixer"):
            sl.module.mixer = tl.mixer
            shared += 1
    del t_lays, s_lays
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return shared


def _has_valid_chat_template_v80(chat_tpl: Any) -> bool:
    """Return True iff ``chat_tpl`` is a non-blank string or dict containing at least one non-blank string."""
    if isinstance(chat_tpl, str):
        return bool(chat_tpl.strip())
    if isinstance(chat_tpl, dict):
        return any(isinstance(v, str) and bool(v.strip()) for v in chat_tpl.values())
    return False


def _render_gsm8k_chat_prompt_v80(tokenizer: Any, q_txt: str, *, compute_depth: bool) -> tuple[str, str, int]:
    """Render GSM8K prompt safely and optionally compute exact assistant-suffix ``<think>`` nesting depth."""
    user_content = f"Solve step by step and end with #### <number>.\nQuestion: {q_txt}"
    raw_fallback = (f"{user_content}\nSolution:", "raw_completion", 0)
    chat_tpl = getattr(tokenizer, "chat_template", None)
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not (_has_valid_chat_template_v80(chat_tpl) and callable(apply_fn)):
        return raw_fallback
    messages = [{"role": "user", "content": user_content}]
    try:
        params = inspect.signature(apply_fn).parameters
        accepts_thinking = "enable_thinking" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_thinking = False
    rendered: Any = None
    fmt = "chat_template"
    used_thinking_kw = False
    if accepts_thinking:
        try:
            rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            fmt = "chat_template_thinking"
            used_thinking_kw = True
        except MemoryError:
            raise
        except Exception:
            rendered = None
    if not (isinstance(rendered, str) and rendered.strip()):
        try:
            rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True)
            fmt = "chat_template"
            used_thinking_kw = False
        except MemoryError:
            raise
        except Exception:
            return raw_fallback
    if not (isinstance(rendered, str) and rendered.strip()):
        return raw_fallback
    if not compute_depth:
        return rendered, fmt, 0
    probe_msgs = [{"role": "user", "content": "__CHORD_PROBE__"}]
    probe_kw: dict[str, Any] = {"tokenize": False}
    if used_thinking_kw:
        probe_kw["enable_thinking"] = True
    try:
        probe_gen = apply_fn(probe_msgs, add_generation_prompt=True, **probe_kw)
    except MemoryError:
        raise
    except Exception:
        probe_gen = None
    if isinstance(probe_gen, str) and probe_gen.strip():
        probe_base: Any = None
        try:
            probe_base = apply_fn(probe_msgs, add_generation_prompt=False, **probe_kw)
        except MemoryError:
            raise
        except Exception:
            probe_base = None
        return (
            rendered,
            fmt,
            prompt_initial_think_depth_v80(
                probe_gen,
                base_prompt_str=probe_base if isinstance(probe_base, str) else None,
                user_text="__CHORD_PROBE__",
            ),
        )
    return rendered, fmt, prompt_initial_think_depth_v80(rendered, user_text=user_content)


def format_gsm8k_chat_prompt_with_depth_v80(tokenizer: Any, q_txt: str) -> tuple[str, str, int]:
    """Return ``(prompt_str, prompt_format, initial_think_depth)`` with safe template validation & suffix diff."""
    return _render_gsm8k_chat_prompt_v80(tokenizer, q_txt, compute_depth=True)


def format_gsm8k_chat_prompt_v80(tokenizer: Any, q_txt: str) -> tuple[str, str]:
    """Format a GSM8K question via ChatML thinking template (raw fallback ONLY when no valid ``chat_template``)."""
    prompt_str, fmt, _ = _render_gsm8k_chat_prompt_v80(tokenizer, q_txt, compute_depth=False)
    return prompt_str, fmt


def ensure_live_cuda_device_v80(device_str: str) -> torch.device:
    """Fail-closed CUDA gate per ``AGENTS.md`` Rule 1."""
    dev = torch.device(device_str)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "AGENTS.md Rule 1 fail-closed: --live-hf requires an active CUDA GPU "
            f"(requested device={device_str!r}, cuda_available={torch.cuda.is_available()})."
        )
    return dev


def build_live_observatory_config_v80(
    budgets: Sequence[int],
    *,
    batch_size: int = 16,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    use_cuda_graph: bool = True,
    early_stop_check_every: int = 0,
    decode_logit_dtype: str = "float32",
    seed: int = 20260801,
) -> ReasoningObservatoryConfigV80:
    """Validate and construct ``ReasoningObservatoryConfigV80`` preserving ALL supplied CLI budgets."""
    raw_b = list(budgets)
    if not raw_b or any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in raw_b):
        raise ValueError(f"budgets must contain positive integers, got {budgets!r}")
    b_sorted = tuple(sorted(set(raw_b)))
    cfg = ReasoningObservatoryConfigV80(
        max_new_tokens_short=b_sorted[0],
        max_new_tokens_long=b_sorted[-1],
        explicit_budgets=b_sorted if len(b_sorted) > 2 else None,
        batch_size=int(batch_size),
        max_seq_len=int(max_seq_len),
        vocab_chunk_size=int(vocab_chunk_size),
        use_cuda_graph=bool(use_cuda_graph),
        early_stop_check_every=int(early_stop_check_every),
        decode_logit_dtype=str(decode_logit_dtype),
        seed=int(seed),
    )
    cfg.validate()
    return cfg


def run_observatory_live_hf_v80(
    *,
    model_id: str = "Qwen/Qwen3.5-4B",
    student_checkpoint: str | None = None,
    device: str = "cuda",
    n_problems: int = 100,
    budgets: Sequence[int] = (768, 1536),
    batch_size: int = 16,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    output_json: str | Path | None = None,
    monitor_interval_s: float = 60.0,
    strict_stop_and_fix: bool = True,
    early_stop_check_every: int = 0,
    decode_logit_dtype: str = "float32",
    seed: int = 20260801,
) -> dict[str, Any]:
    """Fail-closed live CUDA launcher for ``Qwen/Qwen3.5-4B`` Teacher vs Iter-5 Student on GSM8K + WT2."""
    dev = ensure_live_cuda_device_v80(device)
    if output_json is None:
        raise ValueError("Live observatory requires explicit --output-json path (never discard live run outputs!)")
    if student_checkpoint is None or not Path(student_checkpoint).is_file():
        raise FileNotFoundError(
            "Live observatory requires --student-checkpoint pointing to the compiled Iter-5 student artifact "
            f"(got {student_checkpoint!r})."
        )
    ckpt_sha256 = sha256_file_v80(student_checkpoint)

    from benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73 import load_hf_qwen35_teacher_streaming
    from datasets import load_dataset

    # B17: verify_hf_parity=False avoids CPU parity forward pass on the live 4B model!
    teacher_model, tokenizer, load_meta = load_hf_qwen35_teacher_streaming(
        model_id, device=dev, teacher_dtype=torch.bfloat16, verify_hf_parity=False
    )
    hf_rev = resolve_immutable_model_revision_v80(model_id, load_meta)
    student_model = torch.load(student_checkpoint, map_location=dev, weights_only=False)
    topology = validate_student_topology_v80(teacher_model, student_model)
    n_shared_gdn = share_unmodified_gdn_weights_v80(teacher_model, student_model)

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    problems: list[dict[str, Any]] = []
    gsm_content_records: list[dict[str, str]] = []
    observed_formats: list[str] = []
    resolved_eos_ids = resolve_eos_token_ids_v80(tokenizer)
    for idx in range(16, min(16 + int(n_problems), len(ds_gsm))):
        row = ds_gsm[idx]
        q_txt = str(row["question"])
        a_txt = str(row["answer"])
        gold = a_txt.split("####")[-1].strip() if "####" in a_txt else a_txt.strip()
        prompt_str, p_fmt, init_depth = format_gsm8k_chat_prompt_with_depth_v80(tokenizer, q_txt)
        if p_fmt not in observed_formats:
            observed_formats.append(p_fmt)
        is_templated = p_fmt != "raw_completion"
        p_ids = [int(x) for x in tokenizer.encode(prompt_str, add_special_tokens=not is_templated)]
        problems.append(
            {
                "problem_id": f"gsm8k_test_{idx}",
                "prompt_ids": p_ids,
                "gold_answer": gold,
                "prompt_format": p_fmt,
                "prompt_initial_think_depth": init_depth,
                "prompt_opens_think": init_depth > 0,
            }
        )
        gsm_content_records.append({"id": f"gsm8k_test_{idx}", "question": q_txt, "gold": gold})
    prompt_format = (
        observed_formats[0]
        if len(observed_formats) == 1
        else ("mixed" if len(observed_formats) > 1 else "raw_completion")
    )

    ds_wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_text = "\n".join(str(x["text"]) for x in ds_wt2 if str(x["text"]).strip())
    wt2_ids = [int(x) for x in tokenizer.encode(wt2_text, add_special_tokens=False)]
    wt2_win_len = min(512, max(2, int(max_seq_len)))
    n_wt2 = min(32, len(wt2_ids) // wt2_win_len)
    wt2_windows = [wt2_ids[i * wt2_win_len : (i + 1) * wt2_win_len] for i in range(n_wt2)]

    cfg = build_live_observatory_config_v80(
        budgets, batch_size=batch_size, max_seq_len=max_seq_len, vocab_chunk_size=vocab_chunk_size,
        use_cuda_graph=True, early_stop_check_every=early_stop_check_every,
        decode_logit_dtype=decode_logit_dtype, seed=seed,
    )
    with GPUMonitorThreadV80(
        interval_s=monitor_interval_s,
        low_gpu_util_threshold_pct=20.0,
        strict_stop_and_fix=strict_stop_and_fix,
    ) as monitor:
        rep = run_observatory_pipeline_v80(
            teacher_model,
            student_model,
            problems,
            wt2_windows,
            tokenizer,
            cfg,
            device=dev,
            dtype=torch.bfloat16,
            output_json=output_json,
            provenance_kwargs={
                "model_id": model_id,
                "model_revision": hf_rev,
                "dataset_splits": {
                    "gsm8k_eval_content": gsm_content_records,
                    "wt2_eval_windows": wt2_windows,
                },
                "extra": {
                    "student_checkpoint_path": str(student_checkpoint),
                    "student_checkpoint_sha256": ckpt_sha256,
                    "shared_gdn_layers": n_shared_gdn,
                    "student_topology": topology,
                    "teacher_load_meta": load_meta,
                    "prompt_format": prompt_format,
                    "prompt_formats_observed": list(observed_formats),
                    "resolved_eos_token_ids": list(resolved_eos_ids),
                },
            },
            extra_telemetry=monitor.samples,
            monitor=monitor,
            synthetic_verification_only=False,
            eos_token_ids=resolved_eos_ids,
        )
    return rep
