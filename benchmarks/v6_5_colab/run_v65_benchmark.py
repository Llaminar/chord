# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Unified Chord v6.5 Training & Evaluation Runner (Stages 1-4 + CPU smoke suite).

Runs ALL four benchmark families under ONE unified training recipe (Astra §5.2) with
zero prose-vs-synthetic toggles, zero `ptr_drop`, zero pointer warmup, deterministic
CUDA replay settings, exact per-step k-factor MuP weight decay, true token-weighted
masked gradient accumulation, true optimizer-step hook tracking, and strict provenance:
  - Peak LR: 1e-3 | Base WD: 0.1 | Betas: (0.9, 0.999) | MuP exact per-step k-factor WD
  - Schedule: 10% linear warmup, cosine decay to 10% of peak
  - Gradient clip: 1.0 | Ordinary cross-entropy | Tied LM embeddings
  - Unified batch rule across ALL 4 stages: B(N) = min(256, floor(16384 / N))
    (honoring `--micro-batch` everywhere, rounded down by at most 1 on T3/T4 to keep
    paired examples aligned across a cumulative episode cursor)
  - Fixed-budget checkpoint evaluation (no test-selected checkpointing)

Note on Stage 1 T1-T5 local horizon:
  `tasks.py` was originally designed around W=16, L=4 (local horizon 60). Under the
  unified W=24, L=4 architecture, the stacked local window horizon is 92; training
  gaps in [80, 92] may fall inside the window horizon, while the fixed evaluation
  gap of 96 remains strictly beyond the 92-token local window horizon.

Stages:
  - `smoke`:  Fast CPU/GPU end-to-end verification of all 4 stages, M1 masked micro-
              batch equivalence, m5 tensor-position slicing, M5 optimizer-step hook,
              M6 control diagnostics, single-pass counterfactual parity, m3 scheduled
              k-factor WD, and B3 provenance/incompatible-resume rejection.
  - `synth`:  Stage 1 — T1-T5 algorithmic stress suite (unified batch rule + Phase-2
              10-gate scoreboard + trained-model rail inversion check).
  - `hazy`:   Stage 2 — Exact upstream HazyResearch Zoology MQAR (7-slice ladder,
              V=8192; default scale=0.2 = 36k scaled train matching repo yardstick,
              pass `--zoology-scale 1.0` for full 180k upstream budget) + athms/mad-lab
              6-task baseline suite (with separated reference vs model diagnostics).
  - `prose`:  Stage 3 — Matched TinyStories d=256, L=6, H=4 (1,500 steps = 24.58M
              tokens, N=512/1024 explicit-FP32 validation PPL + single-pass 96/160/400
              counterfactuals with name/period decomposition).
  - `lag_ab`: Stage 4 — Isolated Delta lag-1 write-alignment A/B comparing
              `(ChordV65 vs ChordV65_LagDelta)` AND `(ChordV65_NoPtr vs ChordV65_NoPtr_LagDelta)`
              on BOTH MAD fuzzy-in-context-recall AND TinyStories prose (reusing
              compatible completed baselines from Stages 2/3 when available).
  - `all`:    Stages 1 + 2 + 3 + 4 sequentially.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = REPO_ROOT / "benchmarks" / "v6_4_colab"
HAZY_DIR = REPO_ROOT / "benchmarks" / "hazy_yardstick"
V65_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V64_DIR, HAZY_DIR, V65_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v61 as v61  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v64 as v64  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402
import run_v61_benchmark as r61  # noqa: E402
import tasks as synth_tasks  # noqa: E402

_RHAZY_MOD = None


def get_rhazy():
    """Lazy import of `run_hazy_yardstick` so Stage 1/3/smoke do not require PyYAML (fixes n3)."""
    global _RHAZY_MOD
    if _RHAZY_MOD is None:
        import run_hazy_yardstick as _rh  # noqa: E402
        _RHAZY_MOD = _rh
    return _RHAZY_MOD


MODEL_REGISTRY = {cls.__name__: cls for cls in v65.VARIANTS}
MODEL_REGISTRY["ChordV64_Full"] = v64.ChordV64_Full
MODEL_REGISTRY["ChordV64_Full_NoPtr"] = v64.ChordV64_Full_NoPtr
MODEL_REGISTRY["StdDense"] = md.StdDense

STAGE4_LAG_PAIR_MAP = {
    "both": (("ChordV65", "ChordV65_LagDelta"), ("ChordV65_NoPtr", "ChordV65_NoPtr_LagDelta")),
    "ptr": (("ChordV65", "ChordV65_LagDelta"),),
    "noptr": (("ChordV65_NoPtr", "ChordV65_NoPtr_LagDelta"),),
}
SUPPORTED_STAGE4_PAIRS = frozenset(STAGE4_LAG_PAIR_MAP["both"])

SYNTH_TASK_ORDER = list(r61.SCHEDULE.keys())
MAD_TASK_ORDER = (
    "in-context-recall",
    "noisy-in-context-recall",
    "fuzzy-in-context-recall",
    "selective-copying",
    "compression",
    "memorization",
)

# Unified recipe constants (Astra §5.2)
UNIFIED_PEAK_LR = 1e-3
UNIFIED_WD = 0.1
UNIFIED_BETAS = (0.9, 0.999)
UNIFIED_EPS = 1e-8
UNIFIED_WARMUP_FRAC = 0.10
UNIFIED_MIN_LR_FRAC = 0.10
UNIFIED_TOKEN_BUDGET = 16_384
UNIFIED_MAX_BATCH = 256
UNIFIED_GRAD_CLIP = 1.0
UNIFIED_WINDOW = 24
UNIFIED_CHUNK_SIZE = 32
UNIFIED_ALPHA = 1.0


_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def git_sha(repo_dir: Path | str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def is_valid_git_sha(sha) -> bool:
    """Return True iff `sha` is a valid 7-to-40 hex git commit hash (fixes R3-3)."""
    return isinstance(sha, str) and bool(_GIT_SHA_RE.fullmatch(sha))


def require_git_sha(repo_dir: Path | str, label: str) -> str:
    """Resolve and validate a genuine git commit SHA for provenance-tracked repos (fixes R3-3)."""
    sha = git_sha(repo_dir)
    if not is_valid_git_sha(sha):
        raise ValueError(
            f"Could not resolve valid git commit SHA for {label} at {repo_dir} (got {sha!r})"
        )
    return sha


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_source_hashes() -> dict[str, str]:
    tracked = {
        "models_chord_v65.py": V65_DIR / "models_chord_v65.py",
        "run_v65_benchmark.py": V65_DIR / "run_v65_benchmark.py",
        "models_chord_v64.py": V64_DIR / "models_chord_v64.py",
        "models_chord_v63.py": V61_DIR / "models_chord_v63.py",
        "models_chord_v62.py": V61_DIR / "models_chord_v62.py",
        "models_chord_v61.py": V61_DIR / "models_chord_v61.py",
        "models_dense.py": V61_DIR / "models_dense.py",
        "tasks.py": V61_DIR / "tasks.py",
        "run_v61_benchmark.py": V61_DIR / "run_v61_benchmark.py",
        "run_hazy_yardstick.py": HAZY_DIR / "run_hazy_yardstick.py",
    }
    return {k: file_sha256(p) for k, p in tracked.items() if p.is_file()}


def _reject_json_constant(token: str):
    raise ValueError(f"Nonstandard JSON constant `{token}` is forbidden")


def _safe_round(val: float | None, digits: int = 5) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _round_keep_nf(val: float, digits: int = 5) -> float:
    """Round finite floats while keeping NaN/±Inf intact for recursive sanitization (R3-1)."""
    fv = float(val)
    return round(fv, digits) if math.isfinite(fv) else fv


def _sanitize_json_numbers(obj, path: str = ""):
    """Recursively replace every non-finite float (NaN/±Inf) with None and record dotted paths
    so strict `json.dump(..., allow_nan=False)` ALWAYS persists failure evidence (fixes R3-1).
    """
    nonfinite_paths: list[str] = []

    def _walk(val, p: str):
        if isinstance(val, bool) or val is None:
            return val
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, (float, np.floating)):
            fv = float(val)
            if not math.isfinite(fv):
                nonfinite_paths.append(p or "<root>")
                return None
            return fv
        if isinstance(val, dict):
            return {k: _walk(v, f"{p}.{k}" if p else str(k)) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_walk(v, f"{p}[{i}]") for i, v in enumerate(val)]
        return val

    return _walk(obj, path), nonfinite_paths


def _finalize_arm_record(rec: dict, train_ok: bool = True, extra_reasons: list[str] | None = None) -> dict:
    """Sanitize all numeric fields recursively and set authoritative `status` + `nonfinite_diagnostics`."""
    clean, nf_paths = _sanitize_json_numbers(rec)
    reasons = list(extra_reasons or [])
    if not train_ok:
        reasons.append("nonfinite_training_endpoint")
    if nf_paths:
        reasons.extend(f"nonfinite:{p}" for p in nf_paths[:32])
    if reasons:
        clean["status"] = "failed_nonfinite"
        clean["nonfinite_diagnostics"] = {
            "nonfinite_value_count": len(nf_paths),
            "paths": nf_paths[:32],
            "reasons": reasons[:32],
        }
    else:
        clean["status"] = "completed"
    return clean


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save_json(path: Path | str, obj: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def refuse_overwrite_non_smoke(path: Path, overwrite: bool = False) -> None:
    """Permit implicit smoke replacement ONLY for positively identified v6.5 smoke outputs (fixes R3-3)."""
    if overwrite or not path.exists():
        return
    try:
        prev = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except Exception as exc:
        raise ValueError(f"Refusing to overwrite unreadable file {path} from smoke stage: {exc}") from exc
    is_smoke_file = (
        isinstance(prev, dict)
        and isinstance(prev.get("meta"), dict)
        and isinstance(prev.get("smoke"), dict)
        and set(prev.keys()) == {"kind", "meta", "smoke"}
        and prev.get("kind") == "chord_v65_smoke"
    )
    if not is_smoke_file:
        raise ValueError(
            f"Refusing to overwrite non-smoke file {path} with smoke output "
            "(pass --overwrite or use a separate --out path)"
        )


def workload_fingerprint(
    kind: str,
    meta: dict,
    args,
    device: torch.device,
    extra: dict | None = None,
) -> dict:
    """Workload-specific provenance fingerprint governing arm resume & Stage 4 reuse (fixes R2-2)."""
    fp = {
        "kind": kind,
        "chord_sha": meta["chord_sha"],
        "source_sha256": meta["source_sha256"],
        "unified_recipe": meta["unified_recipe"],
        "train_precision": "AMP_FP16" if device.type == "cuda" else "FP32",
        "micro_batch": int(args.micro_batch),
        "eval_micro_batch": int(args.eval_micro_batch),
    }
    if kind == "synth":
        fp.update({"dim": 128, "depth": 4, "heads": 4, "max_len": 384, "t2_supervision": args.t2_supervision})
    elif kind == "zoology":
        fp.update({
            "hazy_dim": int(args.hazy_dim),
            "hazy_depth": int(args.hazy_depth),
            "hazy_heads": int(args.hazy_heads),
            "zoology_scale": float(args.zoology_scale),
            "zoology_epochs": int(args.zoology_epochs),
            "zoology_sha": meta.get("zoology_sha"),
        })
    elif kind == "mad":
        fp.update({
            "hazy_dim": int(args.hazy_dim),
            "hazy_depth": int(args.hazy_depth),
            "hazy_heads": int(args.hazy_heads),
            "mad_epochs": int(args.mad_epochs),
            "mad_mem_epochs": int(args.mad_mem_epochs),
            "mad_sha": meta.get("mad_sha"),
        })
    elif kind == "prose":
        fp.update({
            "lm_dim": int(args.lm_dim),
            "lm_depth": int(args.lm_depth),
            "prose_steps": int(args.prose_steps),
        })
    if extra:
        fp.update(extra)
    return fp


def _parse_canonical_seed(seed_str: str) -> int | None:
    """Parse strictly canonical ASCII base-10 integer spelling (rejects `073`, `-0`, non-ASCII,
    and oversized strings exceeding Python's int-str digit limit — fixes R6-1 & R7-1).
    """
    if not isinstance(seed_str, str) or not re.fullmatch(r"(?:0|-?[1-9][0-9]*)", seed_str):
        return None
    try:
        seed_int = int(seed_str)
    except ValueError:
        return None
    if seed_str != str(seed_int):
        return None
    return seed_int


def _parse_arm_key(arm_key: str) -> tuple[str, int] | None:
    """Parse `{model}__s{seed}` -> `(model_name, seed_int)` with canonical seed spelling (fixes R6-1)."""
    if not isinstance(arm_key, str) or "__s" not in arm_key:
        return None
    model_name, seed_str = arm_key.rsplit("__s", 1)
    seed_int = _parse_canonical_seed(seed_str)
    if not model_name or seed_int is None:
        return None
    return model_name, seed_int


def _record_identity_matches(
    record: dict,
    fp: dict,
    expected_model: str | None = None,
    expected_seed: int | None = None,
    expected_task: str | None = None,
) -> bool:
    """Validate arm-level model, seed, workload task, and train_precision against its
    container key and workload fingerprint (fixes R5-1).
    """
    if not isinstance(record, dict) or not isinstance(fp, dict):
        return False
    kind = fp.get("kind")
    model_val = record.get("model")
    if not isinstance(model_val, str) or model_val not in MODEL_REGISTRY:
        return False
    if expected_model is not None and model_val != expected_model:
        return False
    if record.get("train_precision") != fp.get("train_precision"):
        return False
    if kind == "synth":
        task_val = record.get("task")
        req_seed = record.get("requested_seed")
        eff_seed = record.get("effective_seed")
        if expected_task is not None and task_val != expected_task:
            return False
        if task_val != fp.get("task") or task_val not in SYNTH_TASK_ORDER:
            return False
        if not (isinstance(req_seed, int) and not isinstance(req_seed, bool)):
            return False
        if not (isinstance(eff_seed, int) and not isinstance(eff_seed, bool)):
            return False
        if expected_seed is not None and req_seed != expected_seed:
            return False
        if eff_seed != req_seed + SYNTH_TASK_ORDER.index(task_val):
            return False
    elif kind == "mad":
        task_val = record.get("task")
        seed_val = record.get("seed")
        if expected_task is not None and task_val != expected_task:
            return False
        if task_val != fp.get("task") or task_val not in MAD_TASK_ORDER:
            return False
        if not (isinstance(seed_val, int) and not isinstance(seed_val, bool)):
            return False
        if expected_seed is not None and seed_val != expected_seed:
            return False
    elif kind in ("zoology", "prose"):
        seed_val = record.get("seed")
        if not (isinstance(seed_val, int) and not isinstance(seed_val, bool)):
            return False
        if expected_seed is not None and seed_val != expected_seed:
            return False
        if "task" in record and record.get("task") is not None:
            return False
    else:
        return False
    return True


def is_compatible_completed_arm(
    record,
    expected_fp: dict,
    expected_model: str | None = None,
    expected_seed: int | None = None,
    expected_task: str | None = None,
) -> bool:
    """Return True iff `record` is a validated completed run with exact non-empty matching
    fingerprint AND matching model/seed/task/precision identity (fixes R3-2 & R5-1).
    """
    return (
        isinstance(expected_fp, dict)
        and bool(expected_fp)
        and isinstance(record, dict)
        and record.get("status") == "completed"
        and isinstance(record.get("fingerprint"), dict)
        and bool(record.get("fingerprint"))
        and record.get("fingerprint") == expected_fp
        and _record_identity_matches(
            record,
            expected_fp,
            expected_model=expected_model,
            expected_seed=expected_seed,
            expected_task=expected_task,
        )
    )


def ensure_arm_compatible_or_absent(
    container: dict,
    key: str,
    expected_fp: dict,
    force_rerun: bool,
    expected_model: str | None = None,
    expected_seed: int | None = None,
    expected_task: str | None = None,
) -> bool:
    """Return True to skip (already completed & identity/fingerprint compatible), False to run,
    or raise ValueError on mismatch (fixes R2-2 & R5-1).
    """
    if key not in container:
        return False
    if expected_model is None and expected_seed is None:
        parsed = _parse_arm_key(key)
        if parsed is not None:
            expected_model, expected_seed = parsed
    if expected_task is None and isinstance(expected_fp, dict) and expected_fp.get("kind") in ("synth", "mad"):
        expected_task = expected_fp.get("task")
    rec = container[key]
    if is_compatible_completed_arm(
        rec,
        expected_fp,
        expected_model=expected_model,
        expected_seed=expected_seed,
        expected_task=expected_task,
    ):
        return not force_rerun
    if force_rerun:
        return False
    raise ValueError(
        f"Existing entry `{key}` is incomplete or has an incompatible identity/workload fingerprint "
        "(pass --force-rerun or --overwrite to replace)"
    )


def invalidate_stage4_deltas_for_arm(paired_deltas: dict, section: str, arm_key: str) -> None:
    """Remove any Stage 4 paired delta in `section` referencing `arm_key` (or noncanonical keys)
    BEFORE rerunning (fixes R3-2 & R6-1).
    """
    if not isinstance(paired_deltas, dict):
        return
    parsed_arm = _parse_arm_key(arm_key)
    if parsed_arm is None:
        return
    model_name, seed_int = parsed_arm
    for dk in list(paired_deltas.keys()):
        parsed_dk = _parse_delta_key(dk)
        if parsed_dk is None:
            paired_deltas.pop(dk, None)
            continue
        _, _, base_m, lag_m, dk_seed = parsed_dk
        if dk_seed == seed_int and model_name in (lag_m, base_m) and isinstance(paired_deltas.get(dk), dict):
            paired_deltas[dk].pop(section, None)
            if not paired_deltas[dk]:
                paired_deltas.pop(dk, None)


def _finite_number(val) -> bool:
    return isinstance(val, (int, float, np.floating)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_delta_key(dk: str) -> tuple[str, str, str, str, int] | None:
    """Parse `{lag_m}_minus_{base_m}__s{seed}` -> `(base_key, lag_key, base_m, lag_m, seed)`
    strictly restricted to `SUPPORTED_STAGE4_PAIRS` and canonical integer seed spelling (fixes R5-1 & R6-1).
    """
    if not isinstance(dk, str) or "__s" not in dk:
        return None
    stem, seed_str = dk.rsplit("__s", 1)
    seed_int = _parse_canonical_seed(seed_str)
    if seed_int is None or "_minus_" not in stem:
        return None
    lag_m, base_m = stem.split("_minus_", 1)
    if (base_m, lag_m) not in SUPPORTED_STAGE4_PAIRS:
        return None
    return f"{base_m}__s{seed_int}", f"{lag_m}__s{seed_int}", base_m, lag_m, seed_int


def _fp_matches_run_provenance(fp, kind: str, meta: dict, prose_cache: dict | None) -> bool:
    """Validate that an arm's workload fingerprint matches the active run's top-level provenance (R4-3)."""
    if not isinstance(fp, dict) or not fp or not isinstance(meta, dict):
        return False
    if fp.get("kind") != kind:
        return False
    for key in ("chord_sha", "source_sha256", "unified_recipe"):
        if fp.get(key) != meta.get(key):
            return False
    if "device" in meta:
        expected_prec = "AMP_FP16" if str(meta["device"]).startswith("cuda") else "FP32"
        if fp.get("train_precision") != expected_prec:
            return False
    if kind == "mad":
        if fp.get("task") != "fuzzy-in-context-recall":
            return False
        if not is_valid_git_sha(fp.get("mad_sha")) or not is_valid_git_sha(meta.get("mad_sha")):
            return False
        if fp.get("mad_sha") != meta.get("mad_sha"):
            return False
    elif kind == "prose":
        cache_sha = prose_cache.get("sha256") if isinstance(prose_cache, dict) else None
        if not isinstance(cache_sha, str) or not cache_sha:
            return False
        if fp.get("prose_cache_sha256") != cache_sha:
            return False
    return True


def _compute_mad_fuzzy_delta(bf, lf) -> dict | None:
    if not (isinstance(bf, dict) and isinstance(lf, dict)):
        return None
    bf_fin, lf_fin = bf.get("final"), lf.get("final")
    if not (isinstance(bf_fin, dict) and isinstance(lf_fin, dict)):
        return None
    vals = (
        lf_fin.get("micro_acc"), bf_fin.get("micro_acc"),
        lf_fin.get("loss"), bf_fin.get("loss"),
        lf.get("ms_per_step"), bf.get("ms_per_step"),
    )
    if not all(_finite_number(v) for v in vals):
        return None
    return {
        "delta_micro_acc": round(float(vals[0]) - float(vals[1]), 5),
        "delta_loss": round(float(vals[2]) - float(vals[3]), 5),
        "delta_ms_per_step": round(float(vals[4]) - float(vals[5]), 2),
    }


def _compute_prose_delta(bp, lp) -> dict | None:
    if not (isinstance(bp, dict) and isinstance(lp, dict)):
        return None
    bm, lm = bp.get("metrics"), lp.get("metrics")
    if not (isinstance(bm, dict) and isinstance(lm, dict)):
        return None
    b512, l512 = bm.get("512"), lm.get("512")
    b1024, l1024 = bm.get("1024"), lm.get("1024")
    if not all(isinstance(d, dict) for d in (b512, l512, b1024, l1024)):
        return None
    vals = (
        l512.get("ppl"), b512.get("ppl"),
        l1024.get("ppl"), b1024.get("ppl"),
        lp.get("ms_per_step"), bp.get("ms_per_step"),
    )
    if not all(_finite_number(v) for v in vals):
        return None
    return {
        "delta_ppl_512": round(float(vals[0]) - float(vals[1]), 4),
        "delta_ppl_1024": round(float(vals[2]) - float(vals[3]), 4),
        "delta_ms_per_step": round(float(vals[4]) - float(vals[5]), 2),
    }


def reconcile_stage4_paired_deltas(
    out: dict,
    ab_pairs=(),
    seeds=(),
    expected_fp_fuzzy: dict | None = None,
    expected_fp_prose: dict | None = None,
) -> None:
    """Validate & recompute EVERY Stage 4 paired delta against run provenance and finite source
    metrics, removing any stale, unverifiable, tampered, or fingerprintless entry (fixes R3-2 & R4-3).
    """
    lag_ab = out.setdefault("lag_ab", {"mad_fuzzy": {}, "prose": {}, "paired_deltas": {}})
    paired_deltas = lag_ab.setdefault("paired_deltas", {})
    mad_fuzzy = lag_ab.get("mad_fuzzy", {}) if isinstance(lag_ab.get("mad_fuzzy"), dict) else {}
    prose = lag_ab.get("prose", {}) if isinstance(lag_ab.get("prose"), dict) else {}
    meta = out.get("meta", {})
    prose_cache = out.get("prose_cache")

    def _valid_retained_pair(a, b, kind: str, base_m: str, lag_m: str, seed_int: int) -> bool:
        task_req = "fuzzy-in-context-recall" if kind == "mad" else None
        return (
            isinstance(a, dict) and isinstance(b, dict)
            and a.get("status") == "completed" and b.get("status") == "completed"
            and isinstance(a.get("fingerprint"), dict) and bool(a.get("fingerprint"))
            and a.get("fingerprint") == b.get("fingerprint")
            and _fp_matches_run_provenance(a["fingerprint"], kind, meta, prose_cache)
            and _record_identity_matches(
                a, a["fingerprint"], expected_model=base_m, expected_seed=seed_int, expected_task=task_req
            )
            and _record_identity_matches(
                b, b["fingerprint"], expected_model=lag_m, expected_seed=seed_int, expected_task=task_req
            )
        )

    # 1. Scrub & recompute EVERY pre-existing paired_deltas entry (even for skipped workloads!)
    for dk in list(paired_deltas.keys()):
        raw_entry = paired_deltas.get(dk)
        parsed = _parse_delta_key(dk)
        if not isinstance(raw_entry, dict) or parsed is None:
            paired_deltas.pop(dk, None)
            continue
        bk, lk, base_m, lag_m, seed_int = parsed
        cleaned: dict = {}
        if "mad_fuzzy" in raw_entry:
            bf, lf = mad_fuzzy.get(bk), mad_fuzzy.get(lk)
            if _valid_retained_pair(bf, lf, "mad", base_m, lag_m, seed_int):
                recomp = _compute_mad_fuzzy_delta(bf, lf)
                if recomp is not None:
                    cleaned["mad_fuzzy"] = recomp
        if "prose" in raw_entry:
            bp, lp = prose.get(bk), prose.get(lk)
            if _valid_retained_pair(bp, lp, "prose", base_m, lag_m, seed_int):
                recomp = _compute_prose_delta(bp, lp)
                if recomp is not None:
                    cleaned["prose"] = recomp
        if cleaned:
            paired_deltas[dk] = cleaned
        else:
            paired_deltas.pop(dk, None)

    # 2. Recompute active Stage 4 pairs strictly against the current expected workload fingerprints & identities
    for seed in seeds:
        seed_int = int(seed)
        for base_m, lag_m in ab_pairs:
            if (base_m, lag_m) not in SUPPORTED_STAGE4_PAIRS:
                continue
            bk, lk = f"{base_m}__s{seed_int}", f"{lag_m}__s{seed_int}"
            dk = f"{lag_m}_minus_{base_m}__s{seed_int}"
            entry = dict(paired_deltas.get(dk, {})) if isinstance(paired_deltas.get(dk), dict) else {}

            if expected_fp_fuzzy is not None:
                entry.pop("mad_fuzzy", None)
                bf, lf = mad_fuzzy.get(bk), mad_fuzzy.get(lk)
                if (
                    is_compatible_completed_arm(
                        bf, expected_fp_fuzzy, expected_model=base_m, expected_seed=seed_int,
                        expected_task="fuzzy-in-context-recall",
                    )
                    and is_compatible_completed_arm(
                        lf, expected_fp_fuzzy, expected_model=lag_m, expected_seed=seed_int,
                        expected_task="fuzzy-in-context-recall",
                    )
                    and _fp_matches_run_provenance(expected_fp_fuzzy, "mad", meta, prose_cache)
                ):
                    recomp = _compute_mad_fuzzy_delta(bf, lf)
                    if recomp is not None:
                        entry["mad_fuzzy"] = recomp

            if expected_fp_prose is not None:
                entry.pop("prose", None)
                bp, lp = prose.get(bk), prose.get(lk)
                if (
                    is_compatible_completed_arm(bp, expected_fp_prose, expected_model=base_m, expected_seed=seed_int)
                    and is_compatible_completed_arm(lp, expected_fp_prose, expected_model=lag_m, expected_seed=seed_int)
                    and _fp_matches_run_provenance(expected_fp_prose, "prose", meta, prose_cache)
                ):
                    recomp = _compute_prose_delta(bp, lp)
                    if recomp is not None:
                        entry["prose"] = recomp

            if entry:
                paired_deltas[dk] = entry
            else:
                paired_deltas.pop(dk, None)


def load_compatible_results(path: Path, expected_meta: dict, overwrite: bool = False) -> dict:
    """Load existing results JSON with strict provenance validation (fixes B3, R2-2, R3-3, R4-3)."""
    for up_k in ("zoology_sha", "mad_sha"):
        if up_k in expected_meta and not is_valid_git_sha(expected_meta[up_k]):
            raise ValueError(f"Expected metadata has invalid `{up_k}`: {expected_meta[up_k]!r}")
    base = {
        "meta": expected_meta,
        "runs": [],
        "synth": {},
        "zoology": {},
        "mad": {},
        "prose": {},
        "lag_ab": {"mad_fuzzy": {}, "prose": {}, "paired_deltas": {}},
    }
    if overwrite or not path.exists():
        return base
    try:
        prev = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except Exception as exc:
        raise ValueError(f"Malformed or nonstandard JSON at {path}: {exc}") from exc
    if not isinstance(prev, dict) or "meta" not in prev or not isinstance(prev["meta"], dict):
        raise ValueError(f"Existing file {path} is missing required provenance `meta`")

    prev_meta = prev["meta"]
    for key in ("chord_sha", "source_sha256", "unified_recipe"):
        if prev_meta.get(key) != expected_meta.get(key):
            raise ValueError(
                f"Refusing to merge into incompatible results file {path}: mismatch on `{key}` "
                "(pass --overwrite to replace)"
            )
    # Require valid upstream git SHAs whenever upstream sections are non-empty or SHA keys exist (R3-3)
    prev_lag = prev.get("lag_ab") if isinstance(prev.get("lag_ab"), dict) else {}
    has_lag_mad_delta = any(
        isinstance(v, dict) and "mad_fuzzy" in v
        for v in (prev_lag.get("paired_deltas") or {}).values()
    ) if isinstance(prev_lag.get("paired_deltas"), dict) else False
    if prev.get("zoology") and not is_valid_git_sha(prev_meta.get("zoology_sha")):
        raise ValueError(
            f"Existing results file {path} has zoology data with invalid/missing `zoology_sha`: "
            f"{prev_meta.get('zoology_sha')!r}"
        )
    if (prev.get("mad") or prev_lag.get("mad_fuzzy") or has_lag_mad_delta) and not is_valid_git_sha(prev_meta.get("mad_sha")):
        raise ValueError(
            f"Existing results file {path} has MAD data with invalid/missing `mad_sha`: "
            f"{prev_meta.get('mad_sha')!r}"
        )

    for up_k in ("zoology_sha", "mad_sha"):
        if up_k in prev_meta and not is_valid_git_sha(prev_meta[up_k]):
            raise ValueError(f"Existing results file {path} has invalid `{up_k}`: {prev_meta[up_k]!r}")
        if up_k in prev_meta and up_k in expected_meta and prev_meta[up_k] != expected_meta[up_k]:
            raise ValueError(
                f"Refusing to merge into results file {path} with mismatched `{up_k}` "
                f"({prev_meta[up_k]} != {expected_meta[up_k]})"
            )
        if up_k in prev_meta and up_k not in expected_meta:
            expected_meta[up_k] = prev_meta[up_k]

    merged = dict(base)
    for k in ("runs", "synth", "zoology", "mad", "prose", "prose_cache"):
        if k in prev:
            merged[k] = prev[k]
    if "lag_ab" in prev and isinstance(prev["lag_ab"], dict):
        merged["lag_ab"] = {
            "mad_fuzzy": dict(prev["lag_ab"].get("mad_fuzzy", {})),
            "prose": dict(prev["lag_ab"].get("prose", {})),
            "paired_deltas": dict(prev["lag_ab"].get("paired_deltas", {})),
        }
    merged["meta"] = expected_meta
    # Immediately validate/recompute/scrub any pre-existing Stage 4 deltas before ANY save (fixes R4-3)
    reconcile_stage4_paired_deltas(merged)
    return merged


def configure_determinism(device: torch.device):
    """Configure deterministic CUDA replay settings (fixes M3)."""
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unified_batch_size(
    seq_len: int, max_examples: int | None = None, pair_aligned: bool = False
) -> int:
    """Exact Astra §5.2 batch rule: B(N) = min(256, floor(16384 / N)), clamped to [1, max_examples].

    When `pair_aligned=True` (required for paired T3/T4 synthetic episodes), floors odd
    sizes > 1 down by 1 (`2 * (B(N) // 2)`) so pairs stay aligned across the episode cursor.
    """
    bs = min(UNIFIED_MAX_BATCH, max(1, UNIFIED_TOKEN_BUDGET // max(1, int(seq_len))))
    if max_examples is not None:
        bs = min(bs, max(1, int(max_examples)))
    if pair_aligned and bs >= 2 and (bs % 2 == 1):
        bs -= 1
    return bs


def unified_lr(step: int, total_steps: int, peak_lr: float = UNIFIED_PEAK_LR) -> float:
    """10% linear warmup followed by cosine decay to 10% of peak (one-based step)."""
    total_steps = max(1, int(total_steps))
    warmup = max(1, int(round(UNIFIED_WARMUP_FRAC * total_steps)))
    if step <= warmup:
        return peak_lr * (step / warmup)
    if total_steps <= warmup:
        return peak_lr
    progress = min(1.0, (step - warmup) / (total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (UNIFIED_MIN_LR_FRAC + (1.0 - UNIFIED_MIN_LR_FRAC) * cosine)


def set_optimizer_lr(opt: torch.optim.Optimizer, lr: float):
    """Update ALL parameter groups respecting per-group MuP `lr_mult` AND exact scheduled
    per-step k-factor weight decay (`ClosMonarch.lean:244-250`, fixes m3).
    """
    for g in opt.param_groups:
        lr_mult = float(g.get("lr_mult", 1.0))
        g["lr"] = lr * lr_mult
        k = int(g.get("monarch_factors", 1))
        base_wd = float(g.get("base_wd", 0.0))
        if k > 1 and base_wd > 0.0:
            g["weight_decay"] = v65.exact_k_factor_wd(lr, base_wd, k, lr_mult)


def build_unified_param_groups(model: nn.Module, peak_lr: float, wd: float) -> list[dict]:
    """Build consistent unified MuP + norm-no-decay + scheduled k-factor WD parameter groups
    across ALL models including `ChordV65`, `ChordV64_Full`, `ChordV64_Full_NoPtr`, `StdDense`,
    and `MADAutoEncoderWrapperV65` (fixes R2-5, m3, m4).
    """
    no_decay_ids = set()
    for mod in model.modules():
        if isinstance(mod, v65.SuffixCopyPointerV65):
            no_decay_ids.add(id(mod.bias_table))
        elif isinstance(mod, v65.DeepTerminalCopyReadoutV65):
            no_decay_ids.add(id(mod.gamma))
        elif isinstance(mod, (md.RMSNorm, v63.PerHeadRMSNorm, nn.LayerNorm)):
            for p in mod.parameters():
                no_decay_ids.add(id(p))

    special_ids = set()
    buckets = {}
    for mod in model.modules():
        if isinstance(mod, v62.ClosMonarchLinear):
            lr_mult = float(mod.mu_p_lr_mult())
            k = int(mod.factors)
            wd_leg = v65.exact_k_factor_wd(peak_lr, wd, k, lr_mult)
            key = (k, round(lr_mult, 12))
            for p in mod.parameters():
                if p.requires_grad:
                    special_ids.add(id(p))
                    buckets.setdefault(key, [lr_mult, wd_leg, []])[2].append(p)
        elif isinstance(mod, v62.HMonLowRankLinear):
            k = 2
            wd_leg = v65.exact_k_factor_wd(peak_lr, wd, k, 1.0)
            key = (k, 1.0)
            for p in (mod.u.weight, mod.v.weight):
                if p.requires_grad:
                    special_ids.add(id(p))
                    buckets.setdefault(key, [1.0, wd_leg, []])[2].append(p)

    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad or id(p) in special_ids:
            continue
        if p.ndim < 2 or id(p) in no_decay_ids:
            no_decay.append(p)
        else:
            decay.append(p)

    groups = []
    if decay:
        groups.append({
            "params": decay, "lr": peak_lr, "weight_decay": wd,
            "lr_mult": 1.0, "monarch_factors": 1, "base_wd": wd,
        })
    if no_decay:
        groups.append({
            "params": no_decay, "lr": peak_lr, "weight_decay": 0.0,
            "lr_mult": 1.0, "monarch_factors": 1, "base_wd": 0.0,
        })
    for (k, _), (lr_mult, wd_leg, params) in sorted(buckets.items()):
        groups.append({
            "params": params,
            "lr": peak_lr * lr_mult,
            "weight_decay": wd_leg,
            "lr_mult": lr_mult,
            "monarch_factors": k,
            "base_wd": wd,
        })
    return groups


def make_unified_optimizer(
    model: nn.Module, peak_lr: float = UNIFIED_PEAK_LR, wd: float = UNIFIED_WD
) -> tuple[torch.optim.Optimizer, list[int]]:
    """Create unified AdamW optimizer + true post-step execution counter hook (fixes M5 & R2-5)."""
    groups = build_unified_param_groups(model, peak_lr, wd)
    opt = torch.optim.AdamW(groups, lr=peak_lr, betas=UNIFIED_BETAS, eps=UNIFIED_EPS)
    step_counter = [0]

    def _on_step(_opt, _args, _kwargs):
        step_counter[0] += 1

    opt.register_step_post_hook(_on_step)
    return opt, step_counter


def build_model(
    model_name: str,
    vocab_size: int,
    dim: int,
    depth: int,
    heads: int,
    max_len: int,
    device: torch.device,
) -> nn.Module:
    """Instantiate any supported model under the unified Chord v6.5 configuration."""
    cls = MODEL_REGISTRY[model_name]
    if issubclass(cls, v65.ChordV65):
        model = cls(
            vocab=vocab_size,
            dim=dim,
            depth=depth,
            n_heads=heads,
            max_len=max_len,
            tie_embeddings=True,
            contextual_keys=False,
            scaled_init=False,
            window=UNIFIED_WINDOW,
            chunk_size=UNIFIED_CHUNK_SIZE,
            use_lattice_reversible=True,
            alpha=UNIFIED_ALPHA,
            delta_solver="triangular",
        )
    elif issubclass(cls, v64.ChordV64):
        model = cls(
            vocab=vocab_size,
            dim=dim,
            depth=depth,
            n_heads=heads,
            max_len=max_len,
            tie_embeddings=True,
            contextual_keys=False,
            scaled_init=False,
            window=UNIFIED_WINDOW,
            chunk_size=UNIFIED_CHUNK_SIZE,
            use_lattice_reversible=True,
            copy_boost=True,
            alpha=UNIFIED_ALPHA,
            delta_solver="triangular",
            ptr_drop=0.0,
        )
    else:
        model = cls(
            vocab=vocab_size,
            dim=dim,
            depth=depth,
            n_heads=heads,
            max_len=max_len,
            tie_embeddings=True,
            contextual_keys=False,
            scaled_init=False,
        )
    return model.to(device)


class MADAutoEncoderWrapperV65(nn.Module):
    """Exact upstream MAD AutoEncoder bottleneck (mad/model/auto_encoder.py), self-contained
    without eager PyYAML imports, cleanly dropping unused LM head/norm_f/boost/terminal_readout.
    """
    def __init__(self, encoder: nn.Module, vocab_size: int, dim: int, max_length: int, posemb_fn):
        super().__init__()
        self.encoder = encoder
        self.encoder.head = nn.Identity()
        self.encoder.norm_f = nn.Identity()
        if hasattr(self.encoder, "boost") and self.encoder.boost is not None:
            self.encoder.boost = None
        if hasattr(self.encoder, "terminal_readout") and self.encoder.terminal_readout is not None:
            self.encoder.terminal_readout = None
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_length = max_length
        self.register_buffer("dec_position_embeds", posemb_fn(max_length, dim), persistent=False)
        self.decoder = nn.Sequential(
            md.RMSNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            md.RMSNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.unembed = nn.Sequential(
            md.RMSNorm(dim),
            nn.Linear(dim, vocab_size),
        )
        with torch.no_grad():
            for mod in (self.decoder, self.unembed):
                for m in mod.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, mean=0.0, std=0.02)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, n = input_ids.shape
        st = self.encoder.states(input_ids)
        h = (st.u + st.v) * 0.5 if isinstance(st, v65.ChordState) else st[0]
        encoding = h[:, -1]
        pos = self.dec_position_embeds[:n].to(device=encoding.device, dtype=encoding.dtype)
        return self.unembed(self.decoder(encoding.unsqueeze(1) + pos.unsqueeze(0)))

    def qkvo_parameters(self) -> int:
        if hasattr(self.encoder, "qkvo_parameters"):
            return int(self.encoder.qkvo_parameters())
        return sum(
            md.count_params(b.attn.wq) + md.count_params(b.attn.wk)
            + md.count_params(b.attn.wv) + md.count_params(b.attn.wo)
            for b in self.encoder.blocks
        )


def eval_micro_and_macro(
    preds_all: torch.Tensor, targets_all: torch.Tensor, vocab_size: int, ignore_index: int = -100
) -> tuple[float, float]:
    """Exact micro token accuracy and macro per-present-class recall."""
    mask = targets_all != ignore_index
    if not mask.any():
        return 0.0, 0.0
    p = preds_all[mask]
    t = targets_all[mask]
    micro = float((p == t).float().mean().item())
    totals = torch.bincount(t, minlength=vocab_size)
    correct = torch.bincount(t[p == t], minlength=vocab_size)
    present = totals > 0
    macro = float((correct[present].float() / totals[present].float()).mean().item())
    return micro, macro


@torch.no_grad()
def eval_mad_generic(
    model: nn.Module,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    vocab_size: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    model.eval()
    preds_list = []
    total_loss, n_tok = 0.0, 0
    nonfinite_logits = False
    for start in range(0, len(test_x), batch_size):
        x = test_x[start:start + batch_size].to(device, non_blocking=True)
        y = test_y[start:start + batch_size].to(device, non_blocking=True)
        with md.autocast_fp16(use_amp):
            logits = model(x)
        if not bool(torch.isfinite(logits).all().item()):
            nonfinite_logits = True
        mask = y != -100
        cnt = int(mask.sum().item())
        if cnt > 0:
            total_loss += float(
                F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
            )
            n_tok += cnt
        preds_list.append(logits.argmax(dim=-1).cpu())
    preds_all = torch.cat(preds_list, dim=0)
    micro, macro = eval_micro_and_macro(preds_all, test_y, vocab_size, ignore_index=-100)
    mean_loss = total_loss / max(1, n_tok)
    ppl = math.exp(min(mean_loss, 50.0)) if math.isfinite(mean_loss) else float("nan")
    return {
        "micro_acc": micro,
        "macro_acc": macro,
        "loss": mean_loss,
        "ppl": ppl,
        "nonfinite_logits": nonfinite_logits,
    }


def model_param_stats(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    is_ae = isinstance(model, MADAutoEncoderWrapperV65)
    enc = model.encoder if is_ae else model
    emb_p = sum(p.numel() for p in enc.emb.parameters() if p.requires_grad)
    body = sum(p.numel() for p in enc.blocks.parameters() if p.requires_grad)
    if hasattr(model, "qkvo_parameters"):
        qkvo = int(model.qkvo_parameters())
    else:
        qkvo = sum(
            md.count_params(b.attn.wq) + md.count_params(b.attn.wk)
            + md.count_params(b.attn.wv) + md.count_params(b.attn.wo)
            for b in enc.blocks
        )
    stats = {"total": int(total), "body": int(body), "emb": int(emb_p), "qkvo": int(qkvo)}
    if hasattr(enc, "pointer_parameters"):
        stats["pointer"] = int(enc.pointer_parameters())
    return stats


def effective_arm_meta(model: nn.Module, use_amp: bool, eval_precision: str) -> dict:
    """Accurate per-arm metadata (fixes n3 — no misleading global claims)."""
    is_ae = isinstance(model, MADAutoEncoderWrapperV65)
    enc = model.encoder if is_ae else model
    is_rev = bool(getattr(enc, "use_lattice_reversible", False))
    is_tied = False if is_ae else bool(
        hasattr(enc, "emb") and hasattr(enc, "head") and getattr(enc.head, "weight", None) is enc.emb.weight
    )
    return {
        "effective_tie_embeddings": is_tied,
        "effective_reversible": is_rev,
        "effective_packed_rails": bool(getattr(enc, "packed_rails", False)) if is_rev else False,
        "train_precision": "AMP_FP16" if use_amp else "FP32",
        "eval_precision": eval_precision,
    }


def memory_snapshot(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"peak_allocated_mb": 0.0, "peak_reserved_mb": 0.0}
    return {
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1),
    }


@torch.no_grad()
def verify_trained_invert(model: nn.Module, sample_ids: torch.Tensor, use_amp: bool) -> dict | None:
    """Verify 0-bit-flip `invert(advance)` on the trained model (fixes M3 & R4-2).

    Preserves genuine `FloatingPointError` (from `quantize_checked` on nonfinite/overflowed
    states) as failure diagnostics while letting structural routing errors (`ValueError`/
    `TypeError`) and finite reversibility bugs (`RuntimeError`) propagate loudly.
    """
    target = model.encoder if isinstance(model, MADAutoEncoderWrapperV65) else model
    if not isinstance(target, v65.ChordV65):
        return None
    target.eval()
    ids = sample_ids[:2]
    try:
        with md.autocast_fp16(use_amp):
            x0 = target.emb(ids)
            q0 = v65.quantize_checked(x0)
            route = v65.suffix_backoff_plan(ids, max_order=target.suffix_orders) if target.pointer else None
            st0 = v65.ChordState(v62.dequantize(q0), v62.dequantize(q0), q0.clone(), q0.clone(), ids, route)
            end = target.advance(st0)
            u_rec, v_rec = target.invert(end.uq, end.vq, ids=ids, slots=route)
    except FloatingPointError as exc:
        return {
            "changed_ints": None,
            "precision": "AMP_FP16" if use_amp else "FP32",
            "nonfinite_error": str(exc),
        }
    changed = [int((u_rec != q0).sum()), int((v_rec != q0).sum())]
    if changed != [0, 0]:
        raise RuntimeError(f"Trained-model reversible invert mismatch: {changed}")
    return {"changed_ints": changed, "precision": "AMP_FP16" if use_amp else "FP32"}


def _step_batch_micro(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    step_counter: list[int],
    scaler,
    x: torch.Tensor,
    y: torch.Tensor,
    micro_batch: int,
    use_amp: bool,
    positions=None,
    t2_supervision: str = "query",
    t2_labels: torch.Tensor | None = None,
) -> dict:
    """Unified micro-batched forward/backward/clip/step with exact masked token weighting
    (fixes M1), per-row `positions` slicing (fixes m5), true optimizer-step hook tracking
    (fixes M5), and non-crashing preservation of real numerical exceptions (fixes R4-2).
    """
    batch = x.size(0)
    micro = min(max(1, int(micro_batch)), batch)
    valid_total = int(y.ne(-100).sum().item())
    if valid_total == 0:
        raise ValueError("Training batch has zero non-ignored target tokens")

    pos_is_per_row = torch.is_tensor(positions) and positions.ndim >= 1 and positions.size(0) == batch
    opt.zero_grad(set_to_none=True)
    ce_sum_total = torch.zeros((), device=x.device, dtype=torch.float32)
    aux_total = torch.zeros((), device=x.device, dtype=torch.float32)
    enc = model.encoder if isinstance(model, MADAutoEncoderWrapperV65) else model
    if isinstance(enc, v65.ChordV65):
        enc.reset_reversible_counters()

    try:
        for j in range(0, batch, micro):
            xi = x[j:j + micro]
            yi = y[j:j + micro]
            pos_i = positions[j:j + micro] if pos_is_per_row else positions
            ex_weight = xi.size(0) / float(batch)
            with md.autocast_fp16(use_amp):
                if t2_labels is not None and t2_supervision != "query":
                    logits, aux = r61.compose(model, xi, t2_labels[j:j + micro], t2_supervision)
                    ce_sum = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        yi.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = (ce_sum / float(valid_total)) + aux * ex_weight
                    aux_total += (aux.detach().float() * ex_weight)
                else:
                    logits = model(xi) if pos_i is None else model(xi, positions=pos_i)
                    ce_sum = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        yi.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = ce_sum / float(valid_total)
            scaler.scale(loss).backward()
            ce_sum_total += ce_sum.detach().float()
            del logits, ce_sum, loss
    except FloatingPointError as exc:
        step_fallbacks = enc.get_reversible_fallbacks() if isinstance(enc, v65.ChordV65) else 0
        opt.zero_grad(set_to_none=True)
        if use_amp:
            scaler.update(max(1.0, scaler.get_scale() * 0.5))
        return {
            "loss": float("nan"),
            "step_ran": False,
            "nonfinite_loss": True,
            "norm_overflow": False,
            "fallbacks": step_fallbacks,
            "numerical_error": str(exc),
        }

    step_fallbacks = enc.get_reversible_fallbacks() if isinstance(enc, v65.ChordV65) else 0

    loss_val = float((ce_sum_total / float(valid_total) + aux_total).item())
    if not math.isfinite(loss_val):
        opt.zero_grad(set_to_none=True)
        if use_amp:
            scaler.update(max(1.0, scaler.get_scale() * 0.5))
        return {
            "loss": loss_val,
            "step_ran": False,
            "nonfinite_loss": True,
            "norm_overflow": False,
            "fallbacks": step_fallbacks,
            "numerical_error": None if use_amp else f"Nonfinite training loss in FP32: {loss_val}",
        }

    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), UNIFIED_GRAD_CLIP, error_if_nonfinite=False
    )
    norm_finite = bool(torch.isfinite(norm).item())
    before = step_counter[0]
    norm_overflow = False

    if not norm_finite:
        if use_amp:
            any_nonfinite_grad = any(
                not bool(torch.isfinite(p.grad).all().item())
                for p in model.parameters()
                if p.grad is not None
            )
            if any_nonfinite_grad:
                # Standard GradScaler overflow path: scaler skips opt.step() and backs off scale.
                scaler.step(opt)
                scaler.update()
            else:
                # Aggregate FP32 grad norm overflowed despite finite individual grads (fixes M5):
                # refuse to apply weight decay via an unskipped opt.step().
                norm_overflow = True
                opt.zero_grad(set_to_none=True)
                scaler.update(max(1.0, scaler.get_scale() * 0.5))
        else:
            norm_overflow = True
            opt.zero_grad(set_to_none=True)
            return {
                "loss": loss_val,
                "step_ran": False,
                "nonfinite_loss": False,
                "norm_overflow": True,
                "fallbacks": step_fallbacks,
                "numerical_error": "Nonfinite gradient norm in FP32",
            }
    else:
        scaler.step(opt)
        scaler.update()

    step_ran = step_counter[0] > before
    return {
        "loss": loss_val,
        "step_ran": step_ran,
        "nonfinite_loss": False,
        "norm_overflow": norm_overflow,
        "fallbacks": step_fallbacks,
        "numerical_error": None,
    }


# ---------------------------------------------------------------------------
# Preflight Dependency & Upstream Revision Check
# ---------------------------------------------------------------------------

def required_mad_tasks(stage: str, args) -> list[str]:
    """Exact ordered MAD tasks required by `stage` & `args`, shared by preflight and loader (fixes R3-4)."""
    if getattr(args, "skip_mad", False) or stage not in ("hazy", "lag_ab", "all"):
        return []
    tasks: list[str] = []
    if stage in ("hazy", "all"):
        for t in args.mad_tasks:
            if t not in tasks:
                tasks.append(t)
    if stage in ("lag_ab", "all"):
        if "fuzzy-in-context-recall" not in tasks:
            tasks.append("fuzzy-in-context-recall")
    return tasks


def load_mad_task_configs(mad_dir: Path | str, tasks: list[str]) -> dict[str, dict]:
    """Load ONLY the requested MAD task baseline YAMLs (exact parity with `run_hazy_yardstick`, fixes R3-4)."""
    import yaml  # Lazy import so non-MAD stages require zero PyYAML

    cfgs: dict[str, dict] = {}
    for task in tasks:
        cfg_path = Path(mad_dir) / "configs" / "tasks" / f"{task}.yml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            yml = yaml.safe_load(f)
        if not isinstance(yml, dict) or not isinstance(yml.get("baseline"), dict):
            raise ValueError(f"MAD task config {cfg_path} is missing required `baseline` mapping")
        base = dict(yml["baseline"])
        base.setdefault("num_test_examples", 1_280)
        cfgs[task] = base
    return cfgs


def preflight_stage(stage: str, args) -> None:
    """Verify upstream repos, commit SHAs, and Python dependencies before spending GPU credits."""
    if stage in ("hazy", "all") and not args.skip_zoology:
        zdir = Path(args.zoology_dir)
        if not (zdir / "zoology" / "data" / "multiquery_ar.py").is_file():
            raise FileNotFoundError(
                f"Zoology repo not found at {zdir} (missing zoology/data/multiquery_ar.py)"
            )
        require_git_sha(zdir, "Zoology")
        for pkg in ("pydantic", "pandas", "wandb"):
            if importlib.util.find_spec(pkg) is None:
                raise ImportError(
                    f"Upstream Zoology requires `{pkg}` installed (pip install {pkg}) before running Stage 2"
                )
    mad_tasks_needed = required_mad_tasks(stage, args)
    if mad_tasks_needed:
        mdir = Path(args.mad_dir)
        req_files = [
            mdir / "mad" / "data" / "instances.py",
            mdir / "mad" / "model" / "layers" / "featurization" / "posemb.py",
        ]
        for tname in mad_tasks_needed:
            req_files.append(mdir / "configs" / "tasks" / f"{tname}.yml")
        for rf in req_files:
            if not rf.is_file():
                raise FileNotFoundError(f"MAD-Lab repo incomplete at {mdir} (missing {rf})")
        require_git_sha(mdir, "MAD-Lab")
        if importlib.util.find_spec("yaml") is None:
            raise ImportError("MAD-Lab requires PyYAML (`pip install pyyaml`)")
    if stage in ("prose", "lag_ab", "all") and not getattr(args, "skip_prose", False):
        for pkg in ("datasets", "tokenizers"):
            if importlib.util.find_spec(pkg) is None:
                raise ImportError(
                    f"TinyStories prose stage requires `{pkg}` installed (pip install {pkg})"
                )


# ---------------------------------------------------------------------------
# Diagnostics: MAD Fuzzy Stratification (Fixes M6) & Single-Pass Counterfactuals
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_fuzzy_diagnostics(
    model: nn.Module,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    vocab_size: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """Evaluate MAD fuzzy recall separating common reference coverage from genuine model
    pointer diagnostics (fixes M6: zero fabricated abstention for control/NoPtr models).
    """
    model.eval()
    preds_all = []
    total_loss, n_tok = 0.0, 0
    nonfinite_logits = False
    vpos_correct = [0, 0, 0]
    vpos_total = [0, 0, 0]
    max_run_len = 0

    ref_uni_hit, ref_suf3_hit, ref_total = 0, 0, 0

    is_v65_ptr = isinstance(model, v65.ChordV65) and model.pointer and model.terminal_readout is not None
    is_v64_ptr = isinstance(model, v64.ChordV64) and model.pointer
    has_model_ptr = is_v65_ptr or is_v64_ptr

    m_hit_ok = m_hit_tot = m_miss_ok = m_miss_tot = 0
    by_match_len = {
        m: {"count": 0, "correct": 0, "pi0_sum": 0.0, "copy_weight_sum": 0.0} for m in range(4)
    }

    for start in range(0, len(test_x), batch_size):
        x = test_x[start:start + batch_size].to(device, non_blocking=True)
        y = test_y[start:start + batch_size].to(device, non_blocking=True)
        with md.autocast_fp16(use_amp):
            if is_v65_ptr:
                st = model.states(x)
                logits = model.read(st)
            else:
                st = None
                logits = model(x)
        if not bool(torch.isfinite(logits).all().item()):
            nonfinite_logits = True
        mask = y != -100
        cnt = int(mask.sum().item())
        if cnt > 0:
            total_loss += float(
                F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
            )
            n_tok += cnt
        preds = logits.argmax(dim=-1)
        preds_all.append(preds.cpu())

        # 1. Common reference-planner coverages (identical for EVERY model!)
        ref_uni_route = v65.suffix_backoff_plan(x, max_order=1, validate_ids=False)
        ref_uni_slots, _ = v65.unpack_route(ref_uni_route)
        ref_uni_ids = x.gather(1, ref_uni_slots.clamp_min(0).flatten(1)).view_as(ref_uni_slots)
        ref_uni_in = ((ref_uni_ids == y.unsqueeze(-1)) & (ref_uni_slots >= 0)).any(dim=-1)

        ref_s3_route = v65.suffix_backoff_plan(x, max_order=3, validate_ids=False)
        ref_s3_slots, _ = v65.unpack_route(ref_s3_route)
        ref_s3_ids = x.gather(1, ref_s3_slots.clamp_min(0).flatten(1)).view_as(ref_s3_slots)
        ref_s3_in = ((ref_s3_ids == y.unsqueeze(-1)) & (ref_s3_slots >= 0)).any(dim=-1)

        # 2. Genuine model routing & scorer diagnostics (ONLY when the model actually has a pointer!)
        model_in_cpu = m0_cpu = pi0_cpu = copy_cpu = None
        if is_v65_ptr:
            route = st.slots
            m_slots, m_lens = v65.unpack_route(route)
            m_ids = x.gather(1, m_slots.clamp_min(0).flatten(1)).view_as(m_slots)
            m_in = ((m_ids == y.unsqueeze(-1)) & (m_slots >= 0)).any(dim=-1)
            h_full = model.norm_f((st.u + st.v) * 0.5)
            w_m, pi_null_m, _ = model.terminal_readout.scorer.weights_with_probs(h_full, route)
            model_in_cpu = m_in.cpu().tolist()
            m0_cpu = m_lens[..., 0].cpu().tolist()
            pi0_cpu = pi_null_m.cpu().tolist()
            copy_cpu = w_m.sum(dim=-1).cpu().tolist()
        elif is_v64_ptr:
            # Genuine v6.4 Layer-0 unigram slots & retention-weighted selector mass (no null softmax)
            m_slots = v63.last_2_successors_guarded(x)
            m_ids = x.gather(1, m_slots.clamp_min(0).flatten(1)).view_as(m_slots)
            m_in = ((m_ids == y.unsqueeze(-1)) & (m_slots >= 0)).any(dim=-1)
            emb = model.emb(x)
            init_x = model.blocks[0].norm1(v62.dequantize(v62.quantize(emb)))
            w64 = model.blocks[0].mixer.pointer.weights(init_x, m_slots)
            model_in_cpu = m_in.cpu().tolist()
            m0_cpu = (m_slots[..., 0] >= 0).long().cpu().tolist()
            copy_cpu = w64.sum(dim=-1).cpu().tolist()

        mask_cpu = mask.cpu().tolist()
        correct_cpu = (preds == y).cpu().tolist()
        u_hit_cpu = ref_uni_in.cpu().tolist()
        s3_hit_cpu = ref_s3_in.cpu().tolist()

        for b_i in range(len(mask_cpu)):
            run_idx = 0
            for t_i, is_scored in enumerate(mask_cpu[b_i]):
                if not is_scored:
                    run_idx = 0
                    continue
                max_run_len = max(max_run_len, run_idx + 1)
                vp = min(run_idx, 2)
                run_idx += 1
                ok = int(correct_cpu[b_i][t_i])
                vpos_total[vp] += 1
                vpos_correct[vp] += ok
                ref_total += 1
                ref_uni_hit += int(u_hit_cpu[b_i][t_i])
                ref_suf3_hit += int(s3_hit_cpu[b_i][t_i])

                if has_model_ptr:
                    if model_in_cpu[b_i][t_i]:
                        m_hit_tot += 1
                        m_hit_ok += ok
                    else:
                        m_miss_tot += 1
                        m_miss_ok += ok
                    ml = min(max(int(m0_cpu[b_i][t_i]), 0), 3)
                    bkt = by_match_len[ml]
                    bkt["count"] += 1
                    bkt["correct"] += ok
                    bkt["copy_weight_sum"] += float(copy_cpu[b_i][t_i])
                    if pi0_cpu is not None:
                        bkt["pi0_sum"] += float(pi0_cpu[b_i][t_i])

    preds_cat = torch.cat(preds_all, dim=0)
    micro, macro = eval_micro_and_macro(preds_cat, test_y, vocab_size, ignore_index=-100)
    mean_loss = total_loss / max(1, n_tok)

    model_routing = None
    if has_model_ptr:
        ml_summary = {}
        for ml, d in by_match_len.items():
            c = d["count"]
            ml_summary[f"m{ml}"] = {
                "count": c,
                "acc": round(d["correct"] / max(1, c), 5) if c else None,
                "mean_pi0": (_round_keep_nf(d["pi0_sum"] / max(1, c), 5) if (c and is_v65_ptr) else None),
                "mean_copy_weight": _round_keep_nf(d["copy_weight_sum"] / max(1, c), 5) if c else None,
            }
        model_routing = {
            "pointer_kind": "v65_suffix_null" if is_v65_ptr else "v64_unigram_l0",
            "candidate_coverage": round(m_hit_tot / max(1, m_hit_tot + m_miss_tot), 5),
            "acc_when_cand_present": round(m_hit_ok / max(1, m_hit_tot), 5) if m_hit_tot else None,
            "acc_when_cand_absent": round(m_miss_ok / max(1, m_miss_tot), 5) if m_miss_tot else None,
            "by_match_len": ml_summary,
        }

    ppl_val = math.exp(min(mean_loss, 50.0)) if math.isfinite(mean_loss) else float("nan")
    return {
        "micro_acc": _round_keep_nf(micro, 5),
        "macro_acc": _round_keep_nf(macro, 5),
        "loss": _round_keep_nf(mean_loss, 5),
        "ppl": _round_keep_nf(ppl_val, 4),
        "nonfinite_logits": nonfinite_logits,
        "scored_tokens": n_tok,
        "max_value_run_len": max_run_len,
        "value_pos_acc": {
            f"pos{i + 1}": round(vpos_correct[i] / max(1, vpos_total[i]), 5) if vpos_total[i] else None
            for i in range(3)
        },
        "reference_coverage": {
            "unigram": round(ref_uni_hit / max(1, ref_total), 5),
            "suffix3": round(ref_suf3_hit / max(1, ref_total), 5),
        },
        "model_routing": model_routing,
    }


@torch.no_grad()
def eval_prose_validation(model: nn.Module, val, length: int, device: torch.device, tokens: int = r61.VAL_TOKENS) -> dict:
    """Identical target offsets `1..tokens` to `r61.validation` with explicit FP32 CE."""
    assert tokens % length == 0 and len(val) >= tokens + 1
    model.eval()
    use_amp = device.type == "cuda"
    data = torch.from_numpy(val[:tokens + 1].astype(np.int64)).to(device)
    x, y = data[:-1].view(-1, length), data[1:].view(-1, length)
    total = torch.zeros((), device=device, dtype=torch.float64)
    nonfinite_logits = False
    step_b = max(1, 4096 // length)
    for i in range(0, len(x), step_b):
        with md.autocast_fp16(use_amp):
            logits = model(x[i:i + step_b])
        if not bool(torch.isfinite(logits).all().item()):
            nonfinite_logits = True
        loss = F.cross_entropy(
            logits.float().flatten(0, 1), y[i:i + step_b].reshape(-1), reduction="sum"
        )
        total += loss.double()
    ce = float(total) / tokens
    ppl = math.exp(ce) if (math.isfinite(ce) and ce < 700.0) else (float("inf") if (math.isfinite(ce) and ce >= 700.0) else float("nan"))
    return {
        "ce": ce,
        "ppl": ppl,
        "nonfinite_logits": nonfinite_logits,
        "tokens": tokens,
        "blocks": tokens // length,
        "precision": "AMP_FP16_forward_FP32_ce" if use_amp else "FP32",
    }


@torch.no_grad()
def counterfactual_with_decomposition(model: nn.Module, prepared: dict, device: torch.device) -> dict:
    """Single-pass counterfactual scoring matching `r61.counterfactual` verbatim while
    computing exact additive `name_only + period_only == total` decomposition and
    guarded paired t-statistics (`paired_t = None` when degenerate, fixes n2 & R3-1).
    """
    model.eval()
    metrics = {}
    for tier, items in prepared.items():
        tot_scores, name_scores, period_scores = [], [], []
        nonfinite_logits = False
        for batch in r61.batches(items, 8):
            length = max(len(full) - 1 for full, _ in batch)
            ids = torch.tensor(
                [full[:-1] + [0] * (length + 1 - len(full)) for full, _ in batch],
                dtype=torch.long,
                device=device,
            )
            rows, times, targets, is_last = [], [], [], []
            for row, (full, start) in enumerate(batch):
                for i in range(start, len(full)):
                    rows.append(row)
                    times.append(i - 1)
                    targets.append(full[i])
                    is_last.append(i == len(full) - 1)
            rows_t = torch.tensor(rows, device=device)
            times_t = torch.tensor(times, device=device)
            targets_t = torch.tensor(targets, device=device)
            # Matches r61.continuation_scores: ordinary FP32 inference across full history
            states = model.states(ids)
            if isinstance(states, v65.ChordState):
                logits = model.read(states.batch(rows_t), positions=times_t)
            else:
                logits = model.read(tuple(x[rows_t, times_t] for x in states))
            if not bool(torch.isfinite(logits).all().item()):
                nonfinite_logits = True
            logp = (-F.cross_entropy(logits.float(), targets_t, reduction="none")).cpu().double()
            t_sum = torch.zeros(len(batch), dtype=torch.float64)
            n_sum = torch.zeros(len(batch), dtype=torch.float64)
            p_sum = torch.zeros(len(batch), dtype=torch.float64)
            for r_i, lp, last_flag in zip(rows, logp.tolist(), is_last):
                t_sum[r_i] += lp
                if last_flag:
                    p_sum[r_i] += lp
                else:
                    n_sum[r_i] += lp
            tot_scores.append(t_sum)
            name_scores.append(n_sum)
            period_scores.append(p_sum)

        tot_v = torch.cat(tot_scores).view(-1, 2, 2)
        name_v = torch.cat(name_scores).view(-1, 2, 2)
        per_v = torch.cat(period_scores).view(-1, 2, 2)
        if bool(torch.isfinite(tot_v).all() and torch.isfinite(name_v).all() and torch.isfinite(per_v).all()):
            assert float((tot_v - (name_v + per_v)).abs().max()) < 1e-12

        orig, edit = (tot_v[:, :, 0] - tot_v[:, :, 1]).unbind(1)
        a, b = orig > 0, edit < 0
        diffs = (orig - edit).numpy()
        finite_diffs = bool(np.isfinite(diffs).all())
        std = float(np.std(diffs, ddof=1)) if (len(diffs) > 1 and finite_diffs) else 0.0
        if len(diffs) > 1 and finite_diffs and math.isfinite(std) and std > 0.0:
            paired_t = round(float(np.mean(diffs) / (std / math.sqrt(len(diffs)))), 3)
            degenerate = False
        else:
            paired_t = None
            degenerate = True

        def _part(v: torch.Tensor) -> dict:
            o, e = (v[:, :, 0] - v[:, :, 1]).unbind(1)
            return {
                "delta_D": float((o - e).mean()),
                "both_correct": r61.rate((o > 0) & (e < 0)),
            }

        metrics[tier] = {
            "tokens": synth_tasks.TIERS.get(tier, None),
            "pairs": int(len(orig)),
            "both_correct": r61.rate(a & b),
            "single_correct": r61.rate(torch.cat((a, b))),
            "delta_D": float((orig - edit).mean()),
            "paired_t": paired_t,
            "paired_t_degenerate": degenerate,
            "nonfinite_logits": nonfinite_logits,
            "positive_pairs": int(np.sum(diffs > 0.0)) if finite_diffs else 0,
            "name_only": _part(name_v),
            "period_only": _part(per_v),
            "precision": "FP32",
            "D_original": orig.tolist(),
            "D_edited": edit.tolist(),
        }
    return metrics


# ---------------------------------------------------------------------------
# Stage 1: T1-T5 Synthetic Suite with True Unified Batch Rule (Fixes B1 & m7)
# ---------------------------------------------------------------------------

def unified_synthetic_batch(task: str, cursor: int, rng: random.Random, smoke: bool = False):
    """Sample layout first, measure exact N, apply B(N) = min(256, floor(16384 / N)),
    and advance cumulative episode cursor cleanly preserving T3/T4 pair alignment (fixes B1).
    """
    if task == "T1":
        m = rng.choice((4, 8, 16, 24, 32))
        gap = rng.randint(80, 128) if rng.random() < 0.25 else rng.randint(0, 8)
        queries = min(m, 8)
        first = synth_tasks.t1_train(2 * cursor, m, gap, queries=queries)
        bs = 4 if smoke else unified_batch_size(len(first.ids))
        eps = [first] + [
            synth_tasks.t1_train(2 * (cursor + i), m, gap, queries=queries) for i in range(1, bs)
        ]
        return eps, cursor + bs

    if task == "T3":
        far = rng.random() < 0.25
        gap = rng.randint(80, 112) if far else 0
        pair0 = list(synth_tasks.t3_pair(2 * cursor, far, gap=gap))
        bs = 4 if smoke else unified_batch_size(len(pair0[0].ids), pair_aligned=True)
        eps = pair0
        for i in range(2, bs, 2):
            eps.extend(synth_tasks.t3_pair(2 * (cursor + i), far, gap=gap))
        return eps[:bs], cursor + bs

    gap = rng.randint(80, 112) if rng.random() < 0.15 else rng.randint(0, 4)
    if task.startswith("T2"):
        between = 24 if rng.random() < 0.5 else rng.randint(0, 24)
        rev = task == "T2_rev"
        first = synth_tasks.t2(2 * cursor, rev, gap=gap, between=between, allow_short=True)
        bs = 4 if smoke else unified_batch_size(len(first.ids))
        eps = [first] + [
            synth_tasks.t2(2 * (cursor + i), rev, gap=gap, between=between, allow_short=True)
            for i in range(1, bs)
        ]
        return eps, cursor + bs

    if task == "T4":
        first = synth_tasks.t4_training(cursor, gap, allow_short=True)
        bs = 4 if smoke else unified_batch_size(len(first.ids), pair_aligned=True)
        eps = [first] + [
            synth_tasks.t4_training(cursor + i, gap, allow_short=True) for i in range(1, bs)
        ]
        return eps, cursor + bs

    if task == "T5":
        forks = tuple(synth_tasks.FORKS)
        first = synth_tasks.t5(2 * cursor, forks[cursor % 7], gap=gap, allow_short=True)
        bs = 4 if smoke else unified_batch_size(len(first.ids))
        eps = [first] + [
            synth_tasks.t5(2 * (cursor + i), forks[(cursor + i) % 7], gap=gap, allow_short=True)
            for i in range(1, bs)
        ]
        return eps, cursor + bs

    raise ValueError(f"Unknown synthetic task {task}")


def _finite_ge(val, thr: float) -> bool:
    return _finite_number(val) and float(val) >= thr


def _finite_le(val, thr: float) -> bool:
    return _finite_number(val) and float(val) <= thr


def evaluate_synth_gates(task: str, metrics: dict) -> tuple[dict[str, bool], dict[str, bool]]:
    """Exact 10-gate Phase-2 synthetic scoreboard matching `run_v61_benchmark.py:536-570`
    verbatim (fixes R2-1 & NaN-safe `min()` guard), returning `(phase2_gates, extra_diagnostics)`.

    The 10 Phase-2 gates are:
      - T1 (3): M=16, M=24, M=32 oldest/random >= 98%
      - T2_rev (2): accuracy >= 95%, layer-2 swap_query gold_to_alt >= 95%
      - T2_fwd (0): strictly diagnostic
      - T3 (2): near (acc >= 95% & pair >= 90%), far (acc >= 95% & pair >= 90%)
      - T4 (2): (count >= 95% & mean >= 95% & emptyFP <= 2%), duplicates (dupCount & dupZero >= 90%)
      - T5 (1): worst fork >= 98%
    Plus README Stage-1 diagnostic `T5_reset_shift_le_0_35` (`<= 0.35`).
    """
    if task == "T1":
        return (
            {
                f"T1 M={m}": _finite_ge(metrics[f"{m}_oldest"], 0.98) and _finite_ge(metrics[f"{m}_random"], 0.98)
                for m in (16, 24, 32)
            },
            {},
        )
    if task == "T2_rev":
        b = metrics["bridge_layer2"]
        return (
            {
                "T2_rev": _finite_ge(metrics["accuracy"], 0.95),
                "T2_rev layer 2": _finite_ge(b["swap_query"]["gold_to_alt"], 0.95),
            },
            {},
        )
    if task == "T2_fwd":
        return {}, {}
    if task == "T3":
        return (
            {
                "T3_near": _finite_ge(metrics["near"]["accuracy"], 0.95) and _finite_ge(metrics["near"]["pair"], 0.90),
                "T3_far": _finite_ge(metrics["far"]["accuracy"], 0.95) and _finite_ge(metrics["far"]["pair"], 0.90),
            },
            {},
        )
    if task == "T4":
        return (
            {
                "T4": (
                    _finite_ge(metrics["count"], 0.95)
                    and _finite_ge(metrics["mean"], 0.95)
                    and _finite_le(metrics["emptyFP"], 0.02)
                ),
                "T4 duplicates": _finite_ge(metrics["dupCount"], 0.90) and _finite_ge(metrics["dupZero"], 0.90),
            },
            {},
        )
    if task == "T5":
        forks = metrics["forks"]
        diag = {}
        if "reset_logit_shift" in metrics:
            diag["T5_reset_shift_le_0_35"] = _finite_le(metrics["reset_logit_shift"], 0.35)
        return {"T5": bool(forks) and all(_finite_ge(v, 0.98) for v in forks.values())}, diag
    return {}, {}


def _evaluate_synthetic_checked(
    model: nn.Module, task: str, device: torch.device, n: int = 256, final: bool = True
) -> tuple[dict | None, list[str]]:
    """Run `r61.evaluate_synthetic` while inspecting EVERY actual evaluation logit tensor
    (across `model.forward`, `model.read` including `r61.bridge`, and `r61.predict`), AND
    capturing genuine `FloatingPointError` without masking structural bugs (fixes R4-1 & R4-2).
    """
    nonfinite_tensors = 0
    nonfinite_elements = 0

    def _inspect_tensor(t):
        nonlocal nonfinite_tensors, nonfinite_elements
        if torch.is_tensor(t):
            bad = ~torch.isfinite(t)
            cnt = int(bad.sum().item())
            if cnt > 0:
                nonfinite_tensors += 1
                nonfinite_elements += cnt

    def _fwd_hook(_mod, _inp, out):
        _inspect_tensor(out)

    hook = model.register_forward_hook(_fwd_hook)
    has_instance_read = "read" in model.__dict__
    orig_instance_read = model.__dict__.get("read")
    orig_bound_read = getattr(model, "read", None)
    orig_predict = r61.predict

    if orig_bound_read is not None:
        def _checked_read(*a, **kw):
            out = orig_bound_read(*a, **kw)
            _inspect_tensor(out)
            return out
        model.read = _checked_read

    def _checked_predict(m, examples, dev):
        out = orig_predict(m, examples, dev)
        _inspect_tensor(out)
        return out

    r61.predict = _checked_predict
    reasons: list[str] = []
    metrics = None
    try:
        metrics = r61.evaluate_synthetic(model, task, device, n=n, final=final)
    except FloatingPointError as exc:
        reasons.append(f"eval_floating_point_error:{exc}")
    finally:
        r61.predict = orig_predict
        hook.remove()
        if orig_bound_read is not None:
            if has_instance_read:
                model.__dict__["read"] = orig_instance_read
            else:
                model.__dict__.pop("read", None)

    if nonfinite_tensors > 0:
        reasons.append(f"nonfinite_eval_logits:tensors={nonfinite_tensors},elements={nonfinite_elements}")
    return metrics, reasons


def run_synth_task(
    model_name: str,
    task: str,
    steps: int,
    requested_seed: int,
    args,
    device: torch.device,
    smoke: bool = False,
    fingerprint: dict | None = None,
) -> dict:
    # Canonical task offset independent of requested --synth-tasks ordering (fixes m7)
    effective_seed = requested_seed + SYNTH_TASK_ORDER.index(task)
    seed_all(effective_seed)
    use_amp = device.type == "cuda"
    dim, depth, heads, max_len = (32, 4, 4, 384) if smoke else (128, 4, 4, 384)
    model = build_model(model_name, synth_tasks.VOCAB_SYNTH, dim, depth, heads, max_len, device)
    pstats = model_param_stats(model)

    opt, step_counter = make_unified_optimizer(model, peak_lr=args.lr, wd=args.wd)
    scaler = md.make_scaler(use_amp)
    rng = random.Random(effective_seed)
    cursor = effective_seed * (1 << 32)
    two_hop = task.startswith("T2")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = []
    extra_reasons = []
    total_examples = 0
    total_tokens = 0
    nonfinite_losses = 0
    norm_overflows = 0
    total_fallbacks = 0
    sample_ids = None

    for step in range(1, steps + 1):
        model.train()
        set_optimizer_lr(opt, unified_lr(step, steps, args.lr))
        episodes, cursor = unified_synthetic_batch(task, cursor, rng, smoke=smoke)
        x, y, pos = r61.tensor_batch(episodes, device)
        if sample_ids is None:
            sample_ids = x.detach().clone()
        total_examples += int(x.size(0))
        total_tokens += int(x.numel())
        t2_labels = (
            torch.tensor([synth_tasks.t2_intermediate(e) for e in episodes], device=device)
            if (two_hop and args.t2_supervision != "query")
            else None
        )
        info = _step_batch_micro(
            model, opt, step_counter, scaler, x, y, micro_batch=args.micro_batch, use_amp=use_amp,
            positions=pos, t2_supervision=args.t2_supervision, t2_labels=t2_labels,
        )
        losses.append(info["loss"])
        nonfinite_losses += int(info["nonfinite_loss"])
        norm_overflows += int(info["norm_overflow"])
        total_fallbacks += int(info["fallbacks"])
        if (not use_amp) and info.get("numerical_error"):
            extra_reasons.append(f"fp32_numerical_error_step_{step}:{info['numerical_error']}")
            break

    elapsed = time.perf_counter() - t0
    mem = memory_snapshot(device)
    eval_n = 8 if smoke else 256
    metrics, eval_reasons = _evaluate_synthetic_checked(model, task, device, n=eval_n, final=True)
    extra_reasons.extend(eval_reasons)
    invert_check = verify_trained_invert(model, sample_ids, use_amp)
    gates, extra_diag = evaluate_synth_gates(task, metrics) if isinstance(metrics, dict) else ({}, {})
    attempted = len(losses)
    opt_steps = step_counter[0]
    skipped = attempted - opt_steps
    final_loss_val = _round_keep_nf(losses[-1], 5) if losses else float("nan")
    if invert_check is not None and invert_check.get("nonfinite_error"):
        extra_reasons.append("nonfinite_trained_invert")
    rec = _finalize_arm_record(
        {
            "fingerprint": fingerprint,
            "model": model_name,
            "task": task,
            "requested_seed": requested_seed,
            "effective_seed": effective_seed,
            "t2_supervision": args.t2_supervision if two_hop else "ordinary_ce",
            "pair_aligned_batch": task in ("T3", "T4"),
            **effective_arm_meta(model, use_amp, "FP32"),
            "params": pstats,
            "attempted_steps": attempted,
            "optimizer_steps": opt_steps,
            "skipped_updates": skipped,
            "nonfinite_loss_steps": nonfinite_losses,
            "norm_overflow_steps": norm_overflows,
            "final_grad_scale": float(scaler.get_scale()) if use_amp else None,
            "reversible_fallbacks": total_fallbacks,
            "trained_invert_check": invert_check,
            "total_examples": total_examples,
            "total_tokens": total_tokens,
            "mean_batch_size": round(total_examples / max(1, attempted), 2),
            "micro_batch": args.micro_batch,
            "final_loss": final_loss_val,
            "elapsed_s": round(elapsed, 2),
            "ms_per_step": round(1000.0 * elapsed / max(1, attempted), 2),
            **mem,
            "gates": gates,
            "diagnostics": extra_diag,
            "metrics": metrics,
        },
        train_ok=bool(losses) and math.isfinite(losses[-1]),
        extra_reasons=extra_reasons,
    )
    print(
        f"  [Synth {model_name:18s} {task:6s} s={effective_seed}] steps={attempted}/{steps} opt={opt_steps} "
        f"mean_bs={total_examples/max(1, attempted):.1f} final_loss={rec['final_loss']} skip={skipped} "
        f"status={rec['status']} ({elapsed:.1f}s)",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# Stage 2A: Upstream HazyResearch Zoology MQAR (Unified Recipe, Fixes m6)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_zoology_v65(
    model: nn.Module,
    test_segments,
    eval_batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """Exact upstream Zoology per-example accuracy + true token-weighted CE (fixes m6)."""
    model.eval()
    per_slice = {}
    all_acc = []
    total_loss_sum = 0.0
    total_valid_tok = 0
    nonfinite_logits = False
    for seg in test_segments:
        n_ex = len(seg)
        seq_len = int(seg.slices["input_seq_len"])
        kv = int(seg.slices["num_kv_pairs"])
        key = f"N{seq_len}_KV{kv}"
        bs = min(eval_batch_size, 16 if seq_len >= 1024 else (32 if seq_len >= 512 else 64))
        ex_accs = []
        for start in range(0, n_ex, bs):
            x = seg.inputs[start:start + bs].to(device, non_blocking=True)
            y = seg.labels[start:start + bs].to(device, non_blocking=True)
            with md.autocast_fp16(use_amp):
                logits = model(x)
            if not bool(torch.isfinite(logits).all().item()):
                nonfinite_logits = True
            mask = y != -100
            cnt = int(mask.sum().item())
            if cnt > 0:
                total_loss_sum += float(
                    F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        y.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    ).item()
                )
                total_valid_tok += cnt
            preds = logits.argmax(dim=-1)
            for pr, tg in zip(preds, y):
                m = tg != -100
                ex_accs.append(float((pr[m] == tg[m]).float().mean().item()))
        slice_acc = float(np.mean(ex_accs))
        per_slice[key] = slice_acc
        all_acc.extend(ex_accs)
    in_dist_keys = [k for k in per_slice if k.startswith(("N64_", "N128_", "N256_"))]
    extrap_keys = [k for k in per_slice if k.startswith(("N512_", "N1024_"))]
    return {
        "overall_acc": float(np.mean(all_acc)),
        "in_dist_acc": float(np.mean([per_slice[k] for k in in_dist_keys])),
        "extrap_acc": float(np.mean([per_slice[k] for k in extrap_keys])),
        "loss": total_loss_sum / max(1, total_valid_tok),
        "nonfinite_logits": nonfinite_logits,
        "scored_tokens": total_valid_tok,
        "slices": per_slice,
    }


def run_zoology_arm(
    model_name: str, zoo_data: dict, seed: int, args, device: torch.device, fingerprint: dict | None = None
) -> dict:
    seed_all(seed)
    use_amp = device.type == "cuda"
    model = build_model(
        model_name, zoo_data["vocab_size"], args.hazy_dim, args.hazy_depth, args.hazy_heads,
        zoo_data["max_len"], device,
    )
    pstats = model_param_stats(model)

    batch_index = []
    for seg_i, seg in enumerate(zoo_data["train_segments"]):
        seq_len = int(seg.inputs.size(1))
        bs = unified_batch_size(seq_len, max_examples=len(seg))
        for start in range(0, len(seg), bs):
            batch_index.append((seg_i, start, min(start + bs, len(seg))))
    steps_per_epoch = len(batch_index)
    total_steps = steps_per_epoch * args.zoology_epochs

    opt, step_counter = make_unified_optimizer(model, peak_lr=args.lr, wd=args.wd)
    scaler = md.make_scaler(use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    rng = random.Random(seed)
    attempted = 0
    nonfinite_losses = 0
    norm_overflows = 0
    total_fallbacks = 0
    history = []
    extra_reasons = []
    t0 = time.perf_counter()
    ev = None
    sample_ids = None

    aborted_fp32 = False
    for epoch in range(1, args.zoology_epochs + 1):
        model.train()
        order = list(range(steps_per_epoch))
        rng.shuffle(order)
        ep_loss = 0.0
        ep_finite_n = 0
        for idx in order:
            seg_i, s, e = batch_index[idx]
            seg = zoo_data["train_segments"][seg_i]
            x = seg.inputs[s:e].to(device, non_blocking=True)
            y = seg.labels[s:e].to(device, non_blocking=True)
            if sample_ids is None:
                sample_ids = x.detach().clone()
            attempted += 1
            set_optimizer_lr(opt, unified_lr(attempted, total_steps, args.lr))
            info = _step_batch_micro(
                model, opt, step_counter, scaler, x, y, micro_batch=args.micro_batch, use_amp=use_amp
            )
            if math.isfinite(info["loss"]):
                ep_loss += info["loss"]
                ep_finite_n += 1
            nonfinite_losses += int(info["nonfinite_loss"])
            norm_overflows += int(info["norm_overflow"])
            total_fallbacks += int(info["fallbacks"])
            if (not use_amp) and info.get("numerical_error"):
                extra_reasons.append(f"fp32_numerical_error_step_{attempted}:{info['numerical_error']}")
                aborted_fp32 = True
                break

        if ep_finite_n == 0:
            extra_reasons.append(f"all_train_losses_nonfinite_epoch_{epoch}")
        try:
            ev = eval_zoology_v65(model, zoo_data["test_segments"], args.eval_micro_batch, device, use_amp)
        except FloatingPointError as exc:
            ev = None
            extra_reasons.append(f"eval_floating_point_error_epoch_{epoch}:{exc}")
        ep_sec = time.perf_counter() - t0
        opt_steps = step_counter[0]
        if ev is not None:
            if ev.get("nonfinite_logits"):
                extra_reasons.append(f"nonfinite_eval_logits_epoch_{epoch}")
            history.append({
                "epoch": epoch,
                "attempted_steps": attempted,
                "optimizer_steps": opt_steps,
                "train_loss": _round_keep_nf(ep_loss / ep_finite_n, 5) if ep_finite_n else None,
                "overall_acc": _round_keep_nf(ev["overall_acc"], 5),
                "in_dist_acc": _round_keep_nf(ev["in_dist_acc"], 5),
                "extrap_acc": _round_keep_nf(ev["extrap_acc"], 5),
                "loss": _round_keep_nf(ev["loss"], 5),
                "nonfinite_logits": bool(ev.get("nonfinite_logits", False)),
                "slices": {k: _round_keep_nf(v, 5) for k, v in ev["slices"].items()},
                "elapsed_s": round(ep_sec, 1),
            })
            print(
                f"  [Zoology {model_name:18s} s={seed}] ep {epoch:02d}/{args.zoology_epochs} "
                f"(opt={opt_steps}/{attempted}) overall={ev['overall_acc']*100:.2f}% "
                f"(in={ev['in_dist_acc']*100:.2f}%, extrap={ev['extrap_acc']*100:.2f}%) [{ep_sec:.1f}s]",
                flush=True,
            )
        if aborted_fp32:
            break

    wall = time.perf_counter() - t0
    mem = memory_snapshot(device)
    invert_check = verify_trained_invert(model, sample_ids, use_amp)
    if invert_check is not None and invert_check.get("nonfinite_error"):
        extra_reasons.append("nonfinite_trained_invert")
    if ev is None:
        extra_reasons.append("missing_final_eval")
    opt_steps = step_counter[0]
    return _finalize_arm_record(
        {
            "fingerprint": fingerprint,
            "model": model_name,
            "seed": seed,
            "zoology_train_scale": args.zoology_scale,
            "zoology_train_examples": int(sum(len(s) for s in zoo_data["train_segments"])),
            **effective_arm_meta(model, use_amp, "AMP_FP16_forward_FP32_ce" if use_amp else "FP32"),
            "params": pstats,
            "epochs": args.zoology_epochs,
            "steps_per_epoch": steps_per_epoch,
            "attempted_steps": attempted,
            "optimizer_steps": opt_steps,
            "skipped_updates": attempted - opt_steps,
            "nonfinite_loss_steps": nonfinite_losses,
            "norm_overflow_steps": norm_overflows,
            "final_grad_scale": float(scaler.get_scale()) if use_amp else None,
            "reversible_fallbacks": total_fallbacks,
            "trained_invert_check": invert_check,
            "final": ev,
            "wall_sec": round(wall, 2),
            "ms_per_step": round(1000.0 * wall / max(1, attempted), 2),
            **mem,
            "history": history,
        },
        train_ok=True,
        extra_reasons=extra_reasons,
    )


# ---------------------------------------------------------------------------
# Stage 2B & Stage 4: Upstream MAD-Lab Tasks (Unified Recipe, Fixed-Budget)
# ---------------------------------------------------------------------------

def run_mad_arm(
    model_name: str,
    task: str,
    data: dict,
    seed: int,
    args,
    posemb_fn,
    device: torch.device,
    fingerprint: dict | None = None,
) -> dict:
    seed_all(seed)
    use_amp = device.type == "cuda"
    vocab_size = data["vocab_size"]
    seq_len = data["seq_len"]
    max_len = seq_len if task == "compression" else max(seq_len + 16, 64)

    enc = build_model(model_name, vocab_size, args.hazy_dim, args.hazy_depth, args.hazy_heads, max_len, device)
    if task == "compression":
        model = MADAutoEncoderWrapperV65(enc, vocab_size, args.hazy_dim, max_len, posemb_fn).to(device)
    else:
        model = enc
    pstats = model_param_stats(model)

    n_train = len(data["train_x"])
    bs = unified_batch_size(seq_len, max_examples=n_train)
    max_epochs = args.mad_mem_epochs if task == "memorization" else args.mad_epochs
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = steps_per_epoch * max_epochs

    opt, step_counter = make_unified_optimizer(model, peak_lr=args.lr, wd=args.wd)
    scaler = md.make_scaler(use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    gen = torch.Generator().manual_seed(seed)
    attempted = 0
    nonfinite_losses = 0
    norm_overflows = 0
    total_fallbacks = 0
    history = []
    extra_reasons = []
    checkpoint_epochs = {1, 5, 10, 15, 20, max_epochs}
    t0 = time.perf_counter()
    final_ev = None
    sample_ids = None

    aborted_fp32 = False
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        ep_loss = 0.0
        ep_finite_n = 0
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            x = data["train_x"][idx].to(device, non_blocking=True)
            y = data["train_y"][idx].to(device, non_blocking=True)
            if sample_ids is None:
                sample_ids = x.detach().clone()
            attempted += 1
            set_optimizer_lr(opt, unified_lr(attempted, total_steps, args.lr))
            info = _step_batch_micro(
                model, opt, step_counter, scaler, x, y, micro_batch=args.micro_batch, use_amp=use_amp
            )
            if math.isfinite(info["loss"]):
                ep_loss += info["loss"]
                ep_finite_n += 1
            nonfinite_losses += int(info["nonfinite_loss"])
            norm_overflows += int(info["norm_overflow"])
            total_fallbacks += int(info["fallbacks"])
            if (not use_amp) and info.get("numerical_error"):
                extra_reasons.append(f"fp32_numerical_error_step_{attempted}:{info['numerical_error']}")
                aborted_fp32 = True
                break

        if ep_finite_n == 0:
            extra_reasons.append(f"all_train_losses_nonfinite_epoch_{epoch}")
        if epoch in checkpoint_epochs or aborted_fp32:
            eval_bs = min(bs, args.eval_micro_batch)
            try:
                if task == "fuzzy-in-context-recall":
                    ev = eval_fuzzy_diagnostics(model, data["test_x"], data["test_y"], vocab_size, eval_bs, device, use_amp)
                else:
                    ev = eval_mad_generic(model, data["test_x"], data["test_y"], vocab_size, eval_bs, device, use_amp)
            except FloatingPointError as exc:
                ev = None
                final_ev = None  # Clear stale prior-epoch metrics when latest eval fails (fixes R5-2)
                extra_reasons.append(f"eval_floating_point_error_epoch_{epoch}:{exc}")
            if ev is not None:
                if ev.get("nonfinite_logits"):
                    extra_reasons.append(f"nonfinite_eval_logits_epoch_{epoch}")
                history.append({
                    "epoch": epoch,
                    "attempted_steps": attempted,
                    "optimizer_steps": step_counter[0],
                    "train_loss": _round_keep_nf(ep_loss / ep_finite_n, 5) if ep_finite_n else None,
                    **ev,
                })
                final_ev = ev
                print(
                    f"  [MAD {task:24s} {model_name:22s} s={seed}] ep {epoch:02d}/{max_epochs} "
                    f"micro={ev['micro_acc']*100:6.2f}% loss={ev['loss']:.4f} "
                    f"opt={step_counter[0]}/{attempted} [{time.perf_counter()-t0:.1f}s]",
                    flush=True,
                )
        if aborted_fp32:
            break

    wall = time.perf_counter() - t0
    mem = memory_snapshot(device)
    invert_check = verify_trained_invert(model, sample_ids, use_amp)
    if invert_check is not None and invert_check.get("nonfinite_error"):
        extra_reasons.append("nonfinite_trained_invert")
    if final_ev is None:
        extra_reasons.append("missing_final_eval")
    opt_steps = step_counter[0]
    return _finalize_arm_record(
        {
            "fingerprint": fingerprint,
            "model": model_name,
            "task": task,
            "seed": seed,
            "dataset_leak_frac": data.get("leak_frac", None),
            **effective_arm_meta(model, use_amp, "AMP_FP16_forward_FP32_ce" if use_amp else "FP32"),
            "params": pstats,
            "batch_size": bs,
            "micro_batch": args.micro_batch,
            "epochs": max_epochs,
            "attempted_steps": attempted,
            "optimizer_steps": opt_steps,
            "skipped_updates": attempted - opt_steps,
            "nonfinite_loss_steps": nonfinite_losses,
            "norm_overflow_steps": norm_overflows,
            "final_grad_scale": float(scaler.get_scale()) if use_amp else None,
            "reversible_fallbacks": total_fallbacks,
            "trained_invert_check": invert_check,
            "final": final_ev,
            "wall_sec": round(wall, 2),
            "ms_per_step": round(1000.0 * wall / max(1, attempted), 2),
            **mem,
            "history": history,
        },
        train_ok=True,
        extra_reasons=extra_reasons,
    )


# ---------------------------------------------------------------------------
# Stage 3: Matched TinyStories Reversible Prose (d=256, L=6, 1,500 steps)
# ---------------------------------------------------------------------------

def run_prose_arm(
    model_name: str,
    train_data,
    val,
    facts: dict | None,
    seed: int,
    args,
    device: torch.device,
    smoke: bool = False,
    fingerprint: dict | None = None,
) -> dict:
    seed_all(seed)
    use_amp = device.type == "cuda"
    dim = 32 if smoke else args.lm_dim
    depth = 2 if smoke else args.lm_depth
    heads = 4 if smoke else max(4, args.lm_dim // 64)
    length = 32 if smoke else 512
    steps = 3 if smoke else args.prose_steps
    batch = 4 if smoke else unified_batch_size(length)

    model = build_model(model_name, 4096, dim, depth, heads, 1024, device)
    pstats = model_param_stats(model)
    opt, step_counter = make_unified_optimizer(model, peak_lr=args.lr, wd=args.wd)
    scaler = md.make_scaler(use_amp)
    offsets = np.random.default_rng(seed)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    nonfinite_losses = 0
    norm_overflows = 0
    total_fallbacks = 0
    checkpoints = []
    extra_reasons = []
    sample_ids = None

    aborted_fp32 = False
    for step in range(1, steps + 1):
        model.train()
        set_optimizer_lr(opt, unified_lr(step, steps, args.lr))
        x, y = r61.lm_batch(train_data, offsets, batch, length, device)
        if sample_ids is None:
            sample_ids = x.detach().clone()
        info = _step_batch_micro(
            model, opt, step_counter, scaler, x, y, micro_batch=args.micro_batch, use_amp=use_amp
        )
        losses.append(info["loss"])
        nonfinite_losses += int(info["nonfinite_loss"])
        norm_overflows += int(info["norm_overflow"])
        total_fallbacks += int(info["fallbacks"])
        if (not use_amp) and info.get("numerical_error"):
            extra_reasons.append(f"fp32_numerical_error_step_{step}:{info['numerical_error']}")
            aborted_fp32 = True

        if step % 500 == 0 or step == steps or aborted_fp32:
            finite_recent = [v for v in losses[max(0, step - 100):step] if math.isfinite(v)]
            elapsed = time.perf_counter() - start
            if finite_recent:
                last100 = float(np.mean(finite_recent))
                checkpoints.append({
                    "step": step,
                    "optimizer_steps": step_counter[0],
                    "last100_ce": round(last100, 5),
                    "elapsed_s": round(elapsed, 1),
                })
                print(
                    f"  [Prose {model_name:20s} s={seed}] step {step:4d}/{steps} last100_ce={last100:.4f} "
                    f"(opt={step_counter[0]}/{step}, {elapsed:.1f}s, {1000.0*elapsed/step:.1f}ms/step)",
                    flush=True,
                )
            else:
                extra_reasons.append(f"all_recent_losses_nonfinite_step_{step}")
                checkpoints.append({
                    "step": step,
                    "optimizer_steps": step_counter[0],
                    "last100_ce": None,
                    "nonfinite_recent": True,
                    "elapsed_s": round(elapsed, 1),
                })
                print(
                    f"  [Prose {model_name:20s} s={seed}] step {step:4d}/{steps} last100_ce=NONFINITE "
                    f"(opt={step_counter[0]}/{step}, {elapsed:.1f}s, {1000.0*elapsed/step:.1f}ms/step)",
                    flush=True,
                )
        if aborted_fp32:
            break

    elapsed = time.perf_counter() - start
    mem = memory_snapshot(device)
    invert_check = verify_trained_invert(model, sample_ids, use_amp)
    if invert_check is not None and invert_check.get("nonfinite_error"):
        extra_reasons.append("nonfinite_trained_invert")
    attempted_steps = len(losses)
    last_loss = losses[-1] if losses else float("nan")
    if smoke:
        try:
            val_score = eval_prose_validation(model, val, length=32, device=device, tokens=128)
            if val_score.get("nonfinite_logits"):
                extra_reasons.append("nonfinite_val_logits")
            scores = {
                "smoke_train_ce": _round_keep_nf(last_loss, 5),
                "smoke_val_ce": _round_keep_nf(val_score["ce"], 5),
                "nonfinite_logits": bool(val_score.get("nonfinite_logits", False)),
            }
        except FloatingPointError as exc:
            extra_reasons.append(f"eval_floating_point_error:{exc}")
            scores = {"smoke_train_ce": _round_keep_nf(last_loss, 5), "smoke_val_ce": None, "nonfinite_logits": True}
    else:
        scores = {}
        try:
            for n in (512, 1024):
                scores[str(n)] = eval_prose_validation(model, val, n, device)
                if scores[str(n)].get("nonfinite_logits"):
                    extra_reasons.append(f"nonfinite_val_logits_{n}")
            scores["counterfactual"] = counterfactual_with_decomposition(model, facts, device)
            for tier_k, tier_m in scores["counterfactual"].items():
                if tier_m.get("nonfinite_logits"):
                    extra_reasons.append(f"nonfinite_counterfactual_logits_{tier_k}")
            print(
                f"  [Prose {model_name:20s} s={seed}] DONE N512_PPL={scores['512']['ppl']:.3f} "
                f"N1024_PPL={scores['1024']['ppl']:.3f} alloc={mem['peak_allocated_mb']:.1f}MB "
                f"ms/step={1000.0*elapsed/max(1, attempted_steps):.1f}",
                flush=True,
            )
        except FloatingPointError as exc:
            extra_reasons.append(f"eval_floating_point_error:{exc}")

    opt_steps = step_counter[0]
    return _finalize_arm_record(
        {
            "fingerprint": fingerprint,
            "model": model_name,
            "seed": seed,
            **effective_arm_meta(model, use_amp, "validation:AMP_FP16_FP32_ce|counterfactual:FP32" if use_amp else "FP32"),
            "params": pstats,
            "qkvo_compression": round(4 * dim ** 2 * depth / max(1, pstats["qkvo"]), 3),
            "batch_size": batch,
            "micro_batch": args.micro_batch,
            "attempted_steps": attempted_steps,
            "optimizer_steps": opt_steps,
            "skipped_updates": attempted_steps - opt_steps,
            "nonfinite_loss_steps": nonfinite_losses,
            "norm_overflow_steps": norm_overflows,
            "final_grad_scale": float(scaler.get_scale()) if use_amp else None,
            "reversible_fallbacks": total_fallbacks,
            "trained_invert_check": invert_check,
            "elapsed_s": round(elapsed, 2),
            "ms_per_step": round(1000.0 * elapsed / max(1, attempted_steps), 2),
            **mem,
            "checkpoints": checkpoints,
            "metrics": scores,
        },
        train_ok=bool(losses) and math.isfinite(last_loss),
        extra_reasons=extra_reasons,
    )


# ---------------------------------------------------------------------------
# Comprehensive Smoke & Unit Verification Suite (Covers B1, B3, M1, M5, M6, m3, m5, n2)
# ---------------------------------------------------------------------------

def _dummy_posemb_sincos_1d(seq_len: int, dim: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(seq_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def _verify_masked_microbatch_and_positions(device: torch.device):
    """P0 test for M1 (unequal masked-token accumulation + all-ignored micro-batch +
    whole-batch ignored error) and m5 (per-row tensor `positions` micro-batch slicing).
    """
    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor([[0.4, -0.2], [-0.3, 0.7]], dtype=torch.float32))

        def forward(self, ids, positions=None):
            h = F.one_hot(ids, num_classes=2).float() @ self.w
            if positions is not None:
                return v62._select(h, positions)
            return h

    x = torch.tensor([[0, 1, 0], [1, 0, 1]], dtype=torch.long, device=device)
    y_uneq = torch.tensor([[0, -100, -100], [1, 1, 1]], dtype=torch.long, device=device)
    scaler = md.make_scaler(False)

    # Full batch vs micro_batch=1 MUST produce identical loss AND accumulated gradient (fixes M1!)
    grads, losses = [], []
    for mb in (2, 1):
        m = _ToyLM().to(device)
        opt, sc = make_unified_optimizer(m, peak_lr=1e-3, wd=0.0)
        cap = []
        opt.register_step_pre_hook(lambda _o, _a, _kw, _m=m, _c=cap: _c.append(_m.w.grad.detach().clone()))
        info = _step_batch_micro(m, opt, sc, scaler, x, y_uneq, micro_batch=mb, use_amp=False)
        assert info["step_ran"] and sc[0] == 1 and len(cap) == 1
        losses.append(info["loss"])
        grads.append(cap[0])
    assert abs(losses[0] - losses[1]) < 1e-6, losses
    assert float((grads[0] - grads[1]).abs().max()) < 1e-6, grads

    # One entirely ignored micro-batch (row 0 all -100, row 1 supervised): must stay finite!
    y_half = torch.tensor([[-100, -100, -100], [1, 0, 1]], dtype=torch.long, device=device)
    m_h = _ToyLM().to(device)
    opt_h, sc_h = make_unified_optimizer(m_h, peak_lr=1e-3, wd=0.0)
    info_h = _step_batch_micro(m_h, opt_h, sc_h, scaler, x, y_half, micro_batch=1, use_amp=False)
    assert math.isfinite(info_h["loss"]) and info_h["step_ran"] and torch.isfinite(m_h.w).all()

    # Entire batch ignored must raise ValueError!
    raised = False
    try:
        _step_batch_micro(m_h, opt_h, sc_h, scaler, x, torch.full_like(y_half, -100), micro_batch=1, use_amp=False)
    except ValueError:
        raised = True
    assert raised, "Whole all-ignored batch must raise ValueError"

    # Per-row tensor `positions` with micro_batch < batch (fixes m5!)
    x4 = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=torch.long, device=device)
    y4 = torch.tensor([0, 1, 1, 0], dtype=torch.long, device=device)
    pos4 = torch.tensor([0, 2, 1, 2], dtype=torch.long, device=device)
    m_p = _ToyLM().to(device)
    opt_p, sc_p = make_unified_optimizer(m_p, peak_lr=1e-3, wd=0.0)
    info_p = _step_batch_micro(m_p, opt_p, sc_p, scaler, x4, y4, micro_batch=2, use_amp=False, positions=pos4)
    assert math.isfinite(info_p["loss"]) and info_p["step_ran"]


def _verify_provenance_and_resume_guards(meta: dict, args, device: torch.device):
    """P1 test for B3, R2-2, R3-2, R3-3, R3-4: compatible resume succeeds; mismatched recipe,
    workload fingerprint, missing or `"unknown"` upstream SHAs, nonstandard NaN JSON, smoke
    overwrite (including checked-in historical evidence), Stage 4 stale/fingerprintless deltas,
    and MAD preflight/loader subset alignment are all explicitly verified.
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "res.json"
        m_with_mad = json.loads(json.dumps(meta))
        m_with_mad["mad_sha"] = "deadbeef1234"
        good = load_compatible_results(p, m_with_mad, overwrite=False)
        fp_ok = workload_fingerprint("mad", m_with_mad, args, device, {"task": "fuzzy-in-context-recall"})
        prec_ok = fp_ok["train_precision"]
        valid_mad_rec = {
            "status": "completed",
            "fingerprint": fp_ok,
            "model": "ChordV65",
            "seed": 4099,
            "task": "fuzzy-in-context-recall",
            "train_precision": prec_ok,
        }
        good["mad"] = {"fuzzy-in-context-recall": {"ChordV65__s4099": valid_mad_rec}}
        save_json(p, good)

        # Compatible reload preserves prior results and skips completed matching arm
        reloaded = load_compatible_results(p, dict(m_with_mad), overwrite=False)
        assert ensure_arm_compatible_or_absent(
            reloaded["mad"]["fuzzy-in-context-recall"], "ChordV65__s4099", fp_ok, False,
            expected_model="ChordV65", expected_seed=4099, expected_task="fuzzy-in-context-recall",
        ) is True

        # R5-1: Swapped model, wrong seed, wrong task, or contradictory train_precision MUST be rejected on resume!
        for desc, bad_rec in (
            ("swapped_model", dict(valid_mad_rec, model="ChordV65_NoPtr")),
            ("wrong_seed", dict(valid_mad_rec, seed=9999)),
            ("wrong_task", dict(valid_mad_rec, task="compression")),
            ("wrong_precision", dict(valid_mad_rec, train_precision="AMP_FP16" if prec_ok == "FP32" else "FP32")),
        ):
            raised_id = False
            try:
                ensure_arm_compatible_or_absent({"ChordV65__s4099": bad_rec}, "ChordV65__s4099", fp_ok, False)
            except ValueError:
                raised_id = True
            assert raised_id, f"Failed to reject corrupted arm identity ({desc})"

        # Incompatible workload fingerprint (e.g. different step budget / dim) must raise ValueError (R2-2)
        fp_diff = dict(fp_ok, mad_epochs=fp_ok["mad_epochs"] + 10)
        raised_fp = False
        try:
            ensure_arm_compatible_or_absent(reloaded["mad"]["fuzzy-in-context-recall"], "ChordV65__s4099", fp_diff, False)
        except ValueError:
            raised_fp = True
        assert raised_fp, "Incompatible workload fingerprint was not rejected"

        # Empty/incomplete/fingerprintless arm dict must NOT be treated as completed (R2-2 & R3-2)
        assert is_compatible_completed_arm({}, fp_ok) is False
        assert is_compatible_completed_arm({"status": "completed"}, {}) is False
        assert is_compatible_completed_arm({"status": "completed", "fingerprint": None}, fp_ok) is False
        assert is_compatible_completed_arm({"status": "failed_nonfinite", "fingerprint": fp_ok}, fp_ok) is False

        # R3-3: `"unknown"` upstream SHAs must be rejected for populated zoology, MAD, and lag_ab MAD sections
        for bad_section, sha_key, payload in (
            ("zoology", "zoology_sha", {"zoology": {"ChordV65__s4099": {"status": "completed"}}}),
            ("mad", "mad_sha", {"mad": {"compression": {"ChordV65__s4099": {"status": "completed"}}}}),
            ("lag_ab", "mad_sha", {"lag_ab": {"mad_fuzzy": {"ChordV65__s4099": {"status": "completed"}}, "prose": {}, "paired_deltas": {}}}),
        ):
            p_unk = Path(td) / f"unk_{bad_section}.json"
            bad_doc = json.loads(json.dumps(good))
            bad_doc["meta"].pop("mad_sha", None)
            bad_doc["meta"].pop("zoology_sha", None)
            bad_doc["mad"] = {}
            bad_doc["zoology"] = {}
            bad_doc["lag_ab"] = {"mad_fuzzy": {}, "prose": {}, "paired_deltas": {}}
            bad_doc["meta"][sha_key] = "unknown"
            bad_doc.update(payload)
            save_json(p_unk, bad_doc)
            raised_unk = False
            try:
                load_compatible_results(p_unk, json.loads(json.dumps(meta)), overwrite=False)
            except ValueError:
                raised_unk = True
            assert raised_unk, f"Failed to reject `unknown` {sha_key} for populated `{bad_section}`"

        # R3-3: Smoke must refuse to overwrite non-smoke results, checked-in historical evidence, or arbitrary JSON
        for protected in (
            p,
            V61_DIR / "t4_v61_evidence.json",
            V61_DIR / "t4_v63_evidence.json",
        ):
            if protected.is_file():
                raised_smk = False
                try:
                    refuse_overwrite_non_smoke(protected, overwrite=False)
                except ValueError:
                    raised_smk = True
                assert raised_smk, f"Smoke stage failed to guard non-smoke file {protected}"
        p_arb = Path(td) / "arbitrary.json"
        save_json(p_arb, {"description": "custom", "results": {}})
        raised_arb = False
        try:
            refuse_overwrite_non_smoke(p_arb, overwrite=False)
        except ValueError:
            raised_arb = True
        assert raised_arb, "Smoke stage failed to guard arbitrary non-smoke JSON"
        # Positively identified smoke JSON IS allowed to be replaced
        p_smk = Path(td) / "ok_smoke.json"
        save_json(p_smk, {"kind": "chord_v65_smoke", "meta": meta, "smoke": {"ok": True}})
        refuse_overwrite_non_smoke(p_smk, overwrite=False)

        # R3-2, R4-3 & R5-1: Stage 4 paired deltas must validate provenance, arm identities,
        # supported A/B pairs, and finite source metrics; recompute valid entries; scrub tampered,
        # wrong-commit, swapped-model, self-minus-self, missing-metric, or fingerprintless entries
        # BEFORE saving; and remove stale deltas on failed reruns!
        fp_prose_ok = workload_fingerprint("prose", m_with_mad, args, device, {"prose_cache_sha256": "abc123"})
        ab_pairs = (("ChordV65", "ChordV65_LagDelta"),)
        dk = "ChordV65_LagDelta_minus_ChordV65__s4099"
        dk_self = "ChordV65_minus_ChordV65__s4099"
        sim_out = {
            "meta": m_with_mad,
            "prose_cache": {"sha256": "abc123"},
            "lag_ab": {
                "mad_fuzzy": {
                    "ChordV65__s4099": {"status": "completed", "model": "ChordV65", "seed": 4099, "task": "fuzzy-in-context-recall", "train_precision": prec_ok, "final": {"micro_acc": 0.5, "loss": 1.0}, "ms_per_step": 10.0},
                    "ChordV65_LagDelta__s4099": {"status": "completed", "model": "ChordV65_LagDelta", "seed": 4099, "task": "fuzzy-in-context-recall", "train_precision": prec_ok, "final": {"micro_acc": 0.6, "loss": 0.9}, "ms_per_step": 11.0},
                },
                "prose": {
                    "ChordV65__s4099": {
                        "status": "completed", "fingerprint": fp_prose_ok, "model": "ChordV65", "seed": 4099,
                        "train_precision": prec_ok, "ms_per_step": 20.0,
                        "metrics": {"512": {"ppl": 10.0}, "1024": {"ppl": 12.0}},
                    },
                    "ChordV65_LagDelta__s4099": {
                        "status": "completed", "fingerprint": fp_prose_ok, "model": "ChordV65_LagDelta", "seed": 4099,
                        "train_precision": prec_ok, "ms_per_step": 21.0,
                        "metrics": {"512": {"ppl": 9.5}, "1024": {"ppl": 11.5}},
                    },
                },
                # Seed bogus fingerprintless MAD delta, tampered prose delta, AND fabricated self-minus-self pair
                "paired_deltas": {
                    dk: {
                        "mad_fuzzy": {"delta_micro_acc": 0.1, "delta_loss": -0.1, "delta_ms_per_step": 1.0},
                        "prose": {"delta_ppl_512": -0.5, "delta_ppl_1024": -0.5, "delta_ms_per_step": 9999.0},
                    },
                    dk_self: {
                        "prose": {"delta_ppl_512": 0.0, "delta_ppl_1024": 0.0, "delta_ms_per_step": 0.0},
                    },
                },
            },
        }
        # Case A (--skip-mad): fingerprintless MAD delta & unsupported self-minus-self scrubbed; prose recomputed!
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=fp_prose_ok)
        assert dk_self not in sim_out["lag_ab"]["paired_deltas"], sim_out["lag_ab"]["paired_deltas"]
        assert "mad_fuzzy" not in sim_out["lag_ab"]["paired_deltas"].get(dk, {}), sim_out["lag_ab"]["paired_deltas"]
        assert sim_out["lag_ab"]["paired_deltas"][dk]["prose"]["delta_ms_per_step"] == 1.0
        # Case B (--skip-prose with tampered delta): valid retained prose delta recomputed (9999 -> 1.0)
        sim_out["lag_ab"]["paired_deltas"][dk]["prose"]["delta_ms_per_step"] = 9999.0
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=None)
        assert sim_out["lag_ab"]["paired_deltas"][dk]["prose"]["delta_ms_per_step"] == 1.0
        # Case B2 (R5-1: baseline copied under LagDelta key): MUST be rejected and delta REMOVED!
        saved_lag_prose = dict(sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"])
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"] = dict(sim_out["lag_ab"]["prose"]["ChordV65__s4099"])
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=fp_prose_ok)
        assert dk not in sim_out["lag_ab"]["paired_deltas"], "Baseline copied under LagDelta key survived reconciliation"
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"] = saved_lag_prose
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=fp_prose_ok)
        assert dk in sim_out["lag_ab"]["paired_deltas"]
        # Case C (wrong commit SHA on matching fingerprints): retained delta REMOVED
        wrong_fp = dict(fp_prose_ok, chord_sha="0000000")
        sim_out["lag_ab"]["prose"]["ChordV65__s4099"]["fingerprint"] = wrong_fp
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"]["fingerprint"] = wrong_fp
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=None)
        assert dk not in sim_out["lag_ab"]["paired_deltas"], sim_out["lag_ab"]["paired_deltas"]
        # Case D (missing source metric on skipped workload): retained delta REMOVED
        sim_out["lag_ab"]["prose"]["ChordV65__s4099"]["fingerprint"] = fp_prose_ok
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"]["fingerprint"] = fp_prose_ok
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"]["metrics"]["1024"].pop("ppl")
        sim_out["lag_ab"]["paired_deltas"][dk] = {"prose": {"delta_ppl_512": -0.5, "delta_ppl_1024": -0.5, "delta_ms_per_step": 1.0}}
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=None)
        assert dk not in sim_out["lag_ab"]["paired_deltas"], sim_out["lag_ab"]["paired_deltas"]
        # Case E (pre-existing fingerprintless MAD delta scrubbed immediately by `load_compatible_results` before any save!)
        p_dirty = Path(td) / "dirty_lag.json"
        dirty_doc = json.loads(json.dumps(good))
        dirty_doc["lag_ab"] = {
            "mad_fuzzy": sim_out["lag_ab"]["mad_fuzzy"],
            "prose": {},
            "paired_deltas": {dk: {"mad_fuzzy": {"delta_micro_acc": 0.1, "delta_loss": -0.1, "delta_ms_per_step": 9999.0}}},
        }
        save_json(p_dirty, dirty_doc)
        scrubbed = load_compatible_results(p_dirty, dict(m_with_mad), overwrite=False)
        assert dk not in scrubbed["lag_ab"]["paired_deltas"], scrubbed["lag_ab"]["paired_deltas"]
        # Case F: forced rerun returning failed_nonfinite MUST remove the stale prose delta!
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"]["metrics"]["1024"]["ppl"] = 11.5
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=fp_prose_ok)
        assert "prose" in sim_out["lag_ab"]["paired_deltas"][dk]
        invalidate_stage4_deltas_for_arm(sim_out["lag_ab"]["paired_deltas"], "prose", "ChordV65_LagDelta__s4099")
        assert dk not in sim_out["lag_ab"]["paired_deltas"]
        sim_out["lag_ab"]["prose"]["ChordV65_LagDelta__s4099"] = {
            "status": "failed_nonfinite", "fingerprint": fp_prose_ok, "model": "ChordV65_LagDelta",
            "seed": 4099, "train_precision": prec_ok,
        }
        reconcile_stage4_paired_deltas(sim_out, ab_pairs, [4099], expected_fp_fuzzy=None, expected_fp_prose=fp_prose_ok)
        assert dk not in sim_out["lag_ab"]["paired_deltas"], f"Stale Stage 4 delta survived failed rerun: {sim_out['lag_ab']['paired_deltas']}"

        # Case G (R6-1 & R7-1): noncanonical & oversized integer seed keys rejected & scrubbed cleanly
        assert _parse_arm_key("ChordV65__s073") is None and _parse_arm_key("ChordV65__s-0") is None
        assert _parse_arm_key("ChordV65__s" + "0" * 4299 + "73") is None
        assert _parse_arm_key("ChordV65__s" + "1" * 5000) is None
        assert _parse_arm_key("ChordV65__s73") == ("ChordV65", 73)
        assert _parse_delta_key("ChordV65_LagDelta_minus_ChordV65__s073") is None
        assert _parse_delta_key("ChordV65_LagDelta_minus_ChordV65__s" + "0" * 4299 + "73") is None
        assert _parse_delta_key("ChordV65_LagDelta_minus_ChordV65__s" + "1" * 5000) is None
        assert _parse_delta_key("ChordV65_LagDelta_minus_ChordV65__s73") is not None
        dk_noncanon = "ChordV65_LagDelta_minus_ChordV65__s073"
        dk_canon = "ChordV65_LagDelta_minus_ChordV65__s73"
        fp_mad_ep2 = workload_fingerprint("mad", m_with_mad, args, device, {"task": "fuzzy-in-context-recall"})
        fp_mad_ep1 = dict(fp_mad_ep2, mad_epochs=1)
        dup_out = {
            "meta": m_with_mad,
            "lag_ab": {
                "mad_fuzzy": {
                    "ChordV65__s073": {
                        "status": "completed", "fingerprint": fp_mad_ep2, "model": "ChordV65", "seed": 73,
                        "task": "fuzzy-in-context-recall", "train_precision": prec_ok,
                        "final": {"micro_acc": 0.5, "loss": 1.0}, "ms_per_step": 10.0,
                    },
                    "ChordV65_LagDelta__s073": {
                        "status": "completed", "fingerprint": fp_mad_ep2, "model": "ChordV65_LagDelta", "seed": 73,
                        "task": "fuzzy-in-context-recall", "train_precision": prec_ok,
                        "final": {"micro_acc": 0.6, "loss": 0.9}, "ms_per_step": 11.0,
                    },
                    "ChordV65__s73": {
                        "status": "completed", "fingerprint": fp_mad_ep1, "model": "ChordV65", "seed": 73,
                        "task": "fuzzy-in-context-recall", "train_precision": prec_ok,
                        "final": {"micro_acc": 0.52, "loss": 0.98}, "ms_per_step": 10.0,
                    },
                    "ChordV65_LagDelta__s73": {
                        "status": "completed", "fingerprint": fp_mad_ep1, "model": "ChordV65_LagDelta", "seed": 73,
                        "task": "fuzzy-in-context-recall", "train_precision": prec_ok,
                        "final": {"micro_acc": 0.61, "loss": 0.89}, "ms_per_step": 11.0,
                    },
                },
                "prose": {},
                "paired_deltas": {
                    dk_noncanon: {"mad_fuzzy": {"delta_micro_acc": 0.1, "delta_loss": -0.1, "delta_ms_per_step": 1.0}},
                },
            },
        }
        reconcile_stage4_paired_deltas(dup_out, ab_pairs, [73], expected_fp_fuzzy=fp_mad_ep1, expected_fp_prose=None)
        assert dk_noncanon not in dup_out["lag_ab"]["paired_deltas"], dup_out["lag_ab"]["paired_deltas"]
        assert dk_canon in dup_out["lag_ab"]["paired_deltas"]
        # Forced rerun failure on canonical `__s73` leaves NEITHER `__s73` NOR `__s073`!
        dup_out["lag_ab"]["paired_deltas"][dk_noncanon] = {"mad_fuzzy": {"delta_micro_acc": 0.1, "delta_loss": -0.1, "delta_ms_per_step": 1.0}}
        invalidate_stage4_deltas_for_arm(dup_out["lag_ab"]["paired_deltas"], "mad_fuzzy", "ChordV65_LagDelta__s73")
        dup_out["lag_ab"]["mad_fuzzy"]["ChordV65_LagDelta__s73"] = {
            "status": "failed_nonfinite", "fingerprint": fp_mad_ep1, "model": "ChordV65_LagDelta",
            "seed": 73, "task": "fuzzy-in-context-recall", "train_precision": prec_ok,
        }
        reconcile_stage4_paired_deltas(dup_out, ab_pairs, [73], expected_fp_fuzzy=fp_mad_ep1, expected_fp_prose=None)
        assert not dup_out["lag_ab"]["paired_deltas"], dup_out["lag_ab"]["paired_deltas"]

        # R3-4: Preflight & loader task set agreement (including `--stage all --mad-tasks compression`)
        fake_mad = Path(td) / "mad_partial"
        (fake_mad / "mad" / "data").mkdir(parents=True)
        (fake_mad / "mad" / "model" / "layers" / "featurization").mkdir(parents=True)
        (fake_mad / "configs" / "tasks").mkdir(parents=True)
        (fake_mad / "mad" / "data" / "instances.py").write_text("# stub\n", encoding="utf-8")
        (fake_mad / "mad" / "model" / "layers" / "featurization" / "posemb.py").write_text("# stub\n", encoding="utf-8")
        (fake_mad / "configs" / "tasks" / "compression.yml").write_text("baseline:\n  seq_len: 32\n", encoding="utf-8")
        ns_all_comp = argparse.Namespace(
            skip_zoology=True, skip_mad=False, skip_prose=True,
            zoology_dir=str(Path(td) / "no_zoo"), mad_dir=str(fake_mad), mad_tasks=["compression"],
        )
        assert required_mad_tasks("all", ns_all_comp) == ["compression", "fuzzy-in-context-recall"]
        assert required_mad_tasks("hazy", ns_all_comp) == ["compression"]
        raised_fuz_missing = False
        try:
            preflight_stage("all", ns_all_comp)
        except FileNotFoundError as exc:
            raised_fuz_missing = "fuzzy-in-context-recall.yml" in str(exc)
        assert raised_fuz_missing, "Preflight failed to catch missing Stage 4 fuzzy YAML for `--stage all --mad-tasks compression`"

        # Incompatible LR (guaranteed distinct from ANY requested LR!) must raise ValueError
        bad_meta = json.loads(json.dumps(m_with_mad))
        bad_meta["unified_recipe"]["peak_lr"] = float(m_with_mad["unified_recipe"]["peak_lr"]) * 2.0 + 1e-4
        raised_inc = False
        try:
            load_compatible_results(p, bad_meta, overwrite=False)
        except ValueError:
            raised_inc = True
        assert raised_inc, "Incompatible resume was not rejected"

        # Nonstandard JSON NaN must be rejected on load (R2-2)
        p.write_text('{"meta": {}, "x": NaN}', encoding="utf-8")
        raised_nan = False
        try:
            load_compatible_results(p, meta, overwrite=False)
        except ValueError:
            raised_nan = True
        assert raised_nan, "Nonstandard JSON NaN was not rejected"

        # Malformed JSON must raise ValueError
        p.write_text("{broken json", encoding="utf-8")
        raised_mal = False
        try:
            load_compatible_results(p, meta, overwrite=False)
        except ValueError:
            raised_mal = True
        assert raised_mal, "Malformed JSON was not rejected"


def _verify_nonfinite_evidence_preservation(
    smoke_args,
    fake_zoo_segs,
    fake_fuzzy: dict,
    fake_comp: dict,
    fake_train,
    fake_val,
    fake_prepared: dict,
    device: torch.device,
):
    """P0 regression test for R3-1, R4-1, and R4-2:
      1. Broad NaN eval logits across ALL 4 workloads (Synthetic T5, Zoology, MAD generic & fuzzy,
         Prose val & counterfactual).
      2. Selective SINGLE-ELEMENT NaN eval logit in Synthetic T5, T1, and T2_rev bridge (leaving
         training-sample logits 100% finite — fixes R4-1).
      3. REAL nonfinite FP32 training losses WITHOUT mocking `_step_batch_micro` across ALL 4
         workloads (fixes R4-2).
      4. REAL `FloatingPointError` raised exclusively during `verify_trained_invert` inverse replay
         on a MAD arm, while structural routing `ValueError` still propagates loudly (fixes R4-2).
      5. Strict `save_json(..., allow_nan=False)` + strict reload on EVERY failure record!
    """
    class _NaNOnEvalChordV65(v65.ChordV65):
        def read(self, state, positions=None):
            logits = super().read(state, positions=positions)
            if not self.training:
                return torch.full_like(logits, float("nan"))
            return logits

    class _SingleNaNEvalChordV65(v65.ChordV65):
        """Injects ONE single NaN logit on the very first eval `read()` call only (R4-1)."""
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._injected = False

        def read(self, state, positions=None):
            logits = super().read(state, positions=positions)
            if (not self.training) and (not self._injected):
                self._injected = True
                logits = logits.clone()
                logits.reshape(-1)[0] = float("nan")
            return logits

    class _RealFP32NaNTrainChordV65(v65.ChordV65):
        """Produces REAL NaN logits during FP32 training so actual `_step_batch_micro` runs (R4-2)."""
        def read(self, state, positions=None):
            logits = super().read(state, positions=positions)
            if self.training:
                return logits * float("nan")
            return logits

    class _InvertOnlyFPENaNChordV65(v65.ChordV65):
        """Finite during train/eval, injects NaN exclusively during `invert()` replay (R4-2)."""
        def invert(self, uq, vq, ids=None, slots=None, start=0, stop=None):
            _ = v65.quantize_checked(torch.tensor([float("nan")], device=uq.device))
            return super().invert(uq, vq, ids=ids, slots=slots, start=start, stop=stop)

    class _Epoch2EvalFPEChordV65(v65.ChordV65):
        """Succeeds on epoch 1 eval, raises FloatingPointError exclusively on epoch 2 eval (R5-2)."""
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._eval_calls = 0

        def forward(self, ids, positions=None):
            if not self.training:
                self._eval_calls += 1
                if self._eval_calls > 2:
                    _ = v65.quantize_checked(torch.tensor([float("nan")], device=ids.device))
            return super().forward(ids, positions=positions)

    MODEL_REGISTRY["_SmokeNaNEval"] = _NaNOnEvalChordV65
    MODEL_REGISTRY["_SmokeSingleNaNEval"] = _SingleNaNEvalChordV65
    MODEL_REGISTRY["_SmokeRealFP32NaNTrain"] = _RealFP32NaNTrainChordV65
    MODEL_REGISTRY["_SmokeInvertNaN"] = _InvertOnlyFPENaNChordV65
    MODEL_REGISTRY["_SmokeEpoch2EvalFPE"] = _Epoch2EvalFPEChordV65
    try:
        with tempfile.TemporaryDirectory() as td:
            fake_zoo = {
                "vocab_size": 64,
                "max_len": 64,
                "train_segments": fake_zoo_segs,
                "test_segments": fake_zoo_segs,
            }
            # 1. Broad NaN eval logits across all 4 workloads
            r_t5 = run_synth_task("_SmokeNaNEval", "T5", steps=1, requested_seed=4099, args=smoke_args, device=device, smoke=True)
            assert r_t5["status"] == "failed_nonfinite" and r_t5["metrics"]["reset_logit_shift"] is None
            assert r_t5["diagnostics"]["T5_reset_shift_le_0_35"] is False

            r_zoo = run_zoology_arm("_SmokeNaNEval", fake_zoo, 4099, smoke_args, device)
            assert r_zoo["status"] == "failed_nonfinite" and r_zoo["final"]["loss"] is None and r_zoo["history"][0]["loss"] is None

            r_mad_g = run_mad_arm("_SmokeNaNEval", "in-context-recall", fake_comp, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
            r_mad_f = run_mad_arm("_SmokeNaNEval", "fuzzy-in-context-recall", fake_fuzzy, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
            assert r_mad_g["status"] == "failed_nonfinite" and r_mad_g["final"]["loss"] is None
            assert r_mad_f["status"] == "failed_nonfinite" and r_mad_f["final"]["loss"] is None

            r_prose = run_prose_arm("_SmokeNaNEval", fake_train, fake_val, None, 4099, smoke_args, device, smoke=True)
            assert r_prose["status"] == "failed_nonfinite" and r_prose["metrics"]["smoke_val_ce"] is None
            m_cf_nan = build_model("_SmokeNaNEval", 64, 32, 2, 4, 64, device)
            cf_nan = _finalize_arm_record({"counterfactual": counterfactual_with_decomposition(m_cf_nan, fake_prepared, device)})
            assert cf_nan["status"] == "failed_nonfinite" and cf_nan["counterfactual"]["near_far"]["delta_D"] is None

            # 2. Selective SINGLE-ELEMENT NaN eval logit in T5, T1, AND T2_rev bridge (R4-1)
            r_sel_t5 = run_synth_task("_SmokeSingleNaNEval", "T5", steps=1, requested_seed=4099, args=smoke_args, device=device, smoke=True)
            r_sel_t1 = run_synth_task("_SmokeSingleNaNEval", "T1", steps=1, requested_seed=4099, args=smoke_args, device=device, smoke=True)
            r_sel_t2 = run_synth_task("_SmokeSingleNaNEval", "T2_rev", steps=1, requested_seed=4099, args=smoke_args, device=device, smoke=True)
            for lbl, rec in (("T5", r_sel_t5), ("T1", r_sel_t1), ("T2_rev", r_sel_t2)):
                assert rec["status"] == "failed_nonfinite", f"Selective single NaN escaped {lbl}: {rec['status']}"
                assert any("nonfinite_eval_logits" in s for s in rec["nonfinite_diagnostics"]["reasons"]), rec["nonfinite_diagnostics"]

            # 3. REAL FP32 nonfinite training loss (actual `_step_batch_micro`, NOT mocked!) across all 4 workloads (R4-2)
            r_fp32_synth = run_synth_task("_SmokeRealFP32NaNTrain", "T1", steps=2, requested_seed=4099, args=smoke_args, device=device, smoke=True)
            r_fp32_zoo = run_zoology_arm("_SmokeRealFP32NaNTrain", fake_zoo, 4099, smoke_args, device)
            r_fp32_mad = run_mad_arm("_SmokeRealFP32NaNTrain", "in-context-recall", fake_comp, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
            r_fp32_prose = run_prose_arm("_SmokeRealFP32NaNTrain", fake_train, fake_val, None, 4099, smoke_args, device, smoke=True)
            for lbl, rec in (("synth", r_fp32_synth), ("zoo", r_fp32_zoo), ("mad", r_fp32_mad), ("prose", r_fp32_prose)):
                assert rec["status"] == "failed_nonfinite" and rec["optimizer_steps"] == 0, (lbl, rec["status"])
            assert r_fp32_prose["checkpoints"][-1]["last100_ce"] is None and r_fp32_prose["checkpoints"][-1]["nonfinite_recent"] is True

            # 4. REAL FloatingPointError exclusively in `verify_trained_invert` inverse replay (R4-2)
            r_inv_mad = run_mad_arm("_SmokeInvertNaN", "in-context-recall", fake_comp, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
            assert r_inv_mad["status"] == "failed_nonfinite"
            assert r_inv_mad["trained_invert_check"]["changed_ints"] is None
            assert r_inv_mad["trained_invert_check"]["nonfinite_error"]

            # Structural ValueError in `verify_trained_invert` must NOT be swallowed (R4-2)
            m_struct = build_model("ChordV65", 16, 32, 2, 4, 64, device)
            def _raise_struct(*_a, **_kw):
                raise ValueError("synthetic structural route mismatch")
            m_struct.invert = _raise_struct
            raised_struct = False
            try:
                verify_trained_invert(m_struct, fake_comp["train_x"][:2].to(device), use_amp=False)
            except ValueError:
                raised_struct = True
            assert raised_struct, "Structural ValueError was wrongly swallowed by verify_trained_invert"

            # 4b. R5-2: Failed final MAD evaluation clears `final` while preserving epoch 1 in `history`!
            r_ep2_fpe = run_mad_arm("_SmokeEpoch2EvalFPE", "in-context-recall", fake_comp, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
            assert r_ep2_fpe["status"] == "failed_nonfinite"
            assert r_ep2_fpe["final"] is None, f"Stale epoch 1 final metrics survived failed epoch 2 eval: {r_ep2_fpe['final']}"
            assert len(r_ep2_fpe["history"]) == 1 and r_ep2_fpe["history"][0]["epoch"] == 1

            # 5. Strict `save_json(..., allow_nan=False)` AND strict reload MUST succeed on EVERY record!
            bundle = {
                "t5": r_t5,
                "zoology": r_zoo,
                "mad_generic": r_mad_g,
                "mad_fuzzy": r_mad_f,
                "prose_eval_nan": r_prose,
                "prose_cf_nan": cf_nan,
                "sel_t5": r_sel_t5,
                "sel_t1": r_sel_t1,
                "sel_t2": r_sel_t2,
                "fp32_synth": r_fp32_synth,
                "fp32_zoo": r_fp32_zoo,
                "fp32_mad": r_fp32_mad,
                "fp32_prose": r_fp32_prose,
                "invert_mad": r_inv_mad,
                "ep2_eval_fpe": r_ep2_fpe,
            }
            out_p = Path(td) / "nonfinite_evidence.json"
            save_json(out_p, bundle)
            reloaded = json.loads(out_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            assert all(v["status"] == "failed_nonfinite" and "nonfinite_diagnostics" in v for v in reloaded.values())
    finally:
        for k in ("_SmokeNaNEval", "_SmokeSingleNaNEval", "_SmokeRealFP32NaNTrain", "_SmokeInvertNaN", "_SmokeEpoch2EvalFPE"):
            MODEL_REGISTRY.pop(k, None)


def run_smoke_suite(args, meta: dict, device: torch.device) -> dict:
    """Fast CPU/GPU end-to-end verification of ALL unified train/eval/wrapper/guard paths."""
    print("=== SMOKE: Verifying unified v6.5 train/eval/wrapper/provenance guards ===", flush=True)
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.hazy_dim = 32
    smoke_args.hazy_depth = 2
    smoke_args.hazy_heads = 4
    smoke_args.mad_epochs = 2
    smoke_args.mad_mem_epochs = 2
    smoke_args.zoology_epochs = 1
    smoke_args.micro_batch = 2
    smoke_args.eval_micro_batch = 4

    # 1. Verify M1 (heterogeneous masked accumulation), m5 (tensor positions), B3/R2-2/R3-2/R3-3/R3-4 guards
    _verify_masked_microbatch_and_positions(device)
    _verify_provenance_and_resume_guards(meta, smoke_args, device)

    # 2. Verify R2-1 & R3-5 exact 10-gate Phase-2 scoreboard against ACTUAL checked-in `t4_v63_evidence.json`
    v63_ev_path = V61_DIR / "t4_v63_evidence.json"
    v63_ev = json.loads(v63_ev_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    v63_metrics = v63_ev["results"]["ChordV63"]
    v63_computed_gates = {}
    for t_name in ("T1", "T2_rev", "T3", "T4", "T5"):
        g_t, d_t = evaluate_synth_gates(t_name, v63_metrics[t_name]["metrics"])
        v63_computed_gates.update(g_t)
        if t_name == "T5":
            assert d_t["T5_reset_shift_le_0_35"] is True
    assert v63_computed_gates == v63_ev["gates"]["ChordV63"], (v63_computed_gates, v63_ev["gates"]["ChordV63"])
    assert len(v63_computed_gates) == 10 and all(v63_computed_gates.values())
    assert evaluate_synth_gates("T2_fwd", v63_metrics["T2_rev"]["metrics"]) == ({}, {})
    # NaN-safety on gates (`min(1.0, nan)` must NOT falsely pass!)
    nan_t1 = dict(v63_metrics["T1"]["metrics"], **{"16_random": float("nan")})
    assert evaluate_synth_gates("T1", nan_t1)[0]["T1 M=16"] is False

    # 3. Verify B1 unified synthetic batch rule & cursor across ALL 6 T1-T5 tasks (incl. T2_fwd!)
    synth_res = {}
    for task in SYNTH_TASK_ORDER:
        r = run_synth_task("ChordV65", task, steps=2, requested_seed=4099, args=smoke_args, device=device, smoke=True)
        assert r["optimizer_steps"] == 2 and r["skipped_updates"] == 0 and r["status"] == "completed"
        synth_res[task] = r["final_loss"]

    # 4. Verify M6 fuzzy diagnostics across ChordV65, ChordV65_NoPtr, ChordV64_Full, AND StdDense
    #    AND verify R2-5 consistent unified optimizer groups on ChordV64_Full!
    rng = torch.Generator().manual_seed(7)
    tr_x = torch.randint(0, 16, (8, 32), generator=rng)
    tr_y = torch.full((8, 32), -100, dtype=torch.long)
    tr_y[:4, 10:15] = torch.randint(0, 16, (4, 5), generator=rng)
    tr_y[4:, 10:25] = torch.randint(0, 16, (4, 15), generator=rng)
    te_x = torch.randint(0, 16, (6, 32), generator=rng)
    te_y = torch.full((6, 32), -100, dtype=torch.long)
    te_y[:, 20:23] = te_x[:, 5:8]
    fake_fuzzy = {"train_x": tr_x, "train_y": tr_y, "test_x": te_x, "test_y": te_y, "vocab_size": 16, "seq_len": 32, "leak_frac": 0.0}
    s_fuz = run_mad_arm("ChordV65", "fuzzy-in-context-recall", fake_fuzzy, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
    s_fuz_noptr = run_mad_arm("ChordV65_NoPtr", "fuzzy-in-context-recall", fake_fuzzy, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
    s_fuz_v64 = run_mad_arm("ChordV64_Full", "fuzzy-in-context-recall", fake_fuzzy, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
    s_fuz_dense = run_mad_arm("StdDense", "fuzzy-in-context-recall", fake_fuzzy, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
    assert s_fuz["final"]["model_routing"]["pointer_kind"] == "v65_suffix_null"
    assert s_fuz_noptr["final"]["model_routing"] is None and s_fuz_dense["final"]["model_routing"] is None
    assert s_fuz_v64["final"]["model_routing"]["pointer_kind"] == "v64_unigram_l0"
    assert s_fuz_v64["final"]["model_routing"]["by_match_len"]["m1"]["mean_pi0"] is None
    assert (
        s_fuz["final"]["reference_coverage"]
        == s_fuz_noptr["final"]["reference_coverage"]
        == s_fuz_v64["final"]["reference_coverage"]
        == s_fuz_dense["final"]["reference_coverage"]
    )
    # R2-5 check: ChordV64_Full must ALSO have PerHeadRMSNorm wd == 0.0 and monarch_factors == 3
    m64_chk = build_model("ChordV64_Full", 16, 32, 2, 4, 64, device)
    opt64, _ = make_unified_optimizer(m64_chk, peak_lr=1e-3, wd=0.1)
    p_wd64 = {id(p): (g["weight_decay"], g.get("monarch_factors", 1)) for g in opt64.param_groups for p in g["params"]}
    for mod in m64_chk.modules():
        if isinstance(mod, v63.PerHeadRMSNorm):
            assert p_wd64[id(mod.weight)][0] == 0.0
        elif isinstance(mod, v62.ClosMonarchLinear):
            for p in mod.parameters():
                assert p_wd64[id(p)][1] == mod.factors

    # 5. Verify compression wrapper + actual `eval_zoology_v65` token-weighted evaluation (m6)
    fake_comp = {"train_x": tr_x, "train_y": tr_x.clone(), "test_x": te_x, "test_y": te_x.clone(), "vocab_size": 16, "seq_len": 32, "leak_frac": 0.0}
    s_comp = run_mad_arm("ChordV65", "compression", fake_comp, 4099, smoke_args, _dummy_posemb_sincos_1d, device)
    assert s_comp["params"]["pointer"] == 2 * (2 * 32 + 7) and not s_comp["effective_tie_embeddings"]

    class _FakeZooSeg:
        def __init__(self, inputs, labels, slices):
            self.inputs, self.labels, self.slices = inputs, labels, slices

        def __len__(self):
            return int(self.inputs.size(0))

    m_zoo = build_model("ChordV65", 64, 32, 2, 4, 64, device)
    zoo_segs = [
        _FakeZooSeg(
            inputs=torch.randint(0, 64, (5, 32), generator=rng),
            labels=torch.cat((torch.full((5, 28), -100, dtype=torch.long), torch.randint(0, 64, (5, 4), generator=rng)), dim=1),
            slices={"input_seq_len": 64, "num_kv_pairs": 4},
        ),
        _FakeZooSeg(
            inputs=torch.randint(0, 64, (3, 32), generator=rng),
            labels=torch.cat((torch.full((3, 24), -100, dtype=torch.long), torch.randint(0, 64, (3, 8), generator=rng)), dim=1),
            slices={"input_seq_len": 512, "num_kv_pairs": 128},
        ),
    ]
    z_ev1 = eval_zoology_v65(m_zoo, zoo_segs, 1, device, False)
    z_ev4 = eval_zoology_v65(m_zoo, zoo_segs, 4, device, False)
    assert abs(z_ev1["loss"] - z_ev4["loss"]) < 1e-6 and z_ev1["scored_tokens"] == 5 * 4 + 3 * 8

    # 6. Verify prose smoke (real val_ce + train_ce, n1) + single-pass counterfactual exact parity (n2)
    fake_train = np.random.default_rng(4099).integers(4096, size=2048, dtype=np.uint16)
    fake_val = np.random.default_rng(4100).integers(4096, size=512, dtype=np.uint16)
    s_prose = run_prose_arm("ChordV65", fake_train, fake_val, None, 4099, smoke_args, device, smoke=True)

    m_cf = build_model("ChordV65", 64, 32, 2, 4, 64, device)
    fake_prepared = {
        "near_far": [
            ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 7),
            ([1, 2, 3, 4, 5, 6, 7, 11, 12, 10], 7),
            ([1, 5, 3, 4, 2, 6, 7, 8, 9, 10], 7),
            ([1, 5, 3, 4, 2, 6, 7, 11, 12, 10], 7),
            ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 7),
            ([1, 2, 3, 4, 5, 6, 7, 11, 12, 10], 7),
            ([1, 5, 3, 4, 2, 6, 7, 8, 9, 10], 7),
            ([1, 5, 3, 4, 2, 6, 7, 11, 12, 10], 7),
        ]
    }
    cf_new = counterfactual_with_decomposition(m_cf, fake_prepared, device)
    cf_old = r61.counterfactual(m_cf, fake_prepared, device)
    assert abs(cf_new["near_far"]["delta_D"] - cf_old["near_far"]["delta_D"]) < 1e-12
    assert cf_new["near_far"]["both_correct"] == cf_old["near_far"]["both_correct"]
    assert cf_new["near_far"]["single_correct"] == cf_old["near_far"]["single_correct"]
    assert cf_new["near_far"]["paired_t"] is None and cf_new["near_far"]["paired_t_degenerate"] is True

    # 7. Verify R3-1 nonfinite evidence preservation across ALL 4 workloads + strict `save_json`
    _verify_nonfinite_evidence_preservation(
        smoke_args, zoo_segs, fake_fuzzy, fake_comp, fake_train, fake_val, fake_prepared, device
    )

    # 8. Verify unified batch rule (exact + pair_aligned), LR schedule, and scheduled k-factor WD (m3)
    assert unified_batch_size(512) == 32 and unified_batch_size(128) == 128 and unified_batch_size(32) == 256
    assert unified_batch_size(99, pair_aligned=False) == 165 and unified_batch_size(99, pair_aligned=True) == 164
    assert abs(unified_lr(150, 1500, 1e-3) - 1e-3) < 1e-12
    assert abs(unified_lr(1500, 1500, 1e-3) - 1e-4) < 1e-12
    opt_wd, _ = make_unified_optimizer(m_cf, peak_lr=1e-3, wd=0.1)
    set_optimizer_lr(opt_wd, 2e-4)
    for g in opt_wd.param_groups:
        if g.get("monarch_factors", 1) > 1:
            lhs = (1.0 - g["lr"] * g["weight_decay"]) ** g["monarch_factors"]
            assert abs(lhs - (1.0 - 2e-4 * 0.1)) < 1e-14

    out = {
        "masked_microbatch_and_positions": "PASS",
        "provenance_and_resume_guards": "PASS",
        "nonfinite_evidence_preservation": "PASS",
        "phase2_10_gates_v63_exact_artifact": "PASS",
        "v64_unified_optimizer_parity": "PASS",
        "zoology_token_weighted_eval": "PASS",
        "synth_losses": synth_res,
        "fuzzy_ref_coverage": s_fuz["final"]["reference_coverage"],
        "compression_ae_params": s_comp["params"],
        "prose_smoke": s_prose["metrics"],
        "counterfactual_parity": "PASS",
    }
    print("SMOKE PASS:", json.dumps(out, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Main CLI Driver
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "synth", "hazy", "prose", "lag_ab", "all"), default="smoke")
    p.add_argument(
        "--models", nargs="+", default=["ChordV65"], choices=list(MODEL_REGISTRY.keys()),
        help="Models to run in Stages 1-3 (Stage 4 uses --lag-pairs to run paired lag A/B arms)",
    )
    p.add_argument(
        "--lag-pairs", choices=("both", "ptr", "noptr"), default="both",
        help="Stage 4 paired lag-1 arms: both (4 arms), ptr (ChordV65 vs LagDelta), or noptr (NoPtr vs NoPtr_LagDelta)",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[4099])
    p.add_argument("--zoology-dir", type=str, default="/content/zoology")
    p.add_argument("--mad-dir", type=str, default="/content/mad-lab")
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/chord_v6_1_cache"))
    p.add_argument("--out", type=Path, default=None, help="Output JSON (defaults to separate smoke vs run paths)")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing incompatible JSON")
    p.add_argument("--force-rerun", action="store_true", help="Re-run already-completed arms when resuming")

    # Unified recipe defaults (Astra §5.2)
    p.add_argument("--lr", type=float, default=UNIFIED_PEAK_LR)
    p.add_argument("--wd", type=float, default=UNIFIED_WD)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--eval-micro-batch", type=int, default=32)

    # Stage 1 (T1-T5)
    p.add_argument("--synth-tasks", nargs="+", default=list(SYNTH_TASK_ORDER), choices=list(SYNTH_TASK_ORDER))
    p.add_argument("--t2-supervision", choices=("query", "alignment", "contrastive"), default="query")

    # Stage 2 (Zoology + MAD)
    p.add_argument("--hazy-dim", type=int, default=128)
    p.add_argument("--hazy-depth", type=int, default=2)
    p.add_argument("--hazy-heads", type=int, default=4)
    p.add_argument("--zoology-scale", type=float, default=0.2)
    p.add_argument("--zoology-epochs", type=int, default=1)
    p.add_argument("--mad-tasks", nargs="+", default=list(MAD_TASK_ORDER), choices=list(MAD_TASK_ORDER))
    p.add_argument("--mad-epochs", type=int, default=25)
    p.add_argument("--mad-mem-epochs", type=int, default=200)
    p.add_argument("--skip-zoology", action="store_true")
    p.add_argument("--skip-mad", action="store_true")
    p.add_argument("--skip-prose", action="store_true")

    # Stage 3 & Stage 4 (TinyStories Prose)
    p.add_argument("--lm-dim", type=int, default=256)
    p.add_argument("--lm-depth", type=int, default=6)
    p.add_argument("--prose-steps", type=int, default=1500)

    args = p.parse_args()
    if args.out is None:
        args.out = Path("/tmp/results_v65_smoke.json" if args.stage == "smoke" else "/tmp/results_v65.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_determinism(device)

    meta = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "chord_sha": git_sha(REPO_ROOT),
        "source_sha256": collect_source_hashes(),
        "unified_recipe": {
            "peak_lr": args.lr,
            "weight_decay": args.wd,
            "betas": list(UNIFIED_BETAS),
            "warmup_frac": UNIFIED_WARMUP_FRAC,
            "min_lr_frac": UNIFIED_MIN_LR_FRAC,
            "token_budget": UNIFIED_TOKEN_BUDGET,
            "max_batch": UNIFIED_MAX_BATCH,
            "pair_aligned_t3_t4_even_floor": True,
            "window": UNIFIED_WINDOW,
            "chunk_size": UNIFIED_CHUNK_SIZE,
            "ptr_drop": 0.0,
            "t2_supervision": args.t2_supervision,
            "zoology_scale": args.zoology_scale,
        },
    }

    if args.stage == "smoke":
        refuse_overwrite_non_smoke(args.out, overwrite=args.overwrite)
        smoke_out = {
            "kind": "chord_v65_smoke",
            "meta": meta,
            "smoke": run_smoke_suite(args, meta, device),
        }
        save_json(args.out, smoke_out)
        return

    preflight_stage(args.stage, args)
    meta["chord_sha"] = require_git_sha(REPO_ROOT, "Chord")
    if args.stage in ("hazy", "all") and not args.skip_zoology:
        meta["zoology_sha"] = require_git_sha(args.zoology_dir, "Zoology")
    if required_mad_tasks(args.stage, args):
        meta["mad_sha"] = require_git_sha(args.mad_dir, "MAD-Lab")
    out = load_compatible_results(args.out, meta, overwrite=args.overwrite)
    out["runs"].append({
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": args.stage,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    })

    if args.stage in ("synth", "all"):
        print("\n================ STAGE 1: T1-T5 SYNTHETIC SUITE (UNIFIED v6.5) ================", flush=True)
        for seed in args.seeds:
            for mname in args.models:
                key = f"{mname}__s{seed}"
                out["synth"].setdefault(key, {})
                for task in args.synth_tasks:
                    fp = workload_fingerprint("synth", out["meta"], args, device, {"task": task, "steps": r61.SCHEDULE[task]})
                    if ensure_arm_compatible_or_absent(
                        out["synth"][key], task, fp, args.force_rerun,
                        expected_model=mname, expected_seed=seed, expected_task=task,
                    ):
                        print(f"  [Synth {key} {task}] Resuming (already complete)", flush=True)
                        continue
                    out["synth"][key][task] = run_synth_task(
                        mname, task, r61.SCHEDULE[task], seed, args, device, fingerprint=fp
                    )
                    save_json(args.out, out)

    if args.stage in ("hazy", "all"):
        print("\n================ STAGE 2: HAZYRESEARCH YARDSTICK (UNIFIED v6.5) ================", flush=True)
        rh = get_rhazy()
        if not args.skip_zoology:
            zoo_data = rh.build_zoology_segments(args.zoology_dir, seed=123, scale=args.zoology_scale)
            fp_zoo = workload_fingerprint("zoology", out["meta"], args, device)
            for seed in args.seeds:
                for mname in args.models:
                    key = f"{mname}__s{seed}"
                    if ensure_arm_compatible_or_absent(
                        out["zoology"], key, fp_zoo, args.force_rerun, expected_model=mname, expected_seed=seed
                    ):
                        print(f"  [Zoology {key}] Resuming (already complete)", flush=True)
                        continue
                    out["zoology"][key] = run_zoology_arm(mname, zoo_data, seed, args, device, fingerprint=fp_zoo)
                    save_json(args.out, out)

        if not args.skip_mad:
            mad_inst = load_module_from_path("mad_instances", Path(args.mad_dir) / "mad" / "data" / "instances.py")
            mad_pos = load_module_from_path("mad_posemb", Path(args.mad_dir) / "mad" / "model" / "layers" / "featurization" / "posemb.py")
            mad_cfgs = load_mad_task_configs(args.mad_dir, list(args.mad_tasks))
            for task in args.mad_tasks:
                ds = rh.generate_mad_dataset(task, mad_cfgs[task], mad_inst, seed=12345)
                fp_mad = workload_fingerprint("mad", out["meta"], args, device, {"task": task})
                out["mad"].setdefault(task, {})
                for seed in args.seeds:
                    for mname in args.models:
                        key = f"{mname}__s{seed}"
                        if ensure_arm_compatible_or_absent(
                            out["mad"][task], key, fp_mad, args.force_rerun,
                            expected_model=mname, expected_seed=seed, expected_task=task,
                        ):
                            print(f"  [MAD {task} {key}] Resuming (already complete)", flush=True)
                            continue
                        out["mad"][task][key] = run_mad_arm(
                            mname, task, ds, seed, args, mad_pos.posemb_sincos_1d, device, fingerprint=fp_mad
                        )
                        save_json(args.out, out)

    prose_cache_loaded = None

    def _get_prose_data():
        nonlocal prose_cache_loaded
        if prose_cache_loaded is None:
            tok, train_data, val, info = r61.prose_cache(args.cache_dir)
            if "prose_cache" in out and out["prose_cache"].get("sha256") != info.get("sha256"):
                raise ValueError(
                    "Refusing to merge runs with mismatched TinyStories `prose_cache` SHA-256 "
                    "(pass --overwrite to replace)"
                )
            out["prose_cache"] = info
            facts = r61.prepare_facts(tok)
            prose_cache_loaded = (train_data, val, facts, info.get("sha256"))
        return prose_cache_loaded

    if args.stage in ("prose", "all") and not args.skip_prose:
        print("\n================ STAGE 3: TINYSTORIES REVERSIBLE PROSE (UNIFIED v6.5) ================", flush=True)
        train_data, val, facts, cache_sha = _get_prose_data()
        fp_prose = workload_fingerprint("prose", out["meta"], args, device, {"prose_cache_sha256": cache_sha})
        for seed in args.seeds:
            for mname in args.models:
                key = f"{mname}__s{seed}"
                if ensure_arm_compatible_or_absent(
                    out["prose"], key, fp_prose, args.force_rerun, expected_model=mname, expected_seed=seed
                ):
                    print(f"  [Prose {key}] Resuming (already complete)", flush=True)
                    continue
                out["prose"][key] = run_prose_arm(
                    mname, train_data, val, facts, seed, args, device, fingerprint=fp_prose
                )
                save_json(args.out, out)

    if args.stage in ("lag_ab", "all"):
        print("\n================ STAGE 4: ISOLATED DELTA LAG-1 A/B (FUZZY + PROSE) ================", flush=True)
        ab_pairs = STAGE4_LAG_PAIR_MAP[args.lag_pairs]
        ab_arms = [m for pair in ab_pairs for m in pair]

        # Scrub/recompute any pre-existing Stage 4 deltas before running or saving ANY Stage 4 arm (R4-3)
        reconcile_stage4_paired_deltas(out)
        fp_fuz = None
        fp_prose_s4 = None
        if not args.skip_mad:
            rh = get_rhazy()
            mad_inst = load_module_from_path("mad_instances", Path(args.mad_dir) / "mad" / "data" / "instances.py")
            mad_pos = load_module_from_path("mad_posemb", Path(args.mad_dir) / "mad" / "model" / "layers" / "featurization" / "posemb.py")
            fuz_cfgs = load_mad_task_configs(args.mad_dir, ["fuzzy-in-context-recall"])
            ds_fuzzy = rh.generate_mad_dataset(
                "fuzzy-in-context-recall", fuz_cfgs["fuzzy-in-context-recall"], mad_inst, seed=12345
            )
            fp_fuz = workload_fingerprint("mad", out["meta"], args, device, {"task": "fuzzy-in-context-recall"})
            stage2_fuzzy = out["mad"].get("fuzzy-in-context-recall", {})
            for seed in args.seeds:
                for mname in ab_arms:
                    key = f"{mname}__s{seed}"
                    if ensure_arm_compatible_or_absent(
                        out["lag_ab"]["mad_fuzzy"], key, fp_fuz, args.force_rerun,
                        expected_model=mname, expected_seed=seed, expected_task="fuzzy-in-context-recall",
                    ):
                        continue
                    before_pd = json.dumps(out["lag_ab"]["paired_deltas"], sort_keys=True)
                    invalidate_stage4_deltas_for_arm(out["lag_ab"]["paired_deltas"], "mad_fuzzy", key)
                    if json.dumps(out["lag_ab"]["paired_deltas"], sort_keys=True) != before_pd:
                        save_json(args.out, out)
                    if (not args.force_rerun) and is_compatible_completed_arm(
                        stage2_fuzzy.get(key), fp_fuz, expected_model=mname, expected_seed=seed,
                        expected_task="fuzzy-in-context-recall",
                    ):
                        out["lag_ab"]["mad_fuzzy"][key] = stage2_fuzzy[key]
                        print(f"  [Stage 4 Fuzzy {key}] Reusing compatible completed Stage 2 baseline", flush=True)
                    else:
                        out["lag_ab"]["mad_fuzzy"][key] = run_mad_arm(
                            mname, "fuzzy-in-context-recall", ds_fuzzy, seed, args, mad_pos.posemb_sincos_1d, device,
                            fingerprint=fp_fuz,
                        )
                    reconcile_stage4_paired_deltas(out, ab_pairs, args.seeds, expected_fp_fuzzy=fp_fuz, expected_fp_prose=fp_prose_s4)
                    save_json(args.out, out)

        if not args.skip_prose:
            train_data, val, facts, cache_sha = _get_prose_data()
            fp_prose_s4 = workload_fingerprint("prose", out["meta"], args, device, {"prose_cache_sha256": cache_sha})
            reconcile_stage4_paired_deltas(out)
            for seed in args.seeds:
                for mname in ab_arms:
                    key = f"{mname}__s{seed}"
                    if ensure_arm_compatible_or_absent(
                        out["lag_ab"]["prose"], key, fp_prose_s4, args.force_rerun,
                        expected_model=mname, expected_seed=seed,
                    ):
                        continue
                    before_pd = json.dumps(out["lag_ab"]["paired_deltas"], sort_keys=True)
                    invalidate_stage4_deltas_for_arm(out["lag_ab"]["paired_deltas"], "prose", key)
                    if json.dumps(out["lag_ab"]["paired_deltas"], sort_keys=True) != before_pd:
                        save_json(args.out, out)
                    if (not args.force_rerun) and is_compatible_completed_arm(
                        out["prose"].get(key), fp_prose_s4, expected_model=mname, expected_seed=seed,
                    ):
                        out["lag_ab"]["prose"][key] = out["prose"][key]
                        print(f"  [Stage 4 Prose {key}] Reusing compatible completed Stage 3 baseline", flush=True)
                    else:
                        out["lag_ab"]["prose"][key] = run_prose_arm(
                            mname, train_data, val, facts, seed, args, device, fingerprint=fp_prose_s4
                        )
                    reconcile_stage4_paired_deltas(out, ab_pairs, args.seeds, expected_fp_fuzzy=fp_fuz, expected_fp_prose=fp_prose_s4)
                    save_json(args.out, out)

        # Final Stage 4 paired-delta reconciliation against run provenance & expected fingerprints (R3-2 & R4-3)
        reconcile_stage4_paired_deltas(
            out, ab_pairs, args.seeds, expected_fp_fuzzy=fp_fuz, expected_fp_prose=fp_prose_s4
        )
        save_json(args.out, out)


if __name__ == "__main__":
    main()
