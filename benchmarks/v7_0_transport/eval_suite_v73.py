# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Multi-Domain Evaluation, Long-Context NIAH, Downstream MC & Provenance Suite.

Addresses evaluation breadth and reproducible provenance (``Chord_v7.3_Technical_Review.md`` §7, §8.1):

  1. ``build_provenance_metadata`` & strict RFC-8259 JSON atomic serialization:
     - Stamps git commit SHA, branch, dirty flag/file count, Python/PyTorch/CUDA/Transformers/
       NumPy/lm-eval versions, GPU hardware & Ozaki FP64 environment flags, dataset descriptors,
       canonical SHA-256 of teacher/student configs and sibling source dependencies, explicit
       fast-vs-certified execution path labels, and RNG seeds.
     - Enforces strict RFC-8259 JSON (``allow_nan=False``) with recursive non-finite validation
       and atomic write-replace persistence.

  2. ``evaluate_multidomain_kl_ppl_v73``:
     - Streams Original Teacher vs Compiled/Healed Student across arbitrary multi-domain held-out
       corpora (canonical 5 domains: ``prose``, ``code``, ``math``, ``structured_json``,
       ``multilingual``; supports ``>= 1M`` streamed tokens in bounded GPU memory).
     - Seamless chunked LM-head support for BOTH standard ``nn.Linear``/tensor heads AND cleared
       ``TiedHeadTailVocabV73`` heads (``vocab_compression_v73.py``) with exact smallest-original-ID
       argmax tie-breaking, exact doc-boundary causal shift isolation, 0 ``[M, V]`` logit OOM when
       ``vocab_chunk_size < V``, and 0 inner-loop ``.item()`` / ``.cpu()`` / ``nonzero`` / bool-mask ops.
     - Reports per-domain, token-weighted aggregate, and macro-average Teacher/Student NLL & PPL,
       exact relative PPL delta ``%`` vs original teacher (explicitly checking the ``< 5%`` flagship
       milestone), ``KL(T || S)``, Top-1 agreement, and Teacher/Student Top-1 accuracy.

  3. ``generate_niah_probes_v73`` & ``evaluate_niah_suite_v73``:
     - Deterministic, seed-controlled single-needle and multi-needle passkey/KV retrieval probes
       across configurable context lengths (e.g. ``2K, 4K, 8K, 16K, 32K``) and depths
       (``5%, 25%, 50%, 75%, 95%``), supporting both tokenizer-backed text and token-ID modes.
     - Scores exact Teacher vs Student answer-token exact-match accuracy, token accuracy, target
       log-probability, answer-token KL, and optional autoregressive greedy rollout.

  4. ``evaluate_downstream_mc_v73``, ``run_lmeval_cli_v73`` & ``evaluate_downstream_mc_and_lmeval_v73``:
     - Zero-dependency chunked multiple-choice log-likelihood harness (PIQA, HellaSwag, ARC,
       Winogrande, GSM8K-MC) reporting BOTH unnormalized ``acc`` and length-normalized ``acc_norm``
       alongside Teacher-Student choice agreement, ``P(S correct | T correct)``, and
       ``P(S correct | T wrong)``.
     - Clean validated optional ``lm-eval`` CLI adapter (argv-only, no ``shell=True``, supports
       reproducible ``dry_run=True`` command synthesis and live execution when installed).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. Constants, Strict Validation, Safe Math & Strict RFC-8259 JSON Helpers
# =============================================================================

EVAL_SUITE_SCHEMA_VERSION_V73 = "chord.v7_3.eval_suite.v1"

CANONICAL_EVAL_DOMAINS_V73: Tuple[str, ...] = (
    "prose",
    "code",
    "math",
    "structured_json",
    "multilingual",
)

DEFAULT_NIAH_CONTEXT_LENGTHS_V73: Tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)
DEFAULT_NIAH_DEPTHS_V73: Tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)

_SAFE_CLI_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:,=+@-]+$")
_FORBIDDEN_PATH_CHARS_RE = re.compile(r"[\x00\r\n;|&`$<>]")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_LMEVAL_BATCH_SIZE_RE = re.compile(r"^(auto|auto:[1-9][0-9]*|[1-9][0-9]*)$")


def _validate_int(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} must be <= {max_val}")
    return int(val)


def _validate_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a finite real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f}")
    if min_val is not None:
        if strict_min and f <= min_val:
            raise ValueError(f"{name}={f} must be > {min_val}")
        if (not strict_min) and f < min_val:
            raise ValueError(f"{name}={f} must be >= {min_val}")
    if max_val is not None:
        if strict_max and f >= max_val:
            raise ValueError(f"{name}={f} must be < {max_val}")
        if (not strict_max) and f > max_val:
            raise ValueError(f"{name}={f} must be <= {max_val}")
    return f


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}")
    return val


def _validate_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    """Disable autocast cleanly on both CPU and CUDA for exact FP64 accumulation."""
    stack = contextlib.ExitStack()
    if hasattr(torch, "autocast"):
        stack.enter_context(torch.autocast(device_type="cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.autocast(device_type="cuda", enabled=False))
    return stack


def safe_exp_ppl(val_nll: float) -> Tuple[Optional[float], bool]:
    """Compute exact ``exp(val_nll)`` without silent clamping; return ``(None, True)`` on overflow."""
    if not isinstance(val_nll, (int, float)) or isinstance(val_nll, bool) or (not math.isfinite(float(val_nll))):
        return None, True
    try:
        ppl = math.exp(float(val_nll))
    except OverflowError:
        return None, True
    if not math.isfinite(ppl):
        return None, True
    return float(ppl), False


def safe_rel_ppl_delta_pct(
    student_nll: float,
    teacher_nll: float,
    student_ppl: Optional[float] = None,
    teacher_ppl: Optional[float] = None,
) -> Optional[float]:
    """Exact overflow-resistant relative perplexity increase ``%`` vs original teacher.

    Always computes ``100 * expm1(student_nll - teacher_nll)``, which equals
    ``100 * (exp(student_nll) - exp(teacher_nll)) / exp(teacher_nll)`` identically without
    intermediate ``100 * (PPL_S - PPL_T)`` overflow near ``NLL ~ 709`` and retains full precision
    for small ``delta_nll``.
    """
    _ = (student_ppl, teacher_ppl)
    if (
        isinstance(student_nll, bool)
        or isinstance(teacher_nll, bool)
        or not isinstance(student_nll, (int, float))
        or not isinstance(teacher_nll, (int, float))
    ):
        return None
    s_f = float(student_nll)
    t_f = float(teacher_nll)
    if not (math.isfinite(s_f) and math.isfinite(t_f)):
        return None
    delta_nll = s_f - t_f
    if not math.isfinite(delta_nll):
        return None
    try:
        val = 100.0 * math.expm1(delta_nll)
    except OverflowError:
        return None
    return float(val) if math.isfinite(val) else None


def _safe_scaled_mean(vals: Sequence[float]) -> Optional[float]:
    """Overflow-resistant scaled FP64 mean (returns ``None`` if empty or non-finite)."""
    if len(vals) == 0:
        return None
    fvals = [float(v) for v in vals]
    if not all(math.isfinite(v) for v in fvals):
        return None
    scale = max(abs(v) for v in fvals)
    if scale == 0.0:
        return 0.0
    res = (math.fsum(v / scale for v in fvals) / float(len(fvals))) * scale
    return float(res) if math.isfinite(res) else None


def _safe_scaled_weighted_mean(vals: Sequence[float], denom: float) -> Optional[float]:
    """Overflow-resistant scaled ``sum(vals) / denom`` (returns ``None`` if empty/invalid/overflow)."""
    if len(vals) == 0 or not math.isfinite(denom) or denom <= 0.0:
        return None
    fvals = [float(v) for v in vals]
    if not all(math.isfinite(v) for v in fvals):
        return None
    scale = max(abs(v) for v in fvals)
    if scale == 0.0:
        return 0.0
    res = (math.fsum(v / scale for v in fvals) / float(denom)) * scale
    return float(res) if math.isfinite(res) else None


def _to_strict_jsonable(obj: Any, path: str = "$") -> Any:
    """Validate and convert ``obj`` to strict RFC-8259 JSON primitives (no NaN/Inf/non-str keys)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at JSON path {path}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_strict_jsonable(asdict(obj), path=path)
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key at {path} must be str, got {type(k).__name__}: {k!r}")
            out[k] = _to_strict_jsonable(v, path=f"{path}.{k}")
        return out
    if isinstance(obj, (list, tuple)):
        return [_to_strict_jsonable(item, path=f"{path}[{idx}]") for idx, item in enumerate(obj)]
    raise TypeError(f"Unsupported type {type(obj).__name__} at JSON path {path}")


def assert_strict_rfc8259_json(obj: Any, path: str = "$") -> None:
    """Recursively verify ``obj`` is strictly RFC-8259 JSON serializable (zero NaN/Inf)."""
    clean = _to_strict_jsonable(obj, path=path)
    _ = json.dumps(clean, allow_nan=False, sort_keys=True)


def dump_strict_json(obj: Any, *, indent: Optional[int] = 2) -> str:
    """Serialize ``obj`` as strict RFC-8259 JSON (``allow_nan=False, sort_keys=True``)."""
    if indent is not None:
        indent = _validate_int(indent, "indent", min_val=0)
    clean = _to_strict_jsonable(obj)
    return json.dumps(clean, allow_nan=False, indent=indent, sort_keys=True)


def save_json_atomic(path: Union[str, Path], obj: Any) -> str:
    """Atomically write strict RFC-8259 JSON to ``path`` (with file + dir fsync) and return SHA-256."""
    if isinstance(path, str):
        _validate_nonempty_str(path, "path")
    elif not isinstance(path, Path):
        raise TypeError(f"path must be str or Path, got {type(path).__name__}")
    dst = Path(path)
    if not str(dst).strip():
        raise ValueError("path must be non-empty")
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = dump_strict_json(obj, indent=2) + "\n"
    raw = payload.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(dst))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    # Best-effort parent directory fsync for crash-safe rename durability on POSIX filesystems
    if hasattr(os, "O_DIRECTORY"):
        try:
            dir_fd = os.open(str(dst.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    return digest


def _canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of any strict-JSONable object."""
    clean = _to_strict_jsonable(obj)
    raw = json.dumps(clean, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. Strict Provenance Envelope (Review §7 & §8.1)
# =============================================================================


@dataclass(frozen=True)
class DatasetProvenanceV73:
    """Metadata descriptor for one evaluation dataset or domain split."""

    name: str
    split: str
    domain: str
    token_count: int
    n_docs: int = 0
    version: Optional[str] = None
    sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        ver = None if self.version is None else _validate_nonempty_str(self.version, "dataset.version")
        digest: Optional[str] = None
        if self.sha256 is not None:
            raw_hex = _validate_nonempty_str(self.sha256, "dataset.sha256")
            if not _SHA256_HEX_RE.fullmatch(raw_hex):
                raise ValueError(f"dataset.sha256 must be a 64-character hex SHA-256 digest, got {raw_hex!r}")
            digest = raw_hex.lower()
        return {
            "name": _validate_nonempty_str(self.name, "dataset.name"),
            "split": _validate_nonempty_str(self.split, "dataset.split"),
            "domain": _validate_nonempty_str(self.domain, "dataset.domain"),
            "token_count": _validate_int(self.token_count, "dataset.token_count", min_val=0),
            "n_docs": _validate_int(self.n_docs, "dataset.n_docs", min_val=0),
            "version": ver,
            "sha256": digest,
        }


def _safe_pkg_version(pkg_name: str) -> Optional[str]:
    mod = sys.modules.get(pkg_name)
    if mod is not None and hasattr(mod, "__version__"):
        return str(getattr(mod, "__version__"))
    try:
        return str(importlib.metadata.version(pkg_name))
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _probe_git_provenance(repo_root: Path) -> Dict[str, Any]:
    """Read exact git HEAD SHA, branch, and working-tree dirty state (never misreports failed status as clean)."""
    if shutil.which("git") is None:
        return {
            "available": False,
            "commit_sha": None,
            "branch": None,
            "is_dirty": None,
            "dirty_file_count": None,
            "status_error": "git_executable_not_found",
        }

    def _run_git(args: List[str]) -> Tuple[Optional[str], Optional[str]]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0:
                err_txt = (proc.stderr or "").strip() or f"returncode={proc.returncode}"
                return None, err_txt
            return proc.stdout, None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    head_out, head_err = _run_git(["rev-parse", "HEAD"])
    if head_out is None:
        return {
            "available": False,
            "commit_sha": None,
            "branch": None,
            "is_dirty": None,
            "dirty_file_count": None,
            "status_error": head_err,
        }
    branch_out, _ = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status_out, status_err = _run_git(["status", "--porcelain", "-uall"])
    if status_out is None:
        is_dirty: Optional[bool] = None
        dirty_count: Optional[int] = None
    else:
        dirty_lines = [ln for ln in status_out.splitlines() if ln.strip()]
        is_dirty = bool(len(dirty_lines) > 0)
        dirty_count = int(len(dirty_lines))
    return {
        "available": True,
        "commit_sha": head_out.strip(),
        "branch": None if branch_out is None else branch_out.strip(),
        "is_dirty": is_dirty,
        "dirty_file_count": dirty_count,
        "status_error": status_err,
    }


def _config_to_sha256(cfg: Any, label: str) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(sha256_hex, fingerprint_scope)`` for a config file, mapping, string, or module."""
    if cfg is None:
        return None, None
    if isinstance(cfg, Path):
        if not cfg.is_file():
            raise FileNotFoundError(f"{label} Path does not exist or is not a file: {cfg!r}")
        return _file_sha256(cfg), "file_bytes"
    if isinstance(cfg, str):
        p = Path(cfg)
        try:
            is_f = p.is_file()
        except OSError:
            is_f = False
        if is_f:
            return _file_sha256(p), "file_bytes"
        return _canonical_sha256({"value": cfg}), "canonical_string"
    if isinstance(cfg, nn.Module):
        # Structural & hyperparameter fingerprint (never calls .cpu() on GPU weights!)
        mod_attrs: Dict[str, Any] = {}
        for attr in ("vocab_size", "d_model", "v_head", "v_mid", "v_far", "r_mid", "r_far", "in_features", "out_features"):
            if hasattr(cfg, attr):
                v_a = getattr(cfg, attr)
                if isinstance(v_a, (int, float, str, bool)) or v_a is None:
                    mod_attrs[attr] = v_a
        mod_meta = {
            "class": type(cfg).__name__,
            "attrs": mod_attrs,
            "params": {
                k: {"shape": [int(s) for s in p.shape], "dtype": str(p.dtype)}
                for k, p in cfg.named_parameters()
            },
            "buffers": {
                k: {"shape": [int(s) for s in b.shape], "dtype": str(b.dtype)}
                for k, b in cfg.named_buffers()
            },
        }
        return _canonical_sha256(mod_meta), "module_structural_metadata"
    return _canonical_sha256(cfg), "canonical_json"


def build_provenance_metadata(
    *,
    device: Optional[Union[torch.device, str]] = None,
    datasets: Sequence[Union[DatasetProvenanceV73, Mapping[str, Any]]] = (),
    teacher_config: Any = None,
    student_config: Any = None,
    seeds: Optional[Mapping[str, int]] = None,
    student_path_label: str = "fast",
    repo_root: Optional[Union[str, Path]] = None,
    extra_dependency_files: Sequence[Union[str, Path]] = (),
    notes: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a strict RFC-8259 provenance envelope for every Chord v7.3 evaluation artifact."""
    path_lbl = _validate_nonempty_str(student_path_label, "student_path_label")
    dev = torch.device("cpu") if device is None else torch.device(device)
    this_file = Path(__file__).resolve()
    root = Path(repo_root).resolve() if repo_root is not None else this_file.parents[2]

    # Datasets
    if isinstance(datasets, (str, bytes)):
        raise TypeError("datasets must be a sequence of DatasetProvenanceV73 or mappings, not a str/bytes")
    if isinstance(extra_dependency_files, (str, bytes, Path)):
        raise TypeError("extra_dependency_files must be a sequence of paths, not a single str/Path")
    ds_list: List[Dict[str, Any]] = []
    total_ds_tokens = 0
    for item in datasets:
        if isinstance(item, DatasetProvenanceV73):
            d = item.to_dict()
        elif isinstance(item, Mapping):
            d = DatasetProvenanceV73(
                name=_validate_nonempty_str(item["name"], "dataset.name"),
                split=_validate_nonempty_str(item["split"], "dataset.split"),
                domain=_validate_nonempty_str(item["domain"], "dataset.domain"),
                token_count=_validate_int(item["token_count"], "dataset.token_count", min_val=0),
                n_docs=_validate_int(item.get("n_docs", 0), "dataset.n_docs", min_val=0),
                version=item.get("version"),
                sha256=item.get("sha256"),
            ).to_dict()
        else:
            raise TypeError(f"Unsupported dataset descriptor type: {type(item).__name__}")
        total_ds_tokens += int(d["token_count"])
        ds_list.append(d)

    # Seeds
    clean_seeds: Dict[str, int] = {}
    if seeds is not None:
        for k, v in seeds.items():
            clean_seeds[_validate_nonempty_str(k, "seed key")] = _validate_int(v, f"seeds[{k!r}]")

    # Hardware & Ozaki FP64 environment flags
    ozaki_env = {
        k: os.environ.get(k)
        for k in (
            "CUBLAS_EMULATE_DOUBLE_PRECISION",
            "CUBLAS_EMULATION_STRATEGY",
            "CUBLAS_WORKSPACE_CONFIG",
            "TORCH_COMPILE_DISABLE",
        )
    }
    hw: Dict[str, Any] = {
        "device": str(dev),
        "cuda_available": bool(torch.cuda.is_available()),
        "ozaki_fp64_env": ozaki_env,
    }
    if dev.type == "cuda" and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(dev)
        props = torch.cuda.get_device_properties(dev)
        hw.update(
            {
                "gpu_name": str(torch.cuda.get_device_name(dev)),
                "compute_capability": f"{major}.{minor}",
                "total_vram_mb": float(props.total_memory) / (1024.0 * 1024.0),
                "cuda_allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            }
        )

    # Dependency file SHA-256 manifest
    v70_dir = this_file.parent
    dep_candidates: Dict[str, Path] = {
        "eval_suite_v73.py": this_file,
        "chord_v70_macroblock.py": (v70_dir / "chord_v70_macroblock.py").resolve(),
        "vocab_compression_v73.py": v70_dir / "vocab_compression_v73.py",
        "subquadratic_grouped_paged_v73.py": v70_dir / "subquadratic_grouped_paged_v73.py",
        "pilot_qwen35_0p8b_v70.py": v70_dir / "pilot_qwen35_0p8b_v70.py",
        "atg_transport_v70.py": v70_dir / "atg_transport_v70.py",
        "tier1_zero_backprop_v70.py": v70_dir / "tier1_zero_backprop_v70.py",
        "cuda_v73_persistent_megakernel.py": v70_dir / "cuda_v73_persistent_megakernel.py",
        "cuda_v73_dyadic_flash.py": v70_dir / "cuda_v73_dyadic_flash.py",
        "attn_to_delta_transport_v73.py": v70_dir / "attn_to_delta_transport_v73.py",
    }
    macroblock_pkg_dir = v70_dir / "macroblock_v73"
    if macroblock_pkg_dir.is_dir():
        for mp in sorted(macroblock_pkg_dir.glob("*.py")):
            dep_candidates[f"macroblock_v73/{mp.name}"] = mp.resolve()
    for ep in extra_dependency_files:
        p = Path(ep).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"extra_dependency_files entry does not exist: {ep!r}")
        key = p.name if (p.name not in dep_candidates or dep_candidates[p.name] == p) else str(p)
        dep_candidates[key] = p
    dep_hashes = {name: _file_sha256(p) for name, p in sorted(dep_candidates.items()) if p.is_file()}

    t_cfg_sha, t_cfg_scope = _config_to_sha256(teacher_config, "teacher_config")
    s_cfg_sha, s_cfg_scope = _config_to_sha256(student_config, "student_config")
    cudnn_ver = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    env: Dict[str, Any] = {
        "schema_version": EVAL_SUITE_SCHEMA_VERSION_V73,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": _probe_git_provenance(root),
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": str(torch.__version__),
            "cuda_version": None if torch.version.cuda is None else str(torch.version.cuda),
            "cudnn_version": None if cudnn_ver is None else int(cudnn_ver),
            "numpy_version": _safe_pkg_version("numpy"),
            "transformers_version": _safe_pkg_version("transformers"),
            "datasets_version": _safe_pkg_version("datasets"),
            "lm_eval_version": _safe_pkg_version("lm_eval"),
            "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "torch_num_threads": int(torch.get_num_threads()),
        },
        "hardware": hw,
        "evaluation_config": {
            "student_path_label": path_lbl,
            "seeds": clean_seeds,
            "datasets": ds_list,
            "total_declared_dataset_tokens": int(total_ds_tokens),
            "teacher_config_sha256": t_cfg_sha,
            "teacher_config_fingerprint_scope": t_cfg_scope,
            "student_config_sha256": s_cfg_sha,
            "student_config_fingerprint_scope": s_cfg_scope,
        },
        "dependency_sha256": dep_hashes,
    }
    if notes is not None:
        env["notes"] = _to_strict_jsonable(dict(notes), path="$.notes")
    assert_strict_rfc8259_json(env)
    return env


# =============================================================================
# 2. Unified Zero-OOM Chunked LM Head Adapter & Streamed FP64 Scoring Core
# =============================================================================


def _same_device(d1: torch.device, d2: torch.device) -> bool:
    if d1.type != d2.type:
        return False
    if d1.index is None or d2.index is None:
        return True
    return d1.index == d2.index


def _resolve_eval_device(
    t_wrap: "_HeadWrapperV73",
    s_wrap: "_HeadWrapperV73",
    device: Optional[Union[torch.device, str]],
) -> torch.device:
    if t_wrap.device is not None and s_wrap.device is not None and not _same_device(t_wrap.device, s_wrap.device):
        raise ValueError(
            f"Teacher head device {t_wrap.device} != student head device {s_wrap.device}; place heads on the same device"
        )
    inferred = t_wrap.device or s_wrap.device or torch.device("cpu")
    if device is None:
        return inferred
    req = torch.device(device)
    if t_wrap.device is not None and not _same_device(t_wrap.device, req):
        raise ValueError(f"Requested device {req} != teacher head device {t_wrap.device}")
    if s_wrap.device is not None and not _same_device(s_wrap.device, req):
        raise ValueError(f"Requested device {req} != student head device {s_wrap.device}")
    # Prefer concrete indexed device (e.g. cuda:0 from head) when user passed bare "cuda"
    if req.index is None and inferred.type == req.type and inferred.index is not None:
        return inferred
    return req


def _validate_terminal_gain(student_terminal_gain: Optional[torch.Tensor], d_student: int) -> None:
    if student_terminal_gain is None:
        return
    if not isinstance(student_terminal_gain, torch.Tensor):
        raise TypeError(f"student_terminal_gain must be a torch.Tensor, got {type(student_terminal_gain).__name__}")
    if student_terminal_gain.ndim != 1 or int(student_terminal_gain.shape[0]) != d_student:
        raise ValueError(
            f"student_terminal_gain must have shape ({d_student},), got {tuple(student_terminal_gain.shape)}"
        )


def _validate_int_tensor(t: torch.Tensor, name: str) -> None:
    if t.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise TypeError(f"{name} must have an integer dtype (not bool/float), got {t.dtype}")


def _validate_mask_tensor(
    raw_mask: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert bool / non-negative numeric mask to ``(bool_mask, mask_ok_scalar)`` with 0 syncs."""
    m = raw_mask.detach().to(device=device)
    if m.dtype == torch.bool:
        return m, torch.full((), True, device=device, dtype=torch.bool)
    if m.is_floating_point():
        ok = torch.isfinite(m).all() & (m >= 0.0).all()
        return (torch.isfinite(m) & (m > 0.0)), ok
    ok = (m >= 0).all()
    return (m > 0), ok


_INDEXED_HEAD_PARAM_NAMES: Tuple[str, ...] = ("ids", "token_ids", "vocab_ids")


def _inspect_callable_head_kind(head: Callable[..., Any]) -> Tuple[str, Optional[str]]:
    """Classify a callable LM head as chunk-safe indexed or opaque full-logit.

    Returns ``(mode, kw_name)`` where ``mode`` is one of:
      - ``"method"``: object exposes ``.logits_for_ids(h_2d, ids_c)``
      - ``"pos"``: callable accepts ``(h_2d, ids_c)`` with 2nd param explicitly named in
        ``{"ids", "token_ids", "vocab_ids"}`` and no additional required parameters
      - ``"kw"``: callable accepts ``(h_2d, **{"<kw_name>": ids_c})`` where ``kw_name`` is
        explicitly named in ``{"ids", "token_ids", "vocab_ids"}`` (e.g., keyword-only ``ids``)
        and no other parameters beyond the hidden input are required
      - ``"opaque"``: opaque full-logit callable ``head(h_2d) -> [M, V]``
    """
    if hasattr(head, "logits_for_ids") and callable(getattr(head, "logits_for_ids")):
        return "method", None
    sig_target = head.forward if isinstance(head, nn.Module) else head
    try:
        sig = inspect.signature(sig_target)
    except (TypeError, ValueError):
        return "opaque", None
    params = list(sig.parameters.values())
    if len(params) < 2:
        return "opaque", None

    pos_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    optional_kinds = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

    def _is_optional(p: inspect.Parameter) -> bool:
        return (p.default is not inspect.Parameter.empty) or (p.kind in optional_kinds)

    p0 = params[0]
    if p0.kind not in (*pos_kinds, inspect.Parameter.VAR_POSITIONAL):
        return "opaque", None

    # Positional 2-arg indexed callable: head(h_2d, ids) / head(h_2d, token_ids) / head(h_2d, vocab_ids)
    p1 = params[1]
    if (
        p0.kind in pos_kinds
        and p1.kind in pos_kinds
        and p1.name in _INDEXED_HEAD_PARAM_NAMES
        and all(_is_optional(p) for p in params[2:])
    ):
        return "pos", None

    # Keyword-only or named-keyword indexed callable: e.g. head(h_2d, *, ids)
    for idx_p, p in enumerate(params[1:], start=1):
        if p.name in _INDEXED_HEAD_PARAM_NAMES and p.kind in kw_kinds:
            if all(_is_optional(q) for j, q in enumerate(params) if j not in (0, idx_p)):
                return "kw", p.name
    return "opaque", None


def _validate_head_chunking_contract(
    t_wrap: "_HeadWrapperV73",
    s_wrap: "_HeadWrapperV73",
    *,
    vocab_chunk_size: int,
    allow_full_vocab_callable: bool,
) -> bool:
    """Enforce zero-[M, V] allocation contract for opaque full-logit callables.

    Returns ``True`` iff the full-vocab callable fallback is actively permitted for an opaque head.
    """
    has_opaque = (t_wrap.kind == "callable") or (s_wrap.kind == "callable")
    if not has_opaque:
        return False
    if vocab_chunk_size < t_wrap.vocab_size and not allow_full_vocab_callable:
        raise ValueError(
            f"Opaque full-logit callable LM head would materialize [M, {t_wrap.vocab_size}] logits when "
            f"vocab_chunk_size={vocab_chunk_size} < vocab_size={t_wrap.vocab_size}. Supply an indexed callable "
            "with an explicit 'ids'/'token_ids'/'vocab_ids' parameter or .logits_for_ids(h, ids), a "
            "TiedHeadTailVocabV73/nn.Linear/Tensor head, set vocab_chunk_size >= vocab_size, or explicitly "
            "pass allow_full_vocab_callable=True."
        )
    return True


class _HeadWrapperV73:
    """Unified adapter over ``TiedHeadTailVocabV73``, ``nn.Linear``, 2D ``Tensor``, or callable.

    Projection precision contract:
      - ``TiedHeadTailVocabV73`` always evaluates the native factorized bottleneck order
        ``(h @ B_tail) @ U^T`` + ``param_dtype`` bias via routing LUTs (both in ``iter_lm_head_chunks``
        and ``logits_for_ids``), guaranteeing bit-identical logits for identical teacher/student heads.
      - ``nn.Linear`` and 2D ``Tensor`` evaluate ``F.linear(h_in, W_c)`` in ``W.dtype`` and add
        ``bias`` in FP64 (matching ``vocab_compression_v73.chunked_vocab_kl_and_nll``).
      - All downstream log-softmax, NLL, KL, CE, and entropy reductions execute in centered FP64.
    """

    def __init__(
        self,
        head: Any,
        *,
        bias: Optional[torch.Tensor] = None,
        vocab_size: Optional[int] = None,
        d_model: Optional[int] = None,
    ) -> None:
        self.raw = head
        self.extra_bias = bias
        self._callable_mode: Optional[str] = None
        self._callable_ids_kw: Optional[str] = None
        if (
            hasattr(head, "iter_lm_head_chunks")
            and hasattr(head, "embed")
            and hasattr(head, "vocab_size")
            and hasattr(head, "d_model")
        ):
            self.kind = "tied_head_tail"
            self.vocab_size = int(head.vocab_size)
            self.d_model = int(head.d_model)
            self.param_dtype = head.param_dtype if hasattr(head, "param_dtype") else head.e_head.dtype
            self.device = head.e_head.device if hasattr(head, "e_head") else next(head.parameters()).device
            if bias is not None:
                raise ValueError("Do not pass external bias when head is TiedHeadTailVocabV73 (bias is on module)")
        elif isinstance(head, nn.Linear):
            self.kind = "dense_linear"
            if head.bias is not None and bias is not None:
                raise ValueError("Do not pass external bias when nn.Linear already has a bias parameter")
            self.weight = head.weight.detach()
            self.bias = head.bias.detach() if head.bias is not None else (None if bias is None else bias.detach())
            self.vocab_size = int(self.weight.shape[0])
            self.d_model = int(self.weight.shape[1])
            self.param_dtype = self.weight.dtype
            self.device = self.weight.device
        elif isinstance(head, torch.Tensor):
            if head.ndim != 2:
                raise ValueError(f"Tensor LM head weight must be 2D [V, d], got {tuple(head.shape)}")
            self.kind = "dense_tensor"
            self.weight = head.detach()
            self.bias = None if bias is None else bias.detach()
            self.vocab_size = int(self.weight.shape[0])
            self.d_model = int(self.weight.shape[1])
            self.param_dtype = self.weight.dtype
            self.device = self.weight.device
        elif callable(head) or (hasattr(head, "logits_for_ids") and callable(getattr(head, "logits_for_ids"))):
            if vocab_size is None or d_model is None:
                raise ValueError("Callable LM head requires explicit vocab_size and d_model")
            if bias is not None:
                raise ValueError("Do not pass external bias with a callable LM head")
            cmode, ckw = _inspect_callable_head_kind(head)
            self._callable_mode = cmode
            self._callable_ids_kw = ckw
            self.kind = "callable" if cmode == "opaque" else "indexed_callable"
            self.vocab_size = _validate_int(vocab_size, "vocab_size", min_val=1)
            self.d_model = _validate_int(d_model, "d_model", min_val=1)
            self.param_dtype = None
            self.device = None
        else:
            raise TypeError(
                f"Unsupported LM head type {type(head).__name__}; expected TiedHeadTailVocabV73, "
                "nn.Linear, 2D Tensor [V, d], or callable"
            )
        if self.kind in ("dense_linear", "dense_tensor") and self.bias is not None:
            if self.bias.ndim != 1 or int(self.bias.shape[0]) != self.vocab_size:
                raise ValueError(f"LM head bias shape {tuple(self.bias.shape)} != ({self.vocab_size},)")
            if not _same_device(self.bias.device, self.device):
                raise ValueError(f"LM head bias device {self.bias.device} != weight device {self.device}")

    def finiteness_check(self, device: torch.device) -> torch.Tensor:
        if self.kind == "tied_head_tail":
            ok = torch.full((), True, device=device, dtype=torch.bool)
            for p in self.raw.parameters():
                ok = ok & torch.isfinite(p.detach()).all()
            return ok
        if self.kind in ("dense_linear", "dense_tensor"):
            ok = torch.isfinite(self.weight).all()
            if self.bias is not None:
                ok = ok & torch.isfinite(self.bias).all()
            return ok
        return torch.full((), True, device=device, dtype=torch.bool)

    def prepare_chunk_context(self, h_2d: torch.Tensor) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
        """Precompute shared ``(h_in, q_mid, q_far)`` once per token chunk for factorized ``TiedHeadTailVocabV73``."""
        if self.kind != "tied_head_tail":
            return None
        mod = self.raw
        h_in = h_2d.to(dtype=self.param_dtype)
        q_mid: Optional[torch.Tensor] = None
        if getattr(mod, "v_tail", 0) > 0 and getattr(mod, "r_mid", 0) > 0:
            q_mid = F.linear(h_in, mod.b_tail.transpose(0, 1))
        q_far: Optional[torch.Tensor] = None
        if q_mid is not None and getattr(mod, "v_far", 0) > 0 and getattr(mod, "r_far", 0) > 0:
            q_far = q_mid[:, : mod.r_far]
        return h_in, q_mid, q_far

    def logits_for_ids(
        self,
        h_2d: torch.Tensor,
        ids_c: torch.Tensor,
        *,
        chunk_ctx: Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Compute exact logits ``[m_c, c]`` for an arbitrary chunk of original token IDs ``ids_c``.

        For ``TiedHeadTailVocabV73``, preserves the exact factorized ``(h @ B_tail) @ U^T`` arithmetic
        order of ``iter_lm_head_chunks`` via device routing LUTs (0 ``nonzero``, 0 bool-mask ``index``).
        """
        m_c = int(h_2d.shape[0])
        c_len = int(ids_c.shape[0])
        if self.kind in ("dense_linear", "dense_tensor"):
            w_c = self.weight.index_select(0, ids_c)
            z = F.linear(h_2d.to(dtype=w_c.dtype), w_c).to(dtype=torch.float64)
            if self.bias is not None:
                b_c = self.bias.index_select(0, ids_c)
                z = z + b_c.to(dtype=torch.float64).unsqueeze(0)
            return z
        if self.kind == "tied_head_tail":
            mod = self.raw
            h_in, q_mid, q_far = chunk_ctx if chunk_ctx is not None else self.prepare_chunk_context(h_2d)  # type: ignore[misc]
            zeros_z = torch.zeros((m_c, c_len), device=h_in.device, dtype=h_in.dtype)
            if mod.v_head == mod.vocab_size:
                slot_h = mod.head_slot_lut.index_select(0, ids_c)
                z = F.linear(h_in, F.embedding(slot_h, mod.e_head))
            else:
                if mod.v_head > 0:
                    slot_h = mod.head_slot_lut.index_select(0, ids_c)
                    z_h = F.linear(h_in, F.embedding(slot_h, mod.e_head))
                else:
                    z_h = zeros_z
                if mod.v_mid > 0 and q_mid is not None:
                    slot_m = mod.mid_slot_lut.index_select(0, ids_c)
                    z_m = F.linear(q_mid, F.embedding(slot_m, mod.u_mid))
                else:
                    z_m = zeros_z
                if mod.v_far > 0:
                    if q_far is not None:
                        slot_f = mod.far_slot_lut.index_select(0, ids_c)
                        z_f = F.linear(q_far, F.embedding(slot_f, mod.u_far))
                    else:
                        z_f = zeros_z
                    is_mid = mod.is_mid_lut.index_select(0, ids_c).unsqueeze(0)
                    z_tail = torch.where(is_mid, z_m, z_f)
                else:
                    z_tail = z_m
                if mod.v_head == 0:
                    z = z_tail
                else:
                    is_head = mod.is_head_lut.index_select(0, ids_c).unsqueeze(0)
                    z = torch.where(is_head, z_h, z_tail)
            if getattr(mod, "bias", None) is not None:
                b_c = mod.bias.detach().index_select(0, ids_c).to(dtype=z.dtype)
                z = z + b_c.unsqueeze(0)
            return z.to(dtype=torch.float64)
        if self.kind == "indexed_callable":
            if self._callable_mode == "method":
                z_raw = self.raw.logits_for_ids(h_2d, ids_c)
            elif self._callable_mode == "pos":
                z_raw = self.raw(h_2d, ids_c)
            elif self._callable_mode == "kw" and self._callable_ids_kw is not None:
                z_raw = self.raw(h_2d, **{self._callable_ids_kw: ids_c})
            else:
                raise RuntimeError(f"Unexpected indexed_callable mode: {self._callable_mode!r}")
            z = z_raw.to(dtype=torch.float64)
            if z.ndim != 2 or int(z.shape[0]) != m_c or int(z.shape[1]) != c_len:
                raise ValueError(f"Indexed callable head returned shape {tuple(z.shape)}, expected ({m_c}, {c_len})")
            return z
        raise RuntimeError("logits_for_ids is not supported for opaque full-logit callable head")


def _iter_paired_logit_chunks_f64(
    teacher_head: _HeadWrapperV73,
    student_head: _HeadWrapperV73,
    h_t_c: torch.Tensor,
    h_s_c: torch.Tensor,
    *,
    vocab_chunk_size: int,
    allow_full_vocab_callable: bool = False,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield disjoint ``(orig_ids [c], z_t [m_c, c] FP64, z_s [m_c, c] FP64)`` covering ``0..V-1``.

    Avoids ``[m_c, V]`` logit materialization whenever ``vocab_chunk_size < V`` across all supported
    heads (``TiedHeadTailVocabV73``, ``nn.Linear``, 2D ``Tensor``, and indexed callables). Opaque
    full-logit callables require explicit ``allow_full_vocab_callable=True`` when ``vocab_chunk_size < V``.
    """
    dev = h_t_c.device
    v_sz = teacher_head.vocab_size
    m_c = int(h_t_c.shape[0])
    _validate_head_chunking_contract(
        teacher_head, student_head, vocab_chunk_size=vocab_chunk_size, allow_full_vocab_callable=allow_full_vocab_callable
    )

    # Fast path 1: Student is TiedHeadTailVocabV73 and Teacher supports indexed chunking!
    if student_head.kind == "tied_head_tail" and teacher_head.kind != "callable":
        hs_in = h_s_c.to(dtype=student_head.param_dtype)
        t_ctx = teacher_head.prepare_chunk_context(h_t_c)
        for ids_c, zs_raw in student_head.raw.iter_lm_head_chunks(hs_in, vocab_chunk_size=vocab_chunk_size):
            zt_c = teacher_head.logits_for_ids(h_t_c, ids_c, chunk_ctx=t_ctx)
            yield ids_c, zt_c, zs_raw.to(dtype=torch.float64)
        return

    # Fast path 2: Teacher is TiedHeadTailVocabV73 and Student supports indexed chunking!
    if teacher_head.kind == "tied_head_tail" and student_head.kind != "callable":
        ht_in = h_t_c.to(dtype=teacher_head.param_dtype)
        s_ctx = student_head.prepare_chunk_context(h_s_c)
        for ids_c, zt_raw in teacher_head.raw.iter_lm_head_chunks(ht_in, vocab_chunk_size=vocab_chunk_size):
            zs_c = student_head.logits_for_ids(h_s_c, ids_c, chunk_ctx=s_ctx)
            yield ids_c, zt_raw.to(dtype=torch.float64), zs_c
        return

    # Fast path 3: Both are dense nn.Linear / Tensor (contiguous slices, 0 index_select overhead!)
    if teacher_head.kind in ("dense_linear", "dense_tensor") and student_head.kind in ("dense_linear", "dense_tensor"):
        wt_dev = teacher_head.weight
        bt_dev = None if teacher_head.bias is None else teacher_head.bias.to(dtype=torch.float64)
        ws_dev = student_head.weight
        bs_dev = None if student_head.bias is None else student_head.bias.to(dtype=torch.float64)
        ht_in = h_t_c.to(dtype=wt_dev.dtype)
        hs_in = h_s_c.to(dtype=ws_dev.dtype)
        for v0 in range(0, v_sz, vocab_chunk_size):
            v1 = min(v_sz, v0 + vocab_chunk_size)
            ids_c = torch.arange(v0, v1, device=dev, dtype=torch.int64)
            zt_c = F.linear(ht_in, wt_dev[v0:v1]).to(dtype=torch.float64)
            if bt_dev is not None:
                zt_c = zt_c + bt_dev[v0:v1].unsqueeze(0)
            zs_c = F.linear(hs_in, ws_dev[v0:v1]).to(dtype=torch.float64)
            if bs_dev is not None:
                zs_c = zs_c + bs_dev[v0:v1].unsqueeze(0)
            yield ids_c, zt_c, zs_c
        return

    # Fast path 4: Neither is opaque full-logit (e.g., indexed_callable paired with dense or indexed_callable)
    if teacher_head.kind != "callable" and student_head.kind != "callable":
        t_ctx = teacher_head.prepare_chunk_context(h_t_c)
        s_ctx = student_head.prepare_chunk_context(h_s_c)
        for v0 in range(0, v_sz, vocab_chunk_size):
            v1 = min(v_sz, v0 + vocab_chunk_size)
            ids_c = torch.arange(v0, v1, device=dev, dtype=torch.int64)
            zt_c = teacher_head.logits_for_ids(h_t_c, ids_c, chunk_ctx=t_ctx)
            zs_c = student_head.logits_for_ids(h_s_c, ids_c, chunk_ctx=s_ctx)
            yield ids_c, zt_c, zs_c
        return

    # Explicit opt-in fallback when one or both heads are opaque full-logit callables
    zt_full = teacher_head.raw(h_t_c).to(dtype=torch.float64) if teacher_head.kind == "callable" else None
    zs_full = student_head.raw(h_s_c).to(dtype=torch.float64) if student_head.kind == "callable" else None
    if zt_full is not None and (zt_full.ndim != 2 or int(zt_full.shape[0]) != m_c or int(zt_full.shape[1]) != v_sz):
        raise ValueError(f"Teacher callable head returned shape {tuple(zt_full.shape)}, expected ({m_c}, {v_sz})")
    if zs_full is not None and (zs_full.ndim != 2 or int(zs_full.shape[0]) != m_c or int(zs_full.shape[1]) != v_sz):
        raise ValueError(f"Student callable head returned shape {tuple(zs_full.shape)}, expected ({m_c}, {v_sz})")
    t_ctx = None if zt_full is not None else teacher_head.prepare_chunk_context(h_t_c)
    s_ctx = None if zs_full is not None else student_head.prepare_chunk_context(h_s_c)
    for v0 in range(0, v_sz, vocab_chunk_size):
        v1 = min(v_sz, v0 + vocab_chunk_size)
        ids_c = torch.arange(v0, v1, device=dev, dtype=torch.int64)
        zt_c = zt_full[:, v0:v1] if zt_full is not None else teacher_head.logits_for_ids(h_t_c, ids_c, chunk_ctx=t_ctx)
        zs_c = zs_full[:, v0:v1] if zs_full is not None else student_head.logits_for_ids(h_s_c, ids_c, chunk_ctx=s_ctx)
        yield ids_c, zt_c, zs_c


@torch.no_grad()
def _score_paired_hiddens_into_accumulators_f64(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    target_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    teacher_head: _HeadWrapperV73,
    student_head: _HeadWrapperV73,
    *,
    temperature: float,
    student_terminal_gain: Optional[torch.Tensor],
    vocab_chunk_size: int,
    tok_chunk_size: int,
    acc: Dict[str, torch.Tensor],
    allow_full_vocab_callable: bool = False,
) -> None:
    """2-pass centered online-softmax FP64 scoring of ``[..., d]`` hiddens into device accumulators.

    NLL & Perplexity are ALWAYS computed on unscaled (``T = 1.0``) logits via centered subtraction
    ``nll = (max - tgt_z) + log_sum`` (immune to large common logit offsets such as ``±1e16`` or
    ``1e100``), while Forward KL, CE, and teacher entropy are evaluated at ``temperature`` by
    subtracting the exact raw running max BEFORE scaling by ``1 / temperature`` (strictly shift-
    invariant for ALL ``temperature > 0``). Validates finiteness & upper-bound log-probs on BOTH
    passes, plus unclamped probability-sum and token-ID-sensitive cross-pass checksums for callable
    heads. Executes 0 ``.cpu()``, 0 ``aten::nonzero``, 0 bool-mask ``aten::index``, 0 ``.item()``,
    and 0 ``[M, V]`` logit allocations on chunk-safe heads.
    """
    dev = h_teacher.device
    v_sz = teacher_head.vocab_size
    d_t = teacher_head.d_model
    d_s = student_head.d_model
    use_temp = abs(temperature - 1.0) > 1e-15
    inv_temp = 1.0 / temperature
    has_callable = teacher_head.kind in ("callable", "indexed_callable") or student_head.kind in ("callable", "indexed_callable")

    if h_teacher.ndim < 2 or int(h_teacher.shape[-1]) != d_t:
        raise ValueError(f"Expected h_teacher[..., {d_t}], got {tuple(h_teacher.shape)}")
    if h_student.ndim < 2 or int(h_student.shape[-1]) != d_s:
        raise ValueError(f"Expected h_student[..., {d_s}], got {tuple(h_student.shape)}")
    if tuple(h_teacher.shape[:-1]) != tuple(target_ids.shape) or tuple(h_student.shape[:-1]) != tuple(target_ids.shape):
        raise ValueError(
            f"Leading shape mismatch: h_teacher={tuple(h_teacher.shape[:-1])}, "
            f"h_student={tuple(h_student.shape[:-1])}, target_ids={tuple(target_ids.shape)}"
        )
    if tuple(valid_mask.shape) != tuple(target_ids.shape):
        raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != target_ids shape {tuple(target_ids.shape)}")

    ht_2d = h_teacher.detach().reshape(-1, d_t)
    hs_2d = h_student.detach().reshape(-1, d_s)
    tgt_1d = target_ids.detach().reshape(-1).to(device=dev, dtype=torch.int64)
    val_1d = valid_mask.detach().reshape(-1).to(device=dev, dtype=torch.bool)
    m_tot = int(tgt_1d.shape[0])
    if m_tot == 0:
        return

    # Check finiteness ONLY on active tokens & sanitize ignored rows BEFORE matmul (0 * NaN isolation!)
    val_col = val_1d.unsqueeze(-1)
    acc["all_finite"] = (
        acc["all_finite"]
        & torch.where(val_col, torch.isfinite(ht_2d), torch.ones_like(ht_2d, dtype=torch.bool)).all()
        & torch.where(val_col, torch.isfinite(hs_2d), torch.ones_like(hs_2d, dtype=torch.bool)).all()
    )
    ht_safe = torch.where(val_col, ht_2d, torch.zeros_like(ht_2d))
    hs_safe = torch.where(val_col, hs_2d, torch.zeros_like(hs_2d))
    if student_head.param_dtype is not None:
        hs_safe = hs_safe.to(dtype=student_head.param_dtype)
        acc["all_finite"] = (
            acc["all_finite"]
            & torch.where(val_col, torch.isfinite(hs_safe), torch.ones_like(hs_safe, dtype=torch.bool)).all()
        )
    if student_terminal_gain is not None:
        g_raw = student_terminal_gain.detach().to(device=dev)
        g_dev = g_raw.to(dtype=hs_safe.dtype)
        acc["all_finite"] = acc["all_finite"] & torch.isfinite(g_raw).all() & torch.isfinite(g_dev).all()
        hs_safe = hs_safe * g_dev.unsqueeze(0)
        acc["all_finite"] = (
            acc["all_finite"]
            & torch.where(val_col, torch.isfinite(hs_safe), torch.ones_like(hs_safe, dtype=torch.bool)).all()
        )
        hs_safe = torch.where(val_col & torch.isfinite(hs_safe), hs_safe, torch.zeros_like(hs_safe))

    tgt_in_rng = (tgt_1d >= 0) & (tgt_1d < v_sz)
    acc["targets_valid"] = acc["targets_valid"] & torch.where(val_1d, tgt_in_rng, torch.ones_like(val_1d)).all()
    tgt_safe = torch.where(val_1d & tgt_in_rng, tgt_1d, torch.zeros_like(tgt_1d))

    with _no_autocast_ctx():
        for t0 in range(0, m_tot, tok_chunk_size):
            t1 = min(m_tot, t0 + tok_chunk_size)
            m_c = t1 - t0
            ht_c = ht_safe[t0:t1]
            hs_c = hs_safe[t0:t1]
            tgt_c = tgt_safe[t0:t1]
            val_c = val_1d[t0:t1]
            zeros_m = torch.zeros((m_c,), device=dev, dtype=torch.float64)

            max_t_raw = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t_raw = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            max_s_raw = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
            sum_s_raw = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            sum_t_tmp = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            sum_s_tmp = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            arg_t = torch.full((m_c,), v_sz, device=dev, dtype=torch.int64)
            arg_s = torch.full((m_c,), v_sz, device=dev, dtype=torch.int64)
            tgt_zt = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            tgt_zs = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            if has_callable:
                p1_pw1_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_pw2_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_pw1_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_pw2_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_w1_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_w2_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_l1_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_w1_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_w2_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p1_l1_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)

            # Pass 1: centered running max + sum_exp (subtract raw max BEFORE temperature scaling!)
            for ids_c, zt_raw, zs_raw in _iter_paired_logit_chunks_f64(
                teacher_head,
                student_head,
                ht_c,
                hs_c,
                vocab_chunk_size=vocab_chunk_size,
                allow_full_vocab_callable=allow_full_vocab_callable,
            ):
                acc["all_finite"] = (
                    acc["all_finite"]
                    & torch.where(val_c.unsqueeze(-1), torch.isfinite(zt_raw), torch.ones_like(zt_raw, dtype=torch.bool)).all()
                    & torch.where(val_c.unsqueeze(-1), torch.isfinite(zs_raw), torch.ones_like(zs_raw, dtype=torch.bool)).all()
                )
                zeros_c = torch.zeros_like(zt_raw)
                zt_r = torch.where(torch.isfinite(zt_raw), zt_raw, zeros_c)
                zs_r = torch.where(torch.isfinite(zs_raw), zs_raw, zeros_c)

                big_id = torch.full_like(ids_c, v_sz).unsqueeze(0)
                ids_row = ids_c.unsqueeze(0)

                cm_t = zt_r.amax(dim=-1)
                cid_t = torch.where(zt_r == cm_t.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
                bet_t = (cm_t > max_t_raw) | ((cm_t == max_t_raw) & (cid_t < arg_t))
                nm_t = torch.maximum(max_t_raw, cm_t)
                d_prev_t = max_t_raw - nm_t
                d_chunk_t = zt_r - nm_t.unsqueeze(-1)
                sc_prev_t_raw = torch.exp(d_prev_t.clamp(max=0.0))
                ec_t_raw = torch.exp(d_chunk_t.clamp(max=0.0))
                sum_t_raw = sum_t_raw * sc_prev_t_raw + ec_t_raw.sum(dim=-1, dtype=torch.float64)
                if use_temp:
                    sc_prev_t_kl = torch.exp((d_prev_t * inv_temp).clamp(max=0.0))
                    ec_t_kl = torch.exp((d_chunk_t * inv_temp).clamp(max=0.0))
                    sum_t_tmp = sum_t_tmp * sc_prev_t_kl + ec_t_kl.sum(dim=-1, dtype=torch.float64)
                else:
                    sc_prev_t_kl = sc_prev_t_raw
                    ec_t_kl = ec_t_raw
                max_t_raw = nm_t
                arg_t = torch.where(bet_t, cid_t, arg_t)

                cm_s = zs_r.amax(dim=-1)
                cid_s = torch.where(zs_r == cm_s.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
                bet_s = (cm_s > max_s_raw) | ((cm_s == max_s_raw) & (cid_s < arg_s))
                nm_s = torch.maximum(max_s_raw, cm_s)
                d_prev_s = max_s_raw - nm_s
                d_chunk_s = zs_r - nm_s.unsqueeze(-1)
                sc_prev_s_raw = torch.exp(d_prev_s.clamp(max=0.0))
                ec_s_raw = torch.exp(d_chunk_s.clamp(max=0.0))
                sum_s_raw = sum_s_raw * sc_prev_s_raw + ec_s_raw.sum(dim=-1, dtype=torch.float64)
                if use_temp:
                    sc_prev_s_kl = torch.exp((d_prev_s * inv_temp).clamp(max=0.0))
                    ec_s_kl = torch.exp((d_chunk_s * inv_temp).clamp(max=0.0))
                    sum_s_tmp = sum_s_tmp * sc_prev_s_kl + ec_s_kl.sum(dim=-1, dtype=torch.float64)
                else:
                    sc_prev_s_kl = sc_prev_s_raw
                    ec_s_kl = ec_s_raw
                max_s_raw = nm_s
                arg_s = torch.where(bet_s, cid_s, arg_s)

                if has_callable:
                    id_f = (ids_c + 1).to(dtype=torch.float64).unsqueeze(0)
                    w1 = torch.sin(id_f * 1.618033988749895)
                    w2 = torch.cos(id_f * 2.718281828459045)
                    p1_pw1_t = p1_pw1_t * sc_prev_t_kl + (ec_t_kl * w1).sum(dim=-1, dtype=torch.float64)
                    p1_pw2_t = p1_pw2_t * sc_prev_t_kl + (ec_t_kl * w2).sum(dim=-1, dtype=torch.float64)
                    p1_pw1_s = p1_pw1_s * sc_prev_s_kl + (ec_s_kl * w1).sum(dim=-1, dtype=torch.float64)
                    p1_pw2_s = p1_pw2_s * sc_prev_s_kl + (ec_s_kl * w2).sum(dim=-1, dtype=torch.float64)
                    p1_w1_t = p1_w1_t + (zt_r * w1).sum(dim=-1, dtype=torch.float64)
                    p1_w2_t = p1_w2_t + (zt_r * w2).sum(dim=-1, dtype=torch.float64)
                    p1_l1_t = p1_l1_t + zt_r.abs().sum(dim=-1, dtype=torch.float64)
                    p1_w1_s = p1_w1_s + (zs_r * w1).sum(dim=-1, dtype=torch.float64)
                    p1_w2_s = p1_w2_s + (zs_r * w2).sum(dim=-1, dtype=torch.float64)
                    p1_l1_s = p1_l1_s + zs_r.abs().sum(dim=-1, dtype=torch.float64)

                # Exact unscaled target-token logit without [m_c, V] or nonzero
                hit = ids_row == tgt_c.unsqueeze(-1)
                tgt_zt = tgt_zt + torch.where(hit, zt_r, zeros_c).sum(dim=-1, dtype=torch.float64)
                tgt_zs = tgt_zs + torch.where(hit, zs_r, zeros_c).sum(dim=-1, dtype=torch.float64)

            log_sum_t_raw = torch.log(sum_t_raw.clamp_min(1e-300))
            log_sum_s_raw = torch.log(sum_s_raw.clamp_min(1e-300))
            denom_t_kl = (sum_t_tmp if use_temp else sum_t_raw).clamp_min(1e-300)
            denom_s_kl = (sum_s_tmp if use_temp else sum_s_raw).clamp_min(1e-300)
            log_sum_t_tmp = torch.log(denom_t_kl) if use_temp else log_sum_t_raw
            log_sum_s_tmp = torch.log(denom_s_kl) if use_temp else log_sum_s_raw
            if has_callable:
                p1_epw1_t = p1_pw1_t / denom_t_kl
                p1_epw2_t = p1_pw2_t / denom_t_kl
                p1_epw1_s = p1_pw1_s / denom_s_kl
                p1_epw2_s = p1_pw2_s / denom_s_kl

            # Pass 2: centered exact KL(p_T(T) || p_S(T)), CE(p_T(T), p_S(T)), and H(p_T(T)) in FP64!
            kl_row = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            ce_row = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            ent_row = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            if has_callable:
                pt_sum_row = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                ps_sum_row = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_epw1_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_epw2_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_epw1_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_epw2_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_w1_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_w2_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_w1_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_w2_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_max_t = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
                p2_max_s = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
                p2_arg_t = torch.full((m_c,), v_sz, device=dev, dtype=torch.int64)
                p2_arg_s = torch.full((m_c,), v_sz, device=dev, dtype=torch.int64)
                p2_tgt_zt = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                p2_tgt_zs = torch.zeros((m_c,), device=dev, dtype=torch.float64)

            for ids_c, zt_raw, zs_raw in _iter_paired_logit_chunks_f64(
                teacher_head,
                student_head,
                ht_c,
                hs_c,
                vocab_chunk_size=vocab_chunk_size,
                allow_full_vocab_callable=allow_full_vocab_callable,
            ):
                zeros_c = torch.zeros_like(zt_raw)
                # B7: validate Pass-2 finiteness on active rows too!
                acc["all_finite"] = (
                    acc["all_finite"]
                    & torch.where(val_c.unsqueeze(-1), torch.isfinite(zt_raw), torch.ones_like(zt_raw, dtype=torch.bool)).all()
                    & torch.where(val_c.unsqueeze(-1), torch.isfinite(zs_raw), torch.ones_like(zs_raw, dtype=torch.bool)).all()
                )
                zt_r = torch.where(torch.isfinite(zt_raw), zt_raw, zeros_c)
                zs_r = torch.where(torch.isfinite(zs_raw), zs_raw, zeros_c)
                # B5 (R2-2): subtract raw running max FIRST, then apply temperature scaling (exact at ±1e16/±1e100)!
                diff_t = zt_r - max_t_raw.unsqueeze(-1)
                diff_s = zs_r - max_s_raw.unsqueeze(-1)
                log_pt = (diff_t * inv_temp if use_temp else diff_t) - log_sum_t_tmp.unsqueeze(-1)
                log_ps = (diff_s * inv_temp if use_temp else diff_s) - log_sum_s_tmp.unsqueeze(-1)
                # B7 (R2-1): reject materially positive Pass-2 log-probs BEFORE clamping (catches +shift drift!)
                acc["all_finite"] = (
                    acc["all_finite"]
                    & torch.where(val_c.unsqueeze(-1), log_pt <= 1e-6, torch.ones_like(log_pt, dtype=torch.bool)).all()
                    & torch.where(val_c.unsqueeze(-1), log_ps <= 1e-6, torch.ones_like(log_ps, dtype=torch.bool)).all()
                )
                pt = torch.exp(log_pt.clamp(max=0.0))
                pos_pt = pt > 0.0
                kl_row = kl_row + torch.where(pos_pt, pt * (log_pt - log_ps), zeros_c).sum(dim=-1, dtype=torch.float64)
                ce_row = ce_row + torch.where(pos_pt, -pt * log_ps, zeros_c).sum(dim=-1, dtype=torch.float64)
                ent_row = ent_row + torch.where(pos_pt, -pt * log_pt, zeros_c).sum(dim=-1, dtype=torch.float64)
                if has_callable:
                    pt_chk = torch.exp(log_pt.clamp(max=1e-6))
                    ps_chk = torch.exp(log_ps.clamp(max=1e-6))
                    pt_sum_row = pt_sum_row + pt_chk.sum(dim=-1, dtype=torch.float64)
                    ps_sum_row = ps_sum_row + ps_chk.sum(dim=-1, dtype=torch.float64)
                    id_f = (ids_c + 1).to(dtype=torch.float64).unsqueeze(0)
                    w1 = torch.sin(id_f * 1.618033988749895)
                    w2 = torch.cos(id_f * 2.718281828459045)
                    p2_epw1_t = p2_epw1_t + (pt_chk * w1).sum(dim=-1, dtype=torch.float64)
                    p2_epw2_t = p2_epw2_t + (pt_chk * w2).sum(dim=-1, dtype=torch.float64)
                    p2_epw1_s = p2_epw1_s + (ps_chk * w1).sum(dim=-1, dtype=torch.float64)
                    p2_epw2_s = p2_epw2_s + (ps_chk * w2).sum(dim=-1, dtype=torch.float64)
                    p2_w1_t = p2_w1_t + (zt_r * w1).sum(dim=-1, dtype=torch.float64)
                    p2_w2_t = p2_w2_t + (zt_r * w2).sum(dim=-1, dtype=torch.float64)
                    p2_w1_s = p2_w1_s + (zs_r * w1).sum(dim=-1, dtype=torch.float64)
                    p2_w2_s = p2_w2_s + (zs_r * w2).sum(dim=-1, dtype=torch.float64)
                    big_id = torch.full_like(ids_c, v_sz).unsqueeze(0)
                    ids_row = ids_c.unsqueeze(0)
                    cm2_t = zt_r.amax(dim=-1)
                    cid2_t = torch.where(zt_r == cm2_t.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
                    bet2_t = (cm2_t > p2_max_t) | ((cm2_t == p2_max_t) & (cid2_t < p2_arg_t))
                    p2_max_t = torch.maximum(p2_max_t, cm2_t)
                    p2_arg_t = torch.where(bet2_t, cid2_t, p2_arg_t)
                    cm2_s = zs_r.amax(dim=-1)
                    cid2_s = torch.where(zs_r == cm2_s.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
                    bet2_s = (cm2_s > p2_max_s) | ((cm2_s == p2_max_s) & (cid2_s < p2_arg_s))
                    p2_max_s = torch.maximum(p2_max_s, cm2_s)
                    p2_arg_s = torch.where(bet2_s, cid2_s, p2_arg_s)
                    hit2 = ids_row == tgt_c.unsqueeze(-1)
                    p2_tgt_zt = p2_tgt_zt + torch.where(hit2, zt_r, zeros_c).sum(dim=-1, dtype=torch.float64)
                    p2_tgt_zs = p2_tgt_zs + torch.where(hit2, zs_r, zeros_c).sum(dim=-1, dtype=torch.float64)

            if has_callable:
                # B7 (R2-1): Reject ANY stateful/stochastic/permuting callable whose Pass-2 disagrees with Pass-1!
                ones_v = torch.ones_like(val_c)
                raw_t_fin = torch.isfinite(p1_l1_t) & torch.isfinite(p1_w1_t) & torch.isfinite(p2_w1_t) & torch.isfinite(p1_w2_t) & torch.isfinite(p2_w2_t)
                raw_s_fin = torch.isfinite(p1_l1_s) & torch.isfinite(p1_w1_s) & torch.isfinite(p2_w1_s) & torch.isfinite(p1_w2_s) & torch.isfinite(p2_w2_s)
                raw_t_ok = torch.where(
                    raw_t_fin,
                    ((p2_w1_t - p1_w1_t).abs() <= 1e-6 * (1.0 + p1_l1_t))
                    & ((p2_w2_t - p1_w2_t).abs() <= 1e-6 * (1.0 + p1_l1_t)),
                    ones_v,
                )
                raw_s_ok = torch.where(
                    raw_s_fin,
                    ((p2_w1_s - p1_w1_s).abs() <= 1e-6 * (1.0 + p1_l1_s))
                    & ((p2_w2_s - p1_w2_s).abs() <= 1e-6 * (1.0 + p1_l1_s)),
                    ones_v,
                )
                p2_consistent = (
                    ((pt_sum_row - 1.0).abs() <= 1e-5)
                    & ((ps_sum_row - 1.0).abs() <= 1e-5)
                    & ((p2_epw1_t - p1_epw1_t).abs() <= 1e-6)
                    & ((p2_epw2_t - p1_epw2_t).abs() <= 1e-6)
                    & ((p2_epw1_s - p1_epw1_s).abs() <= 1e-6)
                    & ((p2_epw2_s - p1_epw2_s).abs() <= 1e-6)
                    & raw_t_ok
                    & raw_s_ok
                    & ((p2_max_t - max_t_raw).abs() <= 1e-6 * (1.0 + max_t_raw.abs()))
                    & ((p2_max_s - max_s_raw).abs() <= 1e-6 * (1.0 + max_s_raw.abs()))
                    & (p2_arg_t == arg_t)
                    & (p2_arg_s == arg_s)
                    & ((p2_tgt_zt - tgt_zt).abs() <= 1e-6 * (1.0 + tgt_zt.abs()))
                    & ((p2_tgt_zs - tgt_zs).abs() <= 1e-6 * (1.0 + tgt_zs.abs()))
                )
                acc["all_finite"] = acc["all_finite"] & torch.where(val_c, p2_consistent, ones_v).all()

            # B5: centered NLL = (max - tgt_z) + log_sum (exact even at 1e16 common offset!)
            kl_clean = torch.where(torch.isfinite(kl_row), kl_row.clamp_min(0.0), kl_row)
            nll_t_row = (max_t_raw - tgt_zt) + log_sum_t_raw
            nll_s_row = (max_s_raw - tgt_zs) + log_sum_s_raw
            acc["all_finite"] = (
                acc["all_finite"]
                & torch.where(val_c, torch.isfinite(nll_t_row), torch.ones_like(val_c)).all()
                & torch.where(val_c, torch.isfinite(nll_s_row), torch.ones_like(val_c)).all()
                & torch.where(val_c, torch.isfinite(kl_clean), torch.ones_like(val_c)).all()
                & torch.where(val_c, torch.isfinite(ce_row), torch.ones_like(val_c)).all()
                & torch.where(val_c, torch.isfinite(ent_row), torch.ones_like(val_c)).all()
            )

            acc["n_valid"] = acc["n_valid"] + val_c.to(dtype=torch.float64).sum(dtype=torch.float64)
            acc["teacher_nll_sum"] = acc["teacher_nll_sum"] + torch.where(val_c, nll_t_row, zeros_m).sum(dtype=torch.float64)
            acc["student_nll_sum"] = acc["student_nll_sum"] + torch.where(val_c, nll_s_row, zeros_m).sum(dtype=torch.float64)
            acc["kl_sum"] = acc["kl_sum"] + torch.where(val_c, kl_clean, zeros_m).sum(dtype=torch.float64)
            acc["ce_sum"] = acc["ce_sum"] + torch.where(val_c, ce_row, zeros_m).sum(dtype=torch.float64)
            acc["ent_sum"] = acc["ent_sum"] + torch.where(val_c, ent_row, zeros_m).sum(dtype=torch.float64)
            acc["top1_agree_sum"] = acc["top1_agree_sum"] + torch.where(
                val_c, (arg_t == arg_s).to(dtype=torch.float64), zeros_m
            ).sum(dtype=torch.float64)
            acc["teacher_acc_sum"] = acc["teacher_acc_sum"] + torch.where(
                val_c, (arg_t == tgt_c).to(dtype=torch.float64), zeros_m
            ).sum(dtype=torch.float64)
            acc["student_acc_sum"] = acc["student_acc_sum"] + torch.where(
                val_c, (arg_s == tgt_c).to(dtype=torch.float64), zeros_m
            ).sum(dtype=torch.float64)


def _new_kl_ppl_accumulators(device: torch.device) -> Dict[str, torch.Tensor]:
    z = lambda: torch.zeros((), device=device, dtype=torch.float64)
    return {
        "n_valid": z(),
        "teacher_nll_sum": z(),
        "student_nll_sum": z(),
        "kl_sum": z(),
        "ce_sum": z(),
        "ent_sum": z(),
        "top1_agree_sum": z(),
        "teacher_acc_sum": z(),
        "student_acc_sum": z(),
        "all_finite": torch.full((), True, device=device, dtype=torch.bool),
        "targets_valid": torch.full((), True, device=device, dtype=torch.bool),
        "mask_valid": torch.full((), True, device=device, dtype=torch.bool),
    }


def _pack_kl_ppl_acc_row(acc: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack(
        [
            acc["n_valid"],
            acc["teacher_nll_sum"],
            acc["student_nll_sum"],
            acc["kl_sum"],
            acc["ce_sum"],
            acc["ent_sum"],
            acc["top1_agree_sum"],
            acc["teacher_acc_sum"],
            acc["student_acc_sum"],
            acc["all_finite"].to(dtype=torch.float64),
            acc["targets_valid"].to(dtype=torch.float64),
            acc["mask_valid"].to(dtype=torch.float64),
        ]
    )


def _finalize_kl_ppl_metrics_from_vals(
    vals: Sequence[float],
    *,
    domain_name: str,
    n_batches: int,
    path_label: str,
    teacher_head_kind: str,
    student_head_kind: str,
) -> Dict[str, Any]:
    """Decode one host row of accumulated KL/PPL scalars into a strict RFC-8259 dict."""
    if vals[9] <= 0.5:
        raise ValueError(f"Non-finite or inconsistent weights, hidden states, or logits in domain {domain_name!r}")
    if vals[10] <= 0.5:
        raise ValueError(f"Out-of-range target_ids detected in domain {domain_name!r}")
    if vals[11] <= 0.5:
        raise ValueError(f"Invalid (negative or non-finite) mask values in domain {domain_name!r}")
    if not all(math.isfinite(float(x)) for x in vals[:9]):
        raise ValueError(f"Overflowed or non-finite aggregated metric reduction in domain {domain_name!r}")
    n_valid = int(round(vals[0]))
    if n_valid <= 0:
        raise ValueError(f"Domain {domain_name!r} contained 0 valid tokens")

    denom_n = float(n_valid)
    t_nll = float(vals[1]) / denom_n
    s_nll = float(vals[2]) / denom_n
    kl = max(0.0, float(vals[3]) / denom_n)
    ce = float(vals[4]) / denom_n
    ent = float(vals[5]) / denom_n
    agree = float(vals[6]) / denom_n
    t_acc = float(vals[7]) / denom_n
    s_acc = float(vals[8]) / denom_n
    delta_nll = s_nll - t_nll
    if not all(math.isfinite(v) for v in (t_nll, s_nll, delta_nll, kl, ce, ent, agree, t_acc, s_acc)):
        raise ValueError(f"Non-finite finalized metrics in domain {domain_name!r}")

    t_ppl, t_ov = safe_exp_ppl(t_nll)
    s_ppl, s_ov = safe_exp_ppl(s_nll)
    rel_ppl_pct = safe_rel_ppl_delta_pct(s_nll, t_nll, s_ppl, t_ppl)
    passes_5pct = bool((rel_ppl_pct is not None) and (rel_ppl_pct < 5.0))

    return {
        "domain": domain_name,
        "path_label": path_label,
        "teacher_head_type": teacher_head_kind,
        "student_head_type": student_head_kind,
        "n_tokens": n_valid,
        "n_batches": int(n_batches),
        "teacher_nll": t_nll,
        "student_nll": s_nll,
        "delta_nll": delta_nll,
        "teacher_ppl": t_ppl,
        "student_ppl": s_ppl,
        "teacher_ppl_overflow": bool(t_ov),
        "student_ppl_overflow": bool(s_ov),
        "rel_ppl_delta_pct": rel_ppl_pct,
        "passes_5pct_ppl_gate": passes_5pct,
        "kl_t_to_s": kl,
        "ce_t_to_s": ce,
        "teacher_entropy": ent,
        "top1_agreement": agree,
        "teacher_top1_acc": t_acc,
        "student_top1_acc": s_acc,
        "top1_acc_delta": s_acc - t_acc,
    }


# =============================================================================
# 3. Multi-Domain Streamed Teacher-KL & Perplexity Suite
# =============================================================================


@dataclass(frozen=True)
class EvalBatchV73:
    """One evaluation batch for multi-domain streamed KL & PPL evaluation.

    Mask semantics:
      - ``attention_mask`` (optional padding / sequence-validity mask, ``[B, T]``): forwarded to
        ``hidden_fn(..., attention_mask=...)`` and under ``shift_labels=True`` requires BOTH
        predictor ``t`` and target ``t+1`` to be valid (``attn[..., :-1] & attn[..., 1:]``).
      - ``mask`` (optional target-only loss mask, ``[B, T]`` or ``[B, T-1]``): selects which target
        positions contribute to loss/KL/NLL/top-1 (under ``shift_labels=True``, applies to target
        position ``t+1``).
      - ``doc_ids`` (optional packed-document IDs, ``[B, T]``): forwarded to ``hidden_fn`` (which
        MUST accept ``doc_ids`` when supplied with ``input_ids``) and excludes cross-document pairs
        (``doc[..., :-1] == doc[..., 1:]``).
    """

    input_ids: Optional[torch.Tensor] = None
    target_ids: Optional[torch.Tensor] = None
    doc_ids: Optional[torch.Tensor] = None
    mask: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    h_teacher: Optional[torch.Tensor] = None
    h_student: Optional[torch.Tensor] = None


def _coerce_eval_batch(raw: Any) -> EvalBatchV73:
    if isinstance(raw, EvalBatchV73):
        return raw
    if isinstance(raw, Mapping):
        return EvalBatchV73(
            input_ids=raw.get("input_ids"),
            target_ids=raw.get("target_ids"),
            doc_ids=raw.get("doc_ids"),
            mask=raw.get("mask"),
            attention_mask=raw.get("attention_mask"),
            h_teacher=raw.get("h_teacher"),
            h_student=raw.get("h_student"),
        )
    if isinstance(raw, tuple) and 2 <= len(raw) <= 5:
        inp = raw[0]
        tgt = raw[1]
        msk = raw[2] if len(raw) >= 3 else None
        doc = raw[3] if len(raw) >= 4 else None
        attn = raw[4] if len(raw) >= 5 else None
        return EvalBatchV73(input_ids=inp, target_ids=tgt, mask=msk, doc_ids=doc, attention_mask=attn)
    raise TypeError(f"Unsupported batch specification: {type(raw).__name__}")


def _inspect_hidden_fn_kwargs(hidden_fn: Callable[..., torch.Tensor]) -> Tuple[bool, bool]:
    """Inspect whether ``hidden_fn`` accepts ``doc_ids`` and/or ``attention_mask`` kwargs.

    For ``nn.Module`` instances, inspects ``hidden_fn.forward`` rather than ``nn.Module.__call__``
    (whose wrapper signature is ``(*args, **kwargs)``).
    """
    sig_target = hidden_fn.forward if isinstance(hidden_fn, nn.Module) else hidden_fn
    try:
        sig = inspect.signature(sig_target)
    except (TypeError, ValueError):
        return False, False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return True, True
    kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    acc_doc = "doc_ids" in sig.parameters and sig.parameters["doc_ids"].kind in kw_kinds
    acc_attn = "attention_mask" in sig.parameters and sig.parameters["attention_mask"].kind in kw_kinds
    return acc_doc, acc_attn


def _call_hidden_fn(
    hidden_fn: Callable[..., torch.Tensor],
    input_ids: torch.Tensor,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    require_doc_ids: bool = False,
    require_attention_mask: bool = False,
) -> torch.Tensor:
    """Invoke ``hidden_fn`` with explicit signature inspection (NEVER swallows internal TypeErrors)."""
    acc_doc, acc_attn = _inspect_hidden_fn_kwargs(hidden_fn)
    kwargs: Dict[str, Any] = {}
    if doc_ids is not None:
        if acc_doc:
            kwargs["doc_ids"] = doc_ids
        elif require_doc_ids:
            raise TypeError(
                "Batch supplied doc_ids for packed-document isolation, but hidden_fn does not accept a "
                "'doc_ids' keyword argument"
            )
    if attention_mask is not None:
        if acc_attn:
            kwargs["attention_mask"] = attention_mask
        elif require_attention_mask:
            raise TypeError(
                "Batch supplied attention_mask/padding, but hidden_fn does not accept an "
                "'attention_mask' keyword argument"
            )
    return hidden_fn(input_ids, **kwargs)


@torch.no_grad()
def evaluate_multidomain_kl_ppl_v73(
    domain_batches: Mapping[str, Iterable[Any]],
    *,
    teacher_head: Any,
    student_head: Any,
    teacher_hidden_fn: Optional[Callable[..., torch.Tensor]] = None,
    student_hidden_fn: Optional[Callable[..., torch.Tensor]] = None,
    teacher_bias: Optional[torch.Tensor] = None,
    student_bias: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
    d_model_teacher: Optional[int] = None,
    d_model_student: Optional[int] = None,
    student_terminal_gain: Optional[torch.Tensor] = None,
    shift_labels: bool = False,
    ignore_index: int = -100,
    temperature: float = 1.0,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    allow_full_vocab_callable: bool = False,
    path_label: str = "fast",
    device: Optional[Union[torch.device, str]] = None,
) -> Dict[str, Any]:
    """Stream Original Teacher vs Student KL, NLL, PPL & Top-1 across multiple held-out domains.

    Supports arbitrary ``>= 1M`` total streamed tokens with bounded GPU memory (0 ``[M, V]`` logit
    materialization when ``vocab_chunk_size < V`` on all chunk-safe heads), 0 inner-loop syncs
    (1 single terminal batched readout across all domains), exact doc-boundary and padding isolation,
    and seamless support for ``nn.Linear``, 2D ``Tensor``, indexed callables, and ``TiedHeadTailVocabV73``.

    Edge-case contract vs ``vocab_compression_v73.chunked_vocab_kl_and_nll``:
      - ``ignore_index`` excludes a token position from ALL metrics here (NLL, KL, CE, entropy,
        and top-1), whereas ``chunked_vocab_kl_and_nll`` excludes ``ignore_index`` only from NLL
        unless also masked via ``mask`` (the two agree to ``< 1e-12`` on ordinary finite logit
        scales whenever ``mask`` excludes ignored positions; on extreme common logit offsets such
        as ``±1e16``, this suite remains strictly shift-invariant via centered subtraction before
        temperature scaling).
      - Inactive/masked rows are sanitized before matmul (``0 * NaN`` isolation), log-softmax is
        strictly centered (immune to large common offsets at any temperature), ``safe_exp_ppl``
        flags overflow as ``(None, True)`` rather than clamping at ``exp(700)``, and
        ``rel_ppl_delta_pct`` always uses overflow-resistant ``100 * expm1(student_nll - teacher_nll)``.
    """
    if not isinstance(domain_batches, Mapping) or len(domain_batches) == 0:
        raise ValueError("domain_batches must be a non-empty mapping of domain_name -> iterable of batches")
    shift = _validate_bool(shift_labels, "shift_labels")
    ign_idx = _validate_int(ignore_index, "ignore_index")
    temp = _validate_float(temperature, "temperature", min_val=0.0, strict_min=True)
    if not math.isfinite(1.0 / temp) or (1.0 / temp) <= 0.0:
        raise ValueError(f"temperature={temp!r} is too small (1.0 / temperature overflows FP64)")
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    allow_full_cb = _validate_bool(allow_full_vocab_callable, "allow_full_vocab_callable")
    p_lbl = _validate_nonempty_str(path_label, "path_label")

    t_wrap = _HeadWrapperV73(teacher_head, bias=teacher_bias, vocab_size=vocab_size, d_model=d_model_teacher)
    s_wrap = _HeadWrapperV73(student_head, bias=student_bias, vocab_size=vocab_size, d_model=d_model_student)
    if t_wrap.vocab_size != s_wrap.vocab_size:
        raise ValueError(f"Teacher vocab_size={t_wrap.vocab_size} != student vocab_size={s_wrap.vocab_size}")
    used_full_cb = _validate_head_chunking_contract(
        t_wrap, s_wrap, vocab_chunk_size=v_chunk, allow_full_vocab_callable=allow_full_cb
    )
    _validate_terminal_gain(student_terminal_gain, s_wrap.d_model)
    dev = _resolve_eval_device(t_wrap, s_wrap, device)
    gain_dev = None if student_terminal_gain is None else student_terminal_gain.detach().to(device=dev)

    head_fin = t_wrap.finiteness_check(dev) & s_wrap.finiteness_check(dev)
    dom_order: List[Tuple[str, int, Dict[str, torch.Tensor]]] = []
    agg_acc = _new_kl_ppl_accumulators(dev)
    agg_acc["all_finite"] = agg_acc["all_finite"] & head_fin
    total_batches = 0

    for raw_dom, batch_iter in domain_batches.items():
        dom_name = _validate_nonempty_str(raw_dom, "domain name")
        dom_acc = _new_kl_ppl_accumulators(dev)
        dom_acc["all_finite"] = dom_acc["all_finite"] & head_fin
        n_b = 0
        for raw_b in batch_iter:
            b = _coerce_eval_batch(raw_b)
            n_b += 1
            if (b.h_teacher is None) != (b.h_student is None):
                raise ValueError(
                    f"Domain {dom_name!r} batch must supply BOTH h_teacher and h_student or neither"
                )
            if b.mask is not None:
                msk, m_ok = _validate_mask_tensor(b.mask, dev)
                dom_acc["mask_valid"] = dom_acc["mask_valid"] & m_ok
            else:
                msk = None
            if b.attention_mask is not None:
                attn_m, a_ok = _validate_mask_tensor(b.attention_mask, dev)
                dom_acc["mask_valid"] = dom_acc["mask_valid"] & a_ok
            else:
                attn_m = None

            if b.h_teacher is not None and b.h_student is not None:
                ht = b.h_teacher.detach().to(device=dev)
                hs = b.h_student.detach().to(device=dev)
                if b.target_ids is None:
                    raise ValueError(f"Domain {dom_name!r} pre-extracted hidden batch requires target_ids")
                _validate_int_tensor(b.target_ids, "target_ids")
                tgt = b.target_ids.detach().to(device=dev, dtype=torch.int64)
                if b.doc_ids is not None:
                    _validate_int_tensor(b.doc_ids, "doc_ids")
                doc = None if b.doc_ids is None else b.doc_ids.detach().to(device=dev, dtype=torch.int64)
            elif b.input_ids is not None:
                if teacher_hidden_fn is None or student_hidden_fn is None:
                    raise ValueError(
                        f"Domain {dom_name!r} provided input_ids without teacher_hidden_fn / student_hidden_fn"
                    )
                _validate_int_tensor(b.input_ids, "input_ids")
                inp = b.input_ids.detach().to(device=dev, dtype=torch.int64)
                if b.doc_ids is not None:
                    _validate_int_tensor(b.doc_ids, "doc_ids")
                doc = None if b.doc_ids is None else b.doc_ids.detach().to(device=dev, dtype=torch.int64)
                ht = (
                    _call_hidden_fn(
                        teacher_hidden_fn,
                        inp,
                        doc_ids=doc,
                        attention_mask=attn_m,
                        require_doc_ids=(doc is not None),
                        require_attention_mask=(attn_m is not None),
                    )
                    .detach()
                    .to(device=dev)
                )
                hs = (
                    _call_hidden_fn(
                        student_hidden_fn,
                        inp,
                        doc_ids=doc,
                        attention_mask=attn_m,
                        require_doc_ids=(doc is not None),
                        require_attention_mask=(attn_m is not None),
                    )
                    .detach()
                    .to(device=dev)
                )
                if b.target_ids is not None:
                    _validate_int_tensor(b.target_ids, "target_ids")
                    tgt = b.target_ids.detach().to(device=dev, dtype=torch.int64)
                elif shift:
                    tgt = inp
                else:
                    raise ValueError(
                        f"Domain {dom_name!r} batch requires target_ids when shift_labels=False"
                    )
            else:
                raise ValueError(
                    f"Domain {dom_name!r} batch must supply either (h_teacher, h_student, target_ids) or input_ids"
                )

            if shift:
                if ht.ndim < 3 or hs.ndim < 3 or tgt.ndim < 2:
                    raise ValueError("shift_labels=True requires [B, T, d] hiddens and [B, T] target_ids")
                seq_len = int(tgt.shape[-1])
                if seq_len < 2:
                    continue
                ht_use = ht[..., :-1, :]
                hs_use = hs[..., :-1, :]
                tgt_use = tgt[..., 1:]
                val_use = tgt_use != ign_idx
                if doc is not None:
                    if tuple(doc.shape) != tuple(tgt.shape):
                        raise ValueError(f"doc_ids shape {tuple(doc.shape)} != target_ids shape {tuple(tgt.shape)}")
                    val_use = val_use & (doc[..., :-1] == doc[..., 1:])
                if attn_m is not None:
                    if tuple(attn_m.shape) != tuple(tgt.shape):
                        raise ValueError(
                            f"attention_mask shape {tuple(attn_m.shape)} != target_ids shape {tuple(tgt.shape)}"
                        )
                    # Padding / attention_mask requires BOTH predictor t and target t+1 to be valid!
                    val_use = val_use & attn_m[..., :-1] & attn_m[..., 1:]
                if msk is not None:
                    if tuple(msk.shape) == tuple(tgt.shape):
                        val_use = val_use & msk[..., 1:]
                    elif tuple(msk.shape) == tuple(tgt_use.shape):
                        val_use = val_use & msk
                    else:
                        raise ValueError(f"mask shape {tuple(msk.shape)} incompatible with target_ids {tuple(tgt.shape)}")
            else:
                ht_use = ht
                hs_use = hs
                tgt_use = tgt
                val_use = tgt_use != ign_idx
                if attn_m is not None:
                    if tuple(attn_m.shape) != tuple(tgt_use.shape):
                        raise ValueError(
                            f"attention_mask shape {tuple(attn_m.shape)} != target_ids shape {tuple(tgt_use.shape)}"
                        )
                    val_use = val_use & attn_m
                if msk is not None:
                    if tuple(msk.shape) != tuple(tgt_use.shape):
                        raise ValueError(f"mask shape {tuple(msk.shape)} != target_ids shape {tuple(tgt_use.shape)}")
                    val_use = val_use & msk

            _score_paired_hiddens_into_accumulators_f64(
                ht_use,
                hs_use,
                tgt_use,
                val_use,
                t_wrap,
                s_wrap,
                temperature=temp,
                student_terminal_gain=gain_dev,
                vocab_chunk_size=v_chunk,
                tok_chunk_size=t_chunk,
                acc=dom_acc,
                allow_full_vocab_callable=allow_full_cb,
            )

        if n_b == 0:
            raise ValueError(f"Domain {dom_name!r} yielded 0 batches")
        dom_order.append((dom_name, n_b, dom_acc))
        total_batches += n_b
        for k in (
            "n_valid",
            "teacher_nll_sum",
            "student_nll_sum",
            "kl_sum",
            "ce_sum",
            "ent_sum",
            "top1_agree_sum",
            "teacher_acc_sum",
            "student_acc_sum",
        ):
            agg_acc[k] = agg_acc[k] + dom_acc[k]
        agg_acc["all_finite"] = agg_acc["all_finite"] & dom_acc["all_finite"]
        agg_acc["targets_valid"] = agg_acc["targets_valid"] & dom_acc["targets_valid"]
        agg_acc["mask_valid"] = agg_acc["mask_valid"] & dom_acc["mask_valid"]

    # ONE single batched host readout across ALL domains + aggregate (0 inner-loop/per-domain syncs!)
    packed_rows = [_pack_kl_ppl_acc_row(d_acc) for _, _, d_acc in dom_order]
    packed_rows.append(_pack_kl_ppl_acc_row(agg_acc))
    host_rows: List[List[float]] = torch.stack(packed_rows, dim=0).tolist()

    per_domain: Dict[str, Dict[str, Any]] = {}
    for (dom_name, n_b, _), vals in zip(dom_order, host_rows[:-1]):
        per_domain[dom_name] = _finalize_kl_ppl_metrics_from_vals(
            vals,
            domain_name=dom_name,
            n_batches=n_b,
            path_label=p_lbl,
            teacher_head_kind=t_wrap.kind,
            student_head_kind=s_wrap.kind,
        )
    aggregate = _finalize_kl_ppl_metrics_from_vals(
        host_rows[-1],
        domain_name="aggregate",
        n_batches=total_batches,
        path_label=p_lbl,
        teacher_head_kind=t_wrap.kind,
        student_head_kind=s_wrap.kind,
    )

    def _req_macro_mean(key_m: str) -> float:
        m_val = _safe_scaled_mean([d[key_m] for d in per_domain.values()])
        if m_val is None or not math.isfinite(m_val):
            raise ValueError(f"Overflowed or non-finite macro average for {key_m!r}")
        return m_val

    macro_t_nll = _req_macro_mean("teacher_nll")
    macro_s_nll = _req_macro_mean("student_nll")
    macro_kl = _req_macro_mean("kl_t_to_s")
    macro_ce = _req_macro_mean("ce_t_to_s")
    macro_ent = _req_macro_mean("teacher_entropy")
    macro_agree = _req_macro_mean("top1_agreement")
    macro_t_acc = _req_macro_mean("teacher_top1_acc")
    macro_s_acc = _req_macro_mean("student_top1_acc")
    macro_t_ppl, macro_t_ov = safe_exp_ppl(macro_t_nll)
    macro_s_ppl, macro_s_ov = safe_exp_ppl(macro_s_nll)
    rel_vals = [d["rel_ppl_delta_pct"] for d in per_domain.values() if d["rel_ppl_delta_pct"] is not None]
    macro_rel_ppl = _safe_scaled_mean(rel_vals) if len(rel_vals) == len(per_domain) else None
    t_ppls = [d["teacher_ppl"] for d in per_domain.values() if d["teacher_ppl"] is not None]
    s_ppls = [d["student_ppl"] for d in per_domain.values() if d["student_ppl"] is not None]
    mean_dom_t_ppl = _safe_scaled_mean(t_ppls) if len(t_ppls) == len(per_domain) else None
    mean_dom_s_ppl = _safe_scaled_mean(s_ppls) if len(s_ppls) == len(per_domain) else None

    domains_present = sorted(per_domain.keys())
    missing_canon = [d for d in CANONICAL_EVAL_DOMAINS_V73 if d not in per_domain]
    result = {
        "path_label": p_lbl,
        "projection_precision_contract": "native_head_matmul_centered_fp64_softmax",
        "used_full_vocab_callable_fallback": bool(used_full_cb),
        "vocab_size": t_wrap.vocab_size,
        "temperature": temp,
        "domains_present": domains_present,
        "missing_canonical_domains": missing_canon,
        "total_tokens": int(aggregate["n_tokens"]),
        "meets_1m_token_milestone": bool(int(aggregate["n_tokens"]) >= 1_000_000),
        "all_domains_pass_5pct_ppl_gate": bool(all(d["passes_5pct_ppl_gate"] for d in per_domain.values())),
        "per_domain": per_domain,
        "aggregate": aggregate,
        "macro_average": {
            "n_domains": len(per_domain),
            "teacher_nll": macro_t_nll,
            "student_nll": macro_s_nll,
            "delta_nll": macro_s_nll - macro_t_nll,
            "teacher_ppl": macro_t_ppl,
            "student_ppl": macro_s_ppl,
            "teacher_ppl_overflow": bool(macro_t_ov),
            "student_ppl_overflow": bool(macro_s_ov),
            "mean_domain_teacher_ppl": mean_dom_t_ppl,
            "mean_domain_student_ppl": mean_dom_s_ppl,
            "rel_ppl_delta_pct": macro_rel_ppl,
            "kl_t_to_s": macro_kl,
            "ce_t_to_s": macro_ce,
            "teacher_entropy": macro_ent,
            "top1_agreement": macro_agree,
            "teacher_top1_acc": macro_t_acc,
            "student_top1_acc": macro_s_acc,
            "top1_acc_delta": macro_s_acc - macro_t_acc,
        },
    }
    assert_strict_rfc8259_json(result)
    return result


# =============================================================================
# 4. Long-Context NIAH & Multi-Needle Retrieval Harness (Review §7)
# =============================================================================


@dataclass(frozen=True)
class NIAHProbeV73:
    """Single deterministic needle-in-a-haystack / multi-needle KV retrieval probe."""

    probe_id: str
    context_length: int
    depth: float
    trial_index: int
    n_needles: int
    query_needle_index: int
    needle_token_positions: Tuple[int, ...]
    prompt_ids: Tuple[int, ...]
    answer_ids: Tuple[int, ...]
    query_key: str
    expected_value: str


_NIAH_FILLER_SENTENCES: Tuple[str, ...] = (
    "The archival ledger records routine atmospheric measurements across coastal stations without anomaly.",
    "Periodic calibration tables confirm steady thermal conductivity inside the subterranean observatory.",
    "Maritime schedules list standard cargo departures along northern shipping lanes throughout autumn.",
    "Botanical field journals catalog alpine moss distributions near granite ridges and glacial streams.",
    "Municipal engineering reports summarize bridge inspection cycles and limestone masonry maintenance.",
    "Astronomical transit logs document clear horizon visibility during late winter evenings.",
)


def _deterministic_rng(seed: int, salt: str) -> int:
    digest = hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _format_depth_key(depth: float) -> str:
    d = float(depth)
    cand = f"{d:.2f}"
    if float(cand) == d:
        return cand
    return repr(d)


def _format_depth_tag(depth: float) -> str:
    d = float(depth)
    cand = f"{d:.2f}"
    if float(cand) == d:
        return f"{int(round(d * 100.0)):02d}"
    return repr(d).replace(".", "p")


def _extract_validated_token_ids(raw: Any, text: str, *, vocab_size: Optional[int] = None) -> List[int]:
    ids = raw.ids if hasattr(raw, "ids") else raw
    if not isinstance(ids, (list, tuple)) or len(ids) == 0:
        raise ValueError(f"Tokenizer returned empty encoding for {text!r}")
    out: List[int] = []
    for x in ids:
        xi = _validate_int(int(x) if not isinstance(x, bool) else x, "token_id", min_val=0)
        if vocab_size is not None and xi >= vocab_size:
            raise ValueError(f"Tokenizer returned token_id={xi} >= vocab_size={vocab_size}")
        out.append(xi)
    return out


def _encode_text_strict(tokenizer: Any, text: str, *, vocab_size: Optional[int] = None) -> List[int]:
    try:
        raw = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        raw = tokenizer.encode(text)
    return _extract_validated_token_ids(raw, text, vocab_size=vocab_size)


def _validate_offsets_list(raw_offsets: Any, n_toks: int) -> Optional[List[Tuple[int, int]]]:
    if not isinstance(raw_offsets, (list, tuple)) or len(raw_offsets) != n_toks:
        return None
    out: List[Tuple[int, int]] = []
    for pair in raw_offsets:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return None
        s, e = pair[0], pair[1]
        if isinstance(s, bool) or isinstance(e, bool) or not isinstance(s, int) or not isinstance(e, int):
            return None
        if s < 0 or e < s:
            return None
        out.append((int(s), int(e)))
    return out


def _encode_with_offsets(
    tokenizer: Any,
    text: str,
    *,
    vocab_size: Optional[int] = None,
) -> Tuple[List[int], Optional[List[Tuple[int, int]]]]:
    """Encode ``text`` and return ``(token_ids, optional_char_offsets)``.

    Supports Hugging Face ``tokenizers.Encoding`` (``.ids`` + ``.offsets``), Hugging Face
    ``PreTrainedTokenizerFast.__call__(..., return_offsets_mapping=True)``, and plain
    ``encode(text) -> list[int]`` tokenizers (returning ``offsets=None``).
    """
    try:
        raw = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        raw = tokenizer.encode(text)
    out_ids = _extract_validated_token_ids(raw, text, vocab_size=vocab_size)
    if hasattr(raw, "offsets"):
        offs = _validate_offsets_list(getattr(raw, "offsets"), len(out_ids))
        if offs is not None:
            return out_ids, offs
    if callable(tokenizer):
        try:
            call_res = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        except (TypeError, ValueError, NotImplementedError, KeyError):
            call_res = None
        if isinstance(call_res, Mapping) and "input_ids" in call_res and "offset_mapping" in call_res:
            try:
                call_ids = _extract_validated_token_ids(call_res["input_ids"], text, vocab_size=vocab_size)
            except (TypeError, ValueError):
                call_ids = []
            if call_ids == out_ids:
                offs = _validate_offsets_list(call_res["offset_mapping"], len(out_ids))
                if offs is not None:
                    return out_ids, offs
    return out_ids, None


def _split_joint_encoding(
    tokenizer: Any,
    prefix_text: str,
    cont_text: str,
    *,
    vocab_size: Optional[int] = None,
) -> Tuple[List[int], List[int]]:
    """Tokenize ``prefix_text + cont_text`` jointly and split at an exact verified prefix boundary.

    Handles trailing-whitespace BPE merges (e.g. ``"A " + "1"`` -> ``encode("A 1")``) by shifting
    trailing horizontal whitespace onto the continuation when direct prefix alignment fails, and
    fails closed on any genuinely ambiguous straddling token.
    """
    full_ids = _encode_text_strict(tokenizer, prefix_text + cont_text, vocab_size=vocab_size)
    pref_ids = _encode_text_strict(tokenizer, prefix_text, vocab_size=vocab_size)
    if len(full_ids) > len(pref_ids) and full_ids[: len(pref_ids)] == pref_ids:
        return pref_ids, full_ids[len(pref_ids) :]

    # Standard BPE trailing-whitespace shift (e.g. "A " + "1" -> "A" + " 1")
    stripped = prefix_text.rstrip(" \t")
    if stripped and len(stripped) < len(prefix_text):
        pref_s = _encode_text_strict(tokenizer, stripped, vocab_size=vocab_size)
        if len(full_ids) > len(pref_s) and full_ids[: len(pref_s)] == pref_s:
            return pref_s, full_ids[len(pref_s) :]

    raise ValueError(
        "Tokenizer merged tokens across the prefix/continuation boundary in a way that cannot be "
        f"cleanly split into prefix + continuation tokens (prefix_tail={prefix_text[-16:]!r}, "
        f"cont_head={cont_text[:16]!r})"
    )


def generate_niah_probes_v73(
    *,
    context_lengths: Sequence[int] = DEFAULT_NIAH_CONTEXT_LENGTHS_V73,
    depths: Sequence[float] = DEFAULT_NIAH_DEPTHS_V73,
    n_trials_per_cell: int = 1,
    n_needles: int = 1,
    seed: int = 42,
    tokenizer: Optional[Any] = None,
    vocab_size: Optional[int] = None,
    answer_length: int = 4,
    key_length: int = 2,
    needle_marker_id: int = 3,
    query_marker_id: int = 4,
    filler_id_range: Optional[Tuple[int, int]] = None,
) -> List[NIAHProbeV73]:
    """Generate deterministic, seed-controlled NIAH / multi-needle probes.

    Depths must lie strictly inside ``(0.0, 1.0)`` and specify the fractional placement of the
    queried needle within the filler haystack. Supports BOTH:
      - Tokenizer-backed text mode (``tokenizer is not None``): builds realistic prose haystacks
        using joint tokenization and verified prefix alignment so ``prompt_ids + answer_ids`` matches
        ``tokenizer.encode(full_text)`` bit-for-bit with exact length ``context_length``.
      - Zero-dependency token-ID mode (``tokenizer is None``): requires ``vocab_size >= 16``,
        strictly reserves ``{needle_marker_id, query_marker_id}`` from all filler/key/value IDs,
        and guarantees every token lies in ``[0, vocab_size)``.
    """
    if len(context_lengths) == 0 or len(depths) == 0:
        raise ValueError("context_lengths and depths must be non-empty")
    ctx_lens = [_validate_int(c, "context_length", min_val=32) for c in context_lengths]
    dep_vals = [_validate_float(d, "depth", min_val=0.0, max_val=1.0, strict_min=True, strict_max=True) for d in depths]
    if len(set(ctx_lens)) != len(ctx_lens):
        raise ValueError(f"context_lengths contains duplicates: {ctx_lens}")
    dep_keys = [_format_depth_key(d) for d in dep_vals]
    if len(set(dep_keys)) != len(dep_keys):
        raise ValueError(f"depths contains duplicate or colliding entries: {dep_vals}")
    n_tr = _validate_int(n_trials_per_cell, "n_trials_per_cell", min_val=1)
    n_nd = _validate_int(n_needles, "n_needles", min_val=1)
    base_seed = _validate_int(seed, "seed")
    ans_len = _validate_int(answer_length, "answer_length", min_val=1)
    k_len = _validate_int(key_length, "key_length", min_val=1)

    probes: List[NIAHProbeV73] = []
    if tokenizer is None:
        v_sz = _validate_int(vocab_size, "vocab_size", min_val=16)
        n_mk = _validate_int(needle_marker_id, "needle_marker_id", min_val=0, max_val=v_sz - 1)
        q_mk = _validate_int(query_marker_id, "query_marker_id", min_val=0, max_val=v_sz - 1)
        if n_mk == q_mk:
            raise ValueError("needle_marker_id and query_marker_id must differ")
        reserved = {n_mk, q_mk}
        if filler_id_range is None:
            avail = [i for i in range(v_sz) if i not in reserved]
            if len(avail) < 4:
                raise ValueError("Insufficient non-marker vocabulary IDs for synthetic NIAH probes")
            mid = max(2, len(avail) // 2)
            filler_ids = avail[:mid]
            kv_ids = avail[mid:]
        else:
            if not isinstance(filler_id_range, (tuple, list)) or len(filler_id_range) != 2:
                raise ValueError("filler_id_range must be a 2-tuple (lo, hi)")
            f_lo = _validate_int(filler_id_range[0], "filler_id_range[0]", min_val=0, max_val=v_sz - 2)
            f_hi = _validate_int(filler_id_range[1], "filler_id_range[1]", min_val=f_lo + 1, max_val=v_sz)
            if (f_lo <= n_mk < f_hi) or (f_lo <= q_mk < f_hi):
                raise ValueError(
                    f"filler_id_range=({f_lo}, {f_hi}) must not contain reserved markers "
                    f"needle_marker_id={n_mk} or query_marker_id={q_mk}"
                )
            filler_ids = list(range(f_lo, f_hi))
            kv_ids = [i for i in range(v_sz) if (i not in reserved) and not (f_lo <= i < f_hi)]
        if len(filler_ids) < 2 or len(kv_ids) < 2:
            raise ValueError(
                f"Insufficient disjoint non-marker vocabulary span for synthetic NIAH probes "
                f"(len(filler_ids)={len(filler_ids)}, len(kv_ids)={len(kv_ids)})"
            )

        filler_lut = torch.tensor(filler_ids, dtype=torch.int64)
        kv_lut = torch.tensor(kv_ids, dtype=torch.int64)
        n_filler_pool = len(filler_ids)
        n_kv_pool = len(kv_ids)

        for ctx_len in ctx_lens:
            for depth in dep_vals:
                for trial in range(n_tr):
                    st = _deterministic_rng(base_seed, f"tok:{ctx_len}:{repr(depth)}:{trial}")
                    gen = torch.Generator().manual_seed(st & ((1 << 63) - 1))
                    seen_keys = set()
                    needles_toks: List[List[int]] = []
                    keys_list: List[List[int]] = []
                    vals_list: List[List[int]] = []
                    for _n_i in range(n_nd):
                        for _attempt in range(64):
                            k_idx = torch.randint(0, n_kv_pool, (k_len,), generator=gen, dtype=torch.int64)
                            k_tup = tuple(int(x) for x in kv_lut.index_select(0, k_idx).tolist())
                            if k_tup not in seen_keys:
                                seen_keys.add(k_tup)
                                break
                        else:
                            raise ValueError("Failed to sample distinct NIAH keys; increase vocab_size or key_length")
                        v_idx = torch.randint(0, n_kv_pool, (ans_len,), generator=gen, dtype=torch.int64)
                        v_toks = [int(x) for x in kv_lut.index_select(0, v_idx).tolist()]
                        keys_list.append(list(k_tup))
                        vals_list.append(v_toks)
                        needles_toks.append([n_mk, *k_tup, *v_toks])

                    q_idx = int(torch.randint(0, n_nd, (1,), generator=gen, dtype=torch.int64).item())
                    query_suffix = [q_mk, *keys_list[q_idx]]
                    answer_toks = vals_list[q_idx]
                    prompt_target_len = ctx_len - len(answer_toks)
                    total_needle_len = sum(len(nt) for nt in needles_toks)
                    hay_len = prompt_target_len - len(query_suffix) - total_needle_len
                    if hay_len < n_nd:
                        raise ValueError(
                            f"context_length={ctx_len} too small for n_needles={n_nd}, "
                            f"needle_len={total_needle_len}, query_len={len(query_suffix)}, ans_len={len(answer_toks)}"
                        )

                    f_idx = torch.randint(0, n_filler_pool, (hay_len,), generator=gen, dtype=torch.int64)
                    filler_pool = [int(x) for x in filler_lut.index_select(0, f_idx).tolist()]
                    if n_nd == 1:
                        slot_depths = [depth]
                    else:
                        other_d = [0.05 + 0.90 * (j + 0.5) / float(n_nd - 1) for j in range(n_nd - 1)]
                        slot_depths = []
                        o_ptr = 0
                        for n_i in range(n_nd):
                            if n_i == q_idx:
                                slot_depths.append(depth)
                            else:
                                slot_depths.append(other_d[o_ptr])
                                o_ptr += 1
                    order = sorted(range(n_nd), key=lambda idx: (slot_depths[idx], idx))
                    cuts = [0]
                    for idx in order:
                        pos = int(round(slot_depths[idx] * hay_len))
                        pos = max(cuts[-1], min(hay_len, pos))
                        cuts.append(pos)
                    cuts.append(hay_len)

                    prompt_seq: List[int] = []
                    pos_map: Dict[int, int] = {}
                    for seg_i, nd_idx in enumerate(order):
                        prompt_seq.extend(filler_pool[cuts[seg_i] : cuts[seg_i + 1]])
                        pos_map[nd_idx] = len(prompt_seq)
                        prompt_seq.extend(needles_toks[nd_idx])
                    prompt_seq.extend(filler_pool[cuts[-2] : cuts[-1]])
                    prompt_seq.extend(query_suffix)
                    assert len(prompt_seq) + len(answer_toks) == ctx_len

                    probes.append(
                        NIAHProbeV73(
                            probe_id=f"niah_L{ctx_len}_D{_format_depth_tag(depth)}_T{trial}",
                            context_length=ctx_len,
                            depth=depth,
                            trial_index=trial,
                            n_needles=n_nd,
                            query_needle_index=q_idx,
                            needle_token_positions=tuple(pos_map[i] for i in range(n_nd)),
                            prompt_ids=tuple(prompt_seq),
                            answer_ids=tuple(answer_toks),
                            query_key=",".join(str(x) for x in keys_list[q_idx]),
                            expected_value=",".join(str(x) for x in answer_toks),
                        )
                    )
        return probes

    # Tokenizer-backed text mode (B10: joint tokenization + exact prefix alignment + recomputed positions!)
    opt_v_sz = None if vocab_size is None else _validate_int(vocab_size, "vocab_size", min_val=2)
    filler_words: List[str] = " ".join(_NIAH_FILLER_SENTENCES).split()
    if len(filler_words) == 0:
        raise ValueError("Empty filler word bank")

    # Probe a repeat-invariant single-token neutral filler atom (BPE, word, & char tokenizers!)
    base_probe_len = len(_encode_text_strict(tokenizer, "Record note", vocab_size=opt_v_sz))
    single_tok_atom = " ."
    for cand in (" the", " a", " and", " of", " .", ".", ",", " ", *(f" {w}" for w in filler_words[:12])):
        try:
            c1 = len(_encode_text_strict(tokenizer, "Record note" + cand, vocab_size=opt_v_sz))
            c2 = len(_encode_text_strict(tokenizer, "Record note" + cand + cand, vocab_size=opt_v_sz))
            if (c1 - base_probe_len == 1) and (c2 - base_probe_len == 2):
                single_tok_atom = cand
                break
        except ValueError:
            continue

    for ctx_len in ctx_lens:
        for depth in dep_vals:
            for trial in range(n_tr):
                st = _deterministic_rng(base_seed, f"txt:{ctx_len}:{repr(depth)}:{trial}")
                needle_texts: List[str] = []
                key_strs: List[str] = []
                val_strs: List[str] = []
                for n_i in range(n_nd):
                    sub = _deterministic_rng(st, f"needle:{n_i}")
                    k_str = f"V{n_i:02d}-{(sub % 8999) + 1000}"
                    v_str = f"{((sub >> 16) % 899999) + 100000}"
                    key_strs.append(k_str)
                    val_strs.append(v_str)
                    needle_texts.append(f"The secret passkey for vault {k_str} is {v_str}.")

                q_idx = int((st >> 32) % n_nd)
                q_txt = f"\nQuestion: What is the secret passkey for vault {key_strs[q_idx]}?\nAnswer:"
                a_txt = f" {val_strs[q_idx]}"

                if n_nd == 1:
                    slot_depths = [depth]
                else:
                    other_d = [0.05 + 0.90 * (j + 0.5) / float(n_nd - 1) for j in range(n_nd - 1)]
                    slot_depths = []
                    o_ptr = 0
                    for n_i in range(n_nd):
                        if n_i == q_idx:
                            slot_depths.append(depth)
                        else:
                            slot_depths.append(other_d[o_ptr])
                            o_ptr += 1
                order = sorted(range(n_nd), key=lambda idx: (slot_depths[idx], idx))
                word_offset = int((st >> 8) % len(filler_words))

                def _assemble_text(n_words: int, n_atoms: int) -> Tuple[str, Dict[int, int]]:
                    cuts_w = [0]
                    for idx in order:
                        pos_w = max(cuts_w[-1], min(n_words, int(round(slot_depths[idx] * n_words))))
                        cuts_w.append(pos_w)
                    cuts_w.append(n_words)

                    parts: List[str] = []
                    cur_chars = 0
                    char_pos_map: Dict[int, int] = {}

                    def _append_part(seg: str) -> None:
                        nonlocal cur_chars
                        if not seg:
                            return
                        if parts:
                            parts.append(" ")
                            cur_chars += 1
                        parts.append(seg)
                        cur_chars += len(seg)

                    def _slice_words(w0: int, w1: int) -> str:
                        if w1 <= w0:
                            return ""
                        return " ".join(filler_words[(word_offset + k) % len(filler_words)] for k in range(w0, w1))

                    for seg_i, nd_idx in enumerate(order):
                        _append_part(_slice_words(cuts_w[seg_i], cuts_w[seg_i + 1]))
                        if parts:
                            parts.append(" ")
                            cur_chars += 1
                        char_pos_map[nd_idx] = cur_chars
                        parts.append(needle_texts[nd_idx])
                        cur_chars += len(needle_texts[nd_idx])
                    _append_part(_slice_words(cuts_w[-2], cuts_w[-1]))
                    if n_atoms > 0:
                        parts.append(single_tok_atom * n_atoms)
                    parts.append(q_txt)
                    return "".join(parts), char_pos_map

                min_prompt, _ = _assemble_text(0, 0)
                min_full_len = len(_encode_text_strict(tokenizer, min_prompt + a_txt, vocab_size=opt_v_sz))
                if min_full_len > ctx_len:
                    raise ValueError(
                        f"context_length={ctx_len} too small for tokenized needles + query + answer "
                        f"(minimum joint token length={min_full_len})"
                    )

                # Binary search filler word count so joint encoding length <= ctx_len
                lo_w, hi_w = 0, max(16, ctx_len)
                while len(_encode_text_strict(tokenizer, _assemble_text(hi_w, 0)[0] + a_txt, vocab_size=opt_v_sz)) < ctx_len:
                    lo_w = hi_w
                    hi_w *= 2
                    if hi_w > ctx_len * 16:
                        raise ValueError("Tokenizer collapsed filler text; cannot reach target context_length")
                while lo_w < hi_w:
                    mid_w = (lo_w + hi_w + 1) // 2
                    p_mid, _ = _assemble_text(mid_w, 0)
                    if len(_encode_text_strict(tokenizer, p_mid + a_txt, vocab_size=opt_v_sz)) <= ctx_len:
                        lo_w = mid_w
                    else:
                        hi_w = mid_w - 1

                # Fine-tune to exact ctx_len using single-token filler atoms
                final_prompt = ""
                final_char_map: Dict[int, int] = {}
                final_full_ids: List[int] = []
                for n_atoms in range(0, 65):
                    p_cand, cm_cand = _assemble_text(lo_w, n_atoms)
                    ids_cand = _encode_text_strict(tokenizer, p_cand + a_txt, vocab_size=opt_v_sz)
                    if len(ids_cand) == ctx_len:
                        final_prompt = p_cand
                        final_char_map = cm_cand
                        final_full_ids = ids_cand
                        break
                    if len(ids_cand) > ctx_len:
                        break
                if len(final_full_ids) != ctx_len:
                    raise ValueError(
                        f"Could not hit exact joint token length context_length={ctx_len} with supplied tokenizer"
                    )

                prompt_seq_t, answer_toks_t = _split_joint_encoding(
                    tokenizer, final_prompt, a_txt, vocab_size=opt_v_sz
                )
                if prompt_seq_t + answer_toks_t != final_full_ids or len(prompt_seq_t) + len(answer_toks_t) != ctx_len:
                    raise ValueError("Joint NIAH encoding split failed exact round-trip verification")

                # Recompute exact needle token positions from the final joint encoding!
                # Path A: exact character offset mapping when tokenizer provides offsets (HF Fast / tokenizers.Encoding).
                # Path B: longest-common-prefix against final prompt_seq_t (handles BPE leading-space merges like " T").
                full_ids_off, full_offsets = _encode_with_offsets(
                    tokenizer, final_prompt + a_txt, vocab_size=opt_v_sz
                )
                if full_ids_off != final_full_ids:
                    full_offsets = None
                pos_map_t: Dict[int, int] = {}
                for nd_idx in range(n_nd):
                    c_off = final_char_map[nd_idx]
                    if c_off <= 0:
                        t_pos = 0
                    elif full_offsets is not None:
                        t_pos = len(prompt_seq_t) - 1
                        for tok_i in range(len(prompt_seq_t)):
                            _s_i, e_i = full_offsets[tok_i]
                            if e_i > c_off:
                                t_pos = tok_i
                                break
                    else:
                        pref_nd = _encode_text_strict(tokenizer, final_prompt[:c_off], vocab_size=opt_v_sz)
                        lcp = 0
                        lim = min(len(pref_nd), len(prompt_seq_t))
                        while lcp < lim and pref_nd[lcp] == prompt_seq_t[lcp]:
                            lcp += 1
                        t_pos = min(len(prompt_seq_t) - 1, lcp)
                    pos_map_t[nd_idx] = t_pos
                if len(set(pos_map_t.values())) != n_nd:
                    raise ValueError(
                        f"Tokenizer collapsed distinct needles onto identical token positions: {pos_map_t}"
                    )

                probes.append(
                    NIAHProbeV73(
                        probe_id=f"niah_L{ctx_len}_D{_format_depth_tag(depth)}_T{trial}",
                        context_length=ctx_len,
                        depth=depth,
                        trial_index=trial,
                        n_needles=n_nd,
                        query_needle_index=q_idx,
                        needle_token_positions=tuple(pos_map_t[i] for i in range(n_nd)),
                        prompt_ids=tuple(prompt_seq_t),
                        answer_ids=tuple(answer_toks_t),
                        query_key=key_strs[q_idx],
                        expected_value=val_strs[q_idx],
                    )
                )
    return probes


@torch.no_grad()
def _score_answer_span_f64(
    h_t_ans: torch.Tensor,
    h_s_ans: torch.Tensor,
    ans_ids: torch.Tensor,
    teacher_head: _HeadWrapperV73,
    student_head: _HeadWrapperV73,
    *,
    student_terminal_gain: Optional[torch.Tensor],
    vocab_chunk_size: int,
    allow_full_vocab_callable: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score exact centered FP64 ``(logp_t, logp_s, kl_row, arg_t, arg_s, all_fin, tgt_ok)`` on ``[L_a, d]``.

    0 ``[L_a, V]`` allocations on chunk-safe heads, 0 ``.cpu()``, 0 ``nonzero``, 0 bool-mask, 0 ``.item()``.
    """
    dev = h_t_ans.device
    v_sz = teacher_head.vocab_size
    l_a = int(ans_ids.shape[0])
    has_callable = teacher_head.kind in ("callable", "indexed_callable") or student_head.kind in ("callable", "indexed_callable")
    if h_t_ans.ndim != 2 or tuple(h_t_ans.shape) != (l_a, teacher_head.d_model):
        raise ValueError(f"Expected h_t_ans ({l_a}, {teacher_head.d_model}), got {tuple(h_t_ans.shape)}")
    if h_s_ans.ndim != 2 or tuple(h_s_ans.shape) != (l_a, student_head.d_model):
        raise ValueError(f"Expected h_s_ans ({l_a}, {student_head.d_model}), got {tuple(h_s_ans.shape)}")

    ht_2d = h_t_ans.detach()
    hs_2d = h_s_ans.detach()
    all_fin = torch.isfinite(ht_2d).all() & torch.isfinite(hs_2d).all()
    ht_safe = torch.where(torch.isfinite(ht_2d), ht_2d, torch.zeros_like(ht_2d))
    hs_safe = torch.where(torch.isfinite(hs_2d), hs_2d, torch.zeros_like(hs_2d))
    if student_head.param_dtype is not None:
        hs_safe = hs_safe.to(dtype=student_head.param_dtype)
        all_fin = all_fin & torch.isfinite(hs_safe).all()
    if student_terminal_gain is not None:
        g_raw = student_terminal_gain.detach().to(device=dev)
        g_dev = g_raw.to(dtype=hs_safe.dtype)
        all_fin = all_fin & torch.isfinite(g_raw).all() & torch.isfinite(g_dev).all()
        hs_safe = hs_safe * g_dev.unsqueeze(0)
        all_fin = all_fin & torch.isfinite(hs_safe).all()
        hs_safe = torch.where(torch.isfinite(hs_safe), hs_safe, torch.zeros_like(hs_safe))

    tgt_ok = ((ans_ids >= 0) & (ans_ids < v_sz)).all()
    tgt_safe = torch.where((ans_ids >= 0) & (ans_ids < v_sz), ans_ids, torch.zeros_like(ans_ids))

    max_t = torch.full((l_a,), float("-inf"), device=dev, dtype=torch.float64)
    sum_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
    max_s = torch.full((l_a,), float("-inf"), device=dev, dtype=torch.float64)
    sum_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
    arg_t = torch.full((l_a,), v_sz, device=dev, dtype=torch.int64)
    arg_s = torch.full((l_a,), v_sz, device=dev, dtype=torch.int64)
    tgt_zt = torch.zeros((l_a,), device=dev, dtype=torch.float64)
    tgt_zs = torch.zeros((l_a,), device=dev, dtype=torch.float64)
    if has_callable:
        p1_pw1_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_pw2_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_pw1_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_pw2_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_w1_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_w2_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_l1_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_w1_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_w2_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        p1_l1_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)

    with _no_autocast_ctx():
        for ids_c, zt_c, zs_c in _iter_paired_logit_chunks_f64(
            teacher_head,
            student_head,
            ht_safe,
            hs_safe,
            vocab_chunk_size=vocab_chunk_size,
            allow_full_vocab_callable=allow_full_vocab_callable,
        ):
            all_fin = all_fin & torch.isfinite(zt_c).all() & torch.isfinite(zs_c).all()
            zeros_c = torch.zeros_like(zt_c)
            zt_f = torch.where(torch.isfinite(zt_c), zt_c, zeros_c)
            zs_f = torch.where(torch.isfinite(zs_c), zs_c, zeros_c)

            big_id = torch.full_like(ids_c, v_sz).unsqueeze(0)
            ids_row = ids_c.unsqueeze(0)

            cm_t = zt_f.amax(dim=-1)
            cid_t = torch.where(zt_f == cm_t.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
            bet_t = (cm_t > max_t) | ((cm_t == max_t) & (cid_t < arg_t))
            nm_t = torch.maximum(max_t, cm_t)
            sc_prev_t = torch.exp((max_t - nm_t).clamp(max=0.0))
            ec_t = torch.exp((zt_f - nm_t.unsqueeze(-1)).clamp(max=0.0))
            sum_t = sum_t * sc_prev_t + ec_t.sum(dim=-1, dtype=torch.float64)
            max_t = nm_t
            arg_t = torch.where(bet_t, cid_t, arg_t)

            cm_s = zs_f.amax(dim=-1)
            cid_s = torch.where(zs_f == cm_s.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
            bet_s = (cm_s > max_s) | ((cm_s == max_s) & (cid_s < arg_s))
            nm_s = torch.maximum(max_s, cm_s)
            sc_prev_s = torch.exp((max_s - nm_s).clamp(max=0.0))
            ec_s = torch.exp((zs_f - nm_s.unsqueeze(-1)).clamp(max=0.0))
            sum_s = sum_s * sc_prev_s + ec_s.sum(dim=-1, dtype=torch.float64)
            max_s = nm_s
            arg_s = torch.where(bet_s, cid_s, arg_s)

            if has_callable:
                id_f = (ids_c + 1).to(dtype=torch.float64).unsqueeze(0)
                w1 = torch.sin(id_f * 1.618033988749895)
                w2 = torch.cos(id_f * 2.718281828459045)
                p1_pw1_t = p1_pw1_t * sc_prev_t + (ec_t * w1).sum(dim=-1, dtype=torch.float64)
                p1_pw2_t = p1_pw2_t * sc_prev_t + (ec_t * w2).sum(dim=-1, dtype=torch.float64)
                p1_pw1_s = p1_pw1_s * sc_prev_s + (ec_s * w1).sum(dim=-1, dtype=torch.float64)
                p1_pw2_s = p1_pw2_s * sc_prev_s + (ec_s * w2).sum(dim=-1, dtype=torch.float64)
                p1_w1_t = p1_w1_t + (zt_f * w1).sum(dim=-1, dtype=torch.float64)
                p1_w2_t = p1_w2_t + (zt_f * w2).sum(dim=-1, dtype=torch.float64)
                p1_l1_t = p1_l1_t + zt_f.abs().sum(dim=-1, dtype=torch.float64)
                p1_w1_s = p1_w1_s + (zs_f * w1).sum(dim=-1, dtype=torch.float64)
                p1_w2_s = p1_w2_s + (zs_f * w2).sum(dim=-1, dtype=torch.float64)
                p1_l1_s = p1_l1_s + zs_f.abs().sum(dim=-1, dtype=torch.float64)

            hit = ids_row == tgt_safe.unsqueeze(-1)
            tgt_zt = tgt_zt + torch.where(hit, zt_f, zeros_c).sum(dim=-1, dtype=torch.float64)
            tgt_zs = tgt_zs + torch.where(hit, zs_f, zeros_c).sum(dim=-1, dtype=torch.float64)

        # B5: centered log-probabilities avoid catastrophic cancellation at large logit offsets!
        denom_t = sum_t.clamp_min(1e-300)
        denom_s = sum_s.clamp_min(1e-300)
        log_sum_t = torch.log(denom_t)
        log_sum_s = torch.log(denom_s)
        logp_t = (tgt_zt - max_t) - log_sum_t
        logp_s = (tgt_zs - max_s) - log_sum_s
        if has_callable:
            p1_epw1_t = p1_pw1_t / denom_t
            p1_epw2_t = p1_pw2_t / denom_t
            p1_epw1_s = p1_pw1_s / denom_s
            p1_epw2_s = p1_pw2_s / denom_s

        kl_row = torch.zeros((l_a,), device=dev, dtype=torch.float64)
        if has_callable:
            pt_sum_row = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            ps_sum_row = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_epw1_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_epw2_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_epw1_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_epw2_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_w1_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_w2_t = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_w1_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_w2_s = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_max_t = torch.full((l_a,), float("-inf"), device=dev, dtype=torch.float64)
            p2_max_s = torch.full((l_a,), float("-inf"), device=dev, dtype=torch.float64)
            p2_arg_t = torch.full((l_a,), v_sz, device=dev, dtype=torch.int64)
            p2_arg_s = torch.full((l_a,), v_sz, device=dev, dtype=torch.int64)
            p2_tgt_zt = torch.zeros((l_a,), device=dev, dtype=torch.float64)
            p2_tgt_zs = torch.zeros((l_a,), device=dev, dtype=torch.float64)

        for ids_c, zt_c, zs_c in _iter_paired_logit_chunks_f64(
            teacher_head,
            student_head,
            ht_safe,
            hs_safe,
            vocab_chunk_size=vocab_chunk_size,
            allow_full_vocab_callable=allow_full_vocab_callable,
        ):
            # B7: validate Pass-2 finiteness + unclamped upper-bound log-probs BEFORE clamping!
            all_fin = all_fin & torch.isfinite(zt_c).all() & torch.isfinite(zs_c).all()
            zeros_c = torch.zeros_like(zt_c)
            zt_f = torch.where(torch.isfinite(zt_c), zt_c, zeros_c)
            zs_f = torch.where(torch.isfinite(zs_c), zs_c, zeros_c)
            log_pt = (zt_f - max_t.unsqueeze(-1)) - log_sum_t.unsqueeze(-1)
            log_ps = (zs_f - max_s.unsqueeze(-1)) - log_sum_s.unsqueeze(-1)
            all_fin = all_fin & (log_pt <= 1e-6).all() & (log_ps <= 1e-6).all()
            pt = torch.exp(log_pt.clamp(max=0.0))
            pos_pt = pt > 0.0
            kl_row = kl_row + torch.where(pos_pt, pt * (log_pt - log_ps), zeros_c).sum(dim=-1, dtype=torch.float64)
            if has_callable:
                pt_chk = torch.exp(log_pt.clamp(max=1e-6))
                ps_chk = torch.exp(log_ps.clamp(max=1e-6))
                pt_sum_row = pt_sum_row + pt_chk.sum(dim=-1, dtype=torch.float64)
                ps_sum_row = ps_sum_row + ps_chk.sum(dim=-1, dtype=torch.float64)
                id_f = (ids_c + 1).to(dtype=torch.float64).unsqueeze(0)
                w1 = torch.sin(id_f * 1.618033988749895)
                w2 = torch.cos(id_f * 2.718281828459045)
                p2_epw1_t = p2_epw1_t + (pt_chk * w1).sum(dim=-1, dtype=torch.float64)
                p2_epw2_t = p2_epw2_t + (pt_chk * w2).sum(dim=-1, dtype=torch.float64)
                p2_epw1_s = p2_epw1_s + (ps_chk * w1).sum(dim=-1, dtype=torch.float64)
                p2_epw2_s = p2_epw2_s + (ps_chk * w2).sum(dim=-1, dtype=torch.float64)
                p2_w1_t = p2_w1_t + (zt_f * w1).sum(dim=-1, dtype=torch.float64)
                p2_w2_t = p2_w2_t + (zt_f * w2).sum(dim=-1, dtype=torch.float64)
                p2_w1_s = p2_w1_s + (zs_f * w1).sum(dim=-1, dtype=torch.float64)
                p2_w2_s = p2_w2_s + (zs_f * w2).sum(dim=-1, dtype=torch.float64)
                big_id = torch.full_like(ids_c, v_sz).unsqueeze(0)
                ids_row = ids_c.unsqueeze(0)
                cm2_t = zt_f.amax(dim=-1)
                cid2_t = torch.where(zt_f == cm2_t.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
                bet2_t = (cm2_t > p2_max_t) | ((cm2_t == p2_max_t) & (cid2_t < p2_arg_t))
                p2_max_t = torch.maximum(p2_max_t, cm2_t)
                p2_arg_t = torch.where(bet2_t, cid2_t, p2_arg_t)
                cm2_s = zs_f.amax(dim=-1)
                cid2_s = torch.where(zs_f == cm2_s.unsqueeze(-1), ids_row, big_id).amin(dim=-1)
                bet2_s = (cm2_s > p2_max_s) | ((cm2_s == p2_max_s) & (cid2_s < p2_arg_s))
                p2_max_s = torch.maximum(p2_max_s, cm2_s)
                p2_arg_s = torch.where(bet2_s, cid2_s, p2_arg_s)
                hit2 = ids_row == tgt_safe.unsqueeze(-1)
                p2_tgt_zt = p2_tgt_zt + torch.where(hit2, zt_f, zeros_c).sum(dim=-1, dtype=torch.float64)
                p2_tgt_zs = p2_tgt_zs + torch.where(hit2, zs_f, zeros_c).sum(dim=-1, dtype=torch.float64)
        if has_callable:
            ones_a = torch.ones((l_a,), device=dev, dtype=torch.bool)
            raw_t_fin = torch.isfinite(p1_l1_t) & torch.isfinite(p1_w1_t) & torch.isfinite(p2_w1_t) & torch.isfinite(p1_w2_t) & torch.isfinite(p2_w2_t)
            raw_s_fin = torch.isfinite(p1_l1_s) & torch.isfinite(p1_w1_s) & torch.isfinite(p2_w1_s) & torch.isfinite(p1_w2_s) & torch.isfinite(p2_w2_s)
            raw_t_ok = torch.where(
                raw_t_fin,
                ((p2_w1_t - p1_w1_t).abs() <= 1e-6 * (1.0 + p1_l1_t))
                & ((p2_w2_t - p1_w2_t).abs() <= 1e-6 * (1.0 + p1_l1_t)),
                ones_a,
            )
            raw_s_ok = torch.where(
                raw_s_fin,
                ((p2_w1_s - p1_w1_s).abs() <= 1e-6 * (1.0 + p1_l1_s))
                & ((p2_w2_s - p1_w2_s).abs() <= 1e-6 * (1.0 + p1_l1_s)),
                ones_a,
            )
            all_fin = (
                all_fin
                & ((pt_sum_row - 1.0).abs() <= 1e-5).all()
                & ((ps_sum_row - 1.0).abs() <= 1e-5).all()
                & ((p2_epw1_t - p1_epw1_t).abs() <= 1e-6).all()
                & ((p2_epw2_t - p1_epw2_t).abs() <= 1e-6).all()
                & ((p2_epw1_s - p1_epw1_s).abs() <= 1e-6).all()
                & ((p2_epw2_s - p1_epw2_s).abs() <= 1e-6).all()
                & raw_t_ok.all()
                & raw_s_ok.all()
                & ((p2_max_t - max_t).abs() <= 1e-6 * (1.0 + max_t.abs())).all()
                & ((p2_max_s - max_s).abs() <= 1e-6 * (1.0 + max_s.abs())).all()
                & (p2_arg_t == arg_t).all()
                & (p2_arg_s == arg_s).all()
                & ((p2_tgt_zt - tgt_zt).abs() <= 1e-6 * (1.0 + tgt_zt.abs())).all()
                & ((p2_tgt_zs - tgt_zs).abs() <= 1e-6 * (1.0 + tgt_zs.abs())).all()
            )
        kl_clean = torch.where(torch.isfinite(kl_row), kl_row.clamp_min(0.0), kl_row)
        all_fin = (
            all_fin
            & torch.isfinite(logp_t).all()
            & torch.isfinite(logp_s).all()
            & torch.isfinite(kl_clean).all()
        )

    return logp_t, logp_s, kl_clean, arg_t, arg_s, all_fin, tgt_ok


@torch.no_grad()
def _single_head_greedy_next_token(
    h_last: torch.Tensor,
    head: _HeadWrapperV73,
    *,
    terminal_gain: Optional[torch.Tensor],
    vocab_chunk_size: int,
    allow_full_vocab_callable: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return exact smallest-original-ID greedy argmax ``(token_ids [B_g], all_fin)`` from ``h_last [B_g, d]``."""
    dev = h_last.device
    v_sz = head.vocab_size
    if h_last.ndim != 2 or int(h_last.shape[0]) < 1 or int(h_last.shape[1]) != head.d_model:
        raise ValueError(f"Expected h_last [B_g >= 1, {head.d_model}], got {tuple(h_last.shape)}")
    bsz = int(h_last.shape[0])
    if head.kind == "callable" and vocab_chunk_size < v_sz and not allow_full_vocab_callable:
        raise ValueError(
            f"Opaque full-logit callable LM head would materialize [{bsz}, {v_sz}] logits when "
            f"vocab_chunk_size={vocab_chunk_size} < vocab_size={v_sz}; pass allow_full_vocab_callable=True "
            "or supply an indexed callable with explicit 'ids'/'token_ids'/'vocab_ids' parameter or .logits_for_ids(h, ids)."
        )

    h_2d = h_last.detach()
    all_fin = torch.isfinite(h_2d).all()
    h_safe = torch.where(torch.isfinite(h_2d), h_2d, torch.zeros_like(h_2d))
    if head.param_dtype is not None:
        h_safe = h_safe.to(dtype=head.param_dtype)
        all_fin = all_fin & torch.isfinite(h_safe).all()
    if terminal_gain is not None:
        g_raw = terminal_gain.detach().to(device=dev)
        g_dev = g_raw.to(dtype=h_safe.dtype)
        all_fin = all_fin & torch.isfinite(g_raw).all() & torch.isfinite(g_dev).all()
        h_safe = h_safe * g_dev.unsqueeze(0)
        all_fin = all_fin & torch.isfinite(h_safe).all()
        h_safe = torch.where(torch.isfinite(h_safe), h_safe, torch.zeros_like(h_safe))

    best_val = torch.full((bsz,), float("-inf"), device=dev, dtype=torch.float64)
    best_id = torch.full((bsz,), v_sz, device=dev, dtype=torch.int64)

    with _no_autocast_ctx():
        if head.kind == "tied_head_tail":
            chunks: Iterable[Tuple[torch.Tensor, torch.Tensor]] = head.raw.iter_lm_head_chunks(
                h_safe.to(dtype=head.param_dtype), vocab_chunk_size=vocab_chunk_size
            )
        elif head.kind in ("dense_linear", "dense_tensor"):
            w_dev = head.weight
            b_dev = None if head.bias is None else head.bias.to(dtype=torch.float64)
            h_in = h_safe.to(dtype=w_dev.dtype)

            def _gen_dense() -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
                for v0 in range(0, v_sz, vocab_chunk_size):
                    v1 = min(v_sz, v0 + vocab_chunk_size)
                    ids_c = torch.arange(v0, v1, device=dev, dtype=torch.int64)
                    z_c = F.linear(h_in, w_dev[v0:v1]).to(dtype=torch.float64)
                    if b_dev is not None:
                        z_c = z_c + b_dev[v0:v1].unsqueeze(0)
                    yield ids_c, z_c

            chunks = _gen_dense()
        elif head.kind == "indexed_callable":
            def _gen_idx() -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
                for v0 in range(0, v_sz, vocab_chunk_size):
                    v1 = min(v_sz, v0 + vocab_chunk_size)
                    ids_c = torch.arange(v0, v1, device=dev, dtype=torch.int64)
                    yield ids_c, head.logits_for_ids(h_safe, ids_c)

            chunks = _gen_idx()
        else:
            z_full = head.raw(h_safe).to(dtype=torch.float64)
            if z_full.ndim != 2 or tuple(z_full.shape) != (bsz, v_sz):
                raise ValueError(f"Callable head returned shape {tuple(z_full.shape)}, expected ({bsz}, {v_sz})")

            def _gen_call() -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
                for v0 in range(0, v_sz, vocab_chunk_size):
                    v1 = min(v_sz, v0 + vocab_chunk_size)
                    yield torch.arange(v0, v1, device=dev, dtype=torch.int64), z_full[:, v0:v1]

            chunks = _gen_call()

        for ids_c, z_raw in chunks:
            z_c = z_raw.to(dtype=torch.float64)
            all_fin = all_fin & torch.isfinite(z_c).all()
            z_f = torch.where(torch.isfinite(z_c), z_c, torch.zeros_like(z_c))
            cm = z_f.amax(dim=-1)
            cid = torch.where(z_f == cm.unsqueeze(-1), ids_c.unsqueeze(0), torch.full_like(ids_c, v_sz).unsqueeze(0)).amin(
                dim=-1
            )
            bet = (cm > best_val) | ((cm == best_val) & (cid < best_id))
            best_val = torch.where(bet, cm, best_val)
            best_id = torch.where(bet, cid, best_id)
    return best_id, all_fin


@dataclass(frozen=True)
class _PrepackedNIAHBatchV73:
    """Device-resident prepacked batch of NIAH probes (0 H2D transfers inside scoring region).

    Right-padding contract: when ``has_padding`` is True, shorter probes in the batch are
    right-padded with token ID ``0`` and ``attention_mask=False`` past ``prompt_len + answer_len``;
    hidden callbacks must honor ``attention_mask`` (or be strictly causal so right-padding cannot
    affect prefix positions).
    """

    probe_indices: Tuple[int, ...]
    full_seq: torch.Tensor  # [B_p, L_max] int64
    attention_mask: torch.Tensor  # [B_p, L_max] bool
    doc_ids: torch.Tensor  # [B_p, L_max] int64
    prompt_lens: Tuple[int, ...]
    answer_lens: Tuple[int, ...]
    has_padding: bool


def _prepack_niah_probes_on_device(
    probes: Sequence[NIAHProbeV73],
    *,
    vocab_size: int,
    batch_size: int,
    device: torch.device,
) -> List[_PrepackedNIAHBatchV73]:
    """Validate EVERY NIAH probe's metadata/tokens and stage right-padded batches onto ``device`` once."""
    validated: List[Tuple[int, int, int, List[int]]] = []
    for idx, probe in enumerate(probes):
        p_id = _validate_nonempty_str(probe.probe_id, f"probes[{idx}].probe_id")
        ctx_len = _validate_int(probe.context_length, f"{p_id}.context_length", min_val=2)
        _ = _validate_float(probe.depth, f"{p_id}.depth", min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
        _ = _validate_int(probe.trial_index, f"{p_id}.trial_index", min_val=0)
        n_nd = _validate_int(probe.n_needles, f"{p_id}.n_needles", min_val=1)
        _ = _validate_int(probe.query_needle_index, f"{p_id}.query_needle_index", min_val=0, max_val=n_nd - 1)
        _ = _validate_nonempty_str(probe.query_key, f"{p_id}.query_key")
        _ = _validate_nonempty_str(probe.expected_value, f"{p_id}.expected_value")
        p_len = len(probe.prompt_ids)
        a_len = len(probe.answer_ids)
        if p_len < 1 or a_len < 1:
            raise ValueError(f"Probe {p_id!r} must have non-empty prompt_ids and answer_ids")
        if p_len + a_len != ctx_len:
            raise ValueError(
                f"Probe {p_id!r} declares context_length={ctx_len} != "
                f"len(prompt_ids)+len(answer_ids)={p_len + a_len}"
            )
        if len(probe.needle_token_positions) != n_nd:
            raise ValueError(
                f"Probe {p_id!r} needle_token_positions length {len(probe.needle_token_positions)} != n_needles={n_nd}"
            )
        seen_pos = set()
        for pos_i, pos_v in enumerate(probe.needle_token_positions):
            pv = _validate_int(pos_v, f"{p_id}.needle_token_positions[{pos_i}]", min_val=0, max_val=p_len - 1)
            if pv in seen_pos:
                raise ValueError(
                    f"Probe {p_id!r} contains duplicate needle_token_positions: {probe.needle_token_positions}"
                )
            seen_pos.add(pv)
        for tok_val in probe.prompt_ids:
            _validate_int(tok_val, f"{p_id}.prompt_id", min_val=0, max_val=vocab_size - 1)
        for tok_val in probe.answer_ids:
            _validate_int(tok_val, f"{p_id}.answer_id", min_val=0, max_val=vocab_size - 1)
        validated.append((idx, p_len, a_len, list(probe.prompt_ids) + list(probe.answer_ids)))

    batches: List[_PrepackedNIAHBatchV73] = []
    for b0 in range(0, len(validated), batch_size):
        chunk = validated[b0 : b0 + batch_size]
        max_len = max(len(item[3]) for item in chunk)
        has_pad = any(len(item[3]) < max_len for item in chunk)
        seq_rows = [item[3] + [0] * (max_len - len(item[3])) for item in chunk]
        attn_rows = [[True] * len(item[3]) + [False] * (max_len - len(item[3])) for item in chunk]
        full_seq = torch.tensor(seq_rows, device=device, dtype=torch.int64)
        attn_t = torch.tensor(attn_rows, device=device, dtype=torch.bool)
        doc_t = torch.zeros_like(full_seq)
        batches.append(
            _PrepackedNIAHBatchV73(
                probe_indices=tuple(item[0] for item in chunk),
                full_seq=full_seq,
                attention_mask=attn_t,
                doc_ids=doc_t,
                prompt_lens=tuple(item[1] for item in chunk),
                answer_lens=tuple(item[2] for item in chunk),
                has_padding=has_pad,
            )
        )
    return batches


@torch.no_grad()
def _score_prepacked_niah_batches_f64(
    prepacked_batches: Sequence[_PrepackedNIAHBatchV73],
    *,
    n_probes: int,
    teacher_hidden_fn: Callable[..., torch.Tensor],
    student_hidden_fn: Callable[..., torch.Tensor],
    t_wrap: _HeadWrapperV73,
    s_wrap: _HeadWrapperV73,
    gain_dev: Optional[torch.Tensor],
    ar_mode: bool,
    vocab_chunk_size: int,
    allow_full_vocab_callable: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-device scoring region for prepacked NIAH batches (0 H2D transfers, 0 inner syncs)."""
    all_fin = t_wrap.finiteness_check(device) & s_wrap.finiteness_check(device)
    all_tgt_ok = torch.full((), True, device=device, dtype=torch.bool)
    probe_rows_slot: List[Optional[torch.Tensor]] = [None] * n_probes

    for batch in prepacked_batches:
        bsz, max_len = int(batch.full_seq.shape[0]), int(batch.full_seq.shape[1])
        ht = (
            _call_hidden_fn(
                teacher_hidden_fn,
                batch.full_seq,
                doc_ids=batch.doc_ids,
                attention_mask=batch.attention_mask,
                require_attention_mask=batch.has_padding,
            )
            .detach()
            .to(device=device)
        )
        hs = (
            _call_hidden_fn(
                student_hidden_fn,
                batch.full_seq,
                doc_ids=batch.doc_ids,
                attention_mask=batch.attention_mask,
                require_attention_mask=batch.has_padding,
            )
            .detach()
            .to(device=device)
        )
        if tuple(ht.shape) != (bsz, max_len, t_wrap.d_model):
            raise ValueError(f"Teacher hidden shape {tuple(ht.shape)} != ({bsz}, {max_len}, {t_wrap.d_model})")
        if tuple(hs.shape) != (bsz, max_len, s_wrap.d_model):
            raise ValueError(f"Student hidden shape {tuple(hs.shape)} != ({bsz}, {max_len}, {s_wrap.d_model})")

        # Group equal (p_len, a_len) probes inside batch for exact zero-pad batched AR greedy rollout!
        ar_preds_t: Dict[int, torch.Tensor] = {}
        ar_preds_s: Dict[int, torch.Tensor] = {}
        if ar_mode:
            groups: Dict[Tuple[int, int], List[int]] = {}
            for local_i, (p_len, a_len) in enumerate(zip(batch.prompt_lens, batch.answer_lens)):
                groups.setdefault((p_len, a_len), []).append(local_i)
            for (p_len, a_len), members in groups.items():
                cur_t = torch.stack([batch.full_seq[m_i, :p_len] for m_i in members], dim=0)
                cur_s = cur_t.clone()
                gen_t_steps: List[torch.Tensor] = []
                gen_s_steps: List[torch.Tensor] = []
                g_bsz = len(members)
                for _step in range(a_len):
                    cur_len = p_len + _step
                    doc_step = torch.zeros_like(cur_t)
                    attn_step = torch.ones_like(cur_t, dtype=torch.bool)
                    ht_step = (
                        _call_hidden_fn(teacher_hidden_fn, cur_t, doc_ids=doc_step, attention_mask=attn_step)
                        .detach()
                        .to(device=device)
                    )
                    hs_step = (
                        _call_hidden_fn(student_hidden_fn, cur_s, doc_ids=doc_step, attention_mask=attn_step)
                        .detach()
                        .to(device=device)
                    )
                    if tuple(ht_step.shape) != (g_bsz, cur_len, t_wrap.d_model):
                        raise ValueError(
                            f"Teacher AR hidden shape {tuple(ht_step.shape)} != ({g_bsz}, {cur_len}, {t_wrap.d_model})"
                        )
                    if tuple(hs_step.shape) != (g_bsz, cur_len, s_wrap.d_model):
                        raise ValueError(
                            f"Student AR hidden shape {tuple(hs_step.shape)} != ({g_bsz}, {cur_len}, {s_wrap.d_model})"
                        )
                    nxt_t, fin_gt = _single_head_greedy_next_token(
                        ht_step[:, -1, :],
                        t_wrap,
                        terminal_gain=None,
                        vocab_chunk_size=vocab_chunk_size,
                        allow_full_vocab_callable=allow_full_vocab_callable,
                    )
                    nxt_s, fin_gs = _single_head_greedy_next_token(
                        hs_step[:, -1, :],
                        s_wrap,
                        terminal_gain=gain_dev,
                        vocab_chunk_size=vocab_chunk_size,
                        allow_full_vocab_callable=allow_full_vocab_callable,
                    )
                    all_fin = all_fin & fin_gt & fin_gs
                    gen_t_steps.append(nxt_t)
                    gen_s_steps.append(nxt_s)
                    cur_t = torch.cat((cur_t, nxt_t.unsqueeze(1)), dim=1)
                    cur_s = torch.cat((cur_s, nxt_s.unsqueeze(1)), dim=1)
                pred_t_mat = torch.stack(gen_t_steps, dim=1)  # [g_bsz, a_len]
                pred_s_mat = torch.stack(gen_s_steps, dim=1)
                for row_i, m_i in enumerate(members):
                    ar_preds_t[m_i] = pred_t_mat[row_i]
                    ar_preds_s[m_i] = pred_s_mat[row_i]

        for local_i, (p_idx, p_len, a_len) in enumerate(
            zip(batch.probe_indices, batch.prompt_lens, batch.answer_lens)
        ):
            ans_ids = batch.full_seq[local_i, p_len : p_len + a_len]
            ht_ans = ht[local_i, p_len - 1 : p_len + a_len - 1, :]
            hs_ans = hs[local_i, p_len - 1 : p_len + a_len - 1, :]
            logp_t, logp_s, kl_row, arg_t, arg_s, fin_p, tok_ok = _score_answer_span_f64(
                ht_ans,
                hs_ans,
                ans_ids,
                t_wrap,
                s_wrap,
                student_terminal_gain=gain_dev,
                vocab_chunk_size=vocab_chunk_size,
                allow_full_vocab_callable=allow_full_vocab_callable,
            )
            all_fin = all_fin & fin_p
            all_tgt_ok = all_tgt_ok & tok_ok

            pred_t = ar_preds_t[local_i] if ar_mode else arg_t
            pred_s = ar_preds_s[local_i] if ar_mode else arg_s

            t_exact = (pred_t == ans_ids).all().to(dtype=torch.float64)
            s_exact = (pred_s == ans_ids).all().to(dtype=torch.float64)
            t_tok_hits = (pred_t == ans_ids).to(dtype=torch.float64).sum(dtype=torch.float64)
            s_tok_hits = (pred_s == ans_ids).to(dtype=torch.float64).sum(dtype=torch.float64)
            t_tok_acc = (pred_t == ans_ids).to(dtype=torch.float64).mean()
            s_tok_acc = (pred_s == ans_ids).to(dtype=torch.float64).mean()
            ans_agree = (pred_t == pred_s).to(dtype=torch.float64).mean()
            exact_agree = (pred_t == pred_s).all().to(dtype=torch.float64)
            lp_t_sum = logp_t.sum(dtype=torch.float64)
            lp_s_sum = logp_s.sum(dtype=torch.float64)
            lp_t_mean = logp_t.mean(dtype=torch.float64)
            lp_s_mean = logp_s.mean(dtype=torch.float64)
            kl_sum = kl_row.sum(dtype=torch.float64)
            kl_mean = kl_row.mean(dtype=torch.float64)
            a_len_f = torch.full((), float(a_len), device=device, dtype=torch.float64)

            row_t = torch.stack(
                [
                    t_exact,
                    s_exact,
                    t_tok_acc,
                    s_tok_acc,
                    ans_agree,
                    exact_agree,
                    lp_t_sum,
                    lp_s_sum,
                    lp_t_mean,
                    lp_s_mean,
                    kl_mean,
                    t_tok_hits,
                    s_tok_hits,
                    kl_sum,
                    a_len_f,
                ]
            )
            all_fin = all_fin & torch.isfinite(row_t).all()
            probe_rows_slot[p_idx] = row_t

    mat_dev = torch.stack([r for r in probe_rows_slot if r is not None], dim=0)
    return all_fin, all_tgt_ok, mat_dev


@torch.no_grad()
def evaluate_niah_suite_v73(
    probes: Sequence[NIAHProbeV73],
    *,
    teacher_hidden_fn: Callable[..., torch.Tensor],
    student_hidden_fn: Callable[..., torch.Tensor],
    teacher_head: Any,
    student_head: Any,
    teacher_bias: Optional[torch.Tensor] = None,
    student_bias: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
    d_model_teacher: Optional[int] = None,
    d_model_student: Optional[int] = None,
    student_terminal_gain: Optional[torch.Tensor] = None,
    autoregressive: bool = False,
    batch_size: int = 1,
    vocab_chunk_size: int = 16384,
    allow_full_vocab_callable: bool = False,
    path_label: str = "fast",
    device: Optional[Union[torch.device, str]] = None,
) -> Dict[str, Any]:
    """Evaluate Teacher vs Student on deterministic NIAH / multi-needle retrieval probes.

    Validates every probe's declared ``context_length`` and needle metadata, prepacks batches onto
    the target device before scoring (variable-length batches with ``batch_size > 1`` are
    right-padded with token ID ``0`` and ``attention_mask=False`` past each probe's true sequence
    length; hidden callbacks must accept and honor ``attention_mask`` whenever padding is present,
    or be strictly causal so right-padding cannot affect prefix positions), computes teacher-forced
    centered FP64 answer log-probs & KL, and scores exact-match / token accuracy in teacher-forced
    or autoregressive greedy rollout with 0 ``[M, V]`` logit OOM on chunk-safe heads and 1 single
    terminal readout.
    """
    if isinstance(probes, (str, bytes)) or len(probes) == 0:
        raise ValueError("probes must be a non-empty sequence of NIAHProbeV73")
    ar_mode = _validate_bool(autoregressive, "autoregressive")
    bsz_cfg = _validate_int(batch_size, "batch_size", min_val=1)
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    allow_full_cb = _validate_bool(allow_full_vocab_callable, "allow_full_vocab_callable")
    p_lbl = _validate_nonempty_str(path_label, "path_label")

    t_wrap = _HeadWrapperV73(teacher_head, bias=teacher_bias, vocab_size=vocab_size, d_model=d_model_teacher)
    s_wrap = _HeadWrapperV73(student_head, bias=student_bias, vocab_size=vocab_size, d_model=d_model_student)
    if t_wrap.vocab_size != s_wrap.vocab_size:
        raise ValueError(f"Teacher vocab_size={t_wrap.vocab_size} != student vocab_size={s_wrap.vocab_size}")
    used_full_cb = _validate_head_chunking_contract(
        t_wrap, s_wrap, vocab_chunk_size=v_chunk, allow_full_vocab_callable=allow_full_cb
    )
    _validate_terminal_gain(student_terminal_gain, s_wrap.d_model)
    dev = _resolve_eval_device(t_wrap, s_wrap, device)
    gain_dev = None if student_terminal_gain is None else student_terminal_gain.detach().to(device=dev)

    # Stage 1: Validate & prepack all probe tensors onto target device BEFORE entering scoring loop!
    prepacked = _prepack_niah_probes_on_device(
        probes, vocab_size=t_wrap.vocab_size, batch_size=bsz_cfg, device=dev
    )

    # Stage 2: Pure-device scoring (0 H2D transfers, 0 inner syncs!)
    all_fin, all_tgt_ok, mat_dev = _score_prepacked_niah_batches_f64(
        prepacked,
        n_probes=len(probes),
        teacher_hidden_fn=teacher_hidden_fn,
        student_hidden_fn=student_hidden_fn,
        t_wrap=t_wrap,
        s_wrap=s_wrap,
        gain_dev=gain_dev,
        ar_mode=ar_mode,
        vocab_chunk_size=v_chunk,
        allow_full_vocab_callable=allow_full_cb,
        device=dev,
    )

    # ONE single batched host readout across status flags + all probes (0 inner-loop syncs!)
    n_cols = 15
    flat_payload: List[float] = torch.cat(
        (
            torch.stack((all_fin.to(dtype=torch.float64), all_tgt_ok.to(dtype=torch.float64))),
            mat_dev.reshape(-1),
        )
    ).tolist()
    if flat_payload[0] <= 0.5:
        raise ValueError("Non-finite or inconsistent weights, hidden states, or logits in evaluate_niah_suite_v73")
    if flat_payload[1] <= 0.5:
        raise ValueError("Out-of-range answer_ids in evaluate_niah_suite_v73")
    if not all(math.isfinite(float(x)) for x in flat_payload[2:]):
        raise ValueError("Non-finite per-probe metric values in evaluate_niah_suite_v73")
    mat_vals: List[List[float]] = [
        flat_payload[2 + i * n_cols : 2 + (i + 1) * n_cols] for i in range(len(probes))
    ]

    def _agg_rows(rows: List[List[float]]) -> Dict[str, Any]:
        tot_toks = math.fsum(r[14] for r in rows)

        def _req_mean(col_idx: int, name_m: str) -> float:
            mv = _safe_scaled_mean([r[col_idx] for r in rows])
            if mv is None or not math.isfinite(mv):
                raise ValueError(f"Overflowed or non-finite aggregated NIAH metric {name_m}")
            return mv

        def _req_wmean(col_idx: int, name_m: str) -> float:
            mv = _safe_scaled_weighted_mean([r[col_idx] for r in rows], tot_toks)
            if mv is None or not math.isfinite(mv):
                raise ValueError(f"Overflowed or non-finite aggregated NIAH metric {name_m}")
            return mv

        t_em = _req_mean(0, "teacher_exact_match")
        s_em = _req_mean(1, "student_exact_match")
        out_r = {
            "n_probes": len(rows),
            "n_answer_tokens": int(round(tot_toks)),
            "teacher_exact_match": t_em,
            "student_exact_match": s_em,
            "exact_match_delta": s_em - t_em,
            "teacher_token_acc": _req_mean(2, "teacher_token_acc"),
            "student_token_acc": _req_mean(3, "student_token_acc"),
            "token_weighted_teacher_token_acc": _req_wmean(11, "token_weighted_teacher_token_acc"),
            "token_weighted_student_token_acc": _req_wmean(12, "token_weighted_student_token_acc"),
            "answer_token_agreement": _req_mean(4, "answer_token_agreement"),
            "answer_exact_agreement": _req_mean(5, "answer_exact_agreement"),
            "teacher_target_logprob_sum": _req_mean(6, "teacher_target_logprob_sum"),
            "student_target_logprob_sum": _req_mean(7, "student_target_logprob_sum"),
            "teacher_target_logprob_mean": _req_mean(8, "teacher_target_logprob_mean"),
            "student_target_logprob_mean": _req_mean(9, "student_target_logprob_mean"),
            "answer_kl_t_to_s": _req_mean(10, "answer_kl_t_to_s"),
            "token_weighted_answer_kl_t_to_s": _req_wmean(13, "token_weighted_answer_kl_t_to_s"),
        }
        for k_m, v_m in out_r.items():
            if isinstance(v_m, float) and not math.isfinite(v_m):
                raise ValueError(f"Non-finite aggregated NIAH metric {k_m}={v_m!r}")
        return out_r

    by_cell: Dict[str, Dict[str, List[List[float]]]] = {}
    by_len: Dict[str, List[List[float]]] = {}
    by_depth: Dict[str, List[List[float]]] = {}
    for probe, rvals in zip(probes, mat_vals):
        l_key = str(int(probe.context_length))
        d_key = _format_depth_key(float(probe.depth))
        by_cell.setdefault(l_key, {}).setdefault(d_key, []).append(rvals)
        by_len.setdefault(l_key, []).append(rvals)
        by_depth.setdefault(d_key, []).append(rvals)

    result = {
        "path_label": p_lbl,
        "used_full_vocab_callable_fallback": bool(used_full_cb),
        "autoregressive": bool(ar_mode),
        "scoring_mode": "autoregressive_greedy" if ar_mode else "teacher_forced",
        "batch_size": int(bsz_cfg),
        "n_probes": len(probes),
        "overall": _agg_rows(mat_vals),
        "by_context_length": {k: _agg_rows(v) for k, v in sorted(by_len.items(), key=lambda kv: int(kv[0]))},
        "by_depth": {k: _agg_rows(v) for k, v in sorted(by_depth.items(), key=lambda kv: float(kv[0]))},
        "grid": {
            lk: {dk: _agg_rows(dv) for dk, dv in sorted(dmap.items(), key=lambda kv: float(kv[0]))}
            for lk, dmap in sorted(by_cell.items(), key=lambda kv: int(kv[0]))
        },
    }
    assert_strict_rfc8259_json(result)
    return result


# =============================================================================
# 5. Downstream Multiple-Choice Harness & Optional `lm-eval` CLI Adapter
# =============================================================================


@dataclass(frozen=True)
class MultipleChoiceExampleV73:
    """Single multiple-choice evaluation example for conditional log-likelihood scoring."""

    task: str
    example_id: str
    prompt_ids: Tuple[int, ...]
    choice_ids_list: Tuple[Tuple[int, ...], ...]
    gold_choice: int
    choice_char_lengths: Optional[Tuple[int, ...]] = None


def tokenize_mc_examples_v73(
    raw_examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    vocab_size: Optional[int] = None,
) -> List[MultipleChoiceExampleV73]:
    """Convert text MC examples ``{task, id, prompt, choices, gold}`` using boundary-aware joint tokenization.

    Tokenizes ``prompt + choice`` jointly and verifies a single shared prompt token prefix across
    all choices (shifting trailing horizontal whitespace onto continuations when needed for BPE
    space-token merges, and failing closed on ambiguous boundary-straddling merges).
    """
    opt_v_sz = None if vocab_size is None else _validate_int(vocab_size, "vocab_size", min_val=2)
    out: List[MultipleChoiceExampleV73] = []
    for idx, ex in enumerate(raw_examples):
        task = _validate_nonempty_str(ex["task"], f"raw_examples[{idx}].task")
        ex_id = str(ex.get("id", f"{task}_{idx}"))
        prompt_str = _validate_nonempty_str(ex["prompt"], f"raw_examples[{idx}].prompt")
        choices_str = ex["choices"]
        if not isinstance(choices_str, (list, tuple)) or len(choices_str) < 2:
            raise ValueError(f"raw_examples[{idx}].choices must contain >= 2 options")
        gold = _validate_int(ex["gold"], f"raw_examples[{idx}].gold", min_val=0, max_val=len(choices_str) - 1)
        clean_choices = [_validate_nonempty_str(c_txt, f"raw_examples[{idx}].choices[{c_i}]") for c_i, c_txt in enumerate(choices_str)]
        c_char_lens = [max(1, len(cs)) for cs in clean_choices]

        # Joint tokenization across all choices with verified shared prompt prefix alignment!
        full_encodings = [_encode_text_strict(tokenizer, prompt_str + cs, vocab_size=opt_v_sz) for cs in clean_choices]
        cand_prefixes: List[Tuple[List[int], List[int]]] = []
        raw_pref_ids = _encode_text_strict(tokenizer, prompt_str, vocab_size=opt_v_sz)
        cand_prefixes.append((raw_pref_ids, c_char_lens))
        stripped = prompt_str.rstrip(" \t")
        if stripped and len(stripped) < len(prompt_str):
            ws_len = len(prompt_str) - len(stripped)
            stripped_pref_ids = _encode_text_strict(tokenizer, stripped, vocab_size=opt_v_sz)
            cand_prefixes.append((stripped_pref_ids, [cl + ws_len for cl in c_char_lens]))

        matched_p_ids: Optional[List[int]] = None
        matched_c_ids: Optional[List[Tuple[int, ...]]] = None
        matched_char_lens: Optional[List[int]] = None
        for p_cand, cl_cand in cand_prefixes:
            plen = len(p_cand)
            if all(len(fe) > plen and fe[:plen] == p_cand for fe in full_encodings):
                matched_p_ids = p_cand
                matched_c_ids = [tuple(fe[plen:]) for fe in full_encodings]
                matched_char_lens = cl_cand
                break

        if matched_p_ids is None or matched_c_ids is None or matched_char_lens is None:
            raise ValueError(
                f"raw_examples[{idx}] ({ex_id!r}): tokenizer merged tokens across the prompt/choice "
                "boundary without a faithful shared prompt prefix across all choices"
            )

        out.append(
            MultipleChoiceExampleV73(
                task=task,
                example_id=ex_id,
                prompt_ids=tuple(matched_p_ids),
                choice_ids_list=tuple(matched_c_ids),
                gold_choice=gold,
                choice_char_lengths=tuple(matched_char_lens),
            )
        )
    return out


@dataclass(frozen=True)
class _PrepackedMCExampleV73:
    """Device-resident prepacked MC example (0 H2D transfers inside scoring region)."""

    task: str
    example_id: str
    p_len: int
    n_choices: int
    max_c: int
    has_padding: bool
    seq_t: torch.Tensor  # [K, full_len] int64
    attention_mask: torch.Tensor  # [K, full_len] bool
    doc_t: torch.Tensor  # [K, full_len] int64
    c_mask: torch.Tensor  # [K, max_c] bool
    den_t: torch.Tensor  # [K] float64
    gold_t: torch.Tensor  # [] int64


def _prepack_mc_examples_on_device(
    examples: Sequence[MultipleChoiceExampleV73],
    *,
    vocab_size: int,
    device: torch.device,
) -> List[_PrepackedMCExampleV73]:
    """Validate EVERY MC example and stage ALL device tensors once BEFORE entering scoring loops."""
    packed: List[_PrepackedMCExampleV73] = []
    for ex in examples:
        task = _validate_nonempty_str(ex.task, "example.task")
        p_len = len(ex.prompt_ids)
        n_choices = len(ex.choice_ids_list)
        if p_len < 1:
            raise ValueError(f"Example {ex.example_id!r} requires non-empty prompt_ids (>= 1 token)")
        if n_choices < 2:
            raise ValueError(f"Example {ex.example_id!r} requires >= 2 choices")
        gold = _validate_int(ex.gold_choice, f"{ex.example_id}.gold_choice", min_val=0, max_val=n_choices - 1)
        for tok_val in ex.prompt_ids:
            _validate_int(tok_val, f"{ex.example_id}.prompt_id", min_val=0, max_val=vocab_size - 1)
        c_lens = [len(c) for c in ex.choice_ids_list]
        if any(cl < 1 for cl in c_lens):
            raise ValueError(f"Example {ex.example_id!r} contains an empty choice")
        for c_i, c_toks in enumerate(ex.choice_ids_list):
            for tok_val in c_toks:
                _validate_int(tok_val, f"{ex.example_id}.choice[{c_i}]", min_val=0, max_val=vocab_size - 1)
        if ex.choice_char_lengths is not None:
            if len(ex.choice_char_lengths) != n_choices:
                raise ValueError(f"Example {ex.example_id!r} choice_char_lengths length mismatch")
            norm_denoms = [float(_validate_int(cl, "choice_char_length", min_val=1)) for cl in ex.choice_char_lengths]
        else:
            norm_denoms = [float(cl) for cl in c_lens]

        max_c = max(c_lens)
        has_pad = any(cl < max_c for cl in c_lens)
        seq_rows = [
            list(ex.prompt_ids) + list(ex.choice_ids_list[c]) + [0] * (max_c - c_lens[c])
            for c in range(n_choices)
        ]
        attn_rows = [
            [True] * (p_len + c_lens[c]) + [False] * (max_c - c_lens[c])
            for c in range(n_choices)
        ]
        c_mask_rows = [[j < c_lens[c] for j in range(max_c)] for c in range(n_choices)]

        seq_t = torch.tensor(seq_rows, device=device, dtype=torch.int64)
        attn_t = torch.tensor(attn_rows, device=device, dtype=torch.bool)
        doc_t = torch.zeros_like(seq_t)
        c_mask = torch.tensor(c_mask_rows, device=device, dtype=torch.bool)
        den_t = torch.tensor(norm_denoms, device=device, dtype=torch.float64)
        gold_t = torch.tensor(gold, device=device, dtype=torch.int64)
        packed.append(
            _PrepackedMCExampleV73(
                task=task,
                example_id=ex.example_id,
                p_len=p_len,
                n_choices=n_choices,
                max_c=max_c,
                has_padding=has_pad,
                seq_t=seq_t,
                attention_mask=attn_t,
                doc_t=doc_t,
                c_mask=c_mask,
                den_t=den_t,
                gold_t=gold_t,
            )
        )
    return packed


@torch.no_grad()
def _score_prepacked_mc_examples_f64(
    prepacked: Sequence[_PrepackedMCExampleV73],
    *,
    teacher_hidden_fn: Callable[..., torch.Tensor],
    student_hidden_fn: Callable[..., torch.Tensor],
    t_wrap: _HeadWrapperV73,
    s_wrap: _HeadWrapperV73,
    gain_dev: Optional[torch.Tensor],
    vocab_chunk_size: int,
    tok_chunk_size: int,
    allow_full_vocab_callable: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-device centered FP64 MC scoring over prepacked examples (0 H2D transfers, 0 inner syncs)."""
    v_sz = t_wrap.vocab_size
    all_fin = t_wrap.finiteness_check(device) & s_wrap.finiteness_check(device)
    all_tgt_ok = torch.full((), True, device=device, dtype=torch.bool)
    ex_rows_dev: List[torch.Tensor] = []

    for item in prepacked:
        p_len = item.p_len
        n_choices = item.n_choices
        max_c = item.max_c
        full_len = p_len + max_c

        ht = (
            _call_hidden_fn(
                teacher_hidden_fn,
                item.seq_t,
                doc_ids=item.doc_t,
                attention_mask=item.attention_mask,
            )
            .detach()
            .to(device=device)
        )
        hs = (
            _call_hidden_fn(
                student_hidden_fn,
                item.seq_t,
                doc_ids=item.doc_t,
                attention_mask=item.attention_mask,
            )
            .detach()
            .to(device=device)
        )
        if tuple(ht.shape) != (n_choices, full_len, t_wrap.d_model):
            raise ValueError(f"Teacher MC hidden shape {tuple(ht.shape)} != ({n_choices}, {full_len}, {t_wrap.d_model})")
        if tuple(hs.shape) != (n_choices, full_len, s_wrap.d_model):
            raise ValueError(f"Student MC hidden shape {tuple(hs.shape)} != ({n_choices}, {full_len}, {s_wrap.d_model})")

        ht_span = ht[:, p_len - 1 : full_len - 1, :]
        hs_span = hs[:, p_len - 1 : full_len - 1, :]
        tgt_span = item.seq_t[:, p_len:full_len]

        n_flat = n_choices * max_c
        ht_flat = ht_span.reshape(n_flat, t_wrap.d_model)
        hs_flat = hs_span.reshape(n_flat, s_wrap.d_model)
        tgt_flat = tgt_span.reshape(n_flat)
        msk_flat = item.c_mask.reshape(n_flat)

        all_fin = (
            all_fin
            & torch.where(msk_flat.unsqueeze(-1), torch.isfinite(ht_flat), torch.ones_like(ht_flat, dtype=torch.bool)).all()
            & torch.where(msk_flat.unsqueeze(-1), torch.isfinite(hs_flat), torch.ones_like(hs_flat, dtype=torch.bool)).all()
        )
        ht_safe = torch.where(msk_flat.unsqueeze(-1), ht_flat, torch.zeros_like(ht_flat))
        hs_safe = torch.where(msk_flat.unsqueeze(-1), hs_flat, torch.zeros_like(hs_flat))
        if s_wrap.param_dtype is not None:
            hs_safe = hs_safe.to(dtype=s_wrap.param_dtype)
            all_fin = (
                all_fin
                & torch.where(msk_flat.unsqueeze(-1), torch.isfinite(hs_safe), torch.ones_like(hs_safe, dtype=torch.bool)).all()
            )
        if gain_dev is not None:
            g_dev = gain_dev.to(dtype=hs_safe.dtype)
            all_fin = all_fin & torch.isfinite(gain_dev).all() & torch.isfinite(g_dev).all()
            hs_safe = hs_safe * g_dev.unsqueeze(0)
            all_fin = (
                all_fin
                & torch.where(msk_flat.unsqueeze(-1), torch.isfinite(hs_safe), torch.ones_like(hs_safe, dtype=torch.bool)).all()
            )
            hs_safe = torch.where(msk_flat.unsqueeze(-1) & torch.isfinite(hs_safe), hs_safe, torch.zeros_like(hs_safe))

        in_rng = (tgt_flat >= 0) & (tgt_flat < v_sz)
        all_tgt_ok = all_tgt_ok & torch.where(msk_flat, in_rng, torch.ones_like(msk_flat)).all()
        tgt_safe = torch.where(msk_flat & in_rng, tgt_flat, torch.zeros_like(tgt_flat))

        logp_t_flat = torch.zeros((n_flat,), device=device, dtype=torch.float64)
        logp_s_flat = torch.zeros((n_flat,), device=device, dtype=torch.float64)
        with _no_autocast_ctx():
            for t0 in range(0, n_flat, tok_chunk_size):
                t1 = min(n_flat, t0 + tok_chunk_size)
                m_c = t1 - t0
                ht_c = ht_safe[t0:t1]
                hs_c = hs_safe[t0:t1]
                tc = tgt_safe[t0:t1]
                vc = msk_flat[t0:t1]
                max_t = torch.full((m_c,), float("-inf"), device=device, dtype=torch.float64)
                sum_t = torch.zeros((m_c,), device=device, dtype=torch.float64)
                max_s = torch.full((m_c,), float("-inf"), device=device, dtype=torch.float64)
                sum_s = torch.zeros((m_c,), device=device, dtype=torch.float64)
                zt_tgt = torch.zeros((m_c,), device=device, dtype=torch.float64)
                zs_tgt = torch.zeros((m_c,), device=device, dtype=torch.float64)
                for ids_c, zt_c, zs_c in _iter_paired_logit_chunks_f64(
                    t_wrap,
                    s_wrap,
                    ht_c,
                    hs_c,
                    vocab_chunk_size=vocab_chunk_size,
                    allow_full_vocab_callable=allow_full_vocab_callable,
                ):
                    all_fin = (
                        all_fin
                        & torch.where(vc.unsqueeze(-1), torch.isfinite(zt_c), torch.ones_like(zt_c, dtype=torch.bool)).all()
                        & torch.where(vc.unsqueeze(-1), torch.isfinite(zs_c), torch.ones_like(zs_c, dtype=torch.bool)).all()
                    )
                    zeros_c = torch.zeros_like(zt_c)
                    zt_f = torch.where(torch.isfinite(zt_c), zt_c, zeros_c)
                    zs_f = torch.where(torch.isfinite(zs_c), zs_c, zeros_c)

                    cm_t = zt_f.amax(dim=-1)
                    nm_t = torch.maximum(max_t, cm_t)
                    sum_t = sum_t * torch.exp((max_t - nm_t).clamp(max=0.0)) + torch.exp(
                        (zt_f - nm_t.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1, dtype=torch.float64)
                    max_t = nm_t

                    cm_s = zs_f.amax(dim=-1)
                    nm_s = torch.maximum(max_s, cm_s)
                    sum_s = sum_s * torch.exp((max_s - nm_s).clamp(max=0.0)) + torch.exp(
                        (zs_f - nm_s.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1, dtype=torch.float64)
                    max_s = nm_s

                    hit = ids_c.unsqueeze(0) == tc.unsqueeze(-1)
                    zt_tgt = zt_tgt + torch.where(hit, zt_f, zeros_c).sum(dim=-1, dtype=torch.float64)
                    zs_tgt = zs_tgt + torch.where(hit, zs_f, zeros_c).sum(dim=-1, dtype=torch.float64)

                # B5: centered log-probabilities avoid catastrophic cancellation at large logit offsets!
                log_sum_t = torch.log(sum_t.clamp_min(1e-300))
                log_sum_s = torch.log(sum_s.clamp_min(1e-300))
                logp_t_flat[t0:t1] = (zt_tgt - max_t) - log_sum_t
                logp_s_flat[t0:t1] = (zs_tgt - max_s) - log_sum_s

            zeros_cm = torch.zeros((n_choices, max_c), device=device, dtype=torch.float64)
            ll_t = torch.where(item.c_mask, logp_t_flat.reshape(n_choices, max_c), zeros_cm).sum(dim=-1, dtype=torch.float64)
            ll_s = torch.where(item.c_mask, logp_s_flat.reshape(n_choices, max_c), zeros_cm).sum(dim=-1, dtype=torch.float64)
            ll_t_norm = ll_t / item.den_t
            ll_s_norm = ll_s / item.den_t

            c_idx = torch.arange(n_choices, device=device, dtype=torch.int64)
            big_c = torch.full_like(c_idx, n_choices)
            pred_t = torch.where(ll_t == ll_t.amax(), c_idx, big_c).amin()
            pred_s = torch.where(ll_s == ll_s.amax(), c_idx, big_c).amin()
            pred_t_n = torch.where(ll_t_norm == ll_t_norm.amax(), c_idx, big_c).amin()
            pred_s_n = torch.where(ll_s_norm == ll_s_norm.amax(), c_idx, big_c).amin()

            gold_t = item.gold_t
            t_ok = (pred_t == gold_t).to(dtype=torch.float64)
            s_ok = (pred_s == gold_t).to(dtype=torch.float64)
            agree = (pred_t == pred_s).to(dtype=torch.float64)
            t_ok_n = (pred_t_n == gold_t).to(dtype=torch.float64)
            s_ok_n = (pred_s_n == gold_t).to(dtype=torch.float64)
            agree_n = (pred_t_n == pred_s_n).to(dtype=torch.float64)
            both_ok = t_ok * s_ok
            s_ok_t_wrong = (1.0 - t_ok) * s_ok

            lp_ct = F.log_softmax(ll_t, dim=0)
            lp_cs = F.log_softmax(ll_s, dim=0)
            p_ct = torch.exp(lp_ct)
            kl_c_raw = torch.where(p_ct > 0.0, p_ct * (lp_ct - lp_cs), torch.zeros_like(p_ct)).sum(dtype=torch.float64)
            kl_c = torch.where(torch.isfinite(kl_c_raw), kl_c_raw.clamp_min(0.0), kl_c_raw)
            all_fin = all_fin & torch.isfinite(ll_t).all() & torch.isfinite(ll_s).all() & torch.isfinite(kl_c).all()

            ex_rows_dev.append(
                torch.stack(
                    [
                        t_ok,
                        s_ok,
                        agree,
                        t_ok_n,
                        s_ok_n,
                        agree_n,
                        both_ok,
                        s_ok_t_wrong,
                        kl_c,
                        ll_t.index_select(0, gold_t.unsqueeze(0)).squeeze(0),
                        ll_s.index_select(0, gold_t.unsqueeze(0)).squeeze(0),
                    ]
                )
            )

    return all_fin, all_tgt_ok, torch.stack(ex_rows_dev, dim=0)


@torch.no_grad()
def evaluate_downstream_mc_v73(
    examples: Sequence[MultipleChoiceExampleV73],
    *,
    teacher_hidden_fn: Callable[..., torch.Tensor],
    student_hidden_fn: Callable[..., torch.Tensor],
    teacher_head: Any,
    student_head: Any,
    teacher_bias: Optional[torch.Tensor] = None,
    student_bias: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
    d_model_teacher: Optional[int] = None,
    d_model_student: Optional[int] = None,
    student_terminal_gain: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    allow_full_vocab_callable: bool = False,
    path_label: str = "fast",
    device: Optional[Union[torch.device, str]] = None,
) -> Dict[str, Any]:
    """Zero-dependency chunked multiple-choice log-likelihood harness reporting task accuracy AND teacher agreement.

    Prepacks all example tensors and metadata onto the target device once before scoring, batches
    all ``K`` choices of each example into one forward pass (passing ``attention_mask`` whenever the
    hidden callback accepts it), computes centered FP64 conditional log-likelihoods with 0 ``[M, V]``
    OOM on chunk-safe heads and 1 single terminal host readout.
    """
    if isinstance(examples, (str, bytes)) or len(examples) == 0:
        raise ValueError("examples must be a non-empty sequence of MultipleChoiceExampleV73")
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    allow_full_cb = _validate_bool(allow_full_vocab_callable, "allow_full_vocab_callable")
    p_lbl = _validate_nonempty_str(path_label, "path_label")

    t_wrap = _HeadWrapperV73(teacher_head, bias=teacher_bias, vocab_size=vocab_size, d_model=d_model_teacher)
    s_wrap = _HeadWrapperV73(student_head, bias=student_bias, vocab_size=vocab_size, d_model=d_model_student)
    if t_wrap.vocab_size != s_wrap.vocab_size:
        raise ValueError(f"Teacher vocab_size={t_wrap.vocab_size} != student vocab_size={s_wrap.vocab_size}")
    used_full_cb = _validate_head_chunking_contract(
        t_wrap, s_wrap, vocab_chunk_size=v_chunk, allow_full_vocab_callable=allow_full_cb
    )
    _validate_terminal_gain(student_terminal_gain, s_wrap.d_model)
    dev = _resolve_eval_device(t_wrap, s_wrap, device)
    gain_dev = None if student_terminal_gain is None else student_terminal_gain.detach().to(device=dev)

    # Stage 1: Validate & prepack all example tensors onto target device BEFORE scoring loop!
    prepacked = _prepack_mc_examples_on_device(examples, vocab_size=t_wrap.vocab_size, device=dev)

    # Stage 2: Pure-device scoring (0 H2D transfers, 0 inner syncs!)
    all_fin, all_tgt_ok, rows_dev = _score_prepacked_mc_examples_f64(
        prepacked,
        teacher_hidden_fn=teacher_hidden_fn,
        student_hidden_fn=student_hidden_fn,
        t_wrap=t_wrap,
        s_wrap=s_wrap,
        gain_dev=gain_dev,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=t_chunk,
        allow_full_vocab_callable=allow_full_cb,
        device=dev,
    )

    # ONE single batched host readout across status flags + all examples (0 inner-loop syncs!)
    n_cols = 11
    flat_host: List[float] = torch.cat(
        (
            torch.stack((all_fin.to(dtype=torch.float64), all_tgt_ok.to(dtype=torch.float64))),
            rows_dev.reshape(-1),
        )
    ).tolist()
    if flat_host[0] <= 0.5:
        raise ValueError("Non-finite weights, hidden states, or logits in evaluate_downstream_mc_v73")
    if flat_host[1] <= 0.5:
        raise ValueError("Out-of-range choice token IDs in evaluate_downstream_mc_v73")
    if not all(math.isfinite(float(x)) for x in flat_host[2:]):
        raise ValueError("Non-finite per-example MC metric values in evaluate_downstream_mc_v73")
    rows_host: List[List[float]] = [
        flat_host[2 + i * n_cols : 2 + (i + 1) * n_cols] for i in range(len(examples))
    ]

    def _agg_mc(rows: List[List[float]]) -> Dict[str, Any]:
        n = float(len(rows))
        t_sum = math.fsum(r[0] for r in rows)
        s_sum = math.fsum(r[1] for r in rows)
        t_n_sum = math.fsum(r[3] for r in rows)
        s_n_sum = math.fsum(r[4] for r in rows)
        both_sum = math.fsum(r[6] for r in rows)
        s_when_t_wrong_sum = math.fsum(r[7] for r in rows)
        t_wrong_sum = n - t_sum

        def _req_mc_mean(col_idx: int, name_m: str) -> float:
            mv = _safe_scaled_mean([r[col_idx] for r in rows])
            if mv is None or not math.isfinite(mv):
                raise ValueError(f"Overflowed or non-finite aggregated MC metric {name_m}")
            return mv

        out_m = {
            "n_examples": len(rows),
            "teacher_acc": t_sum / n,
            "student_acc": s_sum / n,
            "acc_delta": (s_sum - t_sum) / n,
            "teacher_acc_norm": t_n_sum / n,
            "student_acc_norm": s_n_sum / n,
            "acc_norm_delta": (s_n_sum - t_n_sum) / n,
            "teacher_student_choice_agreement": _req_mc_mean(2, "teacher_student_choice_agreement"),
            "teacher_student_choice_agreement_norm": _req_mc_mean(5, "teacher_student_choice_agreement_norm"),
            "retained_correct_rate": (both_sum / t_sum) if t_sum > 0.0 else None,
            "student_correct_when_teacher_wrong": (s_when_t_wrong_sum / t_wrong_sum) if t_wrong_sum > 0.0 else None,
            "choice_distribution_kl": _req_mc_mean(8, "choice_distribution_kl"),
            "mean_gold_logprob_teacher": _req_mc_mean(9, "mean_gold_logprob_teacher"),
            "mean_gold_logprob_student": _req_mc_mean(10, "mean_gold_logprob_student"),
        }
        for k_m, v_m in out_m.items():
            if isinstance(v_m, float) and not math.isfinite(v_m):
                raise ValueError(f"Non-finite aggregated MC metric {k_m}={v_m!r}")
        return out_m

    by_task: Dict[str, List[List[float]]] = {}
    for ex, rv in zip(examples, rows_host):
        by_task.setdefault(ex.task, []).append(rv)

    result = {
        "path_label": p_lbl,
        "used_full_vocab_callable_fallback": bool(used_full_cb),
        "n_examples": len(examples),
        "tasks": sorted(by_task.keys()),
        "per_task": {k: _agg_mc(v) for k, v in sorted(by_task.items())},
        "overall": _agg_mc(rows_host),
    }
    assert_strict_rfc8259_json(result)
    return result


def _validate_cli_token(val: Any, name: str) -> str:
    s = _validate_nonempty_str(val, name)
    if s.startswith("-"):
        raise ValueError(f"{name}={s!r} must not start with '-' (CLI option injection guard)")
    if not _SAFE_CLI_TOKEN_RE.fullmatch(s):
        raise ValueError(f"Unsafe characters in {name}={s!r}; expected match for {_SAFE_CLI_TOKEN_RE.pattern}")
    return s


def _validate_cli_path(val: Union[str, Path], name: str) -> Path:
    if isinstance(val, Path):
        s = str(val)
    elif isinstance(val, str):
        s = val
    else:
        raise TypeError(f"{name} must be str or Path, got {type(val).__name__}")
    s = _validate_nonempty_str(s, name)
    if s.startswith("-") or _FORBIDDEN_PATH_CHARS_RE.search(s):
        raise ValueError(f"Unsafe or option-like path in {name}={s!r}")
    p = Path(s)
    norm_s = str(p)
    # B13: validate the FINAL normalized serialized path so "./-report" -> "-report" cannot bypass guard!
    if not norm_s.strip() or norm_s.startswith("-") or _FORBIDDEN_PATH_CHARS_RE.search(norm_s):
        raise ValueError(f"Normalized {name}={norm_s!r} (from {s!r}) is empty, starts with '-', or has unsafe chars")
    return p


def _recover_lmeval_run_result(run_dir: Path, *, expected_stem: Optional[str] = None) -> Tuple[Path, Dict[str, Any]]:
    """Recover the unique JSON result artifact written inside a fresh per-invocation ``run_dir``."""
    all_json = sorted(
        (p for p in run_dir.rglob("*.json") if p.is_file()),
        key=lambda p: (p.stat().st_mtime_ns, str(p)),
    )
    if not all_json:
        raise RuntimeError(f"lm_eval completed with exit code 0 but wrote no JSON result files under {run_dir}")

    # Prefer files matching expected_stem* or results* (lm-eval 0.4.x writes <stem>_<ts>.json or results_<ts>.json)
    preferred: List[Path] = []
    for p in all_json:
        st = p.stem
        if expected_stem is not None and (st == expected_stem or st.startswith(expected_stem + "_")):
            preferred.append(p)
        elif st == "results" or st.startswith("results_"):
            preferred.append(p)
    candidates = preferred if preferred else all_json

    valid_docs: List[Tuple[Path, Dict[str, Any]]] = []
    last_err: Optional[Exception] = None
    for cand in reversed(candidates):
        try:
            with open(cand, "r", encoding="utf-8") as fh:
                parsed = json.load(fh)
        except Exception as exc:
            last_err = exc
            continue
        if not isinstance(parsed, dict):
            last_err = ValueError(f"lm_eval JSON artifact {cand} must be a JSON object, got {type(parsed).__name__}")
            continue
        if "results" not in parsed or not isinstance(parsed["results"], Mapping):
            last_err = ValueError(f"lm_eval JSON artifact {cand} missing required 'results' mapping")
            continue
        assert_strict_rfc8259_json(parsed, path="$.lmeval.results")
        valid_docs.append((cand, parsed))

    if not valid_docs:
        raise RuntimeError(f"Failed to recover a valid lm_eval results JSON object under {run_dir}: {last_err}")
    if len(valid_docs) > 1:
        raise RuntimeError(
            f"Ambiguous multiple lm_eval result artifacts written in single run directory {run_dir}: "
            f"{[str(p) for p, _ in valid_docs]}"
        )
    return valid_docs[0]


def run_lmeval_cli_v73(
    *,
    model: str = "hf",
    model_args: str,
    tasks: Sequence[str] = ("piqa", "hellaswag", "arc_easy", "winogrande"),
    batch_size: Union[int, str] = "auto",
    output_path: Optional[Union[str, Path]] = None,
    seed: int = 42,
    limit: Optional[int] = None,
    device: Optional[str] = None,
    dry_run: bool = True,
    timeout_seconds: int = 3600,
) -> Dict[str, Any]:
    """Validated optional ``lm-eval`` CLI adapter (pure argv, zero ``shell=True``).

    When ``dry_run=True``, validates all flags (including final normalized path & strict batch_size
    grammar) and returns the exact reproducible command without spawning a subprocess.
    When ``dry_run=False``, executes ``lm_eval`` inside a unique per-invocation output directory so
    pre-existing artifacts can NEVER be returned, supports timestamped filenames (``<stem>_<ts>.json``
    and ``results_<ts>.json``), requires a valid ``{"results": {...}}`` RFC-8259 JSON object, and
    raises on missing/malformed output or timeout.
    """
    m_name = _validate_cli_token(model, "model")
    m_args = _validate_cli_token(model_args, "model_args")
    if isinstance(tasks, (str, bytes)):
        raise TypeError("tasks must be a sequence of task name strings, not a bare str/bytes")
    if len(tasks) == 0:
        raise ValueError("tasks must be non-empty")
    clean_tasks = [_validate_cli_token(t, f"tasks[{i}]") for i, t in enumerate(tasks)]
    if isinstance(batch_size, int) and not isinstance(batch_size, bool):
        bs_str = str(_validate_int(batch_size, "batch_size", min_val=1))
    else:
        bs_raw = _validate_cli_token(batch_size, "batch_size")
        if not _SAFE_LMEVAL_BATCH_SIZE_RE.fullmatch(bs_raw):
            raise ValueError(
                f"batch_size={bs_raw!r} must be 'auto', 'auto:<pos_int>', or a positive integer string"
            )
        bs_str = bs_raw
    seed_i = _validate_int(seed, "seed", min_val=0)
    dry = _validate_bool(dry_run, "dry_run")
    t_sec = _validate_int(timeout_seconds, "timeout_seconds", min_val=1)

    exe = shutil.which("lm_eval")
    spec = importlib.util.find_spec("lm_eval")
    installed = (exe is not None) or (spec is not None)
    cmd_prefix = [exe] if exe is not None else [sys.executable, "-m", "lm_eval"]
    base_argv: List[str] = [
        *cmd_prefix,
        "--model",
        m_name,
        "--model_args",
        m_args,
        "--tasks",
        ",".join(clean_tasks),
        "--batch_size",
        bs_str,
        "--seed",
        str(seed_i),
    ]
    if device is not None:
        base_argv.extend(["--device", _validate_cli_token(device, "device")])
    if limit is not None:
        base_argv.extend(["--limit", str(_validate_int(limit, "limit", min_val=1))])

    out_req: Optional[Path] = None
    if output_path is not None:
        out_req = _validate_cli_path(output_path, "output_path")

    if dry:
        dry_argv = list(base_argv)
        if out_req is not None:
            dry_argv.extend(["--output_path", str(out_req)])
        return {
            "status": "dry_run",
            "lm_eval_installed": bool(installed),
            "argv": dry_argv,
            "tasks": clean_tasks,
            "results": None,
        }
    if not installed:
        raise RuntimeError(
            "lm_eval is not installed in the current Python environment; install `lm-eval` or pass dry_run=True"
        )

    # B12: Isolate EVERY live invocation in a brand-new unique run directory so stale files can NEVER match!
    run_id = uuid.uuid4().hex[:12]
    cleanup_dir: Optional[Path] = None
    expected_stem: Optional[str] = None
    copy_to_file: Optional[Path] = None
    if out_req is None:
        run_dir = Path(tempfile.mkdtemp(prefix=f"lmeval_run_{run_id}_"))
        cleanup_dir = run_dir
        cli_out_arg = run_dir
    elif out_req.suffix.lower() == ".json":
        out_req.parent.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix=f".lmeval_run_{run_id}_", dir=str(out_req.parent)))
        cleanup_dir = run_dir
        cli_out_arg = run_dir / out_req.name
        expected_stem = out_req.stem
        copy_to_file = out_req
    else:
        out_req.mkdir(parents=True, exist_ok=True)
        run_dir = out_req / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=False)
        cli_out_arg = run_dir

    cli_out_norm = _validate_cli_path(cli_out_arg, "cli_output_path")
    live_argv = [*base_argv, "--output_path", str(cli_out_norm)]

    try:
        try:
            proc = subprocess.run(live_argv, capture_output=True, text=True, timeout=t_sec, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"lm_eval timed out after {t_sec}s (argv={live_argv})") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"lm_eval exited with code {proc.returncode}: {proc.stderr[-1000:]}")
        artifact_path, parsed_results = _recover_lmeval_run_result(run_dir, expected_stem=expected_stem)
        reported_artifact: Optional[str]
        if copy_to_file is not None:
            save_json_atomic(copy_to_file, parsed_results)
            reported_artifact = str(copy_to_file)
        elif cleanup_dir is not None:
            reported_artifact = None
        else:
            reported_artifact = str(artifact_path)
    finally:
        if cleanup_dir is not None and cleanup_dir.exists():
            shutil.rmtree(cleanup_dir, ignore_errors=True)

    result = {
        "status": "completed",
        "lm_eval_installed": True,
        "argv": live_argv,
        "tasks": clean_tasks,
        "result_artifact_path": reported_artifact,
        "results": parsed_results,
    }
    assert_strict_rfc8259_json(result)
    return result


def evaluate_downstream_mc_and_lmeval_v73(
    *,
    mc_examples: Optional[Sequence[MultipleChoiceExampleV73]] = None,
    teacher_hidden_fn: Optional[Callable[..., torch.Tensor]] = None,
    student_hidden_fn: Optional[Callable[..., torch.Tensor]] = None,
    teacher_head: Any = None,
    student_head: Any = None,
    teacher_bias: Optional[torch.Tensor] = None,
    student_bias: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
    d_model_teacher: Optional[int] = None,
    d_model_student: Optional[int] = None,
    student_terminal_gain: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    allow_full_vocab_callable: bool = False,
    lmeval_config: Optional[Mapping[str, Any]] = None,
    path_label: str = "fast",
    device: Optional[Union[torch.device, str]] = None,
) -> Dict[str, Any]:
    """Combined downstream capability wrapper running built-in MC scoring + optional ``lm-eval`` adapter."""
    if mc_examples is None and lmeval_config is None:
        raise ValueError("Supply at least one of mc_examples or lmeval_config")
    out: Dict[str, Any] = {"path_label": _validate_nonempty_str(path_label, "path_label")}
    if mc_examples is not None:
        if teacher_hidden_fn is None or student_hidden_fn is None or teacher_head is None or student_head is None:
            raise ValueError("mc_examples requires teacher_hidden_fn, student_hidden_fn, teacher_head, and student_head")
        out["builtin_mc"] = evaluate_downstream_mc_v73(
            mc_examples,
            teacher_hidden_fn=teacher_hidden_fn,
            student_hidden_fn=student_hidden_fn,
            teacher_head=teacher_head,
            student_head=student_head,
            teacher_bias=teacher_bias,
            student_bias=student_bias,
            vocab_size=vocab_size,
            d_model_teacher=d_model_teacher,
            d_model_student=d_model_student,
            student_terminal_gain=student_terminal_gain,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=tok_chunk_size,
            allow_full_vocab_callable=allow_full_vocab_callable,
            path_label=path_label,
            device=device,
        )
    else:
        out["builtin_mc"] = None

    if lmeval_config is not None:
        out["lmeval"] = run_lmeval_cli_v73(**dict(lmeval_config))
    else:
        out["lmeval"] = None
    assert_strict_rfc8259_json(out)
    return out


# =============================================================================
# 6. Unified Suite Orchestrator
# =============================================================================


def run_full_eval_suite_v73(
    *,
    teacher_head: Any,
    student_head: Any,
    teacher_hidden_fn: Optional[Callable[..., torch.Tensor]] = None,
    student_hidden_fn: Optional[Callable[..., torch.Tensor]] = None,
    teacher_bias: Optional[torch.Tensor] = None,
    student_bias: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
    d_model_teacher: Optional[int] = None,
    d_model_student: Optional[int] = None,
    student_terminal_gain: Optional[torch.Tensor] = None,
    domain_batches: Optional[Mapping[str, Iterable[Any]]] = None,
    niah_probes: Optional[Sequence[NIAHProbeV73]] = None,
    mc_examples: Optional[Sequence[MultipleChoiceExampleV73]] = None,
    lmeval_config: Optional[Mapping[str, Any]] = None,
    datasets: Sequence[Union[DatasetProvenanceV73, Mapping[str, Any]]] = (),
    teacher_config: Any = None,
    student_config: Any = None,
    seeds: Optional[Mapping[str, int]] = None,
    shift_labels: bool = False,
    ignore_index: int = -100,
    temperature: float = 1.0,
    niah_autoregressive: bool = False,
    niah_batch_size: int = 1,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    allow_full_vocab_callable: bool = False,
    path_label: str = "fast",
    device: Optional[Union[torch.device, str]] = None,
    output_json_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run all requested Chord v7.3 evaluation pillars and stamp with consistent device provenance + RFC-8259 JSON."""
    if domain_batches is None and niah_probes is None and mc_examples is None and lmeval_config is None:
        raise ValueError("Supply at least one evaluation workload (domain_batches, niah_probes, mc_examples, or lmeval_config)")

    # B1: Resolve effective evaluation device ONCE from heads/request before stamping provenance!
    t_wrap = _HeadWrapperV73(teacher_head, bias=teacher_bias, vocab_size=vocab_size, d_model=d_model_teacher)
    s_wrap = _HeadWrapperV73(student_head, bias=student_bias, vocab_size=vocab_size, d_model=d_model_student)
    if t_wrap.vocab_size != s_wrap.vocab_size:
        raise ValueError(f"Teacher vocab_size={t_wrap.vocab_size} != student vocab_size={s_wrap.vocab_size}")
    eff_device = _resolve_eval_device(t_wrap, s_wrap, device)

    provenance = build_provenance_metadata(
        device=eff_device,
        datasets=datasets,
        teacher_config=teacher_config,
        student_config=student_config,
        seeds=seeds,
        student_path_label=path_label,
    )
    report: Dict[str, Any] = {
        "provenance": provenance,
        "multidomain_kl_ppl": None,
        "niah_retrieval": None,
        "downstream": None,
    }
    if domain_batches is not None:
        report["multidomain_kl_ppl"] = evaluate_multidomain_kl_ppl_v73(
            domain_batches,
            teacher_head=teacher_head,
            student_head=student_head,
            teacher_hidden_fn=teacher_hidden_fn,
            student_hidden_fn=student_hidden_fn,
            teacher_bias=teacher_bias,
            student_bias=student_bias,
            vocab_size=vocab_size,
            d_model_teacher=d_model_teacher,
            d_model_student=d_model_student,
            student_terminal_gain=student_terminal_gain,
            shift_labels=shift_labels,
            ignore_index=ignore_index,
            temperature=temperature,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=tok_chunk_size,
            allow_full_vocab_callable=allow_full_vocab_callable,
            path_label=path_label,
            device=eff_device,
        )
    if niah_probes is not None:
        if teacher_hidden_fn is None or student_hidden_fn is None:
            raise ValueError("niah_probes requires teacher_hidden_fn and student_hidden_fn")
        report["niah_retrieval"] = evaluate_niah_suite_v73(
            niah_probes,
            teacher_hidden_fn=teacher_hidden_fn,
            student_hidden_fn=student_hidden_fn,
            teacher_head=teacher_head,
            student_head=student_head,
            teacher_bias=teacher_bias,
            student_bias=student_bias,
            vocab_size=vocab_size,
            d_model_teacher=d_model_teacher,
            d_model_student=d_model_student,
            student_terminal_gain=student_terminal_gain,
            autoregressive=niah_autoregressive,
            batch_size=niah_batch_size,
            vocab_chunk_size=vocab_chunk_size,
            allow_full_vocab_callable=allow_full_vocab_callable,
            path_label=path_label,
            device=eff_device,
        )
    if mc_examples is not None or lmeval_config is not None:
        report["downstream"] = evaluate_downstream_mc_and_lmeval_v73(
            mc_examples=mc_examples,
            teacher_hidden_fn=teacher_hidden_fn,
            student_hidden_fn=student_hidden_fn,
            teacher_head=teacher_head,
            student_head=student_head,
            teacher_bias=teacher_bias,
            student_bias=student_bias,
            vocab_size=vocab_size,
            d_model_teacher=d_model_teacher,
            d_model_student=d_model_student,
            student_terminal_gain=student_terminal_gain,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=tok_chunk_size,
            allow_full_vocab_callable=allow_full_vocab_callable,
            lmeval_config=lmeval_config,
            path_label=path_label,
            device=eff_device,
        )

    assert_strict_rfc8259_json(report)
    if output_json_path is not None:
        save_json_atomic(output_json_path, report)
    return report


# =============================================================================
# 7. Comprehensive CPU Self-Test & #666 GPU Purity Verification
# =============================================================================


def _dense_kl_ppl_oracle(
    ht: torch.Tensor,
    hs: torch.Tensor,
    wt: torch.Tensor,
    ws: torch.Tensor,
    tgt: torch.Tensor,
    val_mask: torch.Tensor,
    *,
    bt: Optional[torch.Tensor] = None,
    bs: Optional[torch.Tensor] = None,
    gain: Optional[torch.Tensor] = None,
    temp: float = 1.0,
) -> Dict[str, float]:
    """Independent dense FP64 oracle for verifying chunked multi-domain parity to < 1e-12.

    NLL is always evaluated on unscaled (``T = 1.0``) logits while KL & CE use ``temp``.
    """
    hs_u = hs if gain is None else (hs * gain.unsqueeze(0))
    zt_raw = ht.double() @ wt.double().T
    zs_raw = hs_u.double() @ ws.double().T
    if bt is not None:
        zt_raw = zt_raw + bt.double().unsqueeze(0)
    if bs is not None:
        zs_raw = zs_raw + bs.double().unsqueeze(0)
    lpt_raw = F.log_softmax(zt_raw, dim=-1)
    lps_raw = F.log_softmax(zs_raw, dim=-1)
    lpt_tmp = F.log_softmax(zt_raw / temp, dim=-1)
    lps_tmp = F.log_softmax(zs_raw / temp, dim=-1)
    pt_tmp = torch.exp(lpt_tmp)
    v_idx = val_mask.reshape(-1)
    t_v = tgt.reshape(-1)[v_idx]
    lpt_rv = lpt_raw.reshape(-1, wt.shape[0])[v_idx]
    lps_rv = lps_raw.reshape(-1, ws.shape[0])[v_idx]
    lpt_tv = lpt_tmp.reshape(-1, wt.shape[0])[v_idx]
    lps_tv = lps_tmp.reshape(-1, ws.shape[0])[v_idx]
    pt_tv = pt_tmp.reshape(-1, wt.shape[0])[v_idx]
    rows = torch.arange(int(t_v.shape[0]), dtype=torch.int64)
    nll_t = float((-lpt_rv[rows, t_v]).mean().item())
    nll_s = float((-lps_rv[rows, t_v]).mean().item())
    kl = float((pt_tv * (lpt_tv - lps_tv)).sum(dim=-1).clamp_min(0.0).mean().item())
    ce = float((-pt_tv * lps_tv).sum(dim=-1).mean().item())
    arg_t = lpt_rv.argmax(dim=-1)
    arg_s = lps_rv.argmax(dim=-1)
    agree = float((arg_t == arg_s).double().mean().item())
    t_acc = float((arg_t == t_v).double().mean().item())
    s_acc = float((arg_s == t_v).double().mean().item())
    return {
        "teacher_nll": nll_t,
        "student_nll": nll_s,
        "kl_t_to_s": kl,
        "ce_t_to_s": ce,
        "top1_agreement": agree,
        "teacher_top1_acc": t_acc,
        "student_top1_acc": s_acc,
    }


def run_self_test() -> Dict[str, Any]:
    """Comprehensive CPU self-test covering provenance, 5-domain KL/PPL, NIAH, MC, & #666 purity."""
    from torch.utils._python_dispatch import TorchDispatchMode

    gen = torch.Generator().manual_seed(2026)

    # 1. Provenance metadata & strict RFC-8259 JSON atomic serialization
    ds_prov = [
        DatasetProvenanceV73(name="synthetic_eval", split="test", domain=dom, token_count=200_000, n_docs=50)
        for dom in CANONICAL_EVAL_DOMAINS_V73
    ]
    prov = build_provenance_metadata(
        device="cpu",
        datasets=ds_prov,
        teacher_config={"model": "Qwen3.5-0.8B", "params": 752_393_024},
        student_config={"model": "Chord-v7.3-Flagship", "params": 601_856_832},
        seeds={"eval": 2026, "niah": 42},
        student_path_label="certified",
    )
    assert prov["schema_version"] == EVAL_SUITE_SCHEMA_VERSION_V73
    assert prov["evaluation_config"]["total_declared_dataset_tokens"] == 1_000_000
    assert prov["evaluation_config"]["student_path_label"] == "certified"
    assert isinstance(prov["evaluation_config"]["teacher_config_sha256"], str)
    assert len(prov["evaluation_config"]["teacher_config_sha256"]) == 64
    assert "eval_suite_v73.py" in prov["dependency_sha256"]
    assert "chord_v70_macroblock.py" in prov["dependency_sha256"]
    for _mb_sub in ("__init__.py", "config_and_norms.py", "delta_net.py", "grouped_paged.py", "model.py", "selftest.py"):
        assert f"macroblock_v73/{_mb_sub}" in prov["dependency_sha256"]
    assert_strict_rfc8259_json(prov)
    with tempfile.TemporaryDirectory() as tmpd:
        out_p = Path(tmpd) / "prov.json"
        sha_saved = save_json_atomic(out_p, prov)
        assert len(sha_saved) == 64 and out_p.is_file()
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert loaded["schema_version"] == EVAL_SUITE_SCHEMA_VERSION_V73
    for bad_obj in ({"x": float("nan")}, {"x": float("inf")}, {"x": float("-inf")}, {1: "non_str_key"}):
        rejected = False
        try:
            dump_strict_json(bad_obj)
        except (ValueError, TypeError):
            rejected = True
        assert rejected, f"Strict RFC-8259 JSON failed to reject {bad_obj!r}"
    assert safe_exp_ppl(1000.0) == (None, True)
    assert safe_exp_ppl(float("nan")) == (None, True)

    # 2. Multi-domain 5-domain KL & PPL parity (< 1e-12 vs dense FP64 oracle)
    #    Exercises BOTH standard nn.Linear AND cleared two-tier TiedHeadTailVocabV73 + doc_ids shift + tie breaking!
    v_sz, d_m = 97, 16
    t_lin = nn.Linear(d_m, v_sz, bias=True, dtype=torch.float64)
    s_lin = nn.Linear(d_m, v_sz, bias=True, dtype=torch.float64)
    with torch.no_grad():
        t_lin.weight.copy_(torch.randn((v_sz, d_m), generator=gen, dtype=torch.float64) * 0.25)
        t_lin.bias.copy_(torch.randn((v_sz,), generator=gen, dtype=torch.float64) * 0.1)
        s_lin.weight.copy_(t_lin.weight + torch.randn((v_sz, d_m), generator=gen, dtype=torch.float64) * 0.03)
        s_lin.bias.copy_(t_lin.bias + torch.randn((v_sz,), generator=gen, dtype=torch.float64) * 0.02)
    gain_vec = torch.ones((d_m,), dtype=torch.float64) + torch.randn((d_m,), generator=gen, dtype=torch.float64) * 0.05

    dom_data: Dict[str, List[EvalBatchV73]] = {}
    all_ht_ref: List[torch.Tensor] = []
    all_hs_ref: List[torch.Tensor] = []
    all_tgt_ref: List[torch.Tensor] = []
    all_val_ref: List[torch.Tensor] = []
    for d_idx, dom in enumerate(CANONICAL_EVAL_DOMAINS_V73):
        b_list: List[EvalBatchV73] = []
        for _b in range(2):
            ht_b = torch.randn((2, 10, d_m), generator=gen, dtype=torch.float64)
            hs_b = ht_b + torch.randn((2, 10, d_m), generator=gen, dtype=torch.float64) * (0.04 + 0.01 * d_idx)
            tgt_b = torch.randint(0, v_sz, (2, 10), generator=gen, dtype=torch.int64)
            doc_b = torch.tensor(
                [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]],
                dtype=torch.int64,
            )
            msk_b = torch.ones((2, 10), dtype=torch.bool)
            tgt_b[0, 2] = -100  # ignore_index
            msk_b[1, 7] = False  # explicit mask
            # Inject NaN into an IGNORED position's hidden state to prove 0 * NaN isolation!
            ht_b_with_ign_nan = ht_b.clone()
            ht_b_with_ign_nan[0, 1, 0] = float("nan")  # predicts tgt_b[0, 2] == -100!
            b_list.append(
                EvalBatchV73(h_teacher=ht_b_with_ign_nan, h_student=hs_b, target_ids=tgt_b, doc_ids=doc_b, mask=msk_b)
            )
            val_sh = (tgt_b[:, 1:] != -100) & (doc_b[:, :-1] == doc_b[:, 1:]) & msk_b[:, 1:]
            all_ht_ref.append(ht_b[:, :-1, :].reshape(-1, d_m))
            all_hs_ref.append(hs_b[:, :-1, :].reshape(-1, d_m))
            all_tgt_ref.append(tgt_b[:, 1:].reshape(-1))
            all_val_ref.append(val_sh.reshape(-1))
        dom_data[dom] = b_list

    res_lin = evaluate_multidomain_kl_ppl_v73(
        dom_data,
        teacher_head=t_lin,
        student_head=s_lin,
        student_terminal_gain=gain_vec,
        shift_labels=True,
        ignore_index=-100,
        temperature=1.25,
        vocab_chunk_size=19,
        tok_chunk_size=7,
        path_label="certified",
    )
    oracle_lin = _dense_kl_ppl_oracle(
        torch.cat(all_ht_ref, dim=0),
        torch.cat(all_hs_ref, dim=0),
        t_lin.weight,
        s_lin.weight,
        torch.cat(all_tgt_ref, dim=0),
        torch.cat(all_val_ref, dim=0),
        bt=t_lin.bias,
        bs=s_lin.bias,
        gain=gain_vec,
        temp=1.25,
    )
    max_lin_err = max(
        abs(res_lin["aggregate"][k] - oracle_lin[k])
        for k in ("teacher_nll", "student_nll", "kl_t_to_s", "ce_t_to_s", "top1_agreement", "teacher_top1_acc", "student_top1_acc")
    )
    assert max_lin_err < 1e-12, f"Chunked linear KL/PPL parity error too high: {max_lin_err}"
    assert res_lin["missing_canonical_domains"] == []
    agg_l = res_lin["aggregate"]
    expected_rel = 100.0 * (agg_l["student_ppl"] - agg_l["teacher_ppl"]) / agg_l["teacher_ppl"]
    assert abs(agg_l["rel_ppl_delta_pct"] - expected_rel) < 1e-11

    # 2b. Cleared TiedHeadTailVocabV73 integration + exact smallest-original-ID tie-breaking!
    v70_dir_str = str(Path(__file__).resolve().parent)
    if v70_dir_str not in sys.path:
        sys.path.insert(0, v70_dir_str)
    import vocab_compression_v73 as vc73

    perm_nt = torch.randperm(v_sz, generator=gen, dtype=torch.int64)
    tied_head = vc73.TiedHeadTailVocabV73(
        v_sz, d_m, v_head=21, r_mid=8, v_mid=37, r_far=4, perm=perm_nt, bias=True, dtype=torch.float64
    )
    with torch.no_grad():
        tied_head.e_head.copy_(torch.randn((21, d_m), generator=gen, dtype=torch.float64) * 0.25)
        tied_head.b_tail.copy_(torch.randn((d_m, 8), generator=gen, dtype=torch.float64) * 0.25)
        tied_head.u_mid.copy_(torch.randn((37, 8), generator=gen, dtype=torch.float64) * 0.25)
        tied_head.u_far.copy_(torch.randn((v_sz - 58, 4), generator=gen, dtype=torch.float64) * 0.25)
        assert tied_head.bias is not None
        tied_head.bias.copy_(torch.randn((v_sz,), generator=gen, dtype=torch.float64) * 0.1)
    ws_tied_dense = tied_head.reconstruct_dense(dtype=torch.float64)

    res_tied = evaluate_multidomain_kl_ppl_v73(
        dom_data,
        teacher_head=t_lin,
        student_head=tied_head,
        student_terminal_gain=gain_vec,
        shift_labels=True,
        ignore_index=-100,
        temperature=1.25,
        vocab_chunk_size=19,
        tok_chunk_size=7,
        path_label="fast",
    )
    oracle_tied = _dense_kl_ppl_oracle(
        torch.cat(all_ht_ref, dim=0),
        torch.cat(all_hs_ref, dim=0),
        t_lin.weight,
        ws_tied_dense,
        torch.cat(all_tgt_ref, dim=0),
        torch.cat(all_val_ref, dim=0),
        bt=t_lin.bias,
        bs=tied_head.bias,
        gain=gain_vec,
        temp=1.25,
    )
    max_tied_err = max(
        abs(res_tied["aggregate"][k] - oracle_tied[k])
        for k in ("teacher_nll", "student_nll", "kl_t_to_s", "ce_t_to_s", "top1_agreement", "teacher_top1_acc", "student_top1_acc")
    )
    assert max_tied_err < 1e-12, f"Chunked TiedHeadTailVocabV73 parity error too high: {max_tied_err}"

    # Direct parity cross-check against cleared vocab_compression_v73.chunked_vocab_kl_and_nll at T=1.25!
    vc_ref = vc73.chunked_vocab_kl_and_nll(
        tied_head,
        torch.cat(all_ht_ref, dim=0),
        t_lin.weight,
        torch.cat(all_hs_ref, dim=0),
        b_teacher=t_lin.bias,
        target_ids=torch.cat(all_tgt_ref, dim=0),
        mask=torch.cat(all_val_ref, dim=0),
        temperature=1.25,
        vocab_chunk_size=19,
        tok_chunk_size=7,
        terminal_gain=gain_vec,
    )
    assert abs(res_tied["aggregate"]["student_nll"] - vc_ref["nll"]) < 1e-12
    assert abs(res_tied["aggregate"]["kl_t_to_s"] - vc_ref["kl_T_to_S"]) < 1e-12
    assert abs(res_tied["aggregate"]["ce_t_to_s"] - vc_ref["ce_T_to_S"]) < 1e-12
    assert abs(res_tied["aggregate"]["top1_agreement"] - vc_ref["top1_agreement"]) < 1e-12

    # Verify exact smallest-original-ID tie-breaking on deliberately identical logits under shuffled perm!
    zero_t_w = torch.zeros((v_sz, d_m), dtype=torch.float64)
    zero_tied = vc73.TiedHeadTailVocabV73(v_sz, d_m, v_head=21, r_mid=4, perm=perm_nt, bias=False, dtype=torch.float64)
    with torch.no_grad():
        zero_tied.e_head.zero_()
        zero_tied.b_tail.zero_()
        zero_tied.u_mid.zero_()
    tie_res = evaluate_multidomain_kl_ppl_v73(
        {"tie": [EvalBatchV73(h_teacher=torch.ones((1, 4, d_m), dtype=torch.float64), h_student=torch.ones((1, 4, d_m), dtype=torch.float64), target_ids=torch.zeros((1, 4), dtype=torch.int64))]},
        teacher_head=zero_t_w,
        student_head=zero_tied,
        vocab_chunk_size=13,
        tok_chunk_size=2,
    )
    assert tie_res["aggregate"]["top1_agreement"] == 1.0 and tie_res["aggregate"]["student_top1_acc"] == 1.0

    # 3. Deterministic NIAH & Multi-Needle Retrieval Harness (token-ID + mock tokenizer + planted recall model)
    probes_a = generate_niah_probes_v73(
        context_lengths=(64, 128), depths=(0.15, 0.50, 0.85), n_trials_per_cell=1, n_needles=3, seed=77, vocab_size=v_sz
    )
    probes_b = generate_niah_probes_v73(
        context_lengths=(64, 128), depths=(0.15, 0.50, 0.85), n_trials_per_cell=1, n_needles=3, seed=77, vocab_size=v_sz
    )
    assert probes_a == probes_b and len(probes_a) == 6
    assert all(len(p.prompt_ids) + len(p.answer_ids) == p.context_length for p in probes_a)

    # Verify tokenizer-backed text NIAH generation too!
    class _WhitespaceToyTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [5 + (sum(ord(ch) for ch in tok) % (v_sz - 6)) for tok in text.split()] or [5]

    probes_txt = generate_niah_probes_v73(
        context_lengths=(96,), depths=(0.25, 0.75), n_trials_per_cell=1, n_needles=2, seed=77, tokenizer=_WhitespaceToyTokenizer()
    )
    assert len(probes_txt) == 2 and all(len(p.prompt_ids) + len(p.answer_ids) == 96 for p in probes_txt)

    # Planted exact-recall Teacher vs perturbed Student hidden functions for NIAH (using orthogonal basis W_niah!)
    w_niah = torch.eye(v_sz, dtype=torch.float64) * 6.0  # [V, V] so d=V gives exact planted logits!

    def _planted_niah_hidden(seq: torch.Tensor, doc_ids: Optional[torch.Tensor] = None, *, noise: float = 0.0) -> torch.Tensor:
        # Pure tensor scan matching needle marker 3 and query marker 4 (0 .item() syncs!)
        bsz, slen = int(seq.shape[0]), int(seq.shape[1])
        out = torch.zeros((bsz, slen, v_sz), device=seq.device, dtype=torch.float64)
        # Find each probe's exact needle match deterministically using pure tensor ops
        for b_i in range(bsz):
            row = seq[b_i]
            # Locate query marker 4 (last occurrence) and copy matching key's value tokens for prediction!
            is_q = row == 4
            idx_grid = torch.arange(slen, device=seq.device, dtype=torch.int64)
            q_pos = torch.where(is_q, idx_grid, torch.full_like(idx_grid, -1)).amax()
            # Scan candidate needle marker positions (marker 3 followed by 2-token key and 4-token value)
            is_n = (row[:-6] == 3) if slen > 6 else torch.zeros((0,), device=seq.device, dtype=torch.bool)
            if int(is_n.numel()) > 0:
                q_k0 = row.index_select(0, (q_pos + 1).clamp(0, slen - 1).unsqueeze(0))
                q_k1 = row.index_select(0, (q_pos + 2).clamp(0, slen - 1).unsqueeze(0))
                k_match = is_n & (row[1:-5] == q_k0) & (row[2:-4] == q_k1)
                n_pos = torch.where(k_match, idx_grid[:-6], torch.zeros_like(idx_grid[:-6])).amax()
                # Copy 4 answer one-hot vectors into in-bounds prediction slots [q_pos+2 .. q_pos+5] (0 .item() syncs!)
                pos_mask_grid = idx_grid.unsqueeze(1)  # [slen, 1]
                for step in range(4):
                    v_id = row.index_select(0, (n_pos + 3 + step).clamp(0, slen - 1).unsqueeze(0))
                    raw_pred_pos = q_pos + 2 + step
                    oh = F.one_hot(v_id, num_classes=v_sz).to(dtype=torch.float64)  # [1, V]
                    hit_slot = pos_mask_grid == raw_pred_pos  # [slen, 1] (False everywhere if raw_pred_pos >= slen!)
                    out[b_i] = torch.where(hit_slot, oh.expand(slen, v_sz), out[b_i])
        if noise > 0.0:
            # Deterministic small perturbation that preserves recall on most tokens while producing nonzero KL
            out = out + noise * torch.sin(torch.arange(v_sz, device=seq.device, dtype=torch.float64)).view(1, 1, v_sz)
        return out

    niah_res = evaluate_niah_suite_v73(
        probes_a,
        teacher_hidden_fn=lambda x, doc_ids=None: _planted_niah_hidden(x, doc_ids, noise=0.0),
        student_hidden_fn=lambda x, doc_ids=None: _planted_niah_hidden(x, doc_ids, noise=0.05),
        teacher_head=w_niah,
        student_head=w_niah,
        autoregressive=True,
        vocab_chunk_size=23,
        path_label="certified",
    )
    assert niah_res["overall"]["teacher_exact_match"] == 1.0
    assert niah_res["overall"]["student_exact_match"] == 1.0
    assert niah_res["overall"]["answer_kl_t_to_s"] > 0.0 and niah_res["overall"]["answer_kl_t_to_s"] < 0.05
    assert "64" in niah_res["grid"] and "128" in niah_res["grid"]

    # 4. Downstream Multiple-Choice Accuracy vs Teacher Agreement + Optional `lm-eval` CLI Adapter
    #    Plant 4 examples across 2 tasks where:
    #      ex0 (piqa): Teacher RIGHT, Student RIGHT
    #      ex1 (piqa): Teacher RIGHT, Student WRONG
    #      ex2 (arc_easy): Teacher WRONG, Student RIGHT  (explicitly exercises §7 distinction!)
    #      ex3 (arc_easy): Teacher WRONG, Student WRONG (agree on wrong choice!)
    mc_examples = [
        MultipleChoiceExampleV73("piqa", "p0", (10, 11), ((12, 13), (14, 15, 16)), gold_choice=0, choice_char_lengths=(4, 10)),
        MultipleChoiceExampleV73("piqa", "p1", (20, 21), ((22,), (23, 24)), gold_choice=1, choice_char_lengths=(3, 8)),
        MultipleChoiceExampleV73("arc_easy", "a0", (30,), ((31, 32), (33,)), gold_choice=0, choice_char_lengths=(6, 4)),
        MultipleChoiceExampleV73("arc_easy", "a1", (40, 41), ((42,), (43,)), gold_choice=1, choice_char_lengths=(5, 5)),
    ]
    # Map prompt[0] -> indicator mask over all tokens of the preferred choice for Teacher vs Student!
    # Teacher prefers: p0->{12,13} (gold 0, right), p1->{23,24} (gold 1, right), a0->{33} (choice 1, wrong), a1->{42} (choice 0, wrong)
    # Student prefers: p0->{12,13} (gold 0, right), p1->{22} (choice 0, wrong), a0->{31,32} (gold 0, right), a1->{42} (choice 0, wrong)
    t_pref_lut = torch.zeros((v_sz, v_sz), dtype=torch.float64)
    s_pref_lut = torch.zeros((v_sz, v_sz), dtype=torch.float64)
    for p_tok, toks in ((10, (12, 13)), (20, (23, 24)), (30, (33,)), (40, (42,))):
        for tk in toks:
            t_pref_lut[p_tok, tk] = 1.0
    for p_tok, toks in ((10, (12, 13)), (20, (22,)), (30, (31, 32)), (40, (42,))):
        for tk in toks:
            s_pref_lut[p_tok, tk] = 1.0

    def _mc_planted_hidden(seq: torch.Tensor, pref_lut: torch.Tensor) -> torch.Tensor:
        # Pure tensor lookup from prompt token 0 -> strong preference on preferred choice tokens! (0 .item() syncs!)
        bsz, slen = int(seq.shape[0]), int(seq.shape[1])
        pref_vec = pref_lut.index_select(0, seq[:, 0])  # [K, V]
        return pref_vec.unsqueeze(1).expand(bsz, slen, v_sz).contiguous()

    mc_res = evaluate_downstream_mc_and_lmeval_v73(
        mc_examples=mc_examples,
        teacher_hidden_fn=lambda x, doc_ids=None: _mc_planted_hidden(x, t_pref_lut),
        student_hidden_fn=lambda x, doc_ids=None: _mc_planted_hidden(x, s_pref_lut),
        teacher_head=w_niah,
        student_head=w_niah,
        vocab_chunk_size=23,
        tok_chunk_size=5,
        lmeval_config={
            "model": "hf",
            "model_args": "pretrained=Qwen/Qwen3.5-0.8B,dtype=bfloat16",
            "tasks": ("piqa", "hellaswag", "arc_easy", "winogrande"),
            "dry_run": True,
        },
        path_label="certified",
    )
    mc_ov = mc_res["builtin_mc"]["overall"]
    assert abs(mc_ov["teacher_acc"] - 0.50) < 1e-12
    assert abs(mc_ov["student_acc"] - 0.50) < 1e-12
    assert abs(mc_ov["teacher_student_choice_agreement"] - 0.50) < 1e-12
    assert abs(mc_ov["retained_correct_rate"] - 0.50) < 1e-12
    assert abs(mc_ov["student_correct_when_teacher_wrong"] - 0.50) < 1e-12
    assert mc_res["lmeval"]["status"] == "dry_run" and "--tasks" in mc_res["lmeval"]["argv"]

    # Also test boundary-aware MC tokenization (standard spaced + BPE space-digit merge B10!)
    tok_mc = tokenize_mc_examples_v73(
        [{"task": "piqa", "id": "t0", "prompt": "To boil water you", "choices": [" heat a pot", " freeze ice"], "gold": 0}],
        _WhitespaceToyTokenizer(),
    )
    assert len(tok_mc) == 1 and tok_mc[0].gold_choice == 0 and tok_mc[0].choice_char_lengths == (11, 11)

    class _SpaceDigitMergeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [ord(ch) for ch in text.replace(" 1", chr(129)).replace(" 2", chr(130))]

    merge_tok = _SpaceDigitMergeTokenizer()
    mc_merged = tokenize_mc_examples_v73(
        [{"task": "merge_b10", "id": "m0", "prompt": "A ", "choices": ["1", "2"], "gold": 0}],
        merge_tok,
    )[0]
    assert list(mc_merged.prompt_ids + mc_merged.choice_ids_list[0]) == merge_tok.encode("A 1") == [65, 129]
    assert list(mc_merged.prompt_ids + mc_merged.choice_ids_list[1]) == merge_tok.encode("A 2") == [65, 130]
    # NIAH text mode under BPE space-digit merge tokenizer must preserve exact joint round-trip length!
    probes_bpe = generate_niah_probes_v73(
        context_lengths=(160,), depths=(0.50,), n_trials_per_cell=1, n_needles=1, seed=11, tokenizer=merge_tok
    )
    assert len(probes_bpe[0].prompt_ids) + len(probes_bpe[0].answer_ids) == 160

    # 4b. Dedicated Round-2 regressions for B1-B14!
    from unittest.mock import Mock, patch

    # B2: Failed/timed-out git status MUST preserve is_dirty=None, dirty_file_count=None!
    with patch.object(
        subprocess,
        "run",
        side_effect=[
            Mock(returncode=0, stdout="deadbeef\n", stderr=""),
            Mock(returncode=0, stdout="main\n", stderr=""),
            subprocess.TimeoutExpired("git", 5),
        ],
    ):
        g_fail = _probe_git_provenance(Path("."))
        assert g_fail["available"] is True and g_fail["commit_sha"] == "deadbeef"
        assert g_fail["is_dirty"] is None and g_fail["dirty_file_count"] is None and g_fail["status_error"] is not None

    # B3: Identical TiedHeadTailVocabV73 (exact FP16 Astra counterexample!) MUST agree 100% with 0.0 KL across ALL 3 pillars!
    z_b3 = vc73.TiedHeadTailVocabV73(2, 1, 1, 1, perm=torch.tensor([1, 0]), dtype=torch.float16)
    with torch.no_grad():
        z_b3.b_tail.fill_(3.0)
        z_b3.u_mid.fill_(0.7)
        z_b3.e_head.copy_(z_b3.u_mid @ z_b3.b_tail.T)
    x_b3 = torch.full((1, 1), 3.0, dtype=torch.float64)
    r_b3_kl = evaluate_multidomain_kl_ppl_v73(
        {"d": [EvalBatchV73(h_teacher=x_b3, h_student=x_b3, target_ids=torch.tensor([1], dtype=torch.int64))]},
        teacher_head=z_b3,
        student_head=z_b3,
        vocab_chunk_size=1,
    )["aggregate"]
    assert r_b3_kl["top1_agreement"] == 1.0 and r_b3_kl["kl_t_to_s"] == 0.0
    assert r_b3_kl["teacher_top1_acc"] == r_b3_kl["student_top1_acc"] == 1.0
    h_b3_fn = lambda seq: torch.full((seq.shape[0], seq.shape[1], 1), 3.0, device=seq.device, dtype=torch.float64)
    p_b3 = NIAHProbeV73("b3", 2, 0.5, 0, 1, 0, (0,), (0,), (1,), "k", "v")
    r_b3_tf = evaluate_niah_suite_v73(
        [p_b3], teacher_hidden_fn=h_b3_fn, student_hidden_fn=h_b3_fn, teacher_head=z_b3, student_head=z_b3, vocab_chunk_size=1
    )
    r_b3_ar = evaluate_niah_suite_v73(
        [p_b3], teacher_hidden_fn=h_b3_fn, student_hidden_fn=h_b3_fn, teacher_head=z_b3, student_head=z_b3, autoregressive=True, vocab_chunk_size=1
    )
    assert r_b3_tf["overall"]["teacher_exact_match"] == 1.0 and r_b3_tf["overall"]["student_exact_match"] == 1.0
    assert r_b3_tf["overall"]["answer_kl_t_to_s"] == 0.0 and r_b3_ar["overall"]["answer_exact_agreement"] == 1.0
    r_b3_mc = evaluate_downstream_mc_v73(
        [MultipleChoiceExampleV73("b3", "0", (0,), ((0,), (1,)), gold_choice=1)],
        teacher_hidden_fn=h_b3_fn,
        student_hidden_fn=h_b3_fn,
        teacher_head=z_b3,
        student_head=z_b3,
        vocab_chunk_size=1,
    )
    assert r_b3_mc["overall"]["teacher_student_choice_agreement"] == 1.0 and r_b3_mc["overall"]["choice_distribution_kl"] == 0.0

    # B4: Relative PPL delta near NLL=709 must not overflow 100*(PPL_S - PPL_T) before dividing!
    w_709 = torch.tensor([[0.0], [709.0]], dtype=torch.float64)
    w_709_04 = torch.tensor([[0.0], [709.04]], dtype=torch.float64)
    r_b4 = evaluate_multidomain_kl_ppl_v73(
        {"d": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.tensor([0], dtype=torch.int64))]},
        teacher_head=w_709,
        student_head=w_709_04,
        vocab_chunk_size=1,
    )["aggregate"]
    assert r_b4["rel_ppl_delta_pct"] is not None and abs(r_b4["rel_ppl_delta_pct"] - 100.0 * math.expm1(0.04)) < 1e-11
    assert r_b4["passes_5pct_ppl_gate"] is True

    # B5: Huge common logit offset 1e16 must preserve exact log(2) NLL/entropy, PPL=2, & MC shorter-choice preference!
    w_1e16 = torch.full((2, 1), 1e16, dtype=torch.float64)
    r_b5 = evaluate_multidomain_kl_ppl_v73(
        {"d": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.tensor([0], dtype=torch.int64))]},
        teacher_head=w_1e16,
        student_head=w_1e16,
        vocab_chunk_size=1,
    )["aggregate"]
    assert abs(r_b5["teacher_nll"] - math.log(2.0)) < 1e-14
    assert abs(r_b5["teacher_entropy"] - math.log(2.0)) < 1e-14
    assert r_b5["teacher_ppl"] is not None and abs(r_b5["teacher_ppl"] - 2.0) < 1e-14
    r_b5_mc = evaluate_downstream_mc_v73(
        [MultipleChoiceExampleV73("b5", "0", (0,), ((0, 0), (0,)), gold_choice=1)],
        teacher_hidden_fn=lambda seq: torch.ones((seq.shape[0], seq.shape[1], 1), device=seq.device, dtype=torch.float64),
        student_hidden_fn=lambda seq: torch.ones((seq.shape[0], seq.shape[1], 1), device=seq.device, dtype=torch.float64),
        teacher_head=w_1e16,
        student_head=w_1e16,
        vocab_chunk_size=1,
    )
    assert r_b5_mc["overall"]["teacher_acc"] == 1.0 and r_b5_mc["overall"]["student_acc"] == 1.0

    # B8: attention_mask masks BOTH endpoints under shift_labels=True; internal TypeError in doc-aware hidden_fn propagates!
    r_b8_pad = evaluate_multidomain_kl_ppl_v73(
        {
            "pad": [
                EvalBatchV73(
                    h_teacher=torch.zeros((1, 5, d_m), dtype=torch.float64),
                    h_student=torch.zeros((1, 5, d_m), dtype=torch.float64),
                    target_ids=torch.zeros((1, 5), dtype=torch.int64),
                    attention_mask=torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.bool),
                )
            ]
        },
        teacher_head=t_lin,
        student_head=s_lin,
        shift_labels=True,
    )
    assert r_b8_pad["aggregate"]["n_tokens"] == 2  # pairs (2->3) and (3->4) only, NOT (1->2)!

    # B9: Tight vocab_size=16 with needle_marker_id=13 never emits OOV tokens or spurious markers!
    p_b9 = generate_niah_probes_v73(context_lengths=(32,), depths=(0.5,), vocab_size=16, needle_marker_id=13, query_marker_id=4)[0]
    assert max(p_b9.prompt_ids) < 16 and max(p_b9.answer_ids) < 16
    assert p_b9.prompt_ids.count(13) == 1 and p_b9.prompt_ids.count(4) == 1

    # B12: Live lm_eval wrapper isolates per-invocation output dir and ignores stale dir/z/results_2024.json!
    with tempfile.TemporaryDirectory() as tmp_lm:
        lm_root = Path(tmp_lm)
        stale_dir = lm_root / "z"
        stale_dir.mkdir(parents=True)
        (stale_dir / "results_2024.json").write_text(json.dumps({"results": {"piqa": {"acc": 0.0}}}), encoding="utf-8")

        def _fake_lmeval_run(argv: List[str], **kw: Any) -> Mock:
            out_idx = argv.index("--output_path") + 1
            run_out = Path(argv[out_idx])
            sub_m = run_out / "a_model"
            sub_m.mkdir(parents=True, exist_ok=True)
            (sub_m / "results_2026-12-19T01-00-00.json").write_text(
                json.dumps({"results": {"piqa": {"acc": 1.0}}}), encoding="utf-8"
            )
            return Mock(returncode=0, stdout="ok", stderr="")

        with patch.object(shutil, "which", return_value="/usr/bin/lm_eval"), patch.object(
            subprocess, "run", side_effect=_fake_lmeval_run
        ):
            lm_live = run_lmeval_cli_v73(
                model_args="pretrained=a", tasks=("piqa",), output_path=lm_root, dry_run=False
            )
        assert lm_live["status"] == "completed" and lm_live["results"]["results"]["piqa"]["acc"] == 1.0

    # B14 (R2-3): Indexed callable protocols: positional 'ids', keyword-only 'ids', 'token_ids', & nn.Module forward(h, vocab_ids)!
    def _indexed_head_t(h_2d: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return F.linear(h_2d.to(dtype=t_lin.weight.dtype), t_lin.weight.index_select(0, ids)) + t_lin.bias.index_select(0, ids).unsqueeze(0)

    def _kw_indexed_head_t(h_2d: torch.Tensor, *, ids: torch.Tensor) -> torch.Tensor:
        return _indexed_head_t(h_2d, ids)

    class _ModIndexedHead(nn.Module):
        def forward(self, h_2d: torch.Tensor, vocab_ids: torch.Tensor) -> torch.Tensor:
            return _indexed_head_t(h_2d, vocab_ids)

    r_idx_cb = evaluate_multidomain_kl_ppl_v73(
        {"prose": dom_data["prose"][:1]},
        teacher_head=_indexed_head_t,
        student_head=tied_head,
        vocab_size=v_sz,
        d_model_teacher=d_m,
        shift_labels=True,
        vocab_chunk_size=19,
        tok_chunk_size=7,
    )
    assert r_idx_cb["used_full_vocab_callable_fallback"] is False
    r_kw_cb = evaluate_multidomain_kl_ppl_v73(
        {"prose": dom_data["prose"][:1]},
        teacher_head=_kw_indexed_head_t,
        student_head=tied_head,
        vocab_size=v_sz,
        d_model_teacher=d_m,
        shift_labels=True,
        vocab_chunk_size=19,
        tok_chunk_size=7,
    )
    assert r_kw_cb["used_full_vocab_callable_fallback"] is False
    assert abs(r_kw_cb["aggregate"]["kl_t_to_s"] - r_idx_cb["aggregate"]["kl_t_to_s"]) < 1e-14
    r_mod_cb = evaluate_multidomain_kl_ppl_v73(
        {"prose": dom_data["prose"][:1]},
        teacher_head=_ModIndexedHead(),
        student_head=tied_head,
        vocab_size=v_sz,
        d_model_teacher=d_m,
        shift_labels=True,
        vocab_chunk_size=19,
        tok_chunk_size=7,
    )
    assert r_mod_cb["used_full_vocab_callable_fallback"] is False
    assert abs(r_mod_cb["aggregate"]["kl_t_to_s"] - r_idx_cb["aggregate"]["kl_t_to_s"]) < 1e-14

    # R2-3 negative control: 2-arg full-logit callable def full_logits(x, training=False) MUST reject BEFORE calling (0 allocs)!
    r23_calls = [0]

    def _full_logits_with_flag(x: torch.Tensor, training: bool = False) -> torch.Tensor:
        r23_calls[0] += 1
        _ = training
        return F.linear(x.to(dtype=t_lin.weight.dtype), t_lin.weight, t_lin.bias)

    r23_rejected = False
    try:
        evaluate_multidomain_kl_ppl_v73(
            {"prose": dom_data["prose"][:1]},
            teacher_head=_full_logits_with_flag,
            student_head=tied_head,
            vocab_size=v_sz,
            d_model_teacher=d_m,
            shift_labels=True,
            vocab_chunk_size=19,
        )
    except ValueError:
        r23_rejected = True
    assert r23_rejected and r23_calls[0] == 0, f"R2-3 callable guard failed: rejected={r23_rejected}, calls={r23_calls[0]}"

    # R2-2: Temperature scaling at huge common logit offsets (±1e16, +1e100, +1e308) MUST remain strictly shift-invariant!
    for off_val in (1e16, -1e16, 1e100):
        w_off = torch.tensor([[off_val], [off_val + 2.0]], dtype=torch.float64)
        w_ref = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
        h_one = torch.ones((1, 1), dtype=torch.float64)
        t_zero = torch.zeros((1,), dtype=torch.int64)
        r_off_vs_ref = evaluate_multidomain_kl_ppl_v73(
            {"d": [EvalBatchV73(h_teacher=h_one, h_student=h_one, target_ids=t_zero)]},
            teacher_head=w_off,
            student_head=w_ref,
            temperature=1.25,
            vocab_chunk_size=1,
        )["aggregate"]
        r_ref_only = evaluate_multidomain_kl_ppl_v73(
            {"d": [EvalBatchV73(h_teacher=h_one, h_student=h_one, target_ids=t_zero)]},
            teacher_head=w_ref,
            student_head=w_ref,
            temperature=1.25,
            vocab_chunk_size=1,
        )["aggregate"]
        if abs(off_val) <= 1e16:
            assert r_off_vs_ref["kl_t_to_s"] == 0.0, f"R2-2 temp shift KL drift at {off_val}: {r_off_vs_ref['kl_t_to_s']}"
            assert abs(r_off_vs_ref["teacher_entropy"] - r_ref_only["teacher_entropy"]) < 1e-14
            assert abs(r_off_vs_ref["teacher_nll"] - r_ref_only["teacher_nll"]) < 1e-14
        else:
            # At 1e100, (1e100 + 2.0) == 1e100 in IEEE-754 -> exact uniform log(2)!
            r_u100 = evaluate_multidomain_kl_ppl_v73(
                {"d": [EvalBatchV73(h_teacher=h_one, h_student=h_one, target_ids=t_zero)]},
                teacher_head=w_off,
                student_head=w_off,
                temperature=1.25,
                vocab_chunk_size=1,
            )["aggregate"]
            assert r_u100["kl_t_to_s"] == 0.0 and abs(r_u100["teacher_entropy"] - math.log(2.0)) < 1e-14
    r_308_t05 = evaluate_multidomain_kl_ppl_v73(
        {"d": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]},
        teacher_head=torch.full((2, 1), 1e308, dtype=torch.float64),
        student_head=torch.full((2, 1), 1e308, dtype=torch.float64),
        temperature=0.5,
        vocab_chunk_size=1,
    )["aggregate"]
    assert r_308_t05["kl_t_to_s"] == 0.0 and abs(r_308_t05["teacher_nll"] - math.log(2.0)) < 1e-14

    # R2-5: Overflow-resistant scaled macro PPL & macro rel-PPL across 3 extreme domains (0 OverflowError!)
    b_1tok = [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]
    r_r25_ppl = evaluate_multidomain_kl_ppl_v73(
        {"d1": b_1tok, "d2": b_1tok, "d3": b_1tok},
        teacher_head=w_709,
        student_head=w_709_04,
        vocab_chunk_size=1,
    )
    assert r_r25_ppl["macro_average"]["mean_domain_teacher_ppl"] is not None
    assert abs(r_r25_ppl["macro_average"]["mean_domain_teacher_ppl"] - math.exp(709.0)) / math.exp(709.0) < 1e-13
    w_0_0 = torch.tensor([[0.0], [0.0]], dtype=torch.float64)
    w_0_705 = torch.tensor([[0.0], [705.0]], dtype=torch.float64)
    r_r25_rel = evaluate_multidomain_kl_ppl_v73(
        {"d1": b_1tok, "d2": b_1tok, "d3": b_1tok},
        teacher_head=w_0_0,
        student_head=w_0_705,
        vocab_chunk_size=1,
    )
    assert r_r25_rel["macro_average"]["rel_ppl_delta_pct"] is not None
    assert math.isfinite(r_r25_rel["macro_average"]["rel_ppl_delta_pct"])

    # R2-4 + N9: BPE " T" merge needle position exactness (no off-by-1!) + Hugging Face Encoding (.ids/.offsets)!
    class _MergeSpaceTTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [ord(ch) for ch in text.replace(" T", chr(200))]

    probes_m_t = generate_niah_probes_v73(
        context_lengths=(160,), depths=(0.50,), n_trials_per_cell=1, n_needles=1, seed=42, tokenizer=_MergeSpaceTTokenizer()
    )
    assert probes_m_t[0].prompt_ids[probes_m_t[0].needle_token_positions[0]] == 200, (
        f"R2-4 needle pos off-by-1: got token {probes_m_t[0].prompt_ids[probes_m_t[0].needle_token_positions[0]]} at {probes_m_t[0].needle_token_positions[0]}"
    )

    class _MockEncoding:
        def __init__(self, ids: List[int], offsets: List[Tuple[int, int]]) -> None:
            self.ids = ids
            self.offsets = offsets

    class _EncodingOffsetTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> _MockEncoding:
            ids_e: List[int] = []
            offs_e: List[Tuple[int, int]] = []
            i = 0
            while i < len(text):
                if i + 1 < len(text) and text[i : i + 2] == " T":
                    ids_e.append(200)
                    offs_e.append((i, i + 2))
                    i += 2
                else:
                    ids_e.append(ord(text[i]))
                    offs_e.append((i, i + 1))
                    i += 1
            return _MockEncoding(ids_e, offs_e)

    enc_tok = _EncodingOffsetTokenizer()
    probes_enc = generate_niah_probes_v73(
        context_lengths=(160,), depths=(0.50,), n_trials_per_cell=1, n_needles=1, seed=42, tokenizer=enc_tok
    )
    assert probes_enc[0].prompt_ids[probes_enc[0].needle_token_positions[0]] == 200
    mc_enc = tokenize_mc_examples_v73(
        [{"task": "enc", "id": "e0", "prompt": "Test ", "choices": ["The", "Two"], "gold": 0}],
        enc_tok,
    )
    assert len(mc_enc) == 1 and mc_enc[0].choice_ids_list[0][0] == 200

    # R2-6: nn.Module subclass with forward(self, x, attention_mask=None) inspects .forward, NOT Module.__call__!
    class _ModuleHidden(nn.Module):
        def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            bsz, slen = int(x.shape[0]), int(x.shape[1])
            ar = torch.arange(1, d_m + 1, device=x.device, dtype=torch.float64)
            out_h = torch.sin(x.to(dtype=torch.float64).unsqueeze(-1) * ar).reshape(bsz, slen, d_m)
            if attention_mask is not None:
                out_h = torch.where(attention_mask.unsqueeze(-1), out_h, torch.zeros_like(out_h))
            return out_h

    mod_hid = _ModuleHidden()
    r_mod_niah = evaluate_niah_suite_v73(
        [probes_a[0], probes_a[-1]],
        teacher_hidden_fn=mod_hid,
        student_hidden_fn=mod_hid,
        teacher_head=t_lin,
        student_head=tied_head,
        batch_size=2,
        vocab_chunk_size=19,
    )
    assert r_mod_niah["overall"]["n_probes"] == 2
    r_mod_mc = evaluate_downstream_mc_v73(
        mc_examples[:2],
        teacher_hidden_fn=mod_hid,
        student_hidden_fn=mod_hid,
        teacher_head=t_lin,
        student_head=tied_head,
        vocab_chunk_size=19,
    )
    assert r_mod_mc["overall"]["n_examples"] == 2

    # N1: Direct division avoids 49.0 * (1.0 / 49.0) == 0.9999999999999999!
    r_n1 = evaluate_multidomain_kl_ppl_v73(
        {"d49": [EvalBatchV73(h_teacher=torch.ones((49, d_m), dtype=torch.float64), h_student=torch.ones((49, d_m), dtype=torch.float64), target_ids=torch.zeros((49,), dtype=torch.int64))]},
        teacher_head=t_lin,
        student_head=t_lin,
        vocab_chunk_size=19,
    )["aggregate"]
    assert r_n1["top1_agreement"] == 1.0, f"N1 direct division failed: {r_n1['top1_agreement']!r}"

    # N2: Custom filler_id_range draws KV IDs from the disjoint non-marker complement!
    p_n2 = generate_niah_probes_v73(context_lengths=(32,), depths=(0.5,), vocab_size=16, filler_id_range=(5, 7))[0]
    assert set(p_n2.answer_ids).isdisjoint({3, 4, 5, 6}), f"N2 KV tokens overlapped filler_id_range: {p_n2.answer_ids}"

    # N5: Lossless depth key bijection separates 0.5 from math.nextafter(0.5, 1.0)!
    d_next = math.nextafter(0.5, 1.0)
    assert _format_depth_key(0.5) != _format_depth_key(d_next)
    p_n5 = generate_niah_probes_v73(context_lengths=(32,), depths=(0.5, d_next), vocab_size=16)
    assert len(p_n5) == 2 and p_n5[0].probe_id != p_n5[1].probe_id

    # N6: run_lmeval_cli_v73 with output_path=None returns result_artifact_path=None (no dangling temp path!)
    def _fake_lmeval_ephemeral(argv: List[str], **kw: Any) -> Mock:
        out_idx = argv.index("--output_path") + 1
        run_out = Path(argv[out_idx])
        (run_out / "results_2026.json").write_text(json.dumps({"results": {"piqa": {"acc": 0.9}}}), encoding="utf-8")
        return Mock(returncode=0, stdout="ok", stderr="")

    with patch.object(shutil, "which", return_value="/usr/bin/lm_eval"), patch.object(
        subprocess, "run", side_effect=_fake_lmeval_ephemeral
    ):
        lm_eph = run_lmeval_cli_v73(model_args="pretrained=a", tasks=("piqa",), output_path=None, dry_run=False)
    assert lm_eph["result_artifact_path"] is None and lm_eph["results"]["results"]["piqa"]["acc"] == 0.9

    # Padded batched NIAH (batch_size=2 with explicit attention_mask) matches batch_size=1 to < 1e-13!
    def _small_d_hidden(
        seq: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, slen = int(seq.shape[0]), int(seq.shape[1])
        ar = torch.arange(1, d_m + 1, device=seq.device, dtype=torch.float64)
        out_h = torch.sin(seq.to(dtype=torch.float64).unsqueeze(-1) * ar).reshape(bsz, slen, d_m)
        if attention_mask is not None:
            out_h = torch.where(attention_mask.unsqueeze(-1), out_h, torch.zeros_like(out_h))
        return out_h

    r_niah_b1 = evaluate_niah_suite_v73(
        [probes_a[0], probes_a[-1]],  # mixed lengths 64 and 128!
        teacher_hidden_fn=_small_d_hidden,
        student_hidden_fn=_small_d_hidden,
        teacher_head=t_lin,
        student_head=tied_head,
        batch_size=1,
        vocab_chunk_size=19,
    )
    r_niah_b2 = evaluate_niah_suite_v73(
        [probes_a[0], probes_a[-1]],
        teacher_hidden_fn=_small_d_hidden,
        student_hidden_fn=_small_d_hidden,
        teacher_head=t_lin,
        student_head=tied_head,
        batch_size=2,
        vocab_chunk_size=19,
    )
    assert abs(r_niah_b1["overall"]["answer_kl_t_to_s"] - r_niah_b2["overall"]["answer_kl_t_to_s"]) < 1e-13
    assert abs(r_niah_b1["overall"]["student_target_logprob_sum"] - r_niah_b2["overall"]["student_target_logprob_sum"]) < 1e-13

    # 5. B15 + B16: Upgraded #666 GPU Purity, Exact Single-Readout Sync Count & Zero-[m>=1, V] Allocation Traps!
    _VIEW_SCHEMAS = frozenset(
        {
            "aten::t",
            "aten::transpose",
            "aten::view",
            "aten::reshape",
            "aten::_unsafe_view",
            "aten::slice",
            "aten::select",
            "aten::expand",
            "aten::unsqueeze",
            "aten::squeeze",
            "aten::alias",
            "aten::detach",
            "aten::as_strided",
            "aten::permute",
        }
    )

    def _walk_tensors(obj: Any) -> Iterator[torch.Tensor]:
        if isinstance(obj, torch.Tensor):
            yield obj
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                yield from _walk_tensors(item)
        elif isinstance(obj, Mapping):
            for v_item in obj.values():
                yield from _walk_tensors(v_item)

    cpu_hits: List[str] = []
    numpy_hits: List[str] = []
    nz_hits: List[str] = []
    bi_hits: List[str] = []
    sync_hits: List[str] = []
    big_allocs: List[Tuple[int, ...]] = []
    tolist_hits: List[Tuple[int, ...]] = []
    orig_cpu = torch.Tensor.cpu
    orig_numpy = torch.Tensor.numpy
    orig_tolist = torch.Tensor.tolist

    def _trap_cpu(self_t: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        cpu_hits.append(str(tuple(self_t.shape)))
        raise RuntimeError(f"#666 violation: .cpu() called on {tuple(self_t.shape)}")

    def _trap_numpy(self_t: torch.Tensor, *a: Any, **kw: Any) -> Any:
        numpy_hits.append(str(tuple(self_t.shape)))
        raise RuntimeError(f"#666 violation: .numpy() called on {tuple(self_t.shape)}")

    def _count_tolist(self_t: torch.Tensor, *a: Any, **kw: Any) -> Any:
        tolist_hits.append(tuple(int(s) for s in self_t.shape))
        return orig_tolist(self_t, *a, **kw)

    class _PuritySpy(TorchDispatchMode):
        def __init__(self, forbid_v: int) -> None:
            self.forbid_v = forbid_v

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            schema = func._schema.name
            if schema in ("aten::nonzero", "aten::nonzero_numpy", "aten::nonzero_static"):
                nz_hits.append(f"{schema}:{tuple(args[0].shape)}")
            if schema == "aten::index" and len(args) >= 2:
                for idx_t in args[1]:
                    if isinstance(idx_t, torch.Tensor) and idx_t.dtype == torch.bool:
                        bi_hits.append(f"{schema}:{tuple(args[0].shape)}")
            if schema in ("aten::_local_scalar_dense", "aten::_linalg_check_errors"):
                sync_hits.append(schema)
            out_r = func(*args, **(kwargs or {}))
            if schema not in _VIEW_SCHEMAS:
                for t_out in _walk_tensors(out_r):
                    if t_out.ndim >= 2:
                        sh = tuple(int(s) for s in t_out.shape)
                        # Flag ANY [m>=1, V] materialization (catches [1, V] AR decode too!)
                        if sh[-1] == self.forbid_v and sh[-2] >= 1:
                            big_allocs.append(sh)
            return out_r

    # Positive controls for EVERY trap (including [1, V], [3, V], non-allocating .T ignore, .cpu(), .numpy(), .tolist()!)
    torch.Tensor.cpu = _trap_cpu  # type: ignore[method-assign]
    torch.Tensor.numpy = _trap_numpy  # type: ignore[method-assign]
    torch.Tensor.tolist = _count_tolist  # type: ignore[method-assign]
    try:
        with _PuritySpy(forbid_v=v_sz):
            _pc = torch.tensor([1.0, 2.0])
            _ = _pc[0].item()
            _ = (_pc > 0.0).nonzero()
            _ = _pc[_pc > 0.0]
            _ = torch.linalg.cholesky(torch.eye(2))
            _ = torch.zeros((1, v_sz))
            _ = torch.zeros((3, v_sz))
            _ = _pc.tolist()
            # Non-allocating view .T of [V, 5] must NOT trigger big_allocs!
            _view_ok = torch.ones((v_sz, 5))
            big_allocs.clear()
            _ = _view_ok.T
            assert len(big_allocs) == 0, f"False positive on non-allocating .T view: {big_allocs}"
            _ = torch.zeros((1, v_sz))
            for _bad_m in (lambda: _pc.cpu(), lambda: _pc.numpy()):
                try:
                    _bad_m()
                    raise AssertionError("Expected RuntimeError from trap")
                except RuntimeError:
                    pass
    finally:
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
    assert len(cpu_hits) == 1 and len(numpy_hits) == 1 and len(tolist_hits) == 1
    assert len(nz_hits) >= 1 and len(bi_hits) >= 1 and len(sync_hits) >= 2 and len(big_allocs) == 1
    assert "aten::_local_scalar_dense" in sync_hits and "aten::_linalg_check_errors" in sync_hits
    cpu_hits.clear()
    numpy_hits.clear()
    tolist_hits.clear()
    nz_hits.clear()
    bi_hits.clear()
    sync_hits.clear()
    big_allocs.clear()

    # Real scoring purity across ALL 3 pillars + tied-vs-tied + indexed-callable!
    torch.Tensor.cpu = _trap_cpu  # type: ignore[method-assign]
    torch.Tensor.numpy = _trap_numpy  # type: ignore[method-assign]
    torch.Tensor.tolist = _count_tolist  # type: ignore[method-assign]
    try:
        with _PuritySpy(forbid_v=v_sz):
            # Pillar 1 across ALL 5 domains (10 batches): literally 1 .tolist() readout!
            _ = evaluate_multidomain_kl_ppl_v73(
                dom_data,
                teacher_head=t_lin,
                student_head=tied_head,
                shift_labels=True,
                vocab_chunk_size=19,
                tok_chunk_size=7,
            )
            assert len(tolist_hits) == 1
            # Tied-vs-tied purity!
            _ = evaluate_multidomain_kl_ppl_v73(
                {"prose": dom_data["prose"][:1]},
                teacher_head=tied_head,
                student_head=tied_head,
                shift_labels=True,
                vocab_chunk_size=19,
                tok_chunk_size=7,
            )
            assert len(tolist_hits) == 2
            # Indexed callable purity!
            _ = evaluate_multidomain_kl_ppl_v73(
                {"prose": dom_data["prose"][:1]},
                teacher_head=_indexed_head_t,
                student_head=tied_head,
                vocab_size=v_sz,
                d_model_teacher=d_m,
                shift_labels=True,
                vocab_chunk_size=19,
                tok_chunk_size=7,
            )
            assert len(tolist_hits) == 3
            _ = evaluate_niah_suite_v73(
                probes_a[:2],
                teacher_hidden_fn=_small_d_hidden,
                student_hidden_fn=_small_d_hidden,
                teacher_head=t_lin,
                student_head=tied_head,
                autoregressive=False,
                vocab_chunk_size=19,
            )
            assert len(tolist_hits) == 4
            _ = evaluate_niah_suite_v73(
                probes_a[:1],
                teacher_hidden_fn=_small_d_hidden,
                student_hidden_fn=_small_d_hidden,
                teacher_head=tied_head,
                student_head=tied_head,
                autoregressive=True,
                vocab_chunk_size=19,
            )
            assert len(tolist_hits) == 5
            _ = evaluate_downstream_mc_v73(
                mc_examples[:2],
                teacher_hidden_fn=_small_d_hidden,
                student_hidden_fn=_small_d_hidden,
                teacher_head=tied_head,
                student_head=tied_head,
                vocab_chunk_size=19,
                tok_chunk_size=5,
            )
            assert len(tolist_hits) == 6
    finally:
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]

    assert len(cpu_hits) == 0, f"#666 .cpu() hits: {cpu_hits}"
    assert len(numpy_hits) == 0, f"#666 .numpy() hits: {numpy_hits}"
    assert len(nz_hits) == 0, f"#666 aten::nonzero hits: {nz_hits}"
    assert len(bi_hits) == 0, f"#666 bool-mask aten::index hits: {bi_hits}"
    assert len(sync_hits) == 0, f"#666 inner-loop .item()/_linalg_check_errors sync hits: {sync_hits}"
    assert len(big_allocs) == 0, f"Materialized forbidden [m>=1, V] logit tensor: {big_allocs}"

    # 5b. Simulated CUDA FakeTensorMode #666 purity verification on FULL public scoring paths + B1 provenance!
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    fk_traps: List[str] = []

    class _FakeCudaSpy(TorchDispatchMode):
        def __init__(self, *, allow_h2d_staging: bool = False) -> None:
            self.allow_h2d_staging = allow_h2d_staging

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            schema = func._schema.name
            if schema in ("aten::nonzero", "aten::nonzero_numpy", "aten::nonzero_static", "aten::_local_scalar_dense", "aten::_linalg_check_errors"):
                fk_traps.append(schema)
            if schema == "aten::index" and len(args) >= 2:
                for it in args[1]:
                    if isinstance(it, torch.Tensor) and it.dtype == torch.bool:
                        fk_traps.append("bool_index")
            out_r = func(*args, **(kwargs or {}))
            in_devs = {t_in.device.type for t_in in _walk_tensors((args, kwargs or {}))}
            for t_out in _walk_tensors(out_r):
                if t_out.device.type == "cpu":
                    if not (self.allow_h2d_staging and schema in ("aten::lift_fresh", "aten::lift_fresh_copy")):
                        fk_traps.append(f"cpu_out:{schema}")
                elif t_out.device.type == "cuda" and "cpu" in in_devs:
                    if not self.allow_h2d_staging:
                        fk_traps.append(f"h2d:{schema}")
                if schema not in _VIEW_SCHEMAS and t_out.ndim >= 2 and int(t_out.shape[-1]) == v_sz and int(t_out.shape[-2]) >= 1:
                    fk_traps.append(f"big:{tuple(int(s) for s in t_out.shape)}")
            return out_r

    torch.Tensor.numpy = _trap_numpy  # type: ignore[method-assign]
    try:
        with FakeTensorMode():
            # Positive control: CPU factory inside Fake CUDA spy MUST be caught!
            with _FakeCudaSpy():
                _ = torch.zeros((2,), device="cpu")
            assert any(t.startswith("cpu_out:") for t in fk_traps), f"FakeCudaSpy missed CPU factory: {fk_traps}"
            fk_traps.clear()

            fk_t = nn.Linear(d_m, v_sz, bias=True, device="cuda", dtype=torch.float32)
            fk_s = vc73.TiedHeadTailVocabV73(v_sz, d_m, v_head=21, r_mid=8, v_mid=37, r_far=4, bias=True, device="cuda", dtype=torch.float16)
            fk_ht = torch.randn((2, 8, d_m), device="cuda", dtype=torch.float32)
            fk_hs = torch.randn((2, 8, d_m), device="cuda", dtype=torch.float32)
            fk_tgt = torch.randint(0, v_sz, (2, 8), device="cuda", dtype=torch.int64)
            fk_g = torch.ones((d_m,), device="cuda", dtype=torch.float32)
            # N7 positive control: .numpy() trap stays active in FakeTensorMode and records hits!
            try:
                _ = fk_ht.numpy()
                raise AssertionError("Expected RuntimeError from _trap_numpy inside FakeTensorMode")
            except RuntimeError:
                pass
            assert len(numpy_hits) == 1, f"FakeTensorMode .numpy() trap missed positive control: {numpy_hits}"
            numpy_hits.clear()

            fk_tw = _HeadWrapperV73(fk_t)
            fk_sw = _HeadWrapperV73(fk_s)
            fk_dev = _resolve_eval_device(fk_tw, fk_sw, None)
            assert fk_dev.type == "cuda"

            # Prepack NIAH & MC ONCE before entering zero-transfer Fake CUDA scoring region (B15)!
            fk_niah_pre = _prepack_niah_probes_on_device(probes_a[:2], vocab_size=v_sz, batch_size=2, device=fk_dev)
            fk_mc_pre = _prepack_mc_examples_on_device(mc_examples[:2], vocab_size=v_sz, device=fk_dev)
            fk_readout_devs: List[str] = []

            def _fake_terminal_tolist(self_t: torch.Tensor) -> Any:
                fk_readout_devs.append(self_t.device.type)
                sh = tuple(int(s) for s in self_t.shape)
                if len(sh) == 2 and sh[1] == 12:
                    return [[10.0, 2.0, 2.0, 0.0, 2.0, 2.0, 10.0, 5.0, 5.0, 1.0, 1.0, 1.0] for _ in range(sh[0])]
                return [1.0] * int(self_t.numel())

            with patch.object(FakeTensor, "tolist", _fake_terminal_tolist):
                # Strict 0-H2D, 0-D2H, 0-CPU-factory region: full public KL/PPL (dense-vs-tied + tied-vs-tied) + prepacked NIAH AR + prepacked MC!
                with _FakeCudaSpy(allow_h2d_staging=False):
                    fk_full_rep = run_full_eval_suite_v73(
                        teacher_head=fk_t,
                        student_head=fk_s,
                        domain_batches={"prose": [EvalBatchV73(h_teacher=fk_ht, h_student=fk_hs, target_ids=fk_tgt)]},
                        shift_labels=True,
                        vocab_chunk_size=19,
                        tok_chunk_size=5,
                        device=None,  # B1: omitted device MUST infer cuda:0 for provenance!
                    )
                    assert fk_full_rep["provenance"]["hardware"]["device"].startswith("cuda")
                    _ = evaluate_multidomain_kl_ppl_v73(
                        {"prose": [EvalBatchV73(h_teacher=fk_ht, h_student=fk_hs, target_ids=fk_tgt)]},
                        teacher_head=fk_s,
                        student_head=fk_s,
                        student_terminal_gain=fk_g,
                        shift_labels=True,
                        vocab_chunk_size=19,
                        tok_chunk_size=5,
                    )
                    fk_n_fin, fk_n_ok, fk_n_mat = _score_prepacked_niah_batches_f64(
                        fk_niah_pre,
                        n_probes=2,
                        teacher_hidden_fn=_small_d_hidden,
                        student_hidden_fn=_small_d_hidden,
                        t_wrap=fk_tw,
                        s_wrap=fk_sw,
                        gain_dev=fk_g,
                        ar_mode=True,
                        vocab_chunk_size=19,
                        allow_full_vocab_callable=False,
                        device=fk_dev,
                    )
                    assert fk_n_fin.device.type == "cuda" and fk_n_ok.device.type == "cuda" and fk_n_mat.device.type == "cuda"
                    fk_m_fin, fk_m_ok, fk_m_mat = _score_prepacked_mc_examples_f64(
                        fk_mc_pre,
                        teacher_hidden_fn=_small_d_hidden,
                        student_hidden_fn=_small_d_hidden,
                        t_wrap=fk_sw,
                        s_wrap=fk_sw,
                        gain_dev=fk_g,
                        vocab_chunk_size=19,
                        tok_chunk_size=5,
                        allow_full_vocab_callable=False,
                        device=fk_dev,
                    )
                    assert fk_m_fin.device.type == "cuda" and fk_m_ok.device.type == "cuda" and fk_m_mat.device.type == "cuda"
                # Full public orchestrator end-to-end across ALL 3 pillars on Fake CUDA (allowing ONLY Stage-1 Python-list H2D staging!)
                with _FakeCudaSpy(allow_h2d_staging=True):
                    fk_all3 = run_full_eval_suite_v73(
                        teacher_head=fk_t,
                        student_head=fk_s,
                        teacher_hidden_fn=_small_d_hidden,
                        student_hidden_fn=_small_d_hidden,
                        domain_batches={"prose": [EvalBatchV73(h_teacher=fk_ht, h_student=fk_hs, target_ids=fk_tgt)]},
                        niah_probes=probes_a[:1],
                        mc_examples=mc_examples[:2],
                        niah_autoregressive=True,
                        shift_labels=True,
                        vocab_chunk_size=19,
                        tok_chunk_size=5,
                        device=None,
                    )
                    assert fk_all3["provenance"]["hardware"]["device"].startswith("cuda")
            assert fk_readout_devs == ["cuda", "cuda", "cuda", "cuda", "cuda"]
    finally:
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]
    assert len(numpy_hits) == 0, f"FakeTensorMode #666 .numpy() hits: {numpy_hits}"
    assert len(fk_traps) == 0, f"FakeTensorMode CUDA #666 traps: {fk_traps}"

    # 6. Full suite orchestrator + fail-closed validation checks (including B6, B7, B8, B9, B10, B11, B13, B14!)
    full_rep = run_full_eval_suite_v73(
        teacher_head=t_lin,
        student_head=tied_head,
        teacher_hidden_fn=_small_d_hidden,
        student_hidden_fn=_small_d_hidden,
        domain_batches={"prose": dom_data["prose"][:1]},
        niah_probes=probes_a[:1],
        mc_examples=mc_examples[:2],
        lmeval_config={"model_args": "pretrained=Qwen/Qwen3.5-0.8B", "dry_run": True},
        datasets=ds_prov[:1],
        teacher_config=t_lin,
        student_config=tied_head,
        seeds={"eval": 2026},
        shift_labels=True,
        vocab_chunk_size=19,
        tok_chunk_size=7,
    )
    assert_strict_rfc8259_json(full_rep)

    # B6 helper: two 1e308 NLL rows sum to inf -> MUST raise ValueError!
    w_1e308 = torch.tensor([[0.0], [1e308]], dtype=torch.float64)
    # B7 helpers: Pass-2 NaN, +2.0 shift drift, permutation flip(0), and 1e16 non-argmax swap MUST all raise ValueError!
    b7_it = iter([1.0, float("nan")])
    b7_bad_cb = lambda h: (h @ torch.tensor([[0.0], [1.0]], dtype=torch.float64).T) * next(b7_it)
    b7_shift_it = iter([0.0, 2.0])
    b7_shift_cb = lambda h: (h @ torch.tensor([[0.0], [-100.0]], dtype=torch.float64).T) + next(b7_shift_it)
    b7_flip_it = iter([torch.tensor([[0.0], [-100.0]], dtype=torch.float64), torch.tensor([[-100.0], [0.0]], dtype=torch.float64)])
    b7_flip_cb = lambda h: h @ next(b7_flip_it).T
    b7_niah_shift_it = iter([0.0, 2.0])
    b7_niah_shift_cb = lambda h: (h @ torch.tensor([[0.0], [-100.0]], dtype=torch.float64).T) + next(b7_niah_shift_it)
    b7_niah_flip_it = iter([torch.tensor([[0.0], [-100.0]], dtype=torch.float64), torch.tensor([[-100.0], [0.0]], dtype=torch.float64)])
    b7_niah_flip_cb = lambda h: h @ next(b7_niah_flip_it).T
    b7_hi_swap_it = iter([
        torch.tensor([[1e16 + 5.0], [1e16 + 2.0], [1e16]], dtype=torch.float64),
        torch.tensor([[1e16 + 5.0], [1e16], [1e16 + 2.0]], dtype=torch.float64),
    ])
    b7_hi_swap_cb = lambda h: h @ next(b7_hi_swap_it).T
    b7_idx_calls = [0]

    def _b7_idx_flip(h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        # Chunked vocab_chunk_size=1: calls 0,1 are Pass 1 ([0, -100]), calls 2,3 are Pass 2 ([-100, 0])!
        w_cur = torch.tensor([[0.0], [-100.0]], dtype=torch.float64) if b7_idx_calls[0] < 2 else torch.tensor([[-100.0], [0.0]], dtype=torch.float64)
        b7_idx_calls[0] += 1
        return h @ w_cur.index_select(0, ids).T
    # B8 helpers: doc-aware fn that raises internal TypeError + doc-unaware fn
    def _b8_internal_te(x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if doc_ids is not None:
            raise TypeError("packing failed internally")
        return torch.zeros((x.shape[0], x.shape[1], d_m), dtype=torch.float64)

    def _b8_no_doc(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], x.shape[1], d_m), dtype=torch.float64)

    nan_h = torch.full((1, 4, d_m), float("nan"), dtype=torch.float64)
    bad_calls: List[Callable[[], Any]] = [
        lambda: evaluate_multidomain_kl_ppl_v73({}, teacher_head=t_lin, student_head=s_lin),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"x": [EvalBatchV73(h_teacher=nan_h, h_student=torch.zeros_like(nan_h), target_ids=torch.zeros((1, 4), dtype=torch.int64))]},
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"x": [EvalBatchV73(h_teacher=torch.zeros((1, 4, d_m), dtype=torch.float64), h_student=torch.zeros((1, 4, d_m), dtype=torch.float64), target_ids=torch.full((1, 4), v_sz, dtype=torch.int64))]},
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"x": [EvalBatchV73(h_teacher=torch.zeros((1, 4, d_m), dtype=torch.float64), h_student=torch.zeros((1, 4, d_m), dtype=torch.float64), target_ids=torch.full((1, 4), -100, dtype=torch.int64))]},
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            dom_data, teacher_head=t_lin, student_head=s_lin, temperature=0.0, shift_labels=True
        ),
        # B6: overflowed aggregate sum
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"ov": [EvalBatchV73(h_teacher=torch.ones((2, 1), dtype=torch.float64), h_student=torch.ones((2, 1), dtype=torch.float64), target_ids=torch.zeros((2,), dtype=torch.int64))]},
            teacher_head=w_1e308,
            student_head=w_1e308,
            vocab_chunk_size=1,
        ),
        # B7 (R2-1): Pass-2 NaN, +2.0 shift drift, flip(0) permutation (KL & NIAH & indexed), and 1e16 non-argmax swap!
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b7": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]},
            teacher_head=b7_bad_cb,
            student_head=torch.tensor([[0.0], [1.0]], dtype=torch.float64),
            vocab_size=2,
            d_model_teacher=1,
            vocab_chunk_size=2,
            allow_full_vocab_callable=True,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b7s": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]},
            teacher_head=b7_shift_cb,
            student_head=torch.tensor([[0.0], [-100.0]], dtype=torch.float64),
            vocab_size=2,
            d_model_teacher=1,
            vocab_chunk_size=2,
            allow_full_vocab_callable=True,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b7f": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]},
            teacher_head=b7_flip_cb,
            student_head=torch.tensor([[0.0], [-100.0]], dtype=torch.float64),
            vocab_size=2,
            d_model_teacher=1,
            vocab_chunk_size=2,
            allow_full_vocab_callable=True,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b7i": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]},
            teacher_head=_b7_idx_flip,
            student_head=torch.tensor([[0.0], [-100.0]], dtype=torch.float64),
            vocab_size=2,
            d_model_teacher=1,
            vocab_chunk_size=1,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b7h": [EvalBatchV73(h_teacher=torch.ones((1, 1), dtype=torch.float64), h_student=torch.ones((1, 1), dtype=torch.float64), target_ids=torch.zeros((1,), dtype=torch.int64))]},
            teacher_head=b7_hi_swap_cb,
            student_head=torch.tensor([[1e16 + 5.0], [1e16 + 2.0], [1e16]], dtype=torch.float64),
            vocab_size=3,
            d_model_teacher=1,
            vocab_chunk_size=3,
            allow_full_vocab_callable=True,
        ),
        lambda: evaluate_niah_suite_v73(
            [NIAHProbeV73("b7ns", 2, 0.5, 0, 1, 0, (0,), (0,), (0,), "k", "v")],
            teacher_hidden_fn=lambda seq: torch.ones((seq.shape[0], seq.shape[1], 1), dtype=torch.float64),
            student_hidden_fn=lambda seq: torch.ones((seq.shape[0], seq.shape[1], 1), dtype=torch.float64),
            teacher_head=b7_niah_shift_cb,
            student_head=torch.tensor([[0.0], [-100.0]], dtype=torch.float64),
            vocab_size=2,
            d_model_teacher=1,
            vocab_chunk_size=2,
            allow_full_vocab_callable=True,
        ),
        lambda: evaluate_niah_suite_v73(
            [NIAHProbeV73("b7nf", 2, 0.5, 0, 1, 0, (0,), (0,), (0,), "k", "v")],
            teacher_hidden_fn=lambda seq: torch.ones((seq.shape[0], seq.shape[1], 1), dtype=torch.float64),
            student_hidden_fn=lambda seq: torch.ones((seq.shape[0], seq.shape[1], 1), dtype=torch.float64),
            teacher_head=b7_niah_flip_cb,
            student_head=torch.tensor([[0.0], [-100.0]], dtype=torch.float64),
            vocab_size=2,
            d_model_teacher=1,
            vocab_chunk_size=2,
            allow_full_vocab_callable=True,
        ),
        # R2-2: subnormal temperature whose inverse overflows FP64 rejected cleanly
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"subt": b_1tok}, teacher_head=w_0_0, student_head=w_0_0, temperature=1e-320
        ),
        # R2-6: nn.Module without doc_ids still fails closed when real packed doc_ids are supplied!
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b8m": [EvalBatchV73(input_ids=torch.zeros((1, 4), dtype=torch.int64), doc_ids=torch.tensor([[0, 0, 1, 1]]))]},
            teacher_head=t_lin,
            student_head=s_lin,
            teacher_hidden_fn=mod_hid,
            student_hidden_fn=mod_hid,
            shift_labels=True,
        ),
        # N3: duplicate needle_token_positions, negative trial_index, & empty probe_id rejected cleanly!
        lambda: evaluate_niah_suite_v73(
            [NIAHProbeV73("dup_pos", 4, 0.5, 0, 2, 0, (0, 0), (1, 2, 3), (4,), "k", "v")],
            teacher_hidden_fn=_small_d_hidden,
            student_hidden_fn=_small_d_hidden,
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        lambda: evaluate_niah_suite_v73(
            [NIAHProbeV73("neg_tr", 2, 0.5, -1, 1, 0, (0,), (1,), (2,), "k", "v")],
            teacher_hidden_fn=_small_d_hidden,
            student_hidden_fn=_small_d_hidden,
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        lambda: evaluate_niah_suite_v73(
            [NIAHProbeV73("", 2, 0.5, 0, 1, 0, (0,), (1,), (2,), "k", "v")],
            teacher_hidden_fn=_small_d_hidden,
            student_hidden_fn=_small_d_hidden,
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        # B8: internal TypeError in doc_ids callback propagates; missing doc_ids kwarg fails closed
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b8a": [EvalBatchV73(input_ids=torch.zeros((1, 4), dtype=torch.int64), doc_ids=torch.tensor([[0, 0, 1, 1]]))]},
            teacher_head=t_lin,
            student_head=s_lin,
            teacher_hidden_fn=_b8_internal_te,
            student_hidden_fn=_b8_internal_te,
            shift_labels=True,
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b8b": [EvalBatchV73(input_ids=torch.zeros((1, 4), dtype=torch.int64), doc_ids=torch.tensor([[0, 0, 1, 1]]))]},
            teacher_head=t_lin,
            student_head=s_lin,
            teacher_hidden_fn=_b8_no_doc,
            student_hidden_fn=_b8_no_doc,
            shift_labels=True,
        ),
        # B9: filler_id_range overlapping markers
        lambda: generate_niah_probes_v73(context_lengths=(64,), depths=(0.5,), vocab_size=v_sz, filler_id_range=(3, 8)),
        lambda: generate_niah_probes_v73(context_lengths=(64,), depths=(1.0,), vocab_size=v_sz),
        lambda: generate_niah_probes_v73(context_lengths=(64,), depths=(0.5,), vocab_size=True),  # type: ignore[arg-type]
        # B10: ambiguous BPE boundary straddling token rejected cleanly
        lambda: tokenize_mc_examples_v73(
            [{"task": "t", "id": "0", "prompt": "To boil water you", "choices": ["heat", "freeze"], "gold": 0}],
            _WhitespaceToyTokenizer(),
        ),
        # B11: mismatched NIAH context_length rejected
        lambda: evaluate_niah_suite_v73(
            [NIAHProbeV73("fake", 32768, 0.5, 0, 1, 0, (0,), (1,), (2,), "k", "v")],
            teacher_hidden_fn=_small_d_hidden,
            student_hidden_fn=_small_d_hidden,
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        # B13: normalized leading-dash path & invalid string batch_size rejected
        lambda: run_lmeval_cli_v73(model_args="pretrained=foo;rm -rf /", dry_run=True),
        lambda: run_lmeval_cli_v73(model="--evil", model_args="pretrained=foo", dry_run=True),
        lambda: run_lmeval_cli_v73(model_args="pretrained=foo", output_path="/tmp/x;rm -rf /", dry_run=True),
        lambda: run_lmeval_cli_v73(model_args="pretrained=foo", output_path="./-report", dry_run=True),
        lambda: run_lmeval_cli_v73(model_args="pretrained=foo", batch_size="0", dry_run=True),
        lambda: run_lmeval_cli_v73(model_args="pretrained=foo", tasks="piqa", dry_run=True),  # type: ignore[arg-type]
        # B14: opaque full-logit callable rejected by default when vocab_chunk_size < V!
        lambda: evaluate_multidomain_kl_ppl_v73(
            {"b14": [EvalBatchV73(h_teacher=torch.zeros((1, 4, d_m), dtype=torch.float64), h_student=torch.zeros((1, 4, d_m), dtype=torch.float64), target_ids=torch.zeros((1, 4), dtype=torch.int64))]},
            teacher_head=lambda h: h @ t_lin.weight.T,
            student_head=s_lin,
            vocab_size=v_sz,
            d_model_teacher=d_m,
            vocab_chunk_size=19,
        ),
        # Provenance & JSON hardening checks (bad indent, invalid dataset sha256, non-str dataset name, missing Path)
        lambda: dump_strict_json({"a": 1}, indent="xx"),  # type: ignore[arg-type]
        lambda: DatasetProvenanceV73("ds", "test", "prose", 10, sha256="bogus").to_dict(),
        lambda: build_provenance_metadata(datasets=[{"name": None, "split": "test", "domain": "prose", "token_count": 10}]),
        lambda: build_provenance_metadata(teacher_config=Path("/nonexistent_missing_config_file_v73.json")),
        lambda: evaluate_multidomain_kl_ppl_v73(
            dom_data, teacher_head=t_lin, student_head=s_lin, teacher_bias=torch.zeros(v_sz, dtype=torch.float64)
        ),
        lambda: evaluate_multidomain_kl_ppl_v73(
            {
                "negm": [
                    EvalBatchV73(
                        h_teacher=torch.zeros((1, 4, d_m), dtype=torch.float64),
                        h_student=torch.zeros((1, 4, d_m), dtype=torch.float64),
                        target_ids=torch.zeros((1, 4), dtype=torch.int64),
                        mask=torch.tensor([[1.0, -1.0, 1.0, 1.0]]),
                    )
                ]
            },
            teacher_head=t_lin,
            student_head=s_lin,
        ),
        lambda: evaluate_downstream_mc_v73(
            [MultipleChoiceExampleV73("t", "0", (), ((1,), (2,)), gold_choice=0)],
            teacher_hidden_fn=_small_d_hidden,
            student_hidden_fn=_small_d_hidden,
            teacher_head=t_lin,
            student_head=s_lin,
        ),
    ]
    for idx_b, fn_b in enumerate(bad_calls):
        raised = False
        try:
            fn_b()
        except (TypeError, ValueError, FileNotFoundError):
            raised = True
        assert raised, f"Fail-closed check {idx_b} did not raise"

    summary = {
        "max_linear_parity_err": float(max_lin_err),
        "max_tied_parity_err": float(max_tied_err),
        "n_canonical_domains": len(res_lin["domains_present"]),
        "niah_teacher_em": float(niah_res["overall"]["teacher_exact_match"]),
        "niah_student_em": float(niah_res["overall"]["student_exact_match"]),
        "mc_teacher_acc": float(mc_ov["teacher_acc"]),
        "mc_student_acc": float(mc_ov["student_acc"]),
        "mc_agreement": float(mc_ov["teacher_student_choice_agreement"]),
        "purity_traps": [len(cpu_hits), len(numpy_hits), len(nz_hits), len(bi_hits), len(sync_hits), len(big_allocs), len(fk_traps)],
        "purity_scope": "cpu_full_3pillars_plus_tied_tied_plus_indexed_cb_and_fakecuda_public_kl_prepacked_niah_ar_mc",
    }
    assert_strict_rfc8259_json(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.3 Multi-Domain Eval, NIAH, Downstream MC & Provenance Suite")
    parser.add_argument("--self-test", action="store_true", help="Run full mathematical, NIAH, MC & #666 purity self-test")
    args = parser.parse_args()
    if args.self_test:
        s = run_self_test()
        print(
            f"[PASS] eval_suite_v73 --self-test: domains={s['n_canonical_domains']}, "
            f"lin_err={s['max_linear_parity_err']:.2e}, tied_err={s['max_tied_parity_err']:.2e}, "
            f"niah_em(T={s['niah_teacher_em']:.2f}, S={s['niah_student_em']:.2f}), "
            f"mc(T={s['mc_teacher_acc']:.2f}, S={s['mc_student_acc']:.2f}, agree={s['mc_agreement']:.2f}), "
            f"purity={s['purity_traps']}"
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
