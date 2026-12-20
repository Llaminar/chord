# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Airtight run-level provenance for live GPU benchmarks and published JSON artifacts.

Captures Git commit/dirty state/diff SHA-256, per-file SHA-256 source manifests, HuggingFace
model revision(s), deterministic dataset split hashes, CLI ``argv``, and GPU/CUDA/Triton
runtime versions. Pure stdlib at import time (lazy optional runtime probes).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib
import os
import platform
import re
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import (
    dumps_strict_rfc8259,
    validate_bool,
    validate_int,
    validate_mapping,
    validate_nonempty_str,
)

RUN_PROVENANCE_SCHEMA_V80 = "chord.v8_0.run_provenance.v1"
_UTC = getattr(_dt, "UTC", _dt.timezone.utc)  # noqa: UP017

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SKIP_MANIFEST_DIRS = frozenset({".git", ".lake", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache"})
_MANIFEST_EXTS = frozenset({".py", ".lean", ".toml", ".json", ".sh", ".cu", ".cuh"})


def _sha256_file_local(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _run_git_cmd(args: Sequence[str], cwd: Path, timeout_s: float = 10.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return int(proc.returncode), proc.stdout


def collect_git_provenance_v80(
    repo_root: str | Path | None = None,
    *,
    include_diff_sha256: bool = True,
) -> dict[str, Any]:
    """Capture Git commit SHA, branch, dirty status, status file list, and local diff SHA-256."""
    validate_bool(include_diff_sha256, "include_diff_sha256")
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    rc_head, out_head = _run_git_cmd(["rev-parse", "HEAD"], root)
    commit = out_head.strip()
    if rc_head != 0 or not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        return {
            "git_available": False, "git_commit": None, "git_commit_short": None,
            "git_branch": None, "git_dirty": None, "git_status_files": [],
            "git_diff_sha256": None, "git_diff_bytes": 0,
        }

    commit = commit.lower()
    rc_br, out_br = _run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"], root)
    branch = out_br.strip() if rc_br == 0 and out_br.strip() else None
    rc_st, out_st = _run_git_cmd(["status", "--porcelain=v1"], root)
    status_lines = [ln for ln in out_st.splitlines() if ln.strip()] if rc_st == 0 else []
    status_files = sorted({ln[3:].strip() for ln in status_lines if len(ln) > 3})
    dirty = bool(status_lines) if rc_st == 0 else None

    diff_sha: str | None = None
    diff_bytes = 0
    if dirty and include_diff_sha256:
        rc_d, out_d = _run_git_cmd(["diff", "HEAD"], root)
        if rc_d == 0:
            encoded = out_d.encode("utf-8")
            diff_bytes = len(encoded)
            diff_sha = hashlib.sha256(encoded).hexdigest()

    return {
        "git_available": True,
        "git_commit": commit,
        "git_commit_short": commit[:12],
        "git_branch": branch,
        "git_dirty": dirty,
        "git_status_files": status_files,
        "git_diff_sha256": diff_sha,
        "git_diff_bytes": diff_bytes,
    }


def build_source_manifest_v80(
    source_paths: Sequence[str | Path],
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compute per-file SHA-256 + byte size manifest and aggregate deterministic digest."""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    files: dict[str, dict[str, Any]] = {}

    def _add_file(fp: Path) -> None:
        resolved = fp.resolve()
        try:
            key = resolved.relative_to(root).as_posix()
        except ValueError:
            key = resolved.as_posix()
        files[key] = {"sha256": _sha256_file_local(resolved), "bytes": int(resolved.stat().st_size)}

    for raw in source_paths:
        p = Path(raw)
        target = p if p.is_absolute() else (root / p)
        if target.is_file():
            _add_file(target)
        elif target.is_dir():
            for child in sorted(target.rglob("*")):
                if (
                    child.is_file()
                    and child.suffix in _MANIFEST_EXTS
                    and not any(part in _SKIP_MANIFEST_DIRS for part in child.parts)
                ):
                    _add_file(child)
        else:
            raise FileNotFoundError(f"Source manifest path not found: {target}")

    ordered = {k: files[k] for k in sorted(files)}
    manifest_sha = hashlib.sha256(dumps_strict_rfc8259(ordered).encode("utf-8")).hexdigest()
    return {"file_count": len(ordered), "manifest_sha256": manifest_sha, "files": ordered}


def hash_dataset_splits_v80(splits: Mapping[str, Any]) -> dict[str, str]:
    """Hash named dataset splits (Path, bytes, str, or strict RFC-8259 JSON structure)."""
    validate_mapping(splits, "splits")
    out: dict[str, str] = {}
    for raw_name in sorted(splits):
        name = validate_nonempty_str(raw_name, "split_name")
        val = splits[raw_name]
        if isinstance(val, Path):
            if not val.is_file():
                raise FileNotFoundError(f"Dataset split file for {name!r} not found: {val}")
            out[name] = _sha256_file_local(val)
        elif isinstance(val, (bytes, bytearray)):
            out[name] = hashlib.sha256(bytes(val)).hexdigest()
        elif isinstance(val, str):
            out[name] = hashlib.sha256(val.encode("utf-8")).hexdigest()
        else:
            out[name] = hashlib.sha256(dumps_strict_rfc8259(val).encode("utf-8")).hexdigest()
    return out


def _optional_module_version(mod_name: str) -> str | None:
    try:
        mod = importlib.import_module(mod_name)
    except Exception:
        return None
    ver = getattr(mod, "__version__", None)
    return str(ver) if ver is not None else "unknown"


def collect_runtime_env_v80(*, probe_packages: bool = True) -> dict[str, Any]:
    """Capture Python, OS, Ozaki FP64 env, PyTorch, CUDA, GPU, Triton, and Transformers versions."""
    validate_bool(probe_packages, "probe_packages")
    env: dict[str, Any] = {
        "python_version": platform.python_version(), "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cublas_emulate_double_precision": os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION"),
        "cublas_emulation_strategy": os.environ.get("CUBLAS_EMULATION_STRATEGY"),
        "torch_version": None, "cuda_version": None, "cuda_available": False, "gpu_count": 0,
        "gpu_name": None, "gpu_compute_capability": None, "gpu_total_vram_bytes": None,
        "triton_version": None, "transformers_version": None, "numpy_version": None,
    }
    if not probe_packages:
        return env
    env["triton_version"] = _optional_module_version("triton")
    env["transformers_version"] = _optional_module_version("transformers")
    env["numpy_version"] = _optional_module_version("numpy")
    try:
        torch_mod = importlib.import_module("torch")
    except Exception:
        return env
    env["torch_version"] = str(getattr(torch_mod, "__version__", "unknown"))
    ver_obj = getattr(torch_mod, "version", None)
    cuda_ver = getattr(ver_obj, "cuda", None) if ver_obj is not None else None
    env["cuda_version"] = str(cuda_ver) if cuda_ver is not None else None
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and bool(cuda_mod.is_available()):
        env["cuda_available"] = True
        env["gpu_count"] = int(cuda_mod.device_count())
        if env["gpu_count"] > 0:
            props = cuda_mod.get_device_properties(0)
            env["gpu_name"] = str(props.name)
            env["gpu_compute_capability"] = f"{int(props.major)}.{int(props.minor)}"
            env["gpu_total_vram_bytes"] = int(props.total_memory)
    return env


def build_run_provenance_v80(
    *,
    repo_root: str | Path | None = None,
    source_paths: Sequence[str | Path] = (),
    model_id: str | None = None,
    model_revision: str | None = None,
    model_revisions: Mapping[str, str] | None = None,
    dataset_splits: Mapping[str, Any] | None = None,
    argv: Sequence[str] | None = None,
    entrypoint: str | None = None,
    seeds: Mapping[str, int] | None = None,
    extra: Mapping[str, Any] | None = None,
    probe_packages: bool = True,
) -> dict[str, Any]:
    """Build a strict RFC-8259 run-provenance dictionary for any Chord v8.0 experiment JSON."""
    argv_list = [str(a) for a in (sys.argv if argv is None else argv)]
    revs_out: dict[str, str] = {}
    if model_revisions is not None:
        validate_mapping(model_revisions, "model_revisions")
        for k in sorted(model_revisions):
            revs_out[validate_nonempty_str(k, "model_key")] = validate_nonempty_str(
                model_revisions[k], f"model_revisions[{k!r}]"
            )
    if model_id is not None:
        validate_nonempty_str(model_id, "model_id")
    if model_revision is not None:
        validate_nonempty_str(model_revision, "model_revision")
    seeds_out: dict[str, int] = {}
    if seeds is not None:
        validate_mapping(seeds, "seeds")
        for k in sorted(seeds):
            seeds_out[validate_nonempty_str(k, "seed_key")] = validate_int(seeds[k], f"seeds[{k!r}]")
    record: dict[str, Any] = {
        "schema_version": RUN_PROVENANCE_SCHEMA_V80,
        "created_utc": _dt.datetime.now(_UTC).isoformat(),
        "entrypoint": str(entrypoint) if entrypoint is not None else (argv_list[0] if argv_list else None),
        "argv": argv_list,
        "git": collect_git_provenance_v80(repo_root),
        "source_manifest": build_source_manifest_v80(source_paths, repo_root=repo_root),
        "model_id": model_id,
        "model_revision": model_revision,
        "model_revisions": revs_out,
        "dataset_splits": hash_dataset_splits_v80(dataset_splits) if dataset_splits is not None else {},
        "seeds": seeds_out,
        "runtime": collect_runtime_env_v80(probe_packages=probe_packages),
        "extra": dict(extra) if extra is not None else {},
    }
    dumps_strict_rfc8259(record)
    return record


def validate_run_provenance_v80(record: Mapping[str, Any], *, require_clean_git: bool = False) -> dict[str, Any]:
    """Validate a run-provenance dictionary strictly (fail-closed)."""
    validate_bool(require_clean_git, "require_clean_git")
    validate_mapping(record, "run_provenance", non_empty=True)
    if record.get("schema_version") != RUN_PROVENANCE_SCHEMA_V80:
        raise ValueError(
            f"Unsupported run provenance schema {record.get('schema_version')!r}; "
            f"expected {RUN_PROVENANCE_SCHEMA_V80!r}"
        )
    validate_nonempty_str(record.get("created_utc"), "created_utc")
    argv = record.get("argv")
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        raise ValueError("run_provenance.argv must be a list of strings")
    git_info = validate_mapping(record.get("git"), "git", non_empty=True)
    if require_clean_git and (git_info.get("git_available") is not True or git_info.get("git_dirty") is not False):
        raise ValueError(f"Clean Git working tree required, got git={git_info!r}")
    manifest = validate_mapping(record.get("source_manifest"), "source_manifest", non_empty=True)
    m_sha = manifest.get("manifest_sha256")
    if not isinstance(m_sha, str) or not _SHA256_RE.match(m_sha):
        raise ValueError(f"Invalid source_manifest.manifest_sha256: {m_sha!r}")
    for fname, meta in validate_mapping(manifest.get("files"), "source_manifest.files").items():
        meta_m = validate_mapping(meta, f"source_manifest.files[{fname!r}]", non_empty=True)
        if not isinstance(meta_m.get("sha256"), str) or not _SHA256_RE.match(meta_m["sha256"]):
            raise ValueError(f"Invalid SHA-256 for {fname!r}: {meta_m.get('sha256')!r}")
        validate_int(meta_m.get("bytes"), f"source_manifest.files[{fname!r}].bytes", min_val=0)
    for sname, ssha in validate_mapping(record.get("dataset_splits"), "dataset_splits").items():
        if not isinstance(ssha, str) or not _SHA256_RE.match(ssha):
            raise ValueError(f"Invalid dataset_splits SHA-256 for {sname!r}: {ssha!r}")
    validate_mapping(record.get("runtime"), "runtime", non_empty=True)
    dumps_strict_rfc8259(record)
    return dict(record)
