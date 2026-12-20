# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean 4 ``chord_export_specs`` & ``chord_oracle`` subprocess clients and unified bridge exports."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chord_v80.hub.citations import (
    LeanTheoremBinding,
    extract_static_lean_citations,
    extract_static_lean_citations_from_source,
    get_registered_lean_theorems,
    lean_theorem,
    verify_theorem_citations,
)
from chord_v80.hub.json_strict import (
    dumps_strict_rfc8259,
    loads_strict_rfc8259,
    strict_equal,
    validate_bool,
    validate_int,
    validate_int_list,
    validate_mapping,
    validate_nonempty_str,
    validate_positive_timeout,
)
from chord_v80.hub.provenance import (
    DEFAULT_REPO_ROOT,
    lake_hash_bytes,
    lake_hash_text,
    lean_hash_str,
    lean_mix_hash,
    parse_module_lean_args,
    require_nonsynthetic_trace,
    resolve_contained_path,
    resolve_repo_root,
    sha256_file,
    verify_lean_build_provenance,
    verify_lean_source_hashes,
)
from chord_v80.hub.spec import evaluate_pareto_hub_spec_v80
from chord_v80.hub.specs_schema import (
    DEFAULT_SPECS_FILENAME,
    DEFAULT_SPECS_PATH,
    SCHEMA_VERSION_V80,
    load_lean_certified_specs,
    validate_specs_schema,
)

ORACLE_SCHEMA_VERSION_V80 = "chord.v8_0.lean_oracle.v1"

# Backward-compatible underscore aliases used by internal tests/checkers
_validate_int = validate_int
_validate_bool = validate_bool
_validate_nonempty_str = validate_nonempty_str
_validate_positive_timeout = validate_positive_timeout
_validate_int_list = validate_int_list
_validate_mapping = validate_mapping
_validate_specs_schema = validate_specs_schema
_resolve_contained_path = resolve_contained_path
_parse_module_lean_args = parse_module_lean_args
_require_nonsynthetic_trace = require_nonsynthetic_trace


def find_lake_executable() -> str | None:
    """Locate the Lean 4 ``lake`` executable on PATH or under ``~/.elan/bin/lake``."""
    found = shutil.which("lake")
    if found:
        return found
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file() and os.access(elan_lake, os.X_OK):
        return str(elan_lake)
    return None


def _is_prebuilt_bin_provenance_fresh(exe_name: str, repo_root: Path) -> bool:
    """Cryptographically verify ``.olean`` bytes AND target executable binary bytes before trusting prebuilt exe."""
    built_bin = repo_root / ".lake" / "build" / "bin" / exe_name
    if not (built_bin.is_file() and os.access(built_bin, os.X_OK)):
        return False
    try:
        verify_lean_build_provenance(
            repo_root=repo_root,
            verify_olean_bytes=True,
            verify_exe_binaries=True,
            target_executables=(exe_name,),
        )
    except (ValueError, OSError):
        return False
    return True


def _build_lean_exe_cmd(
    exe_name: str,
    *,
    repo_root: Path,
    prefer_built_bin: bool = False,
) -> tuple[list[str], dict[str, str]]:
    validate_nonempty_str(exe_name, "exe_name")
    validate_bool(prefer_built_bin, "prefer_built_bin")
    env = dict(os.environ)
    lake = find_lake_executable()
    if lake is not None:
        lake_dir = str(Path(lake).parent)
        cur_path = env.get("PATH", "")
        if lake_dir not in cur_path.split(os.pathsep):
            env["PATH"] = f"{lake_dir}{os.pathsep}{cur_path}" if cur_path else lake_dir
    built_bin = repo_root / ".lake" / "build" / "bin" / exe_name
    bin_fresh = _is_prebuilt_bin_provenance_fresh(exe_name, repo_root)
    if lake is not None and (not prefer_built_bin or not bin_fresh):
        return [lake, "exe", exe_name], env
    if bin_fresh:
        return ([lake, "env", str(built_bin)], env) if lake is not None else ([str(built_bin)], env)
    if lake is not None:
        return [lake, "exe", exe_name], env
    raise FileNotFoundError(f"Neither `lake` nor provenance-verified `.lake/build/bin/{exe_name}` was found")


def export_lean_specs_bytes(
    *,
    repo_root: str | Path | None = None,
    timeout_s: float = 180.0,
    prefer_built_bin: bool = False,
    strict_disk_modules: bool = True,
) -> bytes:
    """Run ``chord_export_specs`` and return its exact canonical UTF-8 JSON bytes."""
    root = resolve_repo_root(repo_root)
    t_out = validate_positive_timeout(timeout_s, "timeout_s")
    validate_bool(strict_disk_modules, "strict_disk_modules")
    cmd, env = _build_lean_exe_cmd("chord_export_specs", repo_root=root, prefer_built_bin=prefer_built_bin)
    cmd.extend(["--repo-root", str(root)])
    if strict_disk_modules:
        cmd.append("--strict-disk-modules")
    proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, timeout=t_out, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"`{' '.join(cmd)}` failed (exit {proc.returncode}): {err}")
    parsed = loads_strict_rfc8259(proc.stdout)
    if not isinstance(parsed, dict) or parsed.get("schema_version") != SCHEMA_VERSION_V80:
        raise ValueError("chord_export_specs emitted invalid or mismatched schema_version JSON")
    validate_specs_schema(parsed)
    return proc.stdout


def _run_oracle_request(
    req_obj: Mapping[str, Any],
    *,
    repo_root: Path,
    timeout_s: float,
    prefer_built_bin: bool,
) -> dict[str, Any]:
    req_bytes = (dumps_strict_rfc8259(req_obj) + "\n").encode("utf-8")
    cmd, env = _build_lean_exe_cmd("chord_oracle", repo_root=repo_root, prefer_built_bin=prefer_built_bin)
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        input=req_bytes,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"chord_oracle failed (exit {proc.returncode}): {err}")
    resp = loads_strict_rfc8259(proc.stdout)
    if not isinstance(resp, dict):
        raise ValueError(f"chord_oracle must return a JSON object, got {type(resp).__name__}")
    if resp.get("schema_version") != ORACLE_SCHEMA_VERSION_V80:
        raise ValueError(f"chord_oracle schema_version mismatch: got {resp.get('schema_version')!r}")
    if not validate_bool(resp.get("ok"), "chord_oracle.ok") or "error" in resp:
        raise RuntimeError(f"chord_oracle returned error: {resp.get('error')!r}")
    return resp


def call_lean_oracle(
    op: str,
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    repo_root: str | Path | None = None,
    timeout_s: float = 120.0,
    prefer_built_bin: bool = True,
) -> dict[str, Any]:
    """Execute one batch differential request against ``chord_oracle`` (strict RFC-8259)."""
    op_name = validate_nonempty_str(op, "op")
    root = resolve_repo_root(repo_root)
    t_out = validate_positive_timeout(timeout_s, "timeout_s")

    if isinstance(payload, Mapping):
        if "op" in payload:
            raise ValueError("payload must not contain reserved key 'op'")
        cases = payload.get("cases")
        if not isinstance(cases, list):
            raise ValueError("payload mapping must contain a 'cases' list")
        req_obj: dict[str, Any] = {"op": op_name, **dict(payload)}
    elif isinstance(payload, (list, tuple)):
        cases = list(payload)
        req_obj = {"op": op_name, "cases": cases}
    else:
        raise ValueError(f"payload must be a mapping or sequence of cases, got {type(payload).__name__}")

    resp = _run_oracle_request(req_obj, repo_root=root, timeout_s=t_out, prefer_built_bin=prefer_built_bin)
    case_count = validate_int(resp.get("case_count"), "chord_oracle.case_count", min_val=0)
    results = resp.get("results")
    if (
        resp.get("op") != op_name
        or case_count != len(cases)
        or not isinstance(results, list)
        or len(results) != len(cases)
        or not all(isinstance(r, dict) for r in results)
    ):
        raise ValueError("chord_oracle response header/results mismatch")
    return resp


def call_lean_oracle_multi(
    requests: Sequence[Mapping[str, Any]],
    *,
    repo_root: str | Path | None = None,
    timeout_s: float = 180.0,
    prefer_built_bin: bool = True,
) -> list[dict[str, Any]]:
    """Execute multiple batch ops in ONE ``chord_oracle`` subprocess."""
    if not isinstance(requests, (list, tuple)) or len(requests) == 0:
        raise ValueError("requests must be a non-empty sequence of {'op': ..., 'cases': [...]} dicts")
    root = resolve_repo_root(repo_root)
    t_out = validate_positive_timeout(timeout_s, "timeout_s")
    clean_reqs: list[dict[str, Any]] = []
    for idx, req in enumerate(requests):
        if not isinstance(req, Mapping):
            raise ValueError(f"requests[{idx}] must be a mapping")
        op_name = validate_nonempty_str(req.get("op"), f"requests[{idx}].op")
        cases = req.get("cases")
        if not isinstance(cases, list):
            raise ValueError(f"requests[{idx}].cases must be a list")
        clean_reqs.append({"op": op_name, "cases": cases})

    resp = _run_oracle_request(
        {"requests": clean_reqs},
        repo_root=root,
        timeout_s=t_out,
        prefer_built_bin=prefer_built_bin,
    )
    responses = resp.get("responses")
    if not isinstance(responses, list) or len(responses) != len(clean_reqs):
        raise ValueError("chord_oracle multi-op responses length mismatch")
    for idx, (req, sub) in enumerate(zip(clean_reqs, responses, strict=True)):
        if not isinstance(sub, dict):
            raise ValueError(f"chord_oracle multi-op responses[{idx}] must be a JSON object")
        sub_count = validate_int(sub.get("case_count"), f"responses[{idx}].case_count", min_val=0)
        results = sub.get("results")
        if (
            sub.get("op") != req["op"]
            or sub_count != len(req["cases"])
            or not isinstance(results, list)
            or len(results) != len(req["cases"])
            or not all(isinstance(r, dict) for r in results)
        ):
            raise ValueError(f"chord_oracle multi-op responses[{idx}] shape/header mismatch")
    return responses


__all__ = [
    "DEFAULT_REPO_ROOT",
    "DEFAULT_SPECS_FILENAME",
    "DEFAULT_SPECS_PATH",
    "LeanTheoremBinding",
    "ORACLE_SCHEMA_VERSION_V80",
    "SCHEMA_VERSION_V80",
    "_is_prebuilt_bin_provenance_fresh",
    "_parse_module_lean_args",
    "_require_nonsynthetic_trace",
    "_resolve_contained_path",
    "_validate_bool",
    "_validate_int",
    "_validate_int_list",
    "_validate_mapping",
    "_validate_nonempty_str",
    "_validate_positive_timeout",
    "_validate_specs_schema",
    "call_lean_oracle",
    "call_lean_oracle_multi",
    "dumps_strict_rfc8259",
    "evaluate_pareto_hub_spec_v80",
    "export_lean_specs_bytes",
    "extract_static_lean_citations",
    "extract_static_lean_citations_from_source",
    "find_lake_executable",
    "get_registered_lean_theorems",
    "lake_hash_bytes",
    "lake_hash_text",
    "lean_hash_str",
    "lean_mix_hash",
    "lean_theorem",
    "load_lean_certified_specs",
    "loads_strict_rfc8259",
    "sha256_file",
    "strict_equal",
    "verify_lean_build_provenance",
    "verify_lean_source_hashes",
    "verify_theorem_citations",
]
