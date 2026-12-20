# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Absolute physical lock on ``functional_test (257)`` via verified development-only manifests.

Zero imports of HuggingFace ``datasets`` or ``chord_v80.skill_porting``. Enforces exact top-level
and split allowlists, recursive deep inspection of every nested container, strict integer counts,
deterministic ``internal_val_sel``/``internal_val_diag`` boundary authentication, exact raw content
byte hashing, and cross-split disjointness across IDs, canonical prompts, ASTs, and prose splits.
"""

from __future__ import annotations

import ast
import hashlib
import unicodedata
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import (
    atomic_write_text,
    dumps_strict_rfc8259,
    loads_strict_rfc8259,
    validate_mapping,
    validate_nonempty_str,
)
from chord_v80.hub.run_provenance import hash_dataset_splits_v80
from chord_v80.skill_discovery.config import (
    ARCHIVED_MBPP_DEV_SPLIT_HASHES_V80,
    DEV_MANIFEST_SCHEMA_V80,
)

FORBIDDEN_TEST_SPLIT_KEYS_V80: frozenset[str] = frozenset(
    {
        "functional_test",
        "functional_test_fresh",
        "functional_test_primary_dedup",
        "mbpp_san_test",
        "mbpp_full_test",
        "test_tasks",
        "test_rows",
        "heldout_test",
    }
)

REQUIRED_DEV_TASK_SPLITS_V80: tuple[str, ...] = (
    "cal_train",
    "internal_val_sel",
    "internal_val_diag",
    "donor_screen_val",
    "functional_val",
)

REQUIRED_PROSE_SPLITS_V80: tuple[str, ...] = ("wt2_train", "wt2_val")

ALLOWED_MANIFEST_TOP_KEYS_V80: frozenset[str] = frozenset(
    {
        "schema_version",
        "functional_test_locked",
        "test_rows_included",
        "selection_boundary",
        "counts",
        "split_hashes",
        "content_hashes",
        "source_metadata",
        "splits",
    }
)

ALLOWED_SPLIT_KEYS_V80: frozenset[str] = frozenset(REQUIRED_DEV_TASK_SPLITS_V80 + REQUIRED_PROSE_SPLITS_V80)
ALLOWED_HASH_KEYS_V80: frozenset[str] = frozenset((*ALLOWED_SPLIT_KEYS_V80, "internal_val"))


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an exact int (not bool/float), got {val!r}")
    return int(val)


def _extract_signature_header_v80(ref_code: str) -> str:
    """Extract leak-free ``def name(args):`` header matching ``skill_porting.prompts`` bit-for-bit."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(ref_code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                args_src = ast.unparse(node.args)
                ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
                return f"{prefix} {node.name}({args_src}){ret_src}:"
    except SyntaxError:
        pass
    for ln in ref_code.splitlines():
        s = ln.lstrip()
        if s.startswith(("def ", "async def ")):
            depth = 0
            in_q: str | None = None
            for i, ch in enumerate(s):
                if in_q is not None:
                    if ch == in_q and (i == 0 or s[i - 1] != "\\"):
                        in_q = None
                    continue
                if ch in ("'", '"'):
                    in_q = ch
                elif ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth = max(0, depth - 1)
                elif ch == ":" and depth == 0:
                    return s[: i + 1].rstrip()
            return s.rstrip()
    return "def solve(*args):"


def format_dev_task_prompt_v80(task: Mapping[str, Any]) -> tuple[str, str]:
    """Build deterministic example-conditioned Python prompt (first test assertion + signature)."""
    prompt_text = str(task.get("prompt") or task.get("text") or "").strip()
    ref_code = str(task.get("code", "")).strip()
    sig_line = _extract_signature_header_v80(ref_code)
    test_list = list(task.get("test_list", ()))
    example_hint = f"# Example: {test_list[0]}\n" if len(test_list) > 0 else ""
    header = f'"""{prompt_text}"""\n{example_hint}{sig_line}\n'
    return header, sig_line


def normalize_dev_test_setup_v80(task: Mapping[str, Any]) -> str:
    """Combine ``test_imports`` and ``test_setup_code`` identically to archived MBPP pins."""
    parts: list[str] = []
    raw_imports = task.get("test_imports", None)
    if isinstance(raw_imports, str) and raw_imports.strip():
        parts.append(raw_imports.strip())
    elif isinstance(raw_imports, (list, tuple)):
        for imp in raw_imports:
            if isinstance(imp, str) and imp.strip():
                parts.append(imp.strip())
    raw_setup = task.get("test_setup_code", None)
    if isinstance(raw_setup, str) and raw_setup.strip():
        parts.append(raw_setup.strip())
    return "\n".join(parts)


def compute_dev_task_fingerprint_v80(task: Mapping[str, Any]) -> dict[str, Any]:
    """Compute canonical task fingerprint matching archived ``#1434`` split hashes bit-for-bit."""
    prompt_text = str(task.get("prompt") or task.get("text") or "")
    prompt_norm = " ".join(unicodedata.normalize("NFKC", prompt_text).casefold().split())
    cleaned = str(task.get("code") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            code_hash = _sha256_str(ast.dump(ast.parse(cleaned), include_attributes=False))
    except (SyntaxError, ValueError):
        code_hash = _sha256_str(" ".join(cleaned.split()))
    formatted_header, _ = format_dev_task_prompt_v80(task)
    setup_norm = normalize_dev_test_setup_v80(task)
    tests_norm = "\n".join(str(t).strip() for t in task.get("test_list", ()))
    return {
        "task_id": task["task_id"],
        "prompt_sha256": _sha256_str(prompt_norm),
        "code_ast_sha256": code_hash,
        "formatted_prompt_sha256": _sha256_str(formatted_header),
        "tests_sha256": _sha256_str(f"{setup_norm}\n---\n{tests_norm}"),
    }


_ROW_LIKE_METADATA_KEYS_V80: frozenset[str] = frozenset(
    {"task_id", "code", "prompt", "text", "test_list", "test_setup_code", "test_imports", "canonical_solution"}
)


def _scan_forbidden_test_keys(obj: Any, *, prefix: str = "") -> None:
    """Recursively reject forbidden test-split keys and smuggled task-row dicts/lists (B01/B02)."""
    if isinstance(obj, Mapping):
        if prefix.startswith("source_metadata"):
            for raw_k in obj.keys():
                if str(raw_k).lower() in _ROW_LIKE_METADATA_KEYS_V80:
                    raise ValueError(
                        f"Row-like task mapping key {str(raw_k)!r} forbidden inside {prefix} (B01/B02)"
                    )
        for raw_k, val in obj.items():
            key = str(raw_k)
            lower_k = key.lower()
            if prefix == "" and lower_k == "functional_test_locked":
                continue
            if lower_k in FORBIDDEN_TEST_SPLIT_KEYS_V80 or "functional_test" in lower_k:
                loc = f"{prefix}.{key}" if prefix else key
                raise ValueError(
                    f"Forbidden test-panel key {loc!r} detected: Stage 1 discovery must never "
                    "load, hash, filter, or touch the locked 257-task MBPP test panel."
                )
            _scan_forbidden_test_keys(val, prefix=f"{prefix}.{key}" if prefix else key)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            if prefix.startswith("source_metadata") and isinstance(item, Mapping):
                raise ValueError(
                    f"Unrecognized row-like mapping collection forbidden inside {prefix}[{idx}] (B01/B02)"
                )
            _scan_forbidden_test_keys(item, prefix=f"{prefix}[{idx}]")
    elif isinstance(obj, str) and prefix.startswith("source_metadata"):
        low_s = obj.strip().lower()
        if low_s in FORBIDDEN_TEST_SPLIT_KEYS_V80 or "functional_test" in low_s:
            raise ValueError(f"Forbidden test-panel reference {obj!r} detected at {prefix!r}")


def _normalize_dev_task(row: Mapping[str, Any], idx: int) -> dict[str, Any]:
    validate_mapping(row, f"task[{idx}]")
    raw_tid = row.get("task_id", f"dev_{idx}")
    if isinstance(raw_tid, int) and not isinstance(raw_tid, bool):
        task_id: int | str = int(raw_tid)
    else:
        task_id = str(raw_tid).strip()
        if not task_id:
            raise ValueError(f"task[{idx}] has empty task_id")
    prompt = validate_nonempty_str(row.get("prompt") or row.get("text"), f"task[{idx}].prompt")
    code = validate_nonempty_str(row.get("code"), f"task[{idx}].code")
    raw_tests = row.get("test_list", [])
    if not isinstance(raw_tests, list) or not all(isinstance(x, str) and x.strip() for x in raw_tests):
        raise ValueError(f"task[{idx}].test_list must be a list of non-empty test strings")
    raw_imp = row.get("test_imports", [])
    test_imports = [raw_imp] if isinstance(raw_imp, str) else [str(x) for x in raw_imp]
    return {
        "task_id": task_id,
        "prompt": prompt,
        "code": code,
        "test_list": [str(x) for x in raw_tests],
        "test_setup_code": str(row.get("test_setup_code") or ""),
        "test_imports": test_imports,
    }


def _assert_dev_splits_disjoint(
    task_splits: Mapping[str, Sequence[Mapping[str, Any]]],
    wt2_train: Sequence[str],
    wt2_val: Sequence[str],
) -> None:
    """Enforce strict cross-split disjointness on task ID, prompt, AST, formatted prompt & prose."""
    seen: dict[tuple[str, str], str] = {}
    for sname, rows in task_splits.items():
        local_keys: set[tuple[str, str]] = set()
        for r in rows:
            fp = compute_dev_task_fingerprint_v80(r)
            keys = (
                ("task_id", str(fp["task_id"])),
                ("prompt_sha256", str(fp["prompt_sha256"])),
                ("code_ast_sha256", str(fp["code_ast_sha256"])),
                ("formatted_prompt_sha256", str(fp["formatted_prompt_sha256"])),
            )
            for k in keys:
                owner = seen.get(k)
                if owner is not None and owner != sname:
                    raise ValueError(f"Cross-split collision on {k[0]}={k[1]!r} between {owner!r} and {sname!r}")
                local_keys.add(k)
        for k in local_keys:
            seen[k] = sname

    tr_norm = {" ".join(s.casefold().split()) for s in wt2_train}
    va_norm = {" ".join(s.casefold().split()) for s in wt2_val}
    if not tr_norm.isdisjoint(va_norm):
        raise ValueError("wt2_train and wt2_val share overlapping prose documents")


def _compute_canonical_dev_hashes(
    *,
    cal_train: Sequence[Mapping[str, Any]],
    internal_val_sel: Sequence[Mapping[str, Any]],
    internal_val_diag: Sequence[Mapping[str, Any]],
    donor_screen_val: Sequence[Mapping[str, Any]],
    functional_val: Sequence[Mapping[str, Any]],
    wt2_train: Sequence[str],
    wt2_val: Sequence[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute canonical fingerprint hashes AND exact raw serialized content hashes."""
    internal_combined = list(internal_val_sel) + list(internal_val_diag)

    def _fp_list(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [compute_dev_task_fingerprint_v80(r) for r in rows]

    split_hashes = hash_dataset_splits_v80(
        {
            "cal_train": _fp_list(cal_train),
            "internal_val": _fp_list(internal_combined),
            "internal_val_sel": _fp_list(internal_val_sel),
            "internal_val_diag": _fp_list(internal_val_diag),
            "donor_screen_val": _fp_list(donor_screen_val),
            "functional_val": _fp_list(functional_val),
            "wt2_train": list(wt2_train),
            "wt2_val": list(wt2_val),
        }
    )
    content_hashes = hash_dataset_splits_v80(
        {
            "cal_train": list(cal_train),
            "internal_val_sel": list(internal_val_sel),
            "internal_val_diag": list(internal_val_diag),
            "donor_screen_val": list(donor_screen_val),
            "functional_val": list(functional_val),
            "wt2_train": list(wt2_train),
            "wt2_val": list(wt2_val),
        }
    )
    return split_hashes, content_hashes


def export_dev_only_manifest_v80(
    *,
    cal_train: Sequence[Mapping[str, Any]],
    internal_val: Sequence[Mapping[str, Any]],
    donor_screen_val: Sequence[Mapping[str, Any]],
    functional_val: Sequence[Mapping[str, Any]],
    wt2_train: Sequence[str],
    wt2_val: Sequence[str],
    output_path: str | Path | None = None,
    expected_dev_hashes: Mapping[str, str] | None = None,
    source_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a strictly development-only MBPP + WT2 manifest with exact content authentication."""
    if source_metadata is not None:
        _scan_forbidden_test_keys(source_metadata, prefix="source_metadata")

    norm_cal = [_normalize_dev_task(r, i) for i, r in enumerate(cal_train)]
    norm_int = [_normalize_dev_task(r, i) for i, r in enumerate(internal_val)]
    norm_don = [_normalize_dev_task(r, i) for i, r in enumerate(donor_screen_val)]
    norm_fun = [_normalize_dev_task(r, i) for i, r in enumerate(functional_val)]
    if len(norm_int) < 2:
        raise ValueError(f"internal_val must contain at least 2 tasks to split sel/diag, got {len(norm_int)}")
    if not norm_cal or not norm_don or not norm_fun:
        raise ValueError("cal_train, donor_screen_val, and functional_val must all be non-empty")

    wt_tr = [validate_nonempty_str(s, f"wt2_train[{i}]") for i, s in enumerate(wt2_train)]
    wt_va = [validate_nonempty_str(s, f"wt2_val[{i}]") for i, s in enumerate(wt2_val)]
    if not wt_tr or not wt_va:
        raise ValueError("wt2_train and wt2_val must both be non-empty")

    mid = len(norm_int) // 2
    norm_sel = norm_int[:mid]
    norm_diag = norm_int[mid:]
    task_splits = {
        "cal_train": norm_cal,
        "internal_val_sel": norm_sel,
        "internal_val_diag": norm_diag,
        "donor_screen_val": norm_don,
        "functional_val": norm_fun,
    }
    _assert_dev_splits_disjoint(task_splits, wt_tr, wt_va)

    split_hashes, content_hashes = _compute_canonical_dev_hashes(
        cal_train=norm_cal,
        internal_val_sel=norm_sel,
        internal_val_diag=norm_diag,
        donor_screen_val=norm_don,
        functional_val=norm_fun,
        wt2_train=wt_tr,
        wt2_val=wt_va,
    )
    if expected_dev_hashes is not None:
        for k, exp_h in expected_dev_hashes.items():
            got_h = split_hashes.get(k)
            if got_h != str(exp_h):
                raise ValueError(f"Development split hash mismatch for {k!r}: got {got_h!r}, expected {exp_h!r}")

    manifest: dict[str, Any] = {
        "schema_version": DEV_MANIFEST_SCHEMA_V80,
        "functional_test_locked": True,
        "test_rows_included": 0,
        "selection_boundary": int(mid),
        "counts": {
            "cal_train": len(norm_cal),
            "internal_val_sel": len(norm_sel),
            "internal_val_diag": len(norm_diag),
            "donor_screen_val": len(norm_don),
            "functional_val": len(norm_fun),
            "wt2_train": len(wt_tr),
            "wt2_val": len(wt_va),
        },
        "split_hashes": split_hashes,
        "content_hashes": content_hashes,
        "source_metadata": dict(source_metadata) if source_metadata is not None else {},
        "splits": {**task_splits, "wt2_train": wt_tr, "wt2_val": wt_va},
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(manifest, indent=2) + "\n")
    return manifest


def load_verified_dev_manifest_v80(
    manifest_path: str | Path,
    *,
    strict_archived_hashes: bool = False,
    expected_manifest_sha256: str | None = None,
    expected_dev_hashes: Mapping[str, str] | None = None,
    expected_content_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load and independently authenticate a dev-only manifest BEFORE trusting its contents (B01/B02)."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Development manifest not found: {path}")
    raw_bytes = path.read_bytes()
    actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_manifest_sha256 is not None:
        exp_sha = str(expected_manifest_sha256).strip().lower()
        if actual_file_sha != exp_sha:
            raise ValueError(
                f"Dev manifest raw SHA-256 mismatch before parse: {actual_file_sha!r} != {exp_sha!r} (B01/B02)"
            )
    raw = loads_strict_rfc8259(raw_bytes.decode("utf-8"))
    validate_mapping(raw, "dev_manifest")
    _scan_forbidden_test_keys(raw)

    extra_top = set(raw.keys()) - ALLOWED_MANIFEST_TOP_KEYS_V80
    if extra_top:
        raise ValueError(f"Unrecognized top-level keys in dev manifest: {sorted(extra_top)}")
    if raw.get("schema_version") != DEV_MANIFEST_SCHEMA_V80:
        raise ValueError(f"Unexpected dev manifest schema: {raw.get('schema_version')!r}")
    n_test = _strict_int(raw.get("test_rows_included"), "test_rows_included")
    if raw.get("functional_test_locked") is not True or n_test != 0:
        raise ValueError("Dev manifest must declare functional_test_locked=True and exact int test_rows_included=0")

    splits = raw.get("splits")
    validate_mapping(splits, "dev_manifest.splits")
    if set(splits.keys()) != ALLOWED_SPLIT_KEYS_V80:
        raise ValueError(f"Dev manifest splits keys must equal allowlist, got {sorted(splits.keys())}")
    for req in REQUIRED_DEV_TASK_SPLITS_V80 + REQUIRED_PROSE_SPLITS_V80:
        if not isinstance(splits[req], list) or len(splits[req]) == 0:
            raise ValueError(f"Dev manifest split {req!r} must be a non-empty list")

    norm_splits: dict[str, Any] = {
        k: [_normalize_dev_task(r, i) for i, r in enumerate(splits[k])] for k in REQUIRED_DEV_TASK_SPLITS_V80
    }
    wt_tr = [validate_nonempty_str(s, f"wt2_train[{i}]") for i, s in enumerate(splits["wt2_train"])]
    wt_va = [validate_nonempty_str(s, f"wt2_val[{i}]") for i, s in enumerate(splits["wt2_val"])]

    counts = raw.get("counts")
    validate_mapping(counts, "dev_manifest.counts")
    if set(counts.keys()) != ALLOWED_SPLIT_KEYS_V80:
        raise ValueError(f"Dev manifest counts keys mismatch: {sorted(counts.keys())}")
    for k in ALLOWED_SPLIT_KEYS_V80:
        expected_n = len(wt_tr) if k == "wt2_train" else (len(wt_va) if k == "wt2_val" else len(norm_splits[k]))
        if _strict_int(counts.get(k), f"counts[{k!r}]") != expected_n:
            raise ValueError(f"Dev manifest count mismatch for {k!r}: {counts.get(k)!r} != {expected_n}")

    tot_int = len(norm_splits["internal_val_sel"]) + len(norm_splits["internal_val_diag"])
    exp_mid = tot_int // 2
    if _strict_int(raw.get("selection_boundary"), "selection_boundary") != exp_mid or len(
        norm_splits["internal_val_sel"]
    ) != exp_mid:
        raise ValueError(
            f"Dev manifest internal_val selection_boundary tampered: expected {exp_mid}, "
            f"got boundary={raw.get('selection_boundary')!r} sel={len(norm_splits['internal_val_sel'])}"
        )

    _assert_dev_splits_disjoint(norm_splits, wt_tr, wt_va)

    recomp_fp, recomp_content = _compute_canonical_dev_hashes(
        cal_train=splits["cal_train"],
        internal_val_sel=splits["internal_val_sel"],
        internal_val_diag=splits["internal_val_diag"],
        donor_screen_val=splits["donor_screen_val"],
        functional_val=splits["functional_val"],
        wt2_train=wt_tr,
        wt2_val=wt_va,
    )
    stored_hashes = raw.get("split_hashes")
    validate_mapping(stored_hashes, "dev_manifest.split_hashes")
    if set(stored_hashes.keys()) != ALLOWED_HASH_KEYS_V80:
        raise ValueError(f"Dev manifest split_hashes keys mismatch: {sorted(stored_hashes.keys())}")
    for k, exp_val in recomp_fp.items():
        if stored_hashes.get(k) != exp_val:
            raise ValueError(f"Dev manifest fingerprint tampered for split {k!r}")

    stored_content = raw.get("content_hashes")
    validate_mapping(stored_content, "dev_manifest.content_hashes")
    if set(stored_content.keys()) != ALLOWED_SPLIT_KEYS_V80:
        raise ValueError(f"Dev manifest content_hashes keys mismatch: {sorted(stored_content.keys())}")
    for k, exp_val in recomp_content.items():
        if stored_content.get(k) != exp_val:
            raise ValueError(f"Dev manifest raw content tampered for split {k!r}")

    req_map = expected_dev_hashes
    if req_map is None and strict_archived_hashes:
        req_map = ARCHIVED_MBPP_DEV_SPLIT_HASHES_V80
    if req_map is not None:
        for k, exp_h in req_map.items():
            if recomp_fp.get(k) != str(exp_h):
                raise ValueError(f"Dev manifest split {k!r} hash {recomp_fp.get(k)!r} != expected {exp_h!r}")
    full_content_auth = False
    if expected_content_hashes is not None:
        if not expected_content_hashes:
            raise ValueError("expected_content_hashes must be non-empty when supplied (B01/B02)")
        for k, exp_c in expected_content_hashes.items():
            if k not in ALLOWED_SPLIT_KEYS_V80:
                raise ValueError(f"Unknown split {k!r} in expected_content_hashes")
            if recomp_content.get(k) != str(exp_c):
                raise ValueError(f"Dev manifest content {k!r} hash {recomp_content.get(k)!r} != expected {exp_c!r}")
        full_content_auth = set(expected_content_hashes.keys()) == ALLOWED_SPLIT_KEYS_V80
    indep_auth = (expected_manifest_sha256 is not None) or full_content_auth
    return {
        **raw,
        "manifest_sha256": actual_file_sha,
        "independently_authenticated": bool(indep_auth),
    }


def build_synthetic_dev_manifest_v80(
    *,
    n_cal: int = 8,
    n_int: int = 6,
    n_donor: int = 4,
    n_val: int = 4,
) -> dict[str, Any]:
    """Construct a deterministic synthetic development-only manifest for CI/self-test."""

    def _make_tasks(prefix: str, count: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            offset = idx + 1
            fn_name = f"add_{prefix}_{offset}"
            rows.append(
                {
                    "task_id": f"syn_{prefix}_{offset}",
                    "prompt": f"Write a Python function {fn_name}(x) that returns x + {offset}.",
                    "code": f"def {fn_name}(x):\n    return x + {offset}\n",
                    "test_list": [f"assert {fn_name}(2) == {2 + offset}"],
                    "test_setup_code": "",
                    "test_imports": [],
                }
            )
        return rows

    wt_train = [
        "The quick brown fox jumps over the lazy dog in an ordinary English paragraph about science.",
        "Historical linguistics examines sound change and morphological evolution across centuries.",
    ]
    wt_val = [
        "Observational astronomy measures spectra of distant stars using optical instruments.",
        "Classical mechanics formulates conservation laws through variational principles.",
    ]
    return export_dev_only_manifest_v80(
        cal_train=_make_tasks("cal", n_cal),
        internal_val=_make_tasks("int", n_int),
        donor_screen_val=_make_tasks("don", n_donor),
        functional_val=_make_tasks("val", n_val),
        wt2_train=wt_train,
        wt2_val=wt_val,
        source_metadata={"synthetic_verification_only": True},
    )
