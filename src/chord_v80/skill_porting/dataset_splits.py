# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Disjoint MBPP/HumanEval split partitioning, canonical AST deduplication, and split provenance."""

from __future__ import annotations

import ast
import hashlib
import unicodedata
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from chord_v80.hub.run_provenance import hash_dataset_splits_v80
from chord_v80.skill_porting.prompts import _format_mbpp_prompt, _normalize_mbpp_test_setup

MBPP_PINNED_REVISION_V80 = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"

# Exact 50 sanitized MBPP task IDs previously evaluated in l4_v73_real_code_skill_porting_mbpp.json
HISTORICAL_MBPP_50_TASK_IDS_V80: tuple[int, ...] = (
    11, 12, 14, 16, 17, 18, 19, 20, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 74, 75, 77, 79, 80, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
    93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_prompt_hash_v80(prompt_text: str) -> str:
    """Compute SHA-256 over NFKC-normalized, case-folded, whitespace-collapsed prompt text."""
    norm = " ".join(unicodedata.normalize("NFKC", str(prompt_text)).casefold().split())
    return _sha256_str(norm)


def canonical_code_ast_hash_v80(code_text: str) -> str:
    """Compute SHA-256 over canonical Python AST dump (falling back to whitespace-collapsed code)."""
    cleaned = str(code_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(cleaned)
        return _sha256_str(ast.dump(tree, include_attributes=False))
    except (SyntaxError, ValueError):
        return _sha256_str(" ".join(cleaned.split()))


def normalize_coding_task_row_v80(
    row: Mapping[str, Any],
    *,
    source_dataset: str = "mbpp",
) -> dict[str, Any]:
    """Normalize an MBPP (full/sanitized) or HumanEval row into a unified task dictionary."""
    if source_dataset == "humaneval":
        raw_tid = str(row.get("task_id", ""))
        prompt = str(row.get("prompt", ""))
        canonical = str(row.get("canonical_solution", ""))
        entry_point = str(row.get("entry_point", "solve"))
        test_code = str(row.get("test", ""))
        code = prompt + canonical
        test_list = [f"{test_code}\ncheck({entry_point})"] if test_code.strip() else []
        return {
            "task_id": raw_tid,
            "prompt": prompt,
            "code": code,
            "test_list": test_list,
            "test_setup_code": "",
            "test_imports": [],
            "source_dataset": "humaneval",
        }

    tid = int(row["task_id"])
    prompt = str(row.get("prompt") or row.get("text") or "").strip()
    code = str(row.get("code", "")).strip()
    test_list = [str(t) for t in row.get("test_list", ())]
    raw_imports = row.get("test_imports", ())
    test_imports = [raw_imports] if isinstance(raw_imports, str) else [str(x) for x in raw_imports]
    return {
        "task_id": tid,
        "prompt": prompt,
        "code": code,
        "test_list": test_list,
        "test_setup_code": str(row.get("test_setup_code") or ""),
        "test_imports": test_imports,
        "source_dataset": str(source_dataset),
    }


def compute_task_fingerprints_v80(task: Mapping[str, Any]) -> dict[str, str]:
    """Return canonical prompt, AST code, formatted-header, and test-harness SHA-256 fingerprints."""
    prompt_text = str(task.get("prompt") or task.get("text") or "")
    code_text = str(task.get("code") or "")
    formatted_header, _ = _format_mbpp_prompt(task)
    setup_norm = _normalize_mbpp_test_setup(task)
    tests_norm = "\n".join(str(t).strip() for t in task.get("test_list", ()))
    return {
        "task_id_key": f"tid:{task['task_id']}",
        "prompt_sha256": canonical_prompt_hash_v80(prompt_text),
        "code_ast_sha256": canonical_code_ast_hash_v80(code_text),
        "formatted_prompt_sha256": _sha256_str(formatted_header),
        "tests_sha256": _sha256_str(f"{setup_norm}\n---\n{tests_norm}"),
    }


class _UnionFind:
    """Disjoint-set union for connected-component deduplication across splits."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


@dataclass(frozen=True)
class DisjointCodingSplitsV80:
    """Strictly disjoint whole-document splits for 9-arm skill-transfer trials."""

    cal_train: tuple[dict[str, Any], ...]
    internal_val: tuple[dict[str, Any], ...]
    donor_screen_val: tuple[dict[str, Any], ...]
    functional_val: tuple[dict[str, Any], ...]
    functional_test: tuple[dict[str, Any], ...]
    dedup_functional_test: tuple[dict[str, Any], ...]
    fresh_test_ids: tuple[Any, ...]
    dedup_test_ids: tuple[Any, ...]
    removed_collisions: dict[str, list[Any]]
    split_manifest: dict[str, list[dict[str, Any]]]
    split_hashes: dict[str, str]


def partition_disjoint_mbpp_splits_v80(
    *,
    mbpp_full_train: Sequence[Mapping[str, Any]],
    mbpp_full_val: Sequence[Mapping[str, Any]],
    mbpp_san_val: Sequence[Mapping[str, Any]],
    mbpp_san_test: Sequence[Mapping[str, Any]],
    mbpp_full_test: Sequence[Mapping[str, Any]] = (),
    min_test_tasks: int = 200,
    max_test_tasks: int | None = None,
    internal_val_fraction: float = 0.25,
    historical_eval_ids: Sequence[int] = HISTORICAL_MBPP_50_TASK_IDS_V80,
    extra_test_tasks: Sequence[Mapping[str, Any]] = (),
) -> DisjointCodingSplitsV80:
    """Partition MBPP (plus optional extra test tasks) into strictly disjoint connected components.

    - Union-find runs over ALL rows BEFORE applying ``max_test_tasks`` so transitive collision
      bridges are never dropped (B04).
    - Enforces ``len(dedup_test_ids) >= min_test_tasks`` (unique independent components, B03).
    - Includes test assertions & setup code in ``split_manifest`` & ``split_hashes`` (B14).
    """
    if min_test_tasks < 1:
        raise ValueError(f"min_test_tasks must be >= 1, got {min_test_tasks}")
    if not (0.0 < internal_val_fraction < 0.8):
        raise ValueError(f"internal_val_fraction must be in (0, 0.8), got {internal_val_fraction}")
    if max_test_tasks is not None and max_test_tasks < min_test_tasks:
        raise ValueError(f"max_test_tasks ({max_test_tasks}) < min_test_tasks ({min_test_tasks})")

    norm_san_test = [normalize_coding_task_row_v80(r, source_dataset="mbpp_sanitized_test") for r in mbpp_san_test]
    norm_extra_test = [
        normalize_coding_task_row_v80(r, source_dataset=str(r.get("source_dataset", "humaneval")))
        for r in extra_test_tasks
    ]
    norm_test_all = norm_san_test + norm_extra_test
    if len(norm_test_all) < min_test_tasks:
        raise ValueError(
            f"Only {len(norm_test_all)} functional test tasks provided, fewer than min_test_tasks={min_test_tasks}"
        )

    norm_san_val = [normalize_coding_task_row_v80(r, source_dataset="mbpp_sanitized_val") for r in mbpp_san_val]
    norm_full_val = [normalize_coding_task_row_v80(r, source_dataset="mbpp_full_val") for r in mbpp_full_val]
    norm_full_train = [normalize_coding_task_row_v80(r, source_dataset="mbpp_full_train") for r in mbpp_full_train]
    norm_full_test = [normalize_coding_task_row_v80(r, source_dataset="mbpp_full_test") for r in mbpp_full_test]

    # Run connected-component union-find across ALL rows BEFORE any max_test_tasks truncation (B04)!
    tagged_rows: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    for role, rows in (
        ("test", norm_test_all),
        ("full_test_audit", norm_full_test),
        ("func_val", norm_san_val),
        ("donor_val", norm_full_val),
        ("train", norm_full_train),
    ):
        for r in rows:
            tagged_rows.append((role, r, compute_task_fingerprints_v80(r)))

    uf = _UnionFind(len(tagged_rows))
    key_owner: dict[tuple[str, str], int] = {}
    for idx, (_role, _row, fp) in enumerate(tagged_rows):
        for k_name in ("task_id_key", "prompt_sha256", "code_ast_sha256", "formatted_prompt_sha256"):
            k = (k_name, fp[k_name])
            prev = key_owner.get(k)
            if prev is None:
                key_owner[k] = idx
            else:
                uf.union(prev, idx)

    test_roots: set[int] = set()
    func_val_roots: set[int] = set()
    donor_val_roots: set[int] = set()
    seen_test_ids: set[Any] = set()
    dedup_test_roots: set[int] = set()
    functional_test: list[dict[str, Any]] = []
    dedup_functional_test: list[dict[str, Any]] = []
    dedup_test_row_roots: list[tuple[dict[str, Any], int]] = []
    dedup_test_ids: list[Any] = []
    removed: dict[str, list[Any]] = {
        "duplicate_test_ids": [],
        "func_val_colliding_test": [],
        "donor_val_colliding_higher": [],
        "train_colliding_higher": [],
        "train_internal_duplicates": [],
    }

    for idx, (role, row, _fp) in enumerate(tagged_rows):
        root = uf.find(idx)
        if role == "test":
            test_roots.add(root)
            tid = row["task_id"]
            if tid in seen_test_ids:
                removed["duplicate_test_ids"].append(tid)
                continue
            seen_test_ids.add(tid)
            if max_test_tasks is None or len(functional_test) < max_test_tasks:
                functional_test.append(row)
                if root not in dedup_test_roots:
                    dedup_test_roots.add(root)
                    dedup_test_ids.append(tid)
                    dedup_functional_test.append(row)
                    dedup_test_row_roots.append((row, root))
        elif role == "full_test_audit":
            test_roots.add(root)

    # B03: Enforce min_test_tasks on UNIQUE INDEPENDENT TEST COMPONENTS (not just raw task_ids)!
    if len(dedup_test_ids) < min_test_tasks:
        raise ValueError(
            f"Only {len(dedup_test_ids)} unique independent functional test components "
            f"(raw={len(functional_test)}), fewer than min_test_tasks={min_test_tasks}"
        )

    functional_val: list[dict[str, Any]] = []
    seen_fval_roots: set[int] = set()
    for idx, (role, row, _fp) in enumerate(tagged_rows):
        if role != "func_val":
            continue
        root = uf.find(idx)
        if root in test_roots or root in seen_fval_roots:
            removed["func_val_colliding_test"].append(row["task_id"])
            continue
        seen_fval_roots.add(root)
        func_val_roots.add(root)
        functional_val.append(row)

    donor_screen_val: list[dict[str, Any]] = []
    seen_dval_roots: set[int] = set()
    higher_val_roots = test_roots | func_val_roots
    for idx, (role, row, _fp) in enumerate(tagged_rows):
        if role != "donor_val":
            continue
        root = uf.find(idx)
        if root in higher_val_roots or root in seen_dval_roots:
            removed["donor_val_colliding_higher"].append(row["task_id"])
            continue
        seen_dval_roots.add(root)
        donor_val_roots.add(root)
        donor_screen_val.append(row)

    clean_train: list[dict[str, Any]] = []
    seen_train_roots: set[int] = set()
    forbidden_train_roots = test_roots | func_val_roots | donor_val_roots
    for idx, (role, row, _fp) in enumerate(tagged_rows):
        if role != "train":
            continue
        root = uf.find(idx)
        if root in forbidden_train_roots:
            removed["train_colliding_higher"].append(row["task_id"])
            continue
        if root in seen_train_roots:
            removed["train_internal_duplicates"].append(row["task_id"])
            continue
        seen_train_roots.add(root)
        clean_train.append(row)

    if len(clean_train) < 4:
        raise RuntimeError(f"Insufficient clean calibration training documents ({len(clean_train)} < 4)")

    n_int_val = max(2, min(len(clean_train) - 2, int(round(len(clean_train) * internal_val_fraction))))
    cal_train = clean_train[:-n_int_val]
    internal_val = clean_train[-n_int_val:]

    role_sets = {
        "cal_train": cal_train,
        "internal_val": internal_val,
        "donor_screen_val": donor_screen_val,
        "functional_val": functional_val,
        "functional_test": functional_test,
    }
    _assert_pairwise_disjoint_v80(role_sets)

    # B04b: Propagate historical-component membership across union-find over ALL rows!
    hist_set = {int(x) for x in historical_eval_ids}
    historical_roots = {
        uf.find(idx)
        for idx, (_role, row, _fp) in enumerate(tagged_rows)
        if isinstance(row["task_id"], int) and row["task_id"] in hist_set
    }
    fresh_functional_test = [r for r, rt in dedup_test_row_roots if rt not in historical_roots]
    fresh_test_ids = tuple(r["task_id"] for r in fresh_functional_test)

    # B14: Bind test assertions, setup code, AND primary dedup + fresh component panels into split hashes!
    manifest_sets = {
        **role_sets,
        "functional_test_primary_dedup": dedup_functional_test,
        "functional_test_fresh": fresh_functional_test,
    }
    split_manifest: dict[str, list[dict[str, Any]]] = {}
    for name, rows in manifest_sets.items():
        entries: list[dict[str, Any]] = []
        for r in rows:
            fp = compute_task_fingerprints_v80(r)
            entries.append(
                {
                    "task_id": r["task_id"],
                    "prompt_sha256": fp["prompt_sha256"],
                    "code_ast_sha256": fp["code_ast_sha256"],
                    "formatted_prompt_sha256": fp["formatted_prompt_sha256"],
                    "tests_sha256": fp["tests_sha256"],
                }
            )
        split_manifest[name] = entries
    split_hashes = hash_dataset_splits_v80(split_manifest)

    return DisjointCodingSplitsV80(
        cal_train=tuple(cal_train),
        internal_val=tuple(internal_val),
        donor_screen_val=tuple(donor_screen_val),
        functional_val=tuple(functional_val),
        functional_test=tuple(functional_test),
        dedup_functional_test=tuple(dedup_functional_test),
        fresh_test_ids=fresh_test_ids,
        dedup_test_ids=tuple(dedup_test_ids),
        removed_collisions=removed,
        split_manifest=split_manifest,
        split_hashes=split_hashes,
    )


def _assert_pairwise_disjoint_v80(role_sets: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    """Fail-closed invariant asserting zero overlap across all roles on task_id, prompt, and AST."""
    seen_keys: dict[tuple[str, str], str] = {}
    for role_name, rows in role_sets.items():
        role_local: set[tuple[str, str]] = set()
        for r in rows:
            fp = compute_task_fingerprints_v80(r)
            for k_name in ("task_id_key", "prompt_sha256", "code_ast_sha256", "formatted_prompt_sha256"):
                k = (k_name, fp[k_name])
                owner = seen_keys.get(k)
                if owner is not None and owner != role_name:
                    raise RuntimeError(
                        f"Split leakage detected between {owner!r} and {role_name!r} on {k_name}={fp[k_name]}"
                    )
                role_local.add(k)
        for k in role_local:
            seen_keys[k] = role_name
