# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""111-cell calibration axis taxonomy, records, and strict JSON/JSONL manifest loader."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_CHAT_TOOL_MODES_V80,
    CANONICAL_CODE_FAMILIES_V80,
    CANONICAL_CODE_MODES_V80,
    CANONICAL_JSON_MODES_V80,
    CANONICAL_MATH_MODES_V80,
    CANONICAL_MIN_ROWS_PER_CELL_V80,
    CANONICAL_MULTILINGUAL_FAMILIES_V80,
    CANONICAL_REGIMES_V80,
    CANONICAL_TOTAL_CELLS_V80,
    _check_bool,
    _check_float,
    _check_int,
    _check_nonempty_str_v80,
    _check_optional_str_v80,
    _reject_nonstandard_json_constant,
    _validate_sha256_hex_v80,
    _validate_strict_json_value_v80,
)


@dataclass(frozen=True)
class CalibrationAxisSpec:
    """One cell of the deterministic calibration catalogue (canonical 111 cells: IDs 0..110)."""

    cell_id: int
    axis: str
    family: str
    mode: str
    regime: str
    min_tokens: int
    max_tokens: int
    target_mass: float
    min_feature_rows: int = 64
    required: bool = True

    def validate(self) -> None:
        _check_int(self.cell_id, "cell_id", min_val=0)
        if not isinstance(self.axis, str) or not self.axis.strip():
            raise ValueError("axis must be a non-empty string")
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("family must be a non-empty string")
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError("mode must be a non-empty string")
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError("regime must be a non-empty string")
        lo = _check_int(self.min_tokens, "min_tokens", min_val=1)
        _check_int(self.max_tokens, "max_tokens", min_val=lo)
        _check_float(self.target_mass, "target_mass", min_val=0.0, max_val=1.0)
        _check_int(self.min_feature_rows, "min_feature_rows", min_val=1)
        _check_bool(self.required, "required")

    @property
    def canonical_domain(self) -> str:
        """Map primary axis to one of `mv80.CANONICAL_DOMAINS_V80` (`§4.18.3`)."""
        ax = self.axis.lower()
        if ax == "code":
            return "code"
        if ax == "math":
            return "math"
        if ax == "json":
            return "json"
        if ax == "multilingual":
            return "multilingual"
        if ax == "chat_tool" and self.mode == "tool_interaction":
            return "json"
        return "prose"


def build_canonical_111_axes_v80(
    *,
    target_masses: Sequence[float] | None = None,
    min_feature_rows: int = CANONICAL_MIN_ROWS_PER_CELL_V80,
) -> tuple[CalibrationAxisSpec, ...]:
    """Generate the exact deterministic 111-cell catalogue (`0..110`, `Chord.V80.CalibrationCoverage.cells`):
    - `0–74`:   Code (`5 families × 5 modes × 3 regimes = 75`)
    - `75–80`:  Math (`2 modes × 3 regimes = 6`)
    - `81–86`:  JSON (`2 modes × 3 regimes = 6`)
    - `87–104`: Multilingual (`6 script families × 3 regimes = 18`)
    - `105–110`: Chat/tool (`2 modes × 3 regimes = 6`)
    """
    m_rows = _check_int(min_feature_rows, "min_feature_rows", min_val=1)
    if target_masses is not None:
        if len(target_masses) != CANONICAL_TOTAL_CELLS_V80:
            raise ValueError(f"target_masses must have length {CANONICAL_TOTAL_CELLS_V80}, got {len(target_masses)}")
        masses = [_check_float(x, f"target_masses[{i}]", min_val=0.0) for i, x in enumerate(target_masses)]
        s_m = sum(masses)
        if not (math.isfinite(s_m) and abs(s_m - 1.0) <= 1e-6):
            raise ValueError(f"target_masses must sum to 1.0 within 1e-6, got {s_m}")
    else:
        masses = [1.0 / float(CANONICAL_TOTAL_CELLS_V80)] * CANONICAL_TOTAL_CELLS_V80

    specs: list[CalibrationAxisSpec] = []
    cid = 0
    for fam in CANONICAL_CODE_FAMILIES_V80:
        for mode in CANONICAL_CODE_MODES_V80:
            for reg, lo, hi in CANONICAL_REGIMES_V80:
                specs.append(CalibrationAxisSpec(cid, "code", fam, mode, reg, lo, hi, masses[cid], m_rows, True))
                cid += 1
    for mode in CANONICAL_MATH_MODES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(CalibrationAxisSpec(cid, "math", "math", mode, reg, lo, hi, masses[cid], m_rows, True))
            cid += 1
    for mode in CANONICAL_JSON_MODES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(CalibrationAxisSpec(cid, "json", "json", mode, reg, lo, hi, masses[cid], m_rows, True))
            cid += 1
    for fam in CANONICAL_MULTILINGUAL_FAMILIES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(CalibrationAxisSpec(cid, "multilingual", fam, "prose", reg, lo, hi, masses[cid], m_rows, True))
            cid += 1
    for mode in CANONICAL_CHAT_TOOL_MODES_V80:
        for reg, lo, hi in CANONICAL_REGIMES_V80:
            specs.append(
                CalibrationAxisSpec(cid, "chat_tool", "chat_tool", mode, reg, lo, hi, masses[cid], m_rows, True)
            )
            cid += 1
    assert cid == CANONICAL_TOTAL_CELLS_V80
    return tuple(specs)


def validate_axes_catalogue_v80(
    axes: Sequence[CalibrationAxisSpec],
    *,
    require_canonical_111: bool = False,
) -> tuple[CalibrationAxisSpec, ...]:
    """Validate cell IDs, bounds, uniqueness, and target-mass normalization."""
    if not axes:
        raise ValueError("axes catalogue must be non-empty")
    if require_canonical_111 and len(axes) != CANONICAL_TOTAL_CELLS_V80:
        raise ValueError(f"Canonical catalogue requires exactly {CANONICAL_TOTAL_CELLS_V80} cells, got {len(axes)}")
    seen: set[int] = set()
    total_mass = 0.0
    out: list[CalibrationAxisSpec] = []
    for idx, ax in enumerate(axes):
        if not isinstance(ax, CalibrationAxisSpec):
            raise ValueError(f"axes[{idx}] must be CalibrationAxisSpec, got {type(ax).__name__}")
        ax.validate()
        if ax.cell_id in seen:
            raise ValueError(f"Duplicate cell_id {ax.cell_id} in axes catalogue")
        if ax.cell_id != idx:
            raise ValueError(f"axes must be densely indexed 0..N-1 in order: axes[{idx}].cell_id={ax.cell_id}")
        seen.add(ax.cell_id)
        total_mass += ax.target_mass
        out.append(ax)
    if not (math.isfinite(total_mass) and abs(total_mass - 1.0) <= 1e-6):
        raise ValueError(f"Sum of axes target_mass must equal 1.0 within 1e-6, got {total_mass}")
    return tuple(out)


@dataclass(frozen=True)
class CalibrationRecordV80:
    """Single provenance-tracked text record entering deterministic split & active selection."""

    record_id: str
    text: str
    cell_id: int
    source_id: str
    repo_id: str | None = None
    file_id: str | None = None
    task_id: str | None = None
    prompt: str | None = None
    content_sha256: str | None = None
    parent_ids: tuple[str, ...] = ()
    behavior_labels: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, *, max_cell_id: int | None = None) -> None:
        """Fail-closed validation of all fields (`B13`): rejects NaN/Inf metadata, empty strings, bad types."""
        _check_nonempty_str_v80(self.record_id, "record_id")
        _check_nonempty_str_v80(self.text, f"record[{self.record_id}].text")
        _check_int(self.cell_id, f"record[{self.record_id}].cell_id", min_val=0, max_val=max_cell_id)
        _check_nonempty_str_v80(self.source_id, f"record[{self.record_id}].source_id")
        _check_optional_str_v80(self.repo_id, f"record[{self.record_id}].repo_id")
        _check_optional_str_v80(self.file_id, f"record[{self.record_id}].file_id")
        _check_optional_str_v80(self.task_id, f"record[{self.record_id}].task_id")
        _check_optional_str_v80(self.prompt, f"record[{self.record_id}].prompt")
        _validate_sha256_hex_v80(self.content_sha256, f"record[{self.record_id}].content_sha256")
        if not isinstance(self.parent_ids, (tuple, list)):
            raise ValueError(f"record[{self.record_id}].parent_ids must be tuple/list of str")
        for i, pid in enumerate(self.parent_ids):
            _check_nonempty_str_v80(pid, f"record[{self.record_id}].parent_ids[{i}]")
        if not isinstance(self.behavior_labels, (tuple, list)):
            raise ValueError(f"record[{self.record_id}].behavior_labels must be tuple/list of str")
        valid_beh = set(CANONICAL_BEHAVIOR_STATES_V80)
        for i, bl in enumerate(self.behavior_labels):
            _check_nonempty_str_v80(bl, f"record[{self.record_id}].behavior_labels[{i}]")
            if bl not in valid_beh:
                raise ValueError(
                    f"record[{self.record_id}].behavior_labels[{i}]={bl!r} not in canonical behavior states"
                )
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"record[{self.record_id}].metadata must be a Mapping")
        _validate_strict_json_value_v80(self.metadata, f"record[{self.record_id}].metadata")


def load_dataset_manifest_v80(
    path_or_text: str | Path,
    *,
    is_text: bool = False,
) -> list[CalibrationRecordV80]:
    """Strict RFC-8259 dataset manifest loader supporting BOTH JSON arrays and multi-record JSONL (`B13`).
    Rejects NaN/Infinity constants, type coercions (`True -> 1`, `0.9 -> 0`, `NaN -> 'nan'`),
    empty text/IDs, and preserves `content_sha256`."""
    raw_text = str(path_or_text) if is_text else Path(path_or_text).read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Dataset manifest is empty")
    items: list[Any]
    if stripped.startswith("["):
        parsed = json.loads(stripped, parse_constant=_reject_nonstandard_json_constant)
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset manifest must decode to a list of record objects")
        items = parsed
    else:
        # Multi-record JSONL (or single JSON object on one line)
        items = []
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            s_line = line.strip()
            if not s_line:
                continue
            obj = json.loads(s_line, parse_constant=_reject_nonstandard_json_constant)
            if not isinstance(obj, dict):
                raise ValueError(f"Manifest line {lineno} must be a JSON object, got {type(obj).__name__}")
            items.append(obj)
    if not items:
        raise ValueError("Dataset manifest contains 0 records")

    records: list[CalibrationRecordV80] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"Manifest item[{idx}] must be a JSON object, got {type(item).__name__}")
        for req_k in ("record_id", "text", "cell_id"):
            if req_k not in item:
                raise ValueError(f"Manifest item[{idx}] missing required key {req_k!r}")
        rec_id = _check_nonempty_str_v80(item["record_id"], f"manifest[{idx}].record_id")
        txt = _check_nonempty_str_v80(item["text"], f"manifest[{idx}].text")
        c_id = _check_int(item["cell_id"], f"manifest[{idx}].cell_id", min_val=0)
        src_raw = item["source_id"] if "source_id" in item else "manifest"
        src_id = _check_nonempty_str_v80(src_raw, f"manifest[{idx}].source_id")

        p_ids_raw = item.get("parent_ids", ())
        if not isinstance(p_ids_raw, (list, tuple)):
            raise ValueError(f"manifest[{idx}].parent_ids must be list/tuple")
        p_ids = tuple(_check_nonempty_str_v80(p, f"manifest[{idx}].parent_ids[{j}]") for j, p in enumerate(p_ids_raw))

        b_lbl_raw = item.get("behavior_labels", ())
        if not isinstance(b_lbl_raw, (list, tuple)):
            raise ValueError(f"manifest[{idx}].behavior_labels must be list/tuple")
        b_lbl = tuple(
            _check_nonempty_str_v80(b, f"manifest[{idx}].behavior_labels[{j}]") for j, b in enumerate(b_lbl_raw)
        )

        meta_raw = item.get("metadata", {})
        if not isinstance(meta_raw, Mapping):
            raise ValueError(f"manifest[{idx}].metadata must be a JSON object")
        _validate_strict_json_value_v80(meta_raw, f"manifest[{idx}].metadata")

        rec = CalibrationRecordV80(
            record_id=rec_id,
            text=txt,
            cell_id=c_id,
            source_id=src_id,
            repo_id=_check_optional_str_v80(item.get("repo_id"), f"manifest[{idx}].repo_id"),
            file_id=_check_optional_str_v80(item.get("file_id"), f"manifest[{idx}].file_id"),
            task_id=_check_optional_str_v80(item.get("task_id"), f"manifest[{idx}].task_id"),
            prompt=_check_optional_str_v80(item.get("prompt"), f"manifest[{idx}].prompt"),
            content_sha256=_validate_sha256_hex_v80(item.get("content_sha256"), f"manifest[{idx}].content_sha256"),
            parent_ids=p_ids,
            behavior_labels=b_lbl,
            metadata=dict(meta_raw),
        )
        rec.validate()
        records.append(rec)
    return records
