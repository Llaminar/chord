# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict RFC-8259 JSON serialization, exact recursive equality, and scalar/mapping validators."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r} rejected (strict RFC-8259)")
        out[k] = v
    return out


def _reject_json_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} rejected (strict RFC-8259)")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Overflowed/non-finite JSON number {token!r} rejected (strict RFC-8259)")
    return val


def loads_strict_rfc8259(raw: str | bytes) -> Any:
    """Parse JSON strictly per RFC-8259 (rejects duplicate keys, NaN, Infinity, and overflow floats)."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(text, str):
        raise TypeError(f"Expected str or bytes for JSON input, got {type(raw).__name__}")
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_json_nonfinite,
        parse_float=_parse_finite_float,
    )


def dumps_strict_rfc8259(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize JSON strictly per RFC-8259 (allow_nan=False, deterministic key order)."""
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via temporary sibling + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def validate_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be int (not bool), got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {type(val).__name__}: {val!r}")
    return val


def validate_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val


def validate_positive_timeout(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fval


def validate_int_list(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    exact_len: int | None = None,
) -> list[int]:
    if not isinstance(val, list):
        raise ValueError(f"{name} must be a list of ints, got {type(val).__name__}")
    if exact_len is not None and len(val) != exact_len:
        raise ValueError(f"{name} must have length {exact_len}, got {len(val)}")
    return [validate_int(x, f"{name}[{i}]", min_val=min_val) for i, x in enumerate(val)]


def validate_mapping(val: Any, name: str, *, non_empty: bool = False) -> Mapping[str, Any]:
    if not isinstance(val, Mapping):
        raise ValueError(f"{name} must be a JSON object, got {type(val).__name__}")
    if non_empty and len(val) == 0:
        raise ValueError(f"{name} must be a non-empty JSON object")
    return val


def strict_equal(a: Any, b: Any) -> bool:
    """Recursive exact type-preserving equality (`True != 1`, `1.0 != 1`, `[1, 0] != [True, False]`)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and a == b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    return bool(a == b)
