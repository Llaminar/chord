# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Zero-overhead Lean theorem decorator registry and alias-aware AST citation extractor."""

from __future__ import annotations

import ast
import inspect
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from chord_v80.hub.json_strict import validate_bool, validate_nonempty_str

_F = TypeVar("_F", bound=Callable[..., Any])
_LEAN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)+$")
_FQ_CHORD_REF_RE = re.compile(r"\b(Chord(?:\.[A-Za-z_][A-Za-z0-9_']*){2,})\b")


@dataclass(frozen=True)
class LeanTheoremBinding:
    """Record of one Python callable/class decorated with ``@lean_theorem(...)``."""

    theorems: tuple[str, ...]
    module: str
    qualname: str
    source_file: str | None
    lineno: int | None


_REGISTRY_LOCK = threading.Lock()
_THEOREM_REGISTRY: list[LeanTheoremBinding] = []


def lean_theorem(*names: str) -> Callable[[_F], _F]:
    """Zero-overhead decorator binding a Python callable/class to verified Lean 4 theorem names."""
    if len(names) == 0:
        raise ValueError("@lean_theorem requires at least one Lean theorem name")
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, raw_name in enumerate(names):
        name = validate_nonempty_str(raw_name, f"names[{idx}]")
        if any(ch.isspace() for ch in name) or not _LEAN_IDENT_RE.match(name):
            raise ValueError(
                f"@lean_theorem name {name!r} must be a fully-qualified Lean identifier "
                "(e.g. 'Chord.V80.OutOfCoreStreaming.OOC36')"
            )
        if name in seen:
            raise ValueError(f"Duplicate theorem name {name!r} in @lean_theorem(...)")
        seen.add(name)
        cleaned.append(name)
    names_tuple = tuple(cleaned)

    def _decorator(obj: _F) -> _F:
        src_file: str | None = None
        lineno: int | None = None
        try:
            src_file = inspect.getsourcefile(obj)
            _, lineno = inspect.getsourcelines(obj)
        except (OSError, TypeError):
            pass
        binding = LeanTheoremBinding(
            theorems=names_tuple,
            module=str(getattr(obj, "__module__", "")),
            qualname=str(getattr(obj, "__qualname__", getattr(obj, "__name__", repr(obj)))),
            source_file=src_file,
            lineno=lineno,
        )
        with _REGISTRY_LOCK:
            prev: tuple[str, ...] = getattr(obj, "__lean_theorems__", ())
            merged = tuple(dict.fromkeys((*prev, *names_tuple)))
            setattr(obj, "__lean_theorems__", merged)  # noqa: B010
            _THEOREM_REGISTRY.append(binding)
        return obj

    return _decorator


def get_registered_lean_theorems() -> tuple[LeanTheoremBinding, ...]:
    """Return a thread-safe snapshot of all ``@lean_theorem(...)`` bindings registered in this process."""
    with _REGISTRY_LOCK:
        return tuple(_THEOREM_REGISTRY)


def _extract_attr_chain(expr: ast.expr) -> list[str] | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _collect_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    direct_aliases: set[str] = {"lean_theorem"}
    module_aliases: set[str] = {"lean_bridge_v80", "lean_bridge", "citations"}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            is_bridge_mod = mod_name.endswith(("lean_bridge_v80", "lean_bridge", "citations"))
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "lean_theorem":
                    direct_aliases.add(bound)
                elif alias.name in ("lean_bridge_v80", "lean_bridge", "citations") or (
                    is_bridge_mod and alias.name == "*"
                ):
                    module_aliases.add(bound)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith(("lean_bridge_v80", "lean_bridge", "citations")):
                    module_aliases.add(alias.asname or alias.name)

    assign_pairs: list[tuple[ast.expr, ast.expr]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for tgt in n.targets:
                assign_pairs.append((tgt, n.value))
        elif isinstance(n, ast.AnnAssign) and n.value is not None:
            assign_pairs.append((n.target, n.value))

    for _ in range(8):
        changed = False
        for tgt, val in assign_pairs:
            if not isinstance(tgt, ast.Name):
                continue
            lhs = tgt.id
            chain = _extract_attr_chain(val)
            if chain is None:
                continue
            full_ref = ".".join(chain)
            if (len(chain) == 1 and chain[0] in module_aliases) or full_ref in module_aliases:
                if lhs not in module_aliases:
                    module_aliases.add(lhs)
                    changed = True
            elif len(chain) == 1 and chain[0] in direct_aliases:
                if lhs not in direct_aliases:
                    direct_aliases.add(lhs)
                    changed = True
            elif len(chain) >= 2 and chain[-1] in direct_aliases:
                prefix = ".".join(chain[:-1])
                if prefix in module_aliases or chain[-2] in module_aliases or chain[-1] == "lean_theorem":
                    if lhs not in direct_aliases:
                        direct_aliases.add(lhs)
                        changed = True
        if not changed:
            break
    return direct_aliases, module_aliases


def _extract_meta_tuple(val: ast.expr, filename: str, lineno: int) -> list[dict[str, Any]]:
    if not isinstance(val, (ast.Tuple, ast.List)):
        raise ValueError(
            f"{filename}:{lineno}: __lean_theorems__ must be assigned a static tuple/list of string literals"
        )
    out: list[dict[str, Any]] = []
    for elt in val.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
            raise ValueError(f"{filename}:{lineno}: __lean_theorems__ entries must be static string literals")
        out.append(
            {
                "theorem": elt.value,
                "kind": "metadata_attr",
                "symbol": "__lean_theorems__",
                "file": filename,
                "lineno": lineno,
            }
        )
    return out


def extract_static_lean_citations_from_source(
    source: str,
    *,
    filename: str = "<string>",
    include_fq_string_refs: bool = False,
) -> list[dict[str, Any]]:
    """Statically inspect Python source via AST to collect ``@lean_theorem(...)`` bindings & metadata."""
    validate_bool(include_fq_string_refs, "include_fq_string_refs")
    if not isinstance(source, str):
        raise TypeError(f"source must be str, got {type(source).__name__}")
    tree = ast.parse(source, filename=filename)
    direct_aliases, module_aliases = _collect_aliases(tree)

    def _is_dec(dec: ast.expr) -> ast.Call | None:
        if not isinstance(dec, ast.Call):
            return None
        chain = _extract_attr_chain(dec.func)
        if chain is None:
            return None
        if len(chain) == 1 and chain[0] in direct_aliases:
            return dec
        if len(chain) >= 2 and chain[-1] == "lean_theorem":
            return dec
        if len(chain) >= 2 and chain[-1] in direct_aliases and (
            ".".join(chain[:-1]) in module_aliases or chain[-2] in module_aliases
        ):
            return dec
        return None

    def _is_meta_target(tgt: ast.expr) -> bool:
        return (isinstance(tgt, ast.Name) and tgt.id == "__lean_theorems__") or (
            isinstance(tgt, ast.Attribute) and tgt.attr == "__lean_theorems__"
        )

    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                call = _is_dec(dec)
                if call is None:
                    continue
                if call.keywords:
                    raise ValueError(f"{filename}:{call.lineno}: @lean_theorem does not accept keyword arguments")
                if not call.args:
                    raise ValueError(f"{filename}:{call.lineno}: @lean_theorem requires >= 1 string literal argument")
                for arg in call.args:
                    if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                        raise ValueError(
                            f"{filename}:{call.lineno}: @lean_theorem arguments must be static string literals"
                        )
                    findings.append(
                        {
                            "theorem": arg.value,
                            "kind": "decorator",
                            "symbol": node.name,
                            "file": filename,
                            "lineno": int(call.lineno),
                        }
                    )
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if _is_meta_target(tgt):
                    findings.extend(_extract_meta_tuple(node.value, filename, int(node.lineno)))
        elif isinstance(node, ast.AnnAssign) and node.value is not None and _is_meta_target(node.target):
            findings.extend(_extract_meta_tuple(node.value, filename, int(node.lineno)))
        elif include_fq_string_refs and isinstance(node, ast.Constant) and isinstance(node.value, str):
            for match in _FQ_CHORD_REF_RE.finditer(node.value):
                findings.append(
                    {
                        "theorem": match.group(1),
                        "kind": "fq_string_ref",
                        "symbol": None,
                        "file": filename,
                        "lineno": int(getattr(node, "lineno", 0)),
                    }
                )
    return findings


def extract_static_lean_citations(
    py_path: str | Path,
    *,
    include_fq_string_refs: bool = False,
) -> list[dict[str, Any]]:
    """Statically inspect a Python file on disk via AST to collect ``@lean_theorem(...)`` bindings."""
    path = Path(py_path)
    return extract_static_lean_citations_from_source(
        path.read_text(encoding="utf-8"),
        filename=str(path),
        include_fq_string_refs=include_fq_string_refs,
    )


def verify_theorem_citations(
    citations: Sequence[str | Mapping[str, Any]],
    declared_theorems: Sequence[str] | set[str] | frozenset[str],
) -> tuple[bool, list[str]]:
    """Verify every cited Lean theorem exists in Lean's compiled ``declared_theorems`` table."""
    decl_set = (
        declared_theorems if isinstance(declared_theorems, (set, frozenset)) else frozenset(declared_theorems)
    )
    missing: list[str] = []
    for item in citations:
        name = item["theorem"] if isinstance(item, Mapping) else item
        if not isinstance(name, str) or name not in decl_set:
            missing.append(str(name))
    return (len(missing) == 0), missing
