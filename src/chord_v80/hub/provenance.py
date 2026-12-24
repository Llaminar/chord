# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Path containment, SHA-256 verification, and Lean 4 / Lake cryptographic build provenance."""

from __future__ import annotations

import array
import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import loads_strict_rfc8259, validate_bool
from chord_v80.hub.run_provenance import (
    RUN_PROVENANCE_SCHEMA_V80,
    build_run_provenance_v80,
    build_source_manifest_v80,
    collect_git_provenance_v80,
    collect_runtime_env_v80,
    hash_dataset_splits_v80,
    validate_run_provenance_v80,
)

__all__ = [
    "DEFAULT_REPO_ROOT",
    "RUN_PROVENANCE_SCHEMA_V80",
    "build_run_provenance_v80",
    "build_source_manifest_v80",
    "collect_git_provenance_v80",
    "collect_runtime_env_v80",
    "extract_direct_chord_imports",
    "hash_dataset_splits_v80",
    "lake_hash_bytes",
    "lake_hash_text",
    "lean_hash_str",
    "lean_mix_hash",
    "parse_module_lean_args",
    "require_nonsynthetic_trace",
    "resolve_contained_path",
    "resolve_repo_root",
    "sha256_file",
    "strip_lean_comments",
    "validate_run_provenance_v80",
    "verify_lean_build_provenance",
    "verify_lean_source_hashes",
]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_LEAN_HASH_M = 0xC6A4A7935BD1E995
_LEAN_HASH_NIL = 1723


def sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 of a file using streaming 64 KiB reads."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_repo_root(repo_root: str | Path | None = None) -> Path:
    return Path(repo_root).resolve() if repo_root is not None else DEFAULT_REPO_ROOT


def resolve_contained_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``repo_root`` (rejecting absolute paths, '..', '//', symlinks)."""
    if (
        not isinstance(rel_path, str)
        or not rel_path
        or rel_path.startswith("/")
        or rel_path.endswith("/")
        or "\\" in rel_path
        or "//" in rel_path
    ):
        raise ValueError(f"Invalid relative Lean path {rel_path!r}")
    raw_segments = rel_path.split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments):
        raise ValueError(f"Path {rel_path!r} must not contain relative or empty path segments")
    if rel_path != "Chord.lean" and not (rel_path.startswith("Chord/") and rel_path.endswith(".lean")):
        raise ValueError(f"Path {rel_path!r} must be 'Chord.lean' or 'Chord/*.lean'")

    cur = repo_root
    for seg in raw_segments:
        cur = cur / seg
        if cur.is_symlink():
            raise ValueError(f"Symlink component rejected in Lean source path {rel_path!r}: {cur}")

    resolved = cur.resolve()
    try:
        rel_resolved = resolved.relative_to(repo_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path {rel_path!r} escapes repository root {repo_root}") from exc
    if rel_resolved != rel_path:
        raise ValueError(f"Path {rel_path!r} resolved unexpectedly to {rel_resolved!r}")
    return resolved


def lean_mix_hash(h: int, k: int) -> int:
    """Exact replica of Lean 4's ``lean_uint64_mix_hash``."""
    m = _LEAN_HASH_M
    mask = _U64_MASK
    k = (k * m) & mask
    k ^= k >> 47
    k ^= m
    h ^= k
    return (h * m) & mask


def lean_hash_str(data: bytes, init: int = 11) -> int:
    """Exact replica of Lean 4's 64-bit MurmurHash2A ``hash_str`` / ``lean_byte_array_hash``."""
    m = _LEAN_HASH_M
    mask = _U64_MASK
    length = len(data)
    h = (init ^ ((length * m) & mask)) & mask
    n8 = length & ~7
    if n8:
        words = array.array("Q")
        words.frombytes(data[:n8])
        for k in words:
            k = (k * m) & mask
            k ^= k >> 47
            k = (k * m) & mask
            h ^= k
            h = (h * m) & mask
    rem = data[n8:]
    for i in range(len(rem) - 1, -1, -1):
        h ^= rem[i] << (8 * i)
    if rem:
        h = (h * m) & mask
    h ^= h >> 47
    h = (h * m) & mask
    h ^= h >> 47
    return h


def lake_hash_bytes(data: bytes) -> str:
    """Exact replica of ``Lake.Hash.ofByteArray`` (16-digit lowercase hex)."""
    return f"{lean_mix_hash(_LEAN_HASH_NIL, lean_hash_str(data, 11)):016x}"


def lake_hash_text(data: bytes) -> str:
    """Exact replica of ``Lake.Hash.ofText`` (CRLF->LF normalized, 16-digit lowercase hex)."""
    return lake_hash_bytes(data.replace(b"\r\n", b"\n"))


def _trace_find_pair(entries: Any, predicate: Callable[[str], bool]) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if isinstance(entries, list):
        for item in entries:
            if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) and predicate(item[0]):
                out.append((item[0], item[1]))
    return out


def strip_lean_comments(text: str) -> str:
    """Strip Lean 4 ``--`` line comments and nested ``/- ... -/`` block comments."""
    out: list[str] = []
    i, n = 0, len(text)
    block_depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and text[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_direct_chord_imports(src_path: Path) -> set[str]:
    """Extract direct local ``import Chord`` / ``import Chord.<Sub>`` statements from a ``.lean`` file."""
    cleaned = strip_lean_comments(src_path.read_text(encoding="utf-8"))
    pattern = r"(?m)^\s*(?:(?:public|private|meta)\s+)?import\s+(Chord(?:\.[A-Za-z_][A-Za-z0-9_']*)*)\b"
    return {m.group(1) for m in re.finditer(pattern, cleaned)}


def _extract_direct_imports(src_path: Path) -> set[str]:
    cleaned = strip_lean_comments(src_path.read_text(encoding="utf-8"))
    ident = r"[A-Za-z_][A-Za-z0-9_']*"
    pattern = rf"(?m)^\s*(?:(?:public|private|meta)\s+)?import\s+({ident}(?:\.{ident})*)\b"
    return {m.group(1) for m in re.finditer(pattern, cleaned)}


def _verify_compiled_obj_link(
    lake_ir: Path,
    mod_name: str,
    mod_c_hashes: Mapping[str, str],
    link_obj_entries: list[Any],
    exe_path: Path,
) -> tuple[str, str]:
    c_path = lake_ir / f"{mod_name}.c"
    co_path = lake_ir / f"{mod_name}.c.o.export"
    co_tr_path = lake_ir / f"{mod_name}.c.o.export.trace"
    for req_p in (c_path, co_path, co_tr_path):
        if not req_p.is_file():
            raise ValueError(f"Missing Lean executable artifact {req_p}")
    actual_c_hash = lake_hash_bytes(c_path.read_bytes())
    if mod_c_hashes.get(mod_name) != actual_c_hash:
        raise ValueError(f"{mod_name}.c hash mismatch")
    co_tr = loads_strict_rfc8259(co_tr_path.read_bytes())
    require_nonsynthetic_trace(co_tr, co_tr_path)
    co_c_block = _trace_find_pair(co_tr.get("inputs"), lambda k, m=mod_name: k == f"{m}:c")
    co_c_entries = (
        _trace_find_pair(co_c_block[0][1], lambda k, m=mod_name: k.endswith(f"/{m}.c"))
        if len(co_c_block) == 1
        else []
    )
    if len(co_c_entries) != 1 or str(co_c_entries[0][1]).lower() != actual_c_hash:
        raise ValueError(f"Stale {co_path}: C hash mismatch")
    actual_co_hash = lake_hash_bytes(co_path.read_bytes())
    if actual_co_hash != str(co_tr.get("outputs", "")).removesuffix(".o").lower():
        raise ValueError(f"{co_path} hash mismatch vs trace output")
    if not any(
        isinstance(o, list)
        and len(o) == 2
        and isinstance(o[0], str)
        and o[0].endswith(f"/{mod_name}.c.o.export")
        and str(o[1]).lower() == actual_co_hash
        for o in link_obj_entries
    ):
        raise ValueError(f"Stale {exe_path}: linkInfo does not match {co_path}")
    return actual_c_hash, actual_co_hash


def parse_module_lean_args(entry_key: str, tr_path: Path | str) -> list[str]:
    """Parse Lake's ``Module.leanArgs: #[arg1, arg2, ...]`` string strictly."""
    prefix = "Module.leanArgs: #["
    if not entry_key.startswith(prefix) or not entry_key.endswith("]"):
        raise ValueError(f"Malformed Module.leanArgs entry in {tr_path}: {entry_key!r}")
    inner = entry_key[len(prefix) : -1].strip()
    return [tok.strip() for tok in inner.split(",") if tok.strip()] if inner else []


def require_nonsynthetic_trace(tr: Mapping[str, Any], tr_path: Path | str) -> None:
    if tr.get("synthetic") is not False:
        raise ValueError(f"Lake trace {tr_path} must have synthetic=false, got {tr.get('synthetic')!r}")


def _validate_trace_compiler_flags(inputs: list[Any], mod_name: str, tr_path: Path) -> None:
    lean_args_pairs = _trace_find_pair(inputs, lambda k: k.startswith("Module.leanArgs:"))
    if len(lean_args_pairs) != 1:
        raise ValueError(f"Lake trace {tr_path} must contain exactly one Module.leanArgs entry")
    parsed_args = parse_module_lean_args(lean_args_pairs[0][0], tr_path)
    if "--trust=0" not in parsed_args:
        raise ValueError(f"Lake trace {tr_path} missing mandatory --trust=0 in Module.leanArgs")
    for arg in parsed_args:
        if (arg.startswith("--trust=") and arg != "--trust=0") or arg in ("-t", "--trust"):
            raise ValueError(f"Conflicting trust flag {arg!r} rejected in {tr_path}")
        if arg.startswith("-t") and arg != "-t0":
            raise ValueError(f"Conflicting short trust flag {arg!r} rejected in {tr_path}")
        if any(bad in arg for bad in ("debug.skipKernelTC=true", "debug.proofAsSorry=true", "debug.byAsSorry=true")):
            raise ValueError(f"Soundness-weakening flag {arg!r} rejected in {tr_path}")

    opt_entries = _trace_find_pair(inputs, lambda k: k == "options")
    if len(opt_entries) != 1 or not isinstance(opt_entries[0][1], list):
        raise ValueError(f"Lake trace {tr_path} missing options list")
    seen_opts: set[str] = set()
    for opt_pair in opt_entries[0][1]:
        if not (isinstance(opt_pair, list) and len(opt_pair) == 2 and isinstance(opt_pair[0], str)):
            raise ValueError(f"Malformed option entry in {tr_path}: {opt_pair!r}")
        opt_str = opt_pair[0]
        seen_opts.add(opt_str)
        bad_opts = (
            "debug.skipKernelTC=true",
            "debug.proofAsSorry=true",
            "debug.byAsSorry=true",
            "warningAsError=false",
        )
        if any(bad in opt_str for bad in bad_opts):
            raise ValueError(f"Soundness-weakening Lean option in {tr_path}: {opt_str!r}")
    if "-DwarningAsError=true" not in seen_opts:
        raise ValueError(f"Lake trace {tr_path} missing required -DwarningAsError=true")
    if mod_name == "Chord" or mod_name.startswith("Chord."):
        for req_opt in ("-Ddebug.skipKernelTC=false", "-Ddebug.proofAsSorry=false"):
            if req_opt not in seen_opts:
                raise ValueError(f"Lake trace {tr_path} missing required {req_opt}")


def verify_lean_source_hashes(
    specs: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
    require_all_chord_files: bool = True,
) -> dict[str, Any]:
    """Verify every recorded ``Chord.lean`` and ``Chord/*.lean`` SHA-256 against disk (fail-closed)."""
    validate_bool(require_all_chord_files, "require_all_chord_files")
    root = resolve_repo_root(repo_root)
    raw = specs.get("chord_file_sha256")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Lean certified specs JSON is missing non-empty 'chord_file_sha256' mapping")

    mismatches: list[dict[str, str]] = []
    missing_on_disk: list[str] = []
    recorded: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"Invalid hash entry in 'chord_file_sha256': {k!r} -> {v!r}")
        recorded[k] = v.lower()

    for rel_path, expected_sha in sorted(recorded.items()):
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError(f"Invalid SHA-256 hex digest for {rel_path!r}: {expected_sha!r}")
        abs_path = resolve_contained_path(root, rel_path)
        if not abs_path.is_file():
            missing_on_disk.append(rel_path)
            continue
        actual_sha = sha256_file(abs_path)
        if actual_sha != expected_sha:
            mismatches.append({"path": rel_path, "expected_sha256": expected_sha, "actual_sha256": actual_sha})

    untracked_chord_files: list[str] = []
    if require_all_chord_files:
        chord_dir = root / "Chord"
        if chord_dir.is_dir():
            for p in sorted(chord_dir.rglob("*.lean")):
                rel = p.relative_to(root).as_posix()
                if rel not in recorded:
                    untracked_chord_files.append(rel)
        if (root / "Chord.lean").is_file() and "Chord.lean" not in recorded:
            untracked_chord_files.append("Chord.lean")

    if missing_on_disk or mismatches or untracked_chord_files:
        raise ValueError(
            "Lean certified specs SHA-256 freshness check FAILED: "
            f"missing={missing_on_disk}, mismatches={mismatches}, untracked_chord_files={untracked_chord_files}"
        )
    return {
        "verified_files": len(recorded),
        "missing_on_disk": 0,
        "mismatches": 0,
        "untracked_chord_files": 0,
    }


def verify_lean_build_provenance(
    *,
    repo_root: str | Path | None = None,
    verify_olean_bytes: bool = True,
    verify_exe_binaries: bool = False,
    target_executables: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Cryptographically verify the complete Lean 4 / Lake compiled-source dependency chain."""
    validate_bool(verify_olean_bytes, "verify_olean_bytes")
    validate_bool(verify_exe_binaries, "verify_exe_binaries")
    root = resolve_repo_root(repo_root)
    lake_lib = root / ".lake" / "build" / "lib" / "lean"
    lake_ir = root / ".lake" / "build" / "ir"
    lake_bin = root / ".lake" / "build" / "bin"

    chord_root = root / "Chord.lean"
    chord_dir = root / "Chord"
    if not chord_root.is_file() or not chord_dir.is_dir():
        raise ValueError(f"Missing Chord.lean or Chord/ directory under {root}")
    chord_subfiles = sorted(chord_dir.glob("*.lean"))
    if not chord_subfiles:
        raise ValueError(f"No Chord/*.lean files found under {chord_dir}")

    mod_records: list[tuple[str, Path, Path]] = [("Chord", chord_root, Path("Chord"))]
    for sf in chord_subfiles:
        mod_records.append((f"Chord.{sf.stem}", sf, Path("Chord") / sf.stem))
    script_queue = ["ExportSpecs", "Oracle"] + [
        p.stem for p in sorted((root / "scripts").glob("ExportSpecs?*.lean"))
    ]
    seen_scripts: set[str] = set()
    while script_queue:
        smod = script_queue.pop(0)
        if smod in seen_scripts:
            continue
        seen_scripts.add(smod)
        sf = root / "scripts" / f"{smod}.lean"
        if not sf.is_file():
            raise ValueError(f"Missing Lean bridge script {sf}")
        mod_records.append((smod, sf, Path(smod)))
        for imp in sorted(_extract_direct_imports(sf)):
            if imp.startswith(("ExportSpecs", "Oracle")) and imp not in seen_scripts:
                script_queue.append(imp)

    mod_import_art_hashes: dict[str, str] = {}
    mod_c_hashes: dict[str, str] = {}
    chord_trace_imports: set[str] = set()
    traces_parsed: dict[str, dict[str, Any]] = {}
    verified_olean_bytes_count = 0

    for mod_name, src_path, rel_stem in mod_records:
        tr_path = lake_lib / rel_stem.with_suffix(".trace")
        ol_path = lake_lib / rel_stem.with_suffix(".olean")
        ol_hash_path = lake_lib / rel_stem.with_suffix(".olean.hash")
        for req_p in (tr_path, ol_path, ol_hash_path):
            if not req_p.is_file():
                raise ValueError(f"Missing Lean build artifact {req_p} for module {mod_name}")

        tr = loads_strict_rfc8259(tr_path.read_bytes())
        if not isinstance(tr, dict):
            raise ValueError(f"Malformed Lake trace JSON for {mod_name}: {tr_path}")
        require_nonsynthetic_trace(tr, tr_path)
        traces_parsed[mod_name] = tr
        inputs, outputs = tr.get("inputs"), tr.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, dict):
            raise ValueError(f"Malformed inputs/outputs in Lake trace {tr_path}")

        _validate_trace_compiler_flags(inputs, mod_name, tr_path)

        rel_posix = src_path.relative_to(root).as_posix()
        src_pairs = _trace_find_pair(inputs, lambda k, rp=rel_posix: k.endswith("/" + rp) or k == rp)
        if len(src_pairs) != 1 or not isinstance(src_pairs[0][1], str):
            raise ValueError(f"Expected unique source hash entry for {rel_posix!r} in {tr_path}")
        actual_src_hash = lake_hash_text(src_path.read_bytes())
        if actual_src_hash != src_pairs[0][1].lower():
            raise ValueError(f"Stale compiled module {mod_name}: source hash mismatch")

        o_list = outputs.get("o")
        if (
            not isinstance(o_list, list)
            or not o_list
            or not all(isinstance(x, str) and x.endswith(".olean") for x in o_list)
        ):
            raise ValueError(f"Invalid outputs.o in {tr_path}")
        expected_ol_hash = o_list[0].removesuffix(".olean").lower()
        if ol_hash_path.read_text(encoding="utf-8").strip().lower() != expected_ol_hash:
            raise ValueError(f"Module {mod_name}: .olean.hash mismatch")
        if verify_olean_bytes:
            if lake_hash_bytes(ol_path.read_bytes()) != expected_ol_hash:
                raise ValueError(f"Module {mod_name}: on-disk .olean hash mismatch")
            verified_olean_bytes_count += 1

        imp_h = _LEAN_HASH_NIL
        for o_entry in o_list:
            imp_h = lean_mix_hash(imp_h, int(o_entry.removesuffix(".olean"), 16))
        mod_import_art_hashes[mod_name] = f"{imp_h:016x}"
        c_out = outputs.get("c")
        if isinstance(c_out, str) and c_out.endswith(".c"):
            mod_c_hashes[mod_name] = c_out.removesuffix(".c").lower()

    local_mod_names = {m for m, _, _ in mod_records}
    def _is_local_mod(m: str) -> bool:
        return m in local_mod_names or m == "Chord" or m.startswith(("Chord.", "ExportSpecs", "Oracle"))
    local_dep_graph: dict[str, set[str]] = {}
    transitive_links_verified = 0
    for mod_name, src_path, _ in mod_records:
        direct_src_imports = {m for m in _extract_direct_imports(src_path) if _is_local_mod(m)}
        tr = traces_parsed[mod_name]
        deps_pairs = _trace_find_pair(tr["inputs"], lambda k: k == "deps")
        imp_pairs = _trace_find_pair(deps_pairs[0][1], lambda k: k == "imports") if len(deps_pairs) == 1 else []
        if len(imp_pairs) != 1:
            raise ValueError(f"Missing deps/imports entry in trace for {mod_name}")
        imp_val = imp_pairs[0][1]
        if direct_src_imports and not isinstance(imp_val, list):
            raise ValueError(f"Module {mod_name} declares local imports but trace imports is not a list")
        seen_local_deps: set[str] = set()
        if isinstance(imp_val, list):
            for dep_entry in imp_val:
                if (
                    isinstance(dep_entry, list)
                    and len(dep_entry) == 2
                    and isinstance(dep_entry[0], str)
                    and dep_entry[0].endswith(":importAllArts")
                    and isinstance(dep_entry[1], str)
                ):
                    dep_mod = dep_entry[0].removesuffix(":importAllArts")
                    if _is_local_mod(dep_mod):
                        if (
                            dep_mod not in mod_import_art_hashes
                            or dep_entry[1].lower() != mod_import_art_hashes[dep_mod]
                        ):
                            raise ValueError(f"Transitive import mismatch in {mod_name} -> {dep_mod}")
                        seen_local_deps.add(dep_mod)
                        transitive_links_verified += 1
                        if mod_name == "Chord":
                            chord_trace_imports.add(dep_mod)
        missing_direct = sorted(direct_src_imports - seen_local_deps)
        if missing_direct:
            raise ValueError(f"Module {mod_name} trace missing importAllArts for direct imports: {missing_direct}")
        local_dep_graph[mod_name] = seen_local_deps

    missing_from_chord = sorted({f"Chord.{sf.stem}" for sf in chord_subfiles} - chord_trace_imports)
    if missing_from_chord:
        raise ValueError(f"Chord.trace missing on-disk Chord/*.lean modules: {missing_from_chord}")

    all_exe_pairs = (("ExportSpecs", "chord_export_specs"), ("Oracle", "chord_oracle"))
    exe_pairs = (
        tuple(p for p in all_exe_pairs if p[1] in set(target_executables))
        if target_executables is not None
        else all_exe_pairs
    )
    if not exe_pairs:
        raise ValueError(f"Unknown target_executables {target_executables!r}")

    exe_verified: dict[str, dict[str, Any]] = {}
    for mod_name, exe_name in exe_pairs:
        exe_path = lake_bin / exe_name
        exe_tr_path = lake_bin / f"{exe_name}.trace"
        exe_hash_path = lake_bin / f"{exe_name}.hash"
        for req_p in (exe_path, exe_tr_path, exe_hash_path):
            if not req_p.is_file():
                raise ValueError(f"Missing Lean executable artifact {req_p}")

        exe_tr = loads_strict_rfc8259(exe_tr_path.read_bytes())
        require_nonsynthetic_trace(exe_tr, exe_tr_path)
        link_blocks = _trace_find_pair(exe_tr.get("inputs"), lambda k, m=mod_name: k == f"{m}:linkInfo")
        link_objs = (
            _trace_find_pair(link_blocks[0][1], lambda k: k == "Module.moreLinkObjs")
            if len(link_blocks) == 1
            else []
        )
        if len(link_objs) != 1 or not isinstance(link_objs[0][1], list):
            raise ValueError(f"Stale {exe_path}: missing Module.moreLinkObjs in linkInfo")
        link_obj_entries = link_objs[0][1]

        actual_c_hash, actual_co_hash = _verify_compiled_obj_link(
            lake_ir, mod_name, mod_c_hashes, link_obj_entries, exe_path
        )
        ext_mods: list[str] = []
        queue = sorted(local_dep_graph.get(mod_name, ()))
        seen_ext: set[str] = {mod_name}
        while queue:
            dep = queue.pop(0)
            if dep in seen_ext:
                continue
            seen_ext.add(dep)
            ext_mods.append(dep)
            for nxt in sorted(local_dep_graph.get(dep, ())):
                if nxt not in seen_ext:
                    queue.append(nxt)
        ext_obj_hashes: dict[str, str] = {}
        for ext_mod in ext_mods:
            _, ext_co_h = _verify_compiled_obj_link(lake_ir, ext_mod, mod_c_hashes, link_obj_entries, exe_path)
            ext_obj_hashes[ext_mod] = ext_co_h

        expected_exe_hash = str(exe_tr.get("outputs", "")).lower()
        if exe_hash_path.read_text(encoding="utf-8").strip().lower() != expected_exe_hash or not re.fullmatch(
            r"[0-9a-f]{16}", expected_exe_hash
        ):
            raise ValueError(f"{exe_path}: .hash mismatch")

        exe_bytes_verified = False
        if verify_exe_binaries:
            if lake_hash_bytes(exe_path.read_bytes()) != expected_exe_hash:
                raise ValueError(f"{exe_path}: on-disk binary Lake hash mismatch")
            exe_bytes_verified = True

        exe_verified[exe_name] = {
            "c_hash": actual_c_hash,
            "obj_hash": actual_co_hash,
            "extension_obj_hashes": ext_obj_hashes,
            "exe_trace_hash": expected_exe_hash,
            "exe_binary_bytes_verified": exe_bytes_verified,
        }

    lakefile_path = root / "lakefile.toml"
    if not lakefile_path.is_file():
        raise ValueError(f"Missing lakefile.toml at {lakefile_path}")
    return {
        "verified": True,
        "modules_verified": len(mod_records),
        "all_trust_zero": True,
        "olean_bytes_verified": verified_olean_bytes_count,
        "transitive_import_links_verified": transitive_links_verified,
        "executables": exe_verified,
        "lakefile_sha256": sha256_file(lakefile_path),
    }
