# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible facade for ``chord_v80.hub.lean_bridge`` (pure stdlib, < 90 lines).

All implementation lives in modular ``src/chord_v80/hub/`` submodules:
  - ``chord_v80.hub.json_strict``
  - ``chord_v80.hub.spec``
  - ``chord_v80.hub.provenance``
  - ``chord_v80.hub.citations``
  - ``chord_v80.hub.specs_schema``
  - ``chord_v80.hub.lean_bridge``
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chord_v80.hub.lean_bridge import (  # noqa: E402, F401
    DEFAULT_REPO_ROOT,
    DEFAULT_SPECS_FILENAME,
    DEFAULT_SPECS_PATH,
    ORACLE_SCHEMA_VERSION_V80,
    SCHEMA_VERSION_V80,
    LeanTheoremBinding,
    _build_lean_exe_cmd,
    _is_prebuilt_bin_provenance_fresh,
    _parse_module_lean_args,
    _require_nonsynthetic_trace,
    _resolve_contained_path,
    _validate_bool,
    _validate_int,
    _validate_int_list,
    _validate_mapping,
    _validate_nonempty_str,
    _validate_positive_timeout,
    _validate_specs_schema,
    call_lean_oracle,
    call_lean_oracle_multi,
    dumps_strict_rfc8259,
    evaluate_pareto_hub_spec_v80,
    export_lean_specs_bytes,
    extract_static_lean_citations,
    extract_static_lean_citations_from_source,
    find_lake_executable,
    get_registered_lean_theorems,
    lake_hash_bytes,
    lake_hash_text,
    lean_hash_str,
    lean_mix_hash,
    lean_theorem,
    load_lean_certified_specs,
    loads_strict_rfc8259,
    sha256_file,
    strict_equal,
    verify_lean_build_provenance,
    verify_lean_source_hashes,
    verify_theorem_citations,
)

__all__ = [
    "DEFAULT_REPO_ROOT",
    "DEFAULT_SPECS_FILENAME",
    "DEFAULT_SPECS_PATH",
    "ORACLE_SCHEMA_VERSION_V80",
    "SCHEMA_VERSION_V80",
    "LeanTheoremBinding",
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
