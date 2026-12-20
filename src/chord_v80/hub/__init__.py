# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-stdlib Chord v8.0 Hub specifications, strict JSON, provenance, citations, and Lean bridge.

Note: ``chord_v80.hub.hf_unwrap`` depends on PyTorch and is intentionally NOT imported eagerly here
so ``chord_v80.hub`` stays 100% pure-stdlib for lightweight CI and Lean bridge callers.
"""

from __future__ import annotations

from chord_v80.hub.citations import (
    LeanTheoremBinding,
    extract_static_lean_citations,
    extract_static_lean_citations_from_source,
    get_registered_lean_theorems,
    lean_theorem,
    verify_theorem_citations,
)
from chord_v80.hub.json_strict import (
    atomic_write_text,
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
from chord_v80.hub.lean_bridge import (
    DEFAULT_REPO_ROOT,
    DEFAULT_SPECS_FILENAME,
    DEFAULT_SPECS_PATH,
    ORACLE_SCHEMA_VERSION_V80,
    SCHEMA_VERSION_V80,
    call_lean_oracle,
    call_lean_oracle_multi,
    export_lean_specs_bytes,
    find_lake_executable,
)
from chord_v80.hub.provenance import (
    lake_hash_bytes,
    lake_hash_text,
    lean_hash_str,
    lean_mix_hash,
    sha256_file,
    verify_lean_build_provenance,
    verify_lean_source_hashes,
)
from chord_v80.hub.spec import evaluate_pareto_hub_spec_v80
from chord_v80.hub.specs_schema import load_lean_certified_specs, validate_specs_schema

__all__ = [
    "DEFAULT_REPO_ROOT",
    "DEFAULT_SPECS_FILENAME",
    "DEFAULT_SPECS_PATH",
    "LeanTheoremBinding",
    "ORACLE_SCHEMA_VERSION_V80",
    "SCHEMA_VERSION_V80",
    "atomic_write_text",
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
    "validate_bool",
    "validate_int",
    "validate_int_list",
    "validate_mapping",
    "validate_nonempty_str",
    "validate_positive_timeout",
    "validate_specs_schema",
    "verify_lean_build_provenance",
    "verify_lean_source_hashes",
    "verify_theorem_citations",
]
