# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 — Mechanical Lean 4 <-> Python Spec Bridge, Provenance Verifier & Oracle Client.

Provides zero-overhead runtime binding and cryptographic build-provenance verification between
verified Lean 4 theorems (``Chord.lean`` + ``Chord/*.lean`` at ``trustLevel = 0``) and Python
benchmark/transpiler implementations:

  1. ``load_lean_certified_specs()``: loads ``benchmarks/v7_0_transport/_lean_certified_specs.json``
     with strict RFC-8259 parsing (rejecting duplicate keys, NaN, Infinity, and overflowed floats
     like ``1e999``), recursively validates the full nested specification schema, and verifies
     SHA-256 freshness of every ``Chord.lean`` and ``Chord/*.lean`` source file on disk.
  2. ``verify_lean_build_provenance()``: cryptographically verifies the complete Lean 4 / Lake
     source -> ``.trace`` (``--trust=0``) -> ``.olean`` -> transitive ``importAllArts`` -> ``.c``
     -> ``.c.o.export`` -> executable link chain in pure stdlib Python (100% read-only safe).
  3. ``@lean_theorem(*names)``: zero-overhead decorator that atomically attaches
     ``__lean_theorems__`` and records the binding in a thread-safe global registry for CI auditing.
  4. ``extract_static_lean_citations(py_path)``: alias-aware AST static extractor recognizing
     direct ``@lean_theorem(...)``, module-qualified ``@lb.lean_theorem(...)``, imported aliases
     (``from ... import lean_theorem as cite`` -> ``@cite(...)``), local variable aliases, and
     explicit ``__lean_theorems__`` metadata assignments without executing the target file.
  5. ``evaluate_pareto_hub_spec_v80()``: independent pure-Python evaluator of the
     ``Chord.V80.ParetoHub.HubSpec`` algebra and all 6 ablation constructors for differential
     Lean <-> Python verification against ``chord_oracle``.
  6. ``call_lean_oracle(op, payload)`` & ``export_lean_specs_bytes()``: strict RFC-8259 JSON
     subprocess clients for ``chord_oracle`` and ``chord_export_specs``.
"""

from __future__ import annotations

import array
import ast
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

SCHEMA_VERSION_V80 = "chord.v8_0.lean_certified_specs.v1"
ORACLE_SCHEMA_VERSION_V80 = "chord.v8_0.lean_oracle.v1"
DEFAULT_SPECS_FILENAME = "_lean_certified_specs.json"
DEFAULT_SPECS_PATH = Path(__file__).resolve().parent / DEFAULT_SPECS_FILENAME
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

_F = TypeVar("_F", bound=Callable[..., Any])

# Strict fully-qualified Lean theorem/declaration identifier under `Chord.*`
_LEAN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)+$")
# Matches explicit `Chord.<Namespace>.<decl>` citations in text
_FQ_CHORD_REF_RE = re.compile(r"\b(Chord(?:\.[A-Za-z_][A-Za-z0-9_']*){2,})\b")

# Lean 4 / Lake exact 64-bit MurmurHash2A / mixHash constants (include/lean/lean.h & Lake/Build/Trace.lean)
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_LEAN_HASH_M = 0xC6A4A7935BD1E995
_LEAN_HASH_NIL = 1723


# ============================================================================
# SECTION 1: Strict RFC-8259 JSON, Strict Type Equality & Schema Validation
# ============================================================================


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


def _validate_int(val: Any, name: str, *, min_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be int (not bool), got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {type(val).__name__}: {val!r}")
    return val


def _validate_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val


def _validate_positive_timeout(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fval


def _validate_int_list(val: Any, name: str, *, min_val: int | None = None, exact_len: int | None = None) -> list[int]:
    if not isinstance(val, list):
        raise ValueError(f"{name} must be a list of ints, got {type(val).__name__}")
    if exact_len is not None and len(val) != exact_len:
        raise ValueError(f"{name} must have length {exact_len}, got {len(val)}")
    return [_validate_int(x, f"{name}[{i}]", min_val=min_val) for i, x in enumerate(val)]


def _validate_mapping(val: Any, name: str, *, non_empty: bool = False) -> Mapping[str, Any]:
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
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _validate_hub_entry_schema(entry: Any, name: str) -> None:
    d = _validate_mapping(entry, name, non_empty=True)
    for k in ("rails", "d", "vocab", "banks", "head", "draft", "chunk", "nr", "nt", "state_bytes", "table_params", "fixed_ops", "private_ff_total", "private_ff_active", "ops_length"):
        _validate_int(d.get(k), f"{name}.{k}", min_val=0)
    for k in ("tied", "o6", "ready", "ranks_ok"):
        _validate_bool(d.get(k), f"{name}.{k}")
    _validate_int_list(d.get("shape"), f"{name}.shape", min_val=0, exact_len=4)
    tails = d.get("tails")
    if not isinstance(tails, list):
        raise ValueError(f"{name}.tails must be a list of [count, rank] pairs")
    for idx, pair in enumerate(tails):
        _validate_int_list(pair, f"{name}.tails[{idx}]", min_val=0, exact_len=2)
    ops = d.get("ops")
    if not isinstance(ops, list) or len(ops) != d["ops_length"]:
        raise ValueError(f"{name}.ops must be a list of length {d['ops_length']}")
    for idx, op in enumerate(ops):
        opm = _validate_mapping(op, f"{name}.ops[{idx}]", non_empty=True)
        kind = _validate_nonempty_str(opm.get("kind"), f"{name}.ops[{idx}].kind")
        if kind == "delta":
            for fk in ("p", "heads", "dk", "dv"):
                _validate_int(opm.get(fk), f"{name}.ops[{idx}].{fk}", min_val=0)
        elif kind == "readKV":
            _validate_nonempty_str(opm.get("path"), f"{name}.ops[{idx}].path")
        elif kind == "feature":
            for fk in ("experts", "live", "shared", "latent", "width"):
                _validate_int(opm.get(fk), f"{name}.ops[{idx}].{fk}", min_val=0)
            _validate_bool(opm.get("square"), f"{name}.ops[{idx}].square")
        else:
            raise ValueError(f"{name}.ops[{idx}].kind unknown: {kind!r}")
    tables = d.get("tables")
    if not isinstance(tables, list):
        raise ValueError(f"{name}.tables must be a list")
    for idx, tb in enumerate(tables):
        tbm = _validate_mapping(tb, f"{name}.tables[{idx}]", non_empty=True)
        for fk in ("layer", "rows", "width", "shards", "hot"):
            _validate_int(tbm.get(fk), f"{name}.tables[{idx}].{fk}", min_val=0)


def _validate_exact_keys_int(mapping: Any, name: str, required_keys: Sequence[str]) -> None:
    m = _validate_mapping(mapping, name, non_empty=True)
    missing = [k for k in required_keys if k not in m]
    if missing:
        raise ValueError(f"{name} missing required keys: {missing}")
    for k, v in m.items():
        _validate_int(v, f"{name}.{k}", min_val=0)


def _validate_specs_schema(data: Mapping[str, Any]) -> None:
    """Recursively validate ALL exported sections, required keys, and scalar/vector types (B06 fail-closed)."""
    _validate_nonempty_str(data.get("lean_version"), "lean_version")
    prov_flag = _validate_bool(data.get("provenance_traces_verified"), "provenance_traces_verified")
    if not prov_flag:
        raise ValueError("Lean certified specs has provenance_traces_verified=False")
    mod_count = _validate_int(data.get("module_count"), "module_count", min_val=1)
    _validate_int(data.get("declared_constants_count"), "declared_constants_count", min_val=1)

    mods = data.get("chord_modules")
    if not isinstance(mods, list) or len(mods) != mod_count or not all(isinstance(x, str) and x for x in mods):
        raise ValueError("chord_modules must be a list of non-empty strings matching module_count")
    if mods != sorted(set(mods)):
        raise ValueError("chord_modules must be strictly sorted and duplicate-free")

    # 0. chord_file_sha256 (validated inside schema even when verify_hashes=False)
    hashes = _validate_mapping(data.get("chord_file_sha256"), "chord_file_sha256", non_empty=True)
    for rel_path, digest in hashes.items():
        if not isinstance(rel_path, str) or (
            rel_path != "Chord.lean" and not (rel_path.startswith("Chord/") and rel_path.endswith(".lean"))
        ):
            raise ValueError(f"chord_file_sha256 invalid relative key: {rel_path!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"chord_file_sha256[{rel_path!r}] must be 64-char lowercase hex, got {digest!r}")

    for decl_key in ("declared_theorems", "declared_definitions"):
        decls = data.get(decl_key)
        if not isinstance(decls, list) or not decls or not all(isinstance(x, str) and x for x in decls):
            raise ValueError(f"{decl_key} must be a non-empty list of non-empty strings")
        if decls != sorted(set(decls)):
            raise ValueError(f"{decl_key} must be strictly sorted and duplicate-free")

    # 1. hub_specs (canonical, ablations, family_bridges, canonical_ops_witness)
    hs = _validate_mapping(data.get("hub_specs"), "hub_specs", non_empty=True)
    for sub in ("canonical", "ablations"):
        group = _validate_mapping(hs.get(sub), f"hub_specs.{sub}", non_empty=True)
        for hk, hv in group.items():
            _validate_hub_entry_schema(hv, f"hub_specs.{sub}.{hk}")
    _validate_exact_keys_int(
        hs.get("family_bridges"),
        "hub_specs.family_bridges",
        ("q35_4b_teacher", "q35_4b_cand_4a", "q35_0p8b_teacher", "q25_0p5b", "nemo_total", "nemo_active", "flash_total", "flash_active"),
    )
    cow = _validate_mapping(hs.get("canonical_ops_witness"), "hub_specs.canonical_ops_witness", non_empty=True)
    for fk in (
        "prefill_log_coeff",
        "prefill_base_coeff",
        "fixed_ops_canonical",
        "decode_log_coeff",
        "decode_base_coeff",
        "crossover_context_pow2_16",
    ):
        _validate_int(cow.get(fk), f"hub_specs.canonical_ops_witness.{fk}", min_val=0)
    tiers4 = cow.get("canonical_tiers4")
    if not isinstance(tiers4, list) or len(tiers4) != 4:
        raise ValueError("hub_specs.canonical_ops_witness.canonical_tiers4 must be a 4-element list of [count, rank] pairs")
    for idx, pair in enumerate(tiers4):
        _validate_int_list(pair, f"hub_specs.canonical_ops_witness.canonical_tiers4[{idx}]", min_val=0, exact_len=2)

    # 2. ooc_ledgers
    ooc = _validate_mapping(data.get("ooc_ledgers"), "ooc_ledgers", non_empty=True)
    _validate_exact_keys_int(
        ooc.get("capacities"),
        "ooc_ledgers.capacities",
        ("gib", "gpu_cap_bytes", "ram_cap_bytes", "disk_cap_bytes", "combined_cap_bytes"),
    )
    _validate_exact_keys_int(
        ooc.get("l4_ridge_ceilings_ooc43"),
        "ooc_ledgers.l4_ridge_ceilings_ooc43",
        ("bw_1_gbs", "bw_5_gbs", "bw_16_gbs", "bw_32_gbs"),
    )
    _validate_exact_keys_int(
        ooc.get("cross_lane_ooc42"),
        "ooc_ledgers.cross_lane_ooc42",
        (
            "combined_three_tier_cap_bytes",
            "dense_fisher_fp64_4096_5120_bytes",
            "nemochonk_quantized_storage_bytes",
            "qwen38_bf16_plus_35_f64",
            "deepseek_engram_params",
            "deepseek_moe_params",
            "deepseek_four_bank_memory_1m_384",
            "deepseek_vocab_bf16_bytes",
        ),
    )
    _validate_exact_keys_int(
        ooc.get("reference_witnesses"),
        "ooc_ledgers.reference_witnesses",
        (
            "ooc05_reads_10_1_4",
            "ooc18_nonuniform_makespan",
            "ooc63_input_backpressure_run",
            "ooc63_input_backpressure_run2",
            "ooc63_output_backpressure_run",
            "ooc63_output_backpressure_run2",
        ),
    )
    models = _validate_mapping(ooc.get("models"), "ooc_ledgers.models", non_empty=True)
    for mname, mval in models.items():
        mm = _validate_mapping(mval, f"ooc_ledgers.models.{mname}", non_empty=True)
        _validate_nonempty_str(mm.get("theorem"), f"ooc_ledgers.models.{mname}.theorem")
        for fk in (
            "exact_params",
            "bf16_w_in_bytes",
            "two_x_w_in_bytes",
            "disk_free_bytes",
            "disk_deficit_bytes",
            "slot_p_bytes",
            "pinned_ram_bytes",
            "host_res_bytes",
            "peak_gpu_bytes",
            "host_cache_cap_bytes",
            "two_pass_ssd_reads_bytes",
            "hidden_dim",
            "rails",
        ):
            _validate_int(mm.get(fk), f"ooc_ledgers.models.{mname}.{fk}", min_val=0)
        for bk in ("fits_l4_vram", "fits_colab_ram", "fits_colab_235gib_raw"):
            _validate_bool(mm.get(bk), f"ooc_ledgers.models.{mname}.{bk}")
        _validate_int_list(mm.get("tile_bytes"), f"ooc_ledgers.models.{mname}.tile_bytes", min_val=0, exact_len=5)
        _validate_int_list(mm.get("record"), f"ooc_ledgers.models.{mname}.record", min_val=0, exact_len=10)
        for opt_k in ("dense_block_bytes", "ffn_2pass_bytes"):
            if opt_k in mm:
                _validate_int(mm[opt_k], f"ooc_ledgers.models.{mname}.{opt_k}", min_val=0)

    # 3. five_lane_ledgers
    fl = _validate_mapping(data.get("five_lane_ledgers"), "five_lane_ledgers", non_empty=True)
    _validate_exact_keys_int(
        fl.get("qwen35_budget08"),
        "five_lane_ledgers.qwen35_budget08",
        ("teacher_total", "cap_80pct", "cand_a_vocab", "cand_a_total", "slack", "earlier_flagship", "two_tier_20pct"),
    )
    _validate_exact_keys_int(
        fl.get("qwen35_budget4"),
        "five_lane_ledgers.qwen35_budget4",
        ("teacher_total", "cap_80pct", "four_tier_vocab", "cand_4a_total", "cand_4b_total", "slack"),
    )
    _validate_exact_keys_int(
        fl.get("qwen25_dense"),
        "five_lane_ledgers.qwen25_dense",
        (
            "params_0p5b",
            "params_1p5b",
            "params_3b",
            "params_7b",
            "tier_cost_0p5b",
            "parity_411m",
            "above_80pct_104_groups",
            "cut_20pct_395m",
            "cache_8192_dense_bytes",
            "cache_8192_d18_live_bytes",
            "cache_8192_pages",
            "cache_8192_nodes",
            "cache_8192_G",
            "delta_bytes_w32",
            "delta_bytes_w26",
        ),
    )
    _validate_exact_keys_int(
        fl.get("nemochonk_nano"),
        "five_lane_ledgers.nemochonk_nano",
        ("text_total_512", "text_active_10", "quantized_storage_bytes", "full_model_total"),
    )
    _validate_exact_keys_int(
        fl.get("deepseek_v41"),
        "five_lane_ledgers.deepseek_v41",
        ("nominal_total_b", "nominal_encoder_b", "nominal_decoder_b", "engram_params", "four_bank_memory_1m_384"),
    )
    _validate_exact_keys_int(
        fl.get("qwen38_flash_next"),
        "five_lane_ledgers.qwen38_flash_next",
        ("total_params", "active_params"),
    )

    # 4. minimax_vocab_ledgers (exact scalar vs exact-length-6 list typing!)
    mv = _validate_mapping(data.get("minimax_vocab_ledgers"), "minimax_vocab_ledgers", non_empty=True)
    _validate_exact_keys_int(
        mv.get("qwen35_0p8b_mv44"),
        "minimax_vocab_ledgers.qwen35_0p8b_mv44",
        (
            "vocab_size",
            "hidden_size",
            "teacher_vocab_params",
            "teacher_core_params",
            "teacher_total_params",
            "cap_80pct_params",
            "cand_a_vocab_params",
            "cand_a_core_params",
            "cand_a_total_params",
            "cand_a_cut_params",
        ),
    )
    mv45 = _validate_mapping(mv.get("qwen35_0p8b_m1_m2_mv45_mv46"), "minimax_vocab_ledgers.qwen35_0p8b_m1_m2_mv45_mv46", non_empty=True)
    mv45_list_keys = ("cluster_sizes", "head_sizes", "tail_sizes", "m1_tied_ranks", "m2_tied_ranks")
    mv45_scalar_keys = (
        "head_total",
        "tail_total",
        "m1_sum_tied_ranks",
        "m1_vocab_params",
        "m1_total_params",
        "m2_sum_tied_ranks",
        "m2_residual_rank_per_cluster",
        "m2_residual_params",
        "m2_vocab_params",
        "m2_total_params",
        "vocab_savings_vs_cand_a",
        "max_pooled_rank_no_bias",
        "max_pooled_rank_with_bias",
        "illustration_200k_multi_params",
        "illustration_200k_pooled_params",
        "illustration_200k_pooled_rank_cap",
    )
    for lk in mv45_list_keys:
        _validate_int_list(mv45.get(lk), f"minimax_vocab_ledgers.qwen35_0p8b_m1_m2_mv45_mv46.{lk}", min_val=0, exact_len=6)
    for sk in mv45_scalar_keys:
        _validate_int(mv45.get(sk), f"minimax_vocab_ledgers.qwen35_0p8b_m1_m2_mv45_mv46.{sk}", min_val=0)
    for k, v in mv45.items():
        if k not in mv45_list_keys and k not in mv45_scalar_keys:
            if isinstance(v, list):
                _validate_int_list(v, f"minimax_vocab_ledgers.qwen35_0p8b_m1_m2_mv45_mv46.{k}", min_val=0)
            else:
                _validate_int(v, f"minimax_vocab_ledgers.qwen35_0p8b_m1_m2_mv45_mv46.{k}", min_val=0)

    # 5. adaptive_retrieval_specs (exact scalar vs exact-length vector typing!)
    ar = _validate_mapping(data.get("adaptive_retrieval_specs"), "adaptive_retrieval_specs", non_empty=True)
    _validate_exact_keys_int(
        ar.get("canonical_constants"),
        "adaptive_retrieval_specs.canonical_constants",
        ("page_size", "window_size", "sink_tokens", "default_beam_width", "default_extra_page_budget"),
    )
    _validate_exact_keys_int(
        ar.get("subquadratic_G_witnesses"),
        "adaptive_retrieval_specs.subquadratic_G_witnesses",
        ("G_2048", "G_8192", "G_32768", "G_65536"),
    )

    q_vecs = ar.get("quota_reference_vectors")
    if not isinstance(q_vecs, list) or not q_vecs:
        raise ValueError("adaptive_retrieval_specs.quota_reference_vectors must be a non-empty list")
    for idx, item in enumerate(q_vecs):
        im = _validate_mapping(item, f"adaptive_retrieval_specs.quota_reference_vectors[{idx}]", non_empty=True)
        _validate_int(im.get("extra_page_budget"), f"quota_reference_vectors[{idx}].extra_page_budget", min_val=0)
        _validate_int(im.get("beam_width"), f"quota_reference_vectors[{idx}].beam_width", min_val=0)
        _validate_int_list(im.get("quotas_j0_to_j11"), f"quota_reference_vectors[{idx}].quotas_j0_to_j11", min_val=0, exact_len=12)

    sc_vecs = ar.get("split_cap_reference_vectors")
    if not isinstance(sc_vecs, list) or not sc_vecs:
        raise ValueError("adaptive_retrieval_specs.split_cap_reference_vectors must be a non-empty list")
    for idx, item in enumerate(sc_vecs):
        _validate_exact_keys_int(
            item,
            f"adaptive_retrieval_specs.split_cap_reference_vectors[{idx}]",
            ("n_pages", "levels", "split_cap_B4_b2", "split_cap_B8_b2", "split_cap_B16_b2", "split_cap_B64_b2"),
        )

    lay_vecs = ar.get("layout_reference_vectors")
    if not isinstance(lay_vecs, list) or not lay_vecs:
        raise ValueError("adaptive_retrieval_specs.layout_reference_vectors must be a non-empty list")
    lay_scalar_keys = (
        "seqlen",
        "page_size",
        "window_size",
        "sink_tokens",
        "extra_page_budget",
        "beam_width",
        "n_pages_max",
        "n_levels",
        "levels_log_bound",
        "total_slots",
        "split_cap",
        "full_quota_opens",
        "lean_pages",
        "lean_depth",
        "lean_nodes",
        "lean_G",
        "lean_slots_remote",
        "lean_row_units",
    )
    lay_list_keys = ("level_widths", "level_caps", "level_offsets", "level_quotas", "avail_per_level")
    for idx, item in enumerate(lay_vecs):
        im = _validate_mapping(item, f"adaptive_retrieval_specs.layout_reference_vectors[{idx}]", non_empty=True)
        for sk in lay_scalar_keys:
            _validate_int(im.get(sk), f"layout_reference_vectors[{idx}].{sk}", min_val=0)
        n_lvls = im["n_levels"]
        for lk in lay_list_keys:
            _validate_int_list(im.get(lk), f"layout_reference_vectors[{idx}].{lk}", min_val=0, exact_len=n_lvls)


# ============================================================================
# SECTION 2: Path Containment, SHA-256 & Lake Build Provenance (B01)
# ============================================================================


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


def _resolve_repo_root(repo_root: str | Path | None = None) -> Path:
    return Path(repo_root).resolve() if repo_root is not None else DEFAULT_REPO_ROOT


def _resolve_contained_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``repo_root`` (no absolute paths, '..', '//', symlinks, or non-Chord files)."""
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

    # Reject any symlink along the relative path before resolution (closes internal symlink bypass)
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
    """Exact replica of Lean 4's ``lean_uint64_mix_hash`` (``include/lean/lean.h``)."""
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
        if words.itemsize != 8:  # pragma: no cover
            raise RuntimeError(f"Unexpected unsigned-long-long itemsize {words.itemsize}")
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
            if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str):
                if predicate(item[0]):
                    out.append((item[0], item[1]))
    return out


def _strip_lean_comments(text: str) -> str:
    """Strip Lean 4 `--` line comments and nested `/- ... -/` block comments for import extraction."""
    out: list[str] = []
    i = 0
    n = len(text)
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


def _extract_direct_chord_imports(src_path: Path) -> set[str]:
    """Extract all direct local `import Chord` / `import Chord.<Sub>` statements from a `.lean` file."""
    cleaned = _strip_lean_comments(src_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for match in re.finditer(r"(?m)^\s*(?:(?:public|private|meta)\s+)?import\s+(Chord(?:\.[A-Za-z_][A-Za-z0-9_']*)*)\b", cleaned):
        found.add(match.group(1))
    return found


def _parse_module_lean_args(entry_key: str, tr_path: Path) -> list[str]:
    """Parse Lake's `Module.leanArgs: #[arg1, arg2, ...]` string strictly."""
    prefix = "Module.leanArgs: #["
    if not entry_key.startswith(prefix) or not entry_key.endswith("]"):
        raise ValueError(f"Malformed Module.leanArgs entry in {tr_path}: {entry_key!r}")
    inner = entry_key[len(prefix) : -1].strip()
    if not inner:
        return []
    return [tok.strip() for tok in inner.split(",") if tok.strip()]


def _require_nonsynthetic_trace(tr: Mapping[str, Any], tr_path: Path) -> None:
    syn = tr.get("synthetic")
    if syn is not False:
        raise ValueError(f"Lake trace {tr_path} must have synthetic=false, got {syn!r}")


def verify_lean_build_provenance(
    *,
    repo_root: str | Path | None = None,
    verify_olean_bytes: bool = True,
    verify_exe_binaries: bool = False,
    target_executables: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Cryptographically verify the complete Lean 4 / Lake compiled-source dependency chain (B01).

    Checks (100% read-only safe, zero filesystem writes, pure stdlib):
      1. Every ``Chord.lean``, ``Chord/*.lean``, ``scripts/ExportSpecs.lean``, and ``scripts/Oracle.lean``
         trace has ``synthetic == false`` and matches its on-disk source ``Lake.Hash.ofText``.
      2. Every module trace specifies ``--trust=0`` with ZERO conflicting ``--trust=*`` flags,
         enforces ``-DwarningAsError=true``, and rejects ``warningAsError=false``,
         ``debug.skipKernelTC=true``, ``debug.proofAsSorry=true``, and ``debug.byAsSorry=true``.
      3. Every module's ``.olean`` exists, its ``.olean.hash`` matches ``trace.outputs.o``, and
         (when ``verify_olean_bytes=True``) its exact ``Lake.Hash.ofByteArray`` matches ``trace.outputs.o``.
      4. Every direct local ``Chord`` / ``Chord.*`` import declared in every ``Chord.lean`` and
         ``Chord/*.lean`` source file is present in that module's ``.trace`` ``imports`` list,
         every ``<Dep>:importAllArts`` hash matches ``foldl(lean_mix_hash, 1723, olean_hashes)``,
         and ``Chord.trace`` imports every ``Chord/*.lean`` module on disk.
      5. Executables (``chord_export_specs``, ``chord_oracle``) satisfy nonsynthetic traces and
         the full ``.lean -> .c -> .c.o.export -> exe.trace linkInfo`` hash chain, plus ``.hash``
         and (when ``verify_exe_binaries=True``) exact executable binary Lake hash.
    """
    _validate_bool(verify_olean_bytes, "verify_olean_bytes")
    _validate_bool(verify_exe_binaries, "verify_exe_binaries")
    root = _resolve_repo_root(repo_root)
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
        mod_name = f"Chord.{sf.stem}"
        mod_records.append((mod_name, sf, Path("Chord") / sf.stem))
    for script_mod in ("ExportSpecs", "Oracle"):
        sf = root / "scripts" / f"{script_mod}.lean"
        if not sf.is_file():
            raise ValueError(f"Missing Lean bridge script {sf}")
        mod_records.append((script_mod, sf, Path(script_mod)))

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
        _require_nonsynthetic_trace(tr, tr_path)
        traces_parsed[mod_name] = tr
        inputs = tr.get("inputs")
        outputs = tr.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, dict):
            raise ValueError(f"Malformed inputs/outputs in Lake trace {tr_path}")

        # 1. Verify exact --trust=0 (forbidding conflicting --trust=*) & strict compiler options
        lean_args_pairs = _trace_find_pair(inputs, lambda k: k.startswith("Module.leanArgs:"))
        if len(lean_args_pairs) != 1:
            raise ValueError(f"Lake trace {tr_path} must contain exactly one Module.leanArgs entry, got {lean_args_pairs!r}")
        parsed_args = _parse_module_lean_args(lean_args_pairs[0][0], tr_path)
        if "--trust=0" not in parsed_args:
            raise ValueError(f"Lake trace {tr_path} missing mandatory --trust=0 in Module.leanArgs: {parsed_args!r}")
        for arg in parsed_args:
            if arg.startswith("--trust=") and arg != "--trust=0":
                raise ValueError(f"Conflicting trust level flag {arg!r} rejected in {tr_path}")
            if arg in ("-t", "--trust"):
                raise ValueError(f"Split trust flag {arg!r} rejected in {tr_path}")

        opt_entries = _trace_find_pair(inputs, lambda k: k == "options")
        if len(opt_entries) != 1 or not isinstance(opt_entries[0][1], list):
            raise ValueError(f"Lake trace {tr_path} missing options list")
        seen_opts: set[str] = set()
        for opt_pair in opt_entries[0][1]:
            if not (isinstance(opt_pair, list) and len(opt_pair) == 2 and isinstance(opt_pair[0], str)):
                raise ValueError(f"Malformed option entry in {tr_path}: {opt_pair!r}")
            opt_str = opt_pair[0]
            seen_opts.add(opt_str)
            if (
                "debug.skipKernelTC=true" in opt_str
                or "debug.proofAsSorry=true" in opt_str
                or "debug.byAsSorry=true" in opt_str
                or "warningAsError=false" in opt_str
            ):
                raise ValueError(f"Soundness-weakening Lean option in {tr_path}: {opt_str!r}")
        if "-DwarningAsError=true" not in seen_opts:
            raise ValueError(f"Lake trace {tr_path} missing required -DwarningAsError=true")
        if mod_name == "Chord" or mod_name.startswith("Chord."):
            for req_opt in ("-Ddebug.skipKernelTC=false", "-Ddebug.proofAsSorry=false"):
                if req_opt not in seen_opts:
                    raise ValueError(f"Lake trace {tr_path} missing required {req_opt}")

        # 2. Verify exact source file Lake hash against trace input
        rel_posix = src_path.relative_to(root).as_posix()
        src_pairs = _trace_find_pair(inputs, lambda k: k.endswith("/" + rel_posix) or k == rel_posix)
        if len(src_pairs) != 1 or not isinstance(src_pairs[0][1], str):
            raise ValueError(f"Expected unique source hash entry for {rel_posix!r} in {tr_path}, got {src_pairs!r}")
        expected_src_hash = src_pairs[0][1].lower()
        actual_src_hash = lake_hash_text(src_path.read_bytes())
        if actual_src_hash != expected_src_hash:
            raise ValueError(
                f"Stale compiled module {mod_name}: source {rel_posix} Lake hash {actual_src_hash} "
                f"!= trace input hash {expected_src_hash}"
            )

        # 3. Verify .olean output hash & .olean.hash file
        o_list = outputs.get("o")
        if not isinstance(o_list, list) or not o_list or not all(isinstance(x, str) and x.endswith(".olean") for x in o_list):
            raise ValueError(f"Invalid outputs.o in {tr_path}: {o_list!r}")
        expected_ol_hash = o_list[0].removesuffix(".olean").lower()
        recorded_hash_file = ol_hash_path.read_text(encoding="utf-8").strip().lower()
        if recorded_hash_file != expected_ol_hash:
            raise ValueError(
                f"Module {mod_name}: .olean.hash {recorded_hash_file!r} != trace outputs.o {expected_ol_hash!r}"
            )
        if verify_olean_bytes:
            actual_ol_hash = lake_hash_bytes(ol_path.read_bytes())
            if actual_ol_hash != expected_ol_hash:
                raise ValueError(
                    f"Module {mod_name}: on-disk .olean hash {actual_ol_hash} != trace outputs.o {expected_ol_hash}"
                )
            verified_olean_bytes_count += 1

        # Compute exact importAllArts hash for downstream transitive import checks
        imp_h = _LEAN_HASH_NIL
        for o_entry in o_list:
            imp_h = lean_mix_hash(imp_h, int(o_entry.removesuffix(".olean"), 16))
        mod_import_art_hashes[mod_name] = f"{imp_h:016x}"

        c_out = outputs.get("c")
        if isinstance(c_out, str) and c_out.endswith(".c"):
            mod_c_hashes[mod_name] = c_out.removesuffix(".c").lower()

    # 4. Verify COMPLETE direct & transitive Chord / Chord.* import graph across Chord & Chord/*
    transitive_links_verified = 0
    for mod_name, src_path, _ in mod_records:
        if mod_name != "Chord" and not mod_name.startswith("Chord."):
            continue
        direct_src_imports = _extract_direct_chord_imports(src_path)
        tr = traces_parsed[mod_name]
        deps_pairs = _trace_find_pair(tr["inputs"], lambda k: k == "deps")
        if len(deps_pairs) != 1:
            raise ValueError(f"Missing deps entry in trace for {mod_name}")
        imp_pairs = _trace_find_pair(deps_pairs[0][1], lambda k: k == "imports")
        if len(imp_pairs) != 1:
            raise ValueError(f"Missing imports entry in trace for {mod_name}")
        imp_val = imp_pairs[0][1]
        if direct_src_imports and not isinstance(imp_val, list):
            raise ValueError(
                f"Module {mod_name} declares local imports {sorted(direct_src_imports)} but trace imports is not a list: {imp_val!r}"
            )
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
                    if dep_mod == "Chord" or dep_mod.startswith("Chord."):
                        if dep_mod not in mod_import_art_hashes:
                            raise ValueError(f"Module {mod_name} imports unknown local module {dep_mod!r}")
                        exp_imp = mod_import_art_hashes[dep_mod]
                        if dep_entry[1].lower() != exp_imp:
                            raise ValueError(
                                f"Transitive import mismatch in {mod_name} -> {dep_mod}: "
                                f"trace has {dep_entry[1].lower()}, compiled module has {exp_imp}"
                            )
                        seen_local_deps.add(dep_mod)
                        transitive_links_verified += 1
                        if mod_name == "Chord":
                            chord_trace_imports.add(dep_mod)
        missing_direct = sorted(direct_src_imports - seen_local_deps)
        if missing_direct:
            raise ValueError(
                f"Module {mod_name} trace missing importAllArts entries for direct source imports: {missing_direct}"
            )

    expected_chord_subs = {f"Chord.{sf.stem}" for sf in chord_subfiles}
    missing_from_chord = sorted(expected_chord_subs - chord_trace_imports)
    if missing_from_chord:
        raise ValueError(f"Chord.trace does not import all on-disk Chord/*.lean modules: missing={missing_from_chord}")

    # 5. Verify executable build chains: .lean -> .c -> .c.o.export -> exe.trace -> exe.hash (+ optional exe bytes)
    all_exe_pairs = (("ExportSpecs", "chord_export_specs"), ("Oracle", "chord_oracle"))
    if target_executables is not None:
        wanted = set(target_executables)
        exe_pairs = tuple(p for p in all_exe_pairs if p[1] in wanted)
        if not exe_pairs:
            raise ValueError(f"Unknown target_executables {target_executables!r}")
    else:
        exe_pairs = all_exe_pairs

    exe_verified: dict[str, dict[str, Any]] = {}
    for mod_name, exe_name in exe_pairs:
        c_path = lake_ir / f"{mod_name}.c"
        co_path = lake_ir / f"{mod_name}.c.o.export"
        co_tr_path = lake_ir / f"{mod_name}.c.o.export.trace"
        exe_path = lake_bin / exe_name
        exe_tr_path = lake_bin / f"{exe_name}.trace"
        exe_hash_path = lake_bin / f"{exe_name}.hash"
        for req_p in (c_path, co_path, co_tr_path, exe_path, exe_tr_path, exe_hash_path):
            if not req_p.is_file():
                raise ValueError(f"Missing Lean executable artifact {req_p}")

        actual_c_hash = lake_hash_bytes(c_path.read_bytes())
        if mod_c_hashes.get(mod_name) != actual_c_hash:
            raise ValueError(
                f"{mod_name}.c hash {actual_c_hash} != {mod_name}.trace outputs.c {mod_c_hashes.get(mod_name)!r}"
            )

        co_tr = loads_strict_rfc8259(co_tr_path.read_bytes())
        _require_nonsynthetic_trace(co_tr, co_tr_path)
        co_c_block = _trace_find_pair(co_tr.get("inputs"), lambda k: k == f"{mod_name}:c")
        if len(co_c_block) != 1:
            raise ValueError(f"Malformed {co_tr_path}: missing {mod_name}:c input")
        co_c_entries = _trace_find_pair(co_c_block[0][1], lambda k: k.endswith(f"/{mod_name}.c"))
        if len(co_c_entries) != 1 or str(co_c_entries[0][1]).lower() != actual_c_hash:
            raise ValueError(f"Stale {co_path}: compiled from C hash {co_c_entries!r}, current is {actual_c_hash}")

        actual_co_hash = lake_hash_bytes(co_path.read_bytes())
        expected_co_hash = str(co_tr.get("outputs", "")).removesuffix(".o").lower()
        if actual_co_hash != expected_co_hash:
            raise ValueError(f"{co_path} hash {actual_co_hash} != trace output {expected_co_hash}")

        exe_tr = loads_strict_rfc8259(exe_tr_path.read_bytes())
        _require_nonsynthetic_trace(exe_tr, exe_tr_path)
        link_blocks = _trace_find_pair(exe_tr.get("inputs"), lambda k: k == f"{mod_name}:linkInfo")
        if len(link_blocks) != 1:
            raise ValueError(f"Malformed {exe_tr_path}: missing {mod_name}:linkInfo")
        link_objs = _trace_find_pair(link_blocks[0][1], lambda k: k == "Module.moreLinkObjs")
        if len(link_objs) != 1 or not isinstance(link_objs[0][1], list):
            raise ValueError(f"Malformed {exe_tr_path}: missing Module.moreLinkObjs")
        if not any(
            isinstance(o, list) and len(o) == 2 and str(o[1]).lower() == actual_co_hash
            for o in link_objs[0][1]
        ):
            raise ValueError(f"Stale {exe_path}: linkInfo does not match {co_path} hash {actual_co_hash}")

        expected_exe_hash = str(exe_tr.get("outputs", "")).lower()
        recorded_exe_hash = exe_hash_path.read_text(encoding="utf-8").strip().lower()
        if recorded_exe_hash != expected_exe_hash or not re.fullmatch(r"[0-9a-f]{16}", expected_exe_hash):
            raise ValueError(f"{exe_path}: .hash {recorded_exe_hash!r} != trace outputs {expected_exe_hash!r}")

        exe_bytes_verified = False
        if verify_exe_binaries:
            actual_exe_hash = lake_hash_bytes(exe_path.read_bytes())
            if actual_exe_hash != expected_exe_hash:
                raise ValueError(
                    f"{exe_path}: on-disk binary Lake hash {actual_exe_hash} != trace output {expected_exe_hash}"
                )
            exe_bytes_verified = True

        exe_verified[exe_name] = {
            "c_hash": actual_c_hash,
            "obj_hash": actual_co_hash,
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


# ============================================================================
# SECTION 3: Zero-Overhead Theorem Registry & Alias-Aware AST Scanner (B10)
# ============================================================================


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
    """Zero-overhead decorator binding a Python function/class to verified Lean 4 theorem names.

    Does NOT wrap the target callable — returns ``fn`` unmodified after atomically attaching
    ``fn.__lean_theorems__`` and recording the binding in the module registry for CI auditing.
    """
    if len(names) == 0:
        raise ValueError("@lean_theorem requires at least one Lean theorem name")
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, raw_name in enumerate(names):
        name = _validate_nonempty_str(raw_name, f"names[{idx}]")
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
        # Hold _REGISTRY_LOCK across BOTH attribute merge and registry append (concurrency-safe)
        with _REGISTRY_LOCK:
            prev: tuple[str, ...] = getattr(obj, "__lean_theorems__", ())
            merged = tuple(dict.fromkeys((*prev, *names_tuple)))
            setattr(obj, "__lean_theorems__", merged)
            _THEOREM_REGISTRY.append(binding)
        return obj

    return _decorator


def get_registered_lean_theorems() -> tuple[LeanTheoremBinding, ...]:
    """Return a snapshot of all ``@lean_theorem(...)`` bindings registered in this process."""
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


def extract_static_lean_citations_from_source(
    source: str,
    *,
    filename: str = "<string>",
    include_fq_string_refs: bool = False,
) -> list[dict[str, Any]]:
    """Statically inspect Python source via AST to collect ``@lean_theorem(...)`` bindings (B10).

    Resolves:
      - Direct ``@lean_theorem(...)``
      - Qualified attribute ``@<mod>.lean_theorem(...)``
      - ``ImportFrom`` aliases (e.g. ``from ...lean_bridge_v80 import lean_theorem as cite`` -> ``@cite(...)``)
      - ``Import`` module aliases (e.g. ``import ...lean_bridge_v80 as lb`` -> ``@lb.lean_theorem(...)``)
      - Simple local variable aliases (e.g. ``my_cite = lean_theorem`` or ``my_cite = lb.lean_theorem``)
      - Explicit ``__lean_theorems__ = (...)`` static metadata tuple/list assignments
    """
    _validate_bool(include_fq_string_refs, "include_fq_string_refs")
    if not isinstance(source, str):
        raise TypeError(f"source must be str, got {type(source).__name__}")
    tree = ast.parse(source, filename=filename)

    direct_aliases: set[str] = {"lean_theorem"}
    module_aliases: set[str] = {"lean_bridge_v80"}

    # Pass 1: discover all imported & local aliases referencing lean_theorem / lean_bridge_v80
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            is_bridge_mod = mod_name == "lean_bridge_v80" or mod_name.endswith(".lean_bridge_v80")
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "lean_theorem":
                    direct_aliases.add(bound)
                elif alias.name == "lean_bridge_v80" or (is_bridge_mod and alias.name == "*"):
                    module_aliases.add(bound)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "lean_bridge_v80" or alias.name.endswith(".lean_bridge_v80"):
                    if alias.asname:
                        module_aliases.add(alias.asname)
                    else:
                        module_aliases.add(alias.name)

    # Propagate BOTH module aliases AND decorator aliases across Assign (multi-target) & AnnAssign (B10)
    def _iter_assign_pairs(root_node: ast.AST) -> list[tuple[ast.expr, ast.expr, int]]:
        pairs: list[tuple[ast.expr, ast.expr, int]] = []
        for n in ast.walk(root_node):
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    pairs.append((tgt, n.value, int(n.lineno)))
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                pairs.append((n.target, n.value, int(n.lineno)))
        return pairs

    assign_pairs = _iter_assign_pairs(tree)
    for _ in range(8):
        changed = False
        for tgt, val, _ln in assign_pairs:
            if not isinstance(tgt, ast.Name):
                continue
            lhs = tgt.id
            chain = _extract_attr_chain(val)
            if chain is None:
                continue
            full_ref = ".".join(chain)
            if len(chain) == 1 and chain[0] in module_aliases and lhs not in module_aliases:
                module_aliases.add(lhs)
                changed = True
            elif full_ref in module_aliases and lhs not in module_aliases:
                module_aliases.add(lhs)
                changed = True
            elif len(chain) == 1 and chain[0] in direct_aliases and lhs not in direct_aliases:
                direct_aliases.add(lhs)
                changed = True
            elif len(chain) >= 2 and chain[-1] in direct_aliases and lhs not in direct_aliases:
                prefix = ".".join(chain[:-1])
                if prefix in module_aliases or chain[-2] in module_aliases or chain[-1] == "lean_theorem":
                    direct_aliases.add(lhs)
                    changed = True
        if not changed:
            break

    def _is_lean_theorem_decorator(dec: ast.expr) -> ast.Call | None:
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

    def _extract_meta_tuple(val: ast.expr, lineno: int) -> list[dict[str, Any]]:
        if not isinstance(val, (ast.Tuple, ast.List)):
            raise ValueError(
                f"{filename}:{lineno}: __lean_theorems__ must be assigned a static tuple/list of string literals"
            )
        out_meta: list[dict[str, Any]] = []
        for elt in val.elts:
            if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
                raise ValueError(
                    f"{filename}:{lineno}: __lean_theorems__ entries must be static string literals"
                )
            out_meta.append(
                {
                    "theorem": elt.value,
                    "kind": "metadata_attr",
                    "symbol": "__lean_theorems__",
                    "file": filename,
                    "lineno": lineno,
                }
            )
        return out_meta

    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                call = _is_lean_theorem_decorator(dec)
                if call is None:
                    continue
                if call.keywords:
                    raise ValueError(
                        f"{filename}:{call.lineno}: @lean_theorem does not accept keyword arguments"
                    )
                if not call.args:
                    raise ValueError(
                        f"{filename}:{call.lineno}: @lean_theorem requires >= 1 string literal argument"
                    )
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
                is_meta_attr = (
                    (isinstance(tgt, ast.Name) and tgt.id == "__lean_theorems__")
                    or (isinstance(tgt, ast.Attribute) and tgt.attr == "__lean_theorems__")
                )
                if is_meta_attr:
                    findings.extend(_extract_meta_tuple(node.value, int(node.lineno)))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            tgt = node.target
            is_meta_attr = (
                (isinstance(tgt, ast.Name) and tgt.id == "__lean_theorems__")
                or (isinstance(tgt, ast.Attribute) and tgt.attr == "__lean_theorems__")
            )
            if is_meta_attr:
                findings.extend(_extract_meta_tuple(node.value, int(node.lineno)))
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
    source = path.read_text(encoding="utf-8")
    return extract_static_lean_citations_from_source(
        source,
        filename=str(path),
        include_fq_string_refs=include_fq_string_refs,
    )


# ============================================================================
# SECTION 4: Certified Spec Loader & Source-Hash Verification
# ============================================================================


def _extract_source_hashes(specs: Mapping[str, Any]) -> dict[str, str]:
    """Extract normalized ``{rel_path: sha256_hex}`` mapping from exported specs JSON."""
    raw = specs.get("chord_file_sha256")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(
            "Lean certified specs JSON is missing non-empty 'chord_file_sha256' mapping"
        )
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"Invalid hash entry in 'chord_file_sha256': {k!r} -> {v!r}")
        out[k] = v.lower()
    return out


def verify_lean_source_hashes(
    specs: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
    require_all_chord_files: bool = True,
) -> dict[str, Any]:
    """Verify every recorded ``Chord.lean`` and ``Chord/*.lean`` SHA-256 against disk (fail-closed)."""
    _validate_bool(require_all_chord_files, "require_all_chord_files")
    root = _resolve_repo_root(repo_root)
    recorded = _extract_source_hashes(specs)
    if not recorded:
        raise ValueError(
            "Lean certified specs JSON is missing source file SHA-256 hashes (cannot prove freshness)"
        )

    mismatches: list[dict[str, str]] = []
    missing_on_disk: list[str] = []
    for rel_path, expected_sha in sorted(recorded.items()):
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError(f"Invalid SHA-256 hex digest for {rel_path!r}: {expected_sha!r}")
        abs_path = _resolve_contained_path(root, rel_path)
        if not abs_path.is_file():
            missing_on_disk.append(rel_path)
            continue
        actual_sha = sha256_file(abs_path)
        if actual_sha != expected_sha:
            mismatches.append(
                {"path": rel_path, "expected_sha256": expected_sha, "actual_sha256": actual_sha}
            )

    untracked_chord_files: list[str] = []
    if require_all_chord_files:
        chord_dir = root / "Chord"
        if chord_dir.is_dir():
            for p in sorted(chord_dir.rglob("*.lean")):
                rel = p.relative_to(root).as_posix()
                if rel not in recorded:
                    untracked_chord_files.append(rel)
        chord_root_lean = root / "Chord.lean"
        if chord_root_lean.is_file() and "Chord.lean" not in recorded:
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


def load_lean_certified_specs(
    specs_path: str | Path | None = None,
    *,
    verify_hashes: bool = True,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and strictly validate ``benchmarks/v7_0_transport/_lean_certified_specs.json``."""
    _validate_bool(verify_hashes, "verify_hashes")
    path = Path(specs_path).resolve() if specs_path is not None else DEFAULT_SPECS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Lean certified specs file not found: {path}")

    data = loads_strict_rfc8259(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Lean certified specs root must be a JSON object, got {type(data).__name__}")

    sv = data.get("schema_version")
    if sv != SCHEMA_VERSION_V80:
        raise ValueError(
            f"Unsupported Lean specs schema_version {sv!r}; expected {SCHEMA_VERSION_V80!r}"
        )

    required_sections = (
        "lean_version",
        "module_count",
        "declared_constants_count",
        "chord_modules",
        "chord_file_sha256",
        "hub_specs",
        "ooc_ledgers",
        "minimax_vocab_ledgers",
        "adaptive_retrieval_specs",
        "five_lane_ledgers",
        "declared_theorems",
        "declared_definitions",
    )
    missing_sections = [s for s in required_sections if s not in data]
    if missing_sections:
        raise ValueError(f"Lean certified specs missing required sections: {missing_sections}")

    _validate_specs_schema(data)

    if verify_hashes:
        verify_lean_source_hashes(data, repo_root=repo_root)

    return data


def verify_theorem_citations(
    citations: Sequence[str | Mapping[str, Any]],
    declared_theorems: Sequence[str] | set[str] | frozenset[str],
) -> tuple[bool, list[str]]:
    """Verify every cited Lean theorem exists in Lean's compiled ``declared_theorems`` table."""
    decl_set = declared_theorems if isinstance(declared_theorems, (set, frozenset)) else frozenset(declared_theorems)
    missing: list[str] = []
    for item in citations:
        name = item["theorem"] if isinstance(item, Mapping) else item
        if not isinstance(name, str) or name not in decl_set:
            missing.append(str(name))
    return (len(missing) == 0), missing


# ============================================================================
# SECTION 5: Independent Pure-Python ParetoHub Evaluator (B08)
# ============================================================================


_VALID_HUB_PATHS = frozenset({"full", "dsa", "ced", "qsa", "dyadic"})


def _hub_apply_ablation(spec: dict[str, Any], ablation: str | None) -> dict[str, Any]:
    if ablation is None or ablation == "none":
        return spec
    out = dict(spec)
    ops = [dict(op) for op in spec["ops"]]
    if ablation in ("no_retrieval", "ablateNoRetrieval"):
        out["banks"] = 0
        out["ops"] = [op for op in ops if op["kind"] != "readKV"]
    elif ablation in ("dense_attn", "ablateDenseAttn"):
        out["ops"] = [{"kind": "readKV", "path": "full"} if op["kind"] == "readKV" else op for op in ops]
    elif ablation in ("rank1", "ablateRank1"):
        out["ops"] = [{**op, "p": 1} if op["kind"] == "delta" else op for op in ops]
    elif ablation in ("tied_vocab", "ablateTiedVocab"):
        out["tied"] = True
    elif ablation in ("dense_ffn", "ablateDenseFFN"):
        new_ops = []
        for op in ops:
            if op["kind"] == "feature" and op["experts"] != 1:
                new_ops.append(
                    {
                        "kind": "feature",
                        "experts": 1,
                        "live": 1,
                        "shared": 0,
                        "latent": op["latent"],
                        "width": op["experts"] * op["width"],
                        "square": op["square"],
                    }
                )
            else:
                new_ops.append(op)
        out["ops"] = new_ops
    elif ablation in ("adamw", "ablateAdamW"):
        out["o6"] = False
    else:
        raise ValueError(f"Unknown ParetoHub ablation {ablation!r}")
    return out


def _hub_ranks_ok(bound: int, tails: Sequence[Sequence[int]]) -> bool:
    cur = bound
    for pair in tails:
        t_cnt, s_rank = pair[0], pair[1]
        if not (0 < t_cnt and 0 < s_rank <= cur):
            return False
        cur = s_rank
    return True


def _hub_wy_ops(p: int, a: int, b: int) -> int:
    choose_p_2 = (p * (p - 1)) // 2 if p >= 2 else 0
    return a * b + 4 * p * a * b + 2 * p * b + choose_p_2 * (2 * a + 1 + 2 * b) + 2 * a * b


def evaluate_pareto_hub_spec_v80(
    spec: Mapping[str, Any],
    *,
    ablation: str | None = None,
) -> dict[str, Any]:
    """Independent Python implementation of ``Chord.V80.ParetoHub`` ``HubSpec`` predicates & meters (B08)."""
    s_in = _validate_mapping(spec, "hub_spec", non_empty=True)
    rails = _validate_int(s_in.get("rails"), "hub_spec.rails", min_val=0)
    d = _validate_int(s_in.get("d"), "hub_spec.d", min_val=0)
    vocab = _validate_int(s_in.get("vocab"), "hub_spec.vocab", min_val=0)
    banks = _validate_int(s_in.get("banks"), "hub_spec.banks", min_val=0)
    tied = _validate_bool(s_in.get("tied"), "hub_spec.tied")
    head = _validate_int(s_in.get("head"), "hub_spec.head", min_val=0)
    draft = _validate_int(s_in.get("draft"), "hub_spec.draft", min_val=0)
    chunk = _validate_int(s_in.get("chunk"), "hub_spec.chunk", min_val=0)
    o6 = _validate_bool(s_in.get("o6"), "hub_spec.o6")

    raw_tails = s_in.get("tails")
    if not isinstance(raw_tails, list):
        raise ValueError("hub_spec.tails must be a list of [count, rank] pairs")
    tails = [_validate_int_list(pair, f"hub_spec.tails[{i}]", min_val=0, exact_len=2) for i, pair in enumerate(raw_tails)]

    raw_ops = s_in.get("ops")
    if not isinstance(raw_ops, list):
        raise ValueError("hub_spec.ops must be a list")
    ops: list[dict[str, Any]] = []
    for i, op in enumerate(raw_ops):
        opm = _validate_mapping(op, f"hub_spec.ops[{i}]", non_empty=True)
        kind = _validate_nonempty_str(opm.get("kind"), f"hub_spec.ops[{i}].kind")
        if kind == "delta":
            ops.append(
                {
                    "kind": "delta",
                    "p": _validate_int(opm.get("p"), f"ops[{i}].p", min_val=0),
                    "heads": _validate_int(opm.get("heads"), f"ops[{i}].heads", min_val=0),
                    "dk": _validate_int(opm.get("dk"), f"ops[{i}].dk", min_val=0),
                    "dv": _validate_int(opm.get("dv"), f"ops[{i}].dv", min_val=0),
                }
            )
        elif kind == "readKV":
            path = _validate_nonempty_str(opm.get("path"), f"ops[{i}].path")
            if path not in _VALID_HUB_PATHS:
                raise ValueError(f"Unknown readKV path {path!r}")
            ops.append({"kind": "readKV", "path": path})
        elif kind == "feature":
            ops.append(
                {
                    "kind": "feature",
                    "experts": _validate_int(opm.get("experts"), f"ops[{i}].experts", min_val=0),
                    "live": _validate_int(opm.get("live"), f"ops[{i}].live", min_val=0),
                    "shared": _validate_int(opm.get("shared"), f"ops[{i}].shared", min_val=0),
                    "latent": _validate_int(opm.get("latent"), f"ops[{i}].latent", min_val=0),
                    "width": _validate_int(opm.get("width"), f"ops[{i}].width", min_val=0),
                    "square": _validate_bool(opm.get("square"), f"ops[{i}].square"),
                }
            )
        else:
            raise ValueError(f"Unknown Op kind {kind!r}")

    raw_tables = s_in.get("tables")
    if not isinstance(raw_tables, list):
        raise ValueError("hub_spec.tables must be a list")
    tables: list[dict[str, int]] = []
    for i, tb in enumerate(raw_tables):
        tbm = _validate_mapping(tb, f"hub_spec.tables[{i}]", non_empty=True)
        tables.append(
            {
                "layer": _validate_int(tbm.get("layer"), f"tables[{i}].layer", min_val=0),
                "rows": _validate_int(tbm.get("rows"), f"tables[{i}].rows", min_val=0),
                "width": _validate_int(tbm.get("width"), f"tables[{i}].width", min_val=0),
                "shards": _validate_int(tbm.get("shards"), f"tables[{i}].shards", min_val=0),
                "hot": _validate_int(tbm.get("hot"), f"tables[{i}].hot", min_val=0),
            }
        )

    eff_ablation = ablation if ablation is not None else s_in.get("ablation")
    if eff_ablation is not None and not isinstance(eff_ablation, str):
        raise ValueError(f"ablation must be str or None, got {type(eff_ablation).__name__}")

    base = {
        "rails": rails,
        "d": d,
        "vocab": vocab,
        "banks": banks,
        "ops": ops,
        "tables": tables,
        "tied": tied,
        "head": head,
        "tails": tails,
        "draft": draft,
        "chunk": chunk,
        "o6": o6,
    }
    h = _hub_apply_ablation(base, eff_ablation)

    nr = sum(1 for op in h["ops"] if op["kind"] == "delta")
    nt = sum(1 for op in h["ops"] if op["kind"] == "readKV")
    state_bytes = sum(4 * op["heads"] * op["dk"] * op["dv"] for op in h["ops"] if op["kind"] == "delta")
    table_params = sum(t["rows"] * t["width"] for t in h["tables"])
    ranks_ok = _hub_ranks_ok(h["d"], h["tails"])

    ops_ok = all(
        (
            (op["p"] > 0 and op["heads"] > 0 and op["dk"] > 0 and op["dv"] > 0)
            if op["kind"] == "delta"
            else (
                True
                if op["kind"] == "readKV"
                else (0 < op["live"] <= op["experts"] and op["latent"] > 0 and op["width"] > 0)
            )
        )
        for op in h["ops"]
    )
    tables_ok = all(
        t["layer"] < nr + nt and t["rows"] > 0 and t["width"] > 0 and t["shards"] > 0 and t["hot"] <= t["rows"]
        for t in h["tables"]
    )
    tail_sum = sum(p[0] for p in h["tails"])
    ready = (
        h["rails"] > 0
        and h["d"] > 0
        and (nr + nt) > 0
        and h["banks"] <= nt
        and (nt == 0 or h["banks"] > 0)
        and 0 < h["chunk"] < h["vocab"]
        and (h["head"] + tail_sum == h["vocab"])
        and ranks_ok
        and ops_ok
        and tables_ok
    )

    r0 = h["tails"][0][1] if h["tails"] else 0
    lex = h["head"] * h["d"] + h["d"] * r0 + sum(p[0] * p[1] for p in h["tails"])
    op_cost = 0
    priv_total = 0
    priv_active = 0
    for op in h["ops"]:
        if op["kind"] == "delta":
            op_cost += op["heads"] * _hub_wy_ops(op["p"], op["dk"], op["dv"])
        elif op["kind"] == "feature":
            m_fac = 2 if op["square"] else 3
            router = 0 if op["experts"] == 1 else h["d"] * op["experts"]
            op_cost += 2 * (router + m_fac * op["width"] * (op["live"] * op["latent"] + op["shared"] * h["d"]))
            if op["experts"] != 1:
                priv_total += op["experts"] * m_fac * op["latent"] * op["width"]
                priv_active += op["live"] * m_fac * op["latent"] * op["width"]
    fixed_ops = 2 * lex + op_cost

    return {
        "banks": h["banks"],
        "fixed_ops": fixed_ops,
        "nr": nr,
        "nt": nt,
        "o6": h["o6"],
        "ops_length": len(h["ops"]),
        "private_ff_active": priv_active,
        "private_ff_total": priv_total,
        "ranks_ok": ranks_ok,
        "ready": ready,
        "shape": [nr, nt, state_bytes, table_params],
        "state_bytes": state_bytes,
        "table_params": table_params,
        "tied": h["tied"],
    }


# ============================================================================
# SECTION 6: Lean Executable & Oracle Subprocess Clients
# ============================================================================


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
    """Cryptographically verify `.olean` bytes AND target executable binary bytes before trusting prebuilt exe (B01)."""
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
    _validate_nonempty_str(exe_name, "exe_name")
    _validate_bool(prefer_built_bin, "prefer_built_bin")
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
        if lake is not None:
            return [lake, "env", str(built_bin)], env
        return [str(built_bin)], env
    if lake is not None:
        return [lake, "exe", exe_name], env
    raise FileNotFoundError(
        f"Neither `lake` nor provenance-verified `.lake/build/bin/{exe_name}` was found"
    )


def export_lean_specs_bytes(
    *,
    repo_root: str | Path | None = None,
    timeout_s: float = 180.0,
    prefer_built_bin: bool = False,
    strict_disk_modules: bool = True,
) -> bytes:
    """Run ``chord_export_specs`` and return its exact canonical UTF-8 JSON bytes."""
    root = _resolve_repo_root(repo_root)
    t_out = _validate_positive_timeout(timeout_s, "timeout_s")
    _validate_bool(strict_disk_modules, "strict_disk_modules")
    cmd, env = _build_lean_exe_cmd("chord_export_specs", repo_root=root, prefer_built_bin=prefer_built_bin)
    cmd.extend(["--repo-root", str(root)])
    if strict_disk_modules:
        cmd.append("--strict-disk-modules")
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=t_out,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"`{' '.join(cmd)}` failed (exit {proc.returncode}): {err}")
    parsed = loads_strict_rfc8259(proc.stdout)
    if not isinstance(parsed, dict) or parsed.get("schema_version") != SCHEMA_VERSION_V80:
        raise ValueError("chord_export_specs emitted invalid or mismatched schema_version JSON")
    _validate_specs_schema(parsed)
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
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
        raise ValueError(
            f"chord_oracle schema_version mismatch: got {resp.get('schema_version')!r}, "
            f"expected {ORACLE_SCHEMA_VERSION_V80!r}"
        )
    ok_val = _validate_bool(resp.get("ok"), "chord_oracle.ok")
    if not ok_val or "error" in resp:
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
    """Execute one batch differential request against ``chord_oracle`` (strict RFC-8259 & strict int counts)."""
    op_name = _validate_nonempty_str(op, "op")
    root = _resolve_repo_root(repo_root)
    t_out = _validate_positive_timeout(timeout_s, "timeout_s")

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
    case_count = _validate_int(resp.get("case_count"), "chord_oracle.case_count", min_val=0)
    if resp.get("op") != op_name or case_count != len(cases):
        raise ValueError(
            f"chord_oracle response header mismatch: op={resp.get('op')!r} (expected {op_name!r}), "
            f"case_count={case_count!r} (expected {len(cases)})"
        )
    results = resp.get("results")
    if not isinstance(results, list) or len(results) != len(cases) or not all(isinstance(r, dict) for r in results):
        raise ValueError("chord_oracle results must be a list of JSON objects matching case_count")
    return resp


def call_lean_oracle_multi(
    requests: Sequence[Mapping[str, Any]],
    *,
    repo_root: str | Path | None = None,
    timeout_s: float = 180.0,
    prefer_built_bin: bool = True,
) -> list[dict[str, Any]]:
    """Execute multiple batch ops in ONE ``chord_oracle`` subprocess (amortizing Lean import load)."""
    if not isinstance(requests, (list, tuple)) or len(requests) == 0:
        raise ValueError("requests must be a non-empty sequence of {'op': ..., 'cases': [...]} dicts")
    root = _resolve_repo_root(repo_root)
    t_out = _validate_positive_timeout(timeout_s, "timeout_s")
    clean_reqs: list[dict[str, Any]] = []
    for idx, req in enumerate(requests):
        if not isinstance(req, Mapping):
            raise ValueError(f"requests[{idx}] must be a mapping")
        op_name = _validate_nonempty_str(req.get("op"), f"requests[{idx}].op")
        cases = req.get("cases")
        if not isinstance(cases, list):
            raise ValueError(f"requests[{idx}].cases must be a list")
        clean_reqs.append({"op": op_name, "cases": cases})

    resp = _run_oracle_request(
        {"requests": clean_reqs}, repo_root=root, timeout_s=t_out, prefer_built_bin=prefer_built_bin
    )
    responses = resp.get("responses")
    if not isinstance(responses, list) or len(responses) != len(clean_reqs):
        raise ValueError("chord_oracle multi-op responses length mismatch")
    for idx, (req, sub) in enumerate(zip(clean_reqs, responses)):
        if not isinstance(sub, dict):
            raise ValueError(f"chord_oracle multi-op responses[{idx}] must be a JSON object")
        sub_count = _validate_int(sub.get("case_count"), f"responses[{idx}].case_count", min_val=0)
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
