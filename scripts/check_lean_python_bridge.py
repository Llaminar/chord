#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 — Unified 4-Gate Mechanical Lean 4 <-> Python Bridge Verifier.

Enforces zero drift between Lean 4 (`Chord.lean` + `Chord/*.lean`, `trustLevel = 0`) and Python
production implementations across four mandatory, fail-closed CI gates:

  Gate 1 (Spec Freshness & Compiled Provenance):
    - Loads & recursively validates `benchmarks/v7_0_transport/_lean_certified_specs.json`.
    - Verifies SHA-256 of EVERY `Chord.lean` & `Chord/*.lean` file on disk (`0` untracked/stale).
    - Cryptographically verifies the full Lake build provenance chain (`.lean -> .trace --trust=0
      -> .olean bytes -> transitive Chord.* importAllArts -> .c -> .c.o.export -> exe.trace`).
    - Re-runs `chord_export_specs --strict-disk-modules` and asserts EXACT byte-for-byte identity.

  Gate 2 (Complete Exact Ledger Audit):
    - Audits EVERY exported production-facing ledger field across `ooc_ledgers` (capacities,
      `OOC43` ridge ceilings via `L4_BF16_TFLOPS` & `zero_stall_*`, all 6 models including
      `record` & `tile_bytes`, `cross_lane_ooc42`, `reference_witnesses`), `five_lane_ledgers`
      (all 6 model lanes), `minimax_vocab_ledgers` (all MV44–MV46 fields including cluster/head/
      tail/rank vectors), and `adaptive_retrieval_specs` (actual zero-kwarg
      `AdaptiveDyadicConfigV80()` default constructor check + all quota/split-cap/layout vectors).

  Gate 3 (Differential Lean Kernel Oracle Fuzzing — ALL 4 Ops >= 500 Cases):
    - Runs ONE amortized multi-op `chord_oracle` subprocess over `4 * fuzz_cases + 21` cases
      (default `2,021` cases: `500` `ooc_pipeline_batch`, `500` `minimax_dp_batch`, `500`
      `adaptive_layout_batch`, and `521` `hub_spec_batch` differentially tested against
      `lean_bridge_v80.evaluate_pareto_hub_spec_v80`).
    - Enforces exact finite integrality before conversion and validates ALL returned fields
      (including both Lean & Python recovered DP paths, `run_final`/`run2_final`, and canonical
      `lean_row_units`).

  Gate 4 (Alias-Aware Recursive Theorem Citations & NaN-Proof Production Contracts):
    - Exercises positive & negative fixtures through the full alias-aware AST scanner.
    - Recursively scans ALL `.py` files under `benchmarks/v7_0_transport/` and `scripts/` plus
      the runtime `@lean_theorem(...)` registry against Lean's compiled `declared_theorems`.
    - Executes 5 Lean-derived mathematical contracts calling actual production implementations
      (`_swiglu_width_distortions_gpu`, `_solve_nonuniform_ffn_widths_dp_device`,
      `solve_exact_bellman_dp_device_v80`, `exact_vocab_tiled_kl_and_ooc29_cert_v80`,
      `build_vocab_taxonomy_v80`, `evaluate_streamed_bregman_decomposition_v80`,
      `score_event_logits_f64`, `tiled_dual_ridge_and_woodbury_obs_v80`,
      `pooled_vs_multi_subspace_param_gap_v80`) with strict NaN-proof finiteness checks.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.v7_0_transport import lean_bridge_v80 as lb  # noqa: E402

from chord_v80.hub.specs_schema import M64_REQUIRED_THEOREMS  # noqa: E402

BRIDGE_REPORT_SCHEMA_V80 = "chord.v8_0.lean_python_bridge_report.v1"


# ============================================================================
# STRICT FAIL-CLOSED ASSERTION & FINITENESS HELPERS (B06, B09, B12, no `assert`)
# ============================================================================


def _fail(msg: str) -> None:
    raise AssertionError(msg)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _assert_eq(label: str, actual: Any, expected: Any) -> None:
    """Recursive exact type-preserving equality check (`True != 1`, `[1, 0] != [True, False]`)."""
    if not lb.strict_equal(actual, expected):
        raise AssertionError(
            f"Lean<->Python drift detected at {label}: "
            f"python={actual!r} ({type(actual).__name__}) != lean={expected!r} ({type(expected).__name__})"
        )


def _require_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise AssertionError(f"{label} must be finite numeric scalar, got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise AssertionError(f"{label} is non-finite ({f!r})")
    return f


def _require_exact_int(val: Any, label: str) -> int:
    """Require an exact finite integer (rejects bool, NaN/Inf, and fractional drift like +0.25)."""
    if isinstance(val, bool):
        raise AssertionError(f"{label} must be exact integer (not bool), got {val!r}")
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise AssertionError(f"{label} is non-finite float: {val!r}")
        trunc = math.trunc(val)
        if val != float(trunc):
            raise AssertionError(f"{label} has non-zero fractional drift: {val!r}")
        return int(trunc)
    # PyTorch scalar tensor
    if hasattr(val, "numel") and hasattr(val, "item") and callable(val.numel):
        if int(val.numel()) != 1:
            raise AssertionError(f"{label} tensor must have numel==1, got {int(val.numel())}")
        raw = val.item()
        return _require_exact_int(raw, label)
    raise AssertionError(f"{label} must be exact integer/float/scalar tensor, got {type(val).__name__}: {val!r}")


def _require_strict_bool(val: Any, label: str) -> bool:
    """Require a genuine Python `bool` or 0-d `torch.bool` scalar tensor (rejects NaN, int, float)."""
    if isinstance(val, bool):
        return val
    import torch

    if isinstance(val, torch.Tensor):
        if val.dtype is not torch.bool:
            raise AssertionError(f"{label} must have torch.bool dtype, got {val.dtype}")
        if int(val.numel()) != 1:
            raise AssertionError(f"{label} bool tensor must have numel==1, got {int(val.numel())}")
        raw = val.item()
        if not isinstance(raw, bool):
            raise AssertionError(f"{label}.item() did not return bool: {raw!r}")
        return raw
    raise AssertionError(f"{label} must be bool or 0-d torch.bool tensor, got {type(val).__name__}: {val!r}")


def _require_finite_tensor(tensor: Any, label: str) -> None:
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise AssertionError(f"{label} must be torch.Tensor, got {type(tensor).__name__}")
    if tensor.numel() > 0:
        all_fin = torch.isfinite(tensor).all()
        if not _require_strict_bool(all_fin, f"{label}.isfinite"):
            raise AssertionError(f"{label} contains NaN or Inf values")


def _require_tol(val: Any, tol: float, label: str) -> float:
    f = _require_finite_float(val, label)
    if not (math.isfinite(tol) and tol >= 0.0):
        raise AssertionError(f"Invalid tolerance {tol!r} for {label}")
    if not (0.0 <= f <= tol):
        raise AssertionError(f"{label} outside [0, {tol:.6e}]: {f:.6e}")
    return f


def _atomic_write_text(path: Path, text: str) -> None:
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


# ============================================================================
# EXACT LEAN ARITHMETIC MIRRORS FOR ORACLE DIFFERENTIAL FIELD VERIFICATION
# ============================================================================


def _py_older(n: int) -> int:
    return max(0, n - 2) // 2


def _py_keep(n: int) -> int:
    return n - 2 * _py_older(n)


def _py_nodes(d: int, n: int) -> int:
    acc = 0
    cur = n
    for _ in range(d):
        acc += _py_keep(cur)
        cur = _py_older(cur)
    return acc


def _py_slots(d: int, n: int) -> int:
    acc = 0
    cur = n
    for _ in range(d):
        acc += cur
        cur //= 2
    return acc


def _py_avail_per_level(n_pages: int, n_levels: int) -> list[int]:
    out: list[int] = []
    cur = n_pages
    for _ in range(n_levels):
        out.append(cur)
        cur = _py_older(cur)
    return out


def _py_run_unrestricted_3m(tiles: Sequence[tuple[int, int, int]]) -> list[int]:
    """Exact mirror of `Chord.V80.OutOfCoreStreaming.run` returning final `[t_h2d, t_comp, t_d2h]`."""
    p0, p1, p2 = 0, 0, 0
    for a, b, c in tiles:
        x = p0 + a
        y = max(x, p1) + b
        z = max(y, p2) + c
        p0, p1, p2 = x, y, z
    return [p0, p1, p2]


def _py_run2_double_buffered_3m(tiles: Sequence[tuple[int, int, int]]) -> list[int]:
    """Exact mirror of `Chord.V80.OutOfCoreStreaming.run2` returning final `[t_h2d, t_comp, t_d2h]`."""
    prev2 = (0, 0, 0)
    prev1 = (0, 0, 0)
    for idx, (a, b, c) in enumerate(tiles):
        if idx == 0:
            x = a
            y = x + b
            z = y + c
            prev1 = (x, y, z)
        else:
            x = max(prev1[0], prev2[1]) + a
            y = max(max(x, prev1[1]), prev2[2]) + b
            z = max(y, prev1[2]) + c
            prev2 = prev1
            prev1 = (x, y, z)
    return [prev1[0], prev1[1], prev1[2]]


# ============================================================================
# GATE 1: Spec Freshness, Lake Provenance Chain & Byte-Exact Lean Export (B01)
# ============================================================================


def run_gate1_spec_freshness(
    *,
    repo_root: Path = REPO_ROOT,
    specs_path: Path = lb.DEFAULT_SPECS_PATH,
    require_lean: bool = True,
    strict_disk_modules: bool = True,
    verify_exe_binaries: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    specs = lb.load_lean_certified_specs(specs_path=specs_path, verify_hashes=True, repo_root=repo_root)
    hash_summary = lb.verify_lean_source_hashes(specs, repo_root=repo_root, require_all_chord_files=True)
    disk_bytes = specs_path.read_bytes()
    disk_sha256 = lb.sha256_file(specs_path)

    lake = lb.find_lake_executable()
    export_verified = False
    provenance_summary: dict[str, Any] | None = None

    if lake is None:
        if require_lean:
            raise RuntimeError("Gate 1 FAILED: `--require-lean` was requested but Lean `lake` executable was not found")
    else:
        # Cryptographically verify full .lean -> .trace (--trust=0) -> .olean bytes -> transitive
        # importAllArts -> .c -> .c.o.export -> exe.trace provenance BEFORE trusting any export (B01)!
        provenance_summary = lb.verify_lean_build_provenance(
            repo_root=repo_root,
            verify_olean_bytes=True,
            verify_exe_binaries=verify_exe_binaries,
        )
        fresh_bytes = lb.export_lean_specs_bytes(
            repo_root=repo_root,
            prefer_built_bin=True,
            strict_disk_modules=strict_disk_modules,
        )
        if fresh_bytes != disk_bytes:
            raise AssertionError(
                f"Gate 1 FAILED: {specs_path} is STALE — live `chord_export_specs` output "
                f"({len(fresh_bytes)} B) does not match committed file ({len(disk_bytes)} B). "
                "Re-run: lake exe chord_export_specs "
                "--out benchmarks/v7_0_transport/_lean_certified_specs.json --strict-disk-modules"
            )
        export_verified = True

    summary = {
        "passed": True,
        "schema_version": specs["schema_version"],
        "lean_version": specs["lean_version"],
        "module_count": specs["module_count"],
        "declared_theorems_count": len(specs["declared_theorems"]),
        "declared_definitions_count": len(specs["declared_definitions"]),
        "specs_sha256": disk_sha256,
        "specs_bytes": len(disk_bytes),
        "source_hashes": hash_summary,
        "build_provenance": provenance_summary,
        "byte_exact_lean_export_verified": export_verified,
    }
    return specs, summary


# ============================================================================
# GATE 2: Complete Production Ledger Audit (Zero Unchecked Exported Fields, B07)
# ============================================================================


def run_gate2_ledger_audit(specs: Mapping[str, Any]) -> dict[str, Any]:
    from benchmarks.v7_0_transport import adaptive_dyadic_retrieval_v80 as adr
    from benchmarks.v7_0_transport import deepseek_v41_transpiler_v73 as ds
    from benchmarks.v7_0_transport import minimax_vocab_coverage_v80 as mvc
    from benchmarks.v7_0_transport import nemochonk_nano_transpiler_v73 as nc
    from benchmarks.v7_0_transport import oneshot_kld_tuner_v73 as okt
    from benchmarks.v7_0_transport import qwen38_flash_next_transpiler_v73 as q38
    from benchmarks.v7_0_transport import streaming_ooc_transpiler_v80 as ooc
    from benchmarks.v7_0_transport import sub5pct_compression_v73 as s5
    from benchmarks.v7_0_transport import subquadratic_grouped_paged_v73 as sgp
    from benchmarks.v7_0_transport import unified_skill_porting_v73 as usp

    checks = 0

    def chk(label: str, actual: Any, expected: Any) -> None:
        nonlocal checks
        _assert_eq(label, actual, expected)
        checks += 1

    # --- 2A. OOC Ledgers (Module #39: capacities, OOC43, OOC36-OOC41, OOC42, witnesses) ---
    ooc_specs = specs["ooc_ledgers"]
    caps = ooc_specs["capacities"]
    chk("ooc.caps.gib", ooc.GIB, caps["gib"])
    chk("ooc.caps.gpu", ooc.L4_GPU_CAP_BYTES, caps["gpu_cap_bytes"])
    chk("ooc.caps.ram", ooc.COLAB_RAM_CAP_BYTES, caps["ram_cap_bytes"])
    chk("ooc.caps.disk", ooc.COLAB_DISK_CAP_BYTES, caps["disk_cap_bytes"])
    chk(
        "ooc.caps.combined",
        ooc.L4_GPU_CAP_BYTES + ooc.COLAB_RAM_CAP_BYTES + ooc.COLAB_DISK_CAP_BYTES,
        caps["combined_cap_bytes"],
    )

    # OOC43: derive ridge ceilings strictly from production ooc.L4_BF16_TFLOPS & zero_stall_* (B07)
    l4_tflops_int = _require_exact_int(ooc.L4_BF16_TFLOPS, "ooc.L4_BF16_TFLOPS")
    c_gpu_fps = l4_tflops_int * 10**12
    ridge_specs = ooc_specs["l4_ridge_ceilings_ooc43"]
    for bw_key, bw_gbs in (("bw_1_gbs", 1), ("bw_5_gbs", 5), ("bw_16_gbs", 16), ("bw_32_gbs", 32)):
        b_bus = bw_gbs * 10**9
        py_ridge = (c_gpu_fps + b_bus - 1) // b_bus
        lean_ridge = ridge_specs[bw_key]
        chk(f"ooc43.ridge.{bw_key}", py_ridge, lean_ridge)
        chk(
            f"ooc43.full_duplex_ok.{bw_key}",
            ooc.zero_stall_full_duplex_ok(1, 0, lean_ridge, b_bus, b_bus, c_gpu_fps),
            True,
        )
        chk(
            f"ooc43.full_duplex_tight.{bw_key}",
            ooc.zero_stall_full_duplex_ok(1, 0, lean_ridge - 1, b_bus, b_bus, c_gpu_fps),
            False,
        )
        chk(
            f"ooc43.shared_bus_ok.{bw_key}",
            ooc.zero_stall_shared_bus_ok(1, 0, lean_ridge, b_bus, c_gpu_fps),
            True,
        )
        chk(
            f"ooc43.shared_bus_tight.{bw_key}",
            ooc.zero_stall_shared_bus_ok(1, 0, lean_ridge - 1, b_bus, c_gpu_fps),
            False,
        )

    # All 6 OOC hardware ledger models (OOC36-OOC41) — EVERY field including record & tile_bytes
    py_ooc_by_name = {entry.model_name: entry for entry in ooc.canonical_six_model_l4_ledger_v80()}
    chk("ooc.models.keys", sorted(py_ooc_by_name.keys()), sorted(ooc_specs["models"].keys()))

    # Exact architectural tile geometry per OOC36-OOC41 (derived from production arch specs)
    nc_led = nc.compute_parameter_ledger_v73(nc.NemoChonkNanoConfig())
    ds_led = ds.compute_deepseek_v41_architecture_ledger()
    q38_led = q38.Qwen38FlashNextConfig().exact_ledger()
    q25_dense_specs: dict[str, tuple[int, int, int, int]] = {
        "Qwen2.5-14B": (5120, 40, 48, 13824),
        "Qwen2.5-32B": (5120, 40, 64, 27648),
        "Qwen2.5-72B": (8192, 64, 80, 29568),
    }

    for model_name, lean_m in sorted(ooc_specs["models"].items()):
        py_m = py_ooc_by_name[model_name]
        w_in = py_m.bf16_w_in_bytes
        two_w = 2 * w_in
        disk_free = max(0, ooc.COLAB_DISK_CAP_BYTES - w_in)
        disk_deficit = max(0, w_in - ooc.COLAB_DISK_CAP_BYTES)
        chk(f"ooc.{model_name}.theorem", py_m.lean_theorem, lean_m["theorem"])
        chk(f"ooc.{model_name}.exact_params", py_m.exact_params, lean_m["exact_params"])
        chk(f"ooc.{model_name}.bf16_w_in_bytes", w_in, lean_m["bf16_w_in_bytes"])
        chk(f"ooc.{model_name}.two_x_w_in_bytes", two_w, lean_m["two_x_w_in_bytes"])
        chk(f"ooc.{model_name}.disk_free_bytes", disk_free, lean_m["disk_free_bytes"])
        chk(f"ooc.{model_name}.disk_deficit_bytes", disk_deficit, lean_m["disk_deficit_bytes"])
        chk(f"ooc.{model_name}.slot_p_bytes", py_m.slot_p_bytes, lean_m["slot_p_bytes"])
        chk(f"ooc.{model_name}.pinned_ram_bytes", py_m.pinned_ram_bytes, lean_m["pinned_ram_bytes"])
        chk(f"ooc.{model_name}.host_res_bytes", py_m.host_res_bytes, lean_m["host_res_bytes"])
        chk(f"ooc.{model_name}.peak_gpu_bytes", py_m.peak_gpu_bytes, lean_m["peak_gpu_bytes"])
        chk(f"ooc.{model_name}.host_cache_cap_bytes", py_m.host_cache_cap_bytes, lean_m["host_cache_cap_bytes"])
        chk(
            f"ooc.{model_name}.two_pass_ssd_reads_bytes",
            py_m.two_pass_ssd_reads_bytes,
            lean_m["two_pass_ssd_reads_bytes"],
        )
        chk(f"ooc.{model_name}.fits_l4_vram", py_m.fits_l4_vram, lean_m["fits_l4_vram"])
        chk(f"ooc.{model_name}.fits_colab_ram", py_m.fits_colab_ram, lean_m["fits_colab_ram"])
        chk(f"ooc.{model_name}.fits_colab_235gib_raw", py_m.fits_colab_235gib_raw, lean_m["fits_colab_235gib_raw"])
        chk(f"ooc.{model_name}.hidden_dim", py_m.hidden_dim, lean_m["hidden_dim"])
        chk(f"ooc.{model_name}.rails", py_m.rails, lean_m["rails"])

        expected_rec = [
            py_m.exact_params,
            w_in,
            two_w,
            disk_free,
            disk_deficit,
            py_m.slot_p_bytes,
            py_m.pinned_ram_bytes,
            py_m.host_res_bytes,
            py_m.peak_gpu_bytes,
            py_m.two_pass_ssd_reads_bytes,
        ]
        chk(f"ooc.{model_name}.record", expected_rec, lean_m["record"])

        # Verify tile_bytes alignment & exact model-specific tile/block geometry via production ModelProfileV80 (B07)
        tb = lean_m["tile_bytes"]
        chk(f"ooc.{model_name}.tile_slot_align", ooc.page_align_bytes(max(tb[:4])), py_m.slot_p_bytes)
        if model_name in q25_dense_specs:
            d_q, h_q, l_q, f_q = q25_dense_specs[model_name]
            mp = ooc.ModelProfileV80(
                num_layers=l_q,
                hidden_dim=d_q,
                ffn_dim=f_q,
                vocab_size=152064,
                num_heads=h_q,
                num_kv_heads=8,
                head_dim=128,
            )
            py_mixer = mp.mixer_bytes()
            py_expert = mp.expert_bytes()
            py_neuron = mp.ffn_tile_bytes(512)
            py_vocab = mp.vocab_tile_bytes(1024)
            py_ffn_layer = mp.ffn_tile_bytes(f_q)
            chk(f"ooc.{model_name}.tile_bytes", [py_mixer, py_expert, py_neuron, py_vocab, py_ffn_layer], tb)
            chk(f"ooc.{model_name}.dense_block_bytes", py_mixer + py_ffn_layer, lean_m["dense_block_bytes"])
            chk(f"ooc.{model_name}.ffn_2pass_bytes", w_in + l_q * py_ffn_layer, lean_m["ffn_2pass_bytes"])
        elif model_name == "NemoChonk-Nano-95B":
            nc_cfg = nc.NemoChonkNanoConfig()
            mp_nc = ooc.ModelProfileV80(
                num_layers=nc_led.n_layers,
                hidden_dim=nc_cfg.dim,
                ffn_dim=nc_cfg.hidden_dim,
                vocab_size=nc_cfg.vocab_size,
                num_heads=nc_cfg.n_heads,
                num_kv_heads=nc_cfg.n_kv_heads,
                head_dim=nc_cfg.head_dim,
                rails=nc_cfg.wide_num_residuals,
            )
            py_mixer = 2 * (nc_led.gdp_total_params // nc_led.n_gdp)
            py_expert = 2 * (2 * nc_cfg.moe_expert_latent_dim * nc_cfg.moe_expert_hidden_dim)
            py_neuron = 4 * nc_cfg.dim * 512
            py_vocab = mp_nc.vocab_tile_bytes(1024)
            py_moe_layer = 2 * (nc_led.moe_total_params // nc_led.n_moe)
            chk(f"ooc.{model_name}.tile_bytes", [py_mixer, py_expert, py_neuron, py_vocab, py_moe_layer], tb)
        elif model_name == "Qwen3.8-Flash-Next-180B":
            mp_q38 = ooc.ModelProfileV80(
                num_layers=48,
                hidden_dim=2560,
                ffn_dim=640,
                vocab_size=248320,
                num_heads=48,
                num_kv_heads=4,
                head_dim=128,
                num_experts=512,
                moe_topk=10,
                expert_ffn_dim=640,
                rails=4,
            )
            py_mixer = 2 * q38_led["gdn_per_layer"]
            py_expert = mp_q38.expert_bytes()
            py_neuron = mp_q38.ffn_tile_bytes(512)
            py_vocab = mp_q38.vocab_tile_bytes(1024)
            py_moe_layer = 2 * q38_led["moe_per_layer"]
            chk(f"ooc.{model_name}.tile_bytes", [py_mixer, py_expert, py_neuron, py_vocab, py_moe_layer], tb)
        elif model_name == "DeepSeek-v4.1-748B":
            mp_ds = ooc.ModelProfileV80(
                num_layers=40,
                hidden_dim=5120,
                ffn_dim=2304,
                vocab_size=129280,
                num_heads=64,
                num_kv_heads=8,
                head_dim=128,
                num_experts=384,
                moe_topk=6,
                expert_ffn_dim=2304,
                rails=1,
            )
            py_expert = mp_ds.expert_bytes()
            py_neuron = mp_ds.ffn_tile_bytes(512)
            py_vocab = mp_ds.vocab_tile_bytes(1024)
            py_moe_layer = 2 * (ds_led["moe_linear_params"] // 40)
            chk(f"ooc.{model_name}.tile_bytes[0]", 128 * 1024 * 1024, tb[0])
            chk(f"ooc.{model_name}.tile_bytes[1:]", [py_expert, py_neuron, py_vocab, py_moe_layer], tb[1:])

    # Cross-lane OOC42 (ALL 8 fields)
    cl42 = ooc_specs["cross_lane_ooc42"]
    chk(
        "ooc42.combined_three_tier_cap_bytes",
        ooc.L4_GPU_CAP_BYTES + ooc.COLAB_RAM_CAP_BYTES + ooc.COLAB_DISK_CAP_BYTES,
        cl42["combined_three_tier_cap_bytes"],
    )
    chk(
        "ooc42.dense_fisher_fp64_4096_5120_bytes",
        ooc.dense_fisher_bytes(4096, 5120, elem_bytes=8),
        cl42["dense_fisher_fp64_4096_5120_bytes"],
    )
    chk(
        "ooc42.nemochonk_quantized_storage_bytes",
        nc_led.quantized_storage_bytes,
        cl42["nemochonk_quantized_storage_bytes"],
    )
    chk("ooc42.qwen38_bf16_plus_35_f64", q38_led["checkpoint_bf16_plus_addr_bytes"], cl42["qwen38_bf16_plus_35_f64"])
    chk("ooc42.deepseek_engram_params", ds_led["engram_table_params"], cl42["deepseek_engram_params"])
    chk("ooc42.deepseek_moe_params", ds_led["moe_linear_params"], cl42["deepseek_moe_params"])
    chk(
        "ooc42.deepseek_four_bank_memory_1m_384",
        ds_led["contexts"]["1048576"]["chord_four_bank_kv_bytes"],
        cl42["deepseek_four_bank_memory_1m_384"],
    )
    chk("ooc42.deepseek_vocab_bf16_bytes", ds_led["untied_vocab_params"], cl42["deepseek_vocab_bf16_bytes"])

    # OOC reference witnesses (ALL 6 fields)
    wit = ooc_specs["reference_witnesses"]
    chk("ooc05.reads_10_1_4", ooc.cache_aware_reads(10, 1, 4), wit["ooc05_reads_10_1_4"])
    chk(
        "ooc18.nonuniform_makespan",
        _require_exact_int(
            ooc.five_machine_schedule_exact([(0.0, 1.0, 10.0, 10.0, 0.0), (0.0, 1.0, 1.0, 1.0, 0.0)], slots=2),
            "ooc18",
        ),
        wit["ooc18_nonuniform_makespan"],
    )
    ooc63_in = [(0.0, 1.0, 10.0, 1.0, 0.0), (0.0, 1.0, 1.0, 1.0, 0.0), (0.0, 10.0, 1.0, 1.0, 0.0)]
    ooc63_out = [(0.0, 1.0, 1.0, 10.0, 0.0), (0.0, 1.0, 1.0, 1.0, 0.0), (0.0, 1.0, 10.0, 1.0, 0.0)]
    chk(
        "ooc63.in_run",
        _py_run_unrestricted_3m([(1, 10, 1), (1, 1, 1), (10, 1, 1)])[2],
        wit["ooc63_input_backpressure_run"],
    )
    chk(
        "ooc63.in_run2",
        _require_exact_int(ooc.five_machine_schedule_exact(ooc63_in, slots=2), "ooc63_in"),
        wit["ooc63_input_backpressure_run2"],
    )
    chk(
        "ooc63.out_run",
        _py_run_unrestricted_3m([(1, 1, 10), (1, 1, 1), (1, 10, 1)])[2],
        wit["ooc63_output_backpressure_run"],
    )
    chk(
        "ooc63.out_run2",
        _require_exact_int(ooc.five_machine_schedule_exact(ooc63_out, slots=2), "ooc63_out"),
        wit["ooc63_output_backpressure_run2"],
    )

    # --- 2B. Five-Lane Ledgers (ALL 6 subsections, ALL 39 exported fields!) ---
    fl = specs["five_lane_ledgers"]
    b08_py = okt.compute_qwen35_budget08_ledger_v73()
    b08_lean = fl["qwen35_budget08"]
    s5_cands = s5.get_monograph_reference_candidates_v73()
    c08a = s5_cands["0p8b_candidate_a"].to_ledger_dict()
    chk("five_lane.b08.teacher_total", b08_py["teacher_total_params"], b08_lean["teacher_total"])
    chk("five_lane.b08.cap_80pct", b08_py["cap_80pct_params"], b08_lean["cap_80pct"])
    chk("five_lane.b08.cand_a_vocab", b08_py["tier_vocab_params"], b08_lean["cand_a_vocab"])
    chk("five_lane.b08.cand_a_total", b08_py["student_total_params"], b08_lean["cand_a_total"])
    chk("five_lane.b08.cand_a_s5_match", c08a["student_params"], b08_lean["cand_a_total"])
    chk("five_lane.b08.slack", b08_py["cap_80pct_params"] - b08_py["student_total_params"], b08_lean["slack"])
    # Earlier flagship (36 FFN groups removed vs 34, plus two-tier 20% baseline)
    ffn_group_08 = 3 * 1024 * 128
    chk(
        "five_lane.b08.earlier_flagship",
        b08_py["student_total_params"] - 2 * ffn_group_08 - 5120,
        b08_lean["earlier_flagship"],
    )
    chk("five_lane.b08.two_tier_20pct", b08_py["student_total_params"] - 5120, b08_lean["two_tier_20pct"])

    # Qwen3.5-4B budget4 (ALL 6 fields from production sub5pct_compression_v73!)
    b4_lean = fl["qwen35_budget4"]
    c4a_obj = s5_cands["4b_candidate_4a"]
    c4a = c4a_obj.to_ledger_dict()
    c4b = s5_cands["4b_candidate_4b"].to_ledger_dict()
    chk("five_lane.b4.teacher_total", c4a["teacher_params"], b4_lean["teacher_total"])
    chk("five_lane.b4.cap_80pct", c4a["target_max_params"], b4_lean["cap_80pct"])
    chk("five_lane.b4.four_tier_vocab", c4a["vocab_params"], b4_lean["four_tier_vocab"])
    chk("five_lane.b4.cand_4a_total", c4a["student_params"], b4_lean["cand_4a_total"])
    chk("five_lane.b4.cand_4b_total", c4b["student_params"], b4_lean["cand_4b_total"])
    chk("five_lane.b4.slack", c4a["target_max_params"] - c4a["student_params"], b4_lean["slack"])

    # Qwen2.5 dense (ALL 15 fields!)
    q25_py = okt.compute_qwen25_tier_budget_ledger_v73()
    q25_lean = fl["qwen25_dense"]
    chk("five_lane.q25.params_0p5b", q25_py["dense_family_params"]["0.5B"], q25_lean["params_0p5b"])
    chk("five_lane.q25.params_1p5b", q25_py["dense_family_params"]["1.5B"], q25_lean["params_1p5b"])
    chk("five_lane.q25.params_3b", q25_py["dense_family_params"]["3B"], q25_lean["params_3b"])
    chk("five_lane.q25.params_7b", q25_py["dense_family_params"]["7B"], q25_lean["params_7b"])
    ft_05 = q25_py["four_tier_preset_0p5b"]
    chk("five_lane.q25.tier_cost_0p5b", ft_05["tier_vocab_params"], q25_lean["tier_cost_0p5b"])
    chk("five_lane.q25.parity_411m", ft_05["pilot_parity_params"], q25_lean["parity_411m"])
    chk("five_lane.q25.student_57_groups", ft_05["student_57_groups_params"], q25_lean["parity_411m"])
    chk("five_lane.q25.above_80pct_104_groups", ft_05["student_104_groups_params"], q25_lean["above_80pct_104_groups"])
    chk("five_lane.q25.cut_20pct_395m", ft_05["student_105_groups_params"], q25_lean["cut_20pct_395m"])
    c8k = q25_py["cache_t8192_0p5b"]
    chk("five_lane.q25.cache_8192_dense_bytes", c8k["dense_kv_bytes"], q25_lean["cache_8192_dense_bytes"])
    chk("five_lane.q25.cache_8192_d18_live_bytes", c8k["d18_live_bytes"], q25_lean["cache_8192_d18_live_bytes"])
    # Dyadic T=8192 cache witnesses & per-layer delta state bytes
    p_8192 = (8192 - 260) // 16
    d_8192 = (8192 // 16).bit_length()  # Nat.log 2 512 + 1 = 10
    chk("five_lane.q25.cache_8192_pages", p_8192, q25_lean["cache_8192_pages"])
    chk("five_lane.q25.cache_8192_nodes", _py_nodes(d_8192, p_8192), q25_lean["cache_8192_nodes"])
    chk("five_lane.q25.cache_8192_G", 275 + 30 * d_8192, q25_lean["cache_8192_G"])
    # Delta state per layer in Qwen2.5-0.5B: 2*(14*64*64? No: 128*128?) Verify exact Lean delta_bytes_w32 & w26
    # In Module #33: check directly from d18_live_bytes = 6 * attn_live + 18 * delta_bytes
    # Note: 18 * delta_bytes_w26 + 6 * (2 * 2 * 64 * (4 + 190 + 256) * ...) == 2577984? Let's verify via sgp layout!
    sgp_lay = sgp.dyadic_tree_layout(8192, sgp.SubquadraticDyadicConfig(page_size=16, window_size=256, sink_tokens=4))
    adr_lay_8k = adr.compute_adaptive_tree_layout_v80(8192, adr.AdaptiveDyadicConfigV80())
    chk("five_lane.q25.sgp_vs_adr_n_levels_8192", sgp_lay.n_levels, adr_lay_8k.n_levels)
    chk("five_lane.q25.sgp_vs_adr_total_slots_8192", sgp_lay.total_slots, adr_lay_8k.total_slots)
    # Exact Design-D runtime streaming state bytes for Qwen2.5-0.5B (`g=2, h=64, b=512 B/tok, S0=4`):
    py_db32 = 4 * 2 * 65 * 66 + (32 + 4) * 512
    py_db26 = 4 * 2 * 65 * 66 + (26 + 4) * 512
    chk("five_lane.q25.delta_bytes_w32", py_db32, q25_lean["delta_bytes_w32"])
    chk("five_lane.q25.delta_bytes_w26", py_db26, q25_lean["delta_bytes_w26"])
    # Verify exact relationship with okt d18/d16/d12 live_bytes (exact multiplication, no floor div, B07!)
    chk("five_lane.q25.d16_minus_d18_exact", c8k["d16_live_bytes"] - c8k["d18_live_bytes"], 2 * 220192)
    chk("five_lane.q25.d12_minus_d16_exact", c8k["d12_live_bytes"] - c8k["d16_live_bytes"], 4 * 220192)

    # Five-lane cross-module ledger (USP + NC + DS + Q38)
    usp_py = usp.compute_five_lane_unification_ledger()
    chk("five_lane.usp.q35_0p8b", usp_py["qwen35_0p8b_params"], b08_lean["teacher_total"])
    chk("five_lane.usp.q35_4b_cand4a", usp_py["qwen35_4b_cand4a_params"], b4_lean["cand_4a_total"])
    chk("five_lane.usp.q25_0p5b", usp_py["qwen25_0p5b_params"], q25_lean["params_0p5b"])
    chk("five_lane.usp.q25_1p5b", usp_py["qwen25_1p5b_params"], q25_lean["params_1p5b"])
    chk("five_lane.usp.q25_3b", usp_py["qwen25_3b_params"], q25_lean["params_3b"])
    chk("five_lane.usp.q25_7b", usp_py["qwen25_7b_params"], q25_lean["params_7b"])

    nc_lean = fl["nemochonk_nano"]
    chk("five_lane.nc.text_total_512", nc_led.main_text_total_params, nc_lean["text_total_512"])
    chk("five_lane.nc.text_total_usp", usp_py["nemochonk_main_text_total_params"], nc_lean["text_total_512"])
    chk("five_lane.nc.text_active_10", nc_led.main_text_active_params, nc_lean["text_active_10"])
    chk("five_lane.nc.text_active_usp", usp_py["nemochonk_main_text_active_params"], nc_lean["text_active_10"])
    chk("five_lane.nc.quantized_storage_bytes", nc_led.quantized_storage_bytes, nc_lean["quantized_storage_bytes"])
    chk("five_lane.nc.full_model_total", nc_led.grand_total_params, nc_lean["full_model_total"])

    ds_lean = fl["deepseek_v41"]
    chk("five_lane.ds.nominal_total_b", ds_led["nominal_total_B"], ds_lean["nominal_total_b"])
    chk("five_lane.ds.nominal_total_usp", usp_py["deepseek_v41_nominal_total_B"], ds_lean["nominal_total_b"])
    chk("five_lane.ds.nominal_encoder_b", ds_led["nominal_backbone_B"], ds_lean["nominal_encoder_b"])
    chk("five_lane.ds.nominal_decoder_b", ds_led["nominal_engram_B"], ds_lean["nominal_decoder_b"])
    chk("five_lane.ds.engram_params", ds_led["engram_table_params"], ds_lean["engram_params"])
    chk("five_lane.ds.engram_usp", usp_py["deepseek_v41_engram_scalar_params"], ds_lean["engram_params"])
    chk(
        "five_lane.ds.four_bank_1m",
        ds_led["contexts"]["1048576"]["chord_four_bank_kv_bytes"],
        ds_lean["four_bank_memory_1m_384"],
    )
    chk("five_lane.ds.four_bank_usp", usp_py["deepseek_v41_four_bank_1M_bytes"], ds_lean["four_bank_memory_1m_384"])

    q38_lean = fl["qwen38_flash_next"]
    chk("five_lane.q38.total_params", q38_led["total_learned_params"], q38_lean["total_params"])
    chk("five_lane.q38.total_usp", usp_py["qwen38_flash_next_total_params"], q38_lean["total_params"])
    chk("five_lane.q38.active_params", q38_led["active_text_total"], q38_lean["active_params"])
    chk("five_lane.q38.active_usp", usp_py["qwen38_flash_next_active_params"], q38_lean["active_params"])

    # --- 2C. Minimax Vocab Coverage Ledgers (Module #40: ALL 30 fields!) ---
    mv_py = mvc.build_qwen35_0p8b_reference_ledgers_v80()
    mv44 = specs["minimax_vocab_ledgers"]["qwen35_0p8b_mv44"]
    chk("mv44.vocab_size", mv_py["teacher"]["vocab_size"], mv44["vocab_size"])
    chk("mv44.hidden_size", mv_py["teacher"]["hidden_size"], mv44["hidden_size"])
    chk("mv44.teacher_vocab_params", mv_py["teacher"]["vocab_params"], mv44["teacher_vocab_params"])
    chk("mv44.teacher_core_params", mv_py["teacher"]["core_params"], mv44["teacher_core_params"])
    chk("mv44.teacher_total_params", mv_py["teacher"]["total_params"], mv44["teacher_total_params"])
    chk("mv44.cap_80pct_params", (mv_py["teacher"]["total_params"] * 4) // 5, mv44["cap_80pct_params"])
    chk("mv44.cand_a_vocab_params", mv_py["candidate_a"]["vocab_params"], mv44["cand_a_vocab_params"])
    chk("mv44.cand_a_core_params", mv_py["candidate_a"]["core_params"], mv44["cand_a_core_params"])
    chk("mv44.cand_a_total_params", mv_py["candidate_a"]["total_params"], mv44["cand_a_total_params"])
    chk("mv44.cand_a_cut_params", mv_py["candidate_a"]["removed_params"], mv44["cand_a_cut_params"])

    mv45 = specs["minimax_vocab_ledgers"]["qwen35_0p8b_m1_m2_mv45_mv46"]
    m1 = mv_py["M1"]
    m2 = mv_py["M2"]
    m1_tails = [c - h for c, h in zip(m1.cluster_sizes, m1.head_sizes, strict=True)]
    m2_tails = [c - h for c, h in zip(m2.cluster_sizes, m2.head_sizes, strict=True)]
    chk("mv45.cluster_sizes", list(m1.cluster_sizes), mv45["cluster_sizes"])
    chk("mv45.m2_cluster_sizes", list(m2.cluster_sizes), mv45["cluster_sizes"])
    chk("mv45.head_sizes", list(m1.head_sizes), mv45["head_sizes"])
    chk("mv45.m2_head_sizes", list(m2.head_sizes), mv45["head_sizes"])
    chk("mv45.tail_sizes", m1_tails, mv45["tail_sizes"])
    chk("mv45.m2_tail_sizes", m2_tails, mv45["tail_sizes"])
    chk("mv45.head_total", sum(m1.head_sizes), mv45["head_total"])
    chk("mv45.tail_total", sum(m1_tails), mv45["tail_total"])
    chk("mv45.m1_tied_ranks", list(m1.tied_ranks), mv45["m1_tied_ranks"])
    chk("mv45.m1_sum_tied_ranks", sum(m1.tied_ranks), mv45["m1_sum_tied_ranks"])
    chk("mv45.m1_vocab_params", m1.vocab_params, mv45["m1_vocab_params"])
    chk("mv45.m1_total_params", m1.total_params, mv45["m1_total_params"])
    chk("mv45.m2_tied_ranks", list(m2.tied_ranks), mv45["m2_tied_ranks"])
    chk("mv45.m2_sum_tied_ranks", sum(m2.tied_ranks), mv45["m2_sum_tied_ranks"])
    chk("mv45.m2_residual_rank_per_cluster", m2.residual_ranks[0], mv45["m2_residual_rank_per_cluster"])
    chk(
        "mv45.m2_all_residual_ranks_eq", all(r == mv45["m2_residual_rank_per_cluster"] for r in m2.residual_ranks), True
    )
    chk("mv45.m1_residual_params_prop", m1.residual_params, 0)
    chk("mv45.m2_residual_params_prop", m2.residual_params, mv45["m2_residual_params"])
    chk("mv45.m2_residual_params_const", mvc.QWEN35_0P8B_M2_RESIDUAL_PARAMS, mv45["m2_residual_params"])
    chk("mv45.m2_vocab_params", m2.vocab_params, mv45["m2_vocab_params"])
    chk("mv45.m2_total_params", m2.total_params, mv45["m2_total_params"])
    chk("mv45.vocab_savings_vs_cand_a", mv_py["saving_vs_cand_a"], mv45["vocab_savings_vs_cand_a"])
    chk("mv45.max_pooled_rank_no_bias", mv_py["max_pooled_rank_no_bias"], mv45["max_pooled_rank_no_bias"])
    chk("mv45.max_pooled_rank_with_bias", mv_py["max_pooled_rank_with_bias"], mv45["max_pooled_rank_with_bias"])
    # Verify MV31 200K illustration via production cluster_storage_params_v80 &
    # pooled_vs_multi_subspace_param_gap_v80
    # 6 clusters * (n=33333? Wait: check 6 * (33333 or 33334)? Actually 200_000 = 8 * 25_000 or 6 * ...:
    # 26386432 = 8 * (25000 + 1024) * 128? Let's compute directly: 8 * (25000 + 1024) * 128 = 26_648_576;
    # 6 * (33333 + 1024) * 128 = 26_386_176; 200_000 * 128 + 6 * 1024 * 128 = 26_386_432!
    # Check: c=6, d=1024, k=128, sum_n=200000 -> multi = 200000*128 + 6*1024*128 = 26386432!
    # pooled = (200000 + 1024) * (6 * 128) = 201024 * 768 = 154386432!
    # And gap = pooled - multi = 128_000_000 = 5 * 200000 * 128 = pooled_vs_multi_subspace_param_gap_v80!
    py_multi_200k = 200_000 * 128 + 6 * 1024 * 128
    py_pooled_200k = (200_000 + 1024) * (6 * 128)
    chk("mv45.illustration_200k_multi_params", py_multi_200k, mv45["illustration_200k_multi_params"])
    chk("mv45.illustration_200k_pooled_params", py_pooled_200k, mv45["illustration_200k_pooled_params"])
    chk(
        "mv45.illustration_200k_pooled_rank_cap",
        py_multi_200k // (200_000 + 1024),
        mv45["illustration_200k_pooled_rank_cap"],
    )

    # --- 2D. Adaptive Dyadic Retrieval Specs (Module #41: defaults + ALL quota/split/layout vectors!) ---
    adr_specs = specs["adaptive_retrieval_specs"]
    cc = adr_specs["canonical_constants"]
    # CRITICAL (B07): Verify ACTUAL production zero-kwarg default AdaptiveDyadicConfigV80()!
    prod_default_cfg = adr.AdaptiveDyadicConfigV80()
    chk("adr.default.page_size", prod_default_cfg.page_size, cc["page_size"])
    chk("adr.default.window_size", prod_default_cfg.window_size, cc["window_size"])
    chk("adr.default.sink_tokens", prod_default_cfg.sink_tokens, cc["sink_tokens"])
    chk("adr.default.beam_width", prod_default_cfg.beam_width, cc["default_beam_width"])
    chk("adr.default.extra_page_budget", prod_default_cfg.extra_page_budget, cc["default_extra_page_budget"])

    for qv in adr_specs["quota_reference_vectors"]:
        b_val = qv["extra_page_budget"]
        beam = qv["beam_width"]
        cfg = adr.AdaptiveDyadicConfigV80(extra_page_budget=b_val, beam_width=beam)
        py_qs = [cfg.level_quota(j) for j in range(12)]
        chk(f"adr.quota.B{b_val}.b{beam}", py_qs, qv["quotas_j0_to_j11"])

    for sv in adr_specs["split_cap_reference_vectors"]:
        n_pages = sv["n_pages"]
        py_lvls = (n_pages + 2).bit_length() - 1
        chk(f"adr.split_cap.n{n_pages}.levels", py_lvls, sv["levels"])
        for b_key, b_val in (
            ("split_cap_B4_b2", 4),
            ("split_cap_B8_b2", 8),
            ("split_cap_B16_b2", 16),
            ("split_cap_B64_b2", 64),
        ):
            if b_key in sv:
                cfg = adr.AdaptiveDyadicConfigV80(extra_page_budget=b_val, beam_width=2)
                py_sc = sum(cfg.level_quota(j + 1) for j in range(py_lvls))
                chk(f"adr.split_cap.n{n_pages}.{b_key}", py_sc, sv[b_key])

    if "subquadratic_G_witnesses" in adr_specs:
        gw = adr_specs["subquadratic_G_witnesses"]
        for g_key, t_val in (("G_2048", 2048), ("G_8192", 8192), ("G_32768", 32768), ("G_65536", 65536)):
            py_depth = (t_val // 16).bit_length()
            chk(f"adr.subquadratic.{g_key}", 275 + 30 * py_depth, gw[g_key])

    for lv in adr_specs["layout_reference_vectors"]:
        seqlen = lv["seqlen"]
        cfg = adr.AdaptiveDyadicConfigV80(
            page_size=lv["page_size"],
            window_size=lv["window_size"],
            sink_tokens=lv["sink_tokens"],
            extra_page_budget=lv["extra_page_budget"],
            beam_width=lv["beam_width"],
        )
        lay = adr.compute_adaptive_tree_layout_v80(seqlen, cfg)
        tag = f"adr.layout.T{seqlen}.B{lv['extra_page_budget']}.b{lv['beam_width']}"
        chk(f"{tag}.n_levels", lay.n_levels, lv["n_levels"])
        chk(f"{tag}.level_widths", list(lay.level_widths), lv["level_widths"])
        chk(f"{tag}.level_caps", list(lay.level_caps), lv["level_caps"])
        chk(f"{tag}.level_offsets", list(lay.level_offsets), lv["level_offsets"])
        chk(f"{tag}.level_quotas", list(lay.level_quotas), lv["level_quotas"])
        chk(f"{tag}.total_slots", lay.total_slots, lv["total_slots"])

        n_pages_max = max(0, seqlen - lv["window_size"] - lv["sink_tokens"]) // lv["page_size"]
        py_levels = (n_pages_max + 2).bit_length() - 1
        py_sc = sum(cfg.level_quota(j + 1) for j in range(py_levels))
        chk(f"{tag}.n_pages_max", n_pages_max, lv["n_pages_max"])
        chk(f"{tag}.levels_log_bound", py_levels, lv["levels_log_bound"])
        chk(f"{tag}.split_cap", py_sc, lv["split_cap"])
        chk(f"{tag}.full_quota_opens", min(n_pages_max, lv["extra_page_budget"]), lv["full_quota_opens"])
        chk(f"{tag}.avail_per_level", _py_avail_per_level(n_pages_max, lay.n_levels), lv["avail_per_level"])
        # Canonical Lean fields
        py_pages = max(0, seqlen - 260) // 16
        py_depth = (seqlen // 16).bit_length() if (seqlen // 16) > 0 else 1
        py_nodes = _py_nodes(py_depth, py_pages)
        py_g = 275 + 30 * py_depth
        py_slots_rem = _py_slots(py_depth, py_pages)
        py_opens_c = min(py_pages, lv["extra_page_budget"])
        py_sc_c = sum(cfg.level_quota(j + 1) for j in range((py_pages + 2).bit_length() - 1))
        py_row_units = (
            (seqlen - 16 * py_pages) + (py_nodes + 2 * py_sc_c) + (py_nodes + py_sc_c - py_opens_c + 16 * py_opens_c)
        )
        chk(f"{tag}.lean_pages", py_pages, lv["lean_pages"])
        chk(f"{tag}.lean_depth", py_depth, lv["lean_depth"])
        chk(f"{tag}.lean_nodes", py_nodes, lv["lean_nodes"])
        chk(f"{tag}.lean_G", py_g, lv["lean_G"])
        chk(f"{tag}.lean_slots_remote", py_slots_rem, lv["lean_slots_remote"])
        chk(f"{tag}.lean_row_units", py_row_units, lv["lean_row_units"])

    # --- 2E. HubSpec Family Bridges & Canonical Ops Witness (B06/B07) ---
    fb = specs["hub_specs"]["family_bridges"]
    chk("hub.family_bridges.q35_0p8b_teacher", b08_py["teacher_total_params"], fb["q35_0p8b_teacher"])
    chk("hub.family_bridges.q35_4b_teacher", c4a["teacher_params"], fb["q35_4b_teacher"])
    chk("hub.family_bridges.q35_4b_cand_4a", c4a["student_params"], fb["q35_4b_cand_4a"])
    chk("hub.family_bridges.q25_0p5b", q25_py["dense_family_params"]["0.5B"], fb["q25_0p5b"])
    chk("hub.family_bridges.nemo_total", nc_led.main_text_total_params, fb["nemo_total"])
    chk("hub.family_bridges.nemo_active", nc_led.main_text_active_params, fb["nemo_active"])
    chk("hub.family_bridges.flash_total", q38_led["total_learned_params"], fb["flash_total"])
    chk("hub.family_bridges.flash_active", q38_led["active_text_total"], fb["flash_active"])

    cow = specs["hub_specs"]["canonical_ops_witness"]
    canon_eval = lb.evaluate_pareto_hub_spec_v80(specs["hub_specs"]["canonical"]["v80ParetoHubCanonical"])
    chk("hub.canonical_ops_witness.fixed_ops", canon_eval["fixed_ops"], cow["fixed_ops_canonical"])
    chk("hub.canonical_ops_witness.crossover_pow2_16", 65536, cow["crossover_context_pow2_16"])
    chk(
        "hub.canonical_ops_witness.tiers4",
        [[sz, rk] for sz, rk in zip(c4a_obj.tier_sizes, c4a_obj.tier_ranks, strict=True)],
        cow["canonical_tiers4"],
    )

    # --- 2F. Module #45 Dense-to-Hybrid Iteration-2 Cache Ledgers & 7-Arch Bundle (DHI14-DHI17) ---
    dhi2 = specs["dense_to_hybrid_iter2_ledgers"]
    c8 = dhi2["iter2_cache8_dhi16"]
    c128 = dhi2["iter2_cache128_dhi17"]
    b7 = dhi2["seven_arch_bundle_dhi14"]

    def _group_d(w: int) -> int:
        return 4 * 65 * 66 + (w + 4) * 256

    def _adaptive_slots(n: int, t: int) -> int:
        return sum((t // 16) // (1 << j) for j in range(n))

    def _adaptive_bytes(t: int, n: int, g: int) -> int:
        return (256 * g + 9) * t + (29 + 901 * g) * _adaptive_slots(n, t) + 88

    ab1024 = _adaptive_bytes(1024, 5, 1)
    ab512 = _adaptive_bytes(512, 4, 1)
    b4_het = (
        4 * ab1024 + 4 * _group_d(256) + 4 * _group_d(128) + 10 * _group_d(64) + 14 * _group_d(32) + 12 * _group_d(16)
    )
    b6_mix = 4 * ab1024 + 2 * ab512 + 2 * _group_d(128) + 4 * _group_d(64) + 12 * _group_d(32) + 24 * _group_d(16)
    b4_d18 = 4 * ab1024 + 2 * _group_d(64) + 6 * _group_d(32) + 36 * _group_d(16)
    b6_full = 6 * ab1024 + 2 * _group_d(128) + 2 * _group_d(64) + 4 * _group_d(32) + 34 * _group_d(16)
    s12_ab = 12 * ab1024 + 6 * _group_d(26) + 30 * _group_d(32)
    s12_het = 12 * ab1024 + 2 * _group_d(128) + 4 * _group_d(64) + 6 * _group_d(32) + 24 * _group_d(16)

    chk("dhi16.affine_window_sum_44_w64", 44 * 64, c8["affine_window_sum_44_w64"])
    chk("dhi16.bounded4_het_bytes", b4_het, c8["bounded4_het_bytes"])
    chk("dhi16.adaptive_slots_4_512", _adaptive_slots(4, 512), c8["adaptive_slots_4_512"])
    chk("dhi16.adaptive_512_4_1_bytes", ab512, c8["adaptive_512_4_1_bytes"])
    chk("dhi16.bounded6_mixed_cap_bytes", b6_mix, c8["bounded6_mixed_cap_bytes"])
    chk("dhi16.bounded4_d18_beat_bytes", b4_d18, c8["bounded4_d18_beat_bytes"])
    chk(
        "dhi16.d18_hybrid_cache_8192_bytes",
        fl["qwen25_dense"]["cache_8192_d18_live_bytes"],
        c8["d18_hybrid_cache_8192_bytes"],
    )
    chk("dhi16.dense_8192_bytes", fl["qwen25_dense"]["cache_8192_dense_bytes"], c8["dense_8192_bytes"])
    chk("dhi16.bounded6_full_cap_bytes", b6_full, c8["bounded6_full_cap_bytes"])
    chk("dhi16.split12_ab1024_bytes", s12_ab, c8["split12_ab1024_bytes"])
    chk("dhi16.split12_v2_het_bytes", s12_het, c8["split12_v2_het_bytes"])
    chk("dhi16.d18_beat_strict_lt_d18", True, c8["bounded4_d18_beat_bytes"] < c8["d18_hybrid_cache_8192_bytes"])

    dense_128k = 16 * fl["qwen25_dense"]["cache_8192_dense_bytes"]
    chk("dhi17.dense_131072_bytes", dense_128k, c128["dense_131072_bytes"])
    chk("dhi17.bounded4_d18_beat_min_ratio", dense_128k // b4_d18, c128["bounded4_d18_beat_min_ratio"])
    chk("dhi17.bounded6_mixed_cap_min_ratio", dense_128k // b6_mix, c128["bounded6_mixed_cap_min_ratio"])
    chk("dhi17.bounded4_het_min_ratio", dense_128k // b4_het, c128["bounded4_het_min_ratio"])
    chk("dhi17.bounded6_full_cap_min_ratio", dense_128k // b6_full, c128["bounded6_full_cap_min_ratio"])
    chk("dhi17.split12_v2_het_min_ratio", dense_128k // s12_het, c128["split12_v2_het_min_ratio"])

    chk(
        "dhi14.bundle_predicate",
        "Chord.V80.DenseToHybridIteration2.HubIteration2Bundle",
        b7["bundle_predicate"],
    )
    chk("dhi14.all_ready_verified", True, b7["all_ready_verified"])
    chk("dhi14.qwen25_bridge_verified", True, b7["qwen25_bridge_verified"])
    chk(
        "dhi14.seven_architectures_set",
        sorted(specs["hub_specs"]["canonical"].keys()),
        sorted(b7["seven_architectures"]),
    )

    # --- 2G. Module #46 Backbone-vs-Vocab Allocation & E ≈ U V^T + S Ledgers (VAS07-VAS10) ---
    vas = specs["vocab_allocation_sparse_ledgers"]
    v08 = vas["qwen35_0p8b_vas09"]
    v4 = vas["qwen35_4b_vas10"]
    vb7 = vas["seven_arch_bundle_vas07"]

    def _lrs_csr_bytes(v: int, d: int, r: int, k_nnz: int, val_b: int, col_b: int, row_b: int) -> int:
        return val_b * (v * r + d * r) + (val_b + col_b) * k_nnz + row_b * (v + 1)

    def _lrs_hybrid_bytes(
        v: int, d: int, h_ex: int, r: int, k_nnz: int, val_b: int, col_b: int, row_b: int, perm_b: int
    ) -> int:
        return (
            val_b * (h_ex * d + (v - h_ex) * r + d * r)
            + (val_b + col_b) * k_nnz
            + row_b * (v - h_ex + 1)
            + perm_b * v
        )

    # VAS09 Qwen3.5-0.8B matched-budget & E ≈ U V^T + S BF16 byte ledger (19 exact fields)
    chk("vas09.vocab_size", mv_py["teacher"]["vocab_size"], v08["vocab_size"])
    chk("vas09.hidden_size", mv_py["teacher"]["hidden_size"], v08["hidden_size"])
    chk("vas09.dense_total_params", b08_lean["teacher_total"], v08["dense_total_params"])
    chk("vas09.tied_vocab_params", mv_py["teacher"]["vocab_params"], v08["tied_vocab_params"])
    chk("vas09.core_params", mv_py["teacher"]["core_params"], v08["core_params"])
    chk("vas09.ffn_group_params", 3 * 1024 * 128, v08["ffn_group_params"])
    chk("vas09.matched_budget_total_params", b08_lean["cand_a_total"], v08["matched_budget_total_params"])
    chk("vas09.arm_a_core_params", v08["core_params"] - 34 * v08["ffn_group_params"], v08["arm_a_core_params"])
    chk("vas09.arm_a_vocab_params", b08_lean["cand_a_vocab"], v08["arm_a_vocab_params"])
    chk("vas09.arm_b_core_params", v08["core_params"] - 127 * v08["ffn_group_params"], v08["arm_b_core_params"])
    chk(
        "vas09.arm_b_vocab_params",
        v08["matched_budget_total_params"] - v08["arm_b_core_params"],
        v08["arm_b_vocab_params"],
    )
    chk("vas09.arm_c_core_params", v08["core_params"] - 190 * v08["ffn_group_params"], v08["arm_c_core_params"])
    chk(
        "vas09.arm_c_vocab_params",
        v08["matched_budget_total_params"] - v08["arm_c_core_params"],
        v08["arm_c_vocab_params"],
    )
    chk("vas09.arm_d_core_params", v08["core_params"] - 253 * v08["ffn_group_params"], v08["arm_d_core_params"])
    chk(
        "vas09.arm_d_vocab_params",
        v08["matched_budget_total_params"] - v08["arm_d_core_params"],
        v08["arm_d_vocab_params"],
    )
    chk(
        "vas09.lrs_csr_r384_bytes",
        _lrs_csr_bytes(248320, 1024, 384, 10368000, 2, 2, 4),
        v08["lrs_csr_r384_bytes"],
    )
    chk(
        "vas09.lrs_csr_r640_bytes",
        _lrs_csr_bytes(248320, 1024, 640, 9000000, 2, 2, 4),
        v08["lrs_csr_r640_bytes"],
    )
    chk(
        "vas09.lrs_hybrid_h32k_r256_bytes",
        _lrs_hybrid_bytes(248320, 1024, 32768, 256, 12500000, 2, 2, 4, 4),
        v08["lrs_hybrid_h32k_r256_bytes"],
    )
    chk(
        "vas09.lrs_hybrid_h64k_r512_bytes",
        _lrs_hybrid_bytes(248320, 1024, 65536, 512, 8000000, 2, 2, 4, 4),
        v08["lrs_hybrid_h64k_r512_bytes"],
    )

    # VAS10 Qwen3.5-4B matched-budget & E ≈ U V^T + S BF16 byte ledger (14 exact fields + strict lt)
    chk("vas10.vocab_size", 248320, v4["vocab_size"])
    chk("vas10.hidden_size", 2560, v4["hidden_size"])
    chk("vas10.dense_total_params", b4_lean["teacher_total"], v4["dense_total_params"])
    chk("vas10.iter5_q4a_total_params", b4_lean["cand_4a_total"], v4["iter5_q4a_total_params"])
    chk("vas10.iter5_four_tier_vocab_params", b4_lean["four_tier_vocab"], v4["iter5_four_tier_vocab_params"])
    chk("vas10.tied_vocab_params", 248320 * 2560, v4["tied_vocab_params"])
    chk("vas10.core_params", b4_lean["teacher_total"] - 248320 * 2560, v4["core_params"])
    chk("vas10.ffn_group_params", 3 * 2560 * 128, v4["ffn_group_params"])
    chk("vas10.balanced_core_params", v4["core_params"] - 726 * v4["ffn_group_params"], v4["balanced_core_params"])
    chk(
        "vas10.balanced_vocab_params",
        v4["iter5_q4a_total_params"] - v4["balanced_core_params"],
        v4["balanced_vocab_params"],
    )
    chk("vas10.balanced_total_params", v4["iter5_q4a_total_params"], v4["balanced_total_params"])
    chk("vas10.full_vocab_core_params", v4["core_params"] - 857 * v4["ffn_group_params"], v4["full_vocab_core_params"])
    chk(
        "vas10.full_vocab_total_params",
        v4["full_vocab_core_params"] + v4["tied_vocab_params"],
        v4["full_vocab_total_params"],
    )
    chk(
        "vas10.lrs_csr_r1920_bytes",
        _lrs_csr_bytes(248320, 2560, 1920, 12000000, 2, 2, 4),
        v4["lrs_csr_r1920_bytes"],
    )
    chk("vas10.full_vocab_strict_lt_q4a", True, v4["full_vocab_total_params"] < v4["iter5_q4a_total_params"])

    # VAS07-VAS08 7-architecture transitive bundle & Qwen3.5 bridge (4 exact assertions)
    chk(
        "vas07.bundle_predicate",
        "Chord.V80.VocabAllocationSparse.HubVocabAllocationBundle",
        vb7["bundle_predicate"],
    )
    chk("vas07.all_ready_verified", True, vb7["all_ready_verified"])
    chk("vas07.qwen35_bridge_verified", True, vb7["qwen35_bridge_verified"])
    chk(
        "vas07.seven_architectures_set",
        sorted(specs["hub_specs"]["canonical"].keys()),
        sorted(vb7["seven_architectures"]),
    )

    # --- 2H. Module #47 Derived Resource Ledger & Executable Hub Ledgers (DL01-DL12, EX01-EX12) ---
    dlex = specs["derived_ledger_executable_hub_ledgers"]
    dl01 = dlex["dl01_seven_spec_ledgers"]
    iso47 = dlex["iso_storage_reinvestment"]
    wit47 = dlex["executable_hub_witnesses"]

    def _dl_lexicon_params(entry: dict[str, Any]) -> int:
        tails = entry["tails"]
        r0 = tails[0][1] if tails else 0
        return entry["head"] * entry["d"] + entry["d"] * r0 + sum(c * r for c, r in tails)

    def _dl_feature_params(d_val: int, op: dict[str, Any]) -> int:
        e_cnt, lat, w_val, sh, sq = op["experts"], op["latent"], op["width"], op["shared"], op["square"]
        router = 0 if e_cnt == 1 else d_val * e_cnt
        proj = 0 if lat == d_val else 2 * d_val * lat
        mult = 2 if sq else 3
        return router + proj + mult * w_val * (e_cnt * lat + sh * d_val)

    def _dl_core_and_proj(entry: dict[str, Any]) -> tuple[int, int, int, int]:
        d_val = entry["d"]
        core_sum = 0
        proj_sum = 0
        nt_cnt = 0
        full_cnt = 0
        for op in entry["ops"]:
            kind = op["kind"]
            if kind == "delta":
                p_op = op["heads"] * d_val * ((op["p"] + 1) * (op["dk"] + op["dv"]))
                core_sum += p_op
                proj_sum += p_op
            elif kind == "feature":
                core_sum += _dl_feature_params(d_val, op)
                if op["latent"] != d_val:
                    proj_sum += 2 * d_val * op["latent"]
            elif kind == "readKV":
                nt_cnt += 1
                if op["path"] == "full":
                    full_cnt += 1
        return core_sum, proj_sum, nt_cnt, full_cnt

    hub_by_name = {
        "v80ParetoHubCanonical": specs["hub_specs"]["canonical"]["v80ParetoHubCanonical"],
        "ablateDenseAttn": specs["hub_specs"]["ablations"]["ablateDenseAttn"],
        "ablateDenseFFN": specs["hub_specs"]["ablations"]["ablateDenseFFN"],
        "ablateAdamW": specs["hub_specs"]["ablations"]["ablateAdamW"],
        "ablateRank1": specs["hub_specs"]["ablations"]["ablateRank1"],
        "ablateNoRetrieval": specs["hub_specs"]["ablations"]["ablateNoRetrieval"],
        "ablateTiedVocab": specs["hub_specs"]["ablations"]["ablateTiedVocab"],
    }
    for sname, sentry in hub_by_name.items():
        row = dl01[sname]
        py_lex = _dl_lexicon_params(sentry)
        py_core, py_proj, py_nt, py_full = _dl_core_and_proj(sentry)
        py_tree_reads = py_nt - py_full
        py_tree_banks = min(sentry["banks"], py_tree_reads)
        chk(f"dl01.{sname}.lexicon_params", py_lex, row["lexicon_params"])
        chk(f"dl01.{sname}.core_params", py_core, row["core_params"])
        chk(f"dl01.{sname}.projection_base", py_proj, row["projection_base"])
        chk(f"dl01.{sname}.nt", py_nt, row["nt"])
        chk(f"dl01.{sname}.full_reads", py_full, row["full_reads"])
        chk(f"dl01.{sname}.tree_banks", py_tree_banks, row["tree_banks"])
        chk(f"dl01.{sname}.fixed_ops", sentry["fixed_ops"], row["fixed_ops"])

    # isoLedger & DL06 & DL08 exact conservation
    canon_row = dl01["v80ParetoHubCanonical"]
    ffn_row = dl01["ablateDenseFFN"]
    chk(
        "dl06.dense_ffn_param_delta",
        canon_row["core_params"] - ffn_row["core_params"],
        iso47["dense_ffn_param_delta_dl06"],
    )
    chk("iso47.canonical_lexicon_params", canon_row["lexicon_params"], iso47["canonical_lexicon_params"])
    chk("iso47.zero_byte_sum", canon_row["lexicon_params"], iso47["core_param_gain"] + iso47["lexicon_param_gain"])
    chk(
        "iso47.reinvested_core_params",
        canon_row["core_params"] + iso47["core_param_gain"],
        iso47["reinvested_core_params"],
    )
    chk(
        "iso47.reinvested_lexicon_params",
        canon_row["lexicon_params"] + iso47["lexicon_param_gain"],
        iso47["reinvested_lexicon_params"],
    )
    chk("iso47.reinvested_nt", canon_row["nt"], iso47["reinvested_nt"])
    chk("iso47.reinvested_ready", True, iso47["reinvested_ready"])
    chk("iso47.reinvested_tied", True, iso47["reinvested_tied"])
    chk(
        "iso47.reinvested_tails",
        [[26944, 2512], [40416, 2304], [67360, 1152], [80832, 864]],
        iso47["reinvested_tails"],
    )
    chk("dl08.invest_c_960_ready", True, iso47["invest_c_960_ready"])
    canon_entry = hub_by_name["v80ParetoHubCanonical"]
    chk(
        "dl08.invest_c_960_lexicon_params",
        canon_row["lexicon_params"] + (canon_entry["d"] + canon_entry["tails"][0][0]) * 960,
        iso47["invest_c_960_lexicon_params"],
    )

    # ConstraintProvenance lattice, tinySpec, EX12, & partialCancellation exact witnesses
    chk("ex47.core_theorems_verified", True, wit47["core_theorems_verified"])
    chk("ex47.all_59_theorems_verified", True, wit47["all_59_theorems_verified"])
    pl = wit47["provenance_strength_loss"]
    chk("ex47.prov.proved", 0, pl["proved"])
    chk("ex47.prov.measured_hw", 1, pl["measured_hw"])
    chk("ex47.prov.sampled_eval", 2, pl["sampled_eval"])
    chk("ex47.prov.analytical_estimate", 3, pl["analytical_estimate"])
    chk("ex47.prov.unavailable", 4, pl["unavailable"])
    ts = wit47["tiny_spec"]
    chk("ex47.tiny_spec", {"d": 1, "vocab": 2, "banks": 1, "draft": 0, "ops_length": 3, "ready": True}, ts)
    ex12 = wit47["ex12_complete_cancellation"]
    chk("ex12.a_ratio", (17, 16), (ex12["a_num"], ex12["a_den"]))
    chk(
        "ex12.cancel_witness",
        (1, 1, 1, 1, 0),
        (ex12["b_neg"], ex12["var_a"], ex12["var_b"], ex12["cov_neg"], ex12["joint_kl"]),
    )
    pc = wit47["partial_cancellation"]
    chk("pc.params", (17, 16, 1, 2), (pc["a_num"], pc["a_den"], pc["b_neg_num"], pc["b_neg_den"]))
    chk(
        "pc.moments",
        (1, 1, 4, 1, 2, 1, 4),
        (
            pc["var_a"],
            pc["var_b_num"],
            pc["var_b_den"],
            pc["cov_neg_num"],
            pc["cov_neg_den"],
            pc["var_joint_num"],
            pc["var_joint_den"],
        ),
    )

    # Bit-exact kernel<->Python parity on `derive_resource_ledger_v80` across all 7 real architectures
    # (both main-only `probePolicy` and draft-enabled `mtpProbePolicy`) + `T=324, M=2, resident, adamMaster, draft`
    from chord_v80.hub.derived_ledger import (
        DeploymentPolicyV80,
        HardwareProfileV80,
        PortV80,
        derive_resource_ledger_v80,
        dyadic_depth_v80,
        dyadic_slots_v80,
        is_policy_aligned_v80,
    )

    kref47 = dlex["derived_ledger_kernel_reference"]
    probe_hw47 = HardwareProfileV80(
        name="probeHardware",
        vram_bytes=24_000_000_000,
        hbm_bytes_per_sec=300_000_000_000,
        peak_flops_per_sec=121_000_000_000_000,
        compute_eff_pct=100,
        bw_eff_pct=100,
        sm_count=58,
        io_port=PortV80(1, 1, 1, 1, 1, 1, 1),
    )
    ledger_fields = tuple(sorted(kref47["canonical_t324_m2_resident_draft"].keys()))
    for aname, sentry in specs["hub_specs"]["canonical"].items():
        d_m = sentry["d"]
        for mode_k, en_draft in (("probe_main_seven_arch", False), ("probe_mtp_seven_arch", True)):
            pol_p = DeploymentPolicyV80(
                weight_bytes=2,
                state_bytes_per_elem=4,
                kv_bytes_per_elem=2,
                batch_size=1,
                seq_len=1,
                kv_dim_per_bank=2 * d_m,
                dyadic_node_groups=10,
                group_price=4 * d_m + 4,
                build_charge=24,
                offload_external_tables=True,
                adam_master=False,
                enable_draft=en_draft,
                mem_budget_bytes=24_000_000_000,
                latency_ceiling_ns=1_000_000_000,
                kl_ceiling=1.0,
            )
            chk(f"dl47.{mode_k}.{aname}.aligned", True, is_policy_aligned_v80(sentry, pol_p))
            py_ld = derive_resource_ledger_v80(sentry, pol_p, probe_hw47, spec_name=aname)
            lean_ld = kref47[mode_k][aname]
            for fk in ledger_fields:
                chk(f"dl47.{mode_k}.{aname}.{fk}", getattr(py_ld, fk), lean_ld[fk])

    pol_324 = DeploymentPolicyV80(
        weight_bytes=2,
        state_bytes_per_elem=2,
        kv_bytes_per_elem=2,
        batch_size=2,
        seq_len=324,
        kv_dim_per_bank=1024,
        dyadic_node_groups=10,
        group_price=24576,
        build_charge=24,
        offload_external_tables=False,
        adam_master=True,
        enable_draft=True,
        mem_budget_bytes=24_000_000_000,
        latency_ceiling_ns=1_000_000_000,
        kl_ceiling=1.0,
    )
    py_324 = derive_resource_ledger_v80(canon_entry, pol_324, probe_hw47, spec_name="C_t324_m2")
    lean_324 = kref47["canonical_t324_m2_resident_draft"]
    for fk in ledger_fields:
        chk(f"dl47.t324_m2.{fk}", getattr(py_324, fk), lean_324[fk])

    # --- 2I. Module #48 Dense Attention Anatomy & Positive Minimax Dyadic Bridge ---
    dab = specs["dense_attention_bridge_ledgers"]
    dab_acc = dab["accounting_seven_arch_table"]
    dab_ax = dab["family_axes_seven_arch_table"]
    dab_nb = dab["node_bytes_reference"]
    dab_bc = dab["bridge_exact_constants"]

    def _dab_node_bytes(d_val: int) -> int:
        return 4 * (d_val * d_val + 5 * d_val + 2)

    for aname, sentry in specs["hub_specs"]["canonical"].items():
        row = dab_acc[aname]
        chk(f"dab48.acc.{aname}.nt", sentry["nt"], row["nt"])
        chk(f"dab48.acc.{aname}.banks", sentry["banks"], row["banks"])
        chk(f"dab48.acc.{aname}.d", sentry["d"], row["d"])
        chk(f"dab48.acc.{aname}.node_bytes_d", _dab_node_bytes(sentry["d"]), row["node_bytes_d"])
        ax = dab_ax[aname]
        chk(f"dab48.axes.{aname}.rails", sentry["rails"], ax["rails"])
        chk(f"dab48.axes.{aname}.nt", sentry["nt"], ax["nt"])
        chk(f"dab48.axes.{aname}.banks", sentry["banks"], ax["banks"])
        chk(f"dab48.axes.{aname}.tables_count", len(sentry["tables"]), ax["tables_count"])
        chk(f"dab48.axes.{aname}.tied_flag", 1 if sentry["tied"] else 0, ax["tied_flag"])
        chk(f"dab48.axes.{aname}.head", sentry["head"], ax["head"])
        chk(f"dab48.axes.{aname}.tail_tiers", len(sentry["tails"]), ax["tail_tiers"])
        chk(f"dab48.axes.{aname}.draft", sentry["draft"], ax["draft"])

    for d_ref in (0, 1, 64, 128, 256):
        chk(f"dab48.node_bytes.d_{d_ref}", _dab_node_bytes(d_ref), dab_nb[f"d_{d_ref}"])

    chk("dab48.all_81_theorems_verified", True, dab_bc["all_81_theorems_verified"])
    chk("dab48.all_ready_verified", True, dab_bc["all_ready_verified"])
    chk("dab48.seven_hub_models_nonempty_verified", True, dab_bc["seven_hub_models_nonempty_verified"])
    chk("dab48.shared_schedules_verified", True, dab_bc["shared_schedules_verified"])
    chk("dab48.rank_floor", (3, 140), (dab_bc["rank_floor_num"], dab_bc["rank_floor_den"]))
    chk("dab48.gap_bound_denom", 8, dab_bc["gap_bound_denom"])
    chk("dab48.minimax_half_denom", 2, dab_bc["minimax_half_denom"])
    chk("dab48.fit_quad_denom", 16, dab_bc["fit_quad_denom"])
    chk("dab48.certify_kl_gap_scale", 2, dab_bc["certify_kl_gap_scale"])
    chk("dab48.certify_kl_quad_denom", 2, dab_bc["certify_kl_quad_denom"])
    chk("dab48.wake_top_k_cap", 8, dab_bc["wake_top_k_cap"])
    chk(
        "dab48.seven_architectures_set",
        sorted(specs["hub_specs"]["canonical"].keys()),
        sorted(dab_bc["seven_architectures"]),
    )

    # --- 2J. Module #49 Bridge Tail Tightening (Outlier Peeling & Hadamard Value Compression) ---
    btt = specs["bridge_tail_tightening_ledgers"]
    btt_tbl = btt["seven_arch_tail_bytes_table"]
    btt_ref = btt["tail_state_bytes_reference"]
    btt_tc = btt["tail_exact_constants"]

    def _btt_cross_slots(t_len: int, page_sz: int, level_l: int) -> int:
        q_pages = t_len // page_sz
        log2_q = 0 if q_pages <= 1 else q_pages.bit_length() - 1
        rem_depth = max(0, log2_q + 1 - level_l)
        return dyadic_slots_v80(rem_depth, q_pages // (1 << level_l))

    def _btt_tail_state_bytes(t_len: int, page_sz: int, level_l: int, reg_m: int, d_val: int, cross_b: int) -> int:
        return (
            _btt_cross_slots(t_len, page_sz, 0) * (4 * (5 * d_val + 2))
            + _btt_cross_slots(t_len, page_sz, level_l) * (d_val * d_val) * cross_b
            + 8 * reg_m * d_val
        )

    for aname, sentry in specs["hub_specs"]["canonical"].items():
        row = btt_tbl[aname]
        d_val, banks_val = sentry["d"], sentry["banks"]
        py_base = _btt_tail_state_bytes(4096, 16, 0, 0, d_val, 4)
        py_tight = _btt_tail_state_bytes(4096, 16, 2, 16, d_val, 2)
        chk(f"btt49.{aname}.banks", banks_val, row["banks"])
        chk(f"btt49.{aname}.d", d_val, row["d"])
        chk(f"btt49.{aname}.per_bank_base_fp32", py_base, row["per_bank_base_fp32_4096"])
        chk(
            f"btt49.{aname}.baseState_identity",
            dyadic_slots_v80(dyadic_depth_v80(4096), 4096 // 16) * _dab_node_bytes(d_val),
            row["per_bank_base_fp32_4096"],
        )
        chk(f"btt49.{aname}.per_bank_tight_fp16", py_tight, row["per_bank_tight_fp16_4096_l2_m16"])
        chk(f"btt49.{aname}.base_fp32_bytes", banks_val * py_base, row["base_fp32_bytes_4096"])
        chk(f"btt49.{aname}.tight_fp16_bytes", banks_val * py_tight, row["tight_fp16_bytes_4096_l2_m16"])

    for lv in (0, 1, 2):
        chk(f"btt49.cross_slots_l{lv}", _btt_cross_slots(4096, 16, lv), btt_ref[f"cross_slots_4096_p16_l{lv}"])
    for d_ref in (64, 128):
        chk(
            f"btt49.d{d_ref}_base",
            _btt_tail_state_bytes(4096, 16, 0, 0, d_ref, 4),
            btt_ref[f"d{d_ref}_base_fp32_4096"],
        )
        chk(
            f"btt49.d{d_ref}_tight",
            _btt_tail_state_bytes(4096, 16, 2, 16, d_ref, 2),
            btt_ref[f"d{d_ref}_tight_fp16_4096_l2_m16"],
        )
    chk("btt49.all_54_theorems_verified", True, btt_tc["all_54_theorems_verified"])
    chk(
        "btt49.spike128Full",
        (46375, 128, 4100, 65504),
        (btt_tc["spike_numerator"], btt_tc["spike_head_dim"], btt_tc["spike_bound"], btt_tc["fp16_max"]),
    )
    chk(
        "btt49.rare",
        (313, 1260, 630),
        (btt_tc["rare_excess_half_lb"], btt_tc["rare_width"], btt_tc["rare_weighted_ub_ppb"]),
    )
    chk("btt49.crossCounterexample", (1, 2), (btt_tc["cross_ce_raw_peak"], btt_tc["cross_ce_h4_peak"]))
    chk(
        "btt49.seven_architectures_set",
        sorted(specs["hub_specs"]["canonical"].keys()),
        sorted(btt_tc["seven_architectures"]),
    )

    # --- 2K. Module #50 Decode-Regime Optimization & Unified 7-Arch Bridge ---
    dro = specs["decode_regime_optimization_ledgers"]
    dro_tbl = dro["seven_arch_decode_table"]
    dro_q = dro["qwen25_7b_l4_ledgers"]
    dro_dc = dro["decode_exact_constants"]

    def _dro_node_record_bytes(d_val: int, rank: int, half_b: int) -> int:
        return (5 * d_val + 2) * 4 + rank * d_val * half_b + 8

    def _dro_smooth_slots(rank: int, v_dim: int) -> int:
        return 2 + rank + v_dim + rank * v_dim + 2 * rank

    for aname, sentry in specs["hub_specs"]["canonical"].items():
        row = dro_tbl[aname]
        chk(f"dro50.{aname}.d", sentry["d"], row["d"])
        chk(f"dro50.{aname}.draft", sentry["draft"], row["draft"])
        chk(f"dro50.{aname}.node_rec_r1_b1", _dro_node_record_bytes(sentry["d"], 1, 1), row["node_record_bytes_r1_b1"])
        _check(row["min_proj_saving_ns"] > 0, f"dro50.{aname}.min_proj_saving_ns must be > 0")
    chk(
        "dro50.seven_proj_minima",
        [328, 1092, 1147, 1310, 6007, 1638, 1638],
        [dro_tbl[a]["min_proj_saving_ns"] for a in dro_dc["seven_architectures"]],
    )
    py_rec_int4 = _dro_node_record_bytes(128, 2, 1)
    py_sm_slots = _dro_smooth_slots(4, 128)
    py_res_w = dro_q["params_7b"] * 2
    py_unused = (152064 - 1) * 3584 * 2
    py_act_w = py_res_w - py_unused
    py_dkv = 28 * 4 * 32768 * 2 * 128 * 2
    py_res_tree = 28 * 4 * _btt_cross_slots(32768, 16, 0) * py_rec_int4
    py_a272 = 28 * (4 * 272 * 2 * 128 * 2 + py_sm_slots * 4 + 2 * 64 * py_rec_int4)
    py_a276 = 28 * (4 * 276 * 2 * 128 * 2 + py_sm_slots * 4 + 2 * 64 * py_rec_int4)
    py_fhead = (152064 + 2) * 3584 * 2
    py_full_draft = 7 * ((py_act_w - py_fhead) // 28) + py_fhead
    chk("dro50.q7b.params", 7_615_616_512, dro_q["params_7b"])
    chk("dro50.q7b.resident_weight_bytes", py_res_w, dro_q["resident_weight_bytes"])
    chk("dro50.q7b.unused_embed_bytes", py_unused, dro_q["unused_embed_bytes"])
    chk("dro50.q7b.active_weight_bytes", py_act_w, dro_q["active_weight_bytes"])
    chk("dro50.q7b.dense_kv_32k_bytes", py_dkv, dro_q["dense_kv_32k_bytes"])
    chk("dro50.q7b.dense_active_total", py_act_w + py_dkv, dro_q["dense_active_total_bytes"])
    chk("dro50.q7b.dense_floor_ns", 53_400_979, dro_q["dense_floor_ns"])
    chk("dro50.q7b.node_rec_int4", py_rec_int4, dro_q["node_record_bytes_int4"])
    chk("dro50.q7b.node_rec_r4_b2", _dro_node_record_bytes(128, 4, 2), dro_q["node_record_bytes_r4_b2"])
    chk("dro50.q7b.resident_tree_int4", py_res_tree, dro_q["resident_tree_bytes_int4"])
    chk("dro50.q7b.smooth_slots_4_128", py_sm_slots, dro_q["smooth_slots_4_128"])
    chk("dro50.q7b.attn_272", py_a272, dro_q["consistent_attn_bytes_272"])
    chk("dro50.q7b.attn_272_ns", 86_070, dro_q["consistent_attn_floor_ns_272"])
    chk("dro50.q7b.attn_276", py_a276, dro_q["consistent_attn_bytes_276"])
    chk("dro50.q7b.attn_276_ns", 86_834, dro_q["consistent_attn_floor_ns_276"])
    chk("dro50.q7b.full_head_draft_bytes", py_full_draft, dro_q["full_head_draft_bytes"])
    chk("dro50.q7b.qwen_gqa_blocks", 64, dro_q["qwen_gqa_blocks"])
    chk("dro50.q7b.batch5_active_weight_bytes", py_act_w + 4 * 3584 * 2, dro_q["batch5_active_weight_bytes"])
    chk(
        "dro50.q7b.full_head_cycle_cap",
        4 * (py_full_draft + py_a276) + py_act_w + py_a276,
        dro_q["full_head_cycle_cap_bytes"],
    )
    chk(
        "dro50.q7b.quarter_cycle_cap",
        4 * (py_act_w // 4 + py_a276) + py_act_w + py_a276,
        dro_q["quarter_cycle_cap_bytes"],
    )
    chk("dro50.all_149_theorems_verified", True, dro_dc["all_149_theorems_verified"])
    chk("dro50.h128_orth_and_spike_verified", True, dro_dc["h128_orth_and_spike_verified"])
    chk("dro50.read_floors_verified", True, dro_dc["read_floors_verified"])
    chk("dro50.seven_decode_bridge_verified", True, dro_dc["seven_decode_bridge_verified"])
    chk("dro50.emission90", (40951, 10000), (dro_dc["emission90_num"], dro_dc["emission90_den"]))
    chk(
        "dro50.seven_architectures_set",
        sorted(specs["hub_specs"]["canonical"].keys()),
        sorted(dro_dc["seven_architectures"]),
    )

    # --- 2L. Module #51 Prompt-Compiled Active Sub-Networks & Zero-Backprop MTP ---
    psm = specs["prompt_subcircuit_mtp_ledgers"]
    psm_qc = psm["qwen_counts"]
    psm_ts = psm["six_tariff_thresholds_and_speeds"]
    psm_ec = psm["prompt_subcircuit_exact_constants"]

    def _psm_cap_extra(b_val: int, c_val: int, a_num: int, b_den: int) -> int:
        num = b_den * 40951 * b_val
        den = 10000 * a_num
        _check(den > 0 and num > den * c_val, f"psm51 capExtraOpt infeasible for ({b_val}, {c_val}, {a_num}, {b_den})")
        return (num - 1) // den - c_val

    chk("psm51.draft_seven", 1_470_578_688, psm_qc["draft_seven"])
    chk("psm51.draft_four_phys", 1_109_384_576, psm_qc["draft_four_phys"])
    chk("psm51.draft_four_hub", 1_030_513_024, psm_qc["draft_four_hub"])
    chk("psm51.seven_verify_backbone", 13_051_243_520, psm_qc["seven_verify_backbone"])
    chk("psm51.seven_verify_input", 35_840, psm_qc["seven_verify_input"])
    chk("psm51.seven_verify_output", 1_089_994_752, psm_qc["seven_verify_output"])
    chk("psm51.four_phys_verify_backbone", 7_140_104_192, psm_qc["four_phys_verify_backbone"])
    chk("psm51.four_phys_verify_input", 25_600, psm_qc["four_phys_verify_input"])
    chk("psm51.four_phys_verify_output", 1_271_398_400, psm_qc["four_phys_verify_output"])
    expected_tariffs = {
        "seven_dense": (16_020_350_976, 17_491_417_088, 3_638_999),
        "seven_split": (14_160_759_200, 15_631_825_312, 3_586_543),
        "four_phys_dense": (9_589_091_328, 10_906_376_576, 3_431_568),
        "four_phys_split": (8_528_566_400, 9_845_851_648, 3_363_793),
        "four_hub_dense": (11_019_547_648, 12_252_063_104, 3_528_530),
        "four_hub_split": (8_368_230_528, 9_600_745_984, 3_380_354),
    }
    for tname, (eb, ec_p, espd) in expected_tariffs.items():
        row = psm_ts[tname]
        chk(f"psm51.{tname}.baseline_bytes", eb, row["baseline_bytes"])
        chk(f"psm51.{tname}.primary_cycle_bytes", ec_p, row["primary_cycle_bytes"])
        chk(f"psm51.{tname}.aux_cap_3p4x", _psm_cap_extra(eb, ec_p, 34, 10), row["aux_cap_3p4x"])
        chk(f"psm51.{tname}.aux_cap_2p7x", _psm_cap_extra(eb, ec_p, 27, 10), row["aux_cap_2p7x"])
        chk(f"psm51.{tname}.aux_cap_1p0x", _psm_cap_extra(eb, ec_p, 1, 1), row["aux_cap_1p0x"])
        py_spd = (40951 * eb * 100) // (ec_p + 512 * 1024 * 1024)
        chk(f"psm51.{tname}.speed_512mib_scaled_1e6", espd, row["speed_512mib_scaled_1e6"])
        chk(f"psm51.{tname}.speed_512mib_formula", py_spd, row["speed_512mib_scaled_1e6"])
    chk("psm51.matched_p25_bytes", py_full_draft, psm_ec["matched_p25_bytes"])
    chk("psm51.matched_p4phys_bytes", 2_163_921_024, psm_ec["matched_p4phys_bytes"])
    for bk in (
        "all_95_theorems_verified",
        "feasible_decode_witness_verified",
        "matched_crossovers_verified",
        "qwen_counts_verified",
        "qwen_speed_budgets_verified",
        "qwen_thresholds_verified",
        "qwen_valid_traces_verified",
        "seven_prompt_subcircuit_bridge_verified",
    ):
        chk(f"psm51.{bk}", True, psm_ec[bk])

    # --- 2M. Module #52 Native MTP Kernel & Numerical Batch Invariance ---
    nmk = specs["native_mtp_kernel_ledgers"]
    nmk_bw = nmk["boundary_witnesses"]
    nmk_tf = nmk["native_mtp_tariffs"]
    nmk_ec = nmk["native_mtp_exact_constants"]

    chk("nmk52.leaves_259", (259 - 4) // 16, nmk_bw["leaves_259"])
    chk("nmk52.leaves_260", (260 - 4) // 16, nmk_bw["leaves_260"])
    chk("nmk52.clear_bytes_15_to_16", 4_535_216, nmk_bw["clear_bytes_15_to_16"])
    chk("nmk52.remote_n_83", (83 - 4 - 64) // 16, nmk_bw["remote_n_83"])
    chk("nmk52.remote_n_84", (84 - 4 - 64) // 16, nmk_bw["remote_n_84"])
    chk("nmk52.bf16_left_units", 256, nmk_bw["bf16_left_units"])
    chk("nmk52.bf16_split_units", 258, nmk_bw["bf16_split_units"])

    def _nmk_tariffs(d_val: int) -> tuple[int, int, int]:
        u = d_val * d_val * 2
        j = 4 * d_val * (d_val // 2) * 2
        w = 4096 * d_val * 2
        return (4 * u + j + 12 * w, u + j + 3 * w, u + j + w)

    t7_naive, t7_shared, t7_native = _nmk_tariffs(3584)
    t4_naive, t4_shared, t4_native = _nmk_tariffs(2560)
    chk("nmk52.qwen25_7b_naive_bytes", t7_naive, nmk_tf["qwen25_7b_naive_bytes"])
    chk("nmk52.qwen25_7b_shared_bytes", t7_shared, nmk_tf["qwen25_7b_shared_bytes"])
    chk("nmk52.qwen25_7b_native_bytes", t7_native, nmk_tf["qwen25_7b_native_bytes"])
    chk("nmk52.qwen25_7b_native_exact", 106_430_464, nmk_tf["qwen25_7b_native_bytes"])
    chk("nmk52.qwen25_7b_savings_bytes", 400_031_744, t7_naive - t7_native)
    chk("nmk52.qwen35_4b_naive_bytes", t4_naive, nmk_tf["qwen35_4b_naive_bytes"])
    chk("nmk52.qwen35_4b_shared_bytes", t4_shared, nmk_tf["qwen35_4b_shared_bytes"])
    chk("nmk52.qwen35_4b_native_bytes", t4_native, nmk_tf["qwen35_4b_native_bytes"])
    chk("nmk52.qwen35_4b_native_exact", 60_293_120, nmk_tf["qwen35_4b_native_bytes"])
    chk("nmk52.qwen35_4b_savings_bytes", 270_008_320, t4_naive - t4_native)
    chk("nmk52.qwen35_4b_gdn_state_read_bytes", 51_904_512, nmk_tf["qwen35_4b_gdn_state_read_bytes"])
    chk("nmk52.qwen35_4b_gdn_state_write_bytes", 259_522_560, nmk_tf["qwen35_4b_gdn_state_write_bytes"])
    for bk in (
        "all_75_theorems_verified",
        "batch_drift_spec_bound_verified",
        "batch_invariant_spec_exact_verified",
        "boundary_witnesses_verified",
        "physical_tariffs_verified",
        "seven_native_verified",
    ):
        chk(f"nmk52.{bk}", True, nmk_ec[bk])

    # --- 2N. Module #61 Attention Accuracy, Work Ledger & Rule 6 Optimal Per-Head Budgeting ---
    aasl = specs["attention_accuracy_scaling_law_ledgers"]
    aasl_rows = aasl["adaptive_work_ledger"]
    expected_m61_rows = (
        (2048, 515, 6, 331, 7, 364),
        (8192, 575, 8, 349, 9, 382),
        (32768, 635, 10, 367, 11, 400),
        (131072, 695, 12, 385, 13, 418),
        (1048576, 785, 15, 412, 16, 445),
    )
    chk("m61.adaptive_work_ledger.len", len(expected_m61_rows), len(aasl_rows))
    for idx, (exp_t, exp_g, exp_sc1, exp_ru1, exp_sc3, exp_ru3) in enumerate(expected_m61_rows):
        row = aasl_rows[idx]
        chk(f"m61.ledger[{idx}].context_len", exp_t, row["context_len"])
        chk(f"m61.ledger[{idx}].g_units", exp_g, row["g_units"])
        chk(f"m61.ledger[{idx}].split_cap_b1", exp_sc1, row["split_cap_b1"])
        chk(f"m61.ledger[{idx}].row_units_b1", exp_ru1, row["row_units_b1"])
        chk(f"m61.ledger[{idx}].split_cap_b3", exp_sc3, row["split_cap_b3"])
        chk(f"m61.ledger[{idx}].row_units_b3", exp_ru3, row["row_units_b3"])
    wt = aasl["work_targets"]
    chk("m61.targets.t_128_1_1", 128, wt["t_128_1_1"])
    chk("m61.targets.t_128_2_2", 512, wt["t_128_2_2"])
    chk("m61.targets.t_128_3_3", 1152, wt["t_128_3_3"])
    chk("m61.targets.t_28_28", 784, wt["t_28_28"])
    chk("m61.targets.t_10_16", 160, wt["t_10_16"])

    r6 = aasl["rule6_optimal_head_budget_spec"]
    chk(
        "m61.rule6.allocation_law",
        "B_i = (B_total / sum_j (J_j * C_j)^(1/(p+1))) * (J_i * C_i)^(1/(p+1))",
        r6["allocation_law"],
    )
    chk("m61.rule6.budget_policy_certified", "lean_m61_sensitivity_optimal", r6["budget_policy_certified"])
    chk("m61.rule6.budget_policy_fallback", "uniform_uncalibrated_fallback", r6["budget_policy_fallback"])
    chk("m61.rule6.p_num", 2, r6["canonical_exponent_p_num"])
    chk("m61.rule6.p_den", 1, r6["canonical_exponent_p_den"])
    chk("m61.rule6.min_open_floor", 1, r6["min_open_floor"])
    chk("m61.rule6.max_open_cap", 16, r6["max_open_cap"])
    chk("m61.rule6.total_budget", 16, r6["canonical_reference_total_budget"])
    chk("m61.rule6.witness_sensitivities", [1, 1, 8, 64], r6["canonical_witness_sensitivities"])
    chk("m61.rule6.witness_optimal_budgets", [2, 2, 4, 8], r6["canonical_witness_optimal_budgets"])
    chk("m61.rule6.witness_uniform_budgets", [4, 4, 4, 4], r6["canonical_witness_uniform_budgets"])
    chk("m61.rule6.opt_cost_num", 2, r6["canonical_witness_opt_cost_num"])
    chk("m61.rule6.opt_cost_den", 1, r6["canonical_witness_opt_cost_den"])
    chk("m61.rule6.uniform_cost_num", 37, r6["canonical_witness_uniform_cost_num"])
    chk("m61.rule6.uniform_cost_den", 8, r6["canonical_witness_uniform_cost_den"])
    # Exact cross-multiplied strict optimality check: E(a_opt) < E(b_uniform)
    _check(
        r6["canonical_witness_opt_cost_num"] * r6["canonical_witness_uniform_cost_den"]
        < r6["canonical_witness_uniform_cost_num"] * r6["canonical_witness_opt_cost_den"],
        "Rule 6 witness failed strict optimality E(a_opt) < E(b_uniform)",
    )
    for bk in (
        "all_m61_core_theorems_verified", "fleet_53_to_62_master_theorems_verified",
        "fleet_53_to_63_master_theorems_verified", "fleet_53_to_64_master_theorems_verified",
        "strict_optimality_verified",
    ):
        chk(f"m61.rule6.{bk}", True, r6[bk])
    decl_set_g2 = frozenset(specs["declared_theorems"])
    for tk, exp_name in (
        ("optimal_head_budget_theorem", "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget"),
        ("stochastic_allocation_theorem", "Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic"),
        ("power_budget_iff_theorem", "Chord.V80.AttentionAccuracyAndScalingLaw.powerBudgetIff"),
    ):
        chk(f"m61.rule6.{tk}", exp_name, r6[tk])
        _check(r6[tk] in decl_set_g2, f"Rule 6 theorem missing from declared_theorems: {r6[tk]}")

    # --- 2M. Module #63 Wide-Cell Minimax Breakdown, K1 Capacity & Variance/Tilt Certs ---
    m63 = aasl["wide_cell_variance_cert_m63_spec"]
    chk("m63.all_core_verified", True, m63["all_m63_core_theorems_verified"])
    chk("m63.w700_drift_lb_num", 307, m63["wide_cell_w700_drift_lb_num"])
    chk("m63.w700_drift_lb_den", 100, m63["wide_cell_w700_drift_lb_den"])
    chk("m63.default_beam_floor", 4, m63["default_beam_floor"])
    chk("m63.tilt_min_weight_num", 1, m63["tilt_min_weight_num"])
    chk("m63.tilt_min_weight_den", 2, m63["tilt_min_weight_den"])
    chk("m63.wide_cell_constant_slack_cap", 0, m63["wide_cell_constant_slack_cap"])
    chk("m63.quota_1_4_lvl0", 1, m63["quota_1_4_lvl0"])
    chk("m63.quota_32_2_lvl4", 3, m63["quota_32_2_lvl4"])
    chk("m63.quota_32_2_lvl5", 2, m63["quota_32_2_lvl5"])
    chk("m63.guard_32_2_4_lvl5", 4, m63["guard_32_2_4_lvl5"])
    chk("m63.guard_32_2_4_lvl0", 32, m63["guard_32_2_4_lvl0"])
    k1_rows = m63["k1_capacity_ledger_b4"]
    chk("m63.k1_rows.len", 5, len(k1_rows))
    for idx, lvls in enumerate((13, 14, 15, 16, 17)):
        row = k1_rows[idx]
        chk(f"m63.k1[{idx}].lvl_top", lvls, row["lvl_top"])
        chk(f"m63.k1[{idx}].closed_max", 5 * lvls - 9, row["k1_closed_max_b4_b1"])
        chk(f"m63.k1[{idx}].cand_max", 71, row["k1_cand_max_b4_b64"])
    for tk, exp_name in (
        ("master_theorem", "Chord.V80.WideCellVarianceCert.sevenWideCellVarianceBridge"),
        ("zero_slack_theorem", "Chord.V80.WideCellVarianceCert.massScoreZeroSlack"),
        ("policy_coupling_theorem", "Chord.V80.WideCellVarianceCert.policyCertCoupling"),
    ):
        chk(f"m63.{tk}", exp_name, m63[tk])
        _check(m63[tk] in decl_set_g2, f"Module #63 theorem missing from declared_theorems: {m63[tk]}")

    # --- 2N. Module #64 RoPE Band-Spinning Envelope, Slow-Band Protection & Sharp Tilt Certs ---
    m64 = aasl["rope_envelope_tilt_m64_spec"]
    chk("m64.all_core_verified", True, m64["all_m64_core_theorems_verified"])
    chk("m64.tilt_floor_num", 1, m64["tilt_floor_num"])
    chk("m64.tilt_floor_den", 64, m64["tilt_floor_den"])
    chk("m64.tilt_unit_slope_max_num", 63, m64["tilt_unit_slope_max_num"])
    chk("m64.tilt_gain_ratio_vs_m63_num", 63, m64["tilt_gain_ratio_vs_m63_num"])
    chk("m64.tilt_gain_ratio_vs_m63_den", 32, m64["tilt_gain_ratio_vs_m63_den"])
    chk("m64.slow_band_protected_slots", 1, m64["slow_band_protected_slots"])
    chk("m64.wide_cell_constant_slack_cap", 0, m64["wide_cell_constant_slack_cap"])
    _check(
        m64["tilt_unit_slope_max_num"] == m64["tilt_floor_den"] - m64["tilt_floor_num"],
        "Module #64 tilt_unit_slope_max_num != tilt_floor_den - tilt_floor_num",
    )
    _check(
        2 * m64["tilt_gain_ratio_vs_m63_den"] == m64["tilt_floor_den"],
        "Module #64 gain denominator != tilt_floor_den / 2",
    )
    m64_expected_thms = {
        "master_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.sevenRoPEEnvelopeAndTiltBridge",
        "policy_coupling_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.policyCertCoupling64",
        "protected_slot_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.protected64",
        "spread_tightening_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.spread64",
        "hybrid_envelope_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.hybrid64",
        "leaf_spin_cutoff_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.leafSpinCutoffWitness",
        "one_million_unspun_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.oneMillionUnspunCutoffWitness",
        "uniform_zero_to_1m_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.uniformZeroTo1MTiltSafety",
        "spectrum_universal_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.spectrumSlowBandUniversal",
        "multi_regime_spectrum_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.multiRegimeSpectrumWitnesses",
    }
    _m64_keys = frozenset(m64_expected_thms) | {
        "all_m64_core_theorems_verified", "tilt_floor_num", "tilt_floor_den", "tilt_unit_slope_max_num",
        "tilt_gain_ratio_vs_m63_num", "tilt_gain_ratio_vs_m63_den", "slow_band_protected_slots",
        "wide_cell_constant_slack_cap",
    }
    _check(frozenset(m64.keys()) == _m64_keys, f"Module #64 key mismatch: {sorted(m64.keys())}")
    for tk, exp_name in m64_expected_thms.items():
        chk(f"m64.{tk}", exp_name, m64[tk])
        _check(m64[tk] in decl_set_g2, f"Module #64 theorem missing from declared_theorems: {m64[tk]}")
    for _full in M64_REQUIRED_THEOREMS:
        _check(_full in decl_set_g2, f"Module #64 required theorem missing from declared_theorems: {_full}")

    return {
        "passed": True,
        "exact_field_assertions": checks,
        "modules_audited": [
            "streaming_ooc_transpiler_v80",
            "oneshot_kld_tuner_v73",
            "sub5pct_compression_v73",
            "subquadratic_grouped_paged_v73",
            "unified_skill_porting_v73",
            "nemochonk_nano_transpiler_v73",
            "deepseek_v41_transpiler_v73",
            "qwen38_flash_next_transpiler_v73",
            "minimax_vocab_coverage_v80",
            "adaptive_dyadic_retrieval_v80",
        ],
    }


# ============================================================================
# GATE 3: Differential Lean Kernel Oracle Fuzzing (ALL 4 Ops >= 500 Cases, B08/B09)
# ============================================================================


def _build_ooc_fuzz_cases(rng: random.Random, n_cases: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        {"tiles": [[1, 10, 10], [1, 1, 1]], "reads": {"w": 10, "extra": 1, "cache": 4}},
        {"tiles": [[1, 10, 1], [1, 1, 1], [10, 1, 1]], "spill": {"w": 100, "k": 3, "l": 10, "s": 14}},
        {"tiles": [[1, 1, 10], [1, 1, 1], [1, 10, 1]], "spill": {"w": 100, "k": 3, "l": 10, "s": 16}},
        {
            "tiles": [],
            "arena": {"slots": 2, "i": 4096, "o": 4096, "live": 16384, "work": 8192, "overhead": 1024},
            "page_slot": {"mixer": 5000, "expert": 0, "neuron": 4096, "vocab": 1000},
            "record": {"params": 14_770_033_664, "p": 125_865_984, "d": 5120, "rails": 1},
        },
        {
            "tiles": [[7, 3, 5]],
            "record": {"params": 95_192_439_007, "p": 123_412_480, "d": 3072, "rails": 3},
        },
    ]
    while len(cases) < n_cases:
        n_tiles = rng.randint(1, 12)
        tiles = [[rng.randint(0, 50), rng.randint(0, 50), rng.randint(0, 50)] for _ in range(n_tiles)]
        case: dict[str, Any] = {"tiles": tiles}
        if len(cases) % 5 == 0:
            w = rng.randint(0, 10_000)
            case["reads"] = {"w": w, "extra": rng.randint(0, 4), "cache": rng.randint(0, w + 500)}
        if len(cases) % 7 == 0:
            case["arena"] = {
                "slots": rng.randint(1, 4),
                "i": rng.randint(0, 10_000),
                "o": rng.randint(0, 10_000),
                "live": rng.randint(0, 10_000),
                "work": rng.randint(0, 10_000),
                "overhead": rng.randint(0, 10_000),
            }
        if len(cases) % 11 == 0:
            case["page_slot"] = {
                "mixer": rng.randint(0, 50_000),
                "expert": rng.randint(0, 50_000),
                "neuron": rng.randint(0, 50_000),
                "vocab": rng.randint(0, 50_000),
            }
        if len(cases) % 13 == 0:
            case["spill"] = {
                "w": rng.randint(1, 10_000),
                "k": rng.randint(0, 6),
                "l": rng.randint(0, 100),
                "s": rng.randint(0, 100),
            }
        if len(cases) % 17 == 0:
            case["record"] = {
                "params": rng.randint(1_000_000, 200_000_000_000),
                "p": rng.choice([65_536, 1_048_576, 125_865_984, 302_043_136]),
                "d": rng.choice([1024, 2560, 3072, 5120, 8192]),
                "rails": rng.choice([1, 3, 4]),
            }
        cases.append(case)
    return cases[:n_cases]


def _build_minimax_dp_fuzz_cases(rng: random.Random, n_cases: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        {"cap_bins": 5, "costs": [[1, 3], [2, 4]], "losses": [[10, 2], [9, 1]], "valid": [[True, True], [True, True]]},
        {"cap_bins": 2, "costs": [[2, 3], [2, 4]], "losses": [[10, 2], [9, 1]], "valid": [[True, True], [True, True]]},
        {
            "cap_bins": 6,
            "costs": [[1, 4], [2, 5]],
            "losses": [[-50, -100], [-30, -80]],
            "valid": [[True, True], [True, True]],
        },
        {
            "cap_bins": 4,
            "costs": [[1, 2], [1, 3]],
            "losses": [[5, -20], [3, -10]],
            "valid": [[True, False], [True, True]],
            "price_row": {"head": 1024, "tail": 4096, "width": 512, "rank": 64, "extra": 4096},
        },
        {
            "cap_bins": 10,
            "costs": [[0, 3, 6], [0, 2, 5], [1, 4, 7]],
            "losses": [[100, 20, -5], [80, 10, -10], [50, 5, -2]],
            "valid": [[True, True, True], [True, True, True], [True, True, True]],
            "price_row": {"head": 0, "tail": 2048, "width": 256, "rank": 32, "extra": 0},
        },
    ]
    while len(cases) < n_cases:
        n_clusters = rng.randint(2, 8)
        n_opts = rng.randint(2, 5)
        costs: list[list[int]] = []
        losses: list[list[int]] = []
        valid: list[list[bool]] = []
        min_sum = 0
        max_sum = 0
        for _ in range(n_clusters):
            c_row = [rng.randint(0, 12) for _ in range(n_opts)]
            l_row = [rng.randint(-500, 1000) for _ in range(n_opts)]
            v_row = [rng.random() > 0.15 for _ in range(n_opts)]
            if not any(v_row) and rng.random() > 0.1:
                v_row[0] = True
            costs.append(c_row)
            losses.append(l_row)
            valid.append(v_row)
            min_sum += min(c_row)
            max_sum += max(c_row)
        cap_bins = (
            max(0, min_sum - rng.randint(1, 3))
            if rng.random() < 0.18
            else rng.randint(min_sum, max(min_sum, max_sum + 2))
        )
        case: dict[str, Any] = {"cap_bins": cap_bins, "costs": costs, "losses": losses, "valid": valid}
        if len(cases) % 4 == 0:
            head = rng.randint(0, 4096)
            tail = rng.randint(1, 8192)
            width = rng.choice([64, 128, 256, 512, 1024])
            rank = rng.randint(1, min(width, tail))
            extra = tail if rng.random() < 0.5 else 0
            case["price_row"] = {"head": head, "tail": tail, "width": width, "rank": rank, "extra": extra}
        cases.append(case)
    return cases[:n_cases]


def _build_adaptive_layout_fuzz_cases(rng: random.Random, n_cases: int) -> list[dict[str, Any]]:
    # Note: AdaptiveDyadicConfigV80 defaults to max_levels=16 (up to T ~ 2M tokens).
    cases: list[dict[str, Any]] = [
        {"seqlen": 16, "page_size": 16, "window_size": 256, "sink_tokens": 4, "extra_page_budget": 16, "beam_width": 2},
        {"seqlen": 256, "page_size": 16, "window_size": 256, "sink_tokens": 4, "extra_page_budget": 0, "beam_width": 2},
        {"seqlen": 276, "page_size": 16, "window_size": 256, "sink_tokens": 4, "extra_page_budget": 8, "beam_width": 2},
        {"seqlen": 512, "page_size": 16, "window_size": 256, "sink_tokens": 4, "extra_page_budget": 8, "beam_width": 2},
        {
            "seqlen": 4096,
            "page_size": 16,
            "window_size": 256,
            "sink_tokens": 4,
            "extra_page_budget": 16,
            "beam_width": 2,
        },
        {
            "seqlen": 65536,
            "page_size": 16,
            "window_size": 256,
            "sink_tokens": 4,
            "extra_page_budget": 32,
            "beam_width": 4,
        },
        {
            "seqlen": 131072,
            "page_size": 16,
            "window_size": 256,
            "sink_tokens": 4,
            "extra_page_budget": 64,
            "beam_width": 2,
        },
    ]
    while len(cases) < n_cases:
        if rng.random() < 0.6:
            page_size, window_size, sink_tokens = 16, 256, 4
        else:
            page_size = rng.choice([4, 8, 16, 32, 64])
            window_size = rng.choice([1, 16, 64, 128, 256])
            sink_tokens = rng.choice([0, 2, 4, 8])
        seqlen = rng.choice(
            [
                rng.randint(1, 512),
                rng.randint(513, 8192),
                rng.randint(8193, 65536),
                rng.randint(65537, 262144),
            ]
        )
        budget = rng.choice([0, 1, 2, 4, 8, 12, 16, 24, 32, 64, 128])
        beam = rng.choice([1, 2, 3, 4, 8])
        cases.append(
            {
                "seqlen": seqlen,
                "page_size": page_size,
                "window_size": window_size,
                "sink_tokens": sink_tokens,
                "extra_page_budget": budget,
                "beam_width": beam,
            }
        )
    return cases[:n_cases]


def _hub_spec_to_oracle_case(entry: Mapping[str, Any], *, ablation: str | None = None) -> dict[str, Any]:
    case = {
        "rails": entry["rails"],
        "d": entry["d"],
        "vocab": entry["vocab"],
        "banks": entry["banks"],
        "ops": entry["ops"],
        "tables": entry["tables"],
        "tied": entry["tied"],
        "head": entry["head"],
        "tails": entry["tails"],
        "draft": entry["draft"],
        "chunk": entry["chunk"],
        "o6": entry["o6"],
    }
    if ablation is not None:
        case["ablation"] = ablation
    return case


def _build_hub_fuzz_cases(
    specs: Mapping[str, Any],
    rng: random.Random,
    n_random_cases: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, Mapping[str, Any] | None]]]:
    """Build 21 canonical/ablation/invalid cases PLUS `n_random_cases` randomized valid & invalid HubSpecs (B08)."""
    hub_cases: list[dict[str, Any]] = []
    labels: list[tuple[str, Mapping[str, Any] | None]] = []

    for name, entry in sorted(specs["hub_specs"]["canonical"].items()):
        hub_cases.append(_hub_spec_to_oracle_case(entry))
        labels.append((f"canonical.{name}", entry))

    for name, entry in sorted(specs["hub_specs"]["ablations"].items()):
        hub_cases.append(_hub_spec_to_oracle_case(entry))
        labels.append((f"ablation.{name}", entry))

    canon_base = specs["hub_specs"]["canonical"]["v80ParetoHubCanonical"]
    for abl_name in (
        "ablateNoRetrieval",
        "ablateDenseAttn",
        "ablateRank1",
        "ablateTiedVocab",
        "ablateDenseFFN",
        "ablateAdamW",
    ):
        hub_cases.append(_hub_spec_to_oracle_case(canon_base, ablation=abl_name))
        labels.append((f"ablation_ctor.{abl_name}", specs["hub_specs"]["ablations"][abl_name]))

    # Two explicit invalid HubSpecs
    bad_zero_rails = _hub_spec_to_oracle_case(canon_base)
    bad_zero_rails["rails"] = 0
    hub_cases.append(bad_zero_rails)
    labels.append(("invalid.zero_rails", None))

    bad_vocab_sum = _hub_spec_to_oracle_case(canon_base)
    bad_vocab_sum["head"] = bad_vocab_sum["head"] + 1
    hub_cases.append(bad_vocab_sum)
    labels.append(("invalid.vocab_mismatch", None))

    # Randomized valid & structurally invalid HubSpecs (with & without ablations)
    paths = ("full", "dsa", "ced", "qsa", "dyadic")
    ablations = (None, "none", "no_retrieval", "dense_attn", "rank1", "tied_vocab", "dense_ffn", "adamw")
    for idx in range(n_random_cases):
        make_invalid = rng.random() < 0.35
        rails = rng.randint(1, 6)
        d = rng.choice([64, 128, 256, 512, 1024])
        n_tails = rng.randint(0, 4)
        tails: list[list[int]] = []
        cur_r = d
        for _ in range(n_tails):
            r = rng.randint(1, max(1, cur_r))
            t_cnt = rng.randint(16, 2048)
            tails.append([t_cnt, r])
            cur_r = r
        head = rng.randint(32, 4096)
        vocab = head + sum(p[0] for p in tails)
        chunk = rng.randint(1, max(1, vocab - 1))

        n_ops = rng.randint(1, 10)
        ops: list[dict[str, Any]] = []
        nt = 0
        nr = 0
        for _ in range(n_ops):
            kind = rng.choice(("delta", "readKV", "feature"))
            if kind == "delta":
                nr += 1
                ops.append(
                    {
                        "kind": "delta",
                        "p": rng.randint(1, 4),
                        "heads": rng.randint(1, 16),
                        "dk": rng.choice([16, 32, 64]),
                        "dv": rng.choice([16, 32, 64]),
                    }
                )
            elif kind == "readKV":
                nt += 1
                ops.append({"kind": "readKV", "path": rng.choice(paths)})
            else:
                experts = rng.choice([1, 4, 8, 16])
                live = 1 if experts == 1 else rng.randint(1, experts)
                ops.append(
                    {
                        "kind": "feature",
                        "experts": experts,
                        "live": live,
                        "shared": rng.randint(0, 2),
                        "latent": rng.choice([32, 64, d]),
                        "width": rng.choice([64, 128, 256]),
                        "square": rng.choice([True, False]),
                    }
                )
        if nr + nt == 0:
            nt = 1
            ops.append({"kind": "readKV", "path": "dyadic"})
        banks = 0 if nt == 0 else rng.randint(1, nt)
        tables: list[dict[str, int]] = []
        for _ in range(rng.randint(0, 2)):
            rows = rng.randint(10, 10000)
            tables.append(
                {
                    "layer": rng.randint(0, nr + nt - 1),
                    "rows": rows,
                    "width": rng.choice([16, 32, 64]),
                    "shards": rng.randint(1, 8),
                    "hot": rng.randint(0, rows),
                }
            )

        spec: dict[str, Any] = {
            "rails": rails,
            "d": d,
            "vocab": vocab,
            "banks": banks,
            "ops": ops,
            "tables": tables,
            "tied": rng.choice([True, False]),
            "head": head,
            "tails": tails,
            "draft": rng.randint(0, 3),
            "chunk": chunk,
            "o6": rng.choice([True, False]),
        }
        if make_invalid:
            bug = rng.choice(
                (
                    "rails",
                    "d",
                    "banks_high",
                    "banks_zero",
                    "chunk_zero",
                    "chunk_ge",
                    "vocab",
                    "ranks",
                    "op_bad",
                    "table_hot",
                    "table_layer",
                )
            )
            if bug == "rails":
                spec["rails"] = 0
            elif bug == "d":
                spec["d"] = 0
            elif bug == "banks_high":
                spec["banks"] = nt + 1
            elif bug == "banks_zero" and nt > 0:
                spec["banks"] = 0
            elif bug == "chunk_zero":
                spec["chunk"] = 0
            elif bug == "chunk_ge":
                spec["chunk"] = vocab
            elif bug == "vocab":
                spec["head"] = head + 1
            elif bug == "ranks":
                spec["tails"] = [[64, d + 1]] if not tails else [[tails[0][0], d + 1]] + tails[1:]
                spec["vocab"] = spec["head"] + sum(p[0] for p in spec["tails"])
                spec["chunk"] = min(spec["chunk"], max(1, spec["vocab"] - 1))
            elif bug == "op_bad":
                spec["ops"].append(
                    {
                        "kind": "feature",
                        "experts": 4,
                        "live": 5,
                        "shared": 0,
                        "latent": 64,
                        "width": 64,
                        "square": False,
                    }
                )
            elif bug == "table_hot":
                spec["tables"].append({"layer": 0, "rows": 100, "width": 32, "shards": 1, "hot": 101})
            elif bug == "table_layer":
                spec["tables"].append({"layer": nr + nt + 1, "rows": 100, "width": 32, "shards": 1, "hot": 10})

        abl = rng.choice(ablations)
        if abl is not None:
            spec["ablation"] = abl
        hub_cases.append(spec)
        labels.append((f"rand[{idx}]", None))

    return hub_cases, labels


def run_gate3_differential_oracle_fuzz(
    specs: Mapping[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    fuzz_cases: int = 500,
    seed: int = 20260801,
    require_lean: bool = True,
) -> dict[str, Any]:
    lake = lb.find_lake_executable()
    if lake is None:
        if require_lean:
            raise RuntimeError("Gate 3 FAILED: `--require-lean` requested but Lean `lake` not found")
        return {"passed": True, "skipped_no_lean": True, "cases_verified": {}}

    import torch
    from benchmarks.v7_0_transport import adaptive_dyadic_retrieval_v80 as adr
    from benchmarks.v7_0_transport import minimax_vocab_coverage_v80 as mvc
    from benchmarks.v7_0_transport import streaming_ooc_transpiler_v80 as ooc

    rng = random.Random(seed)
    ooc_cases = _build_ooc_fuzz_cases(rng, fuzz_cases)
    dp_cases = _build_minimax_dp_fuzz_cases(rng, fuzz_cases)
    adr_cases = _build_adaptive_layout_fuzz_cases(rng, fuzz_cases)
    hub_cases, hub_meta = _build_hub_fuzz_cases(specs, rng, fuzz_cases)

    t0 = time.perf_counter()
    responses = lb.call_lean_oracle_multi(
        [
            {"op": "ooc_pipeline_batch", "cases": ooc_cases},
            {"op": "minimax_dp_batch", "cases": dp_cases},
            {"op": "adaptive_layout_batch", "cases": adr_cases},
            {"op": "hub_spec_batch", "cases": hub_cases},
        ],
        repo_root=repo_root,
        timeout_s=240.0,
        prefer_built_bin=True,
    )
    oracle_s = time.perf_counter() - t0

    # --- Verify Op 1: ooc_pipeline_batch (ALL returned fields + exact integrality!) ---
    ooc_results = responses[0]["results"]
    for idx, (case, lres) in enumerate(zip(ooc_cases, ooc_results, strict=True)):
        tiles3 = [(t[0], t[1], t[2]) for t in case["tiles"]]
        tiles5 = [(0.0, float(t[0]), float(t[1]), float(t[2]), 0.0) for t in case["tiles"]]

        py_run_final = _py_run_unrestricted_3m(tiles3)
        py_run2_final = _py_run2_double_buffered_3m(tiles3)
        py_run2_scalar = _require_exact_int(
            ooc.five_machine_schedule_exact(tiles5, slots=2),
            f"fuzz.ooc[{idx}].five_machine_schedule_exact",
        )
        _assert_eq(f"fuzz.ooc[{idx}].tile_count", len(tiles3), lres["tile_count"])
        _assert_eq(f"fuzz.ooc[{idx}].run_final", py_run_final, lres["run_final"])
        _assert_eq(f"fuzz.ooc[{idx}].run_makespan", py_run_final[2], lres["run_makespan"])
        _assert_eq(f"fuzz.ooc[{idx}].run2_final", py_run2_final, lres["run2_final"])
        _assert_eq(f"fuzz.ooc[{idx}].run2_makespan_exact", py_run2_final[2], lres["run2_makespan"])
        _assert_eq(f"fuzz.ooc[{idx}].run2_makespan_prod", py_run2_scalar, lres["run2_makespan"])

        if len(tiles5) > 0:
            st = torch.tensor([tiles5], dtype=torch.float64)
            py_dev_t = ooc.score_five_machine_pipeline_device_v80(st, slots=2)
            _require_finite_tensor(py_dev_t, f"fuzz.ooc[{idx}].dev_makespan")
            py_dev = _require_exact_int(py_dev_t[0], f"fuzz.ooc[{idx}].dev_makespan")
            _assert_eq(f"fuzz.ooc[{idx}].run2_device", py_dev, lres["run2_makespan"])

        if "reads" in case:
            r = case["reads"]
            _assert_eq(
                f"fuzz.ooc[{idx}].reads", ooc.cache_aware_reads(r["w"], r["extra"], r["cache"]), lres["reads_bytes"]
            )
        if "arena" in case:
            a = case["arena"]
            _assert_eq(
                f"fuzz.ooc[{idx}].arena",
                ooc.arena_bytes(a["slots"], a["i"], a["o"], a["live"], a["work"], a["overhead"]),
                lres["arena_bytes"],
            )
        if "page_slot" in case:
            ps = case["page_slot"]
            _assert_eq(
                f"fuzz.ooc[{idx}].page_slot",
                ooc.page_align_bytes(max(ps["mixer"], ps["expert"], ps["neuron"], ps["vocab"])),
                lres["page_slot_bytes"],
            )
        if "spill" in case:
            sp = case["spill"]
            spill_io = sp["w"] + 2 * sp["l"] * sp["s"]
            replay_io = (sp["k"] + 1) * sp["w"]
            _assert_eq(f"fuzz.ooc[{idx}].spill_io", spill_io, lres["spill_io"])
            _assert_eq(f"fuzz.ooc[{idx}].replay_io", replay_io, lres["replay_io"])
            _assert_eq(f"fuzz.ooc[{idx}].spill_beats_replay", spill_io < replay_io, lres["spill_beats_replay"])
            _assert_eq(f"fuzz.ooc[{idx}].ooc10_rhs", 2 * sp["l"] * sp["s"] < sp["k"] * sp["w"], lres["ooc10_rhs"])
        if "record" in case:
            rc = case["record"]
            w_rc = 2 * rc["params"]
            fr_rc = ooc.frame_bytes(4096, rc["d"], rc["rails"], act_elem_bytes=2)
            pin_rc = ooc.arena_bytes(2, rc["p"], rc["p"], 2 * fr_rc, 0, 0)
            h_rc = pin_rc + ooc.HOST_OS_OVERHEAD_BYTES
            vram_rc = ooc.arena_bytes(
                2,
                rc["p"],
                rc["p"],
                4 * fr_rc,
                96 * rc["d"] * rc["d"] + ooc.GPU_SOLVER_BASE_BYTES,
                ooc.CUDA_RUNTIME_OVERHEAD_BYTES,
            )
            py_rec = [
                rc["params"],
                w_rc,
                2 * w_rc,
                max(0, ooc.COLAB_DISK_CAP_BYTES - w_rc),
                max(0, w_rc - ooc.COLAB_DISK_CAP_BYTES),
                rc["p"],
                pin_rc,
                h_rc,
                vram_rc,
                ooc.cache_aware_reads(w_rc, 1, max(0, ooc.COLAB_RAM_CAP_BYTES - h_rc)),
            ]
            _assert_eq(f"fuzz.ooc[{idx}].record", py_rec, lres["record"])

    # --- Verify Op 2: minimax_dp_batch (BOTH Lean AND Python recovered paths/costs/validity, B05/B09!) ---
    dp_results = responses[1]["results"]
    for idx, (case, lres) in enumerate(zip(dp_cases, dp_results, strict=True)):
        _assert_eq(f"fuzz.dp[{idx}].cap_bins", case["cap_bins"], lres["cap_bins"])
        _assert_eq(f"fuzz.dp[{idx}].mv36_bellman_cert_verified", True, lres["mv36_bellman_cert_verified"])
        costs_t = torch.tensor(case["costs"], dtype=torch.int64)
        losses_t = torch.tensor(case["losses"], dtype=torch.float64)
        valid_t = torch.tensor(case["valid"], dtype=torch.bool)
        py_dp = mvc.solve_exact_bellman_dp_device_v80(losses_t, costs_t, valid_t, case["cap_bins"])
        py_ok = _require_strict_bool(py_dp["ok"], f"fuzz.dp[{idx}].py_ok")
        _assert_eq(f"fuzz.dp[{idx}].feasible", py_ok, lres["feasible"])
        if not py_ok:
            _check(
                lres["opt_loss"] is None
                and lres["chosen_cost"] is None
                and lb.strict_equal(lres["chosen_indices"], []),
                f"fuzz.dp[{idx}]: malformed infeasible Lean DP response: {lres!r}",
            )
        else:
            py_opt = _require_exact_int(py_dp["opt_loss"], f"fuzz.dp[{idx}].py_opt_loss")
            py_cost = _require_exact_int(py_dp["chosen_bin_cost"], f"fuzz.dp[{idx}].py_cost")
            py_idx = [
                _require_exact_int(x, f"fuzz.dp[{idx}].py_idx[{c}]") for c, x in enumerate(py_dp["chosen_idx"].tolist())
            ]
            _check(
                len(py_idx) == len(case["costs"]),
                f"fuzz.dp[{idx}]: truncated/malformed Python DP path "
                f"len={len(py_idx)} != n_clusters={len(case['costs'])}",
            )
            lean_opt = lb._validate_int(lres["opt_loss"], f"fuzz.dp[{idx}].lean_opt_loss")
            lean_cost = lb._validate_int(lres["chosen_cost"], f"fuzz.dp[{idx}].lean_chosen_cost", min_val=0)
            lean_idx = lb._validate_int_list(
                lres["chosen_indices"], f"fuzz.dp[{idx}].lean_chosen_indices", min_val=0, exact_len=len(case["costs"])
            )

            # 1. Optimal objective values MUST agree exactly!
            _assert_eq(f"fuzz.dp[{idx}].opt_loss", py_opt, lean_opt)

            # 2. Independently validate Python's recovered path, cost, validity & objective attainment
            py_rec_valid = all(
                0 <= py_idx[c] < len(case["costs"][c]) and case["valid"][c][py_idx[c]] for c in range(len(py_idx))
            )
            py_rec_cost = sum(case["costs"][c][py_idx[c]] for c in range(len(py_idx))) if py_rec_valid else -1
            py_rec_loss = sum(case["losses"][c][py_idx[c]] for c in range(len(py_idx))) if py_rec_valid else 0
            _check(
                py_rec_valid and py_rec_cost == py_cost and py_cost <= case["cap_bins"] and py_rec_loss == lean_opt,
                f"fuzz.dp[{idx}]: invalid Python DP path valid={py_rec_valid} "
                f"cost={py_rec_cost}/{py_cost}/{case['cap_bins']} loss={py_rec_loss}/{lean_opt}",
            )

            # 3. Independently validate LEAN'S recovered path, cost, validity & objective attainment (B09!)
            lean_rec_valid = all(
                0 <= lean_idx[c] < len(case["costs"][c]) and case["valid"][c][lean_idx[c]] for c in range(len(lean_idx))
            )
            lean_rec_cost = sum(case["costs"][c][lean_idx[c]] for c in range(len(lean_idx))) if lean_rec_valid else -1
            lean_rec_loss = sum(case["losses"][c][lean_idx[c]] for c in range(len(lean_idx))) if lean_rec_valid else 0
            _check(
                lean_rec_valid
                and lean_rec_cost == lean_cost
                and lean_cost <= case["cap_bins"]
                and lean_rec_loss == lean_opt,
                f"fuzz.dp[{idx}]: invalid Lean DP path valid={lean_rec_valid} "
                f"cost={lean_rec_cost}/{lean_cost}/{case['cap_bins']} loss={lean_rec_loss}/{lean_opt}",
            )

        if "price_row" in case:
            pr = case["price_row"]
            py_pr = mvc.cluster_storage_params_v80(
                cluster_size=pr["head"] + pr["tail"],
                head_size=pr["head"],
                hidden_size=pr["width"],
                tied_rank=pr["rank"],
                residual_rank=0,
                tail_bias=(pr["extra"] == pr["tail"]),
            )
            _assert_eq(f"fuzz.dp[{idx}].price_row", py_pr, lres["price_row_params"])

    # --- Verify Op 3: adaptive_layout_batch (EVERY returned Oracle field, B09!) ---
    adr_results = responses[2]["results"]
    for idx, (case, lres) in enumerate(zip(adr_cases, adr_results, strict=True)):
        cfg = adr.AdaptiveDyadicConfigV80(
            page_size=case["page_size"],
            window_size=case["window_size"],
            sink_tokens=case["sink_tokens"],
            extra_page_budget=case["extra_page_budget"],
            beam_width=case["beam_width"],
        )
        lay = adr.compute_adaptive_tree_layout_v80(case["seqlen"], cfg)
        _assert_eq(f"fuzz.adr[{idx}].seqlen", case["seqlen"], lres["seqlen"])
        _assert_eq(f"fuzz.adr[{idx}].page_size", case["page_size"], lres["page_size"])
        _assert_eq(f"fuzz.adr[{idx}].window_size", case["window_size"], lres["window_size"])
        _assert_eq(f"fuzz.adr[{idx}].sink_tokens", case["sink_tokens"], lres["sink_tokens"])
        _assert_eq(f"fuzz.adr[{idx}].extra_page_budget", case["extra_page_budget"], lres["extra_page_budget"])
        _assert_eq(f"fuzz.adr[{idx}].beam_width", case["beam_width"], lres["beam_width"])
        _assert_eq(f"fuzz.adr[{idx}].n_levels", lay.n_levels, lres["n_levels"])
        _assert_eq(f"fuzz.adr[{idx}].level_widths", list(lay.level_widths), lres["level_widths"])
        _assert_eq(f"fuzz.adr[{idx}].level_caps", list(lay.level_caps), lres["level_caps"])
        _assert_eq(f"fuzz.adr[{idx}].level_offsets", list(lay.level_offsets), lres["level_offsets"])
        _assert_eq(f"fuzz.adr[{idx}].level_quotas", list(lay.level_quotas), lres["level_quotas"])
        _assert_eq(f"fuzz.adr[{idx}].total_slots", lay.total_slots, lres["total_slots"])

        n_pages_max = max(0, case["seqlen"] - case["window_size"] - case["sink_tokens"]) // case["page_size"]
        py_levels = (n_pages_max + 2).bit_length() - 1
        py_split_cap = sum(cfg.level_quota(j + 1) for j in range(py_levels))
        _assert_eq(f"fuzz.adr[{idx}].n_pages_max", n_pages_max, lres["n_pages_max"])
        _assert_eq(f"fuzz.adr[{idx}].levels_log_bound", py_levels, lres["levels_log_bound"])
        _assert_eq(f"fuzz.adr[{idx}].split_cap", py_split_cap, lres["split_cap"])
        _assert_eq(
            f"fuzz.adr[{idx}].full_quota_opens", min(n_pages_max, case["extra_page_budget"]), lres["full_quota_opens"]
        )
        _assert_eq(
            f"fuzz.adr[{idx}].avail_per_level", _py_avail_per_level(n_pages_max, lay.n_levels), lres["avail_per_level"]
        )
        _check(
            py_split_cap <= case["beam_width"] * py_levels + case["extra_page_budget"],
            f"fuzz.adr[{idx}]: splitBound violated ({py_split_cap})",
        )

        is_canon = case["page_size"] == 16 and case["window_size"] == 256 and case["sink_tokens"] == 4
        _assert_eq(f"fuzz.adr[{idx}].canonical_defaults_applied", is_canon, lres["canonical_defaults_applied"])
        if is_canon:
            py_pages = max(0, case["seqlen"] - 260) // 16
            py_depth = (case["seqlen"] // 16).bit_length() if (case["seqlen"] // 16) > 0 else 1
            py_nodes = _py_nodes(py_depth, py_pages)
            py_g = 275 + 30 * py_depth
            py_slots_rem = _py_slots(py_depth, py_pages)
            py_opens_c = min(py_pages, case["extra_page_budget"])
            py_sc_c = sum(cfg.level_quota(j + 1) for j in range((py_pages + 2).bit_length() - 1))
            py_row_units = (
                (case["seqlen"] - 16 * py_pages)
                + (py_nodes + 2 * py_sc_c)
                + (py_nodes + py_sc_c - py_opens_c + 16 * py_opens_c)
            )
            _assert_eq(f"fuzz.adr[{idx}].lean_pages", py_pages, lres["lean_pages"])
            _assert_eq(f"fuzz.adr[{idx}].lean_depth", py_depth, lres["lean_depth"])
            _assert_eq(f"fuzz.adr[{idx}].lean_nodes", py_nodes, lres["lean_nodes"])
            _assert_eq(f"fuzz.adr[{idx}].lean_G", py_g, lres["lean_G"])
            _assert_eq(f"fuzz.adr[{idx}].lean_slots_remote", py_slots_rem, lres["lean_slots_remote"])
            _assert_eq(f"fuzz.adr[{idx}].lean_row_units", py_row_units, lres["lean_row_units"])

    # --- Verify Op 4: hub_spec_batch (521 cases differentially verified against independent Python evaluator, B08!) ---
    hub_results = responses[3]["results"]
    hub_fields = (
        "ready",
        "fixed_ops",
        "nr",
        "nt",
        "state_bytes",
        "table_params",
        "shape",
        "private_ff_total",
        "private_ff_active",
        "ranks_ok",
        "ops_length",
        "banks",
        "tied",
        "o6",
    )
    hub_valid_count = 0
    hub_invalid_count = 0
    for case, (label, exp_entry), lres in zip(hub_cases, hub_meta, hub_results, strict=True):
        py_eval = lb.evaluate_pareto_hub_spec_v80(case)
        for fk in hub_fields:
            _assert_eq(f"fuzz.hub.{label}.{fk}", py_eval[fk], lres[fk])
            if exp_entry is not None:
                _assert_eq(f"fuzz.hub.{label}.export.{fk}", exp_entry[fk], lres[fk])
        if label.startswith("invalid."):
            _assert_eq(f"fuzz.hub.{label}.must_be_false", lres["ready"], False)
        if lres["ready"]:
            hub_valid_count += 1
        else:
            hub_invalid_count += 1

    min_invalid = min(10, max(2, fuzz_cases // 3))
    _check(
        hub_valid_count >= 19 and hub_invalid_count >= min_invalid,
        f"HubSpec fuzz lacks valid/invalid diversity: valid={hub_valid_count}, "
        f"invalid={hub_invalid_count} (min_invalid={min_invalid})",
    )

    return {
        "passed": True,
        "skipped_no_lean": False,
        "seed": seed,
        "oracle_elapsed_seconds": round(oracle_s, 4),
        "cases_verified": {
            "ooc_pipeline_batch": len(ooc_cases),
            "minimax_dp_batch": len(dp_cases),
            "adaptive_layout_batch": len(adr_cases),
            "hub_spec_batch": len(hub_cases),
            "hub_spec_valid": hub_valid_count,
            "hub_spec_invalid": hub_invalid_count,
            "total": len(ooc_cases) + len(dp_cases) + len(adr_cases) + len(hub_cases),
        },
    }


# ============================================================================
# GATE 4: Alias-Aware Recursive Citations & NaN-Proof Production Contracts (B10-B12)
# ============================================================================


@lb.lean_theorem("Chord.V80.MinimaxVocab.MV36")
def _contract_jacobian_10x_dp_100x_scaling() -> dict[str, Any]:
    """Contract 1 (B11/B12): Genuine `p25._swiglu_width_distortions_gpu` 10x Jacobian -> 100x DP weight scaling."""
    import torch
    from benchmarks.v7_0_transport import minimax_vocab_coverage_v80 as mvc
    from benchmarks.v7_0_transport import oneshot_kld_tuner_v73 as okt
    from benchmarks.v7_0_transport import pilot_qwen25_0p5b_hybrid_v73 as p25

    torch.manual_seed(42)
    hidden, inter = 8, 16
    cands = [8, 12, 16]
    x_flat = torch.randn(32, hidden, dtype=torch.float64)

    # Layer 0 and Layer 1 with slightly different random weights so Layer 1 has smaller base distortion
    mlp0 = p25.Qwen2SwiGLUMLPV73(hidden_size=hidden, intermediate_size=inter).double()
    mlp1_base = p25.Qwen2SwiGLUMLPV73(hidden_size=hidden, intermediate_size=inter).double()
    mlp1_10x = p25.Qwen2SwiGLUMLPV73(hidden_size=hidden, intermediate_size=inter).double()
    with torch.no_grad():
        mlp1_base.down_proj.weight.mul_(0.5)
        mlp1_10x.gate_proj.weight.copy_(mlp1_base.gate_proj.weight)
        mlp1_10x.up_proj.weight.copy_(mlp1_base.up_proj.weight)
        mlp1_10x.down_proj.weight.copy_(mlp1_base.down_proj.weight * 10.0)

    d0 = p25._swiglu_width_distortions_gpu(mlp0, x_flat, cands)
    d1_base = p25._swiglu_width_distortions_gpu(mlp1_base, x_flat, cands)
    d1_10x = p25._swiglu_width_distortions_gpu(mlp1_10x, x_flat, cands)
    for name, tens in (("d0", d0), ("d1_base", d1_base), ("d1_10x", d1_10x)):
        _require_finite_tensor(tens, f"contract1.{name}")

    # 1. Exact 100.0x quadratic Jacobian scaling on real SwiGLU OBS distortions!
    ratios: list[float] = []
    for wi, w in enumerate(cands[:-1]):
        b_val = _require_finite_float(d1_base[wi].item(), f"contract1.d1_base[{w}]")
        s_val = _require_finite_float(d1_10x[wi].item(), f"contract1.d1_10x[{w}]")
        _check(b_val > 1e-12, f"contract1.d1_base[{w}] must be strictly positive, got {b_val}")
        ratio = _require_finite_float(s_val / b_val, f"contract1.ratio[{w}]")
        _require_tol(abs(ratio - 100.0), 1e-10, f"contract1.swiglu_100x_ratio[{w}]")
        ratios.append(ratio)

    # 2. Asymmetric width flip in production _solve_nonuniform_ffn_widths_dp_device under 10x Layer-1 Jacobian!
    # Unweighted: d0[8] > d1_base[8], so DP keeps Layer 0 at 16 and prunes Layer 1 to 8 -> [16, 8].
    # 10x Jacobian on Layer 1: d1_10x[8] = 100 * d1_base[8] >> d0[8], so DP flips -> [8, 16]!
    dist_unw = torch.stack([d0[[0, 2]], d1_base[[0, 2]]], dim=0)
    dist_w10 = torch.stack([d0[[0, 2]], d1_10x[[0, 2]]], dim=0)
    _require_finite_tensor(dist_unw, "contract1.dist_unw")
    _require_finite_tensor(dist_w10, "contract1.dist_w10")

    unw_widths, unw_cost = okt._solve_nonuniform_ffn_widths_dp_device(dist_unw, [8, 16], 24, quantum=8)
    w10_widths, w10_cost = okt._solve_nonuniform_ffn_widths_dp_device(dist_w10, [8, 16], 24, quantum=8)
    _require_finite_tensor(unw_cost, "contract1.unw_cost")
    _require_finite_tensor(w10_cost, "contract1.w10_cost")
    _require_finite_float(unw_cost.item(), "contract1.unw_cost.item")
    _require_finite_float(w10_cost.item(), "contract1.w10_cost.item")
    unw_widths_list = [_require_exact_int(x, f"contract1.unw_widths[{i}]") for i, x in enumerate(unw_widths.tolist())]
    w10_widths_list = [_require_exact_int(x, f"contract1.w10_widths[{i}]") for i, x in enumerate(w10_widths.tolist())]
    _assert_eq("contract1.unweighted_widths", unw_widths_list, [16, 8])
    _assert_eq("contract1.weighted_10x_widths", w10_widths_list, [8, 16])

    # 3. Homogeneous 10x Jacobian scaling on ALL layers -> exact 100x Bellman DP opt_loss (MV36)
    costs_t = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64)
    valid_t = torch.ones((2, 3), dtype=torch.bool)
    losses_1x = torch.stack([d0, d1_base], dim=0)
    losses_100x = torch.stack([d0 * 100.0, d1_10x], dim=0)
    dp_1x = mvc.solve_exact_bellman_dp_device_v80(losses_1x, costs_t, valid_t, cap_bins=2)
    dp_100x = mvc.solve_exact_bellman_dp_device_v80(losses_100x, costs_t, valid_t, cap_bins=2)
    _check(
        _require_strict_bool(dp_1x["ok"], "contract1.dp_1x.ok")
        and _require_strict_bool(dp_100x["ok"], "contract1.dp_100x.ok"),
        "contract1.dp infeasible",
    )
    opt_1x = _require_finite_float(dp_1x["opt_loss"].item(), "contract1.dp_1x.opt_loss")
    opt_100x = _require_finite_float(dp_100x["opt_loss"].item(), "contract1.dp_100x.opt_loss")
    _check(opt_1x > 1e-12, f"contract1.dp_1x.opt_loss must be positive, got {opt_1x}")
    hom_ratio = _require_finite_float(opt_100x / opt_1x, "contract1.hom_ratio")
    _require_tol(abs(hom_ratio - 100.0), 1e-10, "contract1.hom_ratio_100x")
    _assert_eq("contract1.hom_chosen_idx", dp_1x["chosen_idx"].tolist(), dp_100x["chosen_idx"].tolist())

    return {
        "passed": True,
        "swiglu_10x_ratios": ratios,
        "unweighted_widths": unw_widths_list,
        "weighted_10x_widths": w10_widths_list,
        "homogeneous_dp_ratio": hom_ratio,
    }


@lb.lean_theorem("Chord.V73.UnifiedRep.zeroKLIffShift", "Chord.V80.OutOfCoreStreaming.OOC29")
def _contract_shift_invariance_kl() -> dict[str, Any]:
    """Contract 2 (B12): Exact softmax/KL shift invariance `z -> z + c*1` (NaN-proof)."""
    import torch
    from benchmarks.v7_0_transport import streaming_ooc_transpiler_v80 as ooc

    torch.manual_seed(7)
    n_tok, d, v = 8, 6, 32
    dev = torch.device("cpu")
    h_t = torch.randn(n_tok, d, dtype=torch.float64)
    w_t = torch.randn(v, d, dtype=torch.float64) * 0.5
    h_s = h_t + torch.randn(n_tok, d, dtype=torch.float64) * 0.1
    w_s = w_t + torch.randn(v, d, dtype=torch.float64) * 0.1
    zt = h_t @ w_t.T
    zs = h_s @ w_s.T

    def _run_kl(t_logits: torch.Tensor, s_logits: torch.Tensor, label: str) -> float:
        res = ooc.exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1: (t_logits[:, v0:v1], s_logits[:, v0:v1], None),
            num_tokens=n_tok,
            vocab_size=v,
            chunk_v=8,
            device=dev,
        )
        _check(_require_strict_bool(res["all_finite"], f"{label}.all_finite"), f"{label}: all_finite is False")
        _check(
            _require_strict_bool(res["ts_sandwich_ok"], f"{label}.ts_sandwich_ok"), f"{label}: ts_sandwich_ok is False"
        )
        _require_finite_tensor(res["kl_ts"], f"{label}.kl_ts")
        return _require_finite_float(res["kl_ts"].item(), f"{label}.kl_ts")

    base_kl = _run_kl(zt, zs, "contract2.base")
    max_err = 0.0
    for shift in (-1024.0, -17.5, 42.25, 1024.0):
        kl_val = _run_kl(zt + shift, zs - 3.0 * shift, f"contract2.shift_{shift}")
        err = _require_finite_float(abs(kl_val - base_kl), f"contract2.shift_err_{shift}")
        _require_tol(err, 1e-11, f"contract2.shift_{shift}")
        max_err = max(max_err, err)

    # Exact integer logits under extreme ±1e12 shifts (zero precision loss in FP64!)
    zt_int = torch.randint(-4, 5, (n_tok, v), dtype=torch.float64)
    zs_int = torch.randint(-4, 5, (n_tok, v), dtype=torch.float64)
    kl_bi = _run_kl(zt_int, zs_int, "contract2.base_int")
    kl_ei = _run_kl(zt_int + 1e12, zs_int - 1e12, "contract2.ext_int")
    ext_err = _require_finite_float(abs(kl_ei - kl_bi), "contract2.ext_shift_err")
    _require_tol(ext_err, 1e-11, "contract2.extreme_1e12_shift")
    max_err = max(max_err, ext_err)
    return {"passed": True, "baseline_kl": base_kl, "extreme_shift_kl": kl_bi, "max_shift_err": max_err}


@lb.lean_theorem("Chord.V73.UnifiedRep.partitionKLChain", "Chord.V80.MinimaxVocab.MV49")
def _contract_partition_kl_chain() -> dict[str, Any]:
    """Contract 3 (B11/B12): Production `evaluate_streamed_bregman_decomposition_v80` vs FP64 ref."""
    import torch
    from benchmarks.v7_0_transport import minimax_vocab_coverage_v80 as mvc
    from benchmarks.v7_0_transport import unified_skill_porting_v73 as usp

    torch.manual_seed(17)
    v_size, d_dim, m_ctx = 24, 8, 6
    tokens = [f"word{i}" for i in range(8)] + [f"def_{i}()" for i in range(8)] + [chr(0x4E00 + i) for i in range(8)]
    ref_counts = [float(v_size - i) for i in range(v_size)]
    tax = mvc.build_vocab_taxonomy_v80(v_size, token_strings=tokens, reference_counts=ref_counts)

    tw = torch.randn(v_size, d_dim, dtype=torch.float64) * 0.4
    sw = tw + torch.randn(v_size, d_dim, dtype=torch.float64) * 0.15
    th = torch.randn(m_ctx, d_dim, dtype=torch.float64) * 0.5
    sh = th + torch.randn(m_ctx, d_dim, dtype=torch.float64) * 0.1
    tids = torch.tensor([0, 5, 9, 13, 18, 22], dtype=torch.long)

    cfg = mvc.MinimaxVocabConfigV80(vocab_chunk_size=8, context_chunk_size=4)
    prod = mvc.evaluate_streamed_bregman_decomposition_v80(tw, sw, [th], [sh], [tids], tax, cfg, sync_report=True)
    _check(
        prod.get("decomposition_verified") is True,
        f"contract3: decomposition_verified={prod.get('decomposition_verified')!r}",
    )

    prod_total = _require_finite_float(prod["forward_kl"], "contract3.prod.forward_kl")
    prod_macro = _require_finite_float(prod["script_mass_kl"], "contract3.prod.script_mass_kl")
    prod_cond = _require_finite_float(prod["within_script_kl"], "contract3.prod.within_script_kl")
    prod_chain_err = _require_finite_float(prod["chain_rule_error"], "contract3.prod.chain_rule_error")

    # Independent exact FP64 reference over tax.script_id
    zt = th @ tw.T
    zs = sh @ sw.T
    pt = torch.softmax(zt, dim=-1)
    ps = torch.softmax(zs, dim=-1)
    _require_finite_tensor(pt, "contract3.ref.pt")
    _require_finite_tensor(ps, "contract3.ref.ps")
    ref_total = _require_finite_float(
        (pt * (torch.log_softmax(zt, dim=-1) - torch.log_softmax(zs, dim=-1))).sum(dim=-1).mean().item(),
        "contract3.ref_total",
    )

    n_scripts = len(tax.script_names)
    ref_macro_t = torch.zeros(m_ctx, dtype=torch.float64)
    ref_cond_t = torch.zeros(m_ctx, dtype=torch.float64)
    for sid in range(n_scripts):
        mask = tax.script_id == sid
        if not bool(mask.any().item()):
            continue
        pt_b = pt[:, mask]
        ps_b = ps[:, mask]
        Pt = pt_b.sum(dim=-1)
        Ps = ps_b.sum(dim=-1)
        ref_macro_t = ref_macro_t + Pt * (torch.log(Pt) - torch.log(Ps))
        ref_cond_t = ref_cond_t + Pt * (
            (pt_b / Pt.unsqueeze(-1)) * (torch.log(pt_b / Pt.unsqueeze(-1)) - torch.log(ps_b / Ps.unsqueeze(-1)))
        ).sum(dim=-1)
    ref_macro = _require_finite_float(ref_macro_t.mean().item(), "contract3.ref_macro")
    ref_cond = _require_finite_float(ref_cond_t.mean().item(), "contract3.ref_cond")

    _require_tol(abs(prod_total - ref_total), 1e-12, "contract3.prod_vs_ref_total")
    _require_tol(abs(prod_macro - ref_macro), 1e-12, "contract3.prod_vs_ref_macro")
    _require_tol(abs(prod_cond - ref_cond), 1e-12, "contract3.prod_vs_ref_cond")
    _require_tol(abs(prod_total - (prod_macro + prod_cond)), 1e-12, "contract3.chain_rule_identity")
    _require_tol(prod_chain_err, 1e-12, "contract3.prod_chain_rule_error")

    # Also verify production unified_skill_porting_v73.score_event_logits_f64 against ref_total (NaN-proof!)
    ev = usp.score_event_logits_f64(zt, zs)
    _require_finite_tensor(ev["kl"], "contract3.usp.kl")
    _require_finite_tensor(ev["lower"], "contract3.usp.lower")
    _require_finite_tensor(ev["upper"], "contract3.usp.upper")
    ev_kl = _require_finite_float(ev["kl"].item(), "contract3.usp.kl")
    ev_lb = _require_finite_float(ev["lower"].item(), "contract3.usp.lower")
    ev_ub = _require_finite_float(ev["upper"].item(), "contract3.usp.upper")
    _check(
        ev_lb <= ev_kl + 1e-12 and ev_kl <= ev_ub + 1e-12,
        f"contract3.usp sandwich violated: {ev_lb} <= {ev_kl} <= {ev_ub}",
    )
    _require_tol(abs(ev_kl - ref_total), 1e-12, "contract3.usp_vs_ref_total")

    return {
        "passed": True,
        "kl_total": prod_total,
        "kl_macro": prod_macro,
        "kl_cond": prod_cond,
        "chain_err": abs(prod_total - (prod_macro + prod_cond)),
        "prod_vs_ref_err": max(abs(prod_total - ref_total), abs(prod_macro - ref_macro), abs(prod_cond - ref_cond)),
    }


@lb.lean_theorem("Chord.V80.OutOfCoreStreaming.OOC48", "Chord.V80.OutOfCoreStreaming.OOC51")
def _contract_dual_ridge_and_woodbury() -> dict[str, Any]:
    """Contract 4 (B12): Exact dual-vs-primal ridge (`OOC48`) & Woodbury inverse diagonal (`OOC51`, NaN-proof)."""
    import torch
    from benchmarks.v7_0_transport import streaming_ooc_transpiler_v80 as ooc

    torch.manual_seed(99)
    n_cal, d_in, d_out = 10, 24, 5
    mu = 1e-1
    x = torch.randn(n_cal, d_in, dtype=torch.float64) * 0.5
    y = torch.randn(n_cal, d_out, dtype=torch.float64) * 0.5

    tiles_3 = [x[:, 0:8], x[:, 8:16], x[:, 16:24]]
    res_tiled = ooc.tiled_dual_ridge_and_woodbury_obs_v80(tiles_3, y, ridge_mu=mu, compute_w_ridge=True)
    res_single = ooc.tiled_dual_ridge_and_woodbury_obs_v80([x], y, ridge_mu=mu, compute_w_ridge=True)
    _check(
        _require_strict_bool(res_tiled["ok"], "contract4.tiled.ok")
        and _require_strict_bool(res_single["ok"], "contract4.single.ok"),
        "contract4: dual_ridge ok=False",
    )

    w_tiled = torch.cat(res_tiled["w_ridge_tiles"], dim=1).T
    d_tiled = torch.cat(res_tiled["h_inv_diag_tiles"], dim=0)
    w_single = res_single["w_ridge_tiles"][0].T
    d_single = res_single["h_inv_diag_tiles"][0]
    for tag, t in (
        ("w_ridge_tiled", w_tiled),
        ("h_inv_diag_tiled", d_tiled),
        ("w_ridge_single", w_single),
        ("h_inv_diag_single", d_single),
    ):
        _require_finite_tensor(t, f"contract4.{tag}")

    h_primal = x.T @ x + mu * torch.eye(d_in, dtype=torch.float64)
    w_primal = torch.linalg.solve(h_primal, x.T @ y)
    h_inv_diag_primal = torch.linalg.inv(h_primal).diagonal()
    _require_finite_tensor(w_primal, "contract4.w_primal")
    _require_finite_tensor(h_inv_diag_primal, "contract4.h_inv_diag_primal")

    w_rel_err = _require_finite_float(
        ((w_tiled - w_primal).abs().max() / w_primal.abs().max().clamp_min(1.0)).item(),
        "contract4.w_rel_err",
    )
    w_single_rel_err = _require_finite_float(
        ((w_single - w_primal).abs().max() / w_primal.abs().max().clamp_min(1.0)).item(),
        "contract4.w_single_rel_err",
    )
    d_rel_err = _require_finite_float(
        ((d_tiled - h_inv_diag_primal).abs().max() / h_inv_diag_primal.abs().max().clamp_min(1.0)).item(),
        "contract4.d_rel_err",
    )
    d_single_rel_err = _require_finite_float(
        ((d_single - h_inv_diag_primal).abs().max() / h_inv_diag_primal.abs().max().clamp_min(1.0)).item(),
        "contract4.d_single_rel_err",
    )
    tile_err = _require_finite_float((w_tiled - w_single).abs().max().item(), "contract4.tile_err")
    diag_tile_err = _require_finite_float((d_tiled - d_single).abs().max().item(), "contract4.diag_tile_err")
    _require_tol(w_rel_err, 1e-10, "contract4.w_ridge_rel_err")
    _require_tol(w_single_rel_err, 1e-10, "contract4.w_single_rel_err")
    _require_tol(d_rel_err, 1e-10, "contract4.woodbury_diag_rel_err")
    _require_tol(d_single_rel_err, 1e-10, "contract4.woodbury_diag_single_rel_err")
    _require_tol(tile_err, 1e-12, "contract4.tiled_vs_untiled_w_err")
    _require_tol(diag_tile_err, 1e-12, "contract4.tiled_vs_untiled_diag_err")
    return {
        "passed": True,
        "max_w_ridge_rel_err": max(w_rel_err, w_single_rel_err),
        "max_woodbury_diag_rel_err": max(d_rel_err, d_single_rel_err),
    }


@lb.lean_theorem("Chord.V80.MinimaxVocab.MV31")
def _contract_multi_subspace_param_gap() -> dict[str, Any]:
    """Contract 5: Exact integer parameter-gap identity `MV31`: `(C*n + d)*(C*k) - C*(n + d)*k = C*(C-1)*n*k`."""
    from benchmarks.v7_0_transport import minimax_vocab_coverage_v80 as mvc

    tested = 0
    for c in (1, 2, 4, 6, 8, 12):
        for n in (128, 1024, 8192, 33333):
            for d in (256, 1024):
                for k in (16, 64, 128, 256, 384):
                    pooled = (c * n + d) * (c * k)
                    multi = c * (n + d) * k
                    gap_fn = mvc.pooled_vs_multi_subspace_param_gap_v80(c, n, k)
                    _assert_eq(f"mv31.gap(c={c},n={n},d={d},k={k})", gap_fn, pooled - multi)
                    _assert_eq(f"mv31.formula(c={c},n={n},k={k})", gap_fn, c * (c - 1) * n * k)
                    tested += 1
    return {"passed": True, "grid_points_verified": tested}


@lb.lean_theorem(
    "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget",
    "Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic",
)
def _contract_m61_optimal_head_budgets(specs: Mapping[str, Any]) -> dict[str, Any]:
    """Contract 6 (Rule 6): Production `compute_optimal_head_budgets_v80` matches Lean #61 `optimalHeadBudget`."""
    import torch

    from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
        BUDGET_POLICY_OPTIMAL_V80,
        BUDGET_POLICY_UNIFORM_V80,
        compute_optimal_head_budgets_v80,
    )

    r6 = specs["attention_accuracy_scaling_law_ledgers"]["rule6_optimal_head_budget_spec"]
    _assert_eq("contract6.policy_certified", BUDGET_POLICY_OPTIMAL_V80, r6["budget_policy_certified"])
    _assert_eq("contract6.policy_fallback", BUDGET_POLICY_UNIFORM_V80, r6["budget_policy_fallback"])

    p_val = float(r6["canonical_exponent_p_num"]) / float(r6["canonical_exponent_p_den"])
    sens_list = r6["canonical_witness_sensitivities"]
    tot_b = int(r6["canonical_reference_total_budget"])
    sens = torch.tensor(sens_list, dtype=torch.float64)
    alloc = compute_optimal_head_budgets_v80(
        sens,
        total_budget=tot_b,
        exponent_p=p_val,
        min_open=int(r6["min_open_floor"]),
        max_open=int(r6["max_open_cap"]),
    )
    _require_finite_tensor(alloc, "contract6.alloc")
    alloc_list = [int(x) for x in alloc.tolist()]
    _assert_eq("contract6.canonical_optimal_budgets", alloc_list, r6["canonical_witness_optimal_budgets"])
    _assert_eq("contract6.total_budget_sum", sum(alloc_list), tot_b)

    opt_cost = _require_finite_float(
        sum(s / (b**p_val) for s, b in zip(sens_list, alloc_list, strict=True)), "opt_cost"
    )
    unif_list = r6["canonical_witness_uniform_budgets"]
    unif_cost = _require_finite_float(
        sum(s / (b**p_val) for s, b in zip(sens_list, unif_list, strict=True)), "unif_cost"
    )
    exp_opt = float(r6["canonical_witness_opt_cost_num"]) / float(r6["canonical_witness_opt_cost_den"])
    exp_unif = float(r6["canonical_witness_uniform_cost_num"]) / float(r6["canonical_witness_uniform_cost_den"])
    _require_tol(abs(opt_cost - exp_opt), 1e-12, "contract6.opt_cost_err")
    _require_tol(abs(unif_cost - exp_unif), 1e-12, "contract6.unif_cost_err")
    _check(opt_cost < unif_cost, f"contract6: optimal cost {opt_cost} not < uniform cost {unif_cost}")

    # Verify strict optimality on a 2D [2, 4] heterogeneous multi-layer schedule as well
    sens_2d = torch.tensor([[1.0, 27.0, 1.0, 125.0], [64.0, 1.0, 8.0, 1.0]], dtype=torch.float64)
    alloc_2d = compute_optimal_head_budgets_v80(sens_2d, total_budget=32, exponent_p=2.0, min_open=1, max_open=16)
    _require_finite_tensor(alloc_2d, "contract6.alloc_2d")
    _assert_eq("contract6.alloc_2d_sum", int(alloc_2d.sum().item()), 32)
    cost_2d_opt = _require_finite_float((sens_2d / alloc_2d.to(torch.float64).pow(2.0)).sum().item(), "cost_2d_opt")
    cost_2d_unif = _require_finite_float((sens_2d / 16.0).sum().item(), "cost_2d_unif")
    _check(cost_2d_opt < cost_2d_unif, f"contract6.2d: {cost_2d_opt} not < {cost_2d_unif}")
    return {
        "passed": True,
        "canonical_optimal_budgets": alloc_list,
        "canonical_opt_cost": opt_cost,
        "canonical_uniform_cost": unif_cost,
        "multi_layer_opt_cost": cost_2d_opt,
        "multi_layer_uniform_cost": cost_2d_unif,
    }


def _verify_scanner_self_fixtures(decl_set: frozenset[str]) -> dict[str, Any]:
    """Exercise ALL positive & negative citation patterns through the FULL alias-aware AST scanner (B10)."""
    # Negative fixtures (must be extracted by AST scanner and REJECTED by verify_theorem_citations)
    neg_sources = {
        "direct_fake": '@lean_theorem("Chord.V80.DoesNotExist.fake_direct")\ndef f(): pass\n',
        "imported_alias_fake": (
            "from benchmarks.v7_0_transport.lean_bridge_v80 import lean_theorem as cite\n"
            '@cite("Chord.V80.DoesNotExist.fake_alias")\n'
            "def f(): pass\n"
        ),
        "module_alias_fake": (
            "import benchmarks.v7_0_transport.lean_bridge_v80 as lb_alias\n"
            '@lb_alias.lean_theorem("Chord.V80.DoesNotExist.fake_mod")\n'
            "def f(): pass\n"
        ),
        "local_var_alias_fake": (
            "from benchmarks.v7_0_transport.lean_bridge_v80 import lean_theorem as cite\n"
            "my_dec = cite\n"
            '@my_dec("Chord.V80.DoesNotExist.fake_local")\n'
            "def f(): pass\n"
        ),
        "metadata_attr_fake": '__lean_theorems__ = ("Chord.V80.DoesNotExist.fake_meta",)\n',
        "annotated_meta_fake": '__lean_theorems__: tuple[str, ...] = ("Chord.V80.DoesNotExist.fake_ann_meta",)\n',
        "annotated_alias_fake": (
            "from benchmarks.v7_0_transport.lean_bridge_v80 import lean_theorem as cite\n"
            "ann_dec: object = cite\n"
            '@ann_dec("Chord.V80.DoesNotExist.fake_ann_alias")\n'
            "def f(): pass\n"
        ),
        "multi_assign_fake": (
            "from benchmarks.v7_0_transport.lean_bridge_v80 import lean_theorem as cite\n"
            "a = b = cite\n"
            '@a("Chord.V80.DoesNotExist.fake_multi")\n'
            "def f(): pass\n"
        ),
        "chained_module_alias_fake": (
            "import benchmarks.v7_0_transport.lean_bridge_v80 as lb_alias\n"
            "m = lb_alias\n"
            "c = m.lean_theorem\n"
            '@c("Chord.V80.DoesNotExist.fake_chain_mod")\n'
            "def f(): pass\n"
        ),
    }
    for name, src in neg_sources.items():
        cites = lb.extract_static_lean_citations_from_source(src, filename=f"<fixture:{name}>")
        _check(len(cites) == 1, f"AST scanner missed negative fixture {name!r}: got {cites!r}")
        ok, missing = lb.verify_theorem_citations(cites, decl_set)
        _check(
            not ok and len(missing) == 1,
            f"verify_theorem_citations failed to reject {name!r}: ok={ok}, missing={missing}",
        )

    # Dynamic non-literal argument on imported alias AND dynamic __lean_theorems__ MUST raise ValueError fail-closed
    for dname, dsrc in (
        (
            "dynamic_arg",
            "from benchmarks.v7_0_transport.lean_bridge_v80 import lean_theorem as cite\n"
            'X = "Chord.V80.OutOfCoreStreaming.OOC36"\n'
            "@cite(X)\n"
            "def f(): pass\n",
        ),
        (
            "dynamic_meta_var",
            'T = ("Chord.V80.DoesNotExist.hidden",)\n__lean_theorems__ = T\n',
        ),
    ):
        dyn_rejected = False
        try:
            lb.extract_static_lean_citations_from_source(dsrc, filename=f"<fixture:{dname}>")
        except ValueError:
            dyn_rejected = True
        _check(dyn_rejected, f"AST scanner failed to reject dynamic fixture {dname!r}")

    # Positive fixture: valid theorem through imported alias MUST pass
    pos_src = (
        "from benchmarks.v7_0_transport.lean_bridge_v80 import lean_theorem as cite\n"
        '@cite("Chord.V80.OutOfCoreStreaming.OOC36")\n'
        "def f(): pass\n"
    )
    pos_cites = lb.extract_static_lean_citations_from_source(pos_src, filename="<fixture:valid_alias>")
    _check(len(pos_cites) == 1, f"AST scanner missed positive fixture: {pos_cites!r}")
    pos_ok, pos_missing = lb.verify_theorem_citations(pos_cites, decl_set)
    _check(pos_ok and not pos_missing, f"Positive fixture unexpectedly rejected: {pos_missing!r}")

    return {
        "negative_fixtures_rejected": len(neg_sources),
        "dynamic_alias_arg_rejected": True,
        "positive_alias_fixture_accepted": True,
    }


def run_gate4_citations_and_contracts(
    specs: Mapping[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    decl_set = frozenset(specs["declared_theorems"])

    # 1. Full AST scanner positive & negative control fixtures (B10)
    fixture_summary = _verify_scanner_self_fixtures(decl_set)

    # 2. Recursive static AST scan across ALL `.py` files in benchmarks/v7_0_transport/ AND scripts/ (B10)
    py_files: list[Path] = []
    for scan_dir in (repo_root / "benchmarks" / "v7_0_transport", repo_root / "scripts"):
        if scan_dir.is_dir():
            for p in sorted(scan_dir.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    py_files.append(p)

    static_citations: list[dict[str, Any]] = []
    for py_file in py_files:
        static_citations.extend(lb.extract_static_lean_citations(py_file, include_fq_string_refs=False))
    ok_static, missing_static = lb.verify_theorem_citations(static_citations, decl_set)
    _check(ok_static, f"Gate 4 FAILED: unknown static @lean_theorem citations: {missing_static}")

    # 3. Runtime @lean_theorem(...) registry verification
    reg_bindings = lb.get_registered_lean_theorems()
    reg_names = [thm for b in reg_bindings for thm in b.theorems]
    ok_reg, missing_reg = lb.verify_theorem_citations(reg_names, decl_set)
    _check(ok_reg, f"Gate 4 FAILED: unknown runtime @lean_theorem citations: {missing_reg}")
    _check(len(reg_names) >= 7, f"Expected >= 7 runtime @lean_theorem bindings, got {len(reg_names)}")

    # 4. Execute all 6 Lean-derived production contracts (B11, B12, Rule 6)
    contracts = {
        "jacobian_10x_dp_100x_scaling": _contract_jacobian_10x_dp_100x_scaling(),
        "shift_invariance_kl": _contract_shift_invariance_kl(),
        "ur12_mv49_partition_kl_chain": _contract_partition_kl_chain(),
        "ooc48_ooc51_dual_ridge_woodbury": _contract_dual_ridge_and_woodbury(),
        "mv31_multi_subspace_param_gap": _contract_multi_subspace_param_gap(),
        "m61_rule6_optimal_head_budgets": _contract_m61_optimal_head_budgets(specs),
    }

    static_files_with_bindings = sorted({Path(c["file"]).relative_to(repo_root).as_posix() for c in static_citations})
    return {
        "passed": True,
        "scanner_fixtures": fixture_summary,
        "python_files_scanned_recursively": len(py_files),
        "static_decorator_citations_verified": len(static_citations),
        "static_citation_files": static_files_with_bindings,
        "runtime_decorator_citations_verified": len(reg_names),
        "unique_theorems_bound": sorted(set(reg_names)),
        "contracts": contracts,
    }


# ============================================================================
# CLI ENTRY POINT
# ============================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Chord v8.0 — 4-Gate Mechanical Lean 4 <-> Python Bridge Verifier")
    ap.add_argument("--specs", type=Path, default=lb.DEFAULT_SPECS_PATH, help="Path to _lean_certified_specs.json")
    ap.add_argument(
        "--fuzz-cases", type=int, default=500, help="Differential Lean oracle fuzz cases per batch op (default: 500)"
    )
    ap.add_argument("--seed", type=int, default=20260801, help="Deterministic RNG seed for Gate 3 differential fuzzing")
    ap.add_argument("--require-lean", action="store_true", help="Fail closed if Lean `lake` executable is unavailable")
    ap.add_argument(
        "--verify-exe-binaries", action="store_true", help="Also hash full ELF binaries in Gate 1 provenance"
    )
    ap.add_argument(
        "--allow-missing-disk-modules",
        action="store_true",
        help="Pass without --strict-disk-modules to chord_export_specs",
    )
    ap.add_argument(
        "--out-json", type=Path, default=None, help="Optional path to atomically write strict RFC-8259 JSON report"
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fuzz_cases < 10:
        raise ValueError(f"--fuzz-cases must be >= 10, got {args.fuzz_cases}")
    t_start = time.perf_counter()

    specs, g1 = run_gate1_spec_freshness(
        repo_root=REPO_ROOT,
        specs_path=args.specs,
        require_lean=bool(args.require_lean),
        strict_disk_modules=not bool(args.allow_missing_disk_modules),
        verify_exe_binaries=bool(args.verify_exe_binaries),
    )
    g2 = run_gate2_ledger_audit(specs)
    g3 = run_gate3_differential_oracle_fuzz(
        specs,
        repo_root=REPO_ROOT,
        fuzz_cases=int(args.fuzz_cases),
        seed=int(args.seed),
        require_lean=bool(args.require_lean),
    )
    g4 = run_gate4_citations_and_contracts(specs, repo_root=REPO_ROOT)

    report = {
        "schema_version": BRIDGE_REPORT_SCHEMA_V80,
        "all_gates_passed": bool(g1["passed"] and g2["passed"] and g3["passed"] and g4["passed"]),
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "require_lean": bool(args.require_lean),
        "strict_disk_modules": not bool(args.allow_missing_disk_modules),
        "gate1_spec_freshness": g1,
        "gate2_ledger_audit": g2,
        "gate3_differential_oracle_fuzz": g3,
        "gate4_citations_and_contracts": g4,
    }

    out_text = lb.dumps_strict_rfc8259(report, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        _atomic_write_text(args.out_json, out_text)
    sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
