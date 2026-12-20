# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact Module #46 (`VAS01`–`VAS10`) parameter/byte ledgers, interaction law, and convex allocation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from chord_v80.hub.specs_schema import load_lean_certified_specs

VOCAB_ALLOCATION_SCHEMA_V80 = "chord.v8_0.vocab_allocation_sparse.v1"

QWEN35_0P8B_VOCAB_SIZE_V80 = 248320
QWEN35_0P8B_HIDDEN_SIZE_V80 = 1024
QWEN35_0P8B_CORE_PARAMS_V80 = 498113344
QWEN35_0P8B_VOCAB_PARAMS_V80 = 254279680
QWEN35_0P8B_FFN_GROUP_PARAMS_V80 = 393216
QWEN35_0P8B_MATCHED_CAP_V80 = 601726784
QWEN35_0P8B_TOTAL_REMOVED_V80 = (
    QWEN35_0P8B_CORE_PARAMS_V80 + QWEN35_0P8B_VOCAB_PARAMS_V80 - QWEN35_0P8B_MATCHED_CAP_V80
)


def _check_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not bool), got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} < min_val={min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} > max_val={max_val}")
    return val


def _check_float(val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name}={fv} < min_val={min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} > max_val={max_val}")
    return fv


def lrs_csr_bytes_v80(
    vocab_size: int,
    hidden_size: int,
    rank: int,
    k_nnz: int,
    *,
    val_bytes: int = 2,
    col_idx_bytes: int = 2,
    row_ptr_bytes: int = 4,
) -> int:
    """Exact CSR deployment byte cost for ``E ≈ U V^T + S`` (Lean ``VAS03`` ``lrsCsrBytes``)."""
    v = _check_int(vocab_size, "vocab_size", min_val=0)
    d = _check_int(hidden_size, "hidden_size", min_val=0)
    r = _check_int(rank, "rank", min_val=0)
    k = _check_int(k_nnz, "k_nnz", min_val=0)
    vb = _check_int(val_bytes, "val_bytes", min_val=0)
    cb = _check_int(col_idx_bytes, "col_idx_bytes", min_val=0)
    rb = _check_int(row_ptr_bytes, "row_ptr_bytes", min_val=0)
    return vb * (v * r + d * r) + (vb + cb) * k + rb * (v + 1)


def lrs_csr_valid_v80(
    vocab_size: int,
    hidden_size: int,
    rank: int,
    k_nnz: int,
    *,
    val_bytes: int = 2,
    col_idx_bytes: int = 2,
    row_ptr_bytes: int = 4,
) -> bool:
    """Exact decidable deployment validity predicate for CSR ``E ≈ U V^T + S`` (Lean ``lrsCsrValid``)."""
    v = _check_int(vocab_size, "vocab_size", min_val=0)
    d = _check_int(hidden_size, "hidden_size", min_val=0)
    r = _check_int(rank, "rank", min_val=0)
    k = _check_int(k_nnz, "k_nnz", min_val=0)
    vb = _check_int(val_bytes, "val_bytes", min_val=0)
    cb = _check_int(col_idx_bytes, "col_idx_bytes", min_val=0)
    rb = _check_int(row_ptr_bytes, "row_ptr_bytes", min_val=0)
    return (
        v > 0
        and d > 0
        and vb > 0
        and cb > 0
        and rb > 0
        and r <= d
        and k <= v * d
        and d <= (1 << (8 * cb))
        and k < (1 << (8 * rb))
    )


def lrs_hybrid_bytes_v80(
    vocab_size: int,
    hidden_size: int,
    head_exact: int,
    rank: int,
    k_nnz: int,
    *,
    val_bytes: int = 2,
    col_idx_bytes: int = 2,
    row_ptr_bytes: int = 4,
    perm_bytes: int = 4,
) -> int:
    """Exact Hybrid Head + Low-Rank + Sparse CSR deployment byte cost (Lean ``VAS03`` ``lrsHybridBytes``)."""
    v = _check_int(vocab_size, "vocab_size", min_val=0)
    d = _check_int(hidden_size, "hidden_size", min_val=0)
    h_ex = _check_int(head_exact, "head_exact", min_val=0)
    r = _check_int(rank, "rank", min_val=0)
    k = _check_int(k_nnz, "k_nnz", min_val=0)
    vb = _check_int(val_bytes, "val_bytes", min_val=0)
    cb = _check_int(col_idx_bytes, "col_idx_bytes", min_val=0)
    rb = _check_int(row_ptr_bytes, "row_ptr_bytes", min_val=0)
    pb = _check_int(perm_bytes, "perm_bytes", min_val=0)
    tail = max(0, v - h_ex)
    return vb * (h_ex * d + tail * r + d * r) + (vb + cb) * k + rb * (tail + 1) + pb * v


def lrs_hybrid_valid_v80(
    vocab_size: int,
    hidden_size: int,
    head_exact: int,
    rank: int,
    k_nnz: int,
    *,
    val_bytes: int = 2,
    col_idx_bytes: int = 2,
    row_ptr_bytes: int = 4,
    perm_bytes: int = 4,
) -> bool:
    """Exact decidable deployment validity predicate for Hybrid LRS vocab (Lean ``lrsHybridValid``)."""
    v = _check_int(vocab_size, "vocab_size", min_val=0)
    d = _check_int(hidden_size, "hidden_size", min_val=0)
    h_ex = _check_int(head_exact, "head_exact", min_val=0)
    r = _check_int(rank, "rank", min_val=0)
    k = _check_int(k_nnz, "k_nnz", min_val=0)
    vb = _check_int(val_bytes, "val_bytes", min_val=0)
    cb = _check_int(col_idx_bytes, "col_idx_bytes", min_val=0)
    rb = _check_int(row_ptr_bytes, "row_ptr_bytes", min_val=0)
    pb = _check_int(perm_bytes, "perm_bytes", min_val=0)
    return (
        v > 0
        and d > 0
        and vb > 0
        and cb > 0
        and rb > 0
        and pb > 0
        and h_ex <= v
        and r <= d
        and k <= (v - h_ex) * d
        and d <= (1 << (8 * cb))
        and k < (1 << (8 * rb))
        and v <= (1 << (8 * pb))
    )


@dataclass(frozen=True)
class AllocationPointSpecV80:
    """One matched-budget backbone-vs-vocabulary allocation point (`VAS09`/`VAS10`)."""

    name: str
    ffn_groups_pruned: int
    vocab_budget_params: int
    vocab_budget_bytes_bf16: int
    core_cut_fraction: float
    vocab_cut_fraction: float
    lrs_csr_rank: int
    lrs_csr_k_nnz: int
    lrs_hybrid_head: int
    lrs_hybrid_rank: int
    lrs_hybrid_k_nnz: int
    allow_full_exact_vocab: bool = False
    core_pruned_params: int = 0
    vocab_saved_params: int = 0


def build_qwen35_0p8b_allocation_grid_v80() -> tuple[AllocationPointSpecV80, ...]:
    """Canonical `-20.025%` (`601,726,784` params) matched-budget sweep grid for `Qwen/Qwen3.5-0.8B` (`VAS09`)."""
    v_sz, d_h = QWEN35_0P8B_VOCAB_SIZE_V80, QWEN35_0P8B_HIDDEN_SIZE_V80
    core0, voc0 = QWEN35_0P8B_CORE_PARAMS_V80, QWEN35_0P8B_VOCAB_PARAMS_V80
    g_cost, cap = QWEN35_0P8B_FFN_GROUP_PARAMS_V80, QWEN35_0P8B_MATCHED_CAP_V80
    raw: tuple[tuple[str, int, int, int, int, int, int], ...] = (
        ("Arm_A_2p7_54", 34, 384, 10368000, 32768, 256, 12500000),
        ("Arm_B_10_40", 127, 512, 12500000, 49152, 384, 10000000),
        ("Arm_C_15_30", 190, 640, 9000000, 65536, 512, 8000000),
        ("Arm_D_20_20", 253, 768, 5500000, 98304, 512, 12000000),
        ("Arm_E_25_10", 316, 896, 1900000, 131072, 640, 8500000),
        ("Arm_F_30_0", 384, 992, 2000000, 196608, 768, 4000000),
    )
    out: list[AllocationPointSpecV80] = []
    for name, n_g, cr, ck, hh, hr, hk in raw:
        core_cut = n_g * g_cost
        vb_p = cap - (core0 - core_cut)
        vb_b = 2 * vb_p
        if not lrs_csr_valid_v80(v_sz, d_h, cr, ck) or lrs_csr_bytes_v80(v_sz, d_h, cr, ck) > vb_b:
            raise ValueError(f"{name}: CSR layout exceeds {vb_b} B budget")
        if not lrs_hybrid_valid_v80(v_sz, d_h, hh, hr, hk) or lrs_hybrid_bytes_v80(v_sz, d_h, hh, hr, hk) > vb_b:
            raise ValueError(f"{name}: Hybrid layout exceeds {vb_b} B budget")
        out.append(
            AllocationPointSpecV80(
                name=name,
                ffn_groups_pruned=n_g,
                vocab_budget_params=vb_p,
                vocab_budget_bytes_bf16=vb_b,
                core_cut_fraction=core_cut / float(core0),
                vocab_cut_fraction=max(0.0, (voc0 - vb_p) / float(voc0)),
                lrs_csr_rank=cr,
                lrs_csr_k_nnz=ck,
                lrs_hybrid_head=hh,
                lrs_hybrid_rank=hr,
                lrs_hybrid_k_nnz=hk,
                allow_full_exact_vocab=(vb_p >= voc0),
                core_pruned_params=core_cut,
                vocab_saved_params=max(0, voc0 - vb_p),
            )
        )
    return tuple(out)


def verify_vas_lean_ledgers_v80(*, verify_hashes: bool = True) -> dict[str, Any]:
    """Verify ALL 19 ``VAS09`` + ALL 14 ``VAS10`` integer ledgers bit-for-bit against `_lean_certified_specs.json`."""
    specs = load_lean_certified_specs(verify_hashes=verify_hashes)
    vas = specs["vocab_allocation_sparse_ledgers"]
    v08 = vas["qwen35_0p8b_vas09"]
    v4b = vas["qwen35_4b_vas10"]

    c08, voc08, g08, cap08 = (
        QWEN35_0P8B_CORE_PARAMS_V80,
        QWEN35_0P8B_VOCAB_PARAMS_V80,
        QWEN35_0P8B_FFN_GROUP_PARAMS_V80,
        QWEN35_0P8B_MATCHED_CAP_V80,
    )
    checks_08: dict[str, tuple[int, int]] = {
        "vocab_size": (QWEN35_0P8B_VOCAB_SIZE_V80, int(v08["vocab_size"])),
        "hidden_size": (QWEN35_0P8B_HIDDEN_SIZE_V80, int(v08["hidden_size"])),
        "tied_vocab_params": (voc08, int(v08["tied_vocab_params"])),
        "dense_total_params": (c08 + voc08, int(v08["dense_total_params"])),
        "core_params": (c08, int(v08["core_params"])),
        "ffn_group_params": (g08, int(v08["ffn_group_params"])),
        "matched_budget_total_params": (cap08, int(v08["matched_budget_total_params"])),
        "arm_a_core_params": (c08 - 34 * g08, int(v08["arm_a_core_params"])),
        "arm_a_vocab_params": (cap08 - (c08 - 34 * g08), int(v08["arm_a_vocab_params"])),
        "arm_b_core_params": (c08 - 127 * g08, int(v08["arm_b_core_params"])),
        "arm_b_vocab_params": (cap08 - (c08 - 127 * g08), int(v08["arm_b_vocab_params"])),
        "arm_c_core_params": (c08 - 190 * g08, int(v08["arm_c_core_params"])),
        "arm_c_vocab_params": (cap08 - (c08 - 190 * g08), int(v08["arm_c_vocab_params"])),
        "arm_d_core_params": (c08 - 253 * g08, int(v08["arm_d_core_params"])),
        "arm_d_vocab_params": (cap08 - (c08 - 253 * g08), int(v08["arm_d_vocab_params"])),
        "lrs_csr_r384_bytes": (lrs_csr_bytes_v80(248320, 1024, 384, 10368000), int(v08["lrs_csr_r384_bytes"])),
        "lrs_csr_r640_bytes": (lrs_csr_bytes_v80(248320, 1024, 640, 9000000), int(v08["lrs_csr_r640_bytes"])),
        "lrs_hybrid_h32k_r256_bytes": (
            lrs_hybrid_bytes_v80(248320, 1024, 32768, 256, 12500000),
            int(v08["lrs_hybrid_h32k_r256_bytes"]),
        ),
        "lrs_hybrid_h64k_r512_bytes": (
            lrs_hybrid_bytes_v80(248320, 1024, 65536, 512, 8000000),
            int(v08["lrs_hybrid_h64k_r512_bytes"]),
        ),
    }

    c4b, voc4b, g4b, cap4b = 3570052096, 635699200, 983040, 3363952640
    bal_core4 = c4b - 726 * g4b
    full_core4 = c4b - 857 * g4b
    checks_4b: dict[str, tuple[int, int]] = {
        "vocab_size": (248320, int(v4b["vocab_size"])),
        "hidden_size": (2560, int(v4b["hidden_size"])),
        "tied_vocab_params": (voc4b, int(v4b["tied_vocab_params"])),
        "dense_total_params": (c4b + voc4b, int(v4b["dense_total_params"])),
        "core_params": (c4b, int(v4b["core_params"])),
        "ffn_group_params": (g4b, int(v4b["ffn_group_params"])),
        "iter5_q4a_total_params": (cap4b, int(v4b["iter5_q4a_total_params"])),
        "iter5_four_tier_vocab_params": (294267904, int(v4b["iter5_four_tier_vocab_params"])),
        "balanced_core_params": (bal_core4, int(v4b["balanced_core_params"])),
        "balanced_vocab_params": (cap4b - bal_core4, int(v4b["balanced_vocab_params"])),
        "balanced_total_params": (cap4b, int(v4b["balanced_total_params"])),
        "full_vocab_core_params": (full_core4, int(v4b["full_vocab_core_params"])),
        "full_vocab_total_params": (full_core4 + voc4b, int(v4b["full_vocab_total_params"])),
        "lrs_csr_r1920_bytes": (lrs_csr_bytes_v80(248320, 2560, 1920, 12000000), int(v4b["lrs_csr_r1920_bytes"])),
    }

    for prefix, tbl in (("0p8b", checks_08), ("4b", checks_4b)):
        for k, (got, exp) in tbl.items():
            if got != exp:
                raise ValueError(f"Lean VAS ledger mismatch on {prefix}.{k}: python={got} != lean={exp}")
    valid_flags = {
        "0p8b_csr_r384_valid": lrs_csr_valid_v80(248320, 1024, 384, 10368000),
        "0p8b_csr_r640_valid": lrs_csr_valid_v80(248320, 1024, 640, 9000000),
        "0p8b_hyb_h32k_valid": lrs_hybrid_valid_v80(248320, 1024, 32768, 256, 12500000),
        "0p8b_hyb_h64k_valid": lrs_hybrid_valid_v80(248320, 1024, 65536, 512, 8000000),
        "4b_csr_r1920_valid": lrs_csr_valid_v80(248320, 2560, 1920, 12000000),
    }
    if not all(valid_flags.values()):
        raise ValueError(f"Lean VAS validity failed: {valid_flags}")
    return {
        "verified": True,
        "qwen35_0p8b_vas09_fields_verified": len(checks_08),
        "qwen35_4b_vas10_fields_verified": len(checks_4b),
        "qwen35_0p8b_vas09_checked": {k: v[0] for k, v in checks_08.items()},
        "qwen35_4b_vas10_checked": {k: v[0] for k, v in checks_4b.items()},
        "seven_architectures": list(vas["seven_arch_bundle_vas07"]["seven_architectures"]),
    }


def compute_component_interaction_v80(d_combined: float, d_backbone: float, d_vocab: float) -> dict[str, float]:
    """Exact ``VAS01`` component interaction residual ``D_interaction = D_combined - D_backbone - D_vocab``."""
    dc = _check_float(d_combined, "d_combined")
    db = _check_float(d_backbone, "d_backbone")
    dv = _check_float(d_vocab, "d_vocab")
    try:
        d_add = math.fsum((db, dv))
        d_int = math.fsum((dc, -db, -dv))
    except OverflowError as exc:
        raise ValueError(f"Non-finite VAS01 interaction from ({dc}, {db}, {dv})") from exc
    rel = abs(d_int) / max(abs(dc), 1e-12)
    return {
        "d_combined": dc,
        "d_backbone": db,
        "d_vocab": dv,
        "d_additive_proxy": d_add,
        "d_interaction": d_int,
        "abs_interaction": abs(d_int),
        "rel_interaction": rel,
    }


def fit_convex_allocation_curve_v80(
    points: Sequence[Mapping[str, float]],
    *,
    total_budget: float,
) -> dict[str, Any]:
    """Fit ``VAS02`` quadratic allocation ``α s^2 + β (B - s)^2`` and compute optimal split ``sOpt``."""
    b_tot = _check_float(total_budget, "total_budget", min_val=1e-12)
    if len(points) < 2:
        raise ValueError("fit_convex_allocation_curve_v80 requires at least 2 allocation points")
    s_vals = [_check_float(p["s_backbone"], "s_backbone", min_val=0.0, max_val=b_tot) for p in points]
    sv_vals = [
        _check_float(p["s_vocab"], "s_vocab", min_val=0.0, max_val=b_tot)
        if "s_vocab" in p
        else (b_tot - s)
        for p, s in zip(points, s_vals, strict=True)
    ]
    db_vals = [_check_float(p["d_backbone"], "d_backbone", min_val=0.0) for p in points]
    dv_vals = [_check_float(p["d_vocab"], "d_vocab", min_val=0.0) for p in points]

    num_a = math.fsum(((s / b_tot) ** 2) * db for s, db in zip(s_vals, db_vals, strict=True))
    den_a = math.fsum(((s / b_tot) ** 4) for s in s_vals)
    num_b = math.fsum(((sv / b_tot) ** 2) * dv for sv, dv in zip(sv_vals, dv_vals, strict=True))
    den_b = math.fsum(((sv / b_tot) ** 4) for sv in sv_vals)
    alpha_u = max(1e-30, num_a / max(den_a, 1e-30))
    beta_u = max(1e-30, num_b / max(den_b, 1e-30))
    u_opt = beta_u / (alpha_u + beta_u)
    s_opt = u_opt * b_tot
    b2 = b_tot * b_tot
    alpha = alpha_u / b2
    beta = beta_u / b2
    opt_loss = alpha_u * (u_opt**2) + beta_u * ((1.0 - u_opt) ** 2)
    excess = [(alpha_u + beta_u) * (((s / b_tot) - u_opt) ** 2) for s in s_vals]
    return {
        "total_budget": b_tot,
        "alpha_backbone": alpha,
        "beta_vocab": beta,
        "alpha_normalized": alpha_u,
        "beta_normalized": beta_u,
        "s_opt_backbone": s_opt,
        "s_opt_vocab": b_tot - s_opt,
        "s_opt_backbone_frac": u_opt,
        "predicted_opt_additive_loss": opt_loss,
        "pythagorean_excess_by_point": excess,
    }
