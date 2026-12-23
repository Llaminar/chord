# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Three-way integer budget matcher, L4 VRAM admission gate & Qwen2.5-7B reference ledger table."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from chord_v80.neural_upscaling.ledgers import (
    L4_24GB_TOTAL_BYTES,
    L4_CONDITIONAL_ARENA_CAP_BYTES,
    QWEN25_7B_BF16_BYTES,
    QWEN25_7B_D_FF,
    QWEN25_7B_D_MODEL,
    InferenceScheduleLedgerV80,
    _req_int,
    build_width_schedule_ledger_v80,
    compute_aligned_width_plan_v80,
)

__all__ = [
    "L4MemoryAdmissionV80",
    "ThreeWayMatchResultV80",
    "build_qwen25_7b_reference_table_v80",
    "check_l4_memory_admission_v80",
    "verify_three_way_budget_match_v80",
]


@dataclass(frozen=True)
class ThreeWayMatchResultV80:
    """Strict integer cross-multiplied 3-way budget match certificate (§8)."""

    matched: bool
    context_equal: bool
    resident_equal: bool
    metadata_equal: bool
    state_equal: bool
    peak_within_cap: bool
    flops_equal: bool
    hbm_equal: bool
    special_ops_equal: bool
    n_cand: int
    n_direct: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


@dataclass(frozen=True)
class L4MemoryAdmissionV80:
    """Pre-execution conditional VRAM admission check (§7)."""

    admitted: bool
    estimated_peak_bytes: int
    cap_bytes: int
    device_total_bytes: int
    headroom_bytes: int
    breakdown_bytes: dict[str, int]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_ledger_fields(led: InferenceScheduleLedgerV80, tag: str) -> None:
    _req_int(led.context_len, f"{tag}.context_len", min_val=1)
    for fname in (
        "resident_bytes",
        "metadata_bytes",
        "active_weight_bytes",
        "h0_stream_bytes",
        "matrix_flops",
        "all_basic_flops",
        "special_ops",
        "state_bytes_per_seq",
        "state_rw_bytes_per_step",
    ):
        _req_int(getattr(led, fname), f"{tag}.{fname}", min_val=0)


def verify_three_way_budget_match_v80(
    cand: InferenceScheduleLedgerV80,
    direct: InferenceScheduleLedgerV80,
    *,
    n_cand: int = 1,
    n_direct: int = 1,
    peak_cand_bytes: int | None = None,
    peak_direct_bytes: int | None = None,
    max_vram_bytes: int = L4_CONDITIONAL_ARENA_CAP_BYTES,
) -> ThreeWayMatchResultV80:
    """Verify exact integer 3-way resource match ``P_C=P_D, M_C=M_D, F_C n_D=F_D n_C, H_C n_D=H_D n_C``."""
    _validate_ledger_fields(cand, "cand")
    _validate_ledger_fields(direct, "direct")
    _req_int(n_cand, "n_cand", min_val=1)
    _req_int(n_direct, "n_direct", min_val=1)
    _req_int(max_vram_bytes, "max_vram_bytes", min_val=1)
    r_c = cand.resident_bytes if peak_cand_bytes is None else _req_int(peak_cand_bytes, "peak_cand_bytes", min_val=0)
    r_d = (
        direct.resident_bytes
        if peak_direct_bytes is None
        else _req_int(peak_direct_bytes, "peak_direct_bytes", min_val=0)
    )
    if r_c < cand.resident_bytes:
        raise ValueError(f"peak_cand_bytes ({r_c}) cannot be less than cand.resident_bytes ({cand.resident_bytes})")
    if r_d < direct.resident_bytes:
        raise ValueError(
            f"peak_direct_bytes ({r_d}) cannot be less than direct.resident_bytes ({direct.resident_bytes})"
        )

    ctx_eq = cand.context_len == direct.context_len
    res_eq = cand.resident_bytes == direct.resident_bytes
    meta_eq = cand.metadata_bytes == direct.metadata_bytes
    state_eq = (cand.state_bytes_per_seq == direct.state_bytes_per_seq) and (
        cand.state_rw_bytes_per_step * n_direct == direct.state_rw_bytes_per_step * n_cand
    )
    peak_ok = (r_c <= max_vram_bytes) and (r_d <= max_vram_bytes)
    flops_eq = (cand.matrix_flops * n_direct == direct.matrix_flops * n_cand) and (
        cand.all_basic_flops * n_direct == direct.all_basic_flops * n_cand
    )
    hbm_eq = cand.h0_stream_bytes * n_direct == direct.h0_stream_bytes * n_cand
    spec_eq = cand.special_ops * n_direct == direct.special_ops * n_cand

    reasons: list[str] = []
    if not ctx_eq:
        reasons.append(f"context_len mismatch: {cand.context_len} != {direct.context_len}")
    if not res_eq:
        reasons.append(f"resident_bytes mismatch: {cand.resident_bytes} != {direct.resident_bytes}")
    if not meta_eq:
        reasons.append(f"metadata_bytes mismatch: {cand.metadata_bytes} != {direct.metadata_bytes}")
    if not state_eq:
        reasons.append(
            f"state mismatch: ({cand.state_bytes_per_seq},{cand.state_rw_bytes_per_step}) "
            f"!= ({direct.state_bytes_per_seq},{direct.state_rw_bytes_per_step})"
        )
    if not peak_ok:
        reasons.append(f"peak VRAM exceeds cap {max_vram_bytes}: cand={r_c}, direct={r_d}")
    if not flops_eq:
        reasons.append(
            f"FLOP mismatch: ({cand.matrix_flops},{cand.all_basic_flops})*{n_direct} "
            f"!= ({direct.matrix_flops},{direct.all_basic_flops})*{n_cand}"
        )
    if not hbm_eq:
        reasons.append(f"HBM stream mismatch: {cand.h0_stream_bytes}*{n_direct} != {direct.h0_stream_bytes}*{n_cand}")
    if not spec_eq:
        reasons.append(f"special_ops mismatch: {cand.special_ops}*{n_direct} != {direct.special_ops}*{n_cand}")

    return ThreeWayMatchResultV80(
        matched=bool(ctx_eq and res_eq and meta_eq and state_eq and peak_ok and flops_eq and hbm_eq and spec_eq),
        context_equal=ctx_eq,
        resident_equal=res_eq,
        metadata_equal=meta_eq,
        state_equal=state_eq,
        peak_within_cap=peak_ok,
        flops_equal=flops_eq,
        hbm_equal=hbm_eq,
        special_ops_equal=spec_eq,
        n_cand=n_cand,
        n_direct=n_direct,
        reasons=tuple(reasons),
    )


def check_l4_memory_admission_v80(
    *,
    resident_weights_bytes: int = QWEN25_7B_BF16_BYTES,
    d_model: int = QWEN25_7B_D_MODEL,
    d_ff: int = QWEN25_7B_D_FF,
    n_cal_rows: int = 512,
    n_eval_rows: int = 0,
    n_layers_cached: int = 28,
    n_atoms: int = 32,
    vocab_tile: int = 1024,
    kl_row_chunk: int = 256,
    tf_row_chunk: int = 64,
    batch_size: int = 0,
    seq_len: int = 0,
    n_heads: int | None = None,
    c1_rank: int | None = None,
    c2_lag_width: int = 0,
    cap_bytes: int = L4_CONDITIONAL_ARENA_CAP_BYTES,
    device_total_bytes: int = L4_24GB_TOTAL_BYTES,
    elem_bytes: int = 2,
    hold_simultaneous_packed_copy: bool = False,
) -> L4MemoryAdmissionV80:
    """Pre-execution conditional VRAM admission check enforcing 1-layer streaming, sequence, tile & C2 sizing (§7)."""
    _req_int(resident_weights_bytes, "resident_weights_bytes", min_val=1)
    _req_int(d_model, "d_model", min_val=1)
    _req_int(d_ff, "d_ff", min_val=1)
    _req_int(n_cal_rows, "n_cal_rows", min_val=1)
    _req_int(n_eval_rows, "n_eval_rows", min_val=0)
    _req_int(n_layers_cached, "n_layers_cached", min_val=1)
    _req_int(n_atoms, "n_atoms", min_val=1)
    _req_int(vocab_tile, "vocab_tile", min_val=1)
    _req_int(kl_row_chunk, "kl_row_chunk", min_val=1)
    _req_int(tf_row_chunk, "tf_row_chunk", min_val=1)
    _req_int(batch_size, "batch_size", min_val=0)
    _req_int(seq_len, "seq_len", min_val=0)
    if n_heads is not None:
        _req_int(n_heads, "n_heads", min_val=1)
    if c1_rank is not None:
        _req_int(c1_rank, "c1_rank", min_val=1, max_val=d_model)
    eff_c1_rank = c1_rank if c1_rank is not None else min(8, d_model)
    _req_int(c2_lag_width, "c2_lag_width", min_val=0, max_val=d_model)
    if (batch_size == 0) != (seq_len == 0):
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must both be 0 or both be >= 1")
    _req_int(cap_bytes, "cap_bytes", min_val=1)
    _req_int(device_total_bytes, "device_total_bytes", min_val=1)
    _req_int(elem_bytes, "elem_bytes", min_val=1)

    two_mlp_staging = 2 * 3 * elem_bytes * d_model * d_ff
    if hold_simultaneous_packed_copy:
        two_mlp_staging = n_layers_cached * 3 * elem_bytes * d_model * d_ff

    bf16_bank = n_layers_cached * n_cal_rows * d_model * elem_bytes
    fp64_work = 4 * n_cal_rows * d_ff * 8 + 8 * n_cal_rows * d_model * 8
    # R14-08/R15-10/R16-04: Price full backbone peak; omitted n_heads falls back to mathematically sound max d_model!
    sdpa_elem = max(4, elem_bytes)
    eff_heads = n_heads if n_heads is not None else d_model
    if batch_size > 0 and seq_len > 0:
        bt = batch_size * seq_len
        btt = bt * seq_len
        entry_cache_bytes = 2 * bt * d_model * elem_bytes
        seq_base = bt * d_model * elem_bytes + 4 * btt * elem_bytes + 18 * bt
        seq_attn = 4 * btt * eff_heads * sdpa_elem + 8 * bt * d_model * sdpa_elem + 4 * bt * d_model * elem_bytes
        seq_mlp = 4 * bt * d_ff * elem_bytes + 4 * bt * d_model * sdpa_elem + 3 * bt * d_model * elem_bytes
        seq_active_bytes = seq_base + max(seq_attn, seq_mlp) + bf16_bank
    else:
        entry_cache_bytes = 0
        seq_active_bytes = 0
    # Price retained + 1 overlapping deploying C2 adapter bank, 7 retained eval-state matrices & O(M) sort buffers!
    c2_retained_bytes = (n_layers_cached + 1) * 2 * c2_lag_width * d_model * elem_bytes if c2_lag_width > 0 else 0
    c2_solve_bytes = (3 * c2_lag_width * d_model + 4 * c2_lag_width * c2_lag_width) * 8 if c2_lag_width > 0 else 0
    eval_states_bytes = 7 * n_eval_rows * d_model * elem_bytes + 3 * n_eval_rows * 8
    linear_weight_bytes = 32 * max(n_cal_rows, n_eval_rows) * 8
    raw_feat = (
        bf16_bank
        + entry_cache_bytes
        + max(fp64_work, seq_active_bytes)
        + c2_retained_bytes
        + eval_states_bytes
        + linear_weight_bytes
    )
    feature_arena = max(1_073_741_824, raw_feat) if d_model >= 2048 else raw_feat
    gram_bytes = n_cal_rows * n_cal_rows * 8
    c1_p = min(d_model, max(4, 2 * eff_c1_rank))
    c1_eigh_bytes = (
        9 * d_model * d_model * 8
        + 9 * c1_p * c1_p * 8
        + 4 * c1_p * d_model * 8
        + n_layers_cached * eff_c1_rank * c1_p * 8
        + n_layers_cached * n_cal_rows * c1_p * elem_bytes
    )
    raw_solver = 64 * gram_bytes + c2_solve_bytes + c1_eigh_bytes
    solver_arena = max(1_073_741_824, raw_solver) if d_model >= 2048 else raw_solver
    head_tile_b = vocab_tile * d_model * 8
    atom_tile_b = n_atoms * n_atoms * vocab_tile * 8
    # Price simultaneous live FP64 KL & terminal-Fisher tiles + chunked FP64 hidden slices (R4-04/R13-09!)
    eff_kl_rows = min(max(n_cal_rows, n_eval_rows), kl_row_chunk) if n_eval_rows > 0 else min(n_cal_rows, kl_row_chunk)
    kl_tile_b = 48 * eff_kl_rows * vocab_tile * 8 + 4 * eff_kl_rows * d_model * 8
    tf_tile_b = 6 * min(n_cal_rows, tf_row_chunk) * vocab_tile * n_atoms * 8
    raw_head = 4 * head_tile_b + 8 * atom_tile_b + max(kl_tile_b, tf_tile_b)
    head_arena = max(536_870_912, raw_head) if d_model >= 2048 else raw_head
    runtime_overhead = 3_221_225_472 if d_model >= 2048 else 64 * 1024 * 1024

    breakdown = {
        "resident_weights_bytes": resident_weights_bytes,
        "two_mlp_staging_bytes": two_mlp_staging,
        "feature_arena_bytes": feature_arena,
        "solver_arena_bytes": solver_arena,
        "head_and_kl_arena_bytes": head_arena,
        "runtime_and_fragmentation_bytes": runtime_overhead,
    }
    est_peak = sum(breakdown.values())
    admitted = (est_peak <= cap_bytes) and (est_peak <= device_total_bytes)
    headroom = device_total_bytes - est_peak
    reason = (
        "admitted"
        if admitted
        else f"estimated peak {est_peak} B exceeds cap {cap_bytes} B or device {device_total_bytes} B"
    )
    return L4MemoryAdmissionV80(
        admitted=admitted,
        estimated_peak_bytes=est_peak,
        cap_bytes=cap_bytes,
        device_total_bytes=device_total_bytes,
        headroom_bytes=headroom,
        breakdown_bytes=breakdown,
        reason=reason,
    )


def build_qwen25_7b_reference_table_v80(*, context_len: int = 4096) -> dict[str, dict[str, Any]]:
    """Build exact Qwen2.5-7B-Instruct reference table matching Astra §2 & §8."""
    full_plan = compute_aligned_width_plan_v80(cut_pct=0, eps_pct=0, budget_mode="total", arm_name="Full")
    table: dict[str, dict[str, Any]] = {
        "Full": {
            "plan": full_plan.to_dict(),
            "ledger": build_width_schedule_ledger_v80(full_plan, context_len=context_len).to_dict(),
        }
    }
    for mode, eps_list in (
        ("total", (0, 1, 2, 3)),
        ("mlp", (0, 1, 2, 3)),
        ("mlp_total_inc", (1, 2, 3)),
    ):
        for eps in eps_list:
            plan = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=eps, budget_mode=mode)
            table[plan.arm_name] = {
                "plan": plan.to_dict(),
                "ledger": build_width_schedule_ledger_v80(plan, context_len=context_len).to_dict(),
            }
    return table
