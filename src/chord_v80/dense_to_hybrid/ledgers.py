# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact parameter/cache ledgers (§0.9–§0.10), 14B OOC planner (§2.12), and recipe configs."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

from chord_v80.dense_to_hybrid.validators import (
    _DEFAULT_ANATOMY_WINDOWS,
    _DEFAULT_BETA_GRID,
    _DEFAULT_CANDIDATE_WINDOWS,
    _DEFAULT_ETA_GRID,
    _DEFAULT_MU_GRID,
    _MAX_SAFE_INT,
    _VALID_DEPLOYMENT_REGIMES,
    _VALID_GROUP_OPS,
    DeploymentRegimeV80,
    GroupOperatorModeV80,
    _validate_float_strict,
    _validate_int_strict,
    _validate_seed_strict,
    assert_strict_rfc8259_json_v80,
)

QWEN25_0P5B_VOCAB_SIZE: int = 151_936
QWEN25_0P5B_HIDDEN_DIM: int = 896
QWEN25_0P5B_NUM_LAYERS: int = 24
QWEN25_0P5B_NUM_Q_HEADS: int = 14
QWEN25_0P5B_NUM_KV_HEADS: int = 2
QWEN25_0P5B_HEAD_DIM: int = 64
QWEN25_0P5B_FFN_DIM: int = 4_864
QWEN25_0P5B_FFN_GROUP_SIZE: int = 128

QWEN25_14B_PARAMS_EXACT: int = 14_770_033_664
QWEN25_14B_HIDDEN_DIM: int = 5_120


def qwen25_dense_params_exact_v80(
    *,
    vocab_size: int = QWEN25_0P5B_VOCAB_SIZE,
    d_model: int = QWEN25_0P5B_HIDDEN_DIM,
    n_layers: int = QWEN25_0P5B_NUM_LAYERS,
    n_q_heads: int = QWEN25_0P5B_NUM_Q_HEADS,
    n_kv_heads: int = QWEN25_0P5B_NUM_KV_HEADS,
    ffn_dim: int = QWEN25_0P5B_FFN_DIM,
) -> dict[str, int]:
    """Exact Qwen2.5 tied dense parameter breakdown (§0.9, Lean ``parameters``: ``494,032,768``)."""
    v = _validate_int_strict(vocab_size, "vocab_size", min_val=1)
    d = _validate_int_strict(d_model, "d_model", min_val=1)
    n_l = _validate_int_strict(n_layers, "n_layers", min_val=1)
    q = _validate_int_strict(n_q_heads, "n_q_heads", min_val=1)
    g = _validate_int_strict(n_kv_heads, "n_kv_heads", min_val=1)
    f = _validate_int_strict(ffn_dim, "ffn_dim", min_val=1)
    if d % q != 0:
        raise ValueError(f"d_model={d} must be divisible by n_q_heads={q}")
    d_h = d // q
    k_dim = g * d_h
    vocab_p = v * d
    attn_p = n_l * (2 * d * (d + k_dim) + d + 2 * k_dim)
    ffn_p = 3 * n_l * d * f
    norm_p = (2 * n_l + 1) * d
    return {
        "tied_vocab_params": vocab_p,
        "attention_params": attn_p,
        "swiglu_params": ffn_p,
        "rmsnorm_params": norm_p,
        "total_params": vocab_p + attn_p + ffn_p + norm_p,
    }


def qwen25_four_tier_vocab_params_exact_v80(
    *,
    d_model: int = QWEN25_0P5B_HIDDEN_DIM,
    head_size: int = 19_264,
    tier_counts: tuple[int, int, int, int] = (16_736, 32_768, 49_152, 34_016),
    tier_ranks: tuple[int, int, int, int] = (640, 512, 384, 256),
) -> int:
    """Exact Qwen2.5 4-tier shared-basis tied vocab parameter count (§0.9: ``73,170,944``)."""
    d = _validate_int_strict(d_model, "d_model", min_val=1)
    h = _validate_int_strict(head_size, "head_size", min_val=0)
    n_tot_tail = sum(_validate_int_strict(x, "tier_count", min_val=0) for x in tier_counts)
    r_list = [_validate_int_strict(r, "tier_rank", min_val=1, max_val=d) for r in tier_ranks]
    if len(tier_counts) != len(r_list) or len(r_list) == 0:
        raise ValueError("tier_counts and tier_ranks must have identical nonempty lengths")
    r_max = max(r_list)
    return h * d + d * r_max + sum(n * r for n, r in zip(tier_counts, r_list, strict=True)) + 2 * n_tot_tail + d


def qwen25_0p5b_parameter_ledger_v80() -> dict[str, int]:
    """Exact Qwen2.5-0.5B trainable parameter ledger matching Lean ``Chord.V80.DenseToHybridRecipe.parameters``."""
    dense = qwen25_dense_params_exact_v80()
    p_dense = dense["total_params"]
    p_v = qwen25_four_tier_vocab_params_exact_v80()
    g_cost = 3 * QWEN25_0P5B_HIDDEN_DIM * QWEN25_0P5B_FFN_GROUP_SIZE  # 344,064
    vocab_saving = dense["tied_vocab_params"] - p_v  # 62,963,712 = 183 * 344,064
    p_57 = p_dense - vocab_saving - 57 * g_cost  # 411,457,408
    p_104 = p_dense - vocab_saving - 104 * g_cost  # 395,286,400
    p_105 = p_dense - vocab_saving - 105 * g_cost  # 394,942,336
    total_ffn_w = QWEN25_0P5B_NUM_LAYERS * QWEN25_0P5B_FFN_DIM
    return {
        "dense_total_params": p_dense,
        "tied_vocab_dense_params": dense["tied_vocab_params"],
        "four_tier_vocab_params": p_v,
        "vocab_saving_params": vocab_saving,
        "ffn_group_params": g_cost,
        "vocab_saving_in_ffn_groups": vocab_saving // g_cost,
        "student_57_params": p_57,
        "student_57_ffn_width": total_ffn_w - 57 * QWEN25_0P5B_FFN_GROUP_SIZE,
        "student_104_params": p_104,
        "student_105_params": p_105,
        "student_105_ffn_width": total_ffn_w - 105 * QWEN25_0P5B_FFN_GROUP_SIZE,
    }


def dyadic_frontier_live_nodes_v80(
    seqlen: int, *, window_size: int = 256, sink_tokens: int = 4, page_size: int = 16
) -> int:
    """Exact live carry-chain frontier node count ``N(T)`` (§0.10: ``N(8192)=19``, ``N(131072)=31``)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    n_cur = max(0, t - w - s) // p
    total = 0
    while n_cur > 0:
        n_next = max(0, n_cur - 2) // 2
        total += n_cur - 2 * n_next
        n_cur = n_next
    return total


def adaptive_tree_slots_v80(seqlen: int, n_levels: int, *, page_size: int = 16) -> int:
    """Exact geometric tree slot count ``M(T, L)`` (§0.10: ``slots(8192,8)=1020``, ``slots(131072,12)=16380``)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    n_l = _validate_int_strict(n_levels, "n_levels", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    total = 0
    cur_t = t
    for _ in range(n_l):
        total += cur_t // p
        cur_t //= 2
    return total


def adaptive_tree_levels_v80(
    seqlen: int, *, window_size: int = 256, sink_tokens: int = 4, page_size: int = 16
) -> int:
    """Exact active dyadic tree level count for ``seqlen`` (``8`` at 8192, ``12`` at 131072 for W=32/S=4/P=16)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    n_cur = max(0, t - w - s) // p
    lvls = 0
    while n_cur > 0:
        lvls += 1
        n_cur = max(0, n_cur - 2) // 2
    return lvls


def design_d_group_bytes_v80(
    window_size: int,
    *,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    kv_elem_bytes: int = 2,
    state_elem_bytes: int = 4,
) -> int:
    """Exact persistent cache bytes for ONE Design-D KV group (``B_D_group(W) = 17,160 + 256*(W+4)`` for ``d_h=64``)."""
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    kb = _validate_int_strict(kv_elem_bytes, "kv_elem_bytes", min_val=1)
    sb = _validate_int_strict(state_elem_bytes, "state_elem_bytes", min_val=1)
    state_bytes = sb * (d + 1) * (d + 2)
    ring_bytes = 2 * d * kb * (w + s)
    return state_bytes + ring_bytes


def static_dyadic_group_bytes_v80(
    seqlen: int,
    *,
    window_size: int = 256,
    sink_tokens: int = 4,
    page_size: int = 16,
    k_promoted: int = 9,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    kv_elem_bytes: int = 2,
) -> int:
    """Exact persistent live-frontier bytes for ONE Static Dyadic KV group (§0.10: 136,472 at 8K, 178,040 at 128K)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    w = _validate_int_strict(window_size, "window_size", min_val=0)
    s = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p = _validate_int_strict(page_size, "page_size", min_val=1)
    kp = _validate_int_strict(k_promoted, "k_promoted", min_val=1)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    kb = _validate_int_strict(kv_elem_bytes, "kv_elem_bytes", min_val=1)
    raw_ring = (w + p + s) * (2 * d * kb)
    n_nodes = dyadic_frontier_live_nodes_v80(t, window_size=w, sink_tokens=s, page_size=p)
    per_node = kp * (2 * d * kb) + 2 * d * 4 + kp * kp * 8
    return raw_ring + n_nodes * per_node


def adaptive_full_bytes_v80(
    seqlen: int,
    n_groups: int,
    *,
    n_levels: int | None = None,
    page_size: int = 16,
    window_size: int = 32,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
) -> int:
    """Exact Module #41 ``AdaptiveDyadicDecodeCacheV80`` bytes (§0.10, Lean ``adaptive(t, n, g)``, ``B01``)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    g = _validate_int_strict(n_groups, "n_groups", min_val=1)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    lvls = (
        adaptive_tree_levels_v80(t, window_size=window_size, sink_tokens=sink_tokens, page_size=page_size)
        if n_levels is None
        else _validate_int_strict(n_levels, "n_levels", min_val=0)
    )
    m_slots = adaptive_tree_slots_v80(t, lvls, page_size=page_size)
    return (4 * d * g + 9) * t + (29 + (14 * d + 5) * g) * m_slots + 88


def adaptive_bounded_group_bytes_v80(
    archive_capacity: int = 1024,
    *,
    n_levels: int | None = None,
    page_size: int = 16,
    window_size: int = 32,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
) -> int:
    """Exact fixed-capacity ``adaptive_bounded`` archive bytes for ONE KV group (§2.13: ``386,768 B`` at cap=1024)."""
    cap = _validate_int_strict(archive_capacity, "archive_capacity", min_val=1)
    lvls = (
        adaptive_tree_levels_v80(cap, window_size=window_size, sink_tokens=sink_tokens, page_size=page_size)
        if n_levels is None
        else _validate_int_strict(n_levels, "n_levels", min_val=0)
    )
    return adaptive_full_bytes_v80(
        cap,
        1,
        n_levels=lvls,
        page_size=page_size,
        window_size=window_size,
        sink_tokens=sink_tokens,
        head_dim=head_dim,
    )


def exact_streaming_cache_ledger_v80(seqlen: int = 8192) -> dict[str, Any]:
    """Exact Qwen2.5-0.5B streaming cache ledger matching Lean ``windows``/``cache8``/``cache128``."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=1)
    dense_total = QWEN25_0P5B_NUM_LAYERS * 512 * t
    gy = static_dyadic_group_bytes_v80(t)
    gd_map = {w: design_d_group_bytes_v80(w) for w in (16, 26, 32, 64, 128, 256)}

    def _hybrid(m: int) -> int:
        n_w26 = min(m, 3)
        n_w32 = max(0, m - 3)
        return 2 * (n_w26 * gd_map[26] + n_w32 * gd_map[32] + (QWEN25_0P5B_NUM_LAYERS - m) * gy)

    d18 = _hybrid(18)
    d16 = _hybrid(16)
    d12 = _hybrid(12)
    lvls = adaptive_tree_levels_v80(t, window_size=32, sink_tokens=4, page_size=16)
    ad_1g = adaptive_full_bytes_v80(t, 1, n_levels=lvls)
    ad_2g = adaptive_full_bytes_v80(t, 2, n_levels=lvls)
    r2_adaptive_full = 12 * ad_1g + 36 * gd_map[64]
    bnd_1g = adaptive_bounded_group_bytes_v80(1024)
    bounded_high_comp = 4 * bnd_1g + 44 * gd_map[64]
    d18_split_equal = 12 * gy + 6 * gd_map[26] + 30 * gd_map[32]

    return {
        "seqlen": t,
        "dense_bytes": dense_total,
        "static_dyadic_nodes": dyadic_frontier_live_nodes_v80(t),
        "static_dyadic_group_bytes": gy,
        "static_dyadic_layer_bytes": 2 * gy,
        "design_d_group_bytes": {str(w): b for w, b in gd_map.items()},
        "design_d_layer_bytes": {str(w): 2 * b for w, b in gd_map.items()},
        "d18_bytes": d18,
        "d18_ratio": dense_total / float(d18),
        "d16_bytes": d16,
        "d16_ratio": dense_total / float(d16),
        "d12_bytes": d12,
        "d12_ratio": dense_total / float(d12),
        "d18_split_equal_bytes": d18_split_equal,
        "adaptive_levels": lvls,
        "adaptive_slots": adaptive_tree_slots_v80(t, lvls),
        "adaptive_1group_bytes": ad_1g,
        "adaptive_2group_bytes": ad_2g,
        "r2_unrestricted_adaptive_12g_36w64_bytes": r2_adaptive_full,
        "r2_unrestricted_adaptive_ratio": dense_total / float(r2_adaptive_full),
        "bounded_cap1024_1group_bytes": bnd_1g,
        "bounded_4g_44w64_bytes": bounded_high_comp,
        "bounded_4g_44w64_ratio": dense_total / float(bounded_high_comp),
        "high_compression_30x_cap_bytes": dense_total // 30,
    }


def compute_group_storage_bytes_v80(
    op_mode: GroupOperatorModeV80,
    seqlen: int,
    *,
    window_size: int = 32,
    sink_tokens: int = 4,
    page_size: int = 16,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    archive_capacity: int = 1024,
) -> int:
    """Exact geometry-faithful persistent storage bytes for one KV group under ``op_mode`` (``B01``)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=0)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    if op_mode == "exact":
        return 2 * d * 2 * t
    if op_mode == "static_dyadic":
        return static_dyadic_group_bytes_v80(
            t, window_size=window_size, sink_tokens=sink_tokens, page_size=page_size, head_dim=d
        )
    if op_mode == "adaptive_full":
        return adaptive_full_bytes_v80(
            t, 1, page_size=page_size, window_size=window_size, sink_tokens=sink_tokens, head_dim=d
        )
    if op_mode == "adaptive_bounded":
        return adaptive_bounded_group_bytes_v80(
            archive_capacity, page_size=page_size, window_size=window_size, sink_tokens=sink_tokens, head_dim=d
        )
    if op_mode == "design_d":
        return design_d_group_bytes_v80(window_size, sink_tokens=sink_tokens, head_dim=d)
    raise ValueError(f"Unknown group operator mode: {op_mode!r}")


def plan_out_of_core_14b_residency_v80(
    *,
    model_params: int = QWEN25_14B_PARAMS_EXACT,
    d_model: int = QWEN25_14B_HIDDEN_DIM,
    n_layers: int = 48,
    n_cal_tokens: int = 4096,
    gpu_budget_bytes: int = 20 * (1024**3),
    weight_elem_bytes: int = 2,
    act_elem_bytes: int = 2,
    vocab_tile_bytes: int = 512 * (1024**2),
    scratch_bytes: int = 2 * (1024**3),
) -> dict[str, Any]:
    """Exact 2-slot Out-of-Core GPU residency & candidate-batching planner for Qwen2.5-14B (§2.12, ``#39``)."""
    p_tot = _validate_int_strict(model_params, "model_params", min_val=1)
    d = _validate_int_strict(d_model, "d_model", min_val=1)
    n_l = _validate_int_strict(n_layers, "n_layers", min_val=1)
    n_cal = _validate_int_strict(n_cal_tokens, "n_cal_tokens", min_val=1)
    b_gpu = _validate_int_strict(gpu_budget_bytes, "gpu_budget_bytes", min_val=1024**2)
    wb = _validate_int_strict(weight_elem_bytes, "weight_elem_bytes", min_val=1)
    ab = _validate_int_strict(act_elem_bytes, "act_elem_bytes", min_val=1)

    total_weight_bytes = p_tot * wb
    per_layer_weight_bytes = total_weight_bytes // n_l
    weight_slots_bytes = 4 * per_layer_weight_bytes
    frame_bytes = n_cal * d * ab
    act_frames_bytes = 4 * frame_bytes
    gram_bytes = n_cal * n_cal * 8
    fixed_bytes = weight_slots_bytes + act_frames_bytes + gram_bytes + vocab_tile_bytes + scratch_bytes
    headroom = max(0, b_gpu - fixed_bytes)
    per_cand_ws = max(1, 2 * frame_bytes)
    max_active_candidates = headroom // per_cand_ws
    return {
        "model_params": p_tot,
        "total_weight_bytes": total_weight_bytes,
        "exceeds_gpu_budget_resident": total_weight_bytes > b_gpu,
        "per_layer_weight_bytes": per_layer_weight_bytes,
        "weight_slots_4slot_bytes": weight_slots_bytes,
        "frame_bytes": frame_bytes,
        "dual_gram_fp64_bytes": gram_bytes,
        "fixed_residency_bytes": fixed_bytes,
        "gpu_budget_bytes": b_gpu,
        "fits_2slot_out_of_core": fixed_bytes <= b_gpu,
        "max_active_candidates": max_active_candidates,
        "use_dual_ridge_when_ffn_gt_n_cal": True,
    }


@dataclass(frozen=True)
class DenseToHybridRecipeConfigV80:
    """Immutable configuration for the Dense-to-Hybrid diagnostic & transpile compiler (§2.1)."""

    deployment_regime: DeploymentRegimeV80 = "static_frontier"
    anatomy_windows: tuple[int, ...] = _DEFAULT_ANATOMY_WINDOWS
    candidate_windows: tuple[int, ...] = _DEFAULT_CANDIDATE_WINDOWS
    candidate_ranks: tuple[int, ...] = (1, 2, 3)
    sink_tokens: int = 4
    page_size: int = 16
    adaptive_window: int = 256
    adaptive_extra_page_budget: int = 8
    bounded_archive_capacity: int = 1024
    query_tile: int = 64
    key_tile: int = 128
    vocab_chunk_size: int = 8192
    wy_chunk_size: int = 16
    key_norm_eps: float = 1e-6
    lambda_min: float = 2.0**-14
    lambda_max: float = math.log(2.0)
    beta_max: float = 1.5
    beta_grid: tuple[float, ...] = _DEFAULT_BETA_GRID
    eta_grid: tuple[float, ...] = _DEFAULT_ETA_GRID
    mu_grid: tuple[float, ...] = _DEFAULT_MU_GRID
    price_kl: float = 1.0
    price_retrieval: float = 4.0
    price_bytes: float = 1e-9
    top_risk_sites: int = 8
    seed: int = 20261219

    def __post_init__(self) -> None:
        if self.deployment_regime not in _VALID_DEPLOYMENT_REGIMES:
            raise ValueError(f"Invalid deployment_regime={self.deployment_regime!r}")
        _validate_int_strict(self.sink_tokens, "sink_tokens", min_val=0, max_val=256)
        _validate_int_strict(self.page_size, "page_size", min_val=2, max_val=1024)
        _validate_int_strict(self.adaptive_window, "adaptive_window", min_val=1, max_val=_MAX_SAFE_INT)
        _validate_int_strict(self.adaptive_extra_page_budget, "adaptive_extra_page_budget", min_val=0, max_val=1024)
        _validate_int_strict(
            self.bounded_archive_capacity, "bounded_archive_capacity", min_val=64, max_val=_MAX_SAFE_INT
        )
        _validate_int_strict(self.query_tile, "query_tile", min_val=1, max_val=4096)
        _validate_int_strict(self.key_tile, "key_tile", min_val=1, max_val=4096)
        _validate_int_strict(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=1_000_000)
        _validate_int_strict(self.wy_chunk_size, "wy_chunk_size", min_val=1, max_val=64)
        _validate_float_strict(self.key_norm_eps, "key_norm_eps", min_val=1e-12, max_val=1e-1)
        _validate_float_strict(self.lambda_min, "lambda_min", min_val=1e-12)
        _validate_float_strict(self.lambda_max, "lambda_max", min_val=self.lambda_min)
        _validate_float_strict(self.beta_max, "beta_max", min_val=0.0, max_val=2.0)
        _validate_float_strict(self.price_kl, "price_kl", min_val=1e-12)
        _validate_float_strict(self.price_retrieval, "price_retrieval", min_val=1e-12)
        _validate_float_strict(self.price_bytes, "price_bytes", min_val=1e-15)
        _validate_int_strict(self.top_risk_sites, "top_risk_sites", min_val=1, max_val=16)
        _validate_seed_strict(self.seed, "seed")
        if not self.anatomy_windows:
            raise ValueError("anatomy_windows must be nonempty")
        for w in self.anatomy_windows:
            _validate_int_strict(w, "anatomy_window", min_val=1, max_val=_MAX_SAFE_INT)
        if not self.candidate_windows:
            raise ValueError("candidate_windows must be nonempty")
        for w in self.candidate_windows:
            _validate_int_strict(w, "candidate_window", min_val=0, max_val=_MAX_SAFE_INT)
        if not self.candidate_ranks:
            raise ValueError("candidate_ranks must be nonempty")
        for p in self.candidate_ranks:
            _validate_int_strict(p, "candidate_rank", min_val=1, max_val=3)

    def config_hash(self) -> str:
        return hashlib.sha256(assert_strict_rfc8259_json_v80(asdict(self)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GroupRoutingSpecV80:
    """Single source of truth for ONE KV group's operator, window, write rank, & archive policy (``F2``)."""

    op_mode: GroupOperatorModeV80
    window_size: int = 32
    sink_tokens: int = 4
    write_rank: int = 1
    page_size: int = 16
    extra_page_budget: int = 8
    archive_capacity: int = 1024
    rotary_dim: int = 64

    def __post_init__(self) -> None:
        if self.op_mode not in _VALID_GROUP_OPS:
            raise ValueError(f"Invalid op_mode={self.op_mode!r}")
        _validate_int_strict(self.window_size, "window_size", min_val=0)
        _validate_int_strict(self.sink_tokens, "sink_tokens", min_val=0)
        _validate_int_strict(self.write_rank, "write_rank", min_val=1, max_val=3)
        _validate_int_strict(self.page_size, "page_size", min_val=2)
        if self.op_mode == "static_dyadic" and self.page_size <= 9:
            raise ValueError(f"static_dyadic (K=9) requires page_size >= 10 (got {self.page_size})")
        _validate_int_strict(self.extra_page_budget, "extra_page_budget", min_val=0)
        _validate_int_strict(self.archive_capacity, "archive_capacity", min_val=1)
        _validate_int_strict(self.rotary_dim, "rotary_dim", min_val=0)
