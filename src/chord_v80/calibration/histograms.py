# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU masked vocabulary/behavioral histograms, mass ratios, and tiled floor KL."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import torch
from torch import Tensor

from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITIONS_V80,
    _canonicalize_device_v80,
    _check_int,
)
from chord_v80.calibration.types import CalibrationTokenBatchV80


@torch.no_grad()
def relative_mass_ratio_v80(target: Tensor, cal: Tensor) -> Tensor:
    """Pure-GPU exact relative support ratio `w_j / v_j` (`§4.6.3`, `massIff`):
    - `cal > 0`: `target / cal`
    - `cal == 0` and `target > 0`: `+inf` (explicit zero-support violation; ZERO pseudocounts!)
    - `cal == 0` and `target == 0`: `0.0`."""
    t64 = target.to(dtype=torch.float64)
    c64 = cal.to(dtype=torch.float64)
    positive = c64 > 0.0
    safe_cal = torch.where(positive, c64, torch.ones_like(c64))
    ratio = t64 / safe_cal
    return torch.where(
        positive,
        ratio,
        torch.where(
            t64 > 0.0,
            torch.full_like(ratio, torch.inf),
            torch.zeros_like(ratio),
        ),
    )


@torch.no_grad()
def accumulate_masked_histograms_gpu_v80(
    batches: Sequence[CalibrationTokenBatchV80],
    taxonomy: mv80.VocabTaxonomyV80,
    *,
    n_cells: int,
    n_behaviors: int,
    device: torch.device,
) -> dict[str, Tensor]:
    """Pure-GPU `scatter_add_` accumulation of token exposure counts across vocabulary clusters,
    scripts, frequency deciles, 60 joint groups, primary calibration cells, behavioral states,
    AND actual `(prev, next)` behavioral transitions (`B10`).
    Strictly ZERO `nonzero`, ZERO `bincount`, ZERO boolean indexing, ZERO host syncs (`#666`)."""
    dev = _canonicalize_device_v80(device)
    n_clusters = int(taxonomy.n_clusters)
    n_scripts = len(taxonomy.script_names)
    v_size = int(taxonomy.vocab_size)
    n_trans = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)

    _INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    for t_nm, t_val in (
        ("taxonomy.cluster_id", taxonomy.cluster_id),
        ("taxonomy.script_id", taxonomy.script_id),
        ("taxonomy.frequency_bin", taxonomy.frequency_bin),
        ("taxonomy.joint_group_id", taxonomy.joint_group_id),
    ):
        if t_val.dtype not in _INT_DTYPES:
            raise ValueError(f"{t_nm} must have integer dtype, got {t_val.dtype}")
    cl_map = taxonomy.cluster_id.to(device=dev, dtype=torch.int64)
    sc_map = taxonomy.script_id.to(device=dev, dtype=torch.int64)
    fr_map = taxonomy.frequency_bin.to(device=dev, dtype=torch.int64)
    jg_map = taxonomy.joint_group_id.to(device=dev, dtype=torch.int64)

    # Pure-device flattened [n_behaviors * n_behaviors] canonical transition LUT (0 lift_fresh!)
    state_to_idx = {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}
    trans_lut_flat = torch.full((n_behaviors * n_behaviors,), -1, device=dev, dtype=torch.int64)
    for t_idx, (src_nm, dst_nm) in enumerate(CANONICAL_BEHAVIOR_TRANSITIONS_V80):
        s_i = state_to_idx[src_nm]
        d_i = state_to_idx[dst_nm]
        if s_i < n_behaviors and d_i < n_behaviors:
            pos = s_i * n_behaviors + d_i
            trans_lut_flat[pos : pos + 1].fill_(t_idx)

    cluster_counts = torch.zeros((n_clusters,), device=dev, dtype=torch.int64)
    script_counts = torch.zeros((n_scripts,), device=dev, dtype=torch.int64)
    decile_counts = torch.zeros((10,), device=dev, dtype=torch.int64)
    joint_counts = torch.zeros((n_scripts * 10,), device=dev, dtype=torch.int64)
    cell_counts = torch.zeros((n_cells,), device=dev, dtype=torch.int64)
    behavior_counts = torch.zeros((n_behaviors,), device=dev, dtype=torch.int64)
    transition_counts = torch.zeros((n_trans,), device=dev, dtype=torch.int64)
    total_tokens = torch.zeros((), device=dev, dtype=torch.int64)
    total_transitions = torch.zeros((), device=dev, dtype=torch.int64)
    ids_ok = (
        (cl_map >= 0).all()
        & (cl_map < n_clusters).all()
        & (sc_map >= 0).all()
        & (sc_map < n_scripts).all()
        & (fr_map >= 0).all()
        & (fr_map < 10).all()
        & (jg_map >= 0).all()
        & (jg_map < n_scripts * 10).all()
    )

    for b in batches:
        ids = b.input_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        mask = b.attention_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        w_int = mask.to(dtype=torch.int64)
        c_ids = b.cell_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        bh_2d = b.behavior_ids.to(device=dev, dtype=torch.int64)
        bh_ids = bh_2d.reshape(-1)

        in_range = (
            ((~mask) | ((ids >= 0) & (ids < v_size))).all()
            & ((~mask) | ((c_ids >= 0) & (c_ids < n_cells))).all()
            & ((~mask) | ((bh_ids >= 0) & (bh_ids < n_behaviors))).all()
        )
        ids_ok = ids_ok & in_range

        safe_ids = ids.clamp(0, v_size - 1)
        safe_c = c_ids.clamp(0, n_cells - 1)
        safe_bh = bh_ids.clamp(0, n_behaviors - 1)

        cluster_counts.scatter_add_(0, cl_map.index_select(0, safe_ids).clamp(0, n_clusters - 1), w_int)
        script_counts.scatter_add_(0, sc_map.index_select(0, safe_ids).clamp(0, n_scripts - 1), w_int)
        decile_counts.scatter_add_(0, fr_map.index_select(0, safe_ids).clamp(0, 9), w_int)
        joint_counts.scatter_add_(0, jg_map.index_select(0, safe_ids).clamp(0, n_scripts * 10 - 1), w_int)
        cell_counts.scatter_add_(0, safe_c, w_int)
        behavior_counts.scatter_add_(0, safe_bh, w_int)
        total_tokens = total_tokens + w_int.sum()

        # Actual `(prev, next)` behavioral transitions along valid same-doc edges (`score_mask`, `B10`)!
        if int(bh_2d.shape[1]) >= 2:
            sm_2d = b.score_mask.to(device=dev, dtype=torch.bool)
            prev_b = bh_2d[:, :-1].clamp(0, n_behaviors - 1)
            next_b = bh_2d[:, 1:].clamp(0, n_behaviors - 1)
            flat_pair = (prev_b * n_behaviors + next_b).reshape(-1)
            t_id = trans_lut_flat.index_select(0, flat_pair)
            t_valid = sm_2d.reshape(-1) & (t_id >= 0)
            t_w = t_valid.to(dtype=torch.int64)
            transition_counts.scatter_add_(0, t_id.clamp(0, n_trans - 1), t_w)
            total_transitions = total_transitions + t_w.sum()

    denom = total_tokens.to(dtype=torch.float64).clamp_min(1.0)
    has_tok = total_tokens > 0
    cluster_mass = torch.where(
        has_tok,
        cluster_counts.to(dtype=torch.float64) / denom,
        torch.zeros((n_clusters,), device=dev, dtype=torch.float64),
    )
    behavior_mass = torch.where(
        has_tok,
        behavior_counts.to(dtype=torch.float64) / denom,
        torch.zeros((n_behaviors,), device=dev, dtype=torch.float64),
    )
    cell_mass = torch.where(
        has_tok, cell_counts.to(dtype=torch.float64) / denom, torch.zeros((n_cells,), device=dev, dtype=torch.float64)
    )
    t_denom = total_transitions.to(dtype=torch.float64).clamp_min(1.0)
    has_tr = total_transitions > 0
    transition_mass = torch.where(
        has_tr,
        transition_counts.to(dtype=torch.float64) / t_denom,
        torch.zeros((n_trans,), device=dev, dtype=torch.float64),
    )

    return {
        "cluster_counts": cluster_counts,
        "script_counts": script_counts,
        "decile_counts": decile_counts,
        "joint_counts": joint_counts,
        "cell_counts": cell_counts,
        "behavior_counts": behavior_counts,
        "transition_counts": transition_counts,
        "total_tokens": total_tokens,
        "total_transitions": total_transitions,
        "cluster_mass": cluster_mass,
        "behavior_mass": behavior_mass,
        "transition_mass": transition_mass,
        "cell_mass": cell_mass,
        "ids_ok": ids_ok,
    }


@torch.no_grad()
def evaluate_student_prob_floors_tiled_v80(
    teacher_logits_tile_fn: Callable[[int, int], Tensor],
    student_logits_tile_fn: Callable[[int, int], Tensor],
    cluster_id: Tensor,
    prob_floors: Tensor,
    *,
    n_obs: int,
    vocab_size: int,
    vocab_chunk_size: int,
    valid_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Pure-GPU two-pass tiled evaluation of:
      1. Student tokenwise probability floors `log S_{ti} >= log beta_{F(i)}` (`floorBregman`, `floorKL`),
      2. Cluster-summed `u_{tj} = sum_{i in C_j} (P_{ti} - S_{ti})^2` and `sum_j u_{tj} / beta_j`,
      3. Direct nonnegative Bregman KL `sum_i [p_i (log p_i - log q_i) - p_i + q_i]`,
      4. Perturbation diameter `R_t = max_i(z^S - z^T) - min_i(z^S - z^T)` and teacher top-2 margin (`greedyWinner`).
    Strictly `< vocab_size` tiles (`0` `[M, V]` allocs, `0` host syncs!)."""
    dev = cluster_id.device
    v_size = _check_int(vocab_size, "vocab_size", min_val=2)
    m_obs = _check_int(n_obs, "n_obs", min_val=1)
    eff_v = min(_check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1), v_size - 1)
    if cluster_id.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"cluster_id must have strict integer dtype (not float/bool), got {cluster_id.dtype}")
    n_clusters = int(prob_floors.numel())
    pf64 = prob_floors.to(device=dev, dtype=torch.float64)
    cl_map = cluster_id.to(device=dev, dtype=torch.int64)

    if valid_mask is None:
        vm = torch.ones((m_obs,), device=dev, dtype=torch.bool)
    else:
        vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(m_obs)
    vf = vm.to(dtype=torch.float64)

    # Check Eq. (1.7) feasibility & cluster_id bounds on device (NEVER silently clamp OOB clusters, `B08`!)
    if int(cl_map.numel()) != v_size:
        raise ValueError(f"cluster_id length ({int(cl_map.numel())}) != vocab_size ({v_size})")
    cl_in_range = (cl_map >= 0).all() & (cl_map < n_clusters).all()
    cl_sizes = torch.zeros((n_clusters,), device=dev, dtype=torch.float64)
    cl_sizes.scatter_add_(0, cl_map.clamp(0, n_clusters - 1), torch.ones((v_size,), device=dev, dtype=torch.float64))
    floors_feasible = (
        cl_in_range & torch.isfinite(pf64).all() & (pf64 > 0.0).all() & ((cl_sizes * pf64).sum() <= 1.0 + 1e-12)
    )
    safe_pf = torch.where(pf64 > 0.0, pf64, torch.ones_like(pf64))
    log_pf = torch.log(safe_pf)

    # Pass 1: streaming centered `(max, sum_exp)`, perturbation diameter `R`, & teacher top-2 margin
    zt_max = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    zt_sum = torch.zeros((m_obs,), device=dev, dtype=torch.float64)
    zs_max = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    zs_sum = torch.zeros((m_obs,), device=dev, dtype=torch.float64)
    diff_max = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    diff_min = torch.full((m_obs,), torch.inf, device=dev, dtype=torch.float64)
    top1_t = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    top2_t = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    arg1_t = torch.full((m_obs,), v_size, device=dev, dtype=torch.int64)
    top1_s = torch.full((m_obs,), -torch.inf, device=dev, dtype=torch.float64)
    arg1_s = torch.full((m_obs,), v_size, device=dev, dtype=torch.int64)
    num_ok = cl_in_range.clone()

    for v0 in range(0, v_size, eff_v):
        v1 = min(v0 + eff_v, v_size)
        zt = teacher_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        zs = student_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        num_ok = num_ok & torch.isfinite(zt).all() & torch.isfinite(zs).all()
        zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
        zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))

        tm = zt_s.amax(dim=-1)
        nm_t = torch.maximum(zt_max, tm)
        os_t = torch.where(torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max))
        zt_sum = zt_sum * os_t + torch.exp(zt_s - nm_t.unsqueeze(-1)).sum(dim=-1)
        zt_max = nm_t

        sm = zs_s.amax(dim=-1)
        nm_s = torch.maximum(zs_max, sm)
        os_s = torch.where(torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max))
        zs_sum = zs_sum * os_s + torch.exp(zs_s - nm_s.unsqueeze(-1)).sum(dim=-1)
        zs_max = nm_s

        dz = zs_s - zt_s
        diff_max = torch.maximum(diff_max, dz.amax(dim=-1))
        diff_min = torch.minimum(diff_min, dz.amin(dim=-1))

        # Exact smallest-ID top-1 & top-2 tracking across tiles
        gids = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
        v_fill = torch.full((1, v1 - v0), v_size, device=dev, dtype=torch.int64)
        t_gid = torch.where(zt_s == tm.unsqueeze(-1), gids, v_fill).amin(dim=-1)
        # Second-best inside current tile (masking out only the exact winning index)
        is_tile_best = gids == t_gid.unsqueeze(-1)
        zt_wo = torch.where(is_tile_best, torch.full_like(zt_s, -torch.inf), zt_s)
        t_sec_tile = zt_wo.amax(dim=-1)
        better_t = (tm > top1_t) | ((tm == top1_t) & (t_gid < arg1_t))
        new_top2_t = torch.where(better_t, torch.maximum(top1_t, t_sec_tile), torch.maximum(top2_t, tm))
        top1_t = torch.where(better_t, tm, top1_t)
        arg1_t = torch.where(better_t, t_gid, arg1_t)
        top2_t = new_top2_t

        s_gid = torch.where(zs_s == sm.unsqueeze(-1), gids, v_fill).amin(dim=-1)
        better_s = (sm > top1_s) | ((sm == top1_s) & (s_gid < arg1_s))
        top1_s = torch.where(better_s, sm, top1_s)
        arg1_s = torch.where(better_s, s_gid, arg1_s)

    lse_t = torch.log(zt_sum.clamp_min(1e-300))
    lse_s = torch.log(zs_sum.clamp_min(1e-300))
    pert_diam = (diff_max - diff_min).clamp_min(0.0)
    teacher_margin = (top1_t - top2_t).clamp_min(0.0)
    greedy_match = arg1_t == arg1_s

    # Pass 2: direct Bregman KL, cluster squared-error `u_{tj}`, & per-cluster min `log S_{ti}`
    direct_kl_obs = torch.zeros((m_obs,), device=dev, dtype=torch.float64)
    u_obs_cl = torch.zeros((m_obs, n_clusters), device=dev, dtype=torch.float64)
    min_log_s_cl = torch.full((n_clusters,), torch.inf, device=dev, dtype=torch.float64)

    for v0 in range(0, v_size, eff_v):
        v1 = min(v0 + eff_v, v_size)
        zt = teacher_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        zs = student_logits_tile_fn(v0, v1).to(device=dev, dtype=torch.float64)
        # Check finiteness on Pass 2 as well so Pass-2 NaNs NEVER certify `probability_floor_ok=True` (`B08`)!
        num_ok = num_ok & torch.isfinite(zt).all() & torch.isfinite(zs).all()
        zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
        zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))

        lp = (zt_s - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
        lq = (zs_s - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
        p = torch.exp(lp)
        q = torch.exp(lq)
        x = lq - lp
        small = x.abs() <= 16.0
        breg = torch.where(small, p * (torch.expm1(x.clamp(-16.0, 16.0)) - x), p * (lp - lq) - p + q)
        direct_kl_obs = direct_kl_obs + breg.sum(dim=-1)

        cl_tile = cl_map[v0:v1].clamp(0, n_clusters - 1)
        sq_diff = (p - q).square()  # [M, tile]
        u_obs_cl.scatter_add_(1, cl_tile.unsqueeze(0).expand(m_obs, v1 - v0), sq_diff)

        # Min student log-prob over valid observations for each token in tile, then scatter-amin into cluster
        lq_masked = torch.where(vm.unsqueeze(-1), lq, torch.full_like(lq, torch.inf))
        tok_min_lq = lq_masked.amin(dim=0)  # [tile]
        min_log_s_cl.scatter_reduce_(0, cl_tile, tok_min_lq, reduce="amin", include_self=True)

    has_valid = vm.any()
    floor_check_per_cl = torch.where(
        cl_sizes > 0.0,
        min_log_s_cl >= log_pf - 1e-12,
        torch.ones_like(cl_sizes, dtype=torch.bool),
    )
    prob_floor_ok = num_ok & floors_feasible & has_valid & floor_check_per_cl.all()
    floor_kl_bound_obs = (u_obs_cl / safe_pf.unsqueeze(0)).sum(dim=-1)
    v_cnt = vf.sum().clamp_min(1.0)
    mean_direct_kl = (direct_kl_obs * vf).sum() / v_cnt
    mean_floor_bound = torch.where(
        prob_floor_ok,
        (floor_kl_bound_obs * vf).sum() / v_cnt,
        torch.full((), torch.inf, device=dev, dtype=torch.float64),
    )

    return {
        "probability_floor_ok": prob_floor_ok,
        "floors_feasible": floors_feasible,
        "min_log_student_per_cluster": min_log_s_cl,
        "cluster_sq_error": u_obs_cl,
        "floor_kl_bound_per_obs": floor_kl_bound_obs,
        "mean_floor_kl_bound": mean_floor_bound,
        "direct_bregman_kl_per_obs": direct_kl_obs,
        "mean_direct_bregman_kl": mean_direct_kl,
        "perturbation_diameter": pert_diam,
        "teacher_margin": teacher_margin,
        "greedy_match": greedy_match,
        "numerical_ok": num_ok,
    }
