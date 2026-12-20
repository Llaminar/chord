# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unbounded exact best-first branch-and-bound diagnostic oracle."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import AdaptiveDyadicConfigV80, compute_adaptive_tree_layout_v80
from chord_v80.adaptive_retrieval.numerics import (
    _no_autocast_ctx,
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
)
from chord_v80.adaptive_retrieval.scoring import (
    score_envelopes_device_v80,
)
from chord_v80.adaptive_retrieval.tree import build_adaptive_envelope_tree_v80


def adaptive_best_first_diagnostic_oracle_v80(
    q_row: Tensor,
    k_seq: Tensor,
    v_seq: Tensor,
    cfg: AdaptiveDyadicConfigV80,
) -> dict[str, Any]:
    """Single-query exact best-first branch-and-bound diagnostic oracle (`B07` hardened, non-timed)."""
    import heapq

    t_len, d_k = int(k_seq.size(0)), int(k_seq.size(1))
    dev = q_row.device
    k4 = k_seq.view(1, t_len, 1, d_k).to(dtype=torch.float64)
    v4 = v_seq.view(1, t_len, 1, int(v_seq.size(1))).to(dtype=torch.float64)
    seg_s = torch.zeros((1, t_len), device=dev, dtype=torch.int64)
    seg_e = torch.full((1, t_len), t_len, device=dev, dtype=torch.int64)
    lay = compute_adaptive_tree_layout_v80(t_len, cfg)
    tree = build_adaptive_envelope_tree_v80(k4, v4, seg_s, seg_e, cfg, lay)

    h_sinks = min(cfg.sink_tokens, max(0, t_len - cfg.window_size))
    n_pages = max(0, t_len - cfg.window_size - cfg.sink_tokens) // cfg.page_size
    rem_end = h_sinks + n_pages * cfg.page_size

    qf = q_row.to(dtype=torch.float64)
    kf = k_seq.to(dtype=torch.float64)
    vf = v_seq.to(dtype=torch.float64)
    inputs_finite = bool(
        torch.isfinite(qf).all().item() and torch.isfinite(kf).all().item() and torch.isfinite(vf).all().item()
    )
    c_dot, _, tiny_pad = _rounding_consts(torch.float64, d_k)

    with _no_autocast_ctx(dev):
        exact_scores = torch.matmul(kf, qf)
        abs_scores = torch.matmul(kf.abs(), qf.abs())
        score_err = c_dot * abs_scores + tiny_pad
        score_lb = exact_scores - score_err
        score_ub = exact_scores + score_err

    if not inputs_finite or not bool(torch.isfinite(exact_scores).all().item()):
        return {
            "true_argmax": -1,
            "true_max": None,
            "found_tok": -1,
            "found_max": None,
            "exact_argmax_recovered": False,
            "strict_certified": False,
            "inputs_finite": False,
            "max_remaining_closed_u": None,
            "splits": 0,
            "pages_opened": 0,
            "total_remote_pages": n_pages,
        }

    true_argmax = int(exact_scores.argmax().item())
    true_max = float(exact_scores[true_argmax].item())

    evaluated_idx = list(range(0, h_sinks)) + list(range(rem_end, t_len))
    best_exact = max((float(exact_scores[i].item()) for i in evaluated_idx), default=float("-inf"))
    best_exact_lb = max((float(score_lb[i].item()) for i in evaluated_idx), default=float("-inf"))
    best_tok = max(evaluated_idx, key=lambda i: float(exact_scores[i].item())) if evaluated_idx else -1

    q_grp = qf.view(1, 1, 1, 1, d_k)
    q_norm_ub = _safe_l2_norm_ub(q_grp, dim=-1).to(dtype=torch.float64)
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (tree.node_pair_rho is not None) and (rot_eff >= 2)
    q_pnorm_ub = _rotary_pair_norms_ub(q_grp, rot_eff, cfg.rope_layout).to(dtype=torch.float64) if use_pair else None

    def _bound_node(slot: int, p_l: float, p_u: float) -> tuple[float, float]:
        fi = torch.full((1, 1, 1, 1, 1), slot, device=dev, dtype=torch.int64)
        fv = torch.ones((1, 1, 1, 1, 1), device=dev, dtype=torch.bool)
        pl_t = torch.full((1, 1, 1, 1, 1), p_l, device=dev, dtype=torch.float64)
        pu_t = torch.full((1, 1, 1, 1, 1), p_u, device=dev, dtype=torch.float64)
        u_t, l_t, _, _, _ = score_envelopes_device_v80(q_grp, q_norm_ub, q_pnorm_ub, tree, fi, fv, pl_t, pu_t)
        return float(l_t.item()), float(u_t.item())

    pq: list[tuple[float, int, int, int, int, float, float]] = []
    max_rejected_u = float("-inf")
    n_cur = n_pages
    for lvl in range(lay.n_levels):
        w_blk = lay.level_widths[lvl]
        off = lay.level_offsets[lvl]
        n_older = max(0, n_cur - 2) // 2
        k_keep = n_cur - 2 * n_older
        for r in range(k_keep):
            a_start = h_sinks + (2 * n_older + r) * w_blk
            sl = off + (a_start // w_blk)
            nl, nu = _bound_node(sl, float("-inf"), float("inf"))
            heapq.heappush(pq, (-nu, 0 if lvl > 0 else 1, a_start, lvl, sl, nl, nu))
        n_cur = n_older

    splits = 0
    pages_opened = 0
    while pq and (-pq[0][0]) >= best_exact_lb:
        _neg_u, _is_leaf, a_start, lvl, sl, nl, nu = heapq.heappop(pq)
        if lvl > 0:
            splits += 1
            ls = int(tree.node_left_child[0, sl].item())
            rs = int(tree.node_right_child[0, sl].item())
            la = int(tree.node_start[0, ls].item())
            ra = int(tree.node_start[0, rs].item())
            for cs, ca in ((ls, la), (rs, ra)):
                cl, cu = _bound_node(cs, nl, nu)
                if cu >= best_exact_lb:
                    heapq.heappush(pq, (-cu, 0 if (lvl - 1) > 0 else 1, ca, lvl - 1, cs, cl, cu))
                else:
                    # Track rejected children's upper bounds cleanly (`B07`)!
                    if cu > max_rejected_u:
                        max_rejected_u = cu
        else:
            pages_opened += 1
            for i in range(a_start, a_start + cfg.page_size):
                si_val = float(exact_scores[i].item())
                si_lb = float(score_lb[i].item())
                evaluated_idx.append(i)
                if si_val > best_exact:
                    best_exact = si_val
                    best_tok = i
                if si_lb > best_exact_lb:
                    best_exact_lb = si_lb

    pq_top_u = (-pq[0][0]) if pq else float("-inf")
    max_rem_u = max(max_rejected_u, pq_top_u)
    # Symmetric interval separation guard against FP64 catastrophic cancellation (`R2-03`, `R3-03`):
    # `best_tok` is strictly certified ONLY if `score_lb[best_tok]` strictly exceeds EVERY
    # competing evaluated token's upper bound `score_ub[j]` AND every remaining closed upper bound!
    best_tok_lb = float(score_lb[best_tok].item()) if best_tok >= 0 else float("-inf")
    eval_uncertain_flip = (not math.isfinite(best_tok_lb)) or any(
        float(score_ub[j].item()) >= best_tok_lb for j in evaluated_idx if j != best_tok
    )
    strict_cert = math.isfinite(best_tok_lb) and (max_rem_u < best_tok_lb) and (not eval_uncertain_flip)
    return {
        "true_argmax": true_argmax,
        "true_max": true_max,
        "found_tok": best_tok,
        "found_max": best_exact,
        "exact_argmax_recovered": (not eval_uncertain_flip) and abs(best_exact - true_max) <= 1e-12,
        "strict_certified": strict_cert,
        "inputs_finite": True,
        "max_remaining_closed_u": max_rem_u if math.isfinite(max_rem_u) else None,
        "splits": splits,
        "pages_opened": pages_opened,
        "total_remote_pages": n_pages,
    }
