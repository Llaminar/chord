# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Conservative envelope scoring, stable lexicographic top-w selection, and online softmax merge."""

from __future__ import annotations

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import AdaptiveDyadicConfigV80, AdaptiveTreeLayoutV80
from chord_v80.adaptive_retrieval.numerics import (
    _no_autocast_ctx,
    _rounding_consts,
)
from chord_v80.adaptive_retrieval.tree import AdaptiveEnvelopeTreeV80


def _gather_kv_node_vec(node_x: Tensor, f_idx: Tensor) -> Tensor:
    bsz, h_kv, g_rep, q_len, c_f = f_idx.shape
    dim = int(node_x.size(-1))
    flat_idx = f_idx.reshape(bsz, h_kv, g_rep * q_len * c_f, 1).expand(bsz, h_kv, g_rep * q_len * c_f, dim)
    return node_x.gather(2, flat_idx).reshape(bsz, h_kv, g_rep, q_len, c_f, dim)


def _gather_kv_node_scalar(node_s: Tensor, f_idx: Tensor) -> Tensor:
    bsz, h_kv, g_rep, q_len, c_f = f_idx.shape
    flat_idx = f_idx.reshape(bsz, h_kv, g_rep * q_len * c_f)
    return node_s.gather(2, flat_idx).reshape(bsz, h_kv, g_rep, q_len, c_f)


def score_envelopes_device_v80(
    q_grp: Tensor,
    q_norm_ub: Tensor,
    q_pair_norm_ub: Tensor | None,
    tree: AdaptiveEnvelopeTreeV80,
    f_idx: Tensor,
    f_vis: Tensor,
    parent_l: Tensor | None,
    parent_u: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Evaluate conservative outward-rounded `(L, U, mean_dot, mean_v, valid_fin)` (`B02`, `B03`, `R2-02`, `#666` pure).

    Every upper bound `U` and lower bound `L` includes Higham dot-product / outward norm rounding
    envelopes with autocast explicitly disabled so neither BF16 autocast, downward `sqrt` rounding,
    nor catastrophic cancellation can EVER produce `U < exact_max` or false strict certification!
    """
    with _no_autocast_ctx(q_grp.device):
        cfg = tree.cfg
        work_dt = q_grp.dtype
        d_k = int(q_grp.size(-1))
        c_dot, c_norm_mul, tiny_pad = _rounding_consts(work_dt, d_k)
        rot_eff = min(cfg.rotary_dim, d_k)

        lo_f = _gather_kv_node_vec(tree.node_lo, f_idx).to(dtype=work_dt)
        hi_f = _gather_kv_node_vec(tree.node_hi, f_idx).to(dtype=work_dt)
        mk_f = _gather_kv_node_vec(tree.node_mean_k, f_idx)
        mv_f = _gather_kv_node_vec(tree.node_mean_v, f_idx)
        fin_f = _gather_kv_node_scalar(tree.node_fin, f_idx)
        q_fin = torch.isfinite(q_grp).all(dim=-1, keepdim=True)
        slot_fin = fin_f & q_fin

        q_exp = q_grp.unsqueeze(-2)
        q_abs = q_exp.abs()
        prod_lo = q_exp * lo_f
        prod_hi = q_exp * hi_f
        elem_u = torch.maximum(prod_lo, prod_hi)
        elem_l = torch.minimum(prod_lo, prod_hi)
        elem_abs = q_abs * torch.maximum(lo_f.abs(), hi_f.abs())
        box_err = c_dot * elem_abs.sum(dim=-1) + tiny_pad

        if (
            cfg.envelope_mode == "box_ball_pair"
            and tree.node_pair_rho is not None
            and q_pair_norm_ub is not None
            and rot_eff >= 2
        ):
            half_r = rot_eff // 2
            rho_f = _gather_kv_node_vec(tree.node_pair_rho, f_idx)
            circ_u = q_pair_norm_ub.unsqueeze(-2) * rho_f * c_norm_mul + tiny_pad
            if cfg.rope_layout == "split_half":
                pbox_u = elem_u[..., :half_r] + elem_u[..., half_r:rot_eff]
                pbox_l = elem_l[..., :half_r] + elem_l[..., half_r:rot_eff]
                pabs = elem_abs[..., :half_r] + elem_abs[..., half_r:rot_eff]
            else:
                pbox_u = elem_u[..., 0:rot_eff:2] + elem_u[..., 1:rot_eff:2]
                pbox_l = elem_l[..., 0:rot_eff:2] + elem_l[..., 1:rot_eff:2]
                pabs = elem_abs[..., 0:rot_eff:2] + elem_abs[..., 1:rot_eff:2]
            pbox_err = c_dot * pabs + tiny_pad
            pbox_u_out = pbox_u + pbox_err
            pbox_l_out = pbox_l - pbox_err
            rot_term_u = torch.minimum(pbox_u_out, circ_u)
            rot_term_l = torch.maximum(pbox_l_out, -circ_u)
            rot_err = c_dot * torch.maximum(rot_term_u.abs(), rot_term_l.abs()).sum(dim=-1) + tiny_pad
            rot_u = rot_term_u.sum(dim=-1) + rot_err
            rot_l = rot_term_l.sum(dim=-1) - rot_err
            if rot_eff < d_k:
                nope_abs = elem_abs[..., rot_eff:].sum(dim=-1)
                nope_err = c_dot * nope_abs + tiny_pad
                u_box = rot_u + elem_u[..., rot_eff:].sum(dim=-1) + nope_err + c_dot * (rot_u.abs() + nope_abs)
                l_box = rot_l + elem_l[..., rot_eff:].sum(dim=-1) - nope_err - c_dot * (rot_l.abs() + nope_abs)
            else:
                u_box = rot_u
                l_box = rot_l
        else:
            u_box = elem_u.sum(dim=-1) + box_err
            l_box = elem_l.sum(dim=-1) - box_err

        mean_dot = (q_exp * mk_f).sum(dim=-1)
        mean_err = c_dot * (q_abs * mk_f.abs()).sum(dim=-1) + tiny_pad

        if cfg.envelope_mode in ("box_ball", "box_ball_pair"):
            rad_f = _gather_kv_node_scalar(tree.node_rad, f_idx)
            q_rad = q_norm_ub.unsqueeze(-1) * rad_f * c_norm_mul + tiny_pad
            u_ball = (mean_dot + mean_err) + q_rad + tiny_pad
            l_ball = (mean_dot - mean_err) - q_rad - tiny_pad
            u_comb = torch.minimum(u_box, u_ball)
            l_comb = torch.maximum(l_box, l_ball)
        else:
            u_comb = u_box
            l_comb = l_box

        if parent_u is not None:
            u_comb = torch.minimum(u_comb, parent_u)
        if parent_l is not None:
            l_comb = torch.maximum(l_comb, parent_l)

        l_comb = torch.minimum(l_comb, u_comb)

        neg_inf = torch.full_like(u_comb, float("-inf"))
        pos_inf = torch.full_like(u_comb, float("inf"))
        fin_ok = slot_fin & torch.isfinite(u_comb) & torch.isfinite(l_comb) & torch.isfinite(mean_dot)
        u_out = torch.where(f_vis, torch.where(fin_ok, u_comb, pos_inf), neg_inf)
        l_out = torch.where(f_vis, torch.where(fin_ok, l_comb, neg_inf), pos_inf)
        return u_out, l_out, mean_dot, mv_f, fin_ok


def stable_select_topw_device_v80(
    scores: Tensor,
    tie_key: Tensor,
    eligible: Tensor,
    quota: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic stable selection of up to `quota` eligible frontier slots (`O(C_f log C_f)`, `#666` pure).

    Orders strictly by `(eligible desc, scores desc, tie_key asc)` using two static-shape stable sorts.
    Note on complexity (`B11`): per-level selection runs in `O(C_f log C_f)` for frontier width
    `C_f <= 2*w_{j+1} + 3`, which is `O(log T)` for fixed `B_open` and `O(log T + B_open log B_open)`
    for growing `B_open`.
    """
    c_f = int(scores.size(-1))
    lead_shape = scores.shape[:-1]
    dev = scores.device
    if quota <= 0 or c_f == 0:
        empty_idx = torch.zeros((*lead_shape, 0), device=dev, dtype=torch.int64)
        empty_val = torch.zeros((*lead_shape, 0), device=dev, dtype=torch.bool)
        return torch.zeros_like(eligible), empty_idx, empty_val

    sc_norm = torch.where(scores == 0.0, torch.zeros_like(scores), scores)
    sc_elig = torch.where(eligible, sc_norm, torch.full_like(sc_norm, float("-inf")))
    big_key = torch.full_like(tie_key, (1 << 62) - 1)
    tk_elig = torch.where(eligible, tie_key, big_key)

    ord1 = torch.argsort(tk_elig, dim=-1, descending=False, stable=True)
    sc1 = sc_elig.gather(-1, ord1)
    el1 = eligible.gather(-1, ord1)
    ord2 = torch.argsort(sc1, dim=-1, descending=True, stable=True)
    perm = ord1.gather(-1, ord2)
    el_sorted = el1.gather(-1, ord2)

    k_take = min(quota, c_f)
    chosen_slots = perm[..., :k_take]
    chosen_valid = el_sorted[..., :k_take]

    rank_pos = torch.arange(c_f, device=dev, dtype=torch.int64).view((1,) * len(lead_shape) + (c_f,))
    sel_sorted = el_sorted & (rank_pos < quota)
    selected_mask = torch.zeros_like(eligible)
    selected_mask.scatter_(-1, perm, sel_sorted)

    if k_take < quota:
        pad_n = quota - k_take
        pad_idx = torch.zeros((*lead_shape, pad_n), device=dev, dtype=torch.int64)
        pad_val = torch.zeros((*lead_shape, pad_n), device=dev, dtype=torch.bool)
        chosen_slots = torch.cat((chosen_slots, pad_idx), dim=-1)
        chosen_valid = torch.cat((chosen_valid, pad_val), dim=-1)

    return selected_mask, chosen_slots, chosen_valid


def _online_softmax_merge(
    m_cur: Tensor,
    z_cur: Tensor,
    o_cur: Tensor,
    logits: Tensor,
    vals: Tensor,
    valid: Tensor,
    *,
    mult_weights: Tensor | float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact shift-invariant online softmax merge with POST-MAX-SHIFT multiplicative weights (`B06`, `#666` pure).

    Computes `w_g = mult_weights * exp(logit_g - m_blk)` AFTER subtracting `m_blk`, so multiplicity
    counts `|u|` NEVER vanish under float addition at arbitrarily large equal logits!
    """
    if int(logits.size(-1)) == 0:
        return m_cur, z_cur, o_cur
    neg_inf = torch.full_like(logits, float("-inf"))
    lg_safe = torch.where(valid, logits, neg_inf)
    v_safe = torch.where(valid.unsqueeze(-1), vals, torch.zeros_like(vals))

    has_any = valid.any(dim=-1, keepdim=True)
    m_blk = lg_safe.amax(dim=-1, keepdim=True)
    m_blk_fin = torch.where(has_any & torch.isfinite(m_blk), m_blk, torch.zeros_like(m_blk))
    w_blk = torch.where(valid, mult_weights * torch.exp(lg_safe - m_blk_fin), torch.zeros_like(lg_safe))
    z_blk = w_blk.sum(dim=-1, keepdim=True)
    o_blk = torch.einsum("...k,...kd->...d", w_blk, v_safe)

    has_cur = z_cur > 0.0
    m_new = torch.where(
        has_cur & has_any,
        torch.maximum(m_cur, m_blk_fin),
        torch.where(has_any, m_blk_fin, m_cur),
    )
    m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
    alpha_cur = torch.where(has_cur, torch.exp(m_cur - m_new_safe), torch.zeros_like(m_cur))
    alpha_blk = torch.where(has_any, torch.exp(m_blk_fin - m_new_safe), torch.zeros_like(m_blk_fin))
    z_new = alpha_cur * z_cur + alpha_blk * z_blk
    o_new = alpha_cur * o_cur + alpha_blk * o_blk
    return m_new_safe, z_new, o_new


def _exact_dot_and_lb(
    q_sub: Tensor,  # [B, H_kv, G, Q, D]
    k_blk: Tensor,  # [B, H_kv, G, Q, K, D]
    valid: Tensor,  # [B, H_kv, G, Q, K]
    c_dot: float,
    tiny_pad: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute raw dot products `<q, k>`, conservative lower bound `raw_lb`, and finite mask (`B02`, `B03`, `R2-02`)."""
    with _no_autocast_ctx(q_sub.device):
        raw = torch.einsum("bhgqd,bhgqkd->bhgqk", q_sub, k_blk)
        abs_dot = torch.einsum("bhgqd,bhgqkd->bhgqk", q_sub.abs(), k_blk.abs())
        err = c_dot * abs_dot + tiny_pad
        fin = torch.isfinite(raw) & torch.isfinite(abs_dot)
        raw_lb = raw - err
        raw_lb_v = torch.where(valid & fin, raw_lb, torch.full_like(raw_lb, float("-inf")))
        any_bad = (valid & (~fin)).any(dim=-1)
        return raw, raw_lb_v, any_bad


def _compute_static_dyadic_roots_for_chunk(
    seg_start_q: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    layout: AdaptiveTreeLayoutV80,
) -> tuple[list[Tensor], list[Tensor], Tensor, Tensor]:
    """Exact static whole-interval dyadic roots `[B, Q, 3]` per level (`0` Python loop over queries)."""
    bsz, q_len = q_pos.shape
    dev = q_pos.device
    m_len = (q_pos - seg_start_q + 1).clamp_min(1)
    h_sinks = (m_len - cfg.window_size).clamp(min=0, max=cfg.sink_tokens)
    n_pages = (m_len - cfg.window_size - cfg.sink_tokens).clamp_min(0) // cfg.page_size
    rem_base = seg_start_q + h_sinks
    rem_end = rem_base + n_pages * cfg.page_size

    n_cur = n_pages
    slot_ar3 = torch.arange(3, device=dev, dtype=torch.int64).view(1, 1, 3)
    static_idx: list[Tensor] = []
    static_vis: list[Tensor] = []

    for lvl in range(layout.n_levels):
        w = layout.level_widths[lvl]
        off = layout.level_offsets[lvl]
        cap = layout.level_caps[lvl]
        n_older = (n_cur - 2).clamp_min(0) // 2
        k_keep = n_cur - 2 * n_older
        blk_base = rem_base + (2 * n_older) * w
        vis = slot_ar3 < k_keep.unsqueeze(-1)
        blk_start = blk_base.unsqueeze(-1) + slot_ar3 * w
        slot = (off + blk_start // w).clamp(min=off, max=off + max(0, cap - 1))
        slot = torch.where(vis, slot, torch.full_like(slot, off))
        static_idx.append(slot)
        static_vis.append(vis)
        n_cur = n_older

    return static_idx, static_vis, h_sinks, rem_end
