# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Vocab-tiled FP64 signed A7 bridge interaction identity & zero-backprop Layer-27 Fisher estimator.

Strictly zero ``[M, V]`` logit allocations, zero autograd/backprop, outer-token & vocab streamed
bounded memory (safe for 65K+ tokens on 7B!), and zero host syncs inside loops.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.swiglu_subcircuit.corpus_and_controls import compute_problem_normalized_weights_v80
from chord_v80.swiglu_subcircuit.spectral_diagnostics import extract_bool_v80

__all__ = [
    "aggregate_kl_token_metrics_v80",
    "compute_signed_bridge_interaction_v80",
    "compute_signed_bridge_token_metrics_v80",
    "estimate_terminal_fisher_zero_backprop_v80",
    "exact_terminal_fisher_matrix_v80",
    "rmsnorm_jacobian_apply_t_v80",
]


@torch.no_grad()
def _compute_worst_decile_kl_v80(
    kl_per_tok: Tensor,
    weights: Tensor,
    problem_ids: Tensor | None,
) -> Tensor:
    """Pure-device worst-decile KL (per-problem weighted mean when ``problem_ids`` supplied, else active tokens)."""
    dev = kl_per_tok.device
    m_tok = int(kl_per_tok.shape[0])
    if problem_ids is not None:
        if problem_ids.ndim != 1 or int(problem_ids.shape[0]) != m_tok:
            raise ValueError(f"problem_ids must be 1D [M={m_tok}], got {tuple(problem_ids.shape)}")
        pid_s, order = torch.sort(problem_ids.to(device=dev, dtype=torch.int64))
        w_s = weights.index_select(0, order)
        kl_s = kl_per_tok.index_select(0, order)
        if m_tok == 1:
            run_id = torch.zeros((1,), device=dev, dtype=torch.int64)
        else:
            is_new = torch.cat(
                (torch.ones((1,), device=dev, dtype=torch.bool), pid_s[1:] != pid_s[:-1]),
                dim=0,
            )
            run_id = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
        prob_w = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
        prob_w.scatter_add_(0, run_id, w_s)
        prob_num = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
        prob_num.scatter_add_(0, run_id, w_s * kl_s)
        active = prob_w > 0.0
        scores = torch.where(active, prob_num / prob_w.clamp_min(1.0e-30), torch.full_like(prob_w, -1.0))
    else:
        active = weights > 0.0
        scores = torch.where(active, kl_per_tok, torch.full_like(kl_per_tok, -1.0))

    desc, _ = torch.sort(scores, descending=True)
    n_act = active.to(torch.int64).sum().clamp_min(1)
    k_tail = ((n_act + 9) // 10).clamp_min(1)
    pos = torch.arange(m_tok, device=dev, dtype=torch.int64)
    in_tail = (pos < k_tail) & (desc >= 0.0)
    return torch.where(in_tail, desc, torch.zeros_like(desc)).sum() / in_tail.to(torch.float64).sum().clamp_min(1.0)


@torch.no_grad()
def _signed_bridge_chunk_v80(
    ht_b: Tensor,
    ha_b: Tensor,
    hc_b: Tensor,
    w_lm: Tensor,
    c_v: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Vocab-tiled FP64 A7 identity on a bounded token chunk ``[m_b, d]``."""
    m_b = int(ht_b.shape[0])
    v_tot = int(w_lm.shape[0])
    dev = ht_b.device
    ht = ht_b.to(torch.float64)
    ha = ha_b.to(torch.float64)
    hc = hc_b.to(torch.float64)

    ninf = torch.full((m_b,), -float("inf"), device=dev, dtype=torch.float64)
    mt, ma, mc = ninf.clone(), ninf.clone(), ninf.clone()
    st = torch.zeros((m_b,), device=dev, dtype=torch.float64)
    sa = torch.zeros_like(st)
    sc = torch.zeros_like(st)
    t1_val, t2_val = ninf.clone(), ninf.clone()
    t1_idx = torch.zeros((m_b,), device=dev, dtype=torch.int64)
    c1_val = ninf.clone()
    c1_idx = torch.zeros((m_b,), device=dev, dtype=torch.int64)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        wt = w_lm[v0:v1].to(device=dev, dtype=torch.float64)
        zt = ht @ wt.transpose(0, 1)
        za = ha @ wt.transpose(0, 1)
        zc = hc @ wt.transpose(0, 1)
        del wt

        nt = torch.maximum(mt, zt.amax(dim=-1))
        st = st * torch.exp((mt - nt).clamp_max(0.0)) + torch.exp((zt - nt.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        mt = nt

        na = torch.maximum(ma, za.amax(dim=-1))
        sa = sa * torch.exp((ma - na).clamp_max(0.0)) + torch.exp((za - na.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        ma = na
        del za

        nc = torch.maximum(mc, zc.amax(dim=-1))
        sc = sc * torch.exp((mc - nc).clamp_max(0.0)) + torch.exp((zc - nc.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        mc = nc

        tv1_b, tl1_b = zt.max(dim=-1)
        if v1 - v0 > 1:
            loc_ids = torch.arange(v1 - v0, device=dev, dtype=torch.int64).unsqueeze(0)
            tv2_b = torch.where(loc_ids == tl1_b.unsqueeze(1), torch.full_like(zt, -float("inf")), zt).amax(dim=-1)
        else:
            tv2_b = ninf
        better_t = tv1_b > t1_val
        t2_val = torch.where(better_t, torch.maximum(t1_val, tv2_b), torch.maximum(t2_val, tv1_b))
        t1_val = torch.where(better_t, tv1_b, t1_val)
        t1_idx = torch.where(better_t, tl1_b + v0, t1_idx)
        del zt

        cv_b, cl_b = zc.max(dim=-1)
        better_c = cv_b > c1_val
        c1_val = torch.where(better_c, cv_b, c1_val)
        c1_idx = torch.where(better_c, cl_b + v0, c1_idx)
        del zc

    lse_t = mt + torch.log(st.clamp_min(1.0e-300))
    lse_a = ma + torch.log(sa.clamp_min(1.0e-300))
    lse_c = mc + torch.log(sc.clamp_min(1.0e-300))

    kl_p_qp = torch.zeros((m_b,), device=dev, dtype=torch.float64)
    kl_p_q = torch.zeros_like(kl_p_qp)
    kl_q_qp = torch.zeros_like(kl_p_qp)
    rev_kl_qp_p = torch.zeros_like(kl_p_qp)
    signed_cross = torch.zeros_like(kl_p_qp)
    comp_at_t1 = torch.zeros_like(kl_p_qp)
    comp_best_other = ninf.clone()

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        wt = w_lm[v0:v1].to(device=dev, dtype=torch.float64)
        zt = ht @ wt.transpose(0, 1)
        za = ha @ wt.transpose(0, 1)
        zc = hc @ wt.transpose(0, 1)
        del wt
        lp_t = zt - lse_t.unsqueeze(-1)
        lp_a = za - lse_a.unsqueeze(-1)
        lp_c = zc - lse_c.unsqueeze(-1)
        del zt, za
        p_t = torch.exp(lp_t.clamp_max(0.0))
        q_a = torch.exp(lp_a.clamp_max(0.0))
        q_c = torch.exp(lp_c.clamp_max(0.0))

        kl_p_qp = kl_p_qp + (p_t * (lp_t - lp_c)).sum(dim=-1)
        kl_p_q = kl_p_q + (p_t * (lp_t - lp_a)).sum(dim=-1)
        kl_q_qp = kl_q_qp + (q_a * (lp_a - lp_c)).sum(dim=-1)
        rev_kl_qp_p = rev_kl_qp_p + (q_c * (lp_c - lp_t)).sum(dim=-1)
        signed_cross = signed_cross + ((q_a - p_t) * (lp_c - lp_a + (lse_c - lse_a).unsqueeze(-1))).sum(dim=-1)
        del lp_t, lp_a, lp_c, p_t, q_a, q_c

        v_ids = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
        is_t1 = v_ids == t1_idx.unsqueeze(1)
        comp_at_t1 = comp_at_t1 + torch.where(is_t1, zc, torch.zeros_like(zc)).sum(dim=-1)
        other_max = torch.where(is_t1, torch.full_like(zc, -float("inf")), zc).amax(dim=-1)
        comp_best_other = torch.maximum(comp_best_other, other_max)
        del zc, v_ids, is_t1, other_max

    kl_p_qp = kl_p_qp.clamp_min(0.0)
    kl_p_q = kl_p_q.clamp_min(0.0)
    kl_q_qp = kl_q_qp.clamp_min(0.0)
    rev_kl_qp_p = rev_kl_qp_p.clamp_min(0.0)
    identity_res = ((kl_p_qp - kl_p_q) - (signed_cross + kl_q_qp)).abs()
    margin_loss = (t1_val - t2_val) - (comp_at_t1 - comp_best_other)
    top1_disagree = (c1_idx != t1_idx).to(torch.float64)
    return kl_p_qp, kl_p_q, kl_q_qp, rev_kl_qp_p, signed_cross, identity_res, margin_loss, top1_disagree


@torch.no_grad()
def compute_signed_bridge_token_metrics_v80(
    h_teacher: Tensor,
    h_bridge: Tensor,
    h_comp: Tensor,
    w_lm: Tensor,
    *,
    chunk_v: int = 1024,
    max_temp_bytes: int = 64 * 1024 * 1024,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact token- & vocab-streamed per-token FP64 KL/bridge metrics (8 tiny 1D ``[M]`` tensors)."""
    if h_teacher.ndim != 2 or h_bridge.shape != h_teacher.shape or h_comp.shape != h_teacher.shape:
        raise ValueError("h_teacher, h_bridge, and h_comp must be 2D [M, d] with identical shapes")
    if w_lm.ndim != 2 or int(w_lm.shape[1]) != int(h_teacher.shape[1]):
        raise ValueError(f"w_lm must be 2D [V, d] matching d={h_teacher.shape[1]}, got {tuple(w_lm.shape)}")
    m_tok, d_h = int(h_teacher.shape[0]), int(h_teacher.shape[1])
    v_tot = int(w_lm.shape[0])
    if m_tok < 1 or v_tot < 2:
        raise ValueError(f"Need M >= 1 and V >= 2, got M={m_tok}, V={v_tot}")
    c_v = min(max(1, int(chunk_v)), v_tot - 1)
    per_tok_b = max(1, (12 * c_v + 4 * d_h) * 8)
    m_step = max(1, min(m_tok, int(max_temp_bytes) // per_tok_b))
    parts: list[list[Tensor]] = [[] for _ in range(8)]
    for i0 in range(0, m_tok, m_step):
        i1 = min(m_tok, i0 + m_step)
        blk = _signed_bridge_chunk_v80(h_teacher[i0:i1], h_bridge[i0:i1], h_comp[i0:i1], w_lm, c_v)
        for pi in range(8):
            parts[pi].append(blk[pi])
    cat_t = tuple(torch.cat(p, dim=0) for p in parts)
    return (cat_t[0], cat_t[1], cat_t[2], cat_t[3], cat_t[4], cat_t[5], cat_t[6], cat_t[7])


@torch.no_grad()
def aggregate_kl_token_metrics_v80(
    per_tok_metrics: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    *,
    token_weights: Tensor | None = None,
    scored_mask: Tensor | None = None,
    problem_ids: Tensor | None = None,
) -> dict[str, Tensor]:
    """Aggregate 8 per-token metric vectors with exact scored-mask & problem-normalized weights."""
    kl_p_qp, kl_p_q, kl_q_qp, rev_kl_qp_p, signed_cross, identity_res, margin_loss, top1_disagree = per_tok_metrics
    m_tok = int(kl_p_qp.shape[0])
    dev = kl_p_qp.device
    if token_weights is not None:
        if token_weights.ndim != 1 or int(token_weights.shape[0]) != m_tok:
            raise ValueError(f"token_weights must be 1D [M={m_tok}], got {tuple(token_weights.shape)}")
        w_raw = token_weights.to(device=dev, dtype=torch.float64)
        if not extract_bool_v80(torch.isfinite(w_raw).all()):
            raise ValueError("token_weights must contain only finite values")
        if extract_bool_v80((w_raw < 0.0).any(), fake_default=False):
            raise ValueError("token_weights must be non-negative")
        if not extract_bool_v80(w_raw.sum() > 0.0):
            raise ValueError("token_weights must have strictly positive sum")
        if scored_mask is not None:
            sc_b = scored_mask.reshape(-1).to(device=dev, dtype=torch.bool)
            w_raw = torch.where(sc_b, w_raw, torch.zeros_like(w_raw))
        w = w_raw / w_raw.sum().clamp_min(1.0e-30)
    elif scored_mask is not None or problem_ids is not None:
        sc_b = (
            scored_mask.reshape(-1).to(device=dev, dtype=torch.bool)
            if scored_mask is not None
            else torch.ones((m_tok,), device=dev, dtype=torch.bool)
        )
        if problem_ids is not None:
            pid_1d = problem_ids.reshape(-1).to(device=dev, dtype=torch.int64)
            w_raw = compute_problem_normalized_weights_v80(pid_1d, sc_b)
        else:
            w_raw = sc_b.to(torch.float64)
        w = w_raw / w_raw.sum().clamp_min(1.0e-30)
    else:
        w = torch.full((m_tok,), 1.0 / float(m_tok), device=dev, dtype=torch.float64)

    if scored_mask is not None:
        sc_b2 = scored_mask.reshape(-1).to(device=dev, dtype=torch.bool)
        id_res_eff = torch.where(sc_b2, identity_res, torch.zeros_like(identity_res))
    else:
        id_res_eff = identity_res

    worst_decile_kl = _compute_worst_decile_kl_v80(kl_p_qp, w, problem_ids)
    return {
        "kl_p_qp_per_tok": kl_p_qp,
        "kl_p_q_per_tok": kl_p_q,
        "bridge_signed_cross_per_tok": signed_cross,
        "kl_q_qp_per_tok": kl_q_qp,
        "kl_p_qp": (w * kl_p_qp).sum(),
        "kl_p_q": (w * kl_p_q).sum(),
        "bridge_signed_cross": (w * signed_cross).sum(),
        "kl_q_qp": (w * kl_q_qp).sum(),
        "reverse_kl_qp_p": (w * rev_kl_qp_p).sum(),
        "identity_max_residual": id_res_eff.amax(),
        "margin_loss_mean": (w * margin_loss).sum(),
        "top1_disagreement": (w * top1_disagree).sum(),
        "worst_decile_kl": worst_decile_kl,
    }


@torch.no_grad()
def compute_signed_bridge_interaction_v80(
    h_teacher: Tensor,
    h_bridge: Tensor,
    h_comp: Tensor,
    w_lm: Tensor,
    *,
    chunk_v: int = 1024,
    token_weights: Tensor | None = None,
    scored_mask: Tensor | None = None,
    problem_ids: Tensor | None = None,
    max_temp_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Tensor]:
    """Exact token- & vocab-streamed FP64 signed A7 bridge identity (ZERO ``[M, V]`` allocs, bounded temp)."""
    per_tok = compute_signed_bridge_token_metrics_v80(
        h_teacher, h_bridge, h_comp, w_lm, chunk_v=chunk_v, max_temp_bytes=max_temp_bytes
    )
    return aggregate_kl_token_metrics_v80(
        per_tok, token_weights=token_weights, scored_mask=scored_mask, problem_ids=problem_ids
    )


@torch.no_grad()
def rmsnorm_jacobian_apply_t_v80(
    u_pre: Tensor,
    rms_weight: Tensor,
    eps: float,
    vec: Tensor,
) -> Tensor:
    """Exact zero-backprop transpose Jacobian ``J_i^T vec`` of final RMSNorm ``y = w * u / rms(u)``."""
    u = u_pre.to(torch.float64)
    w = rms_weight.to(device=u.device, dtype=torch.float64)
    v = vec.to(device=u.device, dtype=torch.float64)
    d = float(u.shape[-1])
    inv_rms = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + float(eps))
    wy = v * w
    if v.ndim == u.ndim + 1:
        u_e = u.unsqueeze(1)
        s_e = inv_rms.unsqueeze(1)
    else:
        u_e = u
        s_e = inv_rms
    dot_uy = (u_e * wy).sum(dim=-1, keepdim=True)
    return s_e * wy - ((s_e * s_e * s_e) / d) * dot_uy * u_e


@torch.no_grad()
def estimate_terminal_fisher_zero_backprop_v80(
    u_pre: Tensor,
    rms_weight: Tensor,
    w_lm: Tensor,
    *,
    eps: float = 1.0e-6,
    chunk_v: int = 1024,
    n_draws: int = 16,
    seed: int = 20260852,
    max_temp_bytes: int = 16 * 1024 * 1024,
    sample_weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Astra's exact zero-backprop unbiased Layer-27 Fisher estimator (strictly bounded streaming memory!)."""
    if u_pre.ndim != 2 or w_lm.ndim != 2 or int(u_pre.shape[1]) != int(w_lm.shape[1]):
        raise ValueError("u_pre must be [M, d] and w_lm must be [V, d] with matching d")
    m_tok, d_h = int(u_pre.shape[0]), int(u_pre.shape[1])
    v_tot = int(w_lm.shape[0])
    if m_tok < 1 or v_tot < 2:
        raise ValueError(f"Need M >= 1 and V >= 2, got M={m_tok}, V={v_tot}")
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")
    c_v = min(max(1, int(chunk_v)), v_tot - 1)
    dev = u_pre.device
    w64 = rms_weight.to(device=dev, dtype=torch.float64)
    sw64: Tensor | None = None
    if sample_weights is not None:
        if sample_weights.ndim != 1 or int(sample_weights.shape[0]) != m_tok:
            raise ValueError(f"sample_weights must have shape [{m_tok}], got {tuple(sample_weights.shape)}")
        sw64 = sample_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)
        sw_sum = sw64.sum()
    else:
        sw_sum = torch.full((), float(m_tok), device=dev, dtype=torch.float64)
    gen = None
    if not is_fake(u_pre):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

    # Stream outer tokens so vocab tiles (~5 [m_b, c_v]) & draw Jacobians (~10 [m_b, n_draws, d]) stay <= max_temp_bytes
    per_tok_vocab = max(1, (6 * c_v + 4 * d_h + 4 * n_draws) * 8)
    per_tok_draw = max(1, 10 * n_draws * d_h * 8)
    m_outer = max(1, min(m_tok, int(max_temp_bytes) // max(per_tok_vocab, 1)))
    m_draw_step = max(1, min(m_outer, int(max_temp_bytes) // per_tok_draw))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    f_acc = torch.zeros((d_h, d_h), device=dev, dtype=torch.float64)

    for b0 in range(0, m_tok, m_outer):
        b1 = min(m_tok, b0 + m_outer)
        n_o = b1 - b0
        u64 = u_pre[b0:b1].to(torch.float64)
        inv_rms = torch.rsqrt(u64.square().mean(dim=-1, keepdim=True) + float(eps))
        h_norm = (u64 * inv_rms) * w64

        mx = torch.full((n_o,), -float("inf"), device=dev, dtype=torch.float64)
        sm = torch.zeros((n_o,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_tot, c_v):
            v1 = min(v_tot, v0 + c_v)
            wt = w_lm[v0:v1].to(device=dev, dtype=torch.float64)
            z = h_norm @ wt.transpose(0, 1)
            nm = torch.maximum(mx, z.amax(dim=-1))
            sm = sm * torch.exp((mx - nm).clamp_max(0.0)) + torch.exp((z - nm.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
            mx = nm
        lse = mx + torch.log(sm.clamp_min(1.0e-300))

        if gen is None:
            u_draws = torch.rand((n_o, 2 * n_draws), device=dev, dtype=torch.float64)
        else:
            u_draws = torch.rand((n_o, 2 * n_draws), generator=gen, device=dev, dtype=torch.float64)
        idx_out = torch.full((n_o, 2 * n_draws), v_tot - 1, device=dev, dtype=torch.int64)
        found = torch.zeros((n_o, 2 * n_draws), device=dev, dtype=torch.bool)
        last_pos_idx = torch.full((n_o,), v_tot - 1, device=dev, dtype=torch.int64)
        cdf = torch.zeros((n_o,), device=dev, dtype=torch.float64)

        for v0 in range(0, v_tot, c_v):
            v1 = min(v_tot, v0 + c_v)
            wt = w_lm[v0:v1].to(device=dev, dtype=torch.float64)
            p_blk = torch.exp(((h_norm @ wt.transpose(0, 1)) - lse.unsqueeze(-1)).clamp_max(0.0))
            cs_blk = cdf.unsqueeze(-1) + torch.cumsum(p_blk, dim=-1)
            v_ids = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
            tile_last = torch.where(p_blk > 0.0, v_ids, torch.full_like(v_ids, -1)).amax(dim=-1)
            last_pos_idx = torch.where(tile_last >= 0, tile_last, last_pos_idx)
            hit_tile = (~found) & (u_draws < cs_blk[:, -1:])
            first_col = torch.searchsorted(cs_blk.contiguous(), u_draws.contiguous(), right=True).clamp_max(v1 - v0 - 1)
            idx_out = torch.where(hit_tile, first_col + v0, idx_out)
            found = found | hit_tile
            cdf = cs_blk[:, -1]

        idx_out = torch.where(found, idx_out, last_pos_idx.unsqueeze(1).expand_as(idx_out))
        idx_a = idx_out[:, :n_draws]
        idx_b = idx_out[:, n_draws:]
        for i0 in range(0, n_o, m_draw_step):
            i1 = min(n_o, i0 + m_draw_step)
            n_b = i1 - i0
            ha_w = w_lm.index_select(0, idx_a[i0:i1].reshape(-1)).reshape(n_b, n_draws, d_h).to(torch.float64)
            hb_w = w_lm.index_select(0, idx_b[i0:i1].reshape(-1)).reshape(n_b, n_draws, d_h).to(torch.float64)
            diff_h = (ha_w - hb_w) * inv_sqrt2
            if sw64 is not None:
                diff_h = diff_h * torch.sqrt(sw64[b0 + i0 : b0 + i1]).reshape(n_b, 1, 1)
            g_blk = rmsnorm_jacobian_apply_t_v80(u64[i0:i1], w64, eps, diff_h).reshape(n_b * n_draws, d_h)
            f_acc.add_(g_blk.transpose(0, 1) @ g_blk)

    fisher_est = f_acc / (sw_sum.clamp_min(1.0e-30) * float(n_draws))
    return {
        "fisher_matrix": 0.5 * (fisher_est + fisher_est.transpose(0, 1)),
        "fisher_diag": torch.diagonal(fisher_est).clone(),
        "stat_regime_flag": torch.ones((), device=dev, dtype=torch.bool),
    }


@torch.no_grad()
def exact_terminal_fisher_matrix_v80(
    u_pre: Tensor,
    rms_weight: Tensor,
    w_lm: Tensor,
    *,
    eps: float = 1.0e-6,
    chunk_v: int = 1024,
) -> Tensor:
    """Exact vocab-tiled terminal Fisher ``E_i[J_i^T H^T (diag(p_i) - p_i p_i^T) H J_i]`` (ZERO ``[M, V]``)."""
    if u_pre.ndim != 2 or w_lm.ndim != 2 or int(u_pre.shape[1]) != int(w_lm.shape[1]):
        raise ValueError("u_pre must be [M, d] and w_lm must be [V, d] with matching d")
    m_tok, d_h = int(u_pre.shape[0]), int(u_pre.shape[1])
    v_tot = int(w_lm.shape[0])
    if m_tok < 1 or v_tot < 2:
        raise ValueError(f"Need M >= 1 and V >= 2, got M={m_tok}, V={v_tot}")
    c_v = min(max(1, int(chunk_v)), v_tot - 1)
    dev = u_pre.device
    u64 = u_pre.to(torch.float64)
    w64 = rms_weight.to(device=dev, dtype=torch.float64)
    inv_rms = torch.rsqrt(u64.square().mean(dim=-1, keepdim=True) + float(eps))
    h_norm = (u64 * inv_rms) * w64

    mx = torch.full((m_tok,), -float("inf"), device=dev, dtype=torch.float64)
    sm = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        wt = w_lm[v0:v1].to(device=dev, dtype=torch.float64)
        z = h_norm @ wt.transpose(0, 1)
        nm = torch.maximum(mx, z.amax(dim=-1))
        sm = sm * torch.exp((mx - nm).clamp_max(0.0)) + torch.exp((z - nm.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        mx = nm
    lse = mx + torch.log(sm.clamp_min(1.0e-300))

    mu_h = torch.zeros((m_tok, d_h), device=dev, dtype=torch.float64)
    f_acc = torch.zeros((d_h, d_h), device=dev, dtype=torch.float64)
    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        wt = w_lm[v0:v1].to(device=dev, dtype=torch.float64)
        p_blk = torch.exp(((h_norm @ wt.transpose(0, 1)) - lse.unsqueeze(-1)).clamp_max(0.0))
        mu_h = mu_h + p_blk @ wt
        m_step = max(1, (8 * 1024 * 1024) // max(1, (v1 - v0) * d_h * 8))
        for i0 in range(0, m_tok, m_step):
            i1 = min(m_tok, i0 + m_step)
            sp = torch.sqrt(p_blk[i0:i1].clamp_min(0.0)).unsqueeze(-1) * wt.unsqueeze(0)
            j_sp = rmsnorm_jacobian_apply_t_v80(u64[i0:i1], w64, eps, sp).reshape(-1, d_h)
            f_acc = f_acc + j_sp.transpose(0, 1) @ j_sp
    j_mu = rmsnorm_jacobian_apply_t_v80(u64, w64, eps, mu_h)
    f_out = (f_acc - j_mu.transpose(0, 1) @ j_mu) / float(m_tok)
    return 0.5 * (f_out + f_out.transpose(0, 1))
