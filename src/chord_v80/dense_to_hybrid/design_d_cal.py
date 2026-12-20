# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU Rank-P Design-D candidate calibration (§0.4, §2.6) and grid param selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.design_d import (
    DesignDRankPParamsV80,
    _fixed_rank_direction_transform,
    make_default_design_d_params_v80,
    wy_fused_physical_delta_step_v80,
)
from chord_v80.dense_to_hybrid.ledgers import GroupRoutingSpecV80
from chord_v80.dense_to_hybrid.validators import (
    _no_autocast_ctx,
    _validate_float_strict,
    _validate_int_strict,
    compute_doc_starts_device_v80,
)


@torch.no_grad()
def calibrate_design_d_rank_p_group_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    *,
    window_size: int = 32,
    sink_tokens: int = 4,
    write_rank: int = 1,
    decay_grid: Sequence[float] = (0.0, 1e-3, 1e-2),
    beta0_grid: Sequence[float] = (0.0, 0.25, 0.5),
    gamma_extra_grid: Sequence[float] = (0.0, 0.25),
    key_norm_eps: float = 1e-6,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    query_tile: int = 64,
    key_tile: int = 128,
) -> tuple[DesignDRankPParamsV80, Tensor]:
    """Pure-GPU Rank-``P`` Design-D candidate calibration (§0.4, §2.6, ``#666`` pure, ZERO ``linalg_*``).

    Fits ``(decay_lambda, beta0, gamma_extra, s_y, s_z, b_z)`` per KV group directly against exact tiled
    dense remote softmax moments ``(r_true, log_z_rem_true)`` on device. Always evaluates ``gamma_extra = 0.0``
    first so calibrated Rank-``P`` (``P in {2, 3}``) loss is provably ``<=`` calibrated Rank-1 loss (``Theorem 8``).
    Returns ``(calibrated_params, best_group_loss [H_kv])``.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, D] q, k, v tensors")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if h_q % h_kv != 0 or int(v.size(2)) != h_kv or int(k.size(3)) != d_k or int(v.size(3)) != d_k:
        raise ValueError("Head geometry mismatch for calibrate_design_d_rank_p_group_v80")
    g_rep = h_q // h_kv
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    w_sz = _validate_int_strict(window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p_rank = _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)
    kn_eps = _validate_float_strict(key_norm_eps, "key_norm_eps", min_val=1e-18)
    q_chk_raw = _validate_int_strict(query_tile, "query_tile", min_val=1)
    k_chk_raw = _validate_int_strict(key_tile, "key_tile", min_val=1)
    q_chk = min(q_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    k_chk = min(k_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    d_grid = tuple(_validate_float_strict(x, "decay_grid", min_val=0.0) for x in decay_grid)
    b_grid = tuple(_validate_float_strict(x, "beta0_grid", min_val=0.0, max_val=2.0) for x in beta0_grid)
    g_raw = tuple(_validate_float_strict(x, "gamma_extra_grid", min_val=0.0, max_val=2.0) for x in gamma_extra_grid)
    if not d_grid or not b_grid:
        raise ValueError("decay_grid and beta0_grid must be nonempty")
    g_grid: tuple[float, ...] = (0.0,) if p_rank == 1 else ((0.0,) + tuple(x for x in g_raw if x > 0.0))

    if t_len == 0:
        return (
            make_default_design_d_params_v80(
                h_kv, g_rep, window_size=w_sz, sink_tokens=s_tok, write_rank=p_rank, device=dev, dtype=orig_dt
            ),
            torch.zeros((h_kv,), device=dev, dtype=torch.float64),
        )

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=work_dt).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=work_dt)
        v_w = v.transpose(1, 2).contiguous().to(dtype=work_dt)
        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_fin = torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1)
        if key_valid_mask is not None:
            if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.device != dev:
                raise ValueError("key_valid_mask shape/device mismatch")
            k_fin = k_fin & key_valid_mask.to(dtype=torch.bool).unsqueeze(1)
        k_safe = torch.where(k_fin.unsqueeze(-1), k_w, torch.zeros_like(k_w))
        v_safe = torch.where(k_fin.unsqueeze(-1), v_w, torch.zeros_like(v_w))

        any_k_nonfin = (~(torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1))).any(dim=(0, 2))

        r_true = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
        log_z_true = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=work_dt)
        has_true = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=torch.bool)

        for q0 in range(0, t_len, q_chk):
            q1 = min(t_len, q0 + q_chk)
            ql = q1 - q0
            q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
            ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
            q_sub = q_safe[:, :, :, q0:q1, :]

            m_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
            z_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
            o_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)

            for k0 in range(0, q1, k_chk):
                k1 = min(q1, k0 + k_chk)
                kl_len = k1 - k0
                k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, kl_len)
                rem_vis = (k_pos >= (ss_q + s_tok)) & (k_pos <= (q_pos - w_sz))
                kf_b = k_fin[:, :, k0:k1].view(bsz, h_kv, 1, 1, kl_len)
                k_sub = k_safe[:, :, k0:k1, :]
                v_sub = v_safe[:, :, k0:k1, :]
                sc = torch.einsum("bhgqd,bhkd->bhgqk", q_sub, k_sub) * inv_sqrt_d
                vis_g = (rem_vis & kf_b).expand(bsz, h_kv, g_rep, ql, kl_len) & torch.isfinite(sc)
                sc_n = torch.where(vis_g, sc, torch.full_like(sc, float("-inf")))
                ha = vis_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                hc = z_c > 0.0
                mn = torch.where(hc & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                ac = torch.where(hc, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                wt = torch.where(vis_g, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                o_c = ac * o_c + torch.einsum("bhgqk,bhkd->bhgqd", wt, v_sub)
                m_c = mn_s

            z_sq = z_c.squeeze(-1)
            hz = z_sq > 0.0
            r_true[:, :, :, q0:q1, :] = torch.where(
                hz.unsqueeze(-1), o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c)
            )
            log_z_true[:, :, :, q0:q1] = torch.where(
                hz, m_c.squeeze(-1) + torch.log(z_sq.clamp_min(1e-38)), torch.zeros_like(z_sq)
            )
            has_true[:, :, :, q0:q1] = hz

        is_new_doc = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if doc_ids is not None and t_len > 1:
            is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
        ones_col = torch.ones((bsz, h_kv, 1), device=dev, dtype=work_dt)

        best_loss = torch.full((h_kv,), float("inf"), device=dev, dtype=torch.float64)
        best_lam = torch.full((h_kv,), d_grid[0], device=dev, dtype=work_dt)
        best_b0 = torch.full((h_kv,), b_grid[0], device=dev, dtype=work_dt)
        best_gex = torch.zeros((h_kv, 2), device=dev, dtype=work_dt)
        best_sy = torch.ones((h_kv, g_rep), device=dev, dtype=work_dt)
        best_sz = torch.ones((h_kv, g_rep), device=dev, dtype=work_dt)
        best_bz = torch.zeros((h_kv, g_rep), device=dev, dtype=work_dt)

        for lam_val in d_grid:
            alpha_s = math.exp(-lam_val)
            for b0_val in b_grid:
                for gex_val in g_grid:
                    b_st = torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt)
                    u_st = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
                    j_st = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
                    mu_all = torch.zeros((bsz, h_kv, 1, t_len, d_k), device=dev, dtype=work_dt)
                    gv_all = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
                    g1_all = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=work_dt)
                    logc_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=work_dt)
                    has_r_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=torch.bool)
                    gex_t = torch.full((1, h_kv, 2), gex_val, device=dev, dtype=work_dt)

                    for t in range(t_len):
                        rst = is_new_doc[:, t].view(bsz, 1, 1)
                        b_st = torch.where(rst.unsqueeze(-1), torch.zeros_like(b_st), b_st)
                        u_st = torch.where(rst, torch.zeros_like(u_st), u_st)
                        j_st = torch.where(rst, torch.zeros_like(j_st), j_st)

                        j_ev = t - w_sz
                        if j_ev >= 0:
                            do_ev = (j_ev >= (seg_start[:, t] + s_tok)).view(bsz, 1) & k_fin[:, :, j_ev]
                            do_u = do_ev.unsqueeze(-1)
                            kj = k_safe[:, :, j_ev, :]
                            vj = v_safe[:, :, j_ev, :]
                            vbar = torch.cat((vj, ones_col), dim=-1)
                            u0_v = kj / torch.sqrt((kj * kj).sum(dim=-1, keepdim=True) + kn_eps)
                            u_new = alpha_s * u_st + vbar
                            j_new = alpha_s * (j_st + u_st)
                            bu0 = torch.einsum("bhmd,bhd->bhm", b_st, u0_v)
                            b_step0 = alpha_s * (
                                b_st - b0_val * torch.einsum("bhm,bhd->bhmd", bu0, u0_v)
                            ) + torch.einsum("bhm,bhd->bhmd", vbar, kj)
                            if p_rank >= 2 and gex_val > 0.0:
                                k1_r = _fixed_rank_direction_transform(kj, 1)
                                u1_v = k1_r / torch.sqrt((k1_r * k1_r).sum(dim=-1, keepdim=True) + kn_eps)
                                if p_rank == 2:
                                    b_step_p = wy_fused_physical_delta_step_v80(
                                        b_step0, u1_v.unsqueeze(-2), vbar.unsqueeze(-2), gex_t[:, :, 0:1]
                                    )
                                else:
                                    k2_r = _fixed_rank_direction_transform(kj, 2)
                                    u2_v = k2_r / torch.sqrt((k2_r * k2_r).sum(dim=-1, keepdim=True) + kn_eps)
                                    b_step_p = wy_fused_physical_delta_step_v80(
                                        b_step0,
                                        torch.stack((u1_v, u2_v), dim=-2),
                                        torch.stack((vbar, vbar), dim=-2),
                                        gex_t[:, :, 0:2],
                                    )
                            else:
                                b_step_p = b_step0
                            b_st = torch.where(do_u.unsqueeze(-1), b_step_p, b_st)
                            u_st = torch.where(do_u, u_new, u_st)
                            j_st = torch.where(do_u, j_new, j_st)

                        c_cnt = u_st[:, :, -1:]
                        has_r = c_cnt > 1e-12
                        c_safe = c_cnt.clamp_min(1e-12)
                        mu = u_st[:, :, :-1] / c_safe
                        qt = q_safe[:, :, :, t, :] * inv_sqrt_d
                        bq = torch.einsum("bhmd,bhgd->bhgm", b_st, qt)
                        g_vec = (bq + lam_val * j_st.unsqueeze(2)) / c_safe.unsqueeze(2)
                        mu_all[:, :, 0, t, :] = mu
                        gv_all[:, :, :, t, :] = g_vec[:, :, :, :-1]
                        g1_all[:, :, :, t] = g_vec[:, :, :, -1]
                        logc_all[:, :, 0, t] = torch.log(c_safe.squeeze(-1))
                        has_r_all[:, :, 0, t] = has_r.squeeze(-1)

                    valid = has_true & has_r_all.expand(bsz, h_kv, g_rep, t_len)
                    vw = valid.to(dtype=torch.float64)
                    v_cnt = vw.sum(dim=(0, 3)).clamp_min(1.0)

                    dg = (gv_all - mu_all * g1_all.unsqueeze(-1)).to(dtype=torch.float64)
                    dr = (r_true - mu_all).to(dtype=torch.float64)
                    sy_num = (vw.unsqueeze(-1) * dg * dr).sum(dim=(0, 3, 4))
                    sy_den = (vw.unsqueeze(-1) * dg * dg).sum(dim=(0, 3, 4)) + 1e-8
                    sy_fit = (sy_num / sy_den).clamp(min=-4.0, max=4.0)

                    x_z = g1_all.to(dtype=torch.float64)
                    y_z = (log_z_true - logc_all).to(dtype=torch.float64)
                    mx = (vw * x_z).sum(dim=(0, 3)) / v_cnt
                    my = (vw * y_z).sum(dim=(0, 3)) / v_cnt
                    dx = x_z - mx.view(1, h_kv, g_rep, 1)
                    dy = y_z - my.view(1, h_kv, g_rep, 1)
                    sz_fit = ((vw * dx * dy).sum(dim=(0, 3)) / ((vw * dx * dx).sum(dim=(0, 3)) + 1e-8)).clamp(
                        min=-4.0, max=4.0
                    )
                    bz_fit = (my - sz_fit * mx).clamp(min=-20.0, max=20.0)

                    sy_dep = sy_fit.to(dtype=work_dt).to(dtype=torch.float64)
                    sz_dep = sz_fit.to(dtype=work_dt).to(dtype=torch.float64)
                    bz_dep = bz_fit.to(dtype=work_dt).to(dtype=torch.float64)
                    r_pred = mu_all.to(dtype=torch.float64) + sy_dep.view(1, h_kv, g_rep, 1, 1) * dg
                    v_err = (vw.unsqueeze(-1) * (r_pred - r_true.to(dtype=torch.float64)).square()).sum(
                        dim=(0, 2, 3, 4)
                    )
                    z_pred = bz_dep.view(1, h_kv, g_rep, 1) + sz_dep.view(1, h_kv, g_rep, 1) * x_z
                    z_err = (vw * (z_pred - y_z).square()).sum(dim=(0, 2, 3))
                    g_raw_cnt = vw.sum(dim=(0, 2, 3))
                    g_cnt = g_raw_cnt.clamp_min(1.0)
                    cand_loss = (v_err / (g_cnt * float(d_k))) + 0.05 * (z_err / g_cnt)
                    no_valid_due_to_nan = (g_raw_cnt <= 0.0) & any_k_nonfin
                    cand_loss = torch.where(no_valid_due_to_nan, torch.full_like(cand_loss, float("nan")), cand_loss)

                    imp = torch.isfinite(cand_loss) & (cand_loss < best_loss)
                    best_loss = torch.where(imp, cand_loss, best_loss)
                    best_lam = torch.where(imp, torch.full_like(best_lam, lam_val), best_lam)
                    best_b0 = torch.where(imp, torch.full_like(best_b0, b0_val), best_b0)
                    best_gex = torch.where(imp.unsqueeze(-1), torch.full_like(best_gex, gex_val), best_gex)
                    best_sy = torch.where(imp.unsqueeze(-1), sy_fit.to(dtype=work_dt), best_sy)
                    best_sz = torch.where(imp.unsqueeze(-1), sz_fit.to(dtype=work_dt), best_sz)
                    best_bz = torch.where(imp.unsqueeze(-1), bz_fit.to(dtype=work_dt), best_bz)

        best_loss = torch.where(
            (~torch.isfinite(best_loss)) & any_k_nonfin, torch.full_like(best_loss, float("nan")), best_loss
        )
        cal_params = DesignDRankPParamsV80(
            window_size=w_sz,
            sink_tokens=s_tok,
            write_rank=p_rank,
            decay_lambda=best_lam.to(dtype=work_dt),
            beta0=best_b0.to(dtype=work_dt),
            gamma_extra=best_gex.to(dtype=work_dt),
            target_scale_extra=torch.ones((h_kv, 2), device=dev, dtype=work_dt),
            s_y=best_sy.to(dtype=work_dt),
            s_z=best_sz.to(dtype=work_dt),
            b_z=best_bz.to(dtype=work_dt),
            key_norm_eps=kn_eps,
        )
        return cal_params, best_loss


def select_design_d_params_for_grid_v80(
    routing_grid: Sequence[Sequence[GroupRoutingSpecV80]],
    calibrated_by_window: dict[int, list[list[DesignDRankPParamsV80 | None]]] | None,
) -> list[list[DesignDRankPParamsV80 | None]] | None:
    """Select exact per-(layer, group, window) calibrated Design-D params matching ``routing_grid`` (``B06``)."""
    if calibrated_by_window is None:
        return None
    out_params: list[list[DesignDRankPParamsV80 | None]] = []
    for l_idx, row in enumerate(routing_grid):
        row_p: list[DesignDRankPParamsV80 | None] = []
        for g_idx, spec in enumerate(row):
            if spec.op_mode == "design_d":
                win_table = calibrated_by_window.get(spec.window_size)
                cand = None if win_table is None else win_table[l_idx][g_idx]
                if cand is not None and (
                    cand.window_size != spec.window_size
                    or cand.sink_tokens != spec.sink_tokens
                    or cand.write_rank != spec.write_rank
                ):
                    cand = None
                row_p.append(cand)
            else:
                row_p.append(None)
        out_params.append(row_p)
    return out_params
