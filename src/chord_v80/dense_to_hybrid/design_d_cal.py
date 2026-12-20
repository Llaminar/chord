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
from chord_v80.dense_to_hybrid.triton_design_d import (
    can_use_triton_design_d_v80,
    triton_design_d_recurrence_v80,
)
from chord_v80.dense_to_hybrid.validators import (
    _no_autocast_ctx,
    _validate_bool_strict,
    _validate_float_strict,
    _validate_int_strict,
    compute_doc_starts_device_v80,
)

ITER2_DECAY_GRID: tuple[float, ...] = (0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3)
ITER2_BETA0_GRID: tuple[float, ...] = (0.0, 0.25, 0.5)
ITER2_GAMMA_EXTRA_GRID: tuple[float, ...] = (0.0, 0.15, 0.35)


def _solve_box_constrained_partition_ols_v80(
    w_z: Tensor,   # [B, H_kv, G_rep, T] FP64 >= 0
    x1: Tensor,    # [B, H_kv, G_rep, T] FP64
    x2: Tensor,    # [B, H_kv, G_rep, T] FP64
    y_z: Tensor,   # [B, H_kv, G_rep, T] FP64
    *,
    work_dt: torch.dtype,
    use_cumulant: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact pure-GPU KKT active-set box-constrained weighted OLS for ``(b_z, s_z, s_z2)`` (`B05`, ZERO `linalg_*`).

    Minimizes ``sum w_z (b_z + s_z x1 + s_z2 x2 - y_z)^2`` over ``b_z in [-20, 20]``, ``s_z in [-4, 4]``,
    ``s_z2 in [0, 4]`` (or ``s_z2 = 0`` when ``use_cumulant=False``) by evaluating all active-set faces
    (free ``b_z`` and pinned ``b_z in {-20, +20}`` with free/pinned ``s_z, s_z2``) in closed form.
    """
    wz_sum = w_z.sum(dim=(0, 3)).clamp_min(1e-30)
    mx1 = (w_z * x1).sum(dim=(0, 3)) / wz_sum
    mx2 = (w_z * x2).sum(dim=(0, 3)) / wz_sum
    my = (w_z * y_z).sum(dim=(0, 3)) / wz_sum
    dx1 = x1 - mx1.unsqueeze(0).unsqueeze(-1)
    dx2 = x2 - mx2.unsqueeze(0).unsqueeze(-1)
    dy = y_z - my.unsqueeze(0).unsqueeze(-1)

    s11 = (w_z * dx1 * dx1).sum(dim=(0, 3))
    s22 = (w_z * dx2 * dx2).sum(dim=(0, 3))
    s12 = (w_z * dx1 * dx2).sum(dim=(0, 3))
    s1y = (w_z * dx1 * dy).sum(dim=(0, 3))
    s2y = (w_z * dx2 * dy).sum(dim=(0, 3))

    best_err = torch.full_like(mx1, float("inf"))
    best_sz = torch.zeros_like(mx1)
    best_sz2 = torch.zeros_like(mx1)
    best_bz = torch.zeros_like(mx1)

    def _eval_and_keep(cand_sz: Tensor, cand_sz2: Tensor, cand_bz: Tensor) -> None:
        nonlocal best_err, best_sz, best_sz2, best_bz
        sz_c = cand_sz.clamp(min=-4.0, max=4.0)
        sz2_c = cand_sz2.clamp(min=0.0, max=4.0) if use_cumulant else torch.zeros_like(cand_sz2)
        bz_c = cand_bz.clamp(min=-20.0, max=20.0)
        sz_d = sz_c.to(dtype=work_dt).to(dtype=torch.float64)
        sz2_d = sz2_c.to(dtype=work_dt).to(dtype=torch.float64)
        bz_d = bz_c.to(dtype=work_dt).to(dtype=torch.float64)
        pred = (
            bz_d.unsqueeze(0).unsqueeze(-1)
            + sz_d.unsqueeze(0).unsqueeze(-1) * x1
            + (sz2_d.unsqueeze(0).unsqueeze(-1) * x2 if use_cumulant else 0.0)
        )
        err = (w_z * (pred - y_z).square()).sum(dim=(0, 3))
        better = torch.isfinite(err) & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_sz = torch.where(better, sz_c, best_sz)
        best_sz2 = torch.where(better, sz2_c, best_sz2)
        best_bz = torch.where(better, bz_c, best_bz)

    def _solve_2var_faces(a11: Tensor, a22: Tensor, a12: Tensor, r1: Tensor, r2: Tensor, b_fixed: float | None) -> None:
        def _b_of(sv1: Tensor, sv2: Tensor) -> Tensor:
            if b_fixed is not None:
                return torch.full_like(sv1, b_fixed)
            return my - sv1 * mx1 - sv2 * mx2

        z0 = torch.zeros_like(a11)
        # s_z2 pinned to 0.0 (and 4.0 when use_cumulant=True), s_z free.
        s2_pins = (0.0, 4.0) if use_cumulant else (0.0,)
        for s2p in s2_pins:
            s2_t = torch.full_like(a11, s2p)
            a11_ok = a11 > 1e-300
            a11_s = torch.where(a11_ok, a11, torch.ones_like(a11))
            sz_1 = torch.where(a11_ok, (r1 - s2p * a12) / a11_s, z0)
            _eval_and_keep(sz_1, s2_t, _b_of(sz_1, s2_t))
            for s1p in (-4.0, 4.0):
                s1_t = torch.full_like(a11, s1p)
                _eval_and_keep(s1_t, s2_t, _b_of(s1_t, s2_t))

        if use_cumulant:
            # Unconstrained 2x2 closed-form solve on interior (scale-invariant det threshold `B07`).
            det = a11 * a22 - a12 * a12
            det_ok = (det > (1e-24 * (a11 + a22).square())) & (det > 1e-300)
            det_s = torch.where(det_ok, det, torch.ones_like(det))
            sz_2 = torch.where(det_ok, (a22 * r1 - a12 * r2) / det_s, z0)
            sz2_2 = torch.where(det_ok, (-a12 * r1 + a11 * r2) / det_s, z0)
            _eval_and_keep(sz_2, sz2_2, _b_of(sz_2, sz2_2))
            # s_z pinned to {-4.0, 4.0}, s_z2 free.
            for s1p in (-4.0, 4.0):
                s1_t = torch.full_like(a11, s1p)
                a22_ok = a22 > 1e-300
                a22_s = torch.where(a22_ok, a22, torch.ones_like(a22))
                sz2_1 = torch.where(a22_ok, (r2 - s1p * a12) / a22_s, z0)
                _eval_and_keep(s1_t, sz2_1, _b_of(s1_t, sz2_1))

    # Case 1: b_z free (centered equations).
    _solve_2var_faces(s11, s22, s12, s1y, s2y, None)

    # Case 2: b_z pinned at box boundary {-20.0, +20.0} (uncentered equations).
    u11 = (w_z * x1 * x1).sum(dim=(0, 3))
    u22 = (w_z * x2 * x2).sum(dim=(0, 3))
    u12 = (w_z * x1 * x2).sum(dim=(0, 3))
    for b_pin in (-20.0, 20.0):
        y_adj = y_z - b_pin
        u1y = (w_z * x1 * y_adj).sum(dim=(0, 3))
        u2y = (w_z * x2 * y_adj).sum(dim=(0, 3))
        _solve_2var_faces(u11, u22, u12, u1y, u2y, b_pin)

    return best_sz, best_sz2, best_bz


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
    rho_weighted: bool = False,
    include_trace_cumulant: bool = False,
) -> tuple[DesignDRankPParamsV80, Tensor]:
    """Pure-GPU Rank-``P`` Design-D candidate calibration (§0.4, §2.6, ``DHI03``–``DHI06``, ``#666`` pure).

    Fits ``(decay_lambda, beta0, gamma_extra, s_y, s_z, [s_z2], b_z)`` per KV group directly against exact tiled
    dense remote softmax moments ``(r_true, log_z_rem_true)`` on device. When ``rho_weighted=True``, applies
    exact ``DHI03``/``DHI06`` ``rho^2``-weighted output-aligned OLS and selects candidates by deployed combined
    output MSE. When ``include_trace_cumulant=True``, keeps moment channel ``B[-1,:]`` clean and fits the
    non-negative 2nd-order cumulant scale ``s_z2 >= 0`` (``DHI04``/``DHI05``). Always evaluates ``gamma_extra=0.0``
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
    use_rho_w = _validate_bool_strict(rho_weighted, "rho_weighted")
    use_cumulant = _validate_bool_strict(include_trace_cumulant, "include_trace_cumulant")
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
                h_kv,
                g_rep,
                window_size=w_sz,
                sink_tokens=s_tok,
                write_rank=p_rank,
                device=dev,
                dtype=orig_dt,
                include_trace_cumulant=use_cumulant,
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
        y_loc = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
        log_z_loc = torch.full((bsz, h_kv, g_rep, t_len), float("-inf"), device=dev, dtype=work_dt)
        has_loc = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=torch.bool)

        for q0 in range(0, t_len, q_chk):
            q1 = min(t_len, q0 + q_chk)
            ql = q1 - q0
            q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
            ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
            q_sub = q_safe[:, :, :, q0:q1, :]

            m_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
            z_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
            o_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)
            ml_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
            zl_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
            ol_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)

            for k0 in range(0, q1, k_chk):
                k1 = min(q1, k0 + k_chk)
                kl_len = k1 - k0
                k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, kl_len)
                rem_vis = (k_pos >= (ss_q + s_tok)) & (k_pos <= (q_pos - w_sz))
                kf_b = k_fin[:, :, k0:k1].view(bsz, h_kv, 1, 1, kl_len)
                k_sub = k_safe[:, :, k0:k1, :]
                v_sub = v_safe[:, :, k0:k1, :]
                sc = torch.einsum("bhgqd,bhkd->bhgqk", q_sub, k_sub) * inv_sqrt_d
                sc_fin = torch.isfinite(sc)
                vis_g = (rem_vis & kf_b).expand(bsz, h_kv, g_rep, ql, kl_len) & sc_fin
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

                if use_rho_w and ((w_sz > 0) or (s_tok > 0)):
                    in_doc_causal = (k_pos >= ss_q) & (k_pos <= q_pos)
                    loc_or_sink = (k_pos < (ss_q + s_tok)) | (k_pos > (q_pos - w_sz))
                    lvis_g = (in_doc_causal & loc_or_sink & kf_b).expand(bsz, h_kv, g_rep, ql, kl_len) & sc_fin
                    sc_ln = torch.where(lvis_g, sc, torch.full_like(sc, float("-inf")))
                    hal = lvis_g.any(dim=-1, keepdim=True)
                    mbl = sc_ln.amax(dim=-1, keepdim=True)
                    hcl = zl_c > 0.0
                    mnl = torch.where(hcl & hal, torch.maximum(ml_c, mbl), torch.where(hal, mbl, ml_c))
                    mnl_s = torch.where(torch.isfinite(mnl), mnl, torch.zeros_like(mnl))
                    acl = torch.where(hcl, torch.exp(ml_c - mnl_s), torch.zeros_like(ml_c))
                    wtl = torch.where(lvis_g, torch.exp(sc_ln - mnl_s), torch.zeros_like(sc))
                    zl_c = acl * zl_c + wtl.sum(dim=-1, keepdim=True)
                    ol_c = acl * ol_c + torch.einsum("bhgqk,bhkd->bhgqd", wtl, v_sub)
                    ml_c = mnl_s

            z_sq = z_c.squeeze(-1)
            hz = z_sq > 0.0
            r_true[:, :, :, q0:q1, :] = torch.where(
                hz.unsqueeze(-1), o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c)
            )
            log_z_true[:, :, :, q0:q1] = torch.where(
                hz, m_c.squeeze(-1) + torch.log(z_sq.clamp_min(1e-38)), torch.zeros_like(z_sq)
            )
            has_true[:, :, :, q0:q1] = hz
            if use_rho_w:
                zl_sq = zl_c.squeeze(-1)
                hzl = zl_sq > 0.0
                y_loc[:, :, :, q0:q1, :] = torch.where(
                    hzl.unsqueeze(-1), ol_c / zl_c.clamp_min(1e-38), torch.zeros_like(ol_c)
                )
                log_z_loc[:, :, :, q0:q1] = torch.where(
                    hzl, ml_c.squeeze(-1) + torch.log(zl_sq.clamp_min(1e-38)), torch.full_like(zl_sq, float("-inf"))
                )
                has_loc[:, :, :, q0:q1] = hzl

        rho_true_f64 = torch.where(
            has_true & has_loc,
            torch.sigmoid((log_z_true - log_z_loc).to(dtype=torch.float64)),
            torch.where(
                has_true,
                torch.ones_like(log_z_true, dtype=torch.float64),
                torch.zeros_like(log_z_true, dtype=torch.float64),
            ),
        )
        y_loc_f64 = y_loc.to(dtype=torch.float64)
        r_true_f64 = r_true.to(dtype=torch.float64)
        log_z_loc_f64 = log_z_loc.to(dtype=torch.float64)
        y_true_comb_f64 = (1.0 - rho_true_f64.unsqueeze(-1)) * y_loc_f64 + rho_true_f64.unsqueeze(-1) * r_true_f64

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
        best_sz2 = torch.zeros((h_kv, g_rep), device=dev, dtype=work_dt)
        best_bz = torch.zeros((h_kv, g_rep), device=dev, dtype=work_dt)

        cands = [(lv, bv, gv) for lv in d_grid for bv in b_grid for gv in g_grid]
        q_sq_cal = ((q_safe * inv_sqrt_d) ** 2).sum(dim=-1) if use_cumulant else None

        h_ar = torch.arange(h_kv, device=dev, dtype=torch.int64)

        def _score_candidates_batch(
            lam_vec: Tensor, b0_vec: Tensor, gex_vec: Tensor,
            mu_all: Tensor, gv_all: Tensor, g1_all: Tensor,
            var2_all: Tensor, logc_all: Tensor, has_r_all: Tensor,
        ) -> None:
            nonlocal best_loss, best_lam, best_b0, best_gex, best_sy, best_sz, best_sz2, best_bz
            n_s = int(lam_vec.size(0))
            h_eff = n_s * h_kv

            def _rep(t_in: Tensor) -> Tensor:
                if n_s == 1:
                    return t_in
                return t_in.unsqueeze(1).expand(bsz, n_s, *t_in.shape[1:]).reshape(bsz, h_eff, *t_in.shape[2:])

            has_t_e, r_true_e, y_loc_e, log_zt_e = _rep(has_true), _rep(r_true_f64), _rep(y_loc_f64), _rep(log_z_true)
            vw = (has_t_e & has_r_all.expand(bsz, h_eff, g_rep, t_len)).to(dtype=torch.float64)
            w_val_raw = vw * (2.0 * _rep(rho_true_f64).square()) if use_rho_w else vw
            w_val = torch.where(w_val_raw.sum(dim=(0, 3), keepdim=True) > 0.0, w_val_raw, vw) if use_rho_w else vw
            dg = (gv_all - mu_all * g1_all.unsqueeze(-1)).to(dtype=torch.float64)
            dr = r_true_e - mu_all.to(dtype=torch.float64)
            sy_num = (w_val.unsqueeze(-1) * dg * dr).sum(dim=(0, 3, 4))
            sy_den_raw = (w_val.unsqueeze(-1) * dg * dg).sum(dim=(0, 3, 4))
            if use_rho_w:
                sy_ok = sy_den_raw > 1e-300
                sy_s = torch.where(sy_ok, sy_den_raw, torch.ones_like(sy_den_raw))
                sy_fit = torch.where(sy_ok, (sy_num / sy_s).clamp(min=-4.0, max=4.0), torch.zeros_like(sy_num))
            else:
                sy_fit = (sy_num / (sy_den_raw + 1e-8)).clamp(min=-4.0, max=4.0)
            sy_dep = sy_fit.to(dtype=work_dt).to(dtype=torch.float64)
            r_pred = mu_all.to(dtype=torch.float64) + sy_dep.view(1, h_eff, g_rep, 1, 1) * dg
            w_z_raw = vw * (0.125 * (r_pred - y_loc_e).square().sum(dim=-1)) if use_rho_w else vw
            w_z = torch.where(w_z_raw.sum(dim=(0, 3), keepdim=True) > 0.0, w_z_raw, vw) if use_rho_w else vw

            x_z = g1_all.to(dtype=torch.float64)
            y_z = (log_zt_e - logc_all).to(dtype=torch.float64)
            x2_f64 = var2_all.to(dtype=torch.float64)
            if use_cumulant or use_rho_w:
                sz_fit, sz2_fit, bz_fit = _solve_box_constrained_partition_ols_v80(
                    w_z, x_z, x2_f64, y_z, work_dt=work_dt, use_cumulant=use_cumulant
                )
            else:
                wz_sum = w_z.sum(dim=(0, 3)).clamp_min(1.0)
                mx = (w_z * x_z).sum(dim=(0, 3)) / wz_sum
                my = (w_z * y_z).sum(dim=(0, 3)) / wz_sum
                dx = x_z - mx.view(1, h_eff, g_rep, 1)
                dy = y_z - my.view(1, h_eff, g_rep, 1)
                sz_fit = ((w_z * dx * dy).sum(dim=(0, 3)) / ((w_z * dx * dx).sum(dim=(0, 3)) + 1e-8)).clamp(-4.0, 4.0)
                sz2_fit = torch.zeros_like(sz_fit)
                bz_fit = (my - sz_fit * mx).clamp(min=-20.0, max=20.0)

            sz_dep = sz_fit.to(dtype=work_dt).to(dtype=torch.float64)
            sz2_dep = sz2_fit.to(dtype=work_dt).to(dtype=torch.float64)
            bz_dep = bz_fit.to(dtype=work_dt).to(dtype=torch.float64)
            z_pred = (
                bz_dep.view(1, h_eff, g_rep, 1)
                + sz_dep.view(1, h_eff, g_rep, 1) * x_z
                + (sz2_dep.view(1, h_eff, g_rep, 1) * x2_f64 if use_cumulant else 0.0)
            )
            g_raw_cnt = vw.sum(dim=(0, 2, 3))
            g_cnt = g_raw_cnt.clamp_min(1.0)
            if use_rho_w:
                l_hat_dep = logc_all.to(dtype=torch.float64) + z_pred
                rho_hat_dep = torch.where(
                    _rep(has_loc), torch.sigmoid(l_hat_dep - _rep(log_z_loc_f64)), torch.ones_like(l_hat_dep)
                )
                y_comb_dep = (1.0 - rho_hat_dep.unsqueeze(-1)) * y_loc_e + rho_hat_dep.unsqueeze(-1) * r_pred
                cand_loss = (vw.unsqueeze(-1) * (_rep(y_true_comb_f64) - y_comb_dep).square()).sum(dim=(0, 2, 3, 4)) / (
                    g_cnt * float(d_k)
                )
            else:
                v_err = (vw.unsqueeze(-1) * (r_pred - r_true_e).square()).sum(dim=(0, 2, 3, 4))
                z_err = (vw * (z_pred - y_z).square()).sum(dim=(0, 2, 3))
                cand_loss = (v_err / (g_cnt * float(d_k))) + 0.05 * (z_err / g_cnt)
            nonfin_e = any_k_nonfin if n_s == 1 else any_k_nonfin.unsqueeze(0).expand(n_s, h_kv).reshape(h_eff)
            cand_loss = torch.where((g_raw_cnt <= 0.0) & nonfin_e, torch.full_like(cand_loss, float("nan")), cand_loss)

            cl_mat = cand_loss.view(n_s, h_kv)
            cl_sort = torch.where(torch.isfinite(cl_mat), cl_mat, torch.full_like(cl_mat, float("inf")))
            c_min_v, c_min_i = cl_sort.min(dim=0)
            imp = torch.isfinite(c_min_v) & (c_min_v < best_loss)
            imp_g = imp.unsqueeze(-1)
            best_loss = torch.where(imp, c_min_v, best_loss)
            best_lam = torch.where(imp, lam_vec[c_min_i].to(dtype=work_dt), best_lam)
            best_b0 = torch.where(imp, b0_vec[c_min_i].to(dtype=work_dt), best_b0)
            best_gex = torch.where(imp_g, gex_vec[c_min_i].to(dtype=work_dt).unsqueeze(-1), best_gex)
            best_sy = torch.where(imp_g, sy_fit.view(n_s, h_kv, g_rep)[c_min_i, h_ar].to(dtype=work_dt), best_sy)
            best_sz = torch.where(imp_g, sz_fit.view(n_s, h_kv, g_rep)[c_min_i, h_ar].to(dtype=work_dt), best_sz)
            best_sz2 = torch.where(imp_g, sz2_fit.view(n_s, h_kv, g_rep)[c_min_i, h_ar].to(dtype=work_dt), best_sz2)
            best_bz = torch.where(imp_g, bz_fit.view(n_s, h_kv, g_rep)[c_min_i, h_ar].to(dtype=work_dt), best_bz)

        if can_use_triton_design_d_v80(q):
            # Build full grid once on device via meshgrid (ZERO aten.lift_fresh, 13 scalars vs 189 `B10`!).
            d_t = torch.stack([q.new_full((), float(v), dtype=torch.float32) for v in d_grid])
            b_t = torch.stack([q.new_full((), float(v), dtype=torch.float32) for v in b_grid])
            g_t = torch.stack([q.new_full((), float(v), dtype=torch.float32) for v in g_grid])
            mg_l, mg_b, mg_g = torch.meshgrid(d_t, b_t, g_t, indexing="ij")
            lam_all, b0_all, gex_all = mg_l.reshape(-1), mg_b.reshape(-1), mg_g.reshape(-1)
            for c0 in range(0, len(cands), 16):
                c1 = min(len(cands), c0 + 16)
                n_s = c1 - c0
                lam_v, b0_v, gex_v = lam_all[c0:c1], b0_all[c0:c1], gex_all[c0:c1]
                lam_b = lam_v.view(n_s, 1).expand(n_s, h_kv)
                b0_b = b0_v.view(n_s, 1).expand(n_s, h_kv)
                gex_b = gex_v.view(n_s, 1, 1).expand(n_s, h_kv, 2)
                tsc_b = torch.ones((n_s, h_kv, 2), device=dev, dtype=torch.float32)
                gv_b, g1_b, mu_b, cc_b, sk_b, _, _, _, _ = triton_design_d_recurrence_v80(
                    q_safe, k_safe, v_safe, k_fin, seg_start, is_new_doc, lam_b, b0_b, gex_b, tsc_b,
                    window_size=w_sz, sink_tokens=s_tok, write_rank=p_rank, use_cumulant=use_cumulant,
                    inv_sqrt_d=inv_sqrt_d, key_norm_eps=kn_eps, save_state=False,
                )
                h_eff = n_s * h_kv
                v2_b = (
                    (0.5 * (sk_b.unsqueeze(3) / float(d_k)) * q_sq_cal.unsqueeze(1)).reshape(bsz, h_eff, g_rep, t_len)  # type: ignore[union-attr]
                    if use_cumulant
                    else torch.zeros((bsz, h_eff, g_rep, t_len), device=dev, dtype=work_dt)
                )
                _score_candidates_batch(
                    lam_v, b0_v, gex_v,
                    mu_b.reshape(bsz, h_eff, 1, t_len, d_k), gv_b.reshape(bsz, h_eff, g_rep, t_len, d_k),
                    g1_b.reshape(bsz, h_eff, g_rep, t_len), v2_b,
                    torch.log(cc_b.clamp_min(1e-12)).reshape(bsz, h_eff, 1, t_len),
                    (cc_b > 1e-12).reshape(bsz, h_eff, 1, t_len),
                )
        else:
            for lam_val, b0_val, gex_val in cands:
                alpha_s = math.exp(-lam_val)
                b_st = torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt)
                u_st = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
                j_st = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
                tau_st = torch.zeros((bsz, h_kv, 1), device=dev, dtype=work_dt)
                mu_all = torch.zeros((bsz, h_kv, 1, t_len, d_k), device=dev, dtype=work_dt)
                gv_all = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
                g1_all = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=work_dt)
                var2_all = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=work_dt)
                logc_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=work_dt)
                has_r_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=torch.bool)
                gex_t = torch.full((1, h_kv, 2), gex_val, device=dev, dtype=work_dt)
                for t in range(t_len):
                    rst = is_new_doc[:, t].view(bsz, 1, 1)
                    b_st = torch.where(rst.unsqueeze(-1), torch.zeros_like(b_st), b_st)
                    u_st = torch.where(rst, torch.zeros_like(u_st), u_st)
                    j_st = torch.where(rst, torch.zeros_like(j_st), j_st)
                    if use_cumulant:
                        tau_st = torch.where(rst, torch.zeros_like(tau_st), tau_st)
                    j_ev = t - w_sz
                    if j_ev >= 0:
                        do_ev = (j_ev >= (seg_start[:, t] + s_tok)).view(bsz, 1) & k_fin[:, :, j_ev]
                        do_u = do_ev.unsqueeze(-1)
                        kj, vj = k_safe[:, :, j_ev, :], v_safe[:, :, j_ev, :]
                        vbar = torch.cat((vj, ones_col), dim=-1)
                        k_sq = (kj * kj).sum(dim=-1, keepdim=True)
                        u0_v = kj / torch.sqrt(k_sq + kn_eps)
                        u_new = alpha_s * u_st + vbar
                        j_new = alpha_s * (j_st + u_st)
                        if use_cumulant:
                            tau_new = alpha_s * tau_st + k_sq
                            b_mom_new = alpha_s * b_st[:, :, -1, :] + kj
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
                        if use_cumulant:
                            b_step_p = torch.cat((b_step_p[:, :, :-1, :], b_mom_new.unsqueeze(-2)), dim=-2)
                            tau_st = torch.where(do_u, tau_new, tau_st)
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
                    if use_cumulant:
                        k_bar = b_st[:, :, -1, :] / c_safe
                        sigma_k_sq = (tau_st / c_safe - (k_bar * k_bar).sum(dim=-1, keepdim=True)).clamp_min(0.0)
                        var2_all[:, :, :, t] = 0.5 * (sigma_k_sq / float(d_k)) * (qt * qt).sum(dim=-1)
                    logc_all[:, :, 0, t] = torch.log(c_safe.squeeze(-1))
                    has_r_all[:, :, 0, t] = has_r.squeeze(-1)
                _score_candidates_batch(
                    q.new_full((1,), float(lam_val), dtype=torch.float32),
                    q.new_full((1,), float(b0_val), dtype=torch.float32),
                    q.new_full((1,), float(gex_val), dtype=torch.float32),
                    mu_all, gv_all, g1_all, var2_all, logc_all, has_r_all,
                )

        best_loss = torch.where(
            (~torch.isfinite(best_loss)) & any_k_nonfin, torch.full_like(best_loss, float("nan")), best_loss
        )
        cal_params = DesignDRankPParamsV80(
            window_size=w_sz, sink_tokens=s_tok, write_rank=p_rank,
            decay_lambda=best_lam.to(dtype=work_dt), beta0=best_b0.to(dtype=work_dt),
            gamma_extra=best_gex.to(dtype=work_dt), target_scale_extra=torch.ones((h_kv, 2), device=dev, dtype=work_dt),
            s_y=best_sy.to(dtype=work_dt), s_z=best_sz.to(dtype=work_dt), b_z=best_bz.to(dtype=work_dt),
            key_norm_eps=kn_eps, s_z2=best_sz2.to(dtype=work_dt) if use_cumulant else None,
            include_trace_cumulant=use_cumulant,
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
