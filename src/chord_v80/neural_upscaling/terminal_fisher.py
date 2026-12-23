# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Shift-invariant, tile-bounded vocab-tiled terminal Fisher solver on pre-RMS atoms (0 ``[M, V]``, R9-09!)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from chord_v80.neural_upscaling.kl_primitives import (
    _EPS_F64,
    _bregman_kl_term_f64,
    _bregman_psi_term_f64,
    _two_diff_f64,
    _twosum_shifted_diff_f64,
)
from chord_v80.neural_upscaling.spd_solve import (
    DEFAULT_LAMBDA_GRID_V80,
    _req_pos_finite,
    solve_spd_eigh_f64_v80,
)

__all__ = ["DEFAULT_TF_ROW_CHUNK_V80", "fit_terminal_fisher_32atoms_v80"]

DEFAULT_TF_ROW_CHUNK_V80 = 64


@torch.no_grad()
def fit_terminal_fisher_32atoms_v80(
    pre_rms_base: Tensor,
    pre_rms_teacher: Tensor,
    atom_amplitudes: Tensor,
    atom_dirs: Tensor,
    rms_weight: Tensor,
    lm_head_weight: Tensor,
    *,
    row_weights: Tensor | None = None,
    rms_eps: float = 1e-6,
    vocab_tile: int = 1024,
    row_chunk: int = DEFAULT_TF_ROW_CHUNK_V80,
    allow_full_vocab_tile: bool = False,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID_V80,
    use_cuda_graph: bool = True,
) -> dict[str, Tensor]:
    """Shift-invariant, vocab-tiled terminal Fisher fit on ``p`` pre-RMS atoms (zero ``[M, V]`` alloc!).

    Streams the vocabulary mean of ``lm_head_weight`` first, normalizes with unified ``max(|h|, sqrt(eps))``
    scaling (immune to both ``1e-180`` and ``1e308`` states, R9-09!), and computes cancellation-free TwoDiff
    Bregman KL and centered log-ratio ``u_c`` without ``log_se`` absorption.
    """
    if pre_rms_base.ndim != 2 or pre_rms_teacher.ndim != 2:
        raise ValueError("pre_rms_base and pre_rms_teacher must be 2D [M, d]")
    m_rows, d_model = int(pre_rms_base.shape[0]), int(pre_rms_base.shape[1])
    if tuple(pre_rms_teacher.shape) != (m_rows, d_model) or m_rows == 0 or d_model == 0:
        raise ValueError("pre_rms_teacher shape mismatch or empty batch")
    p_atoms = int(atom_dirs.shape[1])
    if (
        p_atoms <= 0
        or tuple(atom_dirs.shape) != (d_model, p_atoms)
        or tuple(atom_amplitudes.shape) != (m_rows, p_atoms)
    ):
        raise ValueError("atom_dirs [d, p] and atom_amplitudes [M, p] shape mismatch")
    v_sz = int(lm_head_weight.shape[0])
    if v_sz <= 0 or tuple(lm_head_weight.shape) != (v_sz, d_model) or tuple(rms_weight.shape) != (d_model,):
        raise ValueError("lm_head_weight [V, d] or rms_weight [d] shape mismatch")
    if isinstance(vocab_tile, bool) or not isinstance(vocab_tile, int) or vocab_tile <= 0:
        raise ValueError(f"vocab_tile must be a positive int, got {vocab_tile!r}")
    if isinstance(row_chunk, bool) or not isinstance(row_chunk, int) or row_chunk <= 0:
        raise ValueError(f"row_chunk must be a positive int, got {row_chunk!r}")
    if v_sz > 1 and vocab_tile >= v_sz and not allow_full_vocab_tile:
        raise ValueError(
            f"vocab_tile ({vocab_tile}) must be strictly < vocab_size ({v_sz}) to prevent [M, V] allocation"
        )
    eps_f = _req_pos_finite(rms_eps, "rms_eps")
    if not lambda_grid:
        raise ValueError("lambda_grid must be non-empty")
    lam_vals = [_req_pos_finite(lm, "lambda_grid entry") for lm in lambda_grid]

    dev = pre_rms_base.device
    hb = pre_rms_base.detach().to(dtype=torch.float64)
    ht = pre_rms_teacher.detach().to(device=dev, dtype=torch.float64)
    amp = atom_amplitudes.detach().to(device=dev, dtype=torch.float64)
    v_mat = atom_dirs.detach().to(device=dev, dtype=torch.float64)
    gam = rms_weight.detach().to(device=dev, dtype=torch.float64)
    if row_weights is None:
        w_row = torch.full((m_rows,), 1.0 / float(m_rows), device=dev, dtype=torch.float64)
        w_ok = torch.ones((), device=dev, dtype=torch.bool)
    else:
        w_raw = row_weights.detach().to(device=dev, dtype=torch.float64).reshape(-1)
        if int(w_raw.numel()) != m_rows:
            raise ValueError(f"row_weights length {int(w_raw.numel())} != m_rows {m_rows}")
        w_sum = w_raw.sum()
        w_clean = torch.where(torch.isfinite(w_raw), w_raw.clamp_min(0.0), torch.zeros_like(w_raw))
        safe_ws = torch.where(w_sum > 0.0, w_sum, torch.ones_like(w_sum))
        w_norm = w_clean / safe_ws
        no_w_drop = (~((w_clean > 0.0) & (w_norm < 1e-300))).all()
        w_ok = torch.isfinite(w_raw).all() & (w_raw >= 0.0).all() & torch.isfinite(w_sum) & (w_sum > 0.0) & no_w_drop
        w_row = torch.where(w_ok, w_norm, torch.zeros_like(w_clean))

    # R9-09 / R10-08: Unified scale = max(|h|_max, sqrt(eps)) + mixed-scale coordinate underflow guard!
    sqrt_eps = math.sqrt(eps_f)

    def _safe_rms_f64(h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h_max = h.abs().amax(dim=-1, keepdim=True)
        scale = torch.maximum(h_max, torch.full_like(h_max, sqrt_eps))
        h_sc = h / scale
        e_sc = sqrt_eps / scale
        s_sc = torch.sqrt(h_sc.square().mean(dim=-1, keepdim=True) + e_sc * e_sc)
        unit_h = h_sc / s_sc
        uf = ((h != 0.0) & (unit_h.abs() < 1e-290)).any()
        return unit_h, scale * s_sc, uf

    unit_b, s_b, uf_b = _safe_rms_f64(hb)
    unit_t, s_t, uf_t = _safe_rms_f64(ht)
    nb = unit_b * gam.unsqueeze(0)
    nt = unit_t * gam.unsqueeze(0)
    amp_uf = ((unit_b != 0.0) & (gam.unsqueeze(0) != 0.0) & (nb.abs() < 1e-290)).any() | (
        (unit_t != 0.0) & (gam.unsqueeze(0) != 0.0) & (nt.abs() < 1e-290)
    ).any()

    hv_coeff = ((unit_b @ v_mat) / float(d_model)) / s_b
    v_scaled = v_mat * gam.unsqueeze(1)
    # R11-08: Guard intermediate atom/head/RMS scaling against silent underflow (v_mat*gamma, unit_b@v_mat, w@v_scaled)!
    v_uf = ((v_mat != 0.0) & (gam.unsqueeze(1) != 0.0) & (v_scaled.abs() < 1e-290)).any()
    hv_uf = (
        (((unit_b.abs() > 0.0).to(dtype=torch.float64) @ (v_mat.abs() > 0.0).to(dtype=torch.float64)) > 0.0)
        & ((unit_b.abs() @ v_mat.abs()) < 1e-290)
    ).any()
    v_step = int(vocab_tile)

    # Pass 0: stream exact vocabulary mean of lm_head_weight for complete shift invariance!
    w_sum_vec = torch.zeros((d_model,), device=dev, dtype=torch.float64)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        w_sum_vec = w_sum_vec + lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64).sum(dim=0)
    w_mean = w_sum_vec / float(v_sz)

    k_mat = torch.zeros((p_atoms, p_atoms), device=dev, dtype=torch.float64)
    b_vec = torch.zeros((p_atoms,), device=dev, dtype=torch.float64)
    err_k_mat = torch.zeros((p_atoms, p_atoms), device=dev, dtype=torch.float64)
    err_b_vec = torch.zeros((p_atoms,), device=dev, dtype=torch.float64)
    f0_rows = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
    err_f0_rows = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
    kl_base = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
    gamma_d = float(d_model) * _EPS_F64
    err_hv = gamma_d * ((unit_b.abs() @ v_mat.abs()) / float(d_model)) / s_b
    dot_ok = (
        (~uf_b)
        & (~uf_t)
        & (~amp_uf)
        & (~v_uf)
        & (~hv_uf)
        & torch.isfinite(hb).all()
        & torch.isfinite(ht).all()
        & torch.isfinite(nb).all()
        & torch.isfinite(nt).all()
        & torch.isfinite(s_b).all()
        & torch.isfinite(s_t).all()
        & torch.isfinite(hv_coeff).all()
        & torch.isfinite(err_hv).all()
        & (err_hv <= 1e-4).all()
    )
    v_scaled_abs = v_scaled.abs()
    v_scaled_nz = (v_scaled_abs > 0.0).to(dtype=torch.float64)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        w_blk = lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_mean.unsqueeze(0)
        w_b_abs = w_blk.abs()
        atom_uf = (
            (((w_b_abs > 0.0).to(dtype=torch.float64) @ v_scaled_nz) > 0.0) & ((w_b_abs @ v_scaled_abs) < 1e-290)
        ).any()
        err_atom = gamma_d * (w_b_abs @ v_scaled_abs)
        dot_ok = (
            dot_ok
            & (~atom_uf)
            & torch.isfinite(w_blk).all()
            & torch.isfinite(err_atom).all()
            & (err_atom <= 1e-4).all()
        )
    r_step = min(m_rows, int(row_chunk))
    for r0 in range(0, m_rows, r_step):
        r1 = min(m_rows, r0 + r_step)
        rc = r1 - r0
        nt_c, nb_c = nt[r0:r1], nb[r0:r1]
        s_b_c, amp_c, hv_c, err_hv_c, w_c = s_b[r0:r1], amp[r0:r1], hv_coeff[r0:r1], err_hv[r0:r1], w_row[r0:r1]

        # Pass 1: streaming max, shifted sum-exp & Higham dot-product cancellation guard (R5-05!)
        max_t = torch.full((rc,), -float("inf"), device=dev, dtype=torch.float64)
        max_b = torch.full((rc,), -float("inf"), device=dev, dtype=torch.float64)
        for v0 in range(0, v_sz, v_step):
            v1 = min(v_sz, v0 + v_step)
            w_blk = lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_mean.unsqueeze(0)
            w_abs_t = w_blk.abs().transpose(0, 1)
            w_nz_t = (w_abs_t > 0.0).to(dtype=torch.float64)
            nt_uf = (
                (((nt_c.abs() > 0.0).to(dtype=torch.float64) @ w_nz_t) > 0.0) & ((nt_c.abs() @ w_abs_t) < 1e-290)
            ).any()
            nb_uf = (
                (((nb_c.abs() > 0.0).to(dtype=torch.float64) @ w_nz_t) > 0.0) & ((nb_c.abs() @ w_abs_t) < 1e-290)
            ).any()
            dot_ok = (
                dot_ok
                & (~nt_uf)
                & (~nb_uf)
                & ((gamma_d * (nt_c.abs() @ w_abs_t)) <= 1e-4).all()
                & ((gamma_d * (nb_c.abs() @ w_abs_t)) <= 1e-4).all()
            )
            max_t = torch.maximum(max_t, (nt_c @ w_blk.transpose(0, 1)).amax(dim=-1))
            max_b = torch.maximum(max_b, (nb_c @ w_blk.transpose(0, 1)).amax(dim=-1))

        sum_exp_t = torch.zeros((rc,), device=dev, dtype=torch.float64)
        sum_exp_b = torch.zeros((rc,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_sz, v_step):
            v1 = min(v_sz, v0 + v_step)
            w_blk = lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_mean.unsqueeze(0)
            sum_exp_t = sum_exp_t + torch.exp((nt_c @ w_blk.transpose(0, 1)) - max_t.unsqueeze(1)).sum(dim=-1)
            sum_exp_b = sum_exp_b + torch.exp((nb_c @ w_blk.transpose(0, 1)) - max_b.unsqueeze(1)).sum(dim=-1)
        log_se_t = torch.log(sum_exp_t.clamp_min(1e-300))
        log_se_b = torch.log(sum_exp_b.clamp_min(1e-300))

        # Pass 2: streaming teacher-weighted means of TwoDiff dz_bt and D (immune to log_se absorption, R9-09!)
        same_h_c = (nt_c == nb_c).all(dim=-1, keepdim=True)
        d_ntb, e_ntb = _two_diff_f64(nb_c, nt_c)
        h_mag_c = torch.maximum(nb_c.abs().amax(dim=-1, keepdim=True), nt_c.abs().amax(dim=-1, keepdim=True))
        use_diff_z = (
            (~same_h_c)
            & (e_ntb == 0.0).all(dim=-1, keepdim=True)
            & (d_ntb.abs().amax(dim=-1, keepdim=True) < 1e-2 * h_mag_c)
        )
        mean_d = torch.zeros((rc, p_atoms), device=dev, dtype=torch.float64)
        err_mean_d = torch.zeros((rc, p_atoms), device=dev, dtype=torch.float64)
        err_mean_u = torch.zeros((rc,), device=dev, dtype=torch.float64)
        mean_bt = torch.zeros((rc,), device=dev, dtype=torch.float64)
        kl_gen = torch.zeros((rc,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_sz, v_step):
            v1 = min(v_sz, v0 + v_step)
            w_blk = lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_mean.unsqueeze(0)
            wt = w_blk.transpose(0, 1)
            w_abs_t = w_blk.abs().transpose(0, 1)
            zt_s, et = _two_diff_f64(nt_c @ wt, max_t.unsqueeze(1))
            zb_s, eb = _two_diff_f64(nb_c @ wt, max_b.unsqueeze(1))
            log_pt = zt_s - log_se_t.unsqueeze(1)
            log_qb = zb_s - log_se_b.unsqueeze(1)
            pt = torch.exp(log_pt)
            err_z_blk = torch.where(
                same_h_c,
                torch.zeros_like(zt_s),
                torch.where(
                    use_diff_z, gamma_d * (d_ntb.abs() @ w_abs_t), gamma_d * ((nt_c.abs() + nb_c.abs()) @ w_abs_t)
                ),
            )
            err_mean_u = err_mean_u + (pt * err_z_blk).sum(dim=-1)
            dz_bt_raw, _ = _twosum_shifted_diff_f64(zb_s, eb, zt_s, et)
            dz_bt = torch.where(use_diff_z, d_ntb @ wt, dz_bt_raw)
            sub_l = (log_pt < -700.0) & (dz_bt.abs() > 1e10)
            dz_log = torch.sign(dz_bt) * torch.exp((log_pt + torch.log(dz_bt.abs().clamp_min(1e-300))).clamp_max(700.0))
            mean_bt = mean_bt + torch.where(
                sub_l, dz_log, torch.where(pt > 0.0, pt * dz_bt, torch.zeros_like(dz_bt))
            ).sum(dim=-1)
            kl_gen = kl_gen + _bregman_kl_term_f64(pt, log_pt, log_qb).sum(dim=-1)
            b_blk = w_blk @ v_scaled
            err_atom_blk = gamma_d * (w_blk.abs() @ v_scaled_abs)
            b_div = b_blk.unsqueeze(0) / s_b_c.unsqueeze(-1)
            z_hv = zb_s.unsqueeze(-1) * hv_c.unsqueeze(1)
            diff_d = b_div - z_hv
            d_blk = amp_c.unsqueeze(1) * diff_d
            err_d_blk = amp_c.abs().unsqueeze(1) * (
                err_atom_blk.unsqueeze(0) / s_b_c.unsqueeze(-1) + zb_s.abs().unsqueeze(-1) * err_hv_c.unsqueeze(1)
            )
            d_uf = (
                ((b_blk.unsqueeze(0) != 0.0) & (b_div.abs() < 1e-290)).any()
                | ((zb_s.unsqueeze(-1) != 0.0) & (hv_c.unsqueeze(1) != 0.0) & (z_hv.abs() < 1e-290)).any()
                | ((amp_c.unsqueeze(1) != 0.0) & (diff_d != 0.0) & (d_blk.abs() < 1e-290)).any()
            )
            dot_ok = (
                dot_ok & (~d_uf) & torch.isfinite(err_d_blk).all() & (err_d_blk <= 1e-6 * (1.0 + d_blk.abs())).all()
            )
            mean_d = mean_d + torch.einsum("mt,mtp->mp", pt, d_blk)
            err_mean_d = err_mean_d + torch.einsum("mt,mtp->mp", pt, err_d_blk)

        # Pass 3: exact cancellation-free Bregman KL & centered Fisher covariance K, b, F_0 (u_c == -t_bt!)
        f0_c = torch.zeros((rc,), device=dev, dtype=torch.float64)
        err_f0_c = torch.zeros((rc,), device=dev, dtype=torch.float64)
        acc_bt = torch.zeros((rc,), device=dev, dtype=torch.float64)
        lpt_bt = torch.full((rc,), -float("inf"), device=dev, dtype=torch.float64)
        sh_bt_c = torch.where(use_diff_z.squeeze(1), max_b - max_t, torch.zeros_like(max_b))
        for v0 in range(0, v_sz, v_step):
            v1 = min(v_sz, v0 + v_step)
            w_blk = lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_mean.unsqueeze(0)
            wt = w_blk.transpose(0, 1)
            w_abs_t = w_blk.abs().transpose(0, 1)
            zt_s, et = _two_diff_f64(nt_c @ wt, max_t.unsqueeze(1))
            zb_s, eb = _two_diff_f64(nb_c @ wt, max_b.unsqueeze(1))
            log_pt = zt_s - log_se_t.unsqueeze(1)
            pt = torch.exp(log_pt)
            err_z_blk = torch.where(
                same_h_c,
                torch.zeros_like(zt_s),
                torch.where(
                    use_diff_z, gamma_d * (d_ntb.abs() @ w_abs_t), gamma_d * ((nt_c.abs() + nb_c.abs()) @ w_abs_t)
                ),
            )
            err_u_c = (1.0 - pt) * err_z_blk + (err_mean_u.unsqueeze(1) - pt * err_z_blk).clamp_min(0.0)
            dz_bt_raw, _ = _twosum_shifted_diff_f64(zb_s, eb, zt_s, et)
            dz_bt = torch.where(use_diff_z, d_ntb @ wt, dz_bt_raw)
            t_bt = dz_bt - mean_bt.unsqueeze(1)
            lpt_blk = (zb_s + eb) - (log_se_t + mean_bt - sh_bt_c).unsqueeze(1)
            lpt_bt = torch.maximum(lpt_bt, lpt_blk.amax(dim=-1))
            acc_bt = acc_bt + _bregman_psi_term_f64(pt, log_pt, t_bt, lpt_blk).sum(dim=-1)
            u_c = -t_bt
            f0_c = f0_c + torch.where(pt > 0.0, pt * u_c.square(), torch.zeros_like(u_c)).sum(dim=-1)
            err_f0_c = err_f0_c + torch.where(
                pt > 0.0, pt * (2.0 * u_c.abs() * err_u_c + err_u_c.square()), torch.zeros_like(u_c)
            ).sum(dim=-1)
            b_blk = w_blk @ v_scaled
            err_atom_blk = gamma_d * (w_blk.abs() @ v_scaled_abs)
            d_blk = amp_c.unsqueeze(1) * (
                b_blk.unsqueeze(0) / s_b_c.unsqueeze(-1) - zb_s.unsqueeze(-1) * hv_c.unsqueeze(1)
            )
            err_d_blk = amp_c.abs().unsqueeze(1) * (
                err_atom_blk.unsqueeze(0) / s_b_c.unsqueeze(-1) + zb_s.abs().unsqueeze(-1) * err_hv_c.unsqueeze(1)
            )
            d_c = d_blk - mean_d.unsqueeze(1)
            err_dc = err_d_blk + err_mean_d.unsqueeze(1)
            wp = w_c.unsqueeze(1) * pt
            u_sq_uf = ((wp > 0.0) & (u_c.abs() > 16.0 * _EPS_F64 * dz_bt.abs()) & ((wp * u_c.square()) < 1e-290)).any()
            k_uf = (
                (wp > 0.0).unsqueeze(-1)
                & (d_c.abs() > 16.0 * _EPS_F64 * d_blk.abs())
                & ((wp.unsqueeze(-1) * d_c.square()) < 1e-290)
            ).any()
            dot_ok = dot_ok & (~u_sq_uf) & (~k_uf)
            k_mat = k_mat + torch.einsum("mt,mtp,mtq->pq", wp, d_c, d_c)
            b_vec = b_vec + torch.einsum("mt,mtp->p", wp * u_c, d_c)
            err_k_mat = (
                err_k_mat
                + torch.einsum("mt,mtp,mtq->pq", wp, err_dc, d_c.abs() + err_dc)
                + torch.einsum("mt,mtp,mtq->pq", wp, d_c.abs(), err_dc)
            )
            err_b_vec = err_b_vec + torch.einsum(
                "mt,mtp->p", wp, u_c.abs().unsqueeze(-1) * err_dc + err_u_c.unsqueeze(-1) * (d_c.abs() + err_dc)
            )
        kl_base[r0:r1] = torch.where(lpt_bt <= 50.0, torch.log1p(acc_bt.clamp_min(0.0)), kl_gen)
        f0_rows[r0:r1] = f0_c
        err_f0_rows[r0:r1] = err_f0_c

    k_sym = 0.5 * (k_mat + k_mat.transpose(0, 1))
    f0 = (w_row * f0_rows).sum()
    err_f0 = (w_row * err_f0_rows).sum()
    base_kl_mean = (w_row * kl_base).sum()

    tr_scale = (torch.diagonal(k_sym).sum() / float(p_atoms)).clamp_min(1e-12)
    eye_p = torch.eye(p_atoms, device=dev, dtype=torch.float64)
    best_theta = torch.zeros((p_atoms,), device=dev, dtype=torch.float64)
    best_gain = torch.full((), -float("inf"), device=dev, dtype=torch.float64)
    best_lam = tr_scale * lam_vals[0]
    best_ok = torch.zeros((), device=dev, dtype=torch.bool)

    for lam_mult in lam_vals:
        lam_cur = tr_scale * lam_mult
        sol = solve_spd_eigh_f64_v80(k_sym + lam_cur * eye_p, b_vec, use_cuda_graph=use_cuda_graph)
        th = sol["solution"]
        gain = 2.0 * (b_vec * th).sum() - (th * (k_sym @ th)).sum()
        better = sol["ok"] & ((~best_ok) | (gain > best_gain))
        best_theta = torch.where(better, th, best_theta)
        best_gain = torch.where(better, gain, best_gain)
        best_lam = torch.where(better, lam_cur, best_lam)
        best_ok = best_ok | sol["ok"]

    in_fin = (
        torch.isfinite(hb).all()
        & torch.isfinite(ht).all()
        & torch.isfinite(amp).all()
        & torch.isfinite(v_mat).all()
        & torch.isfinite(gam).all()
        & torch.isfinite(w_mean).all()
    )
    cs_ok = (f0 == 0.0) | ((best_gain >= -1e-9 * f0) & (best_gain <= f0 * (1.0 + 1e-9)))
    th_abs = best_theta.abs()
    gain_err = (
        (err_b_vec.square() / best_lam.clamp_min(1e-300)).sum()
        + 2.0 * (err_b_vec * th_abs).sum()
        + (th_abs * (err_k_mat @ th_abs)).sum()
    )
    f0_ok = torch.isfinite(err_f0) & ((err_f0 == 0.0) | (err_f0 <= 1e-4 * f0))
    deriv_ok = (
        f0_ok
        & torch.isfinite(gain_err)
        & (((f0 == 0.0) & (err_f0 == 0.0)) | (gain_err <= 1e-4 * torch.maximum(best_gain.abs(), 1e-6 * f0)))
    )
    final_ok = (
        best_ok
        & dot_ok
        & deriv_ok
        & w_ok
        & in_fin
        & cs_ok
        & torch.isfinite(best_theta).all()
        & torch.isfinite(base_kl_mean)
        & (base_kl_mean >= 0.0)
        & torch.isfinite(f0)
        & (f0 >= 0.0)
        & torch.isfinite(best_gain)
    )
    safe_f0 = torch.where(f0 > 0.0, f0, torch.ones_like(f0))
    rho_f = torch.where(final_ok & (f0 > 0.0), (best_gain / safe_f0).clamp(0.0, 1.0), torch.zeros_like(f0))
    return {
        "theta": torch.where(final_ok, best_theta, torch.zeros_like(best_theta)),
        "ok": final_ok,
        "best_lam": best_lam,
        "fisher_gram": k_sym,
        "fisher_rhs": b_vec,
        "base_fisher_energy": f0,
        "quadratic_gain": torch.where(final_ok, best_gain, torch.zeros_like(f0)),
        "rho_f": rho_f,
        "base_kl": base_kl_mean,
    }
