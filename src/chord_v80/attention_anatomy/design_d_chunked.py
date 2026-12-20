# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact Chunked Block-WY `O(T)` Causal Rank-P Design-D Smooth State + FP64 Cumulant Moments (`#1521`)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_to_hybrid.design_d import _fixed_rank_direction_transform


def _invert_unit_lower_tri_pow2_v80(l_strict: Tensor) -> Tensor:
    """Exact `(I + L)^{-1}` for strictly lower-triangular `L [..., M, M]` (`M=2^k`, ZERO `linalg`, pure TC GEMM)."""
    m = int(l_strict.size(-1))
    inv = torch.eye(m, device=l_strict.device, dtype=l_strict.dtype).expand_as(l_strict).clone()
    sz = 1
    while sz < m:
        nb = m // (2 * sz)
        idx = torch.arange(nb, device=l_strict.device)
        lb = l_strict.reshape(*l_strict.shape[:-2], nb, 2 * sz, nb, 2 * sz)[..., idx, :, idx, :]
        ib = inv.reshape(*inv.shape[:-2], nb, 2 * sz, nb, 2 * sz)[..., idx, :, idx, :]
        upd = -torch.matmul(torch.matmul(ib[..., sz:, sz:], lb[..., sz:, :sz]), ib[..., :sz, :sz])
        inv.reshape(*inv.shape[:-2], nb, 2 * sz, nb, 2 * sz)[..., idx, sz:, idx, :sz] = upd
        sz *= 2
    return inv


@torch.no_grad()
def causal_design_d_smooth_state_gpu_v80(
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    v: Tensor,          # [B, H_kv, T, D]
    *,
    sink_len: int,
    local_window: int,
    rank_p: int = 2,
    decay: float = 0.99,
    lse_all: Tensor | None = None,
    tau_peak: float = 0.01,
    query_peak_indices: Tensor | None = None,  # causal [B, H_q, T, K] top-k peaks for exact O(T) smooth moments
    key_exclude_mask: Tensor | None = None,
    key_norm_eps: float = 1e-6,
) -> dict[str, Tensor]:
    """Exact chunked Block-WY `O(T)` causal Rank-`P` Design-D state (`realizable_causal_all_remote_O_T`, ZERO `for t`).

    Algebraically identical to sequential `wy_fused_physical_delta_step_v80` (`~4.4e-16` FP64 / `~3.6e-7` BF16) while
    replacing `O(T)` Python dispatches with `<= 128` batched Tensor-Core Block-WY chunks + exact FP64 EMA prefix scans.
    """
    _ = (lse_all, tau_peak)
    pr = int(rank_p)
    if pr not in (1, 2, 3):
        raise ValueError(f"rank_p must be in (1, 2, 3), got {pr}")
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    work_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(work_dt)
    v_exp = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(work_dt)
    q_w = q.to(work_dt) * (1.0 / math.sqrt(float(d_h)))

    t_ar = torch.arange(t_len, device=dev, dtype=torch.int64)
    j_ar = t_ar - int(local_window)
    j_safe = j_ar.clamp(0, max(0, t_len - 1))
    k_ev, v_ev = k_exp.index_select(2, j_safe), v_exp.index_select(2, j_safe)
    j_val = (j_ar >= int(sink_len))[None, None, :]
    do_u_all = (
        j_val & (~key_exclude_mask.to(device=dev, dtype=torch.bool).index_select(2, j_safe))
        if key_exclude_mask is not None
        else j_val.expand(b_sz, h_q, t_len)
    )

    u_dirs = []
    for p_i in range(pr):
        kp = k_ev if p_i == 0 else _fixed_rank_direction_transform(k_ev, p_i)
        u_dirs.append(kp / torch.sqrt((kp * kp).sum(dim=-1, keepdim=True) + float(key_norm_eps)))
    u_all = torch.stack(u_dirs, dim=3)  # [B, H, T, P, D]
    beta_vals = (0.35, 0.15, 0.08)[:pr]
    beta_p = torch.full((pr,), beta_vals[0], device=dev, dtype=work_dt)
    for p_i, bv in enumerate(beta_vals):
        beta_p[p_i] = bv

    c_cap = 64 if pr == 1 else 32
    c_sz = c_cap if (c_cap * pr) < t_len else max(1, max(1, (t_len - 1) // 2) // pr)
    log_dec = math.log(float(decay))
    b_v = torch.zeros((b_sz, h_q, d_h, d_h), device=dev, dtype=work_dt)
    u_v = torch.zeros((b_sz, h_q, d_h), device=dev, dtype=work_dt)
    c_st64 = torch.zeros((b_sz, h_q, 1), device=dev, dtype=torch.float64)
    k_sum_st64 = torch.zeros((b_sz, h_q, d_h), device=dev, dtype=torch.float64)
    tau_st64 = torch.zeros((b_sz, h_q, 1), device=dev, dtype=torch.float64)

    r_hat_all = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=work_dt)
    dp_norm_causal = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=work_dt)
    l_z0_all = torch.full((b_sz, h_q, t_len), -1.0e30, device=dev, dtype=torch.float64)
    l_z2_all = torch.full((b_sz, h_q, t_len), -1.0e30, device=dev, dtype=torch.float64)
    has_rem_all = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=torch.bool)

    for t0 in range(0, t_len, c_sz):
        t1 = min(t_len, t0 + c_sz)
        cb = t1 - t0
        do_c = do_u_all[:, :, t0:t1]
        do_f64, do_fw = do_c.to(torch.float64), do_c.to(work_dt)
        lg_c = torch.cumsum(do_f64 * log_dec, dim=-1)
        c_idx = torch.arange(cb, device=dev, dtype=torch.int64)
        d_mat64 = torch.where(
            (c_idx[:, None] >= c_idx[None, :])[None, None, :, :],
            torch.exp((lg_c.unsqueeze(-1) - lg_c.unsqueeze(-2)).clamp_max(0.0)) * do_f64.unsqueeze(-2),
            torch.zeros((1, 1, cb, cb), device=dev, dtype=torch.float64),
        )
        alpha_c64 = torch.exp(lg_c)
        alpha_cw, d_matw = alpha_c64.to(work_dt), d_mat64.to(work_dt)

        v_c = v_ev[:, :, t0:t1, :]
        k_c64 = k_ev[:, :, t0:t1, :].to(torch.float64)
        u_v_seq = alpha_cw.unsqueeze(-1) * u_v.unsqueeze(2) + torch.matmul(d_matw, v_c)
        c_seq64 = alpha_c64.unsqueeze(-1) * c_st64.unsqueeze(2) + d_mat64.sum(dim=-1, keepdim=True)
        ksum_seq64 = alpha_c64.unsqueeze(-1) * k_sum_st64.unsqueeze(2) + torch.matmul(d_mat64, k_c64)
        tau_seq64 = alpha_c64.unsqueeze(-1) * tau_st64.unsqueeze(2) + torch.matmul(
            d_mat64, (k_c64 * k_c64).sum(dim=-1, keepdim=True)
        )

        m_act = cb * pr
        m_pad = 1
        while m_pad < m_act:
            m_pad *= 2
        k_m = u_all[:, :, t0:t1, :, :].reshape(b_sz, h_q, m_act, d_h)
        v_m = v_c.unsqueeze(3).expand(-1, -1, -1, pr, -1).reshape(b_sz, h_q, m_act, d_h)
        b_m = (do_fw.unsqueeze(-1) * beta_p.view(1, 1, 1, pr)).reshape(b_sz, h_q, m_act)
        lg_m = lg_c.unsqueeze(-1).expand(-1, -1, -1, pr).reshape(b_sz, h_q, m_act)
        alpha_m = torch.exp(lg_m).to(work_dt)

        m_idx = torch.arange(m_act, device=dev, dtype=torch.int64)
        gram_k = torch.matmul(k_m, k_m.transpose(-1, -2))
        gamma_m = torch.exp((lg_m.unsqueeze(-1) - lg_m.unsqueeze(-2)).clamp_max(0.0)).to(work_dt)
        l_mat = torch.where(
            (m_idx[:, None] > m_idx[None, :])[None, None, :, :],
            b_m.unsqueeze(-1) * gamma_m * gram_k,
            torch.zeros_like(gram_k),
        )
        pad_m = m_pad - m_act
        t_inv = _invert_unit_lower_tri_pow2_v80(F.pad(l_mat, (0, pad_m, 0, pad_m)) if pad_m > 0 else l_mat)[
            ..., :m_act, :m_act
        ]
        u_rhs = b_m.unsqueeze(-1) * (v_m - alpha_m.unsqueeze(-1) * torch.matmul(k_m, b_v.transpose(-1, -2)))
        w_m = torch.matmul(t_inv, u_rhs)

        q_c = q_w[:, :, t0:t1, :]
        gamma_cm = torch.exp((lg_c.unsqueeze(-1) - lg_m.unsqueeze(-2)).clamp_max(0.0)).to(work_dt)
        qk_cm = torch.where(
            ((m_idx // pr)[None, :] <= c_idx[:, None])[None, None, :, :],
            torch.matmul(q_c, k_m.transpose(-1, -2)) * gamma_cm,
            torch.zeros((1, 1, cb, m_act), device=dev, dtype=work_dt),
        )
        bq_v = alpha_cw.unsqueeze(-1) * torch.matmul(q_c, b_v.transpose(-1, -2)) + torch.matmul(qk_cm, w_m)
        bq_1 = (ksum_seq64.to(work_dt) * q_c).sum(dim=-1, keepdim=True)

        g_end = torch.exp((lg_c[:, :, -1:] - lg_m).clamp_max(0.0)).to(work_dt)
        b_v = alpha_cw[:, :, -1, None, None] * b_v + torch.matmul((w_m * g_end.unsqueeze(-1)).transpose(-1, -2), k_m)
        u_v, c_st64, k_sum_st64, tau_st64 = (
            u_v_seq[:, :, -1, :], c_seq64[:, :, -1, :], ksum_seq64[:, :, -1, :], tau_seq64[:, :, -1, :]
        )

        c_raw_w = c_seq64.to(work_dt)
        has_any = (c_raw_w > 1e-12).squeeze(-1)
        c_safe = c_raw_w.clamp_min(1e-12)
        mu_v = u_v_seq / c_safe
        r_hat = mu_v + (bq_v / c_safe - mu_v * (bq_1 / c_safe))
        dp_norm_causal[:, :, t0:t1] = torch.where(
            has_any, r_hat.square().sum(dim=-1).sqrt(), torch.zeros_like(c_raw_w.squeeze(-1))
        )

        c_mom, k_sum_mom, tau_mom, has_sm = c_seq64, ksum_seq64, tau_seq64, has_any
        if query_peak_indices is not None and key_exclude_mask is None:
            t_c = torch.arange(t0, t1, device=dev, dtype=torch.int64)
            n_rem_int = ((t_c - int(local_window)) - int(sink_len) + 1).clamp_min(0)
            p_idx = query_peak_indices[:, :, t0:t1, :]
            valid_p = (p_idx >= int(sink_len)) & (p_idx <= (t_c[None, None, :, None] - int(local_window)))
            n_sm_int = n_rem_int[None, None, :] - valid_p.to(torch.int64).sum(dim=-1)
            safe_p = p_idx.clamp(0, max(0, t_len - 1))
            age = (t_c[None, None, :, None] - (safe_p + int(local_window))).clamp_min(0).to(torch.float64)
            w_p = torch.where(valid_p, torch.pow(float(decay), age), torch.zeros_like(age))
            k_p64 = torch.gather(
                k_exp, 2, safe_p.reshape(b_sz, h_q, -1).unsqueeze(-1).expand(-1, -1, -1, d_h)
            ).reshape(b_sz, h_q, cb, -1, d_h).to(torch.float64)
            c_mom = (c_seq64 - w_p.sum(dim=-1, keepdim=True)).clamp_min(0.0)
            k_sum_mom = ksum_seq64 - torch.einsum("bhck,bhckd->bhcd", w_p, k_p64)
            tau_mom = (tau_seq64 - (w_p * (k_p64 * k_p64).sum(dim=-1)).sum(dim=-1, keepdim=True)).clamp_min(0.0)
            has_sm = has_any & (n_sm_int > 0) & (c_mom.squeeze(-1) > 1e-12)

        c_m_safe = c_mom.clamp_min(1e-12)
        k_bar, qt64 = k_sum_mom / c_m_safe, q_c.to(torch.float64)
        l_z0 = torch.log(c_m_safe.squeeze(-1)) + (k_bar * qt64).sum(dim=-1)
        sigma_k_sq = (tau_mom / c_m_safe - (k_bar * k_bar).sum(dim=-1, keepdim=True)).clamp_min(0.0).squeeze(-1)
        l_z2 = l_z0 + 0.5 * (sigma_k_sq / float(d_h)) * (qt64 * qt64).sum(dim=-1)

        r_hat_all[:, :, t0:t1, :] = torch.where(has_sm.unsqueeze(-1), r_hat, torch.zeros_like(r_hat))
        l_z0_all[:, :, t0:t1] = torch.where(has_sm, l_z0, torch.full_like(l_z0, -1.0e30))
        l_z2_all[:, :, t0:t1] = torch.where(has_sm, l_z2, torch.full_like(l_z2, -1.0e30))
        has_rem_all[:, :, t0:t1] = has_sm

    return {
        "r_hat": r_hat_all, "l_z0": l_z0_all, "l_z2": l_z2_all, "has_rem": has_rem_all,
        "dp_state_norm": r_hat_all.square().sum(dim=-1).sqrt(), "dp_state_norm_causal": dp_norm_causal,
    }
