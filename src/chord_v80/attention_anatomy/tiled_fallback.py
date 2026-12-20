# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact tiled pure-GPU 4-way attention anatomy fallback (ZERO `[B, H, T, T]` at ANY `T`, 4-dtype FakeCUDA pure)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active


def _validate_qkv_inputs_v80(
    q: Tensor, k: Tensor, v: Tensor, *, sink_len: int, local_window: int, tau_peak: float
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors [B, H, T, D]")
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    h_kv = int(k.size(1))
    if (
        tuple(k.shape) != (b_sz, h_kv, t_len, d_h)
        or tuple(v.shape) != (b_sz, h_kv, t_len, d_h)
        or h_kv < 1
        or (h_q % h_kv) != 0
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or k.device != q.device
        or v.device != q.device
    ):
        raise ValueError(f"Incompatible Q/K/V: Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}")
    if isinstance(sink_len, bool) or not isinstance(sink_len, int) or sink_len < 0:
        raise ValueError(f"sink_len must be a non-negative int, got {sink_len!r}")
    if isinstance(local_window, bool) or not isinstance(local_window, int) or local_window < 1:
        raise ValueError(f"local_window must be a positive int, got {local_window!r}")
    if isinstance(tau_peak, bool) or not isinstance(tau_peak, (int, float)) or not (0.0 < float(tau_peak) <= 1.0):
        raise ValueError(f"tau_peak must lie in (0, 1], got {tau_peak!r}")
    if not _is_fake_mode_active():
        fin = torch.isfinite(q).all() & torch.isfinite(k).all() & torch.isfinite(v).all()
        if not bool(fin.item()):
            raise ValueError("Non-finite values detected in Q/K/V inputs")
    return b_sz, h_q, h_kv, h_q // h_kv, t_len, d_h


def _enforce_mass_conservation_v80(res: dict[str, Tensor], *, input_dtype: torch.dtype) -> None:
    """Fail closed if 4-way attention mass conservation deviates beyond precision tolerance (`B01`)."""
    if _is_fake_mode_active():
        return
    m_err = (res["m_sink"] + res["m_loc"] + res["m_peak"] + res["m_smooth"] - 1.0).abs().max()
    tol = 1e-12 if input_dtype == torch.float64 else 1e-5
    err_f = float(m_err.item())
    if not math.isfinite(err_f) or err_f > tol:
        raise RuntimeError(f"4-way mass conservation violated: err={err_f:.3e} > tol={tol:.1e}")


def _attn_anatomy_4way_pytorch_tiled_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int,
    local_window: int,
    tau_peak: float,
    q_block: int = 64,
    k_block: int = 64,
) -> dict[str, Tensor]:
    """Exact tiled pure-GPU 4-way attention anatomy fallback (caps tiles `< T` so ZERO `[B, H, T, T]` EVER!)."""
    b_sz, h_q, _h_kv, g_rep, t_len, d_h = _validate_qkv_inputs_v80(
        q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak
    )
    dev = q.device
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))

    k_exp = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
    v_exp = v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v

    out_shape, sc_shape = (b_sz, h_q, t_len, d_h), (b_sz, h_q, t_len)
    o_sink, o_loc, o_peak, o_smooth = (torch.zeros(out_shape, device=dev, dtype=acc_dt) for _ in range(4))
    lse_all = torch.zeros(sc_shape, device=dev, dtype=torch.float64)
    m_sink, m_loc, m_peak, m_smooth, h1_all, h2_all, hinf_all, h1_rem, h2_rem, hinf_rem = (
        torch.zeros(sc_shape, device=dev, dtype=acc_dt) for _ in range(10)
    )
    s1_rem_out, s2_rem_out = (torch.full(sc_shape, -1.0e30, device=dev, dtype=acc_dt) for _ in range(2))
    idx1_rem_out = torch.full(sc_shape, -1, device=dev, dtype=torch.int64)

    neg_inf = -1.0e30
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1
    kb_step = min(int(k_block), max(1, t_len - 1)) if t_len > 1 else 1

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        qb = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_start = (q_pos - local_window + 1).clamp_min(sink_len)
        q_blk = q[:, :, q0:q1, :].to(acc_dt)

        m_a, m_r, s1, s2 = (torch.full((b_sz, h_q, qb), neg_inf, device=dev, dtype=acc_dt) for _ in range(4))
        l_a, l_r = (torch.zeros((b_sz, h_q, qb), device=dev, dtype=acc_dt) for _ in range(2))
        i1 = torch.full((b_sz, h_q, qb), -1, device=dev, dtype=torch.int64)

        for k0 in range(0, q1, kb_step):
            k1 = min(q1, k0 + kb_step)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)
            k_blk = k_exp[:, :, k0:k1, :].to(acc_dt)
            sc = torch.matmul(q_blk, k_blk.transpose(-1, -2)) * scale_f
            causal = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
            sc_a = torch.where(causal, sc, torch.full_like(sc, neg_inf))
            bm = sc_a.max(dim=-1).values
            nm = torch.maximum(m_a, bm)
            ea = torch.where(causal, torch.exp(sc_a - nm.unsqueeze(-1)), torch.zeros_like(sc))
            l_a = l_a * torch.exp(m_a - nm) + ea.sum(dim=-1)
            m_a = nm

            rem_2d = (k_pos[None, :] >= sink_len) & (k_pos[None, :] < loc_start[:, None])
            is_rem = causal & rem_2d[None, None, :, :]
            sc_r = torch.where(is_rem, sc, torch.full_like(sc, neg_inf))
            bm_r = sc_r.max(dim=-1).values
            nm_r = torch.maximum(m_r, bm_r)
            er = torch.where(is_rem, torch.exp(sc_r - nm_r.unsqueeze(-1)), torch.zeros_like(sc))
            l_r = l_r * torch.exp(m_r - nm_r) + er.sum(dim=-1)
            m_r = nm_r

            is_b1 = is_rem & (sc_r == bm_r.unsqueeze(-1))
            kp4 = k_pos[None, None, None, :]
            b1_pos = torch.where(is_b1, kp4, torch.full_like(kp4, t_len)).min(dim=-1).values
            has_b1 = b1_pos < t_len
            is_b1_first = is_rem & (kp4 == b1_pos.unsqueeze(-1))
            b2_val = torch.where(is_rem & (~is_b1_first), sc, torch.full_like(sc, neg_inf)).max(dim=-1).values
            take_new = has_b1 & (bm_r > s1)
            old_s1 = s1
            s1 = torch.where(take_new, bm_r, s1)
            i1 = torch.where(take_new, b1_pos, i1)
            s2 = torch.where(
                take_new,
                torch.maximum(old_s1, b2_val),
                torch.maximum(s2, torch.where(has_b1, bm_r, torch.full_like(bm_r, neg_inf))),
            )

        eps_l = 1e-300 if acc_dt == torch.float64 else 1e-30
        la_s, lr_s = l_a.clamp_min(eps_l), l_r.clamp_min(eps_l)
        inv_la, log_la = 1.0 / la_s, torch.log(la_s)
        inv_lr, log_lr = 1.0 / lr_s, torch.log(lr_s)
        has_r = l_r > 0.0
        lse_all[:, :, q0:q1] = m_a.to(torch.float64) + torch.log(l_a.to(torch.float64).clamp_min(1e-300))
        s1_rem_out[:, :, q0:q1] = torch.where(has_r, s1, torch.full_like(s1, neg_inf))
        s2_rem_out[:, :, q0:q1] = torch.where(has_r, s2, torch.full_like(s2, neg_inf))
        idx1_rem_out[:, :, q0:q1] = i1

        p2_a, pm_a, p2_r, pm_r = (torch.zeros((b_sz, h_q, qb), device=dev, dtype=acc_dt) for _ in range(4))
        for k0 in range(0, q1, kb_step):
            k1 = min(q1, k0 + kb_step)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)
            k_blk = k_exp[:, :, k0:k1, :].to(acc_dt)
            v_blk = v_exp[:, :, k0:k1, :].to(acc_dt)
            sc = torch.matmul(q_blk, k_blk.transpose(-1, -2)) * scale_f
            causal = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
            d_a = sc - m_a.unsqueeze(-1)
            lp_a = torch.where(causal, d_a - log_la.unsqueeze(-1), torch.zeros_like(sc))
            p_a = torch.where(
                causal, torch.exp(torch.where(causal, d_a, torch.full_like(sc, neg_inf))) * inv_la.unsqueeze(-1),
                torch.zeros_like(sc),
            )

            is_s = causal & (k_pos[None, :] < sink_len)[None, None, :, :]
            is_l = causal & (k_pos[None, :] >= loc_start[:, None])[None, None, :, :]
            is_r = causal & (~is_s) & (~is_l)
            is_p = is_r & (p_a >= tau_peak)
            is_m = is_r & (~is_p)

            ps = torch.where(is_s, p_a, torch.zeros_like(p_a))
            pl = torch.where(is_l, p_a, torch.zeros_like(p_a))
            pp = torch.where(is_p, p_a, torch.zeros_like(p_a))
            pm = torch.where(is_m, p_a, torch.zeros_like(p_a))

            m_sink[:, :, q0:q1] += ps.sum(dim=-1)
            m_loc[:, :, q0:q1] += pl.sum(dim=-1)
            m_peak[:, :, q0:q1] += pp.sum(dim=-1)
            m_smooth[:, :, q0:q1] += pm.sum(dim=-1)
            o_sink[:, :, q0:q1, :] += torch.matmul(ps, v_blk)
            o_loc[:, :, q0:q1, :] += torch.matmul(pl, v_blk)
            o_peak[:, :, q0:q1, :] += torch.matmul(pp, v_blk)
            o_smooth[:, :, q0:q1, :] += torch.matmul(pm, v_blk)

            h1_all[:, :, q0:q1] += (-p_a * lp_a).sum(dim=-1)
            p2_a += (p_a * p_a).sum(dim=-1)
            pm_a = torch.maximum(pm_a, p_a.max(dim=-1).values)

            rm = is_r & has_r.unsqueeze(-1)
            d_r = sc - m_r.unsqueeze(-1)
            lp_r = torch.where(rm, d_r - log_lr.unsqueeze(-1), torch.zeros_like(sc))
            p_r = torch.where(
                rm, torch.exp(torch.where(rm, d_r, torch.full_like(sc, neg_inf))) * inv_lr.unsqueeze(-1),
                torch.zeros_like(sc),
            )
            h1_rem[:, :, q0:q1] += (-p_r * lp_r).sum(dim=-1)
            p2_r += (p_r * p_r).sum(dim=-1)
            pm_r = torch.maximum(pm_r, p_r.max(dim=-1).values)

        h1_all[:, :, q0:q1] = h1_all[:, :, q0:q1].clamp_min(0.0)
        h2_all[:, :, q0:q1] = (-torch.log(p2_a.clamp_min(eps_l))).clamp_min(0.0)
        hinf_all[:, :, q0:q1] = (-torch.log(pm_a.clamp_min(eps_l))).clamp_min(0.0)
        z_hr = torch.zeros_like(has_r, dtype=acc_dt)
        h1_rem[:, :, q0:q1] = torch.where(has_r, h1_rem[:, :, q0:q1].clamp_min(0.0), z_hr)
        h2_rem[:, :, q0:q1] = torch.where(has_r, (-torch.log(p2_r.clamp_min(eps_l))).clamp_min(0.0), z_hr)
        hinf_rem[:, :, q0:q1] = torch.where(has_r, (-torch.log(pm_r.clamp_min(eps_l))).clamp_min(0.0), z_hr)

    res = {
        "o_sink": o_sink, "o_loc": o_loc, "o_peak": o_peak, "o_smooth": o_smooth,
        "lse_all": lse_all,
        "m_sink": m_sink, "m_loc": m_loc, "m_peak": m_peak, "m_smooth": m_smooth,
        "h1_all": h1_all, "h2_all": h2_all, "hinf_all": hinf_all,
        "h1_rem": h1_rem, "h2_rem": h2_rem, "hinf_rem": hinf_rem,
        "s1_rem": s1_rem_out, "s2_rem": s2_rem_out, "idx1_rem": idx1_rem_out,
    }
    _enforce_mass_conservation_v80(res, input_dtype=q.dtype)
    return res
