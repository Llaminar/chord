# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU Orthogonal Basis Probes (Lean #49 Pillar 3: Value-Hadamard FWHT & Per-Head PCA vs Hadamard).

Zero ``torch.linalg``, zero NumPy, zero host syncs:
- ``fwht_last_dim_v80``: exact normalized ``O(d log d)`` Walsh-Hadamard butterfly widened to FP32/FP64 so
  FP16/BF16 large inputs never overflow intermediates (`F05`).
- ``symmetric_jacobi_eigh_v80``: scale-invariant vectorized parallel cyclic Jacobi eigensolver in FP64
  with dimension-adaptive sweeps (`< 1e-10` residual at D=64/128 across repeated & ill-conditioned spectra).
- ``value_hadamard_probe_v80``: verifies Lean #49 ``offlineReadout`` invariance & measures ``max |v_sum|``
  and ``max |C_g|`` dynamic-range compression relative to the FP16 ``65,504`` ceiling.
- ``basis_box_width_probe_v80``: strictly-causal post-RoPE ``Box`` / ``Ball`` / ``Box ∩ Ball`` width probe
  across ``original``, blind ``hadamard``, and held-out calibrated per-head Karhunen-Loève ``pca`` bases.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.adaptive_compute.peel_and_priority import (
    _safe_l2_norm,
    build_peeled_dyadic_tree_v80,
)

__all__ = [
    "FP16_MAX_V80",
    "_format_basis_box_width_v80",
    "_format_value_hadamard_v80",
    "_pca_normalized_spectrum_v80",
    "basis_box_width_probe_tensors_v80",
    "basis_box_width_probe_v80",
    "fwht_last_dim_v80",
    "power_iteration_pca_basis_v80",
    "symmetric_jacobi_eigh_v80",
    "value_hadamard_probe_tensors_v80",
    "value_hadamard_probe_v80",
]

FP16_MAX_V80: float = 65504.0


def _default_jacobi_sweeps(d: int) -> int:
    """Dimension-adaptive cyclic Jacobi sweep count guaranteeing < 1e-10 residual at D=64/128."""
    if d <= 16:
        return 10
    if d <= 64:
        return 18
    return 26


@torch.no_grad()
def fwht_last_dim_v80(x: Tensor) -> Tensor:
    """Normalized orthogonal Fast Walsh-Hadamard Transform ``H_d x / sqrt(d)`` along last dim (power-of-2)."""
    d_h = int(x.size(-1))
    if d_h < 1 or (d_h & (d_h - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension; got d={d_h}")
    if d_h == 1:
        return x.clone()
    orig_shape = x.shape
    orig_dt = x.dtype
    # Always accumulate in FP64 so BF16 [2e38, 2e38, 0, 0] never overflows FP32 intermediates (F05!)
    work = x.to(torch.float64).reshape(-1, d_h)
    h = 1
    while h < d_h:
        v = work.reshape(-1, d_h // (2 * h), 2, h)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        work = torch.stack((a + b, a - b), dim=2).reshape(-1, d_h)
        h <<= 1
    return (work * (1.0 / math.sqrt(float(d_h)))).to(orig_dt).reshape(orig_shape)


@torch.no_grad()
def symmetric_jacobi_eigh_v80(sym_mat: Tensor, *, n_sweeps: int | None = None) -> tuple[Tensor, Tensor]:
    """Scale-invariant pure-GPU parallel cyclic Jacobi eigensolver in FP64 (zero ``torch.linalg``).

    Returns ``(evals_desc [..., d], evecs_cols [..., d, d])`` with ``A ≈ V diag(evals) V^T``.
    """
    if sym_mat.ndim < 2 or int(sym_mat.size(-1)) != int(sym_mat.size(-2)):
        raise ValueError(f"Expected square [..., d, d] matrix; got {tuple(sym_mat.shape)}")
    d = int(sym_mat.size(-1))
    dev = sym_mat.device
    batch_shape = sym_mat.shape[:-2]
    b_flat = 1
    for s in batch_shape:
        b_flat *= int(s)

    a64 = sym_mat.to(torch.float64)
    a_in = (0.5 * (a64 + a64.transpose(-1, -2))).reshape(b_flat, d, d)
    if d == 1:
        ev = a_in[:, 0, 0].reshape(*batch_shape, 1)
        vv = torch.ones((b_flat, 1, 1), device=dev, dtype=torch.float64).reshape(*batch_shape, 1, 1)
        return ev, vv

    # Normalize each matrix by max-abs entry for full scale invariance across 1e-200 .. 1e200
    scale_a = a_in.abs().amax(dim=(-2, -1), keepdim=True)
    safe_scale = torch.where(scale_a > 0.0, scale_a, torch.ones_like(scale_a))
    a_norm = a_in / safe_scale

    pad = d % 2
    n = d + pad
    if pad == 1:
        a = torch.zeros((b_flat, n, n), device=dev, dtype=torch.float64)
        a[:, :d, :d] = a_norm
        a[:, d, d].fill_(-1.0e30)
    else:
        a = a_norm.clone()

    v = torch.eye(n, device=dev, dtype=torch.float64).unsqueeze(0).expand(b_flat, n, n).clone()
    half = n // 2
    ring = torch.arange(n, device=dev, dtype=torch.int64)
    rounds_t: list[tuple[Tensor, Tensor]] = []
    for _ in range(n - 1):
        u_r = ring[:half]
        v_r = torch.flip(ring[half:], dims=(0,))
        rounds_t.append((torch.minimum(u_r, v_r), torch.maximum(u_r, v_r)))
        ring = torch.cat((ring[:1], ring[-1:], ring[1:-1]), dim=0)
    ones_t = torch.ones((1, half), device=dev, dtype=torch.float64)

    sweeps = _default_jacobi_sweeps(d) if n_sweeps is None else max(1, int(n_sweeps))
    for _ in range(sweeps):
        for p_idx, q_idx in rounds_t:
            app = a[:, p_idx, p_idx]
            aqq = a[:, q_idx, q_idx]
            apq = a[:, p_idx, q_idx]
            tol = 1.0e-15 * (app.abs() + aqq.abs()).clamp_min(1.0e-30)
            active = apq.abs() > tol
            denom = torch.where(active, 2.0 * apq, torch.ones_like(apq))
            tau = (aqq - app) / denom
            hyp = torch.hypot(ones_t, tau)
            t = torch.where(tau >= 0.0, 1.0 / (tau + hyp), -1.0 / (-tau + hyp))
            t = torch.where(active, t, torch.zeros_like(t))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c

            c_col = c.unsqueeze(1)
            s_col = s.unsqueeze(1)
            a_p, a_q = a[:, :, p_idx], a[:, :, q_idx]
            a[:, :, p_idx] = c_col * a_p - s_col * a_q
            a[:, :, q_idx] = s_col * a_p + c_col * a_q

            c_row = c.unsqueeze(2)
            s_row = s.unsqueeze(2)
            ar_p, ar_q = a[:, p_idx, :], a[:, q_idx, :]
            a[:, p_idx, :] = c_row * ar_p - s_row * ar_q
            a[:, q_idx, :] = s_row * ar_p + c_row * ar_q

            v_p, v_q = v[:, :, p_idx], v[:, :, q_idx]
            v[:, :, p_idx] = c_col * v_p - s_col * v_q
            v[:, :, q_idx] = s_col * v_p + c_col * v_q

    diag = torch.diagonal(a, dim1=-2, dim2=-1)[:, :d] * scale_a.squeeze(-1)
    v_sub = v[:, :d, :d]
    order = torch.argsort(diag, dim=-1, descending=True, stable=True)
    evals = torch.gather(diag, 1, order)
    evecs = torch.gather(v_sub, 2, order.unsqueeze(1).expand(-1, d, -1))
    return evals.reshape(*batch_shape, d), evecs.reshape(*batch_shape, d, d)


@torch.no_grad()
def _pca_normalized_spectrum_v80(
    k: Tensor,
    *,
    sink_len: int = 4,
    n_sweeps: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(evals_norm [H_kv, D], sk_max [H_kv, 1], evecs [H_kv, D, D])`` (invariant across 1e-200..1e200)."""
    if k.ndim != 4:
        raise ValueError(f"Expected 4D K [B, H_kv, T, D]; got {tuple(k.shape)}")
    b_sz, h_kv, t_len, d_h = (int(k.size(s)) for s in range(4))
    start = min(max(0, int(sink_len)), max(0, t_len - 1))
    k_rem = k[:, :, start:, :].to(torch.float64)
    n_tot = max(1, b_sz * int(k_rem.size(2)))
    k_flat = k_rem.permute(1, 0, 2, 3).reshape(h_kv, n_tot, d_h)
    # Shifted two-pass exact translation-invariant centering: exact (0,0) on [0.1]*3 & (1,1) on 2**52+[-1,0,1] (F06!)
    is_const_d = k_flat.amax(dim=1, keepdim=True) == k_flat.amin(dim=1, keepdim=True)
    k_s = k_flat - k_flat[:, :1, :]
    k_cent = torch.where(is_const_d, torch.zeros_like(k_s), k_s - k_s.mean(dim=1, keepdim=True))
    sk = k_cent.abs().amax(dim=(1, 2), keepdim=True)
    safe_sk = torch.where(sk > 0.0, sk, torch.ones_like(sk))
    k_norm = torch.where(sk > 0.0, k_cent / safe_sk, torch.zeros_like(k_cent))
    cov = torch.matmul(k_norm.transpose(-1, -2), k_norm) / float(n_tot)
    evals_n, evecs = symmetric_jacobi_eigh_v80(cov, n_sweeps=n_sweeps)
    return evals_n.clamp_min(0.0), sk.squeeze(-1), evecs


@torch.no_grad()
def power_iteration_pca_basis_v80(
    k: Tensor,
    *,
    sink_len: int = 4,
    n_sweeps: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Per-KV-head scale-invariant Karhunen-Loève PCA eigenpairs ``(evals [H_kv, D], U [H_kv, D, D])``."""
    evals_n, sk_max, evecs = _pca_normalized_spectrum_v80(k, sink_len=sink_len, n_sweeps=n_sweeps)
    return evals_n * (sk_max * sk_max), evecs


@torch.no_grad()
def value_hadamard_probe_tensors_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    w_o: Tensor | None = None,
    sink_len: int = 4,
    page_size: int = 16,
    sample_q: int = 32,
) -> dict[str, Tensor]:
    """Pure-GPU tensor probe for Value-Hadamard ``offlineReadout`` invariance & FP16 dynamic-range compression."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device

    v_rot = fwht_last_dim_v80(v.to(torch.float64)).to(v.dtype)
    tree_orig = build_peeled_dyadic_tree_v80(k, v, sink_len=sink_len, page_size=page_size, m_out=0)
    tree_rot = build_peeled_dyadic_tree_v80(k, v_rot, sink_len=sink_len, page_size=page_size, m_out=0)

    def _level_maxes(tr: Any) -> dict[str, Tensor]:
        lvls = tr.node_level
        has_n = tr.counts > 0.0
        v_abs = torch.where(has_n.unsqueeze(-1), tr.v_sum.abs(), torch.zeros_like(tr.v_sum))
        c_abs = torch.where(has_n.unsqueeze(-1).unsqueeze(-1), tr.c_cent.abs(), torch.zeros_like(tr.c_cent))
        m_ge1 = (lvls >= 1).reshape(1, 1, -1)
        m_ge4 = (lvls >= 4).reshape(1, 1, -1)
        return {
            "v_max_all": v_abs.amax(),
            "c_max_all": c_abs.amax(),
            "c_max_ge1": torch.where(m_ge1.unsqueeze(-1).unsqueeze(-1), c_abs, torch.zeros_like(c_abs)).amax(),
            "c_max_ge4": torch.where(m_ge4.unsqueeze(-1).unsqueeze(-1), c_abs, torch.zeros_like(c_abs)).amax(),
        }

    m_orig = _level_maxes(tree_orig)
    m_rot = _level_maxes(tree_rot)

    # Strictly sub-quadratic sampled causal readout check: q_s < t_len when t_len > 1 (NEVER [B, H, T, T]!)
    q_s = min(max(1, int(sample_q)), max(1, t_len - 1)) if t_len > 1 else 1
    if q_s == 1:
        q_idx = torch.full((1,), max(0, t_len - 1), device=dev, dtype=torch.int64)
    else:
        q_idx = torch.linspace(0, max(0, t_len - 1), steps=q_s, device=dev).round().to(torch.int64)
    q_sub = q.index_select(2, q_idx).to(torch.float64) * (1.0 / math.sqrt(float(d_h)))
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(torch.float64)
    v_exp = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(torch.float64)
    vr_exp = (v_rot.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v_rot).to(torch.float64)
    k_pos = torch.arange(t_len, device=dev, dtype=torch.int64)
    causal = (k_pos[None, :] <= q_idx[:, None]).reshape(1, 1, q_s, t_len)
    sc = torch.matmul(q_sub, k_exp.transpose(-1, -2))
    probs = torch.softmax(torch.where(causal, sc, torch.full_like(sc, -float("inf"))), dim=-1)
    o_orig = torch.matmul(probs, v_exp)
    o_rot = torch.matmul(probs, vr_exp)
    o_unrot = fwht_last_dim_v80(o_rot)
    readout_err = (o_unrot - o_orig).abs().amax()

    if w_o is not None:
        w64 = w_o.to(device=dev, dtype=torch.float64)
        w_heads = w64.reshape(int(w64.size(0)), h_q, d_h)
        w_fused = fwht_last_dim_v80(w_heads).reshape(int(w64.size(0)), h_q * d_h)
        y_orig = F.linear(o_orig.transpose(1, 2).reshape(b_sz, q_s, h_q * d_h), w64)
        y_fused = F.linear(o_rot.transpose(1, 2).reshape(b_sz, q_s, h_q * d_h), w_fused)
        proj_err = (y_fused - y_orig).abs().amax()
    else:
        proj_err = readout_err

    return {
        "orig_v_max": m_orig["v_max_all"],
        "rot_v_max": m_rot["v_max_all"],
        "orig_c_max_all": m_orig["c_max_all"],
        "rot_c_max_all": m_rot["c_max_all"],
        "orig_c_max_ge1": m_orig["c_max_ge1"],
        "rot_c_max_ge1": m_rot["c_max_ge1"],
        "orig_c_max_ge4": m_orig["c_max_ge4"],
        "rot_c_max_ge4": m_rot["c_max_ge4"],
        "readout_invariance_err": readout_err,
        "fused_wo_invariance_err": proj_err,
    }


def _format_value_hadamard_v80(t_map: dict[str, Tensor]) -> dict[str, float | bool]:
    """Convert pure-GPU ``value_hadamard_probe_tensors_v80`` output to host summary outside forward hooks."""
    res: dict[str, float | bool] = {k_n: float(val.item()) for k_n, val in t_map.items()}
    oc = max(float(res["orig_c_max_all"]), 1.0e-30)
    rc = float(res["rot_c_max_all"])
    res["c_compression_ratio"] = float(oc / max(rc, 1.0e-30)) if rc > 0.0 else 1.0
    res["orig_c_fits_fp16"] = float(res["orig_c_max_all"]) < FP16_MAX_V80
    res["rot_c_fits_fp16"] = float(res["rot_c_max_all"]) < FP16_MAX_V80
    res["rot_c_ge4_fits_fp16"] = float(res["rot_c_max_ge4"]) < FP16_MAX_V80
    return res


@torch.no_grad()
def value_hadamard_probe_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    w_o: Tensor | None = None,
    sink_len: int = 4,
    page_size: int = 16,
    sample_q: int = 32,
) -> dict[str, float | bool]:
    """Host-readable summary of offline Value-Hadamard compression & FP16 ceiling safety."""
    return _format_value_hadamard_v80(
        value_hadamard_probe_tensors_v80(
            q, k, v, w_o=w_o, sink_len=sink_len, page_size=page_size, sample_q=sample_q
        )
    )


@torch.no_grad()
def basis_box_width_probe_tensors_v80(
    q: Tensor,
    k: Tensor,
    *,
    sink_len: int = 4,
    page_size: int = 16,
    local_window: int = 0,
    sample_q: int = 32,
    n_sweeps: int | None = None,
    pca_basis: Tensor | None = None,
    z_ref: Tensor | None = None,
) -> dict[str, Tensor]:
    """Strictly-causal pure-GPU comparison of ``Box``, ``Ball``, and ``Box ∩ Ball`` across orig/Hadamard/PCA."""
    lw = int(local_window)
    p_sz = int(page_size)
    s_len = int(sink_len)
    if lw < 0 or p_sz < 1 or s_len < 0:
        raise ValueError(f"Invalid basis probe params: local_window={lw}, page_size={p_sz}, sink_len={s_len}")
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    n_leaves = max(0, t_len - s_len) // p_sz
    n_blk = n_leaves * p_sz
    if n_leaves == 0:
        z = torch.zeros((h_q,), device=dev, dtype=torch.float64)
        return {
            "orig_box_mean": z, "had_box_mean": z, "pca_box_mean": z,
            "orig_ball_mean": z, "had_ball_mean": z, "pca_ball_mean": z,
            "orig_inter_mean": z, "had_inter_mean": z, "pca_inter_mean": z,
            "ball_invariance_err": torch.zeros((), device=dev, dtype=torch.float64),
        }

    q_s = min(max(1, int(sample_q)), max(1, t_len - 1)) if t_len > 1 else 1
    q_min = min(t_len - 1, s_len + lw + p_sz - 1)
    if q_s == 1:
        q_idx = torch.full((1,), max(0, t_len - 1), device=dev, dtype=torch.int64)
    else:
        q_idx = torch.linspace(q_min, t_len - 1, steps=q_s, device=dev).round().to(torch.int64).clamp(0, t_len - 1)

    p_hi_q = ((q_idx - lw + 1 - s_len).clamp_min(0) // p_sz).clamp_max(n_leaves)
    pg_ar = torch.arange(n_leaves, device=dev, dtype=torch.int64)
    causal_pg = (pg_ar[None, :] < p_hi_q[:, None]).reshape(1, 1, q_s, n_leaves)
    c_mask_f = causal_pg.to(torch.float64)
    c_den = (c_mask_f.sum() * float(b_sz)).clamp_min(1.0)

    q_sub = q.index_select(2, q_idx).to(torch.float64) * (1.0 / math.sqrt(float(d_h)))
    k_rem = k[:, :, s_len : s_len + n_blk, :].to(torch.float64)

    # Strictly causal fixed center z_ref (sink mean or held-out z_ref — ZERO future leakage!)
    if z_ref is not None:
        z_orig = z_ref.to(device=dev, dtype=torch.float64)
        if z_orig.ndim == 2:
            z_orig = z_orig.unsqueeze(0).expand(b_sz, h_kv, d_h).contiguous()
    elif s_len > 0 and t_len > 0:
        z_orig = k[:, :, : min(s_len, t_len), :].to(torch.float64).mean(dim=2)
    else:
        z_orig = torch.zeros((b_sz, h_kv, d_h), device=dev, dtype=torch.float64)

    if pca_basis is not None:
        u_pca = pca_basis.to(device=dev, dtype=torch.float64)
    else:
        # Strictly causal default PCA: fit ONLY on prefix keys <= earliest sampled query - lw (F05!)
        q_first = (t_len - 1) if q_s == 1 else q_min
        pca_end = min(t_len, max(s_len + 1, q_first - lw + 1))
        _, u_pca = power_iteration_pca_basis_v80(k[:, :, :pca_end, :], sink_len=s_len, n_sweeps=n_sweeps)
    u_q = u_pca.repeat_interleave(g_rep, dim=0) if g_rep > 1 else u_pca

    q_had = fwht_last_dim_v80(q_sub)
    k_had = fwht_last_dim_v80(k_rem)
    z_had = fwht_last_dim_v80(z_orig)
    q_pca = torch.matmul(q_sub, u_q.unsqueeze(0))
    k_pca = torch.matmul(k_rem, u_pca.unsqueeze(0))
    z_pca = torch.matmul(z_orig.unsqueeze(2), u_pca.unsqueeze(0)).squeeze(2)

    def _measure(qb: Tensor, kb: Tensor, zb: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        kp = kb.reshape(b_sz, h_kv, n_leaves, p_sz, d_h)
        k_min = kp.amin(dim=3)
        k_max = kp.amax(dim=3)
        k_span = k_max - k_min
        rad_p = _safe_l2_norm(kp - zb[:, :, None, None, :], dim=-1).amax(dim=3)
        if g_rep > 1:
            k_min = k_min.repeat_interleave(g_rep, dim=1)
            k_max = k_max.repeat_interleave(g_rep, dim=1)
            k_span = k_span.repeat_interleave(g_rep, dim=1)
            zb_e = zb.repeat_interleave(g_rep, dim=1)
            rad_p = rad_p.repeat_interleave(g_rep, dim=1)
        else:
            zb_e = zb
        q_abs = qb.abs()
        q_pos, q_neg = F.relu(qb), -F.relu(-qb)
        w_box = torch.matmul(q_abs, k_span.transpose(-1, -2))
        u_box = torch.matmul(q_pos, k_max.transpose(-1, -2)) + torch.matmul(q_neg, k_min.transpose(-1, -2))
        l_box = torch.matmul(q_pos, k_min.transpose(-1, -2)) + torch.matmul(q_neg, k_max.transpose(-1, -2))
        q_norm = _safe_l2_norm(qb, dim=-1, keepdim=True)
        q_dot_z = (qb * zb_e.unsqueeze(2)).sum(dim=-1, keepdim=True)
        half_b = q_norm * rad_p.unsqueeze(2)
        w_ball = 2.0 * half_b
        u_int = torch.minimum(u_box, q_dot_z + half_b)
        l_int = torch.maximum(l_box, q_dot_z - half_b)
        w_int = (u_int - l_int).clamp_min(0.0)
        return (
            (w_box * c_mask_f).sum(dim=(0, 2, 3)) / c_den,
            (w_ball * c_mask_f).sum(dim=(0, 2, 3)) / c_den,
            (w_int * c_mask_f).sum(dim=(0, 2, 3)) / c_den,
        )

    ob, obl, oi = _measure(q_sub, k_rem, z_orig)
    hb, hbl, hi = _measure(q_had, k_had, z_had)
    pb, pbl, pi = _measure(q_pca, k_pca, z_pca)
    ball_err = torch.maximum((obl - hbl).abs().amax(), (obl - pbl).abs().amax())
    return {
        "orig_box_mean": ob, "had_box_mean": hb, "pca_box_mean": pb,
        "orig_ball_mean": obl, "had_ball_mean": hbl, "pca_ball_mean": pbl,
        "orig_inter_mean": oi, "had_inter_mean": hi, "pca_inter_mean": pi,
        "ball_invariance_err": ball_err,
    }


def _format_basis_box_width_v80(t_map: dict[str, Tensor]) -> dict[str, Any]:
    """Convert pure-GPU ``basis_box_width_probe_tensors_v80`` output to host report outside forward hooks."""
    ob = float(t_map["orig_box_mean"].mean().item())
    hb = float(t_map["had_box_mean"].mean().item())
    pb = float(t_map["pca_box_mean"].mean().item())
    oi = float(t_map["orig_inter_mean"].mean().item())
    hi = float(t_map["had_inter_mean"].mean().item())
    pi = float(t_map["pca_inter_mean"].mean().item())
    return {
        "orig_box_mean": ob,
        "hadamard_box_mean": hb,
        "pca_box_mean": pb,
        "hadamard_over_orig_box_ratio": hb / max(ob, 1.0e-30),
        "pca_over_orig_box_ratio": pb / max(ob, 1.0e-30),
        "pca_over_hadamard_box_ratio": pb / max(hb, 1.0e-30),
        "orig_inter_mean": oi,
        "hadamard_inter_mean": hi,
        "pca_inter_mean": pi,
        "ball_invariance_err": float(t_map["ball_invariance_err"].item()),
        "per_head_pca_over_orig_box": [
            float(a / max(b, 1.0e-30))
            for a, b in zip(t_map["pca_box_mean"].tolist(), t_map["orig_box_mean"].tolist(), strict=True)
        ],
    }


@torch.no_grad()
def basis_box_width_probe_v80(
    q: Tensor,
    k: Tensor,
    *,
    sink_len: int = 4,
    page_size: int = 16,
    local_window: int = 0,
    sample_q: int = 32,
    n_sweeps: int | None = None,
    pca_basis: Tensor | None = None,
    z_ref: Tensor | None = None,
) -> dict[str, Any]:
    """Host-readable strictly-causal post-RoPE basis dichotomy report comparing orig / Hadamard / PCA."""
    return _format_basis_box_width_v80(
        basis_box_width_probe_tensors_v80(
            q, k, sink_len=sink_len, page_size=page_size, local_window=local_window,
            sample_q=sample_q, n_sweeps=n_sweeps, pca_basis=pca_basis, z_ref=z_ref,
        )
    )
