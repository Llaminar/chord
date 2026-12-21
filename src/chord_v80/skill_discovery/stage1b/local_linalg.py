# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU FP64 CUDAGraph blocked Cholesky, multi-stage deflated Gram SVD & exact/Gaussian subspace."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.numerics.triton_eigh import replay_or_capture_cuda_graph
from chord_v80.skill_discovery.functional_transport import (
    _complete_orthonormal_columns_f64,
    _mgs2_col_basis_f64,
)
from chord_v80.skill_discovery.stage1b.config import MAX_SAFE_GRAM_DIM_LIMIT_V80

_MAX_CHOL_GRAPH_PANEL_DIM = 256
_MAX_CHOL_GRAPH_CACHE_BYTES = 32 * 1024 * 1024
_CHOL_PANEL_GRAPH_CACHE: dict[Any, dict[str, Any]] = {}


def clear_chol_panel_graph_cache_v80() -> None:
    """Release cached static CUDA graphs for fixed-size Cholesky panels."""
    _CHOL_PANEL_GRAPH_CACHE.clear()


def _is_fake_tensor(t: Tensor) -> bool:
    return type(t) is not torch.Tensor and "FakeTensor" in type(t).__name__


def _can_capture_chol_graph(t: Tensor) -> bool:
    """True iff ``t`` is a real (non-Fake) CUDA tensor eligible for 1-launch static CUDAGraph replay."""
    return (
        t.device.type == "cuda"
        and torch.cuda.is_available()
        and not _is_fake_tensor(t)
        and not torch.cuda.is_current_stream_capturing()
    )


def _chol_entry_bytes(entry: Any) -> int:
    """Count exact retained static input/output tensor bytes of a cached Cholesky graph entry."""
    return sum(int(t.numel()) * int(t.element_size()) for grp in ("in", "out") for t in entry.get(grp, ()))


def _evict_chol_graph_cache_bytes(needed_bytes: int) -> None:
    """Enforce ``_MAX_CHOL_GRAPH_CACHE_BYTES`` ceiling across retained Cholesky panel graph entries."""
    while _CHOL_PANEL_GRAPH_CACHE and (
        sum(_chol_entry_bytes(ent) for ent in _CHOL_PANEL_GRAPH_CACHE.values()) + int(needed_bytes)
        > _MAX_CHOL_GRAPH_CACHE_BYTES
    ):
        _CHOL_PANEL_GRAPH_CACHE.pop(next(iter(_CHOL_PANEL_GRAPH_CACHE)))


@torch.no_grad()
def _eigh_f64(mat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Dispatch FP64 eigh with static CUDAGraph enabled for bounded shapes (<=1536) and eager Triton above."""
    return jacobi_eigh_f64(mat, use_cuda_graph=(int(mat.shape[0]) <= 1536))


@torch.no_grad()
def _chol_base_f64(a: Tensor, diag_floor: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Unblocked lower Cholesky + inverse on [m, m] SPD block (m <= 16) with scale-aware pivot guard."""
    m = int(a.shape[0])
    l_mat = torch.zeros_like(a)
    ok = torch.isfinite(a).all() & torch.isfinite(diag_floor).all()
    for j in range(m):
        diag_v = a[j, j] - (l_mat[j, :j] * l_mat[j, :j]).sum() if j > 0 else a[j, j]
        piv_ok = torch.isfinite(diag_v) & (diag_v > diag_floor)
        ok = ok & piv_ok
        ljj = torch.where(piv_ok, torch.sqrt(diag_v.clamp_min(1e-300)), torch.ones_like(diag_v))
        l_mat[j, j] = ljj
        if j + 1 < m:
            col = a[j + 1 :, j] - (l_mat[j + 1 :, :j] @ l_mat[j, :j]) if j > 0 else a[j + 1 :, j]
            l_mat[j + 1 :, j] = torch.where(piv_ok, col / ljj, torch.zeros_like(col))
    inv = torch.zeros_like(l_mat)
    for i in range(m):
        d_i = l_mat[i, i]
        d_ok = torch.isfinite(d_i) & (d_i > 0.0)
        inv_ii = torch.where(d_ok, 1.0 / d_i.clamp_min(1e-150), torch.zeros_like(d_i))
        inv[i, i] = inv_ii
        if i > 0:
            inv[i, :i] = torch.where(d_ok, -(l_mat[i, :i] @ inv[:i, :i]) * inv_ii, torch.zeros_like(inv[i, :i]))
    ok = ok & torch.isfinite(l_mat).all() & torch.isfinite(inv).all()
    return l_mat, inv, ok


@torch.no_grad()
def _chol_block_f64(a: Tensor, diag_floor: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Recursive lower Cholesky + simultaneous inverse on diagonal panel [m, m] via matmul."""
    m = int(a.shape[0])
    if m <= 16:
        return _chol_base_f64(a, diag_floor)
    mid = m // 2
    l11, inv11, ok1 = _chol_block_f64(a[:mid, :mid], diag_floor)
    l21 = a[mid:, :mid] @ inv11.transpose(0, 1)
    l22, inv22, ok2 = _chol_block_f64(a[mid:, mid:] - l21 @ l21.transpose(0, 1), diag_floor)
    inv21 = -(inv22 @ (l21 @ inv11))
    z12 = torch.zeros((mid, m - mid), dtype=a.dtype, device=a.device)
    l_mat = torch.cat([torch.cat([l11, z12], dim=1), torch.cat([l21, l22], dim=1)], dim=0)
    inv_l = torch.cat([torch.cat([inv11, z12], dim=1), torch.cat([inv21, inv22], dim=1)], dim=0)
    ok = ok1 & ok2 & torch.isfinite(l_mat).all() & torch.isfinite(inv_l).all()
    return l_mat, inv_l, ok


@torch.no_grad()
def _chol_block_cached_f64(
    a: Tensor, diag_floor: Tensor | None = None, *, use_cuda_graph: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Execute ``_chol_block_f64`` via 1-launch static CUDAGraph replay (``<= 256`` panel, ``<= 32 MiB`` cache)."""
    m = int(a.shape[0])
    floor_t = (
        diag_floor.to(device=a.device, dtype=torch.float64)
        if diag_floor is not None
        else (1e-13 * a.diagonal().abs().amax().clamp_min(1e-300))
    )
    if use_cuda_graph and 16 < m <= _MAX_CHOL_GRAPH_PANEL_DIM and _can_capture_chol_graph(a):
        key = (m, str(a.device))
        cache_key: Any = (
            (key, int(torch.cuda.current_stream(a.device).cuda_stream))
            if (a.device.type == "cuda" and torch.cuda.is_available())
            else key
        )
        # Check cache hit BEFORE eviction; account for all 5 retained static tensors (3*m^2*8 + 8 + 1 bytes, R1-07)
        if cache_key not in _CHOL_PANEL_GRAPH_CACHE:
            _evict_chol_graph_cache_bytes(3 * m * m * 8 + 9)
        l_out, inv_out, ok_out = replay_or_capture_cuda_graph(
            _CHOL_PANEL_GRAPH_CACHE, key, _chol_block_f64, (a.contiguous(), floor_t.reshape(()))
        )
        return l_out, inv_out, ok_out
    return _chol_block_f64(a, floor_t)


@torch.no_grad()
def cholesky_factor_inplace_f64(
    mat: Tensor, *, block_size: int = 128, use_cuda_graph: bool = True
) -> tuple[list[Tensor], Tensor]:
    """In-place blocked FP64 Cholesky using full ``mat`` as scratch (zeroes upper panel & trailing scratch).

    Checks finiteness, symmetry (``<= 1e-8`` rel), and scale-aware pivot positivity (``> 1e-13 * max_diag``);
    on any invalid/singular/indefinite/asymmetric input sets ``ok=False`` and zeroes ``mat`` & ``diag_invs``.
    ``cholesky_solve_factored_f64`` reads strictly the lower off-diagonal blocks of ``mat`` and ``diag_invs``.
    """
    n = int(mat.shape[0])
    b = max(16, int(block_size))
    in_fin = torch.isfinite(mat).all()
    a_clean = torch.where(in_fin, mat, torch.zeros_like(mat))
    scale_m = a_clean.abs().amax().clamp_min(1e-300)
    sym_ok = in_fin & (((a_clean - a_clean.transpose(0, 1)).abs().amax() / scale_m) <= 1e-8)
    diag_floor = 1e-13 * a_clean.diagonal().abs().amax().clamp_min(1e-300)
    mat.copy_(torch.where(sym_ok, 0.5 * (a_clean + a_clean.transpose(0, 1)), torch.zeros_like(mat)))

    diag_invs: list[Tensor] = []
    ok = sym_ok
    for j0 in range(0, n, b):
        j1 = min(n, j0 + b)
        l_jj, inv_jj, ok_j = _chol_block_cached_f64(
            mat[j0:j1, j0:j1], diag_floor, use_cuda_graph=use_cuda_graph
        )
        ok = ok & ok_j
        mat[j0:j1, j0:j1].copy_(l_jj)
        diag_invs.append(inv_jj)
        if j1 < n:
            l_21 = mat[j1:, j0:j1] @ inv_jj.transpose(0, 1)
            mat[j1:, j0:j1].copy_(l_21)
            mat[j1:, j1:].addmm_(l_21, l_21.transpose(0, 1), beta=1.0, alpha=-1.0)
    ok = ok & torch.isfinite(mat).all()
    mat.copy_(torch.where(ok, mat, torch.zeros_like(mat)))
    safe_invs = [torch.where(ok, iv, torch.zeros_like(iv)) for iv in diag_invs]
    return safe_invs, ok


@torch.no_grad()
def _chol_forward_sub_f64(
    l_mat: Tensor, diag_invs: Sequence[Tensor], rhs: Tensor, *, block_size: int = 128
) -> Tensor:
    """Blocked lower forward substitution ``L Y = rhs`` reading only strict lower ``l_mat`` & ``diag_invs``."""
    n = int(l_mat.shape[0])
    b = max(16, int(block_size))
    y = rhs.clone()
    for bi, j0 in enumerate(range(0, n, b)):
        j1 = min(n, j0 + b)
        y_j = diag_invs[bi] @ y[j0:j1]
        y[j0:j1].copy_(y_j)
        if j1 < n:
            y[j1:].addmm_(l_mat[j1:, j0:j1], y_j, beta=1.0, alpha=-1.0)
    return y


@torch.no_grad()
def cholesky_solve_factored_f64(
    l_mat: Tensor, diag_invs: Sequence[Tensor], rhs: Tensor, *, block_size: int = 128
) -> Tensor:
    """Blocked solve ``(L L^T) X = rhs`` reading only strict lower off-diagonal ``l_mat`` & ``diag_invs``."""
    n = int(l_mat.shape[0])
    b = max(16, int(block_size))
    rhs_fin = torch.isfinite(rhs).all()
    y = _chol_forward_sub_f64(l_mat, diag_invs, torch.where(rhs_fin, rhs, torch.zeros_like(rhs)), block_size=b)
    for bi in range(len(diag_invs) - 1, -1, -1):
        j0 = bi * b
        j1 = min(n, j0 + b)
        x_j = diag_invs[bi].transpose(0, 1) @ y[j0:j1]
        y[j0:j1].copy_(x_j)
        if j0 > 0:
            y[:j0].addmm_(l_mat[j0:j1, :j0].transpose(0, 1), x_j, beta=1.0, alpha=-1.0)
    return torch.where(rhs_fin & torch.isfinite(y).all(), y, torch.zeros_like(y))


@torch.no_grad()
def _chol_cond_lower_bound_f64(
    l_mat: Tensor,
    diag_invs: Sequence[Tensor],
    sol_mat: Tensor,
    lam_max_lb: Tensor,
    *,
    block_size: int = 128,
) -> Tensor:
    """Deterministic solution-driven + structural inverse-power lower bound on ``kappa_2(L L^T)`` (R1-04)."""
    n = int(l_mat.shape[0])
    dev = l_mat.device
    idx = torch.arange(n, dtype=torch.float64, device=dev)
    idx_i = torch.arange(n, dtype=torch.int64, device=dev)
    d_s = int(sol_mat.shape[1])
    c_idx = torch.arange(d_s, dtype=torch.float64, device=dev)
    w_comb = torch.stack([torch.ones_like(c_idx), torch.cos((c_idx + 0.5) * 1.37)], dim=1)
    probes = [
        torch.ones((n, 1), dtype=torch.float64, device=dev),
        torch.where((idx_i % 2) == 0, 1.0, -1.0).to(torch.float64).unsqueeze(1),
        torch.where(idx_i == (n - 1), 1.0, 0.0).to(torch.float64).unsqueeze(1),
        sol_mat @ w_comb,
    ]
    for k_c in range(1, 6):
        probes.append(torch.cos((idx + 0.5) * (float(k_c) * math.pi / float(n))).unsqueeze(1))
    v = torch.cat(probes, dim=1)
    v_nrm = torch.sqrt((v * v).sum(dim=0, keepdim=True).clamp_min(0.0))
    v = torch.where(v_nrm > 0.0, v / v_nrm.clamp_min(1e-300), torch.zeros_like(v))
    inv_norm_lb = torch.stack([(iv * iv).sum(dim=1).amax() for iv in diag_invs]).amax()
    for _ in range(4):
        u = cholesky_solve_factored_f64(l_mat, diag_invs, v, block_size=block_size)
        u_nrm = torch.sqrt((u * u).sum(dim=0).clamp_min(0.0))
        inv_norm_lb = torch.maximum(inv_norm_lb, u_nrm.amax())
        v = torch.where((u_nrm > 0.0).unsqueeze(0), u / u_nrm.clamp_min(1e-300).unsqueeze(0), torch.zeros_like(u))
    return lam_max_lb * inv_norm_lb


@torch.no_grad()
def _chol_qr_step_f64(u: Tensor, sel_f: Tensor, *, block_size: int = 128) -> Tensor:
    """Descending-order CholeskyQR step ``Q = U L^{-T}`` via lower forward solve (zero upward mode mixing)."""
    g = u.transpose(0, 1) @ u + torch.diag(1.0 - sel_f)
    g = 0.5 * (g + g.transpose(0, 1))
    invs, ok_c = cholesky_factor_inplace_f64(g, block_size=block_size)
    qt = _chol_forward_sub_f64(g, invs, u.transpose(0, 1), block_size=block_size)
    return torch.where(ok_c, qt.transpose(0, 1) * sel_f.unsqueeze(0), u)


@torch.no_grad()
def _unsquared_deflated_svd_f64(
    a: Tensor, *, tol_rel: float = 1e-12
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """3-stage unsquared two-sided deflated thin SVD of ``[m, k]`` (``m >= k <= 4096``) up to ``cond=1e14``.

    Each stage extracts ``u_new`` from the deflated residual ``a_rem`` (2x MGS2 off ``u_acc`` + CholeskyQR),
    computes ``v_new = a_rem^T u_new`` (mathematically annihilating ``ker(a_rem)`` — immune to Triton QR null
    leakage and squared-Gram eigenvector mixing!), and two-sided deflates ``a_rem`` for the next decade band.
    """
    m, k = int(a.shape[0]), int(a.shape[1])
    dev = a.device
    a_fin = torch.isfinite(a).all()
    ac = torch.where(a_fin, a, torch.zeros_like(a))
    a_sq = (ac * ac).sum()
    has_a = a_fin & (a_sq > 0.0)
    a_nrm = torch.sqrt(a_sq.clamp_min(1e-300))
    a_rem = torch.where(has_a, ac / a_nrm, torch.zeros_like(ac))

    u_acc = torch.zeros((m, k), dtype=torch.float64, device=dev)
    v_acc = torch.zeros((k, k), dtype=torch.float64, device=dev)
    s_acc = torch.zeros((k,), dtype=torch.float64, device=dev)
    locked = torch.zeros((k,), dtype=torch.bool, device=dev)
    idx_k = torch.arange(k, dtype=torch.int64, device=dev)
    ok_all = a_fin
    s_max_u = torch.ones((), dtype=torch.float64, device=dev)
    rank_trunc = torch.zeros((), dtype=torch.bool, device=dev)
    tol_eff = 0.999 * float(tol_rel)

    for stage_i in range(3):
        g_st = a_rem.transpose(0, 1) @ a_rem
        g_st = 0.5 * (g_st + g_st.transpose(0, 1))
        g_sc = g_st.abs().amax()
        has_g = has_a & (g_sc > 0.0)
        _, w_s, ok_s, _, _ = _eigh_f64(g_st)
        del g_st
        ok_all = ok_all & ok_s

        av_st = a_rem @ w_s
        s_st = torch.sqrt((av_st * av_st).sum(dim=0).clamp_min(0.0))
        ord_s = torch.argsort(s_st, descending=True)
        av_st, s_st = av_st.index_select(1, ord_s), s_st.index_select(0, ord_s)
        s_stage_max = s_st[:1].squeeze(0)
        if stage_i == 0:
            s_max_u = s_stage_max.clamp_min(1e-300)
        thr = torch.maximum(1e-4 * s_stage_max, tol_eff * s_max_u) if stage_i < 2 else (tol_eff * s_max_u)
        sel = has_g & (s_st > thr)
        sel_f = sel.to(torch.float64)

        u_new = (av_st / s_st.clamp_min(1e-300).unsqueeze(0)) * sel_f.unsqueeze(0)
        del av_st
        u_new = u_new - u_acc @ (u_acc.transpose(0, 1) @ u_new)
        u_new = u_new - u_acc @ (u_acc.transpose(0, 1) @ u_new)
        u_nrm = torch.sqrt((u_new * u_new).sum(dim=0).clamp_min(0.0))
        sel = sel & (u_nrm > 0.5)
        sel_f = sel.to(torch.float64)
        u_new = (u_new / u_nrm.clamp_min(1e-300).unsqueeze(0)) * sel_f.unsqueeze(0)
        u_new = _chol_qr_step_f64(u_new, sel_f)

        v_raw = a_rem.transpose(0, 1) @ u_new
        sv_new = torch.sqrt((v_raw * v_raw).sum(dim=0).clamp_min(0.0))
        sel = sel & (sv_new > tol_eff * s_max_u)
        sel_f = sel.to(torch.float64)
        v_new = (v_raw / sv_new.clamp_min(1e-300).unsqueeze(0)) * sel_f.unsqueeze(0)
        del v_raw
        v_new = v_new - v_acc @ (v_acc.transpose(0, 1) @ v_new)
        v_new = v_new - v_acc @ (v_acc.transpose(0, 1) @ v_new)
        v_nrm = torch.sqrt((v_new * v_new).sum(dim=0).clamp_min(0.0))
        sel = sel & (v_nrm > 0.5)
        sel_f = sel.to(torch.float64)
        v_new = (v_new / v_nrm.clamp_min(1e-300).unsqueeze(0)) * sel_f.unsqueeze(0)
        v_new = _chol_qr_step_f64(v_new, sel_f)
        u_new = u_new * sel_f.unsqueeze(0)

        s_keep = torch.where(sel, sv_new, torch.zeros_like(sv_new))
        ord_k = torch.argsort(s_keep, descending=True)
        sel_k, s_keep = sel.index_select(0, ord_k), s_keep.index_select(0, ord_k)
        u_new, v_new = u_new.index_select(1, ord_k), v_new.index_select(1, ord_k)
        n_loc = locked.to(torch.int64).sum()
        src_i = (idx_k - n_loc).clamp(0, k - 1)
        in_sl = (idx_k >= n_loc) & sel_k.index_select(0, src_i)
        u_acc = torch.where(in_sl.unsqueeze(0), u_new.index_select(1, src_i), u_acc)
        v_acc = torch.where(in_sl.unsqueeze(0), v_new.index_select(1, src_i), v_acc)
        s_acc = torch.where(in_sl, s_keep.index_select(0, src_i), s_acc)
        locked = locked | in_sl

        a_rem = a_rem - u_new @ (u_new.transpose(0, 1) @ a_rem)
        a_rem = a_rem - u_new @ (u_new.transpose(0, 1) @ a_rem)
        a_rem = a_rem - (a_rem @ v_new) @ v_new.transpose(0, 1)
        a_rem = a_rem - (a_rem @ v_new) @ v_new.transpose(0, 1)
        del u_new, v_new

        if stage_i == 2:
            rem_frob = torch.sqrt((a_rem * a_rem).sum().clamp_min(0.0))
            rank_trunc = has_a & (rem_frob > 1e-15 * s_max_u)

    del a_rem
    return u_acc, s_acc * a_nrm, v_acc, locked, rank_trunc, ok_all


@torch.no_grad()
def _deflated_svd_small_f64(mat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact unsquared thin SVD of small [r, r] matrix up to ``cond=1e14`` via 3-stage deflated Gram."""
    u_raw, s_ex, v_f, _, _, ok_s = _unsquared_deflated_svd_f64(mat, tol_rel=1e-15)
    return u_raw, s_ex, v_f, ok_s


@torch.no_grad()
def decompose_obstruction_scalable_f64(
    x_feat: Tensor,
    y_target: Tensor,
    *,
    rank: int,
    w_fitted: Tensor,
    tol_rel: float = 1e-12,
    pyth_tol: float = 1e-6,
) -> dict[str, Tensor]:
    """Exact rank-revealing obstruction via 3-stage unsquared two-sided deflated SVD (input/output <=4096)."""
    n, d = int(x_feat.shape[0]), int(x_feat.shape[1])
    d_out = int(y_target.shape[1])
    if min(n, d) > MAX_SAFE_GRAM_DIM_LIMIT_V80 or min(n, d_out) > MAX_SAFE_GRAM_DIM_LIMIT_V80:
        raise ValueError(
            f"decompose_obstruction_scalable_f64 requires min(n, d_in) and min(n, d_out) "
            f"<= {MAX_SAFE_GRAM_DIM_LIMIT_V80}, got X=({n}, {d}), Y=({int(y_target.shape[0])}, {d_out})"
        )
    x64, y64 = x_feat.to(torch.float64), y_target.to(torch.float64)
    w64 = w_fitted.to(device=x64.device, dtype=torch.float64)
    in_fin = torch.isfinite(x64).all() & torch.isfinite(y64).all() & torch.isfinite(w64).all()
    xc = torch.where(in_fin, x64, torch.zeros_like(x64))
    yc = torch.where(in_fin, y64, torch.zeros_like(y64))
    wc = torch.where(in_fin, w64, torch.zeros_like(w64))

    y_sq = (yc * yc).sum()
    safe_y = torch.where(y_sq > 0.0, y_sq, torch.ones_like(y_sq))
    a_mat = xc if n > d else xc.transpose(0, 1)  # [m, k] with m >= k = min(n, d)
    u_svd, s_svd, v_svd, act, rank_trunc, ok_svd = _unsquared_deflated_svd_f64(a_mat, tol_rel=float(tol_rel))
    u_orth = v_svd if n <= d else u_svd
    v_x = u_svd if n <= d else v_svd
    act_f = act.to(torch.float64)
    g_chk = u_orth.transpose(0, 1) @ u_orth - torch.diag(act_f)
    orth_err = torch.sqrt((g_chk * g_chk).sum().clamp_min(0.0))

    uy = u_orth.transpose(0, 1) @ yc
    y_proj = u_orth @ uy
    y_perp = yc - y_proj
    acc_sq = (y_perp * y_perp).sum()
    e_access = torch.where(y_sq > 0.0, acc_sq / safe_y, torch.zeros_like(y_sq))
    # Posterior subspace-leakage certificate on e_access (first-order coherent/L2 + second-order, R1-02)
    xv = xc @ v_x
    e_mat = ((y_perp.transpose(0, 1) @ xv) / s_svd.clamp_min(1e-300).unsqueeze(0)) * act_f.unsqueeze(0)
    del xv, v_x, u_svd, v_svd
    t_mode = (e_mat * uy.transpose(0, 1)).sum(dim=0)
    ea_l2 = 2.0 * torch.sqrt((t_mode * t_mode).sum().clamp_min(0.0)) / safe_y
    ea_1st = 2.0 * t_mode.sum().abs() / safe_y
    ea_2nd = (e_mat * e_mat).sum() / safe_y
    ea_cert = torch.where(y_sq > 0.0, torch.maximum(ea_l2, ea_1st) + ea_2nd, torch.zeros_like(y_sq))

    yp_g = (y_proj @ y_proj.transpose(0, 1)) if n < d_out else (y_proj.transpose(0, 1) @ y_proj)
    yp_g = 0.5 * (yp_g + yp_g.transpose(0, 1))
    ev_y, _, ok_e, _, _ = _eigh_f64(yp_g)
    ev_pos = ev_y.clamp_min(0.0)
    r_i = int(rank)
    tail_sq = ev_pos[r_i:].sum() if r_i < int(ev_pos.numel()) else torch.zeros_like(y_sq)
    e_rank = torch.where(y_sq > 0.0, tail_sq / safe_y, torch.zeros_like(y_sq))

    res = xc @ wc - yc
    fit_sq = (res * res).sum()
    e_fit = torch.where(y_sq > 0.0, fit_sq / safe_y, torch.zeros_like(y_sq))
    fit_excess = e_fit - e_access
    pyth_err = (y_sq - (acc_sq + ev_pos.sum())).abs() / safe_y
    ok = (
        in_fin & ok_svd & ok_e
        & torch.isfinite(e_fit) & torch.isfinite(e_access) & torch.isfinite(e_rank)
        & torch.isfinite(pyth_err) & torch.isfinite(ea_cert)
        & (orth_err <= 1e-8) & (pyth_err <= float(pyth_tol))
        & (ea_cert <= float(pyth_tol)) & (fit_excess >= -float(pyth_tol))
    )
    return {
        "e_access": e_access, "e_rank": e_rank, "e_fit": e_fit, "e_fit_excess": fit_excess,
        "pythagorean_rel_err": pyth_err, "basis_orth_err": orth_err,
        "numerical_rank_truncated": rank_trunc, "is_unrestricted_lower_bound": ~rank_trunc, "ok": ok,
    }


@torch.no_grad()
def _top_k_right_subspace_f64(
    xc: Tensor,
    xp: Tensor,
    *,
    k_sub: int,
    lambda_prose: float,
    exact_gram_dim_limit: int,
    seed: int = 20260902,
    n_power_iters: int = 8,
) -> tuple[Tensor, Tensor]:
    """Top-``k_sub`` orthonormal right subspace for the 128-D diagnostic comparator.

    Runs 100% deterministic exact smaller-Gram SVD whenever ``min(n_eff, d_in) <= eff_lim`` (default & cap
    ``4096``, covering all live Stage 1B refits & recipient fits with zero Gaussian probes). Strictly above
    ``eff_lim`` (> 4096 on both axes), falls back to a bounded-memory randomized Gaussian subspace diagnostic
    checked by Frobenius residual energy + Rayleigh probes (not an adversarial white-box spectral proof).
    """
    dev = xc.device
    d_in = int(xc.shape[1])
    eff_lim = min(MAX_SAFE_GRAM_DIM_LIMIT_V80, max(4, int(exact_gram_dim_limit)))
    use_prose = float(lambda_prose) > 0.0 and int(xp.shape[0]) > 0
    n_eff = int(xc.shape[0]) + (int(xp.shape[0]) if use_prose else 0)
    # Strictly select min(n_eff, d_in) Gram whenever <= eff_lim (R1-03: 161x3584 -> 161, 3073x3584 -> 3073)!
    if d_in <= eff_lim and d_in <= n_eff:
        gram = xc.transpose(0, 1) @ xc
        if use_prose:
            gram.addmm_(xp.transpose(0, 1), xp, beta=1.0, alpha=float(lambda_prose))
        gram = 0.5 * (gram + gram.transpose(0, 1))
        _, u_all, ok_e, _, _ = _eigh_f64(gram)
        return u_all[:, :k_sub], ok_e

    a_mat = torch.cat([xc, math.sqrt(float(lambda_prose)) * xp], dim=0) if use_prose else xc
    if n_eff <= eff_lim:
        m_mat = a_mat @ a_mat.transpose(0, 1)
        m_mat = 0.5 * (m_mat + m_mat.transpose(0, 1))
        ev_d, u_d, ok_d, _, _ = _eigh_f64(m_mat)
        del m_mat
        k_take = min(int(k_sub), n_eff)
        v_raw = a_mat.transpose(0, 1) @ u_d[:, :k_take]
        q_v, act_v, _ = _mgs2_col_basis_f64(v_raw, tol_rel=1e-12)
        v_init = torch.zeros((d_in, int(k_sub)), dtype=torch.float64, device=dev)
        act_init = torch.zeros((int(k_sub),), dtype=torch.bool, device=dev)
        v_init[:, :k_take] = q_v
        act_init[:k_take] = act_v & (ev_d[:k_take] > 0.0)
        u_full, ok_comp = _complete_orthonormal_columns_f64(v_init, act_init)
        return u_full, ok_d & ok_comp

    # Both n_eff and d_in exceed eff_lim: deterministic Gaussian subspace + Stiefel + Frobenius/Rayleigh cert
    a_sq = (a_mat * a_mat).sum()
    has_a = torch.isfinite(a_mat).all() & (a_sq > 0.0)
    k_p = min(d_in, int(k_sub) + min(32, max(4, int(k_sub))))
    gen: torch.Generator | None = None
    if not _is_fake_tensor(a_mat):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
    q_mat = torch.randn((d_in, k_p), generator=gen, device=dev, dtype=torch.float64)
    ok_all = torch.isfinite(a_mat).all()
    for _ in range(max(1, int(n_power_iters))):
        z_mat = a_mat.transpose(0, 1) @ (a_mat @ q_mat)
        qg = z_mat.transpose(0, 1) @ z_mat
        qg = 0.5 * (qg + qg.transpose(0, 1))
        ev_q, v_q, ok_q, _, _ = _eigh_f64(qg)
        ok_all = ok_all & ok_q
        thr = 1e-14 * ev_q[:1].clamp_min(1e-300)
        inv_s = torch.where((ev_q > thr) & (ev_q > 0.0), torch.rsqrt(ev_q.clamp_min(1e-300)), torch.zeros_like(ev_q))
        q_mat = (z_mat @ v_q) * inv_s.unsqueeze(0)

    b_small = a_mat @ q_mat
    bg = b_small.transpose(0, 1) @ b_small
    bg = 0.5 * (bg + bg.transpose(0, 1))
    ev_b, v_b, ok_b, _, _ = _eigh_f64(bg)
    u_raw = q_mat @ v_b[:, :k_sub]
    act_u = has_a & (ev_b[:k_sub] > 1e-24 * ev_b[:1].clamp_min(1e-300)) & (ev_b[:k_sub] > 0.0)
    u_full, ok_comp = _complete_orthonormal_columns_f64(u_raw, act_u)

    # Combined exact Frobenius residual energy + independent 4-probe Rayleigh optimality certificate
    gen_c: torch.Generator | None = None
    if not _is_fake_tensor(a_mat):
        gen_c = torch.Generator(device=dev)
        gen_c.manual_seed(int(seed) + 997)
    au = a_mat @ u_full
    tr_res = (a_sq - (au * au).sum()).clamp_min(0.0)
    g_p = torch.randn((d_in, 4), generator=gen_c, device=dev, dtype=torch.float64)
    for _ in range(8):
        e_g = a_mat @ g_p - au @ (u_full.transpose(0, 1) @ g_p)
        g_new = a_mat.transpose(0, 1) @ e_g - u_full @ (au.transpose(0, 1) @ e_g)
        gn = torch.sqrt((g_new * g_new).sum(dim=0).clamp_min(0.0))
        g_p = torch.where((gn > 0.0).unsqueeze(0), g_new / gn.clamp_min(1e-300).unsqueeze(0), torch.zeros_like(g_new))
    e_fin = a_mat @ g_p - au @ (u_full.transpose(0, 1) @ g_p)
    lam_res = (e_fin * e_fin).sum(dim=0).amax()
    ev_k = ev_b[k_sub - 1].clamp_min(0.0)
    ev_0 = ev_b[:1].clamp_min(0.0).squeeze(0)
    rem_dims = float(max(1, min(n_eff, d_in) - int(k_sub)))
    frob_ok = torch.isfinite(tr_res) & (tr_res <= rem_dims * (1.02 * ev_k) + 1e-10 * a_sq)
    sub_ok = (~has_a) | (torch.isfinite(lam_res) & (lam_res <= (1.02 * ev_k + 1e-10 * ev_0)) & frob_ok)
    return u_full, ok_all & ok_b & ok_comp & sub_ok
