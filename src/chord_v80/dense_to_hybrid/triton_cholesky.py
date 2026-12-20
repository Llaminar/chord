# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident 1-launch Triton FP64 Cholesky panel + TRSM kernels + CUDA Graph replay (`#1315` `B12`)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.triton_design_d import (
    _GLOBAL_CUDA_GRAPH_CACHE,
    _load_triton_source_module_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

TRITON_CHOLESKY_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_chol_panel_f64_kernel(
    A_ptr, L_ptr, OK_ptr,
    N, j0,
    B_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    MIN_DIAG: tl.constexpr,
):
    """Factorize [B_tot, B_LEN, B_LEN] diagonal Cholesky panel in 1 launch (num_warps=1, race-free)."""
    pid_b = tl.program_id(0)
    base = pid_b * N * N
    offs = tl.arange(0, BLOCK_B)
    ok_b = tl.load(OK_ptr + pid_b) != 0

    for j in range(0, B_LEN):
        k_lt = offs < j
        row_j = tl.load(L_ptr + base + (j0 + j) * N + (j0 + offs), mask=k_lt, other=0.0).to(tl.float64)
        a_jj = tl.load(A_ptr + base + (j0 + j) * N + (j0 + j)).to(tl.float64)
        diag_v = a_jj - tl.sum(row_j * row_j, axis=0)
        piv_ok = (diag_v == diag_v) & (diag_v > MIN_DIAG) & (diag_v < 1e308)
        ok_b = ok_b & piv_ok
        l_jj = tl.sqrt(tl.where(piv_ok, diag_v, 1.0))
        tl.store(L_ptr + base + (j0 + j) * N + (j0 + j), l_jj)

        i_gt = (offs > j) & (offs < B_LEN)
        l_sub = tl.load(
            L_ptr + base + (j0 + offs[:, None]) * N + (j0 + offs[None, :]),
            mask=i_gt[:, None] & k_lt[None, :],
            other=0.0,
        ).to(tl.float64)
        dot = tl.sum(l_sub * row_j[None, :], axis=1)
        a_col = tl.load(A_ptr + base + (j0 + offs) * N + (j0 + j), mask=i_gt, other=0.0).to(tl.float64)
        l_col = (a_col - dot) / l_jj
        tl.store(L_ptr + base + (j0 + offs) * N + (j0 + j), l_col, mask=i_gt)

    tl.store(OK_ptr + pid_b, tl.where(ok_b, 1, 0).to(tl.int8))


@triton.jit
def _triton_trsm_lower_f64_kernel(
    L_ptr, RHS_ptr, Y_ptr,
    N, M, j0,
    B_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Solve L_blk @ Y = RHS for [B_tot, B_LEN, M] in 1 launch (num_warps=1, race-free)."""
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    base_l = pid_b * N * N
    base_y = pid_b * B_LEN * M
    k_offs = tl.arange(0, BLOCK_B)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    for i in range(0, B_LEN):
        k_lt = k_offs < i
        l_row = tl.load(L_ptr + base_l + (j0 + i) * N + (j0 + k_offs), mask=k_lt, other=0.0).to(tl.float64)
        y_prev = tl.load(
            Y_ptr + base_y + k_offs[:, None] * M + m_offs[None, :],
            mask=k_lt[:, None] & m_mask[None, :],
            other=0.0,
        ).to(tl.float64)
        acc = tl.sum(l_row[:, None] * y_prev, axis=0)
        rhs_i = tl.load(RHS_ptr + base_y + i * M + m_offs, mask=m_mask, other=0.0).to(tl.float64)
        l_ii = tl.load(L_ptr + base_l + (j0 + i) * N + (j0 + i)).to(tl.float64)
        y_i = (rhs_i - acc) / l_ii
        tl.store(Y_ptr + base_y + i * M + m_offs, y_i, mask=m_mask)


@triton.jit
def _triton_trsm_upper_t_f64_kernel(
    L_ptr, RHS_ptr, X_ptr,
    N, M, j0,
    B_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Solve L_blk^T @ X = RHS for [B_tot, B_LEN, M] in 1 launch (num_warps=1, race-free)."""
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    base_l = pid_b * N * N
    base_x = pid_b * B_LEN * M
    k_offs = tl.arange(0, BLOCK_B)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    for step in range(0, B_LEN):
        i = B_LEN - 1 - step
        k_gt = (k_offs > i) & (k_offs < B_LEN)
        l_col = tl.load(L_ptr + base_l + (j0 + k_offs) * N + (j0 + i), mask=k_gt, other=0.0).to(tl.float64)
        x_next = tl.load(
            X_ptr + base_x + k_offs[:, None] * M + m_offs[None, :],
            mask=k_gt[:, None] & m_mask[None, :],
            other=0.0,
        ).to(tl.float64)
        acc = tl.sum(l_col[:, None] * x_next, axis=0)
        rhs_i = tl.load(RHS_ptr + base_x + i * M + m_offs, mask=m_mask, other=0.0).to(tl.float64)
        l_ii = tl.load(L_ptr + base_l + (j0 + i) * N + (j0 + i)).to(tl.float64)
        x_i = (rhs_i - acc) / l_ii
        tl.store(X_ptr + base_x + i * M + m_offs, x_i, mask=m_mask)
'''


def can_use_triton_cholesky_v80(a_mat: Tensor, n: int) -> bool:
    """Return True iff real CUDA FP64 execution with Triton is active for blocked Cholesky (`B12`)."""
    if _is_fake_mode_active() or (not a_mat.is_cuda) or (a_mat.dtype != torch.float64) or n < 32:
        return False
    return _load_triton_source_module_v80("chol_f64", TRITON_CHOLESKY_KERNEL_SRC) is not None


def triton_blocked_spd_cholesky_solve_f64_v80(
    a_flat: Tensor,  # [B_tot, N, N] FP64 contiguous
    b_flat: Tensor,  # [B_tot, N, M] FP64 contiguous
    *,
    min_diag: float = 1e-12,
    block_size: int = 32,
    use_cuda_graph: bool = True,
    triton_mod: Any | None = None,
) -> tuple[Tensor, Tensor]:
    """1-replay CUDA Graph blocked FP64 SPD Cholesky solve using Triton panels + cuBLAS GEMM Schur."""
    mod = _load_triton_source_module_v80("chol_f64", TRITON_CHOLESKY_KERNEL_SRC) if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton Cholesky kernel module is unavailable on this runtime")
    if a_flat.ndim != 3 or b_flat.ndim != 3:
        raise ValueError(
            f"Expected 3D [B, N, N] and [B, N, M] tensors, got {tuple(a_flat.shape)}, {tuple(b_flat.shape)}"
        )
    b_tot, n, n2 = int(a_flat.size(0)), int(a_flat.size(1)), int(a_flat.size(2))
    m = int(b_flat.size(2))
    if n != n2 or int(b_flat.size(0)) != b_tot or int(b_flat.size(1)) != n or b_flat.device != a_flat.device:
        raise ValueError(
            f"Incompatible shapes/devices for Triton Cholesky: A={tuple(a_flat.shape)}, B={tuple(b_flat.shape)}"
        )
    dev = a_flat.device
    blk = max(1, min(32, int(block_size)))
    block_m = 32
    a_c = a_flat.to(dtype=torch.float64).contiguous()
    b_c = b_flat.to(dtype=torch.float64).contiguous()

    def _run_solve(_a: Tensor, _b: Tensor) -> tuple[Tensor, Tensor]:
        a_sym = 0.5 * (_a + _a.transpose(-1, -2))
        ok_b = torch.isfinite(a_sym).all(dim=-1).all(dim=-1) & torch.isfinite(_b).all(dim=-1).all(dim=-1)
        a_work = torch.where(torch.isfinite(a_sym), a_sym, torch.zeros_like(a_sym)).contiguous()
        b_safe = torch.where(torch.isfinite(_b), _b, torch.zeros_like(_b)).contiguous()
        l_mat = torch.zeros((b_tot, n, n), device=dev, dtype=torch.float64)
        ok_i8 = ok_b.to(dtype=torch.int8).contiguous()

        for j0 in range(0, n, blk):
            j1 = min(n, j0 + blk)
            b_len = j1 - j0
            mod._triton_chol_panel_f64_kernel[(b_tot,)](
                a_work, l_mat, ok_i8, n, j0,
                B_LEN=b_len, BLOCK_B=32, MIN_DIAG=float(min_diag), num_warps=1,
            )
            if j1 < n:
                rem = n - j1
                rhs_t = a_work[:, j1:, j0:j1].transpose(-1, -2).contiguous()
                l21_t = torch.empty((b_tot, b_len, rem), device=dev, dtype=torch.float64)
                mod._triton_trsm_lower_f64_kernel[(b_tot, (rem + block_m - 1) // block_m)](
                    l_mat, rhs_t, l21_t, n, rem, j0,
                    B_LEN=b_len, BLOCK_B=32, BLOCK_M=block_m, num_warps=1,
                )
                l21 = l21_t.transpose(-1, -2)
                l_mat[:, j1:, j0:j1] = l21
                a_work[:, j1:, j1:] = a_work[:, j1:, j1:] - torch.matmul(l21, l21_t)

        y_mat = torch.zeros((b_tot, n, m), device=dev, dtype=torch.float64)
        m_blocks = max(1, (m + block_m - 1) // block_m)
        for i0 in range(0, n, blk):
            i1 = min(n, i0 + blk)
            b_len = i1 - i0
            rhs_i = (
                b_safe[:, i0:i1, :].contiguous()
                if i0 == 0
                else (b_safe[:, i0:i1, :] - torch.matmul(l_mat[:, i0:i1, :i0], y_mat[:, :i0, :])).contiguous()
            )
            y_blk = torch.empty((b_tot, b_len, m), device=dev, dtype=torch.float64)
            mod._triton_trsm_lower_f64_kernel[(b_tot, m_blocks)](
                l_mat, rhs_i, y_blk, n, m, i0,
                B_LEN=b_len, BLOCK_B=32, BLOCK_M=block_m, num_warps=1,
            )
            y_mat[:, i0:i1, :] = y_blk

        x_mat = torch.zeros((b_tot, n, m), device=dev, dtype=torch.float64)
        n_blks = (n + blk - 1) // blk
        for bi in range(n_blks - 1, -1, -1):
            i0 = bi * blk
            i1 = min(n, i0 + blk)
            b_len = i1 - i0
            rhs_i = (
                y_mat[:, i0:i1, :].contiguous()
                if i1 == n
                else (
                    y_mat[:, i0:i1, :] - torch.matmul(l_mat[:, i1:, i0:i1].transpose(-1, -2), x_mat[:, i1:, :])
                ).contiguous()
            )
            x_blk = torch.empty((b_tot, b_len, m), device=dev, dtype=torch.float64)
            mod._triton_trsm_upper_t_f64_kernel[(b_tot, m_blocks)](
                l_mat, rhs_i, x_blk, n, m, i0,
                B_LEN=b_len, BLOCK_B=32, BLOCK_M=block_m, num_warps=1,
            )
            x_mat[:, i0:i1, :] = x_blk

        ok_fin = (ok_i8 != 0) & torch.isfinite(x_mat).all(dim=-1).all(dim=-1)
        x_out = torch.where(ok_fin.unsqueeze(-1).unsqueeze(-1), x_mat, torch.zeros_like(x_mat))
        return x_out, ok_fin

    g_key = ("chol_f64", str(dev), b_tot, n, m, blk, float(min_diag))
    return _GLOBAL_CUDA_GRAPH_CACHE.run_or_capture(
        g_key,
        (a_c, b_c),
        _run_solve,
        enable_graph=use_cuda_graph and (triton_mod is None),
    )
