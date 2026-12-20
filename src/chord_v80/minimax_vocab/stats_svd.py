# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streamed multi-domain FP64 statistics accumulator and pure-device weighted cluster SVD/residuals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from chord_v80.minimax_vocab.config import _INT_DTYPES, _check_int, _effective_vocab_chunk
from chord_v80.numerics.jacobi import jacobi_eigh_f64

# Re-export shared pure-device Brent-Luk cyclic Jacobi eigensolver under the legacy internal name.
_verified_jacobi_eigh_f64 = jacobi_eigh_f64


class StreamedMultiDomainStatsV80:
    """Pure-GPU FP64 multi-domain vocabulary statistics accumulator (zero ``[M, V]`` allocations)."""

    def __init__(
        self,
        n_domains: int,
        vocab_size: int,
        hidden_size: int,
        *,
        domain_names: Sequence[str] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_domains = _check_int(n_domains, "n_domains", min_val=1)
        self.vocab_size = _check_int(vocab_size, "vocab_size", min_val=2)
        self.hidden_size = _check_int(hidden_size, "hidden_size", min_val=1)
        if domain_names is not None:
            if len(domain_names) != self.n_domains:
                raise ValueError("len(domain_names) must match n_domains")
            self.domain_names = tuple(str(x) for x in domain_names)
        else:
            self.domain_names = tuple(f"domain_{i}" for i in range(self.n_domains))
        self.device = torch.device(device)

        self.input_count = torch.zeros((self.n_domains, self.vocab_size), device=self.device, dtype=torch.int64)
        self.p_sum = torch.zeros((self.n_domains, self.vocab_size), device=self.device, dtype=torch.float64)
        self.p_sq_sum = torch.zeros((self.n_domains, self.vocab_size), device=self.device, dtype=torch.float64)
        self.hidden_gram = torch.zeros(
            (self.n_domains, self.hidden_size, self.hidden_size), device=self.device, dtype=torch.float64
        )
        self.hidden_sum = torch.zeros((self.n_domains, self.hidden_size), device=self.device, dtype=torch.float64)
        self.n_tokens = torch.zeros((self.n_domains,), device=self.device, dtype=torch.int64)
        self.device_ok = torch.ones((), device=self.device, dtype=torch.bool)

    @torch.no_grad()
    def update_domain_batch(
        self,
        domain_idx: int,
        hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        lm_head_bias: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        vocab_chunk_size: int = 4096,
        context_chunk_size: int = 256,
    ) -> None:
        """Accumulate one batch of ``(hidden_states [M, d], target_ids [M], input_ids [M])`` on device."""
        d_idx = _check_int(domain_idx, "domain_idx", min_val=0, max_val=self.n_domains - 1)
        eff_v = _effective_vocab_chunk(vocab_chunk_size, self.vocab_size)
        eff_m = _check_int(context_chunk_size, "context_chunk_size", min_val=1)
        if hidden_states.ndim != 2 or int(hidden_states.shape[1]) != self.hidden_size:
            raise ValueError(f"hidden_states must be [M, {self.hidden_size}], got {tuple(hidden_states.shape)}")
        m_tot = int(hidden_states.shape[0])
        if target_ids.ndim != 1 or int(target_ids.shape[0]) != m_tot or target_ids.dtype not in _INT_DTYPES:
            raise ValueError(f"target_ids must be 1D int [{m_tot}], got {tuple(target_ids.shape)} {target_ids.dtype}")
        in_tok_src = target_ids if input_ids is None else input_ids
        if in_tok_src.ndim != 1 or int(in_tok_src.shape[0]) != m_tot or in_tok_src.dtype not in _INT_DTYPES:
            raise ValueError(f"input_ids must be 1D int [{m_tot}], got {tuple(in_tok_src.shape)} {in_tok_src.dtype}")
        if lm_head_weight.ndim != 2 or tuple(int(s) for s in lm_head_weight.shape) != (
            self.vocab_size,
            self.hidden_size,
        ):
            raise ValueError(f"lm_head_weight must be [{self.vocab_size}, {self.hidden_size}]")
        if lm_head_bias is not None and tuple(int(s) for s in lm_head_bias.shape) != (self.vocab_size,):
            raise ValueError(f"lm_head_bias must be [{self.vocab_size}]")

        dev = self.device
        h_all = hidden_states.to(device=dev)
        y_all = target_ids.to(device=dev, dtype=torch.int64)
        x_in_all = in_tok_src.to(device=dev, dtype=torch.int64)
        w_all = lm_head_weight.to(device=dev)
        b_all = None if lm_head_bias is None else lm_head_bias.to(device=dev)
        if valid_mask is None:
            v_all = torch.ones((m_tot,), device=dev, dtype=torch.bool)
        else:
            if tuple(int(s) for s in valid_mask.shape) != (m_tot,):
                raise ValueError(f"valid_mask must have shape [{m_tot}]")
            v_all = valid_mask.to(device=dev, dtype=torch.bool)

        ids_ok = (
            ((~v_all) | ((y_all >= 0) & (y_all < self.vocab_size))).all()
            & ((~v_all) | ((x_in_all >= 0) & (x_in_all < self.vocab_size))).all()
        )
        self.device_ok = self.device_ok & ids_ok & torch.isfinite(h_all).all() & torch.isfinite(w_all).all()
        if b_all is not None:
            self.device_ok = self.device_ok & torch.isfinite(b_all).all()

        x_safe = torch.where(
            v_all & (x_in_all >= 0) & (x_in_all < self.vocab_size), x_in_all, torch.zeros_like(x_in_all)
        )
        self.input_count[d_idx].scatter_add_(0, x_safe, v_all.to(torch.int64))
        self.n_tokens[d_idx] = self.n_tokens[d_idx] + v_all.to(torch.int64).sum()

        for c0 in range(0, m_tot, eff_m):
            c1 = min(c0 + eff_m, m_tot)
            h_c = h_all[c0:c1].to(dtype=torch.float64)
            v_c = v_all[c0:c1]
            v_f = v_c.to(dtype=torch.float64)
            h_masked = torch.where(
                v_c.unsqueeze(-1),
                torch.where(torch.isfinite(h_c), h_c, torch.zeros_like(h_c)),
                torch.zeros_like(h_c),
            )
            self.hidden_gram[d_idx] = self.hidden_gram[d_idx] + (h_masked.transpose(0, 1) @ h_masked)
            self.hidden_sum[d_idx] = self.hidden_sum[d_idx] + h_masked.sum(dim=0)
            self.device_ok = self.device_ok & torch.isfinite(self.hidden_gram[d_idx]).all()

            z_max = torch.full((c1 - c0,), -torch.inf, device=dev, dtype=torch.float64)
            sum_exp = torch.zeros((c1 - c0,), device=dev, dtype=torch.float64)
            for v0 in range(0, self.vocab_size, eff_v):
                v1 = min(v0 + eff_v, self.vocab_size)
                z_tile = h_masked @ w_all[v0:v1].to(dtype=torch.float64).transpose(0, 1)
                if b_all is not None:
                    z_tile = z_tile + b_all[v0:v1].to(dtype=torch.float64).unsqueeze(0)
                self.device_ok = self.device_ok & torch.isfinite(z_tile).all()
                z_safe = torch.where(torch.isfinite(z_tile), z_tile, torch.zeros_like(z_tile))
                t_max = z_safe.amax(dim=-1)
                new_max = torch.maximum(z_max, t_max)
                old_scale = torch.where(
                    torch.isfinite(z_max), torch.exp((z_max - new_max).clamp_max(0.0)), torch.zeros_like(z_max)
                )
                sum_exp = sum_exp * old_scale + torch.exp(z_safe - new_max.unsqueeze(-1)).sum(dim=-1)
                z_max = new_max
            log_sum_exp = torch.log(sum_exp.clamp_min(1e-300))

            for v0 in range(0, self.vocab_size, eff_v):
                v1 = min(v0 + eff_v, self.vocab_size)
                z_tile = h_masked @ w_all[v0:v1].to(dtype=torch.float64).transpose(0, 1)
                if b_all is not None:
                    z_tile = z_tile + b_all[v0:v1].to(dtype=torch.float64).unsqueeze(0)
                z_safe = torch.where(torch.isfinite(z_tile), z_tile, torch.zeros_like(z_tile))
                lp_tile = (z_safe - z_max.unsqueeze(-1)) - log_sum_exp.unsqueeze(-1)
                p_tile = torch.exp(lp_tile) * v_f.unsqueeze(-1)
                self.p_sum[d_idx, v0:v1] = self.p_sum[d_idx, v0:v1] + p_tile.sum(dim=0)
                self.p_sq_sum[d_idx, v0:v1] = self.p_sq_sum[d_idx, v0:v1] + p_tile.square().sum(dim=0)

    @torch.no_grad()
    def domain_row_weights_f64(
        self,
        *,
        lambda_out: float = 1.0,
        lambda_in: float = 0.05,
        lambda_prior: float = 1e-6,
        output_fisher_mode: str = "upper",
    ) -> dict[str, torch.Tensor]:
        """Compute exact per-domain row weights (``[D, V]``, FP64) logging ``f_diag`` and ``f_upper``."""
        denom = self.n_tokens.to(dtype=torch.float64).clamp_min(1.0).unsqueeze(-1)
        has_tok = (self.n_tokens > 0).unsqueeze(-1)
        f_upper = torch.where(has_tok, self.p_sum / denom, torch.zeros_like(self.p_sum))
        f_diag = torch.where(has_tok, (self.p_sum - self.p_sq_sum).clamp_min(0.0) / denom, torch.zeros_like(self.p_sum))
        f_in = torch.where(has_tok, self.input_count.to(dtype=torch.float64) / denom, torch.zeros_like(self.p_sum))
        f_out = f_upper if output_fisher_mode == "upper" else f_diag
        prior = torch.full((1, self.vocab_size), 1.0 / float(self.vocab_size), device=self.device, dtype=torch.float64)
        a_dv = float(lambda_out) * f_out + float(lambda_in) * f_in + float(lambda_prior) * prior
        return {
            "row_weights": a_dv,
            "f_upper": f_upper,
            "f_diag": f_diag,
            "f_in": f_in,
            "ok": (
                self.device_ok
                & (self.n_tokens > 0).all()
                & torch.isfinite(self.hidden_gram).all()
                & torch.isfinite(a_dv).all()
                & (a_dv > 0.0).all()
            ),
        }

    @torch.no_grad()
    def domain_hidden_second_moments_f64(self) -> torch.Tensor:
        """Per-domain normalized hidden second moment ``H_d = (1/N_d) sum h h^T`` (``[D, d, d]``, FP64)."""
        denom = self.n_tokens.to(dtype=torch.float64).clamp_min(1.0).reshape(-1, 1, 1)
        has_tok = (self.n_tokens > 0).reshape(-1, 1, 1)
        return torch.where(has_tok, self.hidden_gram / denom, torch.zeros_like(self.hidden_gram))


@torch.no_grad()
def device_spd_metric_factors_f64(
    gram_mat: torch.Tensor,
    *,
    reg: float = 1e-6,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symmetric SPD metric factor ``R = (G + reg*I)^{1/2}`` and inverse ``R_inv`` via Jacobi."""
    g64 = gram_mat.detach().to(dtype=torch.float64)
    d = int(g64.shape[0])
    dev = g64.device
    eye_d = torch.eye(d, device=dev, dtype=torch.float64)
    g_reg = 0.5 * (g64 + g64.transpose(0, 1)) + float(reg) * eye_d
    evals, evecs, ok_e, _, _ = _verified_jacobi_eigh_f64(
        g_reg, n_sweeps=n_sweeps, residual_tol=residual_tol, orth_tol=orth_tol
    )
    pos_ok = (evals.amin() > 0.0) if d > 0 else torch.ones((), device=dev, dtype=torch.bool)
    ev_pos = evals.clamp_min(1e-300)
    r_mat = (evecs * ev_pos.sqrt().unsqueeze(0)) @ evecs.transpose(0, 1)
    r_inv = (evecs * ev_pos.rsqrt().unsqueeze(0)) @ evecs.transpose(0, 1)
    inv_err = (r_mat @ r_inv - eye_d).abs().amax() if d > 0 else torch.zeros((), device=dev, dtype=torch.float64)
    ok = (
        ok_e
        & pos_ok
        & torch.isfinite(r_mat).all()
        & torch.isfinite(r_inv).all()
        & (inv_err <= max(1e-5, 10.0 * orth_tol))
    )
    return torch.where(ok, r_mat, eye_d), torch.where(ok, r_inv, eye_d), ok


@torch.no_grad()
def fit_cluster_weighted_svd_v80(
    e_cluster: torch.Tensor,
    row_weights_w: torch.Tensor,
    r_metric: torch.Tensor,
    r_metric_inv: torch.Tensor,
    max_rank: int,
    *,
    row_tile_size: int = 4096,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Pure-GPU tiled weighted cluster SVD (``MV35``) via verified Brent-Luk Jacobi."""
    t_rows, d = int(e_cluster.shape[0]), int(e_cluster.shape[1])
    dev = e_cluster.device
    r_eff = _check_int(max_rank, "max_rank", min_val=0, max_val=d)
    tile = _check_int(row_tile_size, "row_tile_size", min_val=1)

    a64 = row_weights_w.to(device=dev, dtype=torch.float64).reshape(-1)
    r64 = r_metric.to(device=dev, dtype=torch.float64)
    ri64 = r_metric_inv.to(device=dev, dtype=torch.float64)
    in_ok = (
        (int(a64.shape[0]) == t_rows)
        & torch.isfinite(a64).all()
        & (a64 >= 0.0).all()
        & torch.isfinite(r64).all()
        & torch.isfinite(ri64).all()
        & torch.isfinite(e_cluster).all()
    )
    a_safe = torch.where(in_ok, a64.clamp_min(0.0), torch.zeros_like(a64))

    gram = torch.zeros((d, d), device=dev, dtype=torch.float64)
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_tile = e_cluster[lo:hi].to(dtype=torch.float64)
        e_tile = torch.where(in_ok, e_tile, torch.zeros_like(e_tile))
        x_tile = e_tile @ r64
        w_sqrt = a_safe[lo:hi].sqrt().unsqueeze(-1)
        wx = w_sqrt * x_tile
        gram = gram + (wx.transpose(0, 1) @ wx)

    evals, q_full, ok_e, eig_res, orth_err = _verified_jacobi_eigh_f64(
        gram, n_sweeps=n_sweeps, residual_tol=residual_tol, orth_tol=orth_tol
    )
    evals_nn = evals.clamp_min(0.0)
    rev_cs = torch.flip(torch.flip(evals_nn, dims=[0]).cumsum(dim=0), dims=[0])
    ey_residuals = torch.cat((rev_cs, torch.zeros((1,), device=dev, dtype=torch.float64)), dim=0)

    q_top = q_full[:, :r_eff]
    rq = r64 @ q_top
    u_blocks: list[torch.Tensor] = []
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_tile = e_cluster[lo:hi].to(dtype=torch.float64)
        u_blocks.append(e_tile @ rq)
    u_c = (
        torch.cat(u_blocks, dim=0)
        if len(u_blocks) > 0
        else torch.zeros((0, r_eff), device=dev, dtype=torch.float64)
    )
    b_c = ri64.transpose(0, 1) @ q_top
    if r_eff > 0 and t_rows > 0:
        u_max = u_c.abs().amax(dim=0).clamp_min(1e-300)
        b_max = b_c.abs().amax(dim=0).clamp_min(1e-300)
        nz = (u_c.abs().amax(dim=0) > 0.0) & (b_c.abs().amax(dim=0) > 0.0)
        g_col = torch.where(nz, torch.sqrt(u_max / b_max), torch.ones_like(u_max))
        u_c = u_c / g_col.unsqueeze(0)
        b_c = b_c * g_col.unsqueeze(0)
    ok = in_ok & ok_e & torch.isfinite(u_c).all() & torch.isfinite(b_c).all()
    return {
        "u": torch.where(ok, u_c, torch.zeros_like(u_c)),
        "b": torch.where(ok, b_c, torch.zeros_like(b_c)),
        "q_full": q_full,
        "evals": evals_nn,
        "ey_residuals": ey_residuals,
        "eig_residual": eig_res,
        "orth_error": orth_err,
        "ok": ok,
    }


@torch.no_grad()
def fit_cluster_semitied_residuals_v80(
    e_tail: torch.Tensor,
    u_tied: torch.Tensor,
    b_tied: torch.Tensor,
    output_row_weights: torch.Tensor,
    r_metric: torch.Tensor,
    r_metric_inv: torch.Tensor,
    residual_rank: int,
    *,
    row_tile_size: int = 4096,
    n_sweeps: int | None = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Fit M2 output-only low-rank residual ``(A_c, D_c)`` targeting ``E_tail - U_tied @ B_tied^T``."""
    t_rows, d = int(e_tail.shape[0]), int(e_tail.shape[1])
    dev = e_tail.device
    u_eff = _check_int(residual_rank, "residual_rank", min_val=0, max_val=d)
    if u_eff == 0 or t_rows == 0:
        return {
            "a": torch.zeros((t_rows, u_eff), device=dev, dtype=torch.float64),
            "d": torch.zeros((d, u_eff), device=dev, dtype=torch.float64),
            "evals": torch.zeros((d,), device=dev, dtype=torch.float64),
            "ok": torch.ones((), device=dev, dtype=torch.bool),
        }

    tile = _check_int(row_tile_size, "row_tile_size", min_val=1)
    w64 = output_row_weights.to(device=dev, dtype=torch.float64).reshape(-1)
    r64 = r_metric.to(device=dev, dtype=torch.float64)
    ri64 = r_metric_inv.to(device=dev, dtype=torch.float64)
    u64 = u_tied.to(device=dev, dtype=torch.float64)
    b64 = b_tied.to(device=dev, dtype=torch.float64)

    in_ok = (
        torch.isfinite(e_tail).all()
        & torch.isfinite(u64).all()
        & torch.isfinite(b64).all()
        & torch.isfinite(w64).all()
        & (w64 >= 0.0).all()
    )
    w_safe = torch.where(in_ok, w64.clamp_min(0.0), torch.zeros_like(w64))
    bt_r = b64.transpose(0, 1) @ r64

    gram = torch.zeros((d, d), device=dev, dtype=torch.float64)
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_t = e_tail[lo:hi].to(dtype=torch.float64)
        e_t = torch.where(in_ok, e_t, torch.zeros_like(e_t))
        x_res = e_t @ r64 - u64[lo:hi] @ bt_r
        wx = w_safe[lo:hi].sqrt().unsqueeze(-1) * x_res
        gram = gram + (wx.transpose(0, 1) @ wx)

    evals, q_full, ok_e, _, _ = _verified_jacobi_eigh_f64(
        gram, n_sweeps=n_sweeps, residual_tol=residual_tol, orth_tol=orth_tol
    )
    q_top = q_full[:, :u_eff]
    rq = r64 @ q_top
    bt_rq = b64.transpose(0, 1) @ rq

    a_blocks: list[torch.Tensor] = []
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_t = e_tail[lo:hi].to(dtype=torch.float64)
        a_blocks.append(e_t @ rq - u64[lo:hi] @ bt_rq)
    a_res = torch.cat(a_blocks, dim=0)
    d_res = ri64.transpose(0, 1) @ q_top
    if u_eff > 0 and t_rows > 0:
        a_max = a_res.abs().amax(dim=0).clamp_min(1e-300)
        d_max = d_res.abs().amax(dim=0).clamp_min(1e-300)
        nz = (a_res.abs().amax(dim=0) > 0.0) & (d_res.abs().amax(dim=0) > 0.0)
        g_col = torch.where(nz, torch.sqrt(a_max / d_max), torch.ones_like(a_max))
        a_res = a_res / g_col.unsqueeze(0)
        d_res = d_res * g_col.unsqueeze(0)
    ok = in_ok & ok_e & torch.isfinite(a_res).all() & torch.isfinite(d_res).all()
    return {
        "a": torch.where(ok, a_res, torch.zeros_like(a_res)),
        "d": torch.where(ok, d_res, torch.zeros_like(d_res)),
        "evals": evals.clamp_min(0.0),
        "ok": ok,
    }


@torch.no_grad()
def compute_spectral_heterogeneity_diagnostics_v80(
    cluster_q_bases: Sequence[torch.Tensor],
    cluster_evals: Sequence[torch.Tensor],
    rank_probe: int,
) -> dict[str, Any]:
    """Compute per-cluster energy concentration and pairwise principal-subspace overlap ``||Q_a^T Q_b||_F^2 / r``."""
    c = len(cluster_q_bases)
    r = _check_int(rank_probe, "rank_probe", min_val=1)
    overlap = torch.zeros((c, c), device=cluster_q_bases[0].device, dtype=torch.float64)
    energy_frac: list[float] = []
    for i in range(c):
        ev = cluster_evals[i].to(dtype=torch.float64).clamp_min(0.0)
        tot = ev.sum().clamp_min(1e-300)
        r_i = min(r, int(ev.numel()))
        energy_frac.append(float((ev[:r_i].sum() / tot).item()))
        qi = cluster_q_bases[i][:, :r_i].to(dtype=torch.float64)
        for j in range(c):
            r_j = min(r, int(cluster_q_bases[j].shape[1]))
            qj = cluster_q_bases[j][:, :r_j].to(dtype=torch.float64)
            denom = float(max(1, min(r_i, r_j)))
            overlap[i, j] = (qi.transpose(0, 1) @ qj).square().sum() / denom
    ov_cpu = overlap.detach().to("cpu").tolist()
    off_diag = [ov_cpu[i][j] for i in range(c) for j in range(c) if i != j]
    return {
        "rank_probe": r,
        "per_cluster_energy_captured_at_r": energy_frac,
        "pairwise_subspace_overlap": ov_cpu,
        "mean_off_diagonal_overlap": (sum(off_diag) / float(len(off_diag))) if off_diag else 1.0,
        "min_off_diagonal_overlap": min(off_diag) if off_diag else 1.0,
    }
