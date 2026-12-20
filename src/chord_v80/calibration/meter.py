# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU FP64 Mahalanobis spectral-saturation meter with Cholesky refresh & Jacobi audit."""

from __future__ import annotations

import math

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import torch
from torch import Tensor

from chord_v80.calibration.constants import (
    _canonicalize_device_v80,
    _check_bool,
    _check_float,
    _check_int,
    _gram_invariants_gpu_v80,
    _symmetrize_safe_v80,
)
from chord_v80.numerics.jacobi import lanczos_lam_max_f64


class MahalanobisSaturationMeterGPU:
    """Pure-GPU FP64 Mahalanobis spectral-saturation meter (`§4.8`, `Chord.V80.CalibrationCoverage`):
    - Exact rank-one Sherman–Morrison inverse updates (`shermanMorrison`) and log-det
      innovations (`rankOneDet`, `innovation`, `potential`, `highCount`),
    - Scale-normalized, asymmetry-verified Cholesky refresh (`refresh`) with condition bound
      and log-gain consistency verification,
    - Explicit separation of raw information-meter leverage vs normalized distributional
      leverage (`§4.10`: `M_sum = W * (P + (mu/W) I)`),
    - Pure-GPU Ky Fan & generalized spectral audit (`spectral_audit`) using repository
      Brent–Luk Jacobi (`mv80._verified_jacobi_eigh_f64`) + `cholesky_ex` + `solve_triangular`
      with ZERO `linalg.eigh` / `linalg.svd` / host syncs!"""

    def __init__(
        self,
        d: int,
        *,
        device: torch.device,
        mu: float,
        delta: float,
        norm_bound: float,
        refresh_every: int = 256,
        inverse_residual_tol: float = 1e-8,
        max_condition_bound: float = 1e10,
        self_test_only: bool = False,
    ) -> None:
        self.d = _check_int(d, "d", min_val=1)
        self.device = _canonicalize_device_v80(device)
        _check_bool(self_test_only, "self_test_only")
        if self.device.type != "cuda" and not self_test_only:
            raise ValueError(
                f"MahalanobisSaturationMeterGPU requires a CUDA device in production (`#666`); "
                f"got {self.device} with self_test_only=False"
            )
        self.mu = _check_float(mu, "mu", min_val=0.0, strict_min=True)
        self.delta = _check_float(delta, "delta", min_val=0.0, strict_min=True)
        self.norm_bound = _check_float(norm_bound, "norm_bound", min_val=0.0, strict_min=True)
        self.refresh_every = _check_int(refresh_every, "refresh_every", min_val=1)
        self.inverse_residual_tol = _check_float(
            inverse_residual_tol, "inverse_residual_tol", min_val=0.0, strict_min=True
        )
        self.max_condition_bound = _check_float(max_condition_bound, "max_condition_bound", min_val=1.0)
        self.self_test_only = self_test_only
        self._attempt_counter: int = 0

        eye = torch.eye(self.d, device=self.device, dtype=torch.float64)
        self.M: Tensor = eye * self.mu
        self.C: Tensor = eye / self.mu
        self.log_det: Tensor = torch.full((), self.d * math.log(self.mu), device=self.device, dtype=torch.float64)
        self.log_gain: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.weight_sum: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.n_selected: Tensor = torch.zeros((), device=self.device, dtype=torch.int64)
        self.high_innovation_count: Tensor = torch.zeros((), device=self.device, dtype=torch.int64)
        self.numerical_ok: Tensor = torch.ones((), device=self.device, dtype=torch.bool)
        self.inverse_residual: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.condition_bound: Tensor = torch.ones((), device=self.device, dtype=torch.float64)
        self.log_gain_discrepancy: Tensor = torch.zeros((), device=self.device, dtype=torch.float64)
        self.last_pool_exhausted: Tensor = torch.zeros((), device=self.device, dtype=torch.bool)

    def _validate_feature_tensor(self, x: Tensor, *, ndim: int) -> None:
        if x.ndim != ndim or int(x.shape[-1]) != self.d:
            raise ValueError(f"Expected {ndim}D tensor with last dim {self.d}, got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise ValueError(f"Expected floating-point feature tensor, got {x.dtype}")
        if x.device != self.device:
            raise ValueError(f"Feature device {x.device} != meter device {self.device}")

    @torch.no_grad()
    def probe(self, x: Tensor) -> Tensor:
        """Single-vector squared Mahalanobis leverage `x^T C x` (`lev`, FP64 on device)."""
        self._validate_feature_tensor(x, ndim=1)
        x64 = x.to(dtype=torch.float64)
        y = self.C @ x64
        return torch.dot(x64, y)

    @torch.no_grad()
    def probe_batch(self, x: Tensor) -> Tensor:
        """Batched leverage probes `[(X C)_i · X_i]` without forming `[N, N]` (`§4.8.4`)."""
        self._validate_feature_tensor(x, ndim=2)
        x64 = x.to(dtype=torch.float64)
        y = x64 @ self.C
        return (y * x64).sum(dim=-1)

    @torch.no_grad()
    def update(
        self,
        x: Tensor,
        *,
        weight: Tensor | None = None,
        accept: Tensor | None = None,
    ) -> Tensor:
        """Numerically guarded rank-one Sherman–Morrison update (`§4.8.5`, `shermanMorrison`, `innovation`).
        Strictly positive weights required for committed observations; invalid selected inputs
        flip `numerical_ok = False` without corrupting state."""
        self._validate_feature_tensor(x, ndim=1)
        x64 = x.to(dtype=torch.float64)
        if weight is None:
            w = torch.ones((), device=self.device, dtype=torch.float64)
        else:
            if weight.device != self.device or int(weight.numel()) != 1:
                raise ValueError(f"weight must be scalar tensor on {self.device}")
            w = weight.reshape(()).to(dtype=torch.float64)
        if accept is None:
            selected = torch.ones((), device=self.device, dtype=torch.bool)
        else:
            if accept.device != self.device or int(accept.numel()) != 1:
                raise ValueError(f"accept must be scalar bool tensor on {self.device}")
            selected = accept.reshape(()).to(dtype=torch.bool)

        valid_input = torch.isfinite(x64).all() & torch.isfinite(w) & (w > 0.0)
        safe_w = torch.where(valid_input, w, torch.zeros_like(w))
        safe_x = torch.where(valid_input, x64, torch.zeros_like(x64))
        # §2.7 / B03: Enforce unweighted feature norm bound `||x|| <= B` so `sum w_t ||x_t||^2 <= W * B^2`
        # and the elliptical potential upper bound `d * log(1 + W * B^2 / (d * mu))` ALWAYS holds!
        norm_ok = safe_x.square().sum() <= (self.norm_bound * self.norm_bound) * (1.0 + 1e-12)
        h = safe_x * torch.sqrt(safe_w)

        y = self.C @ h
        lev_raw = torch.dot(h, y)
        valid_update = valid_input & norm_ok & torch.isfinite(y).all() & torch.isfinite(lev_raw) & (lev_raw >= -1e-12)
        lev_safe = torch.where(valid_update, lev_raw.clamp_min(0.0), torch.zeros_like(lev_raw))
        commit = selected & valid_update & self.numerical_ok

        alpha = commit.to(dtype=torch.float64)
        h_commit = h * alpha
        y_commit = torch.where(commit, y, torch.zeros_like(y))

        self.M.add_(torch.outer(h_commit, h_commit))
        self.C.sub_(torch.outer(y_commit, y_commit) / (1.0 + lev_safe))

        inc = torch.where(commit, torch.log1p(lev_safe), torch.zeros_like(lev_safe))
        self.log_det.add_(inc)
        self.log_gain.add_(inc)
        self.weight_sum.add_(torch.where(commit, safe_w, torch.zeros_like(safe_w)))
        self.n_selected.add_(commit.to(dtype=torch.int64))
        self.high_innovation_count.add_((commit & (lev_safe >= self.delta)).to(dtype=torch.int64))
        self.numerical_ok.logical_and_((~selected) | valid_update)

        self._attempt_counter += 1
        if self._attempt_counter % self.refresh_every == 0:
            self.refresh()
        return lev_raw

    @torch.no_grad()
    def update_batch(
        self,
        x_batch: Tensor,
        *,
        weights: Tensor | None = None,
        accept: Tensor | None = None,
        block_size: int = 64,
    ) -> None:
        """Exact Block-Woodbury + Cholesky Schur-complement batch update (`O(K d^2 / B)` HBM traffic).

        Mathematically identical to calling ``update(x_batch[i], weight=..., accept=...)`` sequentially:
        for each block of ``B`` rows, ``A_B = I_B + H_c C H_c^T = L_B L_B^T`` yields exact sequential
        innovations ``lev_t = L_B[t, t]^2 - 1``, exact ``log_gain += 2 * sum(log(diag(L_B)))``, and
        exact inverse downdate ``C -= U_B^T U_B`` where ``U_B = L_B^{-1} (H_c C)``.
        """
        self._validate_feature_tensor(x_batch, ndim=2)
        n_rows = int(x_batch.shape[0])
        if n_rows == 0:
            return
        b_sz = min(_check_int(block_size, "block_size", min_val=1), self.refresh_every)
        dev = self.device
        if weights is None:
            w_all = torch.ones((n_rows,), device=dev, dtype=torch.float64)
        else:
            if weights.device != dev or weights.ndim != 1 or int(weights.shape[0]) != n_rows:
                raise ValueError(f"weights must be [{n_rows}] on {dev}")
            w_all = weights.to(dtype=torch.float64)
        if accept is None:
            sel_all = torch.ones((n_rows,), device=dev, dtype=torch.bool)
        else:
            if accept.device != dev or accept.ndim != 1 or int(accept.shape[0]) != n_rows:
                raise ValueError(f"accept must be [{n_rows}] bool on {dev}")
            sel_all = accept.to(dtype=torch.bool)

        b_lim = (self.norm_bound * self.norm_bound) * (1.0 + 1e-12)
        for lo in range(0, n_rows, b_sz):
            hi = min(lo + b_sz, n_rows)
            m_b = hi - lo
            x64 = x_batch[lo:hi].to(dtype=torch.float64)
            w_b = w_all[lo:hi]
            sel_b = sel_all[lo:hi]

            valid_in = torch.isfinite(x64).all(dim=-1) & torch.isfinite(w_b) & (w_b > 0.0)
            safe_w = torch.where(valid_in, w_b, torch.zeros_like(w_b))
            safe_x = torch.where(valid_in.unsqueeze(-1), x64, torch.zeros_like(x64))
            norm_ok = safe_x.square().sum(dim=-1) <= b_lim
            h_b = safe_x * torch.sqrt(safe_w).unsqueeze(-1)
            y_b = h_b @ self.C
            raw_lev = (h_b * y_b).sum(dim=-1)
            valid_row = (
                valid_in & norm_ok & torch.isfinite(y_b).all(dim=-1) & torch.isfinite(raw_lev) & (raw_lev >= -1e-12)
            )

            # Match exact sequential fail-closed semantics: first bad selected row blocks all later commits
            bad_sel = sel_b & (~valid_row)
            prior_ok = (bad_sel.to(dtype=torch.int64).cumsum(dim=0) == 0) & self.numerical_ok
            commit = sel_b & valid_row & prior_ok

            alpha = commit.to(dtype=torch.float64).unsqueeze(-1)
            h_c = h_b * alpha
            y_c = torch.where(commit.unsqueeze(-1), y_b, torch.zeros_like(y_b))

            eye_b = torch.eye(m_b, device=dev, dtype=torch.float64)
            g_b = _symmetrize_safe_v80(h_c @ y_c.transpose(0, 1))
            a_b = eye_b + g_b
            l_b, info_b = torch.linalg.cholesky_ex(a_b, check_errors=False)
            diag_l = torch.diagonal(l_b)
            chol_ok = (info_b == 0) & torch.isfinite(l_b).all() & (diag_l > 0.0).all()
            l_safe = torch.where(chol_ok, l_b, eye_b)
            u_b = torch.linalg.solve_triangular(l_safe, y_c, upper=False)
            blk_ok = chol_ok & torch.isfinite(u_b).all()
            eff_commit = commit & blk_ok
            eff_scale = blk_ok.to(dtype=torch.float64)

            self.M.add_((h_c.transpose(0, 1) @ h_c) * eff_scale)
            self.C.sub_((u_b.transpose(0, 1) @ u_b) * eff_scale)

            diag_safe = torch.where(eff_commit, diag_l.clamp_min(1.0), torch.ones_like(diag_l))
            inc_sum = (2.0 * torch.log(diag_safe)).sum()
            seq_lev = (diag_safe.square() - 1.0).clamp_min(0.0)
            self.log_det.add_(inc_sum)
            self.log_gain.add_(inc_sum)
            self.weight_sum.add_(torch.where(eff_commit, safe_w, torch.zeros_like(safe_w)).sum())
            self.n_selected.add_(eff_commit.to(dtype=torch.int64).sum())
            self.high_innovation_count.add_((eff_commit & (seq_lev >= self.delta)).to(dtype=torch.int64).sum())
            self.numerical_ok.logical_and_((~bad_sel.any()) & blk_ok)

            prev_bucket = self._attempt_counter // self.refresh_every
            self._attempt_counter += m_b
            if (self._attempt_counter // self.refresh_every) > prev_bucket:
                self.refresh()

    @torch.no_grad()
    def refresh(self) -> None:
        """Overflow/underflow-proof scale-normalized Cholesky refresh (`§4.8.6`):
        checks raw asymmetry before symmetrizing, positive pivots, scale-normalized inverse
        residual, condition bound, and `|log_gain - (log_det_new - d log mu)|` consistency."""
        m_mat = self.M
        dev = self.device
        d = self.d
        eye = torch.eye(d, dtype=torch.float64, device=dev)

        finite = torch.isfinite(m_mat).all()
        m_safe = torch.where(finite, m_mat, eye)

        scale = m_safe.abs().amax()
        scale_ok = finite & torch.isfinite(scale) & (scale > 0.0)
        scale_safe = torch.where(scale_ok, scale, torch.ones_like(scale))
        m_unit = m_safe / scale_safe

        # Check asymmetry BEFORE symmetrizing!
        asym_norm = torch.linalg.vector_norm(m_unit - m_unit.transpose(0, 1))
        m_u_norm = torch.linalg.vector_norm(m_unit)
        sym_ok = scale_ok & torch.isfinite(asym_norm) & (m_u_norm > 0.0) & (asym_norm <= 1e-6 * m_u_norm)
        a_sym = _symmetrize_safe_v80(m_unit)
        a_clean = torch.where(sym_ok, a_sym, eye)

        chol, info = torch.linalg.cholesky_ex(a_clean, check_errors=False)
        diag_l = torch.diagonal(chol)
        factor_ok = sym_ok & (info == 0) & torch.isfinite(chol).all() & (diag_l > 0.0).all()
        l_safe = torch.where(factor_ok, chol, eye)

        c_unit = torch.cholesky_solve(eye, l_safe)
        c_new = c_unit / scale_safe
        c_sym = _symmetrize_safe_v80(c_new)

        # Scale-normalized residual & condition bound (immune to huge/tiny matrix scales!)
        residual = torch.linalg.vector_norm(a_clean @ c_unit - eye) / math.sqrt(float(d))
        cond_bound = torch.linalg.vector_norm(a_clean) * torch.linalg.vector_norm(c_unit)

        log_det_new = 2.0 * torch.log(torch.diagonal(l_safe).clamp_min(1e-300)).sum() + float(d) * torch.log(scale_safe)
        expected_gain = log_det_new - float(d) * math.log(self.mu)
        gain_disc = (self.log_gain - expected_gain).abs()
        gain_tol = 1e-5 * torch.maximum(torch.ones_like(expected_gain), expected_gain.abs())
        gain_ok = torch.isfinite(gain_disc) & (gain_disc <= gain_tol + 1e-6)

        ok = (
            factor_ok
            & torch.isfinite(c_new).all()
            & torch.isfinite(c_sym).all()
            & torch.isfinite(residual)
            & torch.isfinite(cond_bound)
            & torch.isfinite(log_det_new)
            & (residual <= self.inverse_residual_tol)
            & (cond_bound <= self.max_condition_bound)
            & gain_ok
        )

        self.C.copy_(torch.where(ok, c_sym, self.C))
        self.log_det.copy_(torch.where(ok, log_det_new, self.log_det))
        self.inverse_residual = residual
        self.condition_bound = cond_bound
        self.log_gain_discrepancy = gain_disc
        self.numerical_ok.logical_and_(ok)

    @torch.no_grad()
    def scan_max_leverage(
        self,
        candidates: Tensor,
        *,
        valid_mask: Tensor | None = None,
        chunk_size: int = 256,
    ) -> Tensor:
        """Chunked full residual candidate scan (`§4.9.1`). Records candidate-pool exhaustion
        separately in `self.last_pool_exhausted` so an empty pool is NEVER mistaken for evidence."""
        self._validate_feature_tensor(candidates, ndim=2)
        c_sz = _check_int(chunk_size, "chunk_size", min_val=1)
        n_cand = int(candidates.shape[0])
        if valid_mask is not None:
            if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_cand or valid_mask.device != self.device:
                raise ValueError(f"valid_mask must be [{n_cand}] on {self.device}")

        best = torch.full((), -torch.inf, dtype=torch.float64, device=self.device)
        any_valid = torch.zeros((), dtype=torch.bool, device=self.device)
        for start in range(0, n_cand, c_sz):
            stop = min(start + c_sz, n_cand)
            scores = self.probe_batch(candidates[start:stop])
            valid = (
                torch.ones_like(scores, dtype=torch.bool)
                if valid_mask is None
                else valid_mask[start:stop].to(dtype=torch.bool)
            )
            self.numerical_ok.logical_and_(((~valid) | (torch.isfinite(scores) & (scores >= -1e-12))).all())
            masked = torch.where(valid, scores.clamp_min(0.0), torch.full_like(scores, -torch.inf))
            best = torch.maximum(best, masked.amax())
            any_valid.logical_or_(valid.any())
        self.last_pool_exhausted = ~any_valid
        return torch.where(any_valid, best, torch.zeros_like(best))

    @torch.no_grad()
    def normalized_gram_and_mu(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(P_norm, mu_norm, M_norm)` per §4.10 (`M_sum = W * (P_norm + mu_norm * I)`)."""
        eye = torch.eye(self.d, device=self.device, dtype=torch.float64)
        has_w = self.weight_sum > 0.0
        safe_w = torch.where(has_w, self.weight_sum, torch.ones_like(self.weight_sum))
        p_raw = self.M - self.mu * eye
        p_sym = _symmetrize_safe_v80(p_raw)
        p_norm = torch.where(has_w, p_sym / safe_w, torch.zeros_like(p_sym))
        mu_norm = torch.where(has_w, torch.full_like(safe_w, self.mu) / safe_w, torch.full_like(safe_w, self.mu))
        m_norm = p_norm + mu_norm * eye
        return p_norm, mu_norm, m_norm

    @torch.no_grad()
    def spectral_audit(
        self,
        target_gram: Tensor,
        *,
        rank_cap: int,
        jacobi_sweeps: int | None = None,
        residual_tol: float = 1e-6,
        orth_tol: float = 1e-6,
    ) -> dict[str, Tensor]:
        """Pure-GPU Ky Fan & generalized spectral audit (`§4.11`, `rayleighLeast`, `generalizedMaximum`,
        `ridgeTail`, `spectral95`) using repository Brent–Luk Jacobi (`mv80._verified_jacobi_eigh_f64`)
        + `cholesky_ex` + `solve_triangular`. ZERO `linalg.eigh` / ZERO host syncs!"""
        r_cap = _check_int(rank_cap, "rank_cap", min_val=1, max_val=self.d)
        r_tol = _check_float(residual_tol, "residual_tol", min_val=0.0, strict_min=True)
        o_tol = _check_float(orth_tol, "orth_tol", min_val=0.0, strict_min=True)
        if target_gram.ndim != 2 or tuple(int(s) for s in target_gram.shape) != (self.d, self.d):
            raise ValueError(f"target_gram must be [{self.d}, {self.d}], got {tuple(target_gram.shape)}")
        if target_gram.device != self.device:
            raise ValueError(f"target_gram device {target_gram.device} != meter device {self.device}")

        dev = self.device
        d = self.d
        eye = torch.eye(d, device=dev, dtype=torch.float64)
        q64 = target_gram.to(dtype=torch.float64)
        q_fin = torch.isfinite(q64).all()
        q_safe = torch.where(q_fin, q64, torch.zeros_like(q64))
        q_scale = q_safe.abs().amax()
        q_nonzero = q_scale > 0.0
        q_scale_safe = torch.where(q_nonzero, q_scale, torch.ones_like(q_scale))
        q_asym = torch.linalg.vector_norm(q_safe - q_safe.transpose(0, 1)) / q_scale_safe
        q_sym_ok = q_fin & (q_asym <= 1e-6 * math.sqrt(float(d)))
        q_sym = _symmetrize_safe_v80(q_safe)

        # 1. Symmetric eigendecomposition of target Gram `Q` via verified pure-GPU Brent–Luk Jacobi
        ev_q, u_q, ok_q, eig_res_q, orth_q = mv80._verified_jacobi_eigh_f64(
            q_sym, n_sweeps=jacobi_sweeps, residual_tol=r_tol, orth_tol=o_tol
        )
        order = torch.argsort(ev_q, descending=True, stable=True)
        lam_raw = ev_q.index_select(0, order)
        u_ord = u_q.index_select(1, order)

        lam_scale = lam_raw.abs().amax()
        min_eval = lam_raw.amin()
        psd_ok = q_sym_ok & ok_q & (min_eval >= -r_tol * torch.maximum(lam_scale, torch.ones_like(lam_scale) * 1e-300))
        lam = lam_raw.clamp_min(0.0)
        trace_total = lam.sum()
        prefix = lam.cumsum(dim=0)
        rank95_raw = (20.0 * prefix < 19.0 * trace_total).to(dtype=torch.int64).sum() + 1
        rank95 = torch.where(trace_total > 0.0, rank95_raw.clamp_max(d), torch.zeros_like(rank95_raw))

        retained_trace = lam[:r_cap].sum()
        tail_trace = lam[r_cap:].sum()
        safe_tot = torch.where(trace_total > 0.0, trace_total, torch.ones_like(trace_total))
        tail_fraction = torch.where(trace_total > 0.0, tail_trace / safe_tot, torch.zeros_like(trace_total))

        # Reconstruct leading rank-r component A = U_r diag(lam_r) U_r^T
        u_r = u_ord[:, :r_cap]
        a_mat = (u_r * lam[:r_cap].unsqueeze(0)) @ u_r.transpose(0, 1)
        a_mat = _symmetrize_safe_v80(a_mat)
        tail_recon_err = (torch.trace(q_sym - a_mat) - tail_trace).abs() / torch.maximum(
            trace_total, torch.ones_like(trace_total)
        )

        # 2. Normalized design metric `M_norm = P_norm + mu_norm * I` & verified Cholesky whitening
        p_norm, mu_norm, m_norm = self.normalized_gram_and_mu()
        p_tr_inv, p_frob_inv, p_proj_inv = _gram_invariants_gpu_v80(p_norm)
        _, q_frob_inv, q_proj_inv = _gram_invariants_gpu_v80(q_sym)
        m_scale = m_norm.abs().amax()
        m_scale_ok = torch.isfinite(m_norm).all() & (m_scale > 0.0)
        m_scale_safe = torch.where(m_scale_ok, m_scale, torch.ones_like(m_scale))
        m_u = torch.where(m_scale_ok, m_norm / m_scale_safe, eye)
        l_u, info_m = torch.linalg.cholesky_ex(m_u, check_errors=False)
        m_chol_ok = m_scale_ok & (info_m == 0) & torch.isfinite(l_u).all() & (torch.diagonal(l_u) > 0.0).all()
        l_m = torch.where(m_chol_ok, l_u * torch.sqrt(m_scale_safe), eye)

        # Whitened retained component `A_white = L_m^{-1} A L_m^{-T} = B B^T` (`B = L_m^{-1} U_r diag(sqrt(lam_r))`).
        # When `r_cap < d // 2`, nonzero eigenvalues of `B B^T [d, d]` equal those of `B^T B [r_cap, r_cap]` exactly!
        if r_cap < d // 2:
            b_wh = torch.linalg.solve_triangular(l_m, u_r * lam[:r_cap].sqrt().unsqueeze(0), upper=False)
            g_small = _symmetrize_safe_v80(b_wh.transpose(0, 1) @ b_wh)
            ev_w, _, ok_w, eig_res_w, orth_w = mv80._verified_jacobi_eigh_f64(
                g_small, n_sweeps=jacobi_sweeps, residual_tol=r_tol, orth_tol=o_tol
            )
            kappa_raw = ev_w.amax().clamp_min(0.0)
            k_margin = torch.maximum(torch.full_like(kappa_raw, r_tol), 10.0 * r_tol * kappa_raw)
        else:
            y_w = torch.linalg.solve_triangular(l_m, a_mat, upper=False)
            a_white = torch.linalg.solve_triangular(l_m, y_w.transpose(0, 1), upper=False).transpose(0, 1)
            a_white = _symmetrize_safe_v80(a_white)
            if jacobi_sweeps is None and d > 32:
                lam_w, _, ok_w, eig_res_w = lanczos_lam_max_f64(a_white, n_steps=64, residual_tol=r_tol)
                orth_w = torch.zeros((), device=dev, dtype=torch.float64)
                kappa_raw = lam_w.clamp_min(0.0)
                a_w_frob = torch.sqrt(a_white.square().sum().clamp_min(0.0))
                k_margin = (
                    torch.maximum(torch.full_like(kappa_raw, r_tol), 10.0 * r_tol * kappa_raw)
                    + eig_res_w * a_w_frob
                )
            else:
                ev_w, _, ok_w, eig_res_w, orth_w = mv80._verified_jacobi_eigh_f64(
                    a_white, n_sweeps=jacobi_sweeps, residual_tol=r_tol, orth_tol=o_tol
                )
                kappa_raw = ev_w.amax().clamp_min(0.0)
                k_margin = torch.maximum(torch.full_like(kappa_raw, r_tol), 10.0 * r_tol * kappa_raw)
        # Conservative upper multiplier check (`§4.11.5`, `B02`: verify `k_bound * M_norm + slack * I >= A`)
        k_bound = kappa_raw + k_margin
        slack_mat = k_bound * m_norm - a_mat
        slack_sym = _symmetrize_safe_v80(slack_mat)
        # Scale jitter by max(|k_bound * M_norm|, |A|) so extreme-ratio checks never underflow below 1 ULP!
        slack_scale = torch.maximum(m_scale_safe, torch.maximum(k_bound * m_scale_safe, a_mat.abs().amax()))
        slack_allowance = 1e-9 * slack_scale
        slack_pd = slack_sym + slack_allowance * eye
        _, info_slack = torch.linalg.cholesky_ex(
            torch.where(m_chol_ok, slack_pd / slack_scale, eye), check_errors=False
        )
        dom_verified = m_chol_ok & (info_slack == 0)

        eig_res = torch.maximum(eig_res_q, eig_res_w)
        orth_err = torch.maximum(orth_q, orth_w)
        num_ok = (
            self.numerical_ok
            & psd_ok
            & m_chol_ok
            & ok_w
            & dom_verified
            & torch.isfinite(kappa_raw)
            & torch.isfinite(k_bound)
            & torch.isfinite(tail_fraction)
            & torch.isfinite(slack_allowance)
            & (tail_recon_err <= 1e-5)
        )

        # Conservative additive allowance accounts for ridge `k_bound * mu_norm`, tail, AND Cholesky slack (`B02`)!
        add_allow_measured = k_bound * mu_norm + tail_trace + slack_allowance
        add_allow_spectral95 = k_bound * mu_norm + trace_total / 20.0 + slack_allowance

        return {
            "kappa_est": kappa_raw,
            "kappa_upper": k_bound,
            "slack_allowance": slack_allowance,
            "spectral_95_rank": rank95,
            "retained_rank": torch.full((), r_cap, device=dev, dtype=torch.int64),
            "trace_total": trace_total,
            "retained_trace": retained_trace,
            "tail_trace": tail_trace,
            "tail_fraction": tail_fraction,
            "additive_allowance": add_allow_measured,
            "additive_allowance_spectral95": add_allow_spectral95,
            "normalized_mu": mu_norm,
            "min_target_eval": min_eval,
            "eig_residual": eig_res,
            "eig_orth_error": orth_err,
            "dom_verified": dom_verified,
            "numerical_ok": num_ok,
            "audited_cal_gram_trace": p_tr_inv,
            "audited_cal_gram_frob_sq": p_frob_inv,
            "audited_cal_gram_proj": p_proj_inv,
            "audited_target_gram_frob_sq": q_frob_inv,
            "audited_target_gram_proj": q_proj_inv,
        }

    @torch.no_grad()
    def summary(self) -> dict[str, Tensor]:
        """Return pure-device FP64/int64/bool summary including raw & normalized scales (`§4.10`)."""
        _, mu_norm, _ = self.normalized_gram_and_mu()
        b_sq = self.norm_bound * self.norm_bound
        # Elliptical potential bound (`potential`): d * log(1 + W * B^2 / (d * mu))
        pot_upper = float(self.d) * torch.log1p((self.weight_sum * b_sq) / (float(self.d) * self.mu))
        return {
            "n_selected": self.n_selected,
            "weight_sum": self.weight_sum,
            "raw_information_mu": torch.full((), self.mu, device=self.device, dtype=torch.float64),
            "normalized_mu": mu_norm,
            "log_det": self.log_det,
            "log_gain": self.log_gain,
            "potential_upper": pot_upper,
            "high_innovation_count": self.high_innovation_count,
            "inverse_residual": self.inverse_residual,
            "condition_bound": self.condition_bound,
            "log_gain_discrepancy": self.log_gain_discrepancy,
            "last_pool_exhausted": self.last_pool_exhausted,
            "numerical_ok": self.numerical_ok,
        }
