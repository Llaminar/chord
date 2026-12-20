# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact full-vocabulary prose KL trust-region dual controller & selection-panel safeguards (Astra §7)."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.recomputing_losses import chunked_completion_ce_loss_v80
from chord_v80.skill_discovery.stage1b.tiled_token_kd import tiled_token_kd_loss_v80


class ProseTrustRegionControllerV80:
    """Projected primal-dual controller enforcing ``K_P,train <= target`` and ``Delta L_prose <= log(cap)``."""

    def __init__(
        self,
        *,
        kl_target: float = 0.004,
        ppl_ratio_cap: float = 1.01,
        lambda_init: float = 4.0,
        mu_init: float = 2.0,
        dual_max: float = 64.0,
        dual_step: float = 0.5,
        ema_decay: float = 0.5,
    ) -> None:
        if kl_target <= 0.0 or ppl_ratio_cap < 1.0 or dual_max <= 0.0 or dual_step <= 0.0:
            raise ValueError("Invalid ProseTrustRegionControllerV80 thresholds")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must lie in [0, 1), got {ema_decay}")
        self.kl_target = float(kl_target)
        self.nll_delta_target = math.log(max(1.0 + 1e-9, float(ppl_ratio_cap)))
        self.lambda_kl = max(0.0, min(float(dual_max), float(lambda_init)))
        self.mu_nll = max(0.0, min(float(dual_max), float(mu_init)))
        self.dual_max = float(dual_max)
        self.dual_step = float(dual_step)
        self.ema_decay = float(ema_decay)
        self.ema_kl: float | None = None
        self.ema_nll_delta: float | None = None
        self._lambda_t: Tensor | None = None
        self._mu_t: Tensor | None = None
        self._ema_kl_t: Tensor | None = None
        self._ema_nll_t: Tensor | None = None
        self.n_updates: int = 0

    def _sync_from_tensors(self) -> None:
        if self._lambda_t is not None and self._mu_t is not None:
            self.lambda_kl = float(self._lambda_t.detach().item())
            self.mu_nll = float(self._mu_t.detach().item())
        if self._ema_kl_t is not None and self._ema_nll_t is not None:
            self.ema_kl = float(self._ema_kl_t.detach().item())
            self.ema_nll_delta = float(self._ema_nll_t.detach().item())

    def current_duals_tensor(self, device: torch.device) -> tuple[Tensor, Tensor]:
        """Return current ``(lambda_kl, mu_nll)`` FP64 scalars on-device with ZERO host sync."""
        if self._lambda_t is None or self._lambda_t.device != device:
            self._lambda_t = torch.full((), float(self.lambda_kl), dtype=torch.float64, device=device)
        if self._mu_t is None or self._mu_t.device != device:
            self._mu_t = torch.full((), float(self.mu_nll), dtype=torch.float64, device=device)
        return self._lambda_t, self._mu_t

    @torch.no_grad()
    def update_tensor(self, observed_kl: Tensor, observed_nll_delta: Tensor) -> tuple[Tensor, Tensor]:
        """Pure on-device dual update with ZERO ``.item()`` GPU-CPU synchronization (FakeCUDA-pure!)."""
        dev = observed_kl.device
        kl_t = observed_kl.detach().to(device=dev, dtype=torch.float64)
        dn_t = observed_nll_delta.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
        lam_t, mu_t = self.current_duals_tensor(dev)
        finite = torch.isfinite(kl_t) & torch.isfinite(dn_t)
        kl_safe = torch.where(finite, kl_t, torch.zeros_like(kl_t))
        dn_safe = torch.where(finite, dn_t, torch.zeros_like(dn_t))
        if self._ema_kl_t is None or self._ema_nll_t is None or self._ema_kl_t.device != dev:
            ema_kl = kl_safe
            ema_dn = dn_safe
        else:
            d = float(self.ema_decay)
            ema_kl = d * self._ema_kl_t + (1.0 - d) * kl_safe
            ema_dn = d * self._ema_nll_t + (1.0 - d) * dn_safe
        new_lam = (lam_t + float(self.dual_step) * (ema_kl / float(self.kl_target) - 1.0)).clamp(
            0.0, float(self.dual_max)
        )
        new_mu = (mu_t + float(self.dual_step) * (ema_dn / float(self.nll_delta_target) - 1.0)).clamp(
            0.0, float(self.dual_max)
        )
        self._ema_kl_t = torch.where(finite, ema_kl, self._ema_kl_t if self._ema_kl_t is not None else ema_kl)
        self._ema_nll_t = torch.where(finite, ema_dn, self._ema_nll_t if self._ema_nll_t is not None else ema_dn)
        self._lambda_t = torch.where(finite, new_lam, lam_t)
        self._mu_t = torch.where(finite, new_mu, mu_t)
        self.n_updates += 1
        return self._lambda_t, self._mu_t

    def update(self, observed_kl: float, observed_nll_delta: float) -> dict[str, float]:
        """Update detached EMA and projected dual multipliers after an optimizer step."""
        self._sync_from_tensors()
        kl_v = float(observed_kl)
        dn_v = max(0.0, float(observed_nll_delta))
        if not (math.isfinite(kl_v) and math.isfinite(dn_v)):
            raise ValueError(f"Non-finite prose observation: kl={kl_v}, nll_delta={dn_v}")
        if self.ema_kl is None or self.ema_nll_delta is None:
            self.ema_kl = kl_v
            self.ema_nll_delta = dn_v
        else:
            d = self.ema_decay
            self.ema_kl = d * self.ema_kl + (1.0 - d) * kl_v
            self.ema_nll_delta = d * self.ema_nll_delta + (1.0 - d) * dn_v
        self.lambda_kl = max(
            0.0,
            min(self.dual_max, self.lambda_kl + self.dual_step * (self.ema_kl / self.kl_target - 1.0)),
        )
        self.mu_nll = max(
            0.0,
            min(self.dual_max, self.mu_nll + self.dual_step * (self.ema_nll_delta / self.nll_delta_target - 1.0)),
        )
        self._lambda_t = None
        self._mu_t = None
        self._ema_kl_t = None
        self._ema_nll_t = None
        self.n_updates += 1
        return {
            "lambda_kl": float(self.lambda_kl),
            "mu_nll": float(self.mu_nll),
            "ema_kl": float(self.ema_kl),
            "ema_nll_delta": float(self.ema_nll_delta),
        }

    def state_dict(self) -> dict[str, Any]:
        """Export deterministic JSON-safe controller state."""
        self._sync_from_tensors()
        return {
            "lambda_kl": float(self.lambda_kl),
            "mu_nll": float(self.mu_nll),
            "ema_kl": None if self.ema_kl is None else float(self.ema_kl),
            "ema_nll_delta": None if self.ema_nll_delta is None else float(self.ema_nll_delta),
            "kl_target": float(self.kl_target),
            "nll_delta_target": float(self.nll_delta_target),
            "n_updates": int(self.n_updates),
        }


def compute_exact_prose_trust_losses_v80(
    h_prose_cur: Tensor,
    h_prose_ref: Tensor,
    prose_targets: Tensor,
    prose_mask: Tensor,
    lm_weight: Tensor,
    *,
    ref_nll_scalar: Tensor | float,
    lm_bias: Tensor | None = None,
    lambda_kl: float | Tensor = 4.0,
    mu_nll: float | Tensor = 2.0,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
    use_mse_ablation: bool = False,
) -> dict[str, Tensor]:
    """Compute exact zero-[N,V] prose KL + NLL hinge trust-region penalty (retaining hidden MSE as observable)."""
    h_cur_flat = h_prose_cur.reshape(-1, int(h_prose_cur.shape[-1]))
    h_ref_flat = h_prose_ref.detach().reshape(-1, int(h_prose_ref.shape[-1]))
    tgt_flat = prose_targets.reshape(-1)
    m_flat = prose_mask.reshape(-1)
    m64 = m_flat.to(device=h_cur_flat.device, dtype=torch.float64).clamp_min(0.0)
    diff_sq = ((h_cur_flat.to(torch.float64) - h_ref_flat.to(torch.float64)) ** 2) * m64.unsqueeze(-1)
    denom_h = m64.sum() * float(h_cur_flat.shape[-1])
    prose_hidden_mse = torch.where(denom_h > 0.0, diff_sq.sum() / denom_h.clamp_min(1.0), torch.zeros_like(denom_h))
    lam_t = (
        lambda_kl.detach().to(device=h_cur_flat.device, dtype=torch.float64)
        if isinstance(lambda_kl, Tensor)
        else torch.full((), float(lambda_kl), dtype=torch.float64, device=h_cur_flat.device)
    )
    mu_t = (
        mu_nll.detach().to(device=h_cur_flat.device, dtype=torch.float64)
        if isinstance(mu_nll, Tensor)
        else torch.full((), float(mu_nll), dtype=torch.float64, device=h_cur_flat.device)
    )

    if use_mse_ablation:
        zero_t = torch.zeros((), dtype=torch.float64, device=h_cur_flat.device)
        return {
            "reg_loss": lam_t * prose_hidden_mse,
            "prose_kl": zero_t,
            "prose_nll_delta": zero_t,
            "prose_hidden_mse": prose_hidden_mse,
        }

    prose_kl = tiled_token_kd_loss_v80(
        h_cur_flat, h_ref_flat, lm_weight, lm_weight,
        b_student=lm_bias, b_teacher=lm_bias, row_mask=m64,
        objective="fwd_kl", row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
    )
    cur_nll = chunked_completion_ce_loss_v80(
        h_cur_flat, tgt_flat, m64, lm_weight, lm_bias=lm_bias, vocab_chunk_size=vocab_tile_size
    )
    ref_t = (
        ref_nll_scalar.to(device=h_cur_flat.device, dtype=torch.float64)
        if isinstance(ref_nll_scalar, Tensor)
        else torch.full((), float(ref_nll_scalar), dtype=torch.float64, device=h_cur_flat.device)
    )
    nll_delta = (cur_nll - ref_t).clamp_min(0.0)
    reg_loss = lam_t * prose_kl + mu_t * nll_delta
    return {
        "reg_loss": reg_loss,
        "prose_kl": prose_kl,
        "prose_nll_delta": nll_delta,
        "prose_hidden_mse": prose_hidden_mse,
    }


def evaluate_selection_safeguards_v80(
    *,
    prose_kl_sel: float,
    prose_ppl_ratio_sel: float,
    newly_invalid_syntax_sel: int,
    code_ppl_ratio_sel: float,
    params_finite: bool,
    kl_cap: float = 0.006,
    ppl_cap: float = 1.012,
    code_ppl_cap: float = 1.05,
) -> dict[str, Any]:
    """Fail-closed selection-panel admissibility check governing checkpoint promotion & rollback."""
    reasons: list[str] = []
    if not params_finite:
        reasons.append("non_finite_parameters")
    if not math.isfinite(prose_kl_sel) or prose_kl_sel > float(kl_cap):
        reasons.append(f"prose_kl_sel({prose_kl_sel}>{kl_cap})")
    if not math.isfinite(prose_ppl_ratio_sel) or prose_ppl_ratio_sel > float(ppl_cap):
        reasons.append(f"prose_ppl_ratio_sel({prose_ppl_ratio_sel}>{ppl_cap})")
    if int(newly_invalid_syntax_sel) > 0:
        reasons.append(f"newly_invalid_syntax_sel({newly_invalid_syntax_sel}>0)")
    if not math.isfinite(code_ppl_ratio_sel) or code_ppl_ratio_sel > float(code_ppl_cap):
        reasons.append(f"code_ppl_ratio_sel({code_ppl_ratio_sel}>{code_ppl_cap})")
    return {
        "feasible": len(reasons) == 0,
        "rejection_reasons": reasons,
        "prose_kl_sel": float(prose_kl_sel),
        "prose_ppl_ratio_sel": float(prose_ppl_ratio_sel),
        "newly_invalid_syntax_sel": int(newly_invalid_syntax_sel),
        "code_ppl_ratio_sel": float(code_ppl_ratio_sel),
    }
