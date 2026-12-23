# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Mixed signed ridge router, mask-consistent targets, bandwidth ledger & heterogeneous MoE DP."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.numerics.bellman_dp import solve_exact_bellman_dp_device_v80
from chord_v80.numerics.cholesky_woodbury import spd_cholesky_solve_f64
from chord_v80.numerics.jacobi import jacobi_eigh_f64, top_k_eigh_f64
from chord_v80.swiglu_subcircuit.packed_modules import QWEN25_7B_SWIGLU_BYTES
from chord_v80.swiglu_subcircuit.spectral_diagnostics import extract_scalars_f64_v80

__all__ = [
    "QWEN25_7B_DENSE_KV_32K_BYTES",
    "QWEN25_7B_MOE_6400_MLP_BYTES",
    "QWEN25_7B_MOE_AUX_BYTES",
    "QWEN25_7B_OTHER_ACTIVE_BYTES",
    "ROUTER_MODES_V80",
    "MixedSignedRidgeRouterV80",
    "compute_expert_union_stats_v80",
    "compute_mask_consistent_router_targets_v80",
    "compute_moe_bandwidth_ledger_v80",
    "fit_mixed_signed_ridge_router_v80",
    "solve_moe_layer_budget_dp_v80",
]

QWEN25_7B_OTHER_ACTIVE_BYTES: int = 2_734_835_712
QWEN25_7B_DENSE_KV_32K_BYTES: int = 1_879_048_192
QWEN25_7B_MOE_6400_MLP_BYTES: int = 28 * 6 * 3584 * 6400  # 3,853,516,800 B
QWEN25_7B_MOE_AUX_BYTES: int = 28 * 2 * 304_192  # 17,034,752 B
ROUTER_MODES_V80: tuple[str, ...] = ("static", "linear", "quadratic", "mixed_signed", "prompt_union")


def compute_moe_bandwidth_ledger_v80(
    *,
    mlp_bytes: int = QWEN25_7B_SWIGLU_BYTES,
    fixed_bytes: int = QWEN25_7B_OTHER_ACTIVE_BYTES + QWEN25_7B_DENSE_KV_32K_BYTES,
    rho_active: float = 6400.0 / 18944.0,
    aux_bytes: int = QWEN25_7B_MOE_AUX_BYTES,
) -> dict[str, Any]:
    """Exact ``B=1`` physical bandwidth ledger verifying ``S_BW = (C + M)/(C + rho M + A) > 1 <=> A < (1 - rho) M``."""
    m_b, c_b, a_b = int(mlp_bytes), int(fixed_bytes), int(aux_bytes)
    rho = float(rho_active)
    if m_b <= 0 or c_b < 0 or a_b < 0 or rho < 0.0 or rho > 1.0:
        raise ValueError(f"Invalid bandwidth ledger inputs: M={m_b}, C={c_b}, A={a_b}, rho={rho}")
    dense_scan = float(c_b + m_b)
    moe_scan = float(c_b) + rho * float(m_b) + float(a_b)
    s_bw = dense_scan / max(moe_scan, 1.0)
    max_aux_for_speedup = (1.0 - rho) * float(m_b)
    strict_speedup = s_bw > 1.0
    analytic_cond = float(a_b) < max_aux_for_speedup
    return {
        "mlp_bytes": m_b,
        "fixed_bytes": c_b,
        "rho_active": rho,
        "aux_bytes": a_b,
        "dense_scan_bytes": dense_scan,
        "moe_scan_bytes": moe_scan,
        "bandwidth_speedup_s_bw": s_bw,
        "max_aux_bytes_for_speedup": max_aux_for_speedup,
        "strict_speedup": strict_speedup,
        "analytic_criterion_a_lt_1mrho_m": analytic_cond,
        "theorem_criterion_matches": strict_speedup == analytic_cond,
    }


@torch.no_grad()
def compute_expert_union_stats_v80(
    active_masks: Tensor,
    *,
    group_sizes: Sequence[int] = (1, 2, 4, 8),
) -> dict[str, dict[str, float]]:
    """Measure multi-token expert union ``U_m = |union_{t=1}^m A_t|`` vs independent uniform ``N(1-(1-k/N)^m)``."""
    if active_masks.ndim != 2:
        raise ValueError(f"active_masks must be 2D [M, N], got {tuple(active_masks.shape)}")
    m_tok, n_exp = int(active_masks.shape[0]), int(active_masks.shape[1])
    am = active_masks.to(torch.bool)
    k_mean_t = (
        am.to(torch.float64).sum(dim=-1).mean() if m_tok > 0 else torch.zeros((), device=am.device, dtype=torch.float64)
    )
    valid_groups = [int(g_sz) for g_sz in group_sizes if 1 <= int(g_sz) <= m_tok]
    union_ts: list[Tensor] = [k_mean_t]
    for m_g in valid_groups:
        n_blk = m_tok // m_g
        blk = am[: n_blk * m_g].reshape(n_blk, m_g, n_exp)
        union_ts.append(blk.any(dim=1).to(torch.float64).sum(dim=-1).mean())
    vals = extract_scalars_f64_v80(union_ts)
    k_mean = vals[0]
    out: dict[str, dict[str, float]] = {}
    for idx, m_g in enumerate(valid_groups):
        u_val = vals[idx + 1]
        theo = float(n_exp) * (1.0 - (1.0 - k_mean / float(max(1, n_exp))) ** m_g)
        out[f"m={m_g}"] = {
            "measured_union_experts": u_val,
            "uniform_independent_expected": theo,
            "reuse_savings_vs_independent": theo - u_val,
        }
    return out


@torch.no_grad()
def compute_mask_consistent_router_targets_v80(
    r_exp: Tensor,
    omit_mask: Tensor,
) -> Tensor:
    """Exact mask-consistent marginal utility targets for router supervision (never inverting active/omitted!).

    For omitted ``e in O``: waking benefit ``Delta_wake(e) = 2<r_O, R_e> - ||R_e||^2``.
    For active  ``e in A``: keep benefit   ``Delta_keep(e) = 2<r_O, R_e> + ||R_e||^2``.
    """
    if r_exp.ndim != 3 or omit_mask.ndim != 2 or tuple(r_exp.shape[:2]) != tuple(omit_mask.shape):
        raise ValueError(
            f"Expected r_exp [M, N, d] and omit_mask [M, N], got {tuple(r_exp.shape)} & {tuple(omit_mask.shape)}"
        )
    r64 = r_exp.to(torch.float64)
    om = omit_mask.to(device=r64.device, dtype=torch.bool)
    r_o = (r64 * om.to(torch.float64).unsqueeze(-1)).sum(dim=1)
    dot = torch.einsum("md,mnd->mn", r_o, r64)
    rn2 = r64.square().sum(dim=-1)
    return torch.where(om, 2.0 * dot - rn2, 2.0 * dot + rn2)


@torch.no_grad()
def _build_unique_upper_pairs_v80(p_use: int, n_cross_pairs: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Enumerate up to ``min(n_cross_pairs, p*(p-1)//2)`` strictly unique pairs ``(i < j)`` purely on-device."""
    max_pairs = (p_use * (p_use - 1)) // 2 if p_use >= 2 else 0
    k_use = min(max(0, int(n_cross_pairs)), max_pairs)
    if k_use == 0:
        empty = torch.empty((0,), device=device, dtype=torch.int64)
        return empty, empty.clone()
    row_g = torch.arange(p_use, device=device, dtype=torch.int64).unsqueeze(1).expand(p_use, p_use)
    col_g = torch.arange(p_use, device=device, dtype=torch.int64).unsqueeze(0).expand(p_use, p_use)
    key = torch.where(row_g < col_g, row_g * p_use + col_g, torch.full_like(row_g, p_use * p_use + 1))
    _, order = torch.sort(key.reshape(-1))
    sel = order[:k_use]
    return sel // p_use, sel % p_use


class MixedSignedRidgeRouterV80(nn.Module):
    """Mixed signed linear + quadratic ridge router ``r(x) = W_r [1; z; z*z; unique z_i z_j]``."""

    def __init__(
        self,
        proj_p: Tensor,
        w_router: Tensor,
        pair_i: Tensor,
        pair_j: Tensor,
        *,
        mode: str = "mixed_signed",
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.register_buffer("proj_p", proj_p.detach().clone())
        self.register_buffer("w_router", w_router.detach().clone())
        self.register_buffer("pair_i", pair_i.detach().to(torch.int64).clone())
        self.register_buffer("pair_j", pair_j.detach().to(torch.int64).clone())

    def serialized_payload_bytes(self) -> int:
        return int(
            self.proj_p.numel() * self.proj_p.element_size()
            + self.w_router.numel() * self.w_router.element_size()
            + self.pair_i.numel() * self.pair_i.element_size()
            + self.pair_j.numel() * self.pair_j.element_size()
        )

    def build_features(self, x: Tensor, *, dtype: torch.dtype = torch.float64) -> Tensor:
        xf = x.to(dtype)
        ones = torch.ones((int(xf.shape[0]), 1), device=xf.device, dtype=dtype)
        if self.mode == "static":
            return ones
        z = xf @ self.proj_p.to(device=xf.device, dtype=dtype).transpose(0, 1)
        if self.mode == "linear":
            return torch.cat((ones, z), dim=-1)
        z2 = z * z
        if int(self.pair_i.numel()) > 0:
            cross = z.index_select(1, self.pair_i) * z.index_select(1, self.pair_j)
            quad = torch.cat((z2, cross), dim=-1)
        else:
            quad = z2
        if self.mode == "quadratic":
            return torch.cat((ones, quad), dim=-1)
        return torch.cat((ones, z, quad), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, int(x.shape[-1]))
        comp_dt = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else torch.float64
        psi = self.build_features(x2, dtype=comp_dt)
        scores = (psi @ self.w_router.to(device=x2.device, dtype=comp_dt).transpose(0, 1)).reshape(
            *orig_shape, int(self.w_router.shape[0])
        )
        if self.mode == "prompt_union":
            # Pool strictly along sequence axis (dim=-2 for [B, T, N], dim=0 for single prompt [T, N])
            pool_dim = -2 if scores.ndim >= 3 else 0
            scores = scores.mean(dim=pool_dim, keepdim=True).expand_as(scores)
        return scores


@torch.no_grad()
def fit_mixed_signed_ridge_router_v80(
    x_cal: Tensor,
    targets: Tensor,
    *,
    mode: str = "mixed_signed",
    proj_dim: int = 16,
    n_cross_pairs: int = 8,
    ridge_lambda: float = 1.0e-2,
    proj_p: Tensor | None = None,
    sample_weights: Tensor | None = None,
) -> tuple[MixedSignedRidgeRouterV80, Tensor]:
    """Fit closed-form ridge router against mask-consistent marginal utilities (supports shared ``proj_p``)."""
    if mode not in ROUTER_MODES_V80:
        raise ValueError(f"Unsupported router mode={mode!r}; expected one of {ROUTER_MODES_V80}")
    if x_cal.ndim != 2 or targets.ndim != 2 or int(x_cal.shape[0]) != int(targets.shape[0]):
        raise ValueError("x_cal [M, d] and targets [M, N] must be 2D with matching M")
    dev = x_cal.device
    m_tok, d_in = int(x_cal.shape[0]), int(x_cal.shape[1])
    x64 = x_cal.to(torch.float64)
    y64 = targets.to(device=dev, dtype=torch.float64)
    sw_s: Tensor | None = None
    denom: float | Tensor = float(max(1, m_tok))
    if sample_weights is not None:
        sw = sample_weights.reshape(-1).to(device=dev, dtype=torch.float64).clamp_min(0.0)
        denom = sw.sum().clamp_min(1.0)
        sw_s = torch.sqrt(sw).unsqueeze(1)

    if proj_p is not None:
        if proj_p.ndim != 2 or int(proj_p.shape[1]) != d_in:
            raise ValueError(f"proj_p must be 2D [p, d={d_in}], got {tuple(proj_p.shape)}")
        p_mat = proj_p.to(device=dev, dtype=torch.float64).contiguous()
        p_use = int(p_mat.shape[0])
        ok_eig = torch.ones((), device=dev, dtype=torch.bool)
    else:
        p_use = min(max(1, int(proj_dim)), d_in)
        xw = x64 * sw_s if sw_s is not None else x64
        cx = (xw.transpose(0, 1) @ xw) / denom
        cx_sym = 0.5 * (cx + cx.transpose(0, 1))
        if d_in > 64 and p_use * 3 < d_in:
            _, evecs, ok_eig, _, _ = top_k_eigh_f64(cx_sym, p_use)
            p_mat = evecs.transpose(0, 1).contiguous()
        else:
            _, evecs, ok_eig, _, _ = jacobi_eigh_f64(cx_sym)
            p_mat = evecs[:, :p_use].transpose(0, 1).contiguous()

    pi_t, pj_t = _build_unique_upper_pairs_v80(p_use, n_cross_pairs, dev)
    n_exp = int(y64.shape[1])
    tmp_r = MixedSignedRidgeRouterV80(
        p_mat, torch.zeros((n_exp, 1), device=dev, dtype=torch.float64), pi_t, pj_t, mode=mode
    )
    psi = tmp_r.build_features(x64, dtype=torch.float64)
    psi_w = psi * sw_s if sw_s is not None else psi
    y_w = y64 * sw_s if sw_s is not None else y64
    f_dim = int(psi.shape[1])
    gram = (psi_w.transpose(0, 1) @ psi_w) / denom + float(ridge_lambda) * torch.eye(
        f_dim, device=dev, dtype=torch.float64
    )
    rhs = (psi_w.transpose(0, 1) @ y_w) / denom
    w_t, ok_chol = spd_cholesky_solve_f64(0.5 * (gram + gram.transpose(0, 1)), rhs)
    router = MixedSignedRidgeRouterV80(
        p_mat.to(x_cal.dtype), w_t.transpose(0, 1).to(x_cal.dtype).contiguous(), pi_t, pj_t, mode=mode
    )
    return router, ok_eig & ok_chol


@torch.no_grad()
def solve_moe_layer_budget_dp_v80(
    option_losses: Tensor,
    option_bytes: Tensor,
    *,
    byte_budget: int,
    bin_bytes: int | None = None,
    option_bytes_host: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Heterogeneous per-layer DP budget allocator charging router + background + active expert bytes.

    Uses shifted-delta exact GCD binning (zero host sync when ``option_bytes_host`` metadata is
    supplied; single batched transfer otherwise) so uniform 7B baselines remain exact.
    """
    if option_losses.ndim != 2 or option_bytes.shape != option_losses.shape:
        raise ValueError("option_losses and option_bytes must be 2D [L, K] with identical shapes")
    if byte_budget < 0 or (bin_bytes is not None and int(bin_bytes) < 1):
        raise ValueError(f"Invalid DP budget params: byte_budget={byte_budget}, bin_bytes={bin_bytes}")
    n_layers, n_opts = int(option_losses.shape[0]), int(option_losses.shape[1])
    dev = option_losses.device
    if n_opts == 0:
        return {
            "ok": torch.zeros((), device=dev, dtype=torch.bool),
            "chosen_idx": torch.empty((n_layers,), device=dev, dtype=torch.int64),
            "opt_loss": torch.full((), float("inf"), device=dev, dtype=torch.float64),
            "chosen_total_bytes": torch.zeros((), device=dev, dtype=torch.int64),
            "byte_budget": int(byte_budget),
            "bin_bytes_used": int(bin_bytes) if bin_bytes is not None else 1,
            "within_budget": torch.zeros((), device=dev, dtype=torch.bool),
        }

    b64 = option_bytes.to(torch.int64)
    valid = (b64 >= 0) & torch.isfinite(option_losses.to(torch.float64))
    host_rows: list[list[int]] | None = None
    if option_bytes_host is not None:
        host_rows = [[max(0, int(v)) for v in row] for row in option_bytes_host]
    elif not is_fake(b64):
        host_rows = [[max(0, int(v)) for v in row] for row in b64.detach().to(device="cpu").tolist()]

    if host_rows is None:
        eff_bin = int(bin_bytes) if bin_bytes is not None else max(1, int(byte_budget) // 64)
        bin_costs = (b64 + eff_bin - 1) // eff_bin
        cap_bins = int(byte_budget) // eff_bin
    else:
        min_per_l = [min(row) for row in host_rows]
        delta_budget = int(byte_budget) - sum(min_per_l)
        if delta_budget < 0:
            return {
                "ok": torch.zeros((), device=dev, dtype=torch.bool),
                "chosen_idx": torch.zeros((n_layers,), device=dev, dtype=torch.int64),
                "opt_loss": torch.full((), float("inf"), device=dev, dtype=torch.float64),
                "chosen_total_bytes": torch.zeros((), device=dev, dtype=torch.int64),
                "byte_budget": int(byte_budget),
                "bin_bytes_used": int(bin_bytes) if bin_bytes is not None else 1,
                "within_budget": torch.zeros((), device=dev, dtype=torch.bool),
            }
        min_b = b64.clamp_min(0).amin(dim=1)
        delta_b = (b64 - min_b.unsqueeze(1)).clamp_min(0)
        if bin_bytes is None:
            if delta_budget == 0:
                eff_bin = 1
            else:
                g_val = delta_budget
                for row, mb in zip(host_rows, min_per_l, strict=True):
                    for v in row:
                        dv = v - mb
                        if dv > 0:
                            g_val = math.gcd(g_val, dv)
                g_val = max(1, g_val)
                eff_bin = g_val if (delta_budget // g_val) <= 4096 else max(1, (delta_budget + 4095) // 4096)
        else:
            eff_bin = int(bin_bytes)
        bin_costs = (delta_b + eff_bin - 1) // eff_bin
        cap_bins = delta_budget // eff_bin

    res = solve_exact_bellman_dp_device_v80(option_losses, bin_costs, valid, cap_bins)
    chosen = res["chosen_idx"]
    chosen_bytes = b64.gather(1, chosen.unsqueeze(1)).squeeze(1).sum()
    return {
        "ok": res["ok"],
        "chosen_idx": chosen,
        "opt_loss": res["opt_loss"],
        "chosen_total_bytes": chosen_bytes,
        "byte_budget": int(byte_budget),
        "bin_bytes_used": eff_bin,
        "within_budget": res["ok"] & (chosen_bytes <= int(byte_budget)),
    }
