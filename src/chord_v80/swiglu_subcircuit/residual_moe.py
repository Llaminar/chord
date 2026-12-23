# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Additive mask-conditioned Residual MoE, whitened RRR background & 4-arm D/A/M/AM factorial.

Implements Astra 6.3 (`xhigh`)'s preferred Dense -> Chord MoE construction purely on-device:
- Deployed sparse-selected execution running ONLY the ``k_active`` selected experts per token in
  deployment dtype (zero ``[M, N, d]`` FP64 tensors!) and aggregating omitted background
  coefficients BEFORE ``U_bg``.
- Separate calibration oracle ``compute_all_expert_outputs_and_backgrounds`` for Gram & RRR fitting.
- Exact closed-form whitened truncated-SVD reduced-rank regression with scale-aware floor &
  solver convergence propagation.
- Exact 4-arm ``D/A/M/AM`` factorial explicitly marking ``bridge_evaluated=False`` when no bridge
  context is supplied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64, jacobi_svd_f64
from chord_v80.swiglu_subcircuit.moe_router_and_dp import (
    QWEN25_7B_DENSE_KV_32K_BYTES,
    QWEN25_7B_MOE_6400_MLP_BYTES,
    QWEN25_7B_MOE_AUX_BYTES,
    QWEN25_7B_OTHER_ACTIVE_BYTES,
    ROUTER_MODES_V80,
    MixedSignedRidgeRouterV80,
    compute_expert_union_stats_v80,
    compute_mask_consistent_router_targets_v80,
    compute_moe_bandwidth_ledger_v80,
    fit_mixed_signed_ridge_router_v80,
    solve_moe_layer_budget_dp_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import (
    aggregate_kl_token_metrics_v80,
    compute_signed_bridge_token_metrics_v80,
    extract_swiglu_layers_v80,
    forward_text_backbone_hidden_v80,
)
from chord_v80.swiglu_subcircuit.spectral_diagnostics import (
    extract_bool_v80,
    extract_bools_v80,
    extract_scalars_f64_v80,
)

__all__ = [
    "QWEN25_7B_DENSE_KV_32K_BYTES",
    "QWEN25_7B_MOE_6400_MLP_BYTES",
    "QWEN25_7B_MOE_AUX_BYTES",
    "QWEN25_7B_OTHER_ACTIVE_BYTES",
    "ROUTER_MODES_V80",
    "AdditiveResidualMoELayerV80",
    "MixedSignedRidgeRouterV80",
    "build_background_features_v80",
    "compute_expert_union_stats_v80",
    "compute_mask_consistent_router_targets_v80",
    "compute_moe_bandwidth_ledger_v80",
    "fit_mask_conditioned_background_rrr_v80",
    "fit_mixed_signed_ridge_router_v80",
    "run_4arm_moe_bridge_factorial_v80",
    "solve_moe_layer_budget_dp_v80",
]


@torch.no_grad()
def build_background_features_v80(
    x_tok: Tensor,
    proj_bg: Tensor | None,
    *,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Build ``phi(x) = [1; P_bg x]`` (``[M, p]``) for mask-conditioned background compensation."""
    xf = x_tok.to(dtype)
    ones = torch.ones((int(xf.shape[0]), 1), device=xf.device, dtype=dtype)
    if proj_bg is None or int(proj_bg.shape[0]) == 0:
        return ones
    z = xf @ proj_bg.to(device=xf.device, dtype=dtype).transpose(0, 1)
    return torch.cat((ones, z), dim=-1)


@torch.no_grad()
def fit_mask_conditioned_background_rrr_v80(
    y_omitted: Tensor,
    omission_mask: Tensor,
    phi_x: Tensor,
    *,
    rank: int,
    ridge_lambda: float = 1.0e-3,
) -> dict[str, Any]:
    """Astra's exact closed-form whitened truncated-SVD reduced-rank regression (``W_* = C^{-1/2}[C^{-1/2} Z^T Y]_r``).

    Uses scale-aware eigenvalue flooring ``max(1e-30, e_max * 1e-12)`` and propagates solver convergence.
    """
    if y_omitted.ndim != 2 or omission_mask.ndim != 2 or phi_x.ndim != 2:
        raise ValueError("y_omitted [M, d], omission_mask [M, N], phi_x [M, p] must be 2D")
    m_tok, d_out = int(y_omitted.shape[0]), int(y_omitted.shape[1])
    n_exp, p_dim = int(omission_mask.shape[1]), int(phi_x.shape[1])
    if int(omission_mask.shape[0]) != m_tok or int(phi_x.shape[0]) != m_tok:
        raise ValueError("M dimension mismatch across y_omitted, omission_mask, and phi_x")
    r_req = int(rank)
    if r_req < 0 or float(ridge_lambda) <= 0.0:
        raise ValueError(f"Need rank >= 0 and ridge_lambda > 0, got rank={r_req}, lam={ridge_lambda}")
    dev = y_omitted.device
    y64 = y_omitted.to(torch.float64)
    y_frob2 = y64.square().sum()
    if r_req == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return {
            "u_bg": torch.zeros((d_out, 0), device=dev, dtype=torch.float64),
            "c_experts": torch.zeros((n_exp, 0, p_dim), device=dev, dtype=torch.float64),
            "rank_used": 0,
            "analytical_obj_gain": z0,
            "measured_obj_gain": z0.clone(),
            "gain_consistency_err": z0.clone(),
            "cal_rel_l2": torch.ones((), device=dev, dtype=torch.float64),
            "solver_ok": torch.ones((), device=dev, dtype=torch.bool),
        }

    m64 = omission_mask.to(device=dev, dtype=torch.float64)
    phi64 = phi_x.to(device=dev, dtype=torch.float64)
    z_mat = (m64.unsqueeze(2) * phi64.unsqueeze(1)).reshape(m_tok, n_exp * p_dim)
    np_dim = n_exp * p_dim
    r_use = min(r_req, d_out, np_dim)

    c_mat = z_mat.transpose(0, 1) @ z_mat + float(ridge_lambda) * torch.eye(np_dim, device=dev, dtype=torch.float64)
    evals, evecs, ok_e, _, _ = jacobi_eigh_f64(0.5 * (c_mat + c_mat.transpose(0, 1)))
    # Since c_mat = Z^T Z + ridge_lambda * I, all true eigenvalues >= ridge_lambda; never floor above 0.5*ridge_lambda!
    e_floor = max(1.0e-300, float(ridge_lambda) * 0.5)
    no_distortion = (evals >= e_floor).all()
    c_isqrt = (evecs * torch.rsqrt(evals.clamp_min(e_floor)).unsqueeze(0)) @ evecs.transpose(0, 1)

    zt_y = z_mat.transpose(0, 1) @ y64
    wh_t = c_isqrt @ zt_y
    u_s, sing, v_s, ok_s = jacobi_svd_f64(wh_t, rank=r_use)

    w_left = c_isqrt @ (u_s * sing.unsqueeze(0))
    w_star = w_left @ v_s.transpose(0, 1)
    u_bg = v_s.contiguous()
    c_experts = w_left.reshape(n_exp, p_dim, r_use).transpose(1, 2).contiguous()

    pred = z_mat @ w_star
    obj_star = (y64 - pred).square().sum() + float(ridge_lambda) * w_star.square().sum()
    measured_gain = y_frob2 - obj_star
    analytical_gain = sing.square().sum()
    gain_err = (analytical_gain - measured_gain).abs()
    gain_tol = 1.0e-6 * torch.maximum(analytical_gain.abs(), measured_gain.abs()).clamp_min(1.0) + 1.0e-10
    gain_ok = gain_err <= gain_tol
    cal_rel_l2 = torch.sqrt((y64 - pred).square().sum() / y_frob2.clamp_min(1.0e-30))
    solver_ok = ok_e & ok_s & no_distortion & gain_ok & torch.isfinite(u_bg).all() & torch.isfinite(c_experts).all()
    return {
        "u_bg": u_bg,
        "c_experts": c_experts,
        "rank_used": r_use,
        "analytical_obj_gain": analytical_gain,
        "measured_obj_gain": measured_gain,
        "gain_consistency_err": gain_err,
        "cal_rel_l2": cal_rel_l2,
        "solver_ok": solver_ok,
    }


class AdditiveResidualMoELayerV80(nn.Module):
    """Astra's Additive Residual MoE: ``F_S(x) + sum_{e in A} F_e(x) + U_bg (sum_{e not in A} C_e) phi(x)``.

    Executes STRICTLY the ``k_active`` selected experts per token in deployment dtype (with FP32
    dot accumulation for BF16/FP16 parity), aggregates omitted background coefficients BEFORE
    ``U_bg``, and NEVER materializes ``[M, N, d]`` FP64 tensors in deployed ``forward``.
    """

    def __init__(
        self,
        *,
        shared_gate: Tensor,
        shared_up: Tensor,
        shared_down: Tensor,
        exp_gate: Tensor,
        exp_up: Tensor,
        exp_down: Tensor,
        k_active: int,
        u_bg: Tensor | None = None,
        c_experts: Tensor | None = None,
        proj_bg: Tensor | None = None,
        router: MixedSignedRidgeRouterV80 | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(exp_gate.shape[2])
        self.n_experts = int(exp_gate.shape[0])
        self.expert_width = int(exp_gate.shape[1])
        self.w_shared = int(shared_gate.shape[0])
        k_req = int(k_active)
        if k_req < 0 or k_req > self.n_experts:
            raise ValueError(f"k_active must satisfy 0 <= k_active <= n_experts={self.n_experts}, got {k_req}")
        self.k_active = k_req
        self.last_forward_experts_per_token: int = 0

        self.shared_gate = nn.Parameter(shared_gate.detach().clone(), requires_grad=False)
        self.shared_up = nn.Parameter(shared_up.detach().clone(), requires_grad=False)
        self.shared_down = nn.Parameter(shared_down.detach().clone(), requires_grad=False)
        self.exp_gate = nn.Parameter(exp_gate.detach().clone(), requires_grad=False)
        self.exp_up = nn.Parameter(exp_up.detach().clone(), requires_grad=False)
        self.exp_down = nn.Parameter(exp_down.detach().clone(), requires_grad=False)

        dev = exp_gate.device
        dt = exp_gate.dtype
        if u_bg is None or c_experts is None or int(u_bg.shape[1]) == 0:
            self.register_buffer("u_bg", torch.zeros((self.d_model, 0), device=dev, dtype=dt))
            self.register_buffer("c_experts", torch.zeros((self.n_experts, 0, 1), device=dev, dtype=dt))
            self.register_buffer("proj_bg", torch.zeros((0, self.d_model), device=dev, dtype=dt))
        else:
            self.register_buffer("u_bg", u_bg.detach().to(device=dev, dtype=dt).clone())
            self.register_buffer("c_experts", c_experts.detach().to(device=dev, dtype=dt).clone())
            pb = (
                torch.zeros((0, self.d_model), device=dev, dtype=dt)
                if proj_bg is None
                else proj_bg.detach().to(device=dev, dtype=dt)
            )
            self.register_buffer("proj_bg", pb.clone())
        self.router = router

    @classmethod
    @torch.no_grad()
    def from_dense_mlp(
        cls,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        down_proj: nn.Linear,
        shared_indices: Tensor,
        expert_groups: Tensor,
        *,
        k_active: int,
        u_bg: Tensor | None = None,
        c_experts: Tensor | None = None,
        proj_bg: Tensor | None = None,
        router: MixedSignedRidgeRouterV80 | None = None,
    ) -> AdditiveResidualMoELayerV80:
        wg = gate_proj.weight.detach()
        wu = up_proj.weight.detach()
        wd = down_proj.weight.detach()
        d_ff, d_m = int(wg.shape[0]), int(wg.shape[1])
        sh = shared_indices.to(device=wg.device, dtype=torch.int64)
        eg = expert_groups.to(device=wg.device, dtype=torch.int64)
        if sh.ndim != 1 or eg.ndim != 2:
            raise ValueError(f"Expected 1D shared_indices and 2D expert_groups, got {sh.ndim}D & {eg.ndim}D")
        all_idx = torch.cat((sh, eg.reshape(-1)), dim=0)
        if int(all_idx.numel()) != d_ff:
            raise ValueError(
                f"Partition must cover all d_ff={d_ff} channels exactly once, got {int(all_idx.numel())} indices"
            )
        sorted_idx, _ = torch.sort(all_idx)
        expected = torch.arange(d_ff, device=wg.device, dtype=torch.int64)
        if not extract_bool_v80((sorted_idx == expected).all()):
            raise ValueError("shared_indices and expert_groups must be a disjoint complete permutation of 0..d_ff-1")

        n_exp, w_exp = int(eg.shape[0]), int(eg.shape[1])
        sh_g = wg.index_select(0, sh).contiguous()
        sh_u = wu.index_select(0, sh).contiguous()
        sh_d = wd.index_select(1, sh).contiguous()
        flat_eg = eg.reshape(-1)
        e_g = wg.index_select(0, flat_eg).reshape(n_exp, w_exp, d_m).contiguous()
        e_u = wu.index_select(0, flat_eg).reshape(n_exp, w_exp, d_m).contiguous()
        e_d = wd.index_select(1, flat_eg).transpose(0, 1).reshape(n_exp, w_exp, d_m).transpose(1, 2).contiguous()
        return cls(
            shared_gate=sh_g,
            shared_up=sh_u,
            shared_down=sh_d,
            exp_gate=e_g,
            exp_up=e_u,
            exp_down=e_d,
            k_active=k_active,
            u_bg=u_bg,
            c_experts=c_experts,
            proj_bg=proj_bg,
            router=router,
        )

    def active_payload_bytes(self) -> int:
        bpe = int(self.exp_gate.element_size())
        sh_b = 3 * self.w_shared * self.d_model * bpe
        act_b = 3 * self.k_active * self.expert_width * self.d_model * bpe
        bg_b = int(
            self.u_bg.numel() * self.u_bg.element_size()
            + self.c_experts.numel() * self.c_experts.element_size()
            + self.proj_bg.numel() * self.proj_bg.element_size()
        )
        rt_b = self.router.serialized_payload_bytes() if self.router is not None else 0
        return sh_b + act_b + bg_b + rt_b

    @torch.no_grad()
    def compute_all_expert_outputs_and_backgrounds(self, x2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Calibration/oracle helper computing ``(f_shared, f_experts, b_experts)`` in FP64."""
        x64 = x2.to(torch.float64)
        if self.w_shared > 0:
            a_s = F.silu(x64 @ self.shared_gate.to(torch.float64).transpose(0, 1)) * (
                x64 @ self.shared_up.to(torch.float64).transpose(0, 1)
            )
            f_sh = a_s @ self.shared_down.to(torch.float64).transpose(0, 1)
        else:
            f_sh = torch.zeros_like(x64)
        g_e = torch.einsum("md,nwd->mnw", x64, self.exp_gate.to(torch.float64))
        u_e = torch.einsum("md,nwd->mnw", x64, self.exp_up.to(torch.float64))
        f_exp = torch.einsum("mnw,ndw->mnd", F.silu(g_e) * u_e, self.exp_down.to(torch.float64))

        if int(self.u_bg.shape[1]) > 0:
            phi = build_background_features_v80(x64, self.proj_bg, dtype=torch.float64)
            coeff = torch.einsum("mp,nrp->mnr", phi, self.c_experts.to(torch.float64))
            b_exp = torch.einsum("mnr,dr->mnd", coeff, self.u_bg.to(torch.float64))
        else:
            b_exp = torch.zeros_like(f_exp)
        return f_sh, f_exp, b_exp

    def forward(
        self,
        x: Tensor,
        *,
        active_mask: Tensor | None = None,
        active_indices: Tensor | None = None,
    ) -> Tensor:
        """Deployed sparse-selected forward in deployment dtype (strictly <= k_active experts per token)."""
        orig_shape = x.shape[:-1]
        dev = x.device
        dt = x.dtype
        acc_dt = torch.float32 if dt in (torch.bfloat16, torch.float16) else dt
        x2 = x.reshape(-1, self.d_model)
        m_tok = int(x2.shape[0])

        val_weights: Tensor | None = None
        if active_indices is not None:
            if active_indices.is_floating_point() or active_indices.dtype == torch.bool:
                raise ValueError(f"active_indices must be an integer tensor, got dtype={active_indices.dtype}")
            top_e = active_indices.reshape(m_tok, -1).to(device=dev, dtype=torch.int64)
            k_exec = int(top_e.shape[1])
            if k_exec != self.k_active:
                raise ValueError(f"active_indices width {k_exec} != layer k_active={self.k_active}")
            if m_tok > 0 and k_exec > 0:
                bad_rng = ((top_e < 0) | (top_e >= self.n_experts)).any()
                if k_exec >= 2:
                    s_e, _ = torch.sort(top_e, dim=-1)
                    has_dup = (s_e[:, 1:] == s_e[:, :-1]).any()
                    b_r, b_d = extract_bools_v80((bad_rng, has_dup), fake_default=False)
                    if b_r:
                        raise ValueError(f"active_indices must lie in [0, {self.n_experts})")
                    if b_d:
                        raise ValueError("active_indices must not contain duplicate experts per token")
                elif extract_bool_v80(bad_rng, fake_default=False):
                    raise ValueError(f"active_indices must lie in [0, {self.n_experts})")
            am = torch.zeros((m_tok, self.n_experts), device=dev, dtype=torch.bool)
            if k_exec > 0:
                am.scatter_(1, top_e, True)
        elif active_mask is not None:
            if active_mask.dtype != torch.bool:
                raise ValueError(f"active_mask must have dtype=torch.bool, got {active_mask.dtype}")
            am = active_mask.reshape(m_tok, self.n_experts).to(device=dev, dtype=torch.bool)
            if m_tok > 0 and not extract_bool_v80((am.to(torch.int64).sum(dim=-1) <= self.k_active).all()):
                raise ValueError(f"active_mask row cardinality exceeds layer k_active={self.k_active}")
            k_exec = self.k_active
            if k_exec == 0:
                top_e = torch.empty((m_tok, 0), device=dev, dtype=torch.int64)
            elif k_exec == self.n_experts and extract_bool_v80(am.all()):
                top_e = torch.arange(self.n_experts, device=dev, dtype=torch.int64).unsqueeze(0).expand(m_tok, -1)
            else:
                v_m, top_e = torch.topk(am.to(torch.int64), k=k_exec, dim=-1, largest=True)
                val_weights = v_m.to(dt)
        else:
            k_exec = self.k_active
            if k_exec == 0:
                am = torch.zeros((m_tok, self.n_experts), device=dev, dtype=torch.bool)
                top_e = torch.empty((m_tok, 0), device=dev, dtype=torch.int64)
            elif k_exec == self.n_experts:
                am = torch.ones((m_tok, self.n_experts), device=dev, dtype=torch.bool)
                top_e = torch.arange(self.n_experts, device=dev, dtype=torch.int64).unsqueeze(0).expand(m_tok, -1)
            elif self.router is not None:
                # Pass original unflattened x so prompt_union pools strictly per-prompt!
                sc = self.router(x).reshape(m_tok, self.n_experts)
                _, top_e = torch.topk(sc, k=k_exec, dim=-1)
                am = torch.zeros((m_tok, self.n_experts), device=dev, dtype=torch.bool)
                am.scatter_(1, top_e, True)
            else:
                top_e = torch.arange(k_exec, device=dev, dtype=torch.int64).unsqueeze(0).expand(m_tok, -1)
                am = torch.zeros((m_tok, self.n_experts), device=dev, dtype=torch.bool)
                am[:, :k_exec].fill_(True)

        self.last_forward_experts_per_token = k_exec
        out_acc = torch.zeros((m_tok, self.d_model), device=dev, dtype=acc_dt)

        # 1. Shared channels in deployment dtype
        if self.w_shared > 0:
            a_s = F.silu(x2 @ self.shared_gate.to(dt).transpose(0, 1)) * (x2 @ self.shared_up.to(dt).transpose(0, 1))
            out_acc.add_(a_s.to(acc_dt) @ self.shared_down.to(acc_dt).transpose(0, 1))

        # 2. Active routed experts (strictly k_exec per token, slice BEFORE upcasting exp_down!)
        if k_exec > 0 and m_tok > 0:
            eg_dt = self.exp_gate.to(dt)
            eu_dt = self.exp_up.to(dt)
            ed_dt = self.exp_down.to(dt)
            if k_exec == self.n_experts and val_weights is None:
                for e_idx in range(self.n_experts):
                    a_e = F.silu(x2 @ eg_dt[e_idx].transpose(0, 1)) * (x2 @ eu_dt[e_idx].transpose(0, 1))
                    out_acc.add_(a_e.to(acc_dt) @ ed_dt[e_idx].to(acc_dt).transpose(0, 1))
            else:
                bpe = int(self.exp_gate.element_size())
                elem_per_tok = max(1, 4 * k_exec * self.expert_width * self.d_model * bpe)
                b_step = max(1, min(m_tok, (32 * 1024 * 1024) // elem_per_tok))
                for t0 in range(0, m_tok, b_step):
                    t1 = min(m_tok, t0 + b_step)
                    b_n = t1 - t0
                    xb = x2[t0:t1]
                    eb_flat = top_e[t0:t1].reshape(-1)
                    wb_g = eg_dt.index_select(0, eb_flat).reshape(b_n, k_exec, self.expert_width, self.d_model)
                    wb_u = eu_dt.index_select(0, eb_flat).reshape(b_n, k_exec, self.expert_width, self.d_model)
                    wb_d = (
                        ed_dt.index_select(0, eb_flat).reshape(b_n, k_exec, self.d_model, self.expert_width).to(acc_dt)
                    )
                    a_b = F.silu(torch.einsum("bd,bkwd->bkw", xb, wb_g)) * torch.einsum("bd,bkwd->bkw", xb, wb_u)
                    if val_weights is not None:
                        a_b = a_b * val_weights[t0:t1].unsqueeze(-1)
                    out_acc[t0:t1].add_(torch.einsum("bkw,bkdw->bd", a_b.to(acc_dt), wb_d))

        # 3. Omitted background compensation: aggregate coefficients BEFORE applying U_bg!
        if int(self.u_bg.shape[1]) > 0 and m_tok > 0:
            om_f = (~am).to(acc_dt)
            phi = build_background_features_v80(x2, self.proj_bg, dtype=acc_dt)
            c_omit = torch.einsum("mn,nrp->mrp", om_f, self.c_experts.to(acc_dt))
            coeff_omit = torch.einsum("mrp,mp->mr", c_omit, phi)
            out_acc.add_(coeff_omit @ self.u_bg.to(acc_dt).transpose(0, 1))

        return out_acc.to(dtype=dt).reshape(*orig_shape, self.d_model)


@torch.no_grad()
def run_4arm_moe_bridge_factorial_v80(
    model: nn.Module,
    moe_layers: Mapping[int, AdditiveResidualMoELayerV80],
    eval_batches: Mapping[str, Tensor],
    *,
    eval_scored_masks: Mapping[str, Tensor] | None = None,
    eval_problem_ids: Mapping[str, Tensor] | None = None,
    bridge_context_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    chunk_v: int = 1024,
    max_batch_tokens: int = 2048,
) -> dict[str, Any]:
    """Run Astra's exact 4-arm factorial ``D / A / M / AM`` streamed per micro-batch (bounded VRAM!)."""
    bb, refs = extract_swiglu_layers_v80(model)
    dev = next(model.parameters()).device
    w_lm = bb.lm_head.weight.detach().to(device=dev)
    d_m = refs[0].d_model
    has_bridge = bridge_context_factory is not None
    orig_mlps = {li: refs[li].mlp_module for li in moe_layers}

    per_tier: dict[str, dict[str, float | None]] = {}
    tier_order = list(eval_batches.keys())
    scalar_ts: list[Tensor] = []
    for t_name in tier_order:
        ids_dev = eval_batches[t_name].to(device=dev)
        b_rows = int(ids_dev.shape[0]) if ids_dev.ndim >= 2 else 1
        seq_l = int(ids_dev.shape[1]) if ids_dev.ndim >= 2 else int(ids_dev.numel())
        b_step = max(1, int(max_batch_tokens) // max(1, seq_l)) if ids_dev.ndim >= 2 else 1
        m_parts: list[list[Tensor]] = [[] for _ in range(8)]
        a_parts: list[list[Tensor]] = [[] for _ in range(8)]
        am_parts: list[list[Tensor]] = [[] for _ in range(8)]
        for b0 in range(0, b_rows, b_step):
            b1 = min(b_rows, b0 + b_step)
            sub_ids = ids_dev[b0:b1] if ids_dev.ndim >= 2 else ids_dev
            hd_b = forward_text_backbone_hidden_v80(bb, sub_ids, max_batch_tokens=max_batch_tokens).reshape(-1, d_m)
            ha_b: Tensor | None = None
            if has_bridge and bridge_context_factory is not None:
                with bridge_context_factory():
                    ha_b = forward_text_backbone_hidden_v80(bb, sub_ids, max_batch_tokens=max_batch_tokens).reshape(
                        -1, d_m
                    )
            try:
                for li, moe_mod in moe_layers.items():
                    refs[li].layer_module.mlp = moe_mod
                hm_b = forward_text_backbone_hidden_v80(bb, sub_ids, max_batch_tokens=max_batch_tokens).reshape(-1, d_m)
                ham_b: Tensor | None = None
                if has_bridge and bridge_context_factory is not None:
                    with bridge_context_factory():
                        ham_b = forward_text_backbone_hidden_v80(
                            bb, sub_ids, max_batch_tokens=max_batch_tokens
                        ).reshape(-1, d_m)
            finally:
                for li, orig in orig_mlps.items():
                    refs[li].layer_module.mlp = orig
            blk_m = compute_signed_bridge_token_metrics_v80(hd_b, hd_b, hm_b, w_lm, chunk_v=chunk_v)
            for pi in range(8):
                m_parts[pi].append(blk_m[pi])
            if has_bridge and ha_b is not None and ham_b is not None:
                blk_a = compute_signed_bridge_token_metrics_v80(hd_b, ha_b, ha_b, w_lm, chunk_v=chunk_v)
                blk_am = compute_signed_bridge_token_metrics_v80(hd_b, ha_b, ham_b, w_lm, chunk_v=chunk_v)
                for pi in range(8):
                    a_parts[pi].append(blk_a[pi])
                    am_parts[pi].append(blk_am[pi])
            del hd_b, hm_b, ha_b, ham_b

        sc_t = (
            eval_scored_masks[t_name].reshape(-1).to(device=dev, dtype=torch.bool)
            if (eval_scored_masks is not None and t_name in eval_scored_masks)
            else None
        )
        pid_t = (
            eval_problem_ids[t_name].reshape(-1).to(device=dev, dtype=torch.int64)
            if (eval_problem_ids is not None and t_name in eval_problem_ids)
            else None
        )
        m_cat = tuple(torch.cat(p, dim=0) for p in m_parts)
        agg_m = aggregate_kl_token_metrics_v80(
            (m_cat[0], m_cat[1], m_cat[2], m_cat[3], m_cat[4], m_cat[5], m_cat[6], m_cat[7]),
            scored_mask=sc_t,
            problem_ids=pid_t,
        )
        if not has_bridge:
            scalar_ts.append(agg_m["kl_p_qp"])
        else:
            a_cat = tuple(torch.cat(p, dim=0) for p in a_parts)
            am_cat = tuple(torch.cat(p, dim=0) for p in am_parts)
            agg_a = aggregate_kl_token_metrics_v80(
                (a_cat[0], a_cat[1], a_cat[2], a_cat[3], a_cat[4], a_cat[5], a_cat[6], a_cat[7]),
                scored_mask=sc_t,
                problem_ids=pid_t,
            )
            agg_am = aggregate_kl_token_metrics_v80(
                (am_cat[0], am_cat[1], am_cat[2], am_cat[3], am_cat[4], am_cat[5], am_cat[6], am_cat[7]),
                scored_mask=sc_t,
                problem_ids=pid_t,
            )
            scalar_ts.extend(
                (
                    agg_a["kl_p_q"],
                    agg_m["kl_p_qp"],
                    agg_am["kl_p_qp"],
                    agg_am["bridge_signed_cross"],
                    agg_am["kl_q_qp"],
                    agg_am["identity_max_residual"],
                )
            )
    s_vals = extract_scalars_f64_v80(scalar_ts)
    for ti, t_name in enumerate(tier_order):
        if not has_bridge:
            per_tier[t_name] = {
                "kl_A": None,
                "kl_M": s_vals[ti],
                "kl_AM": None,
                "interaction_I": None,
                "signed_bridge_cross_AM": None,
                "kl_qA_qAM": None,
                "identity_max_residual_AM": None,
            }
        else:
            kl_a, kl_m, kl_am, sc_am, kl_q_am, id_am = s_vals[ti * 6 : (ti + 1) * 6]
            per_tier[t_name] = {
                "kl_A": kl_a,
                "kl_M": kl_m,
                "kl_AM": kl_am,
                "interaction_I": kl_am - kl_a - kl_m,
                "signed_bridge_cross_AM": sc_am,
                "kl_qA_qAM": kl_q_am,
                "identity_max_residual_AM": id_am,
            }

    return {
        "bridge_evaluated": has_bridge,
        "status": "evaluated" if has_bridge else "not_evaluated_no_bridge_context",
        "per_tier": per_tier,
    }
