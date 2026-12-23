# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Per-layer zero-backprop Dense SwiGLU -> Pruned Residual MoE builder & DP heterogeneous k allocator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.numerics.jacobi import jacobi_eigh_f64, top_k_eigh_f64
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import Step1TranspileConfigV80
from chord_v80.swiglu_subcircuit.moe_oracle_and_partition import build_balanced_expert_partition_v80
from chord_v80.swiglu_subcircuit.moe_router_and_dp import (
    compute_mask_consistent_router_targets_v80,
    fit_mixed_signed_ridge_router_v80,
    solve_moe_layer_budget_dp_v80,
)
from chord_v80.swiglu_subcircuit.residual_moe import (
    AdditiveResidualMoELayerV80,
    build_background_features_v80,
    fit_mask_conditioned_background_rrr_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import LayerSwiGLUStatsV80, SwiGLULayerRefV80

__all__ = [
    "LayerMoEConversionReportV80",
    "build_pruned_residual_moe_layer_v80",
    "fit_bg_projection_v80",
    "solve_optional_dp_k_schedule_v80",
]


@dataclass(frozen=True)
class LayerMoEConversionReportV80:
    """Per-layer zero-backprop Dense SwiGLU -> Pruned Residual MoE conversion telemetry."""

    layer_idx: int
    d_ff_dense: int
    w_keep: int
    w_shared: int
    n_experts: int
    expert_width: int
    k_active: int
    bg_rank_used: int
    cal_rel_l2_sparse: float
    cal_rel_l2_all_on: float
    active_payload_bytes: int
    router_solver_ok: bool
    bg_solver_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "d_ff_dense": self.d_ff_dense,
            "w_keep": self.w_keep,
            "w_shared": self.w_shared,
            "n_experts": self.n_experts,
            "expert_width": self.expert_width,
            "k_active": self.k_active,
            "bg_rank_used": self.bg_rank_used,
            "cal_rel_l2_sparse": self.cal_rel_l2_sparse,
            "cal_rel_l2_all_on": self.cal_rel_l2_all_on,
            "active_payload_bytes": self.active_payload_bytes,
            "router_solver_ok": self.router_solver_ok,
            "bg_solver_ok": self.bg_solver_ok,
        }


@torch.no_grad()
def fit_bg_projection_v80(x_cal: Tensor, bg_proj_dim: int) -> Tensor | None:
    """Fit top-``p`` input PCA directions purely on-device for background features ``phi(x) = [1; P_bg x]``."""
    p_req = min(max(0, int(bg_proj_dim)), int(x_cal.shape[1]))
    if p_req == 0 or int(x_cal.shape[0]) == 0:
        return None
    x64 = x_cal.to(torch.float64)
    d_in = int(x64.shape[1])
    cov = (x64.transpose(0, 1) @ x64) / float(max(1, int(x64.shape[0])))
    cov_sym = 0.5 * (cov + cov.transpose(0, 1))
    if d_in > 64 and p_req * 3 < d_in:
        _, evecs, _, _, _ = top_k_eigh_f64(cov_sym, p_req)
        proj = evecs.transpose(0, 1).contiguous()
    else:
        _, evecs, _, _, _ = jacobi_eigh_f64(cov_sym)
        proj = evecs[:, :p_req].transpose(0, 1).contiguous()
    # Scale-normalize P_bg so phi(x) = [1; P_bg x] is unit-scale O(1) across Pre-LN depth (prevents 10^5x cond!)
    z_raw = x64 @ proj.transpose(0, 1)
    rms = torch.sqrt(z_raw.square().mean(dim=0).clamp_min(1.0e-12))
    return (proj / rms.unsqueeze(1)).contiguous()


@torch.no_grad()
def build_pruned_residual_moe_layer_v80(
    layer_ref: SwiGLULayerRefV80,
    stats: LayerSwiGLUStatsV80,
    config: Step1TranspileConfigV80,
    *,
    k_active_override: int | None = None,
) -> tuple[AdditiveResidualMoELayerV80, LayerMoEConversionReportV80]:
    """Zero-backprop Dense SwiGLU -> resident ``w_keep`` Pruned Residual MoE + RRR background + signed router."""
    wg = layer_ref.gate_proj.weight.detach()
    wu = layer_ref.up_proj.weight.detach()
    wd = layer_ref.down_proj.weight.detach()
    dev, dt = wg.device, wg.dtype
    d_ff, d_model = layer_ref.d_ff, layer_ref.d_model
    w_keep = min(int(config.w_keep), d_ff)
    w_shared = int(config.w_shared)
    n_exp = int(config.n_experts)
    k_act = int(config.k_active if k_active_override is None else k_active_override)
    if (w_keep - w_shared) % n_exp != 0:
        raise ValueError(f"Layer {layer_ref.layer_idx}: w_keep-w_shared={w_keep - w_shared} not divisible by {n_exp}")

    if stats.neuron_energy_by_tier:
        en_tot = torch.stack(
            [t.to(device=dev, dtype=torch.float64) for t in stats.neuron_energy_by_tier.values()], dim=0
        ).sum(dim=0)
    else:
        un = torch.sqrt(wu.to(torch.float64).square().sum(dim=1).clamp_min(1.0e-30))
        dn = torch.sqrt(wd.to(torch.float64).square().sum(dim=0).clamp_min(1.0e-30))
        en_tot = un * dn

    if w_keep == d_ff:
        keep_idx = torch.arange(d_ff, device=dev, dtype=torch.int64)
    else:
        keep_idx, _ = torch.sort(torch.topk(en_tot, k=w_keep, dim=0, largest=True, sorted=False).indices)

    wg_k = wg.index_select(0, keep_idx).contiguous()
    wu_k = wu.index_select(0, keep_idx).contiguous()
    wd_k = wd.index_select(1, keep_idx).contiguous()

    sk_kept = stats.signed_sketch.to(device=dev).index_select(0, keep_idx)
    en_kept = {k: v.to(device=dev).index_select(0, keep_idx) for k, v in stats.neuron_energy_by_tier.items()}
    x_cal = stats.cached_x.to(device=dev, dtype=dt)
    y_dense = stats.cached_y.to(device=dev, dtype=torch.float64)
    # R3-P2-1: Static zero-sync masking for direct cached_scored_mask callers (0 .item() syncs, 0 nonzero!)
    if stats.cached_scored_mask is not None and int(x_cal.shape[0]) > 0:
        sm = stats.cached_scored_mask.to(device=dev, dtype=torch.bool).reshape(-1, 1)
        x_cal = x_cal * sm.to(dtype=dt)
        y_dense = y_dense * sm.to(dtype=torch.float64)

    # R2-P0-1(b): Partition BEFORE constructing gp_k/up_k/dp_k and immediately drop wg_k/wu_k/wd_k (-550 MB Layer-0!)
    part = build_balanced_expert_partition_v80(
        wg_k,
        wu_k,
        wd_k,
        w_shared=w_shared,
        n_experts=n_exp,
        strategy=config.partition_strategy,
        signed_sketch=sk_kept,
        neuron_energy_by_tier=en_kept,
        x_cal=x_cal if int(x_cal.shape[0]) > 0 else None,
        seed=int(config.seed) + int(layer_ref.layer_idx),
    )
    sh_idx = part["shared_indices"]
    exp_groups = part["expert_groups"]

    gp_k = nn.Linear(d_model, w_keep, bias=False, device=dev, dtype=dt)
    up_k = nn.Linear(d_model, w_keep, bias=False, device=dev, dtype=dt)
    dp_k = nn.Linear(w_keep, d_model, bias=False, device=dev, dtype=dt)
    gp_k.weight.copy_(wg_k)
    up_k.weight.copy_(wu_k)
    dp_k.weight.copy_(wd_k)
    del wg_k, wu_k, wd_k

    base_moe = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp_k,
        up_k,
        dp_k,
        sh_idx,
        exp_groups,
        k_active=k_act,
    )
    m_tok = int(x_cal.shape[0])
    if m_tok > 0:
        f_sh, f_exp, _ = base_moe.compute_all_expert_outputs_and_backgrounds(x_cal)
        del base_moe
        exp_en = f_exp.square().sum(dim=-1)
        if k_act > 0:
            _, top_e = torch.topk(exp_en, k=k_act, dim=-1, largest=True)
            act_m = torch.zeros((m_tok, n_exp), device=dev, dtype=torch.bool).scatter_(1, top_e, True)
        else:
            act_m = torch.zeros((m_tok, n_exp), device=dev, dtype=torch.bool)
        omit_m = ~act_m
        f_act = (f_exp * act_m.to(torch.float64).unsqueeze(-1)).sum(dim=1)
        y_omit = y_dense - (f_sh + f_act)

        # Lever (a) (#2524/#2570): Cap np_dim <= min(64, m_tok//2) for exact Jacobi SVD & overdetermination
        max_bg_p = (min(m_tok // 2, 64) // n_exp) - 1
        if config.bg_rank > 0 and max_bg_p >= 0:
            p_eff = min(int(config.bg_proj_dim), max_bg_p)
            proj_bg = (
                fit_bg_projection_v80(x_cal, p_eff)
                if p_eff > 0
                else torch.zeros((0, d_model), device=dev, dtype=torch.float64)
            )
            phi_x = build_background_features_v80(x_cal, proj_bg, dtype=torch.float64)
            bg_fit = fit_mask_conditioned_background_rrr_v80(
                y_omit,
                omit_m,
                phi_x,
                rank=config.bg_rank,
                ridge_lambda=config.bg_ridge_lambda,
            )
            bg_ok_t = bg_fit["solver_ok"]
            ok_scale = bg_ok_t.to(device=dev, dtype=torch.float64)
            u_bg = bg_fit["u_bg"] * ok_scale
            c_experts = bg_fit["c_experts"] * ok_scale
            bg_rank_used = int(bg_fit["rank_used"])
        else:
            u_bg, c_experts, proj_bg = None, None, None
            bg_rank_used = 0
            bg_ok_t = torch.ones((), device=dev, dtype=torch.bool)

        targets = compute_mask_consistent_router_targets_v80(f_exp, omit_m)
        router, rt_ok_t = fit_mixed_signed_ridge_router_v80(
            x_cal,
            targets,
            mode=config.router_mode,
            proj_dim=min(config.router_proj_dim, d_model),
            n_cross_pairs=config.router_cross_pairs,
            ridge_lambda=config.router_ridge_lambda,
        )
    else:
        del base_moe
        u_bg, c_experts, proj_bg, router = None, None, None, None
        bg_rank_used = 0
        bg_ok_t = torch.ones((), device=dev, dtype=torch.bool)
        rt_ok_t = torch.ones((), device=dev, dtype=torch.bool)

    moe_layer = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp_k,
        up_k,
        dp_k,
        sh_idx,
        exp_groups,
        k_active=k_act,
        u_bg=u_bg,
        c_experts=c_experts,
        proj_bg=proj_bg,
        router=router,
    )

    if m_tok > 0 and not _is_fake_mode_active():
        y_sp = moe_layer(x_cal).to(torch.float64)
        y_norm2 = y_dense.square().sum().clamp_min(1.0e-30)
        rel_sp_t = torch.sqrt((y_dense - y_sp).square().sum() / y_norm2)
        all_m = torch.ones((m_tok, n_exp), device=dev, dtype=torch.bool)
        moe_all = AdditiveResidualMoELayerV80.from_dense_mlp(gp_k, up_k, dp_k, sh_idx, exp_groups, k_active=n_exp)
        y_ao = moe_all(x_cal, active_mask=all_m).to(torch.float64)
        del moe_all
        rel_ao_t = torch.sqrt((y_dense - y_ao).square().sum() / y_norm2)
        packed = torch.stack((rel_sp_t, rel_ao_t, rt_ok_t.to(torch.float64), bg_ok_t.to(torch.float64)))
        vals = packed.to("cpu").tolist()
        rel_sp, rel_ao, rt_ok, bg_ok = float(vals[0]), float(vals[1]), bool(vals[2] > 0.5), bool(vals[3] > 0.5)
    else:
        rel_sp, rel_ao, rt_ok, bg_ok = 0.0, 0.0, True, True
    del gp_k, up_k, dp_k

    rep = LayerMoEConversionReportV80(
        layer_idx=layer_ref.layer_idx,
        d_ff_dense=d_ff,
        w_keep=w_keep,
        w_shared=w_shared,
        n_experts=n_exp,
        expert_width=(w_keep - w_shared) // n_exp,
        k_active=k_act,
        bg_rank_used=bg_rank_used,
        cal_rel_l2_sparse=rel_sp,
        cal_rel_l2_all_on=rel_ao,
        active_payload_bytes=moe_layer.active_payload_bytes(),
        router_solver_ok=rt_ok,
        bg_solver_ok=bg_ok,
    )
    return moe_layer, rep


@torch.no_grad()
def solve_optional_dp_k_schedule_v80(
    layer_refs: list[SwiGLULayerRefV80],
    layer_stats: dict[int, LayerSwiGLUStatsV80],
    config: Step1TranspileConfigV80,
) -> tuple[list[int], dict[str, Any]]:
    """Optional heterogeneous per-layer ``k_active`` DP allocation using sealed ``solve_moe_layer_budget_dp_v80``."""
    n_layers = len(layer_refs)
    k0 = int(config.k_active)
    cands = sorted(
        {
            max(1, k0 - 4),
            max(1, k0 - 2),
            max(1, k0 - 1),
            k0,
            min(config.n_experts, k0 + 1),
            min(config.n_experts, k0 + 2),
            min(config.n_experts, k0 + 4),
        }
    )
    dev = layer_refs[0].gate_proj.weight.device
    bpe = int(layer_refs[0].gate_proj.weight.element_size())
    w_exp = config.expert_width
    opt_losses = torch.zeros((n_layers, len(cands)), device=dev, dtype=torch.float64)
    opt_bytes = torch.zeros((n_layers, len(cands)), device=dev, dtype=torch.int64)
    host_rows: list[list[int]] = []
    for li, ref in enumerate(layer_refs):
        st = layer_stats[li]
        en_sorted: Tensor | None = None
        if not _is_fake_mode_active() and st.neuron_energy_by_tier:
            en_tot = torch.stack(
                [t.to(device=dev, dtype=torch.float64) for t in st.neuron_energy_by_tier.values()], dim=0
            ).sum(dim=0)
            en_sorted, _ = torch.sort(en_tot, descending=True)
        row_b: list[int] = []
        for ci, kc in enumerate(cands):
            act_w = config.w_shared + kc * w_exp
            b_val = 3 * act_w * ref.d_model * bpe
            opt_bytes[li, ci] = b_val
            row_b.append(b_val)
            if en_sorted is not None:
                cut = min(int(en_sorted.numel()), int(act_w))
                en_tot_s = en_sorted.sum().clamp_min(1.0e-12)
                opt_losses[li, ci] = en_sorted[cut:].sum() / en_tot_s
            else:
                omit_f = max(0.0, 1.0 - float(act_w) / float(max(1, config.w_keep)))
                opt_losses[li, ci] = omit_f * omit_f
        host_rows.append(row_b)
    byte_budget = n_layers * 3 * config.active_mlp_width * layer_refs[0].d_model * bpe
    dp_res = solve_moe_layer_budget_dp_v80(
        opt_losses,
        opt_bytes,
        byte_budget=byte_budget,
        option_bytes_host=host_rows,
    )
    if _is_fake_mode_active():
        chosen_k = [k0] * n_layers
        ok_b = True
    else:
        idx_list = [int(v) for v in dp_res["chosen_idx"].detach().to("cpu").tolist()]
        ok_b = bool(dp_res["ok"].item()) and bool(dp_res["within_budget"].item())
        chosen_k = [cands[idx] for idx in idx_list] if ok_b else [k0] * n_layers
    return chosen_k, {"candidates": cands, "chosen_k_per_layer": chosen_k, "dp_ok": ok_b, "byte_budget": byte_budget}
