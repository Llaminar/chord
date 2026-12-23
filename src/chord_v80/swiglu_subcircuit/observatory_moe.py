# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Single-layer Residual MoE fitting, layout resolution & Track 2 orchestration helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64, top_k_eigh_f64
from chord_v80.swiglu_subcircuit.moe_oracle_and_partition import (
    DEFAULT_SPARSITY_RHOS_V80,
    build_balanced_expert_partition_v80,
    evaluate_phase_a_sparsity_ceiling_v80,
    serialize_phase_a_sparsity_ceiling_v80,
    solve_gram_omission_bounds_v80,
)
from chord_v80.swiglu_subcircuit.residual_moe import (
    AdditiveResidualMoELayerV80,
    build_background_features_v80,
    compute_expert_union_stats_v80,
    compute_mask_consistent_router_targets_v80,
    compute_moe_bandwidth_ledger_v80,
    fit_mask_conditioned_background_rrr_v80,
    fit_mixed_signed_ridge_router_v80,
    run_4arm_moe_bridge_factorial_v80,
    solve_moe_layer_budget_dp_v80,
)
from chord_v80.swiglu_subcircuit.spectral_diagnostics import (
    extract_bool_v80,
    extract_bools_v80,
    extract_scalars_f64_v80,
)

__all__ = [
    "choose_moe_layout_v80",
    "fit_single_layer_residual_moe_v80",
    "run_track2_residual_moe_v80",
    "shared_input_eigenspace_v80",
]


def choose_moe_layout_v80(
    d_ff: int,
    w_shared_req: int | None,
    n_experts_req: int | None,
    k_active_req: int | None,
) -> tuple[int, int, int]:
    """Resolve aligned ``(w_shared, n_experts, k_active)`` supporting independent partial overrides."""
    is_7b = d_ff == 18944
    n_exp = (64 if is_7b else (8 if d_ff >= 32 else 4)) if n_experts_req is None else int(n_experts_req)
    if n_exp < 1 or n_exp > d_ff:
        raise ValueError(f"Incompatible MoE layout for d_ff={d_ff}: n_experts={n_exp}")
    if w_shared_req is not None:
        w_sh = int(w_shared_req)
    elif is_7b and n_exp == 64:
        w_sh = 2560
    else:
        routed = (max(n_exp, d_ff - (d_ff // 8)) // n_exp) * n_exp
        w_sh = d_ff - routed
    if k_active_req is not None:
        k_act = int(k_active_req)
    elif is_7b and n_exp == 64:
        k_act = 15
    else:
        k_act = max(1, min(n_exp, int(round(0.25 * n_exp))))
    if w_sh < 0 or w_sh >= d_ff or (d_ff - w_sh) % n_exp != 0 or k_act < 0 or k_act > n_exp:
        raise ValueError(
            f"Incompatible MoE layout for d_ff={d_ff}: w_shared={w_sh}, n_experts={n_exp}, k_active={k_act}"
        )
    return w_sh, n_exp, k_act


@torch.no_grad()
def shared_input_eigenspace_v80(
    x_cal: Tensor,
    max_proj_dim: int,
    *,
    scored_mask: Tensor | None = None,
) -> Tensor:
    """Compute top-``max_proj_dim`` input principal directions ONCE per layer (fail-closed on solver failure!)."""
    x64 = x_cal.to(torch.float64)
    m_tok, d_in = int(x64.shape[0]), int(x64.shape[1])
    p_use = min(max(1, int(max_proj_dim)), d_in)
    if scored_mask is not None:
        sc_f = scored_mask.reshape(-1).to(device=x64.device, dtype=torch.float64)
        x64 = x64 * sc_f.unsqueeze(1)
        denom: float | Tensor = sc_f.sum().clamp_min(1.0)
    else:
        denom = float(max(1, m_tok))
    cx = (x64.transpose(0, 1) @ x64) / denom
    cx_sym = 0.5 * (cx + cx.transpose(0, 1))
    if d_in > 64 and p_use * 3 < d_in:
        _, evecs, ok_eig, _, _ = top_k_eigh_f64(cx_sym, p_use)
        proj = evecs.transpose(0, 1).contiguous()
    else:
        _, evecs, ok_eig, _, _ = jacobi_eigh_f64(cx_sym)
        proj = evecs[:, :p_use].transpose(0, 1).contiguous()
    if not extract_bool_v80(ok_eig):
        raise RuntimeError(f"Input covariance eigensolver failed to converge (d_in={d_in}, p={p_use})")
    return proj


@torch.no_grad()
def _score_router_prompt_isolated_v80(
    router: Any,
    x_flat: Tensor,
    prompt_ids: Tensor,
    *,
    scored_mask: Tensor | None = None,
) -> Tensor:
    """Evaluate router scores purely on-device with strict per-prompt & scored-token isolation for ``prompt_union``."""
    if getattr(router, "mode", "") != "prompt_union":
        return router(x_flat)
    n_tok = int(x_flat.shape[0])
    if n_tok == 0:
        return router(x_flat)
    comp_dt = torch.float32 if x_flat.dtype in (torch.bfloat16, torch.float16) else torch.float64
    psi = router.build_features(x_flat, dtype=comp_dt)
    raw = psi @ router.w_router.to(device=x_flat.device, dtype=comp_dt).transpose(0, 1)
    pid = prompt_ids.reshape(-1).to(device=x_flat.device, dtype=torch.int64)
    same_p = (pid.unsqueeze(1) == pid.unsqueeze(0)).to(comp_dt)
    if scored_mask is not None:
        sc_c = scored_mask.reshape(-1).to(device=x_flat.device, dtype=comp_dt)
        same_p = same_p * sc_c.unsqueeze(0)
    return (same_p @ raw) / same_p.sum(dim=1, keepdim=True).clamp_min(1.0)


@torch.no_grad()
def fit_single_layer_residual_moe_v80(
    ref: Any,
    x_cal: Tensor,
    signed_sketch: Tensor,
    neuron_energy_by_tier: Mapping[str, Tensor],
    *,
    w_shared: int,
    n_experts: int,
    k_active: int,
    bg_rank: int,
    bg_proj_dim: int,
    router_proj_dim: int,
    shared_proj: Tensor | None = None,
    part_cached: Mapping[str, Tensor] | None = None,
    cal_scored_mask: Tensor | None = None,
    partition_strategy: str = "signed_contribution_similarity",
    router_mode: str = "mixed_signed",
) -> dict[str, Any]:
    """Fit one AdditiveResidualMoELayerV80 end-to-end purely zero-backprop (single-pass oracle & fail-closed!)."""
    dev = ref.gate_proj.weight.device
    x_c = x_cal.to(device=dev)
    sc_b = cal_scored_mask.reshape(-1).to(device=dev, dtype=torch.bool) if cal_scored_mask is not None else None
    sc_f = sc_b.to(torch.float64) if sc_b is not None else None
    x_c_masked = x_c * sc_b.to(x_c.dtype).unsqueeze(1) if sc_b is not None else x_c
    part = (
        dict(part_cached)
        if part_cached is not None
        else build_balanced_expert_partition_v80(
            ref.gate_proj.weight.detach(),
            ref.up_proj.weight.detach(),
            ref.down_proj.weight.detach(),
            w_shared=w_shared,
            n_experts=n_experts,
            strategy=partition_strategy,
            signed_sketch=signed_sketch,
            neuron_energy_by_tier=neuron_energy_by_tier,
            x_cal=x_c_masked,
        )
    )
    base_moe = AdditiveResidualMoELayerV80.from_dense_mlp(
        ref.gate_proj, ref.up_proj, ref.down_proj, part["shared_indices"], part["expert_groups"], k_active=k_active
    )
    m_cal = int(x_c.shape[0])
    # Single-pass chunked expert evaluation -> NEVER holds two [M, N, d] FP64 tensors simultaneously!
    tok_step = max(1, min(m_cal, 32))
    f_chunks: list[Tensor] = []
    for t0 in range(0, m_cal, tok_step):
        _, f_blk, _ = base_moe.compute_all_expert_outputs_and_backgrounds(x_c[t0 : t0 + tok_step])
        f_chunks.append(f_blk)
    r_exp = torch.cat(f_chunks, dim=0)  # [M, N, d] — updated IN-PLACE to R_e = F_e - B_e below!
    del f_chunks

    gram0 = torch.einsum("mnd,mpd->mnp", r_exp, r_exp)
    bounds0 = solve_gram_omission_bounds_v80(gram0, k_active=k_active, residuals=r_exp)
    omit_m = bounds0["omission_mask"]

    max_p = max(int(bg_proj_dim), int(router_proj_dim), 1)
    p_all = (
        shared_proj if shared_proj is not None else shared_input_eigenspace_v80(x_c, max_p, scored_mask=cal_scored_mask)
    )
    p_bg_dim = min(max(0, int(bg_proj_dim)), int(p_all.shape[0]))
    p_rt_dim = min(max(1, int(router_proj_dim)), int(p_all.shape[0]))
    proj_bg = p_all[:p_bg_dim].contiguous()
    proj_rt = p_all[:p_rt_dim].contiguous()

    phi_x = build_background_features_v80(x_c, proj_bg, dtype=torch.float64)
    y_omit = (r_exp * omit_m.to(torch.float64).unsqueeze(-1)).sum(dim=1)
    if sc_b is not None and sc_f is not None:
        rrr = fit_mask_conditioned_background_rrr_v80(
            y_omit * sc_f.unsqueeze(1), omit_m & sc_b.unsqueeze(1), phi_x * sc_f.unsqueeze(1), rank=bg_rank
        )
    else:
        rrr = fit_mask_conditioned_background_rrr_v80(y_omit, omit_m, phi_x, rank=bg_rank)

    # Subtract B_e = U_bg C_e phi(x) IN-PLACE in small token chunks (ZERO second [M, N, d] allocation!)
    if int(rrr["u_bg"].shape[1]) > 0:
        u_bg64 = rrr["u_bg"].to(torch.float64)
        c_exp64 = rrr["c_experts"].to(torch.float64)
        for t0 in range(0, m_cal, tok_step):
            t1 = min(m_cal, t0 + tok_step)
            coeff_b = torch.einsum("mp,nrp->mnr", phi_x[t0:t1], c_exp64)
            r_exp[t0:t1].sub_(torch.einsum("mnr,dr->mnd", coeff_b, u_bg64))

    gram_res = torch.einsum("mnd,mpd->mnp", r_exp, r_exp)
    bounds_res = solve_gram_omission_bounds_v80(gram_res, k_active=k_active, residuals=r_exp)
    delta_e = compute_mask_consistent_router_targets_v80(r_exp, bounds_res["omission_mask"])
    router, router_ok = fit_mixed_signed_ridge_router_v80(
        x_c,
        delta_e,
        mode=router_mode,
        proj_dim=p_rt_dim,
        n_cross_pairs=max(2, p_rt_dim // 2),
        proj_p=proj_rt,
        sample_weights=sc_f,
    )
    ok_rrr_b, ok_rt_b = extract_bools_v80((rrr["solver_ok"], router_ok))
    if not ok_rrr_b:
        g_err = extract_scalars_f64_v80((rrr["gain_consistency_err"],))[0]
        raise RuntimeError(
            f"RRR background solver failed at layer {ref.layer_idx} (rank={bg_rank}, gain_err={g_err:.3e})"
        )
    if not ok_rt_b:
        raise RuntimeError(f"Mixed signed ridge router solve failed at layer {ref.layer_idx} (mode={router_mode!r})")

    moe_final = AdditiveResidualMoELayerV80.from_dense_mlp(
        ref.gate_proj,
        ref.up_proj,
        ref.down_proj,
        part["shared_indices"],
        part["expert_groups"],
        k_active=k_active,
        u_bg=rrr["u_bg"],
        c_experts=rrr["c_experts"],
        proj_bg=proj_bg,
        router=router,
    )
    return {
        "moe_layer": moe_final,
        "part": part,
        "proj_all": p_all,
        "bounds_raw": bounds0,
        "bounds_residual": bounds_res,
        "gram_res": gram_res,
        "r_exp": r_exp,
        "rrr": rrr,
        "router_ok": True,
        "delta_e": delta_e,
    }


@torch.no_grad()
def run_track2_residual_moe_v80(
    model: nn.Module,
    refs: Sequence[Any],
    cal_stats: Mapping[str, Any],
    sel_stats: Mapping[str, Any],
    eval_stats: Mapping[str, Any],
    eval_batches: Mapping[str, Tensor],
    *,
    val_separated: bool,
    dense_total_bytes: int,
    dense_swiglu_bytes: int,
    moe_w_shared: int | None,
    moe_n_experts: int | None,
    moe_k_active: int | None,
    moe_bg_ranks: Sequence[int],
    eval_scored_masks: Mapping[str, Tensor] | None = None,
    eval_problem_ids: Mapping[str, Tensor] | None = None,
    bridge_context_factory: Callable[[], AbstractContextManager[Any]] | None,
    chunk_v: int,
) -> dict[str, Any]:
    """Execute Track 2 (Phase A ceiling, RRR rank selection, prompt-isolated router bench, DP & factorial)."""
    last_li = len(refs) - 1
    ref_last = refs[last_li]
    d_model, d_ff = ref_last.d_model, ref_last.d_ff
    dev = ref_last.gate_proj.weight.device
    last_cal = cal_stats["layer_stats"][last_li]
    last_sel = sel_stats["layer_stats"][last_li]
    last_eval = eval_stats["layer_stats"][last_li]

    w_sh, n_exp, k_act = choose_moe_layout_v80(d_ff, moe_w_shared, moe_n_experts, moe_k_active)
    sc_cal_m = (
        last_cal.cached_scored_mask.to(device=dev, dtype=torch.bool)
        if last_cal.cached_scored_mask is not None
        else None
    )
    sc_sel_m = (
        last_sel.cached_scored_mask.to(device=dev, dtype=torch.bool)
        if last_sel.cached_scored_mask is not None
        else None
    )
    sc_ev_m = (
        last_eval.cached_scored_mask.to(device=dev, dtype=torch.bool)
        if last_eval.cached_scored_mask is not None
        else None
    )
    sc_cal_f = sc_cal_m.to(torch.float64) if sc_cal_m is not None else None
    x_cal_last = last_cal.cached_x.to(device=dev)
    x_ev_last = last_eval.cached_x.to(device=dev)
    x_cal_pa = x_cal_last * sc_cal_m.to(x_cal_last.dtype).unsqueeze(1) if sc_cal_m is not None else x_cal_last
    x_ev_pa = x_ev_last * sc_ev_m.to(x_ev_last.dtype).unsqueeze(1) if sc_ev_m is not None else x_ev_last
    phase_a = serialize_phase_a_sparsity_ceiling_v80(
        evaluate_phase_a_sparsity_ceiling_v80(
            ref_last.gate_proj.weight.detach(),
            ref_last.up_proj.weight.detach(),
            ref_last.down_proj.weight.detach(),
            x_ev_pa,
            x_cal=x_cal_pa,
            rhos=DEFAULT_SPARSITY_RHOS_V80,
        )
    )
    bg_proj_d = min(8, d_model)
    rt_proj_d = min(16, d_model)
    shared_proj_last = shared_input_eigenspace_v80(x_cal_last, max(bg_proj_d, rt_proj_d), scored_mask=sc_cal_m)
    part_last = build_balanced_expert_partition_v80(
        ref_last.gate_proj.weight.detach(),
        ref_last.up_proj.weight.detach(),
        ref_last.down_proj.weight.detach(),
        w_shared=w_sh,
        n_experts=n_exp,
        strategy="signed_contribution_similarity",
        signed_sketch=last_cal.signed_sketch,
        neuron_energy_by_tier=last_cal.neuron_energy_by_tier,
        x_cal=x_cal_pa,
    )
    x_sel_last = last_sel.cached_x.to(device=dev)
    y_sel_dense = ref_last.mlp_module(x_sel_last.to(ref_last.gate_proj.weight.dtype)).to(torch.float64)
    sc_sel_w = sc_sel_m.to(torch.float64).unsqueeze(1) if sc_sel_m is not None else None
    y_sel_norm = torch.sqrt(
        ((y_sel_dense.square() * sc_sel_w) if sc_sel_w is not None else y_sel_dense.square()).sum().clamp_min(1.0e-30)
    )

    rrr_sweep: dict[str, dict[str, float]] = {}
    best_r = int(moe_bg_ranks[0])
    best_sel_rel = float("inf")
    last_fit: dict[str, Any] = {}
    for r_bg in moe_bg_ranks:
        fit_r = fit_single_layer_residual_moe_v80(
            ref_last,
            last_cal.cached_x,
            last_cal.signed_sketch,
            last_cal.neuron_energy_by_tier,
            w_shared=w_sh,
            n_experts=n_exp,
            k_active=k_act,
            bg_rank=int(r_bg),
            bg_proj_dim=bg_proj_d,
            router_proj_dim=rt_proj_d,
            shared_proj=shared_proj_last,
            part_cached=part_last,
            cal_scored_mask=sc_cal_m,
        )
        y_sel_m = fit_r["moe_layer"](x_sel_last.to(ref_last.gate_proj.weight.dtype)).to(torch.float64)
        diff_sel2 = (y_sel_dense - y_sel_m).square()
        sel_rel_t = torch.sqrt(((diff_sel2 * sc_sel_w) if sc_sel_w is not None else diff_sel2).sum()) / y_sel_norm
        q_lo_t = fit_r["bounds_residual"]["q_lower"]
        q_hi_t = fit_r["bounds_residual"]["q_upper"]
        if sc_cal_f is not None:
            sc_c_sum = sc_cal_f.sum().clamp_min(1.0)
            q_lo_m = (q_lo_t * sc_cal_f).sum() / sc_c_sum
            q_hi_m = (q_hi_t * sc_cal_f).sum() / sc_c_sum
        else:
            q_lo_m = q_lo_t.mean()
            q_hi_m = q_hi_t.mean()
        a_g, m_g, c_l2, sel_rel, q_lo, q_hi = extract_scalars_f64_v80(
            (
                fit_r["rrr"]["analytical_obj_gain"],
                fit_r["rrr"]["measured_obj_gain"],
                fit_r["rrr"]["cal_rel_l2"],
                sel_rel_t,
                q_lo_m,
                q_hi_m,
            )
        )
        rrr_sweep[f"r={int(r_bg)}"] = {
            "analytical_obj_gain": a_g,
            "measured_obj_gain": m_g,
            "cal_rel_l2": c_l2,
            "sel_rel_l2": sel_rel,
            "gram_q_lower_mean": q_lo,
            "gram_q_upper_mean": q_hi,
        }
        del y_sel_m
        if sel_rel < best_sel_rel:
            best_sel_rel = sel_rel
            best_r = int(r_bg)
            last_fit.clear()
            last_fit = fit_r
        else:
            fit_r.clear()
        del fit_r

    # Prompt-isolated & scored-masked pure-device router comparison (zero host copy, zero padding leakage!)
    router_cmp: dict[str, dict[str, float]] = {}
    y_ev_dense = ref_last.mlp_module(x_ev_last.to(ref_last.gate_proj.weight.dtype)).to(torch.float64)
    sc_ev_w = sc_ev_m.to(torch.float64).unsqueeze(1) if sc_ev_m is not None else None
    y_ev_norm = torch.sqrt(
        ((y_ev_dense.square() * sc_ev_w) if sc_ev_w is not None else y_ev_dense.square()).sum().clamp_min(1.0e-30)
    )
    moe_base: AdditiveResidualMoELayerV80 = last_fit["moe_layer"]
    r_modes = ("static", "linear", "quadratic", "mixed_signed", "prompt_union")
    rel_ev_ts: list[Tensor] = []
    ok_rm_ts: list[Tensor] = []
    rt_bytes_list: list[float] = []
    for r_mode in r_modes:
        rt_m, ok_rm = fit_mixed_signed_ridge_router_v80(
            x_cal_last,
            last_fit["delta_e"],
            mode=r_mode,
            proj_dim=rt_proj_d,
            n_cross_pairs=max(2, rt_proj_d // 2),
            proj_p=shared_proj_last[:rt_proj_d],
            sample_weights=sc_cal_f,
        )
        ok_rm_ts.append(ok_rm)
        sc_ev = _score_router_prompt_isolated_v80(rt_m, x_ev_last, last_eval.cached_prompt_idx, scored_mask=sc_ev_m)
        if k_act > 0:
            _, top_ev = torch.topk(sc_ev, k=k_act, dim=-1)
            y_ev_m = moe_base(x_ev_last.to(ref_last.gate_proj.weight.dtype), active_indices=top_ev).to(torch.float64)
        else:
            y_ev_m = moe_base(
                x_ev_last.to(ref_last.gate_proj.weight.dtype),
                active_mask=torch.zeros((int(x_ev_last.shape[0]), n_exp), device=dev, dtype=torch.bool),
            ).to(torch.float64)
        diff_ev2 = (y_ev_dense - y_ev_m).square()
        rel_ev_ts.append(torch.sqrt(((diff_ev2 * sc_ev_w) if sc_ev_w is not None else diff_ev2).sum()) / y_ev_norm)
        rt_bytes_list.append(float(rt_m.serialized_payload_bytes()))
    ok_rms = extract_bools_v80(ok_rm_ts)
    for idx_m, ok_b in enumerate(ok_rms):
        if not ok_b:
            raise RuntimeError(f"Router mode {r_modes[idx_m]!r} failed ridge solve on layer {last_li}")
    rel_ev_vals = extract_scalars_f64_v80(rel_ev_ts)
    for idx_m, r_mode in enumerate(r_modes):
        router_cmp[r_mode] = {"eval_rel_l2": rel_ev_vals[idx_m], "router_bytes": rt_bytes_list[idx_m]}
    del y_sel_dense, y_ev_dense

    moe_layers_map: dict[int, AdditiveResidualMoELayerV80] = {}
    k_opts_by_layer: dict[int, list[int]] = {}
    opt_loss_rows: list[Tensor] = []
    opt_byte_rows: list[Tensor] = []
    opt_byte_host_rows: list[list[int]] = []
    k_opts_common = sorted({max(1, k_act // 2), k_act, min(n_exp, k_act + 1)})
    for ref in refs:
        st_l = cal_stats["layer_stats"][ref.layer_idx]
        sc_l = st_l.cached_scored_mask.to(device=dev, dtype=torch.bool) if st_l.cached_scored_mask is not None else None
        sc_lf = sc_l.to(torch.float64) if sc_l is not None else None
        fit_l = (
            last_fit
            if ref.layer_idx == last_li
            else fit_single_layer_residual_moe_v80(
                ref,
                st_l.cached_x,
                st_l.signed_sketch,
                st_l.neuron_energy_by_tier,
                w_shared=w_sh,
                n_experts=n_exp,
                k_active=k_act,
                bg_rank=best_r,
                bg_proj_dim=bg_proj_d,
                router_proj_dim=rt_proj_d,
                cal_scored_mask=sc_l,
            )
        )
        moe_l: AdditiveResidualMoELayerV80 = fit_l["moe_layer"]
        moe_layers_map[ref.layer_idx] = moe_l
        k_opts_by_layer[ref.layer_idx] = list(k_opts_common)
        bpe = int(ref.gate_proj.weight.element_size())
        row_l_t: list[Tensor] = []
        row_b_t: list[Tensor] = []
        row_b_h: list[int] = []
        for ko in k_opts_common:
            q_vec = (
                fit_l["bounds_residual"]["q_upper"]
                if ko == k_act
                else solve_gram_omission_bounds_v80(fit_l["gram_res"], k_active=ko, residuals=fit_l["r_exp"])["q_upper"]
            )
            q_u_t = (q_vec * sc_lf).sum() / sc_lf.sum().clamp_min(1.0) if sc_lf is not None else q_vec.mean()
            b_o = max(1, moe_l.active_payload_bytes() + 3 * (ko - k_act) * moe_l.expert_width * d_model * bpe)
            row_l_t.append(q_u_t)
            row_b_t.append(torch.full((), b_o, device=dev, dtype=torch.int64))
            row_b_h.append(b_o)
        opt_loss_rows.append(torch.stack(row_l_t, dim=0))
        opt_byte_rows.append(torch.stack(row_b_t, dim=0))
        opt_byte_host_rows.append(row_b_h)
        # Release ALL per-layer fitting workspaces immediately (including last_fit!) before 4-arm factorial!
        fit_l.clear()
        del fit_l

    tot_moe_b = sum(m.active_payload_bytes() for m in moe_layers_map.values())
    dp_res = solve_moe_layer_budget_dp_v80(
        torch.stack(opt_loss_rows, dim=0),
        torch.stack(opt_byte_rows, dim=0),
        byte_budget=tot_moe_b,
        option_bytes_host=opt_byte_host_rows,
    )
    dp_ok = extract_bool_v80(dp_res["ok"])
    within_b = extract_bool_v80(dp_res["within_budget"])
    dp_scalars = extract_scalars_f64_v80(
        (dp_res["opt_loss"], dp_res["chosen_total_bytes"], *dp_res["chosen_idx"].unbind(0))
    )
    raw_opt_l = dp_scalars[0]
    chosen_tot_b = int(round(dp_scalars[1]))
    chosen_k_by_layer: dict[int, int] = {}
    if dp_ok:
        for li_pos, ref in enumerate(refs):
            c_idx = int(round(dp_scalars[2 + li_pos]))
            k_sel = k_opts_by_layer[ref.layer_idx][c_idx]
            moe_layers_map[ref.layer_idx].k_active = k_sel
            chosen_k_by_layer[ref.layer_idx] = k_sel
    else:
        for ref in refs:
            chosen_k_by_layer[ref.layer_idx] = moe_layers_map[ref.layer_idx].k_active

    factorial = run_4arm_moe_bridge_factorial_v80(
        model,
        moe_layers_map,
        eval_batches,
        eval_scored_masks=eval_scored_masks,
        eval_problem_ids=eval_problem_ids,
        bridge_context_factory=bridge_context_factory,
        chunk_v=chunk_v,
    )
    k_last_eff = moe_layers_map[last_li].k_active
    am_u = torch.zeros((int(x_ev_last.shape[0]), n_exp), device=dev, dtype=torch.bool)
    if k_last_eff > 0:
        sc_last = (
            _score_router_prompt_isolated_v80(
                moe_base.router, x_ev_last, last_eval.cached_prompt_idx, scored_mask=sc_ev_m
            )
            if moe_base.router is not None
            else torch.zeros((int(x_ev_last.shape[0]), n_exp), device=dev)
        )
        _, top_u = torch.topk(sc_last, k=k_last_eff, dim=-1)
        am_u.scatter_(1, top_u, True)
        if sc_ev_m is not None:
            am_u = am_u & sc_ev_m.unsqueeze(1)
    union_stats = compute_expert_union_stats_v80(am_u)

    dep_mlp_act_b = sum(
        3 * (m.w_shared + m.k_active * m.expert_width) * m.d_model * int(m.exp_gate.element_size())
        for m in moe_layers_map.values()
    )
    dep_tot_act_b = sum(m.active_payload_bytes() for m in moe_layers_map.values())
    dep_aux_b = max(0, dep_tot_act_b - dep_mlp_act_b)
    dep_bw_ledger = compute_moe_bandwidth_ledger_v80(
        mlp_bytes=dense_swiglu_bytes,
        fixed_bytes=max(0, dense_total_bytes - dense_swiglu_bytes),
        rho_active=float(dep_mlp_act_b) / float(max(1, dense_swiglu_bytes)),
        aux_bytes=dep_aux_b,
    )
    return {
        "layout": {
            "w_shared": w_sh,
            "n_experts": n_exp,
            "k_active_default": k_act,
            "chosen_k_active_by_layer": chosen_k_by_layer,
            "bg_rank": best_r,
            "bg_rank_selection_split": "validation" if val_separated else "evaluation_fallback",
        },
        "phase_a_sparsity_ceiling": phase_a,
        "rrr_rank_sweep": rrr_sweep,
        "router_comparison": router_cmp,
        "expert_union_stats": union_stats,
        "heterogeneous_dp": {
            "ok": dp_ok,
            "applied_to_deployed_layers": dp_ok,
            "opt_loss": raw_opt_l if (dp_ok and math.isfinite(raw_opt_l)) else None,
            "chosen_total_bytes": chosen_tot_b,
            "byte_budget": int(dp_res["byte_budget"]),
            "bin_bytes_used": int(dp_res["bin_bytes_used"]),
            "within_budget": within_b,
        },
        "factorial_4arm_D_A_M_AM": factorial,
        "deployed_b1_bandwidth_ledger": dep_bw_ledger,
        "qwen25_7b_b1_bandwidth_ledger": compute_moe_bandwidth_ledger_v80(),
    }
