# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Arm 3a..3e — Pure-GPU independently seeded spectrum-matched protected random controls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.skill_porting.backbone import (
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    get_lm_head_weights_v73,
)
from chord_v80.skill_porting.batched_decode import capture_endpoint_batched_v80
from chord_v80.skill_porting.config import RealCodePortConfigV73, load_v73_transport_deps
from chord_v80.skill_porting.recipient_control import (
    _dual_protected_ridge_f64,
    _measure_matrix_rank_and_frob_f64,
    _project_rank_and_frob_f64,
    hash_arm_state_v80,
)
from chord_v80.skill_porting.subspace import _device_orthonormalize_columns_jacobi


@torch.no_grad()
def build_matched_random_control_v80(
    recipient_model: nn.Module,
    *,
    target_fit_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    n_skill_fit: int,
    target_event_ids: torch.Tensor,
    budget: Mapping[str, Any],
    cfg: RealCodePortConfigV73,
    control_seed: int,
    base_lambda: float = 10.0,
    batch_size: int = 32,
    match_tol: float = 0.05,
) -> dict[str, Any]:
    """Build ONE pure-GPU spectrum-matched random control arm (``Arm 3a..3e``) with exact unregularized
    carrier whitening feasibility checks & post-rounding deployed verification (B06/B11)."""
    usp73, _ = load_v73_transport_deps()
    w_head, _ = get_lm_head_weights_v73(recipient_model)
    dev, dep_dt = w_head.device, w_head.dtype
    v_b, d_b = int(w_head.shape[0]), int(w_head.shape[1])
    layers = get_decoder_layers_v73(recipient_model)
    ev_dev = target_event_ids.to(device=dev, dtype=torch.int64)
    k_ev = int(ev_dev.shape[0])
    is_fake = torch._subclasses.fake_tensor.is_fake(w_head)

    active_layers = [int(l_i) for l_i, lb in sorted(budget["layers"].items()) if lb["active"]]
    cap_all = (
        capture_endpoint_batched_v80(
            recipient_model, target_fit_prompts, ev_dev, active_layers,
            capture_ffn_inputs=True, vocab_chunk_size=cfg.vocab_chunk_size, batch_size=batch_size,
        )
        if len(active_layers) > 0
        else None
    )

    layer_records: list[dict[str, Any]] = []
    # B05/B06: Zero budget or any failed budget SVD MUST fail closed (matched_ok=False)!
    all_matched = (not bool(budget.get("budget_is_zero", False))) and bool(budget.get("all_budget_svds_ok", True))
    for l_i, lb in sorted(budget["layers"].items()):
        if not lb["active"] or cap_all is None:
            layer_records.append(
                {
                    "layer": int(l_i), "active": False, "target_rank": 0, "deployed_rank": 0,
                    "deployed_rank_dtype_tol": 0, "target_frob": 0.0, "deployed_frob": 0.0, "rel_err": 0.0, "ok": True,
                }
            )
            continue
        down_proj = get_ffn_down_proj_v73(layers[l_i])
        w_orig = down_proj.weight.detach().clone()
        h_s = cap_all["ffn_inputs"][l_i][:n_skill_fit].to(torch.float64)
        h_b = cap_all["ffn_inputs"][l_i][n_skill_fit:].to(torch.float64)

        gen: torch.Generator | None = None
        if not is_fake:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(control_seed) + 1009 * (int(l_i) + 1))
        d_rand = torch.randn((int(h_s.shape[0]), d_b), generator=gen, device=dev, dtype=torch.float64)
        m_raw, ok_rg = _dual_protected_ridge_f64(
            h_s, h_b, d_rand, base_lambda=base_lambda, solve_reg=max(cfg.ffn_solve_reg, 1e-5),
            sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol,
        )
        tgt_frob = lb["frob_t"].to(device=dev, dtype=torch.float64)
        tgt_sig = lb["sigmas"]
        m_matched, ok_m = _project_rank_and_frob_f64(
            m_raw, int(lb["rank"]), tgt_frob, target_sigmas=tgt_sig, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )
        w_cand = (w_orig.to(torch.float64) + m_matched.transpose(0, 1)).to(dep_dt)
        lb_ok_t = lb.get("ok_t", torch.ones((), device=dev, dtype=torch.bool))
        w_ok = ok_rg & ok_m & lb_ok_t & torch.isfinite(w_cand).all()
        down_proj.weight.copy_(torch.where(w_ok, w_cand, w_orig))

        actual_dw = down_proj.weight.detach().to(torch.float64) - w_orig.to(torch.float64)
        w_orig_frob_t = torch.sqrt(w_orig.to(torch.float64).square().sum().clamp_min(0.0))
        dep_frob_t, dep_r7_t, dep_rdt_t, spec_err_t, tail_rat_t, dep_ok_t = _measure_matrix_rank_and_frob_f64(
            actual_dw,
            dep_dt,
            target_sigmas=tgt_sig,
            base_frob_t=w_orig_frob_t,
            sweeps=cfg.jacobi_sweeps,
            tol=cfg.eig_tol,
            return_spectrum=True,
        )
        if not is_fake:
            dep_frob = float(dep_frob_t.item())
            rel_err = abs(dep_frob - float(lb["frob_norm"])) / max(1e-12, float(lb["frob_norm"]))
            dep_r7, dep_rdt = int(dep_r7_t.item()), int(dep_rdt_t.item())
            spec_err, tail_rat = float(spec_err_t.item()), float(tail_rat_t.item())
            l_matched = bool(
                w_ok.item()
                and dep_ok_t.item()
                and dep_frob > 0.0
                and rel_err <= match_tol
                and dep_rdt == int(lb["rank"])
                and spec_err <= match_tol
                and tail_rat <= match_tol
            )
            all_matched = all_matched and l_matched
            layer_records.append(
                {
                    "layer": int(l_i), "active": True, "target_rank": int(lb["rank"]),
                    "deployed_rank": dep_r7, "deployed_rank_dtype_tol": dep_rdt,
                    "target_frob": float(lb["frob_norm"]), "deployed_frob": dep_frob,
                    "rel_err": rel_err, "spec_rel_err": spec_err, "tail_energy_ratio": tail_rat, "ok": l_matched,
                }
            )

    adapter = usp73.SkillPortAdapterV73(d_b, cfg.adapter_rank, ev_dev, vocab_size=v_b, device=dev, dtype=dep_dt)
    adapter_record: dict[str, Any] = {
        "active": False, "target_rank": 0, "deployed_rank": 0, "deployed_rank_dtype_tol": 0,
        "target_frob": 0.0, "deployed_frob": 0.0, "rel_err": 0.0, "ok": True,
    }
    if budget["adapter_active"]:
        cap_s2 = capture_endpoint_batched_v80(
            recipient_model, target_fit_prompts[:n_skill_fit], ev_dev, [],
            capture_ffn_inputs=False, vocab_chunk_size=cfg.vocab_chunk_size, batch_size=batch_size,
        )
        x_s64 = cap_s2["final_hidden"].to(torch.float64)
        r_ad = min(int(cfg.adapter_rank), int(budget["adapter_rank"]), int(x_s64.shape[0]), k_ev)
        gen_a: torch.Generator | None = None
        if not is_fake:
            gen_a = torch.Generator(device=dev)
            gen_a.manual_seed(int(control_seed) + 7919)

        # B06: Exact unregularized whitening F^T F so rank-deficient carriers fail closed (NEVER 79.8% ok=True!)
        u0 = torch.randn((d_b, r_ad), generator=gen_a, device=dev, dtype=torch.float64)
        f_mat = x_s64 @ u0
        f_gram = f_mat.transpose(0, 1) @ f_mat
        ev_f, q_f, ok_f, _, _ = jacobi_eigh_f64(
            f_gram, n_sweeps=cfg.jacobi_sweeps, residual_tol=cfg.eig_tol, orth_tol=cfg.eig_tol
        )
        full_rank_ok = (ev_f[:r_ad].amin() > 0.0) & (ev_f[:r_ad].amin() > 1e-10 * ev_f[:1].clamp_min(1e-300))
        inv_sqrt = torch.where(full_rank_ok & (ev_f > 0.0), ev_f.clamp_min(1e-300).rsqrt(), torch.zeros_like(ev_f))
        whiten = (q_f * inv_sqrt.unsqueeze(0)) @ q_f.transpose(0, 1)
        u_j = u0 @ whiten

        v_raw = torch.randn((k_ev, r_ad), generator=gen_a, device=dev, dtype=torch.float64)
        v_j, ok_v = _device_orthonormalize_columns_jacobi(v_raw, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol)
        sig_z = budget["adapter_sigmas"][:r_ad].to(device=dev, dtype=torch.float64)
        c_j = sig_z.unsqueeze(1) * v_j.transpose(0, 1)

        u_full = torch.zeros((d_b, cfg.adapter_rank), device=dev, dtype=torch.float64)
        c_full = torch.zeros((cfg.adapter_rank, k_ev), device=dev, dtype=torch.float64)
        u_full[:, :r_ad] = u_j
        c_full[:r_ad, :] = c_j
        u_dep, c_dep = u_full.to(dep_dt), c_full.to(dep_dt)
        ad_ok = ok_f & full_rank_ok & ok_v & torch.isfinite(u_dep).all() & torch.isfinite(c_dep).all()
        adapter.u_proj.copy_(torch.where(ad_ok, u_dep, torch.zeros_like(u_dep)))
        adapter.c_head.copy_(torch.where(ad_ok, c_dep, torch.zeros_like(c_dep)))

        z_dep = adapter.delta_event_logits(cap_s2["final_hidden"]).to(torch.float64)
        dep_z_frob_t, dep_zr7_t, dep_zrdt_t, z_spec_err_t, z_tail_t, dep_zok_t = _measure_matrix_rank_and_frob_f64(
            z_dep, dep_dt, target_sigmas=sig_z, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol, return_spectrum=True
        )
        ad_bud_ok_t = budget.get("adapter_ok_t", torch.ones((), device=dev, dtype=torch.bool))
        if not is_fake:
            dep_z_frob = float(dep_z_frob_t.item())
            a_z = float(budget["adapter_frob_norm"])
            rel_err = abs(dep_z_frob - a_z) / max(1e-12, a_z)
            dep_zr7, dep_zrdt = int(dep_zr7_t.item()), int(dep_zrdt_t.item())
            z_spec_err, z_tail = float(z_spec_err_t.item()), float(z_tail_t.item())
            ad_matched = bool(
                ad_ok.item()
                and ad_bud_ok_t.item()
                and dep_zok_t.item()
                and dep_z_frob > 0.0
                and rel_err <= match_tol
                and dep_zrdt == int(budget["adapter_rank"])
                and z_spec_err <= match_tol
                and z_tail <= match_tol
            )
            all_matched = all_matched and ad_matched
            adapter_record = {
                "active": True, "target_rank": int(budget["adapter_rank"]),
                "deployed_rank": dep_zr7, "deployed_rank_dtype_tol": dep_zrdt,
                "target_frob": a_z, "deployed_frob": dep_z_frob, "rel_err": rel_err,
                "spec_rel_err": z_spec_err, "tail_energy_ratio": z_tail, "ok": ad_matched,
            }

    art_sha = "" if is_fake else hash_arm_state_v80(recipient_model, sorted(budget["layers"].keys()), adapter)
    return {
        "seed": int(control_seed),
        "adapter": adapter,
        "layer_budgets": layer_records,
        "adapter_budget": adapter_record,
        "matched_ok": all_matched,
        "artifact_sha256": art_sha,
    }
