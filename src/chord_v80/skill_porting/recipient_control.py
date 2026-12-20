# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Arm 4 (recipient-only matched self-calibration), budget extraction, and weight snapshot helpers."""

from __future__ import annotations

import ctypes
import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.skill_porting.backbone import (
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    get_lm_head_weights_v73,
)
from chord_v80.skill_porting.batched_decode import capture_endpoint_batched_v80
from chord_v80.skill_porting.config import RealCodePortConfigV73, load_v73_transport_deps
from chord_v80.skill_porting.subspace import (
    _device_top_r_right_directions,
    _dual_protected_ridge_f64,
    _measure_matrix_rank_and_frob_f64,
    _project_rank_and_frob_f64,
    _pure_batched_spd_cholesky_solve_f64,
    _spd_solve_jacobi_f64,
    _thin_svd_via_jacobi_f64,
)


@torch.no_grad()
def capture_ffn_weights_v80(model: nn.Module, layer_indices: Sequence[int]) -> dict[int, torch.Tensor]:
    """Snapshot FFN down-projection weights for ``layer_indices`` so multi-arm trials restore cleanly."""
    layers = get_decoder_layers_v73(model)
    return {int(l_i): get_ffn_down_proj_v73(layers[int(l_i)]).weight.detach().clone() for l_i in layer_indices}


@torch.no_grad()
def restore_ffn_weights_v80(model: nn.Module, snapshots: Mapping[int, torch.Tensor]) -> None:
    """Restore FFN down-projection weights from ``snapshots`` atomically in place."""
    layers = get_decoder_layers_v73(model)
    for l_i, w_orig in snapshots.items():
        get_ffn_down_proj_v73(layers[int(l_i)]).weight.copy_(w_orig)


def _update_sha256_tensor_bytes(h: Any, t_cpu: torch.Tensor) -> None:
    """Zero-copy C-buffer SHA-256 update (>3,200x faster than iterating UntypedStorage, 0 NumPy)."""
    u8 = t_cpu.contiguous().reshape(-1).view(torch.uint8)
    n_bytes = int(u8.numel())
    if n_bytes > 0:
        h.update(memoryview((ctypes.c_ubyte * n_bytes).from_address(int(u8.data_ptr()))))


def hash_arm_state_v80(
    model: nn.Module,
    layer_indices: Sequence[int],
    adapter: Any | None,
) -> str:
    """Deterministic SHA-256 over exact FP64 weights, deployed dtype tags, and adapter event IDs (B14)."""
    h = hashlib.sha256()
    layers = get_decoder_layers_v73(model)
    for l_i in sorted(int(x) for x in layer_indices):
        w = get_ffn_down_proj_v73(layers[l_i]).weight.detach()
        h.update(int(l_i).to_bytes(4, "little"))
        h.update(str(w.dtype).encode("utf-8"))
        _update_sha256_tensor_bytes(h, w.to(device="cpu", dtype=torch.float64))
    if adapter is not None:
        ev = adapter.event_token_ids.detach().to(device="cpu", dtype=torch.int64)
        h.update(b"adapter_events:")
        h.update(int(ev.shape[0]).to_bytes(8, "little"))
        _update_sha256_tensor_bytes(h, ev)
        for t in (adapter.u_proj, adapter.c_head):
            td = t.detach()
            h.update(str(td.dtype).encode("utf-8"))
            _update_sha256_tensor_bytes(h, td.to(device="cpu", dtype=torch.float64))
    return h.hexdigest()


@torch.no_grad()
def extract_real_intervention_budget_v80(
    orig_ffn_weights: Mapping[int, torch.Tensor],
    real_model: nn.Module,
    real_adapter: Any | None,
    x_skill_fit: torch.Tensor,
    *,
    jacobi_sweeps: int = 16,
    eig_tol: float = 1e-6,
) -> dict[str, Any]:
    """Extract exact per-layer FFN norms/spectra (NO 128 cap!) and Stage 2 calibration response
    on common calibration inputs ``x_skill_fit`` (B05/B06/B11)."""
    layers = get_decoder_layers_v73(real_model)
    dev = x_skill_fit.device
    is_fake = torch._subclasses.fake_tensor.is_fake(x_skill_fit)
    layer_budgets: dict[int, dict[str, Any]] = {}
    any_active = False

    for l_i in sorted(orig_ffn_weights.keys()):
        w_orig = orig_ffn_weights[l_i].to(device=dev, dtype=torch.float64)
        dw = get_ffn_down_proj_v73(layers[l_i]).weight.detach().to(device=dev, dtype=torch.float64) - w_orig
        r_cap = min(int(dw.shape[0]), int(dw.shape[1]))
        _, sig, _, ok_s = _thin_svd_via_jacobi_f64(dw, r_cap, sweeps=jacobi_sweeps, tol=eig_tol)
        frob_t = torch.sqrt(dw.square().sum().clamp_min(0.0))
        eff_r_t = (sig > 1e-7 * sig[:1].clamp_min(1e-300)).sum(dtype=torch.int64)
        if is_fake:
            layer_budgets[l_i] = {
                "active": True, "frob_t": frob_t, "frob_norm": 1.0,
                "rank": r_cap, "sigmas": sig, "ok_t": ok_s,
            }
            any_active = True
            continue
        frob = float(frob_t.item())
        if frob <= 1e-15:
            layer_budgets[l_i] = {
                "active": False, "frob_t": frob_t, "frob_norm": 0.0, "rank": 0,
                "sigmas": torch.zeros((0,), device=dev, dtype=torch.float64), "ok_t": ok_s,
            }
            continue
        eff_rank = max(1, int(eff_r_t.item()))
        any_active = True
        layer_budgets[l_i] = {
            "active": True, "frob_t": frob_t, "frob_norm": frob, "rank": eff_rank,
            "sigmas": sig[:eff_rank].clone(), "ok_t": ok_s,
        }

    adapter_active = False
    adapter_frob = 0.0
    adapter_rank = 0
    adapter_sigmas = torch.zeros((0,), device=dev, dtype=torch.float64)
    adapter_frob_t = torch.zeros((), device=dev, dtype=torch.float64)
    adapter_ok_t = torch.ones((), device=dev, dtype=torch.bool)
    if real_adapter is not None:
        z_real = real_adapter.delta_event_logits(x_skill_fit).to(torch.float64)
        adapter_frob_t = torch.sqrt(z_real.square().sum().clamp_min(0.0))
        r_ad = min(int(real_adapter.carrier_rank), int(z_real.shape[0]), int(z_real.shape[1]))
        _, sig_z, _, ok_z = _thin_svd_via_jacobi_f64(z_real, r_ad, sweeps=jacobi_sweeps, tol=eig_tol)
        adapter_ok_t = ok_z
        if is_fake:
            adapter_active, adapter_frob, adapter_rank, adapter_sigmas = True, 1.0, r_ad, sig_z
            any_active = True
        else:
            a_frob = float(adapter_frob_t.item())
            if a_frob > 1e-15:
                adapter_active = True
                adapter_frob = a_frob
                eff_r_z = max(1, int((sig_z > 1e-7 * sig_z[:1].clamp_min(1e-300)).sum().item()))
                adapter_rank = eff_r_z
                adapter_sigmas = sig_z[:eff_r_z].clone()
                any_active = True

    all_svds_ok = True
    if not is_fake:
        all_svds_ok = all(bool(lb["ok_t"].item()) for lb in layer_budgets.values()) and bool(adapter_ok_t.item())

    return {
        "layers": layer_budgets,
        "adapter_active": adapter_active,
        "adapter_frob_t": adapter_frob_t,
        "adapter_frob_norm": adapter_frob,
        "adapter_rank": adapter_rank,
        "adapter_sigmas": adapter_sigmas,
        "adapter_ok_t": adapter_ok_t,
        "all_budget_svds_ok": all_svds_ok,
        "budget_is_zero": not any_active,
    }


def _build_recipient_supervision_prompts(
    target_fit_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    n_skill_fit: int,
    target_event_ids: torch.Tensor,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor | None]], torch.Tensor]:
    """Slice code prompts ``[1, T>=2]`` into prefix ``[:, :-1]`` and next-token event label purely on
    device (B05/B11: rejects ``T < 2`` instead of reusing a singleton token; ZERO ``.item()``!)."""
    dev = target_event_ids.device
    k_ev = int(target_event_ids.shape[0])
    sup_prompts: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    next_tok_tensors: list[torch.Tensor] = []
    for i, (inp, mask) in enumerate(target_fit_prompts):
        if i < n_skill_fit:
            if int(inp.shape[1]) < 2:
                raise ValueError(
                    f"Skill calibration prompt {i} has length {int(inp.shape[1])} < 2; "
                    "cannot form leak-free prefix/next-token supervision pair"
                )
            next_tok_tensors.append(inp[0, -1:].to(device=dev, dtype=torch.int64))
            sup_prompts.append((inp[:, :-1], None if mask is None else mask[:, :-1]))
        else:
            sup_prompts.append((inp, mask))

    next_toks = torch.cat(next_tok_tensors, dim=0)
    matches = next_toks.unsqueeze(1) == target_event_ids.unsqueeze(0)
    has_match = matches.any(dim=1)
    idx_ar = torch.arange(k_ev, device=dev, dtype=torch.int64).unsqueeze(0)
    matched_idx = (matches.to(torch.int64) * idx_ar).sum(dim=1)
    lbl_t = torch.where(has_match, matched_idx, torch.full_like(matched_idx, k_ev))
    return sup_prompts, lbl_t


@torch.no_grad()
def _recipient_target_shift_f64(
    recipient_event_logits: torch.Tensor,
    labels_ev: torch.Tensor,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute recipient-only shifted distribution ``q = (1 - eta) p + eta e_y`` and ``Y = E(q) - E(p)``."""
    z64 = recipient_event_logits.to(torch.float64)
    p = F.softmax(z64 - z64.amax(dim=-1, keepdim=True), dim=-1)
    one_hot = F.one_hot(labels_ev.clamp(0, int(z64.shape[1]) - 1), num_classes=int(z64.shape[1])).to(torch.float64)
    q = (1.0 - float(eta)) * p + float(eta) * one_hot
    log_p = torch.log(p.clamp_min(1e-300))
    log_q = torch.log(q.clamp_min(1e-300))
    return (log_q[:, :-1] - log_q[:, -1:]) - (log_p[:, :-1] - log_p[:, -1:]), q


@torch.no_grad()
def fit_recipient_only_matched_v80(
    recipient_model: nn.Module,
    *,
    target_fit_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    n_skill_fit: int,
    target_event_ids: torch.Tensor,
    budget: Mapping[str, Any],
    cfg: RealCodePortConfigV73,
    eta: float = 0.25,
    base_lambda: float = 10.0,
    batch_size: int = 32,
    match_tol: float = 0.05,
) -> dict[str, Any]:
    """Arm 4 — Pure-GPU zero-backprop recipient-only matched self-calibration (ZERO donor inputs!,
    B05/B06/B11: matches Stage 2 response on COMMON full ``code_fit`` prompts & verifies deployed
    Frobenius norm + numerical rank after deployment rounding)."""
    usp73, _ = load_v73_transport_deps()
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must be in (0, 1), got {eta}")
    w_head, _ = get_lm_head_weights_v73(recipient_model)
    dev, dep_dt = w_head.device, w_head.dtype
    v_b, d_b = int(w_head.shape[0]), int(w_head.shape[1])
    layers = get_decoder_layers_v73(recipient_model)
    is_fake = torch._subclasses.fake_tensor.is_fake(w_head)

    ev_dev = target_event_ids.to(device=dev, dtype=torch.int64)
    k_ev = int(ev_dev.shape[0])
    sup_prompts, y_labels = _build_recipient_supervision_prompts(target_fit_prompts, n_skill_fit, ev_dev)

    layer_records: list[dict[str, Any]] = []
    # B05/B06: Zero budget or any failed budget SVD MUST fail closed (matched_ok=False)!
    all_matched = (not bool(budget.get("budget_is_zero", False))) and bool(budget.get("all_budget_svds_ok", True))
    for l_i, lb in sorted(budget["layers"].items()):
        if not lb["active"]:
            layer_records.append(
                {
                    "layer": int(l_i), "active": False, "target_rank": 0, "deployed_rank": 0,
                    "deployed_rank_dtype_tol": 0, "target_frob": 0.0, "deployed_frob": 0.0, "rel_err": 0.0, "ok": True,
                }
            )
            continue
        down_proj = get_ffn_down_proj_v73(layers[l_i])
        w_orig = down_proj.weight.detach().clone()

        cap_int = capture_endpoint_batched_v80(
            recipient_model, sup_prompts, ev_dev, [l_i],
            capture_ffn_inputs=True, vocab_chunk_size=cfg.vocab_chunk_size, batch_size=batch_size,
        )

        def _ablate_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            return torch.zeros_like(out)

        h_abl = down_proj.register_forward_hook(_ablate_hook)
        try:
            cap_abl = capture_endpoint_batched_v80(
                recipient_model, sup_prompts[:n_skill_fit], ev_dev, [],
                capture_ffn_inputs=False, vocab_chunk_size=cfg.vocab_chunk_size, batch_size=batch_size,
            )
        finally:
            h_abl.remove()

        y_shift, _ = _recipient_target_shift_f64(cap_int["event_logits"][:n_skill_fit], y_labels, eta)
        z_int = cap_int["event_logits"][:n_skill_fit].to(torch.float64)
        z_abl = cap_abl["event_logits"].to(torch.float64)
        delta_e = (z_int[:, :-1] - z_int[:, -1:]) - (z_abl[:, :-1] - z_abl[:, -1:])

        r_s = cap_int["ffn_outputs"][l_i][:n_skill_fit].to(torch.float64)
        h_s = cap_int["ffn_inputs"][l_i][:n_skill_fit].to(torch.float64)
        h_b = cap_int["ffn_inputs"][l_i][n_skill_fit:].to(torch.float64)
        n_s = int(r_s.shape[0])
        eye_ns = torch.eye(n_s, device=dev, dtype=torch.float64)

        s_mat = r_s @ r_s.transpose(0, 1)
        gamma_t = (1e-3 * s_mat.diagonal().mean().clamp_min(1e-6)).clamp_min(1e-4)
        alpha_m, ok_a = _spd_solve_jacobi_f64(
            s_mat + gamma_t * eye_ns, delta_e, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )

        v_rs, sig_rs, u_rs, ok_sv = _thin_svd_via_jacobi_f64(r_s, n_s, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol)
        r_dim = int(sig_rs.shape[0])
        b_core = (v_rs.transpose(0, 1) @ alpha_m) * sig_rs.unsqueeze(1)
        w_core = b_core @ b_core.transpose(0, 1)
        mu_t = (1e-3 * w_core.diagonal().mean().clamp_min(1e-6)).clamp_min(1e-4)
        w_spd = w_core + mu_t * torch.eye(r_dim, device=dev, dtype=torch.float64)
        pulled_core, ok_p = _spd_solve_jacobi_f64(
            w_spd, b_core @ y_shift.transpose(0, 1), sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )
        d_pull = pulled_core.transpose(0, 1) @ u_rs.transpose(0, 1)

        m_raw, ok_rg = _dual_protected_ridge_f64(
            h_s, h_b, d_pull, base_lambda=base_lambda, solve_reg=max(cfg.ffn_solve_reg, 1e-5),
            sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol,
        )
        tgt_frob = lb["frob_t"].to(device=dev, dtype=torch.float64)
        tgt_sig = lb.get("sigmas")
        m_proj, ok_proj = _project_rank_and_frob_f64(
            m_raw, int(lb["rank"]), tgt_frob, target_sigmas=tgt_sig, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )
        w_cand = (w_orig.to(torch.float64) + m_proj.transpose(0, 1)).to(dep_dt)
        lb_ok_t = lb.get("ok_t", torch.ones((), device=dev, dtype=torch.bool))
        w_ok = ok_a & ok_sv & ok_p & ok_rg & ok_proj & lb_ok_t & torch.isfinite(w_cand).all()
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
            rank_match = dep_rdt == int(lb["rank"])
            l_matched = bool(
                w_ok.item()
                and dep_ok_t.item()
                and dep_frob > 0.0
                and rel_err <= match_tol
                and rank_match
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
            recipient_model, sup_prompts, ev_dev, [],
            capture_ffn_inputs=False, vocab_chunk_size=cfg.vocab_chunk_size, batch_size=batch_size,
        )
        cap_common = capture_endpoint_batched_v80(
            recipient_model, target_fit_prompts[:n_skill_fit], ev_dev, [],
            capture_ffn_inputs=False, vocab_chunk_size=cfg.vocab_chunk_size, batch_size=batch_size,
        )
        x_s64 = cap_s2["final_hidden"][:n_skill_fit].to(torch.float64)
        x_b64 = cap_s2["final_hidden"][n_skill_fit:].to(torch.float64)
        x_common64 = cap_common["final_hidden"].to(torch.float64)
        y_s2, q_s2 = _recipient_target_shift_f64(cap_s2["event_logits"][:n_skill_fit], y_labels, eta)

        r_tgt = min(int(cfg.adapter_rank), int(budget["adapter_rank"]), int(x_s64.shape[0]), k_ev)
        _, sig_y, v_y_all, ok_vy = _thin_svd_via_jacobi_f64(y_s2, r_tgt, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol)
        v_r = v_y_all[:, :r_tgt]
        y_rank_ok = ok_vy & (sig_y[:r_tgt].amin() > 1e-10 * sig_y[:1].clamp_min(1e-300))

        n_s = int(x_s64.shape[0])
        eye_ns_ad = torch.eye(n_s, device=dev, dtype=torch.float64)
        xs_gram = x_s64 @ x_s64.transpose(0, 1) + float(cfg.adapter_ridge_rho) * eye_ns_ad
        u_dual, u_ok = _spd_solve_jacobi_f64(xs_gram, y_s2 @ v_r, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol)
        u_raw = x_s64.transpose(0, 1) @ u_dual
        h_s, h_b = x_s64 @ u_raw, x_b64 @ u_raw
        z_b64 = cap_s2["event_logits"][n_skill_fit:].to(torch.float64)
        q_b = F.softmax(z_b64 - z_b64.amax(dim=-1, keepdim=True), dim=-1)[:, :-1]
        p_q = q_s2[:, :-1]
        w_s = (p_q * (1.0 - p_q) + 1e-6) / float(max(1, n_s))
        w_b = (q_b * (1.0 - q_b) + 1e-6) / float(max(1, int(x_b64.shape[0])))
        eye_r = torch.eye(r_tgt, device=dev, dtype=torch.float64)
        k_blk = min(cfg.adapter_k_block_size, k_ev)
        c_blocks: list[torch.Tensor] = []
        c_ok = y_rank_ok & u_ok
        for k0 in range(0, k_ev, k_blk):
            k1 = min(k0 + k_blk, k_ev)
            gs = torch.einsum("ni,nk,nj->kij", h_s, w_s[:, k0:k1], h_s)
            gb = torch.einsum("ni,nk,nj->kij", h_b, w_b[:, k0:k1], h_b)
            rhs = torch.einsum("ni,nk->ki", h_s, w_s[:, k0:k1] * y_s2[:, k0:k1]).unsqueeze(-1)
            lhs = gs + float(base_lambda) * gb + max(cfg.adapter_solve_reg, 1e-6) * eye_r.unsqueeze(0)
            sol, s_ok = _pure_batched_spd_cholesky_solve_f64(lhs, rhs)
            c_ok = c_ok & s_ok
            c_blocks.append(sol.squeeze(-1).transpose(0, 1))
        c_sub = torch.cat(c_blocks, dim=1)

        z_common_cur = (x_common64 @ u_raw) @ c_sub
        v_q, ok_vq = _device_top_r_right_directions(
            z_common_cur, r_tgt, power_iters=cfg.power_iters, jacobi_sweeps=cfg.jacobi_sweeps, eig_tol=cfg.eig_tol
        )
        z_proj = (z_common_cur @ v_q) @ v_q.transpose(0, 1)
        z_norm = torch.sqrt(z_proj.square().sum().clamp_min(0.0))
        a_z_t = budget["adapter_frob_t"].to(device=dev, dtype=torch.float64)
        scale_c = torch.where(z_norm > 1e-15, a_z_t / z_norm.clamp_min(1e-300), torch.zeros_like(z_norm))
        c_matched = ((c_sub @ v_q) @ v_q.transpose(0, 1)) * scale_c

        u_full = torch.zeros((d_b, cfg.adapter_rank), device=dev, dtype=torch.float64)
        c_full = torch.zeros((cfg.adapter_rank, k_ev), device=dev, dtype=torch.float64)
        u_full[:, :r_tgt] = u_raw
        c_full[:r_tgt, :] = c_matched
        u_dep, c_dep = u_full.to(dep_dt), c_full.to(dep_dt)
        ad_ok = c_ok & ok_vq & (z_norm > 1e-15) & torch.isfinite(u_dep).all() & torch.isfinite(c_dep).all()
        adapter.u_proj.copy_(torch.where(ad_ok, u_dep, torch.zeros_like(u_dep)))
        adapter.c_head.copy_(torch.where(ad_ok, c_dep, torch.zeros_like(c_dep)))

        z_dep = adapter.delta_event_logits(cap_common["final_hidden"]).to(torch.float64)
        dep_z_frob_t, dep_zr7_t, dep_zrdt_t, dep_zok_t = _measure_matrix_rank_and_frob_f64(
            z_dep, dep_dt, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )
        ad_bud_ok_t = budget.get("adapter_ok_t", torch.ones((), device=dev, dtype=torch.bool))
        if not is_fake:
            dep_z_frob = float(dep_z_frob_t.item())
            a_z = float(budget["adapter_frob_norm"])
            rel_err = abs(dep_z_frob - a_z) / max(1e-12, a_z)
            dep_zr7, dep_zrdt = int(dep_zr7_t.item()), int(dep_zrdt_t.item())
            ad_matched = bool(
                ad_ok.item()
                and ad_bud_ok_t.item()
                and dep_zok_t.item()
                and dep_z_frob > 0.0
                and rel_err <= match_tol
                and dep_zrdt == int(budget["adapter_rank"])
            )
            all_matched = all_matched and ad_matched
            adapter_record = {
                "active": True, "target_rank": int(budget["adapter_rank"]),
                "deployed_rank": dep_zr7, "deployed_rank_dtype_tol": dep_zrdt,
                "target_frob": a_z, "deployed_frob": dep_z_frob, "rel_err": rel_err, "ok": ad_matched,
            }

    art_sha = "" if is_fake else hash_arm_state_v80(recipient_model, sorted(budget["layers"].keys()), adapter)
    return {
        "arm_id": "arm4_recipient_only_matched",
        "adapter": adapter,
        "eta": float(eta),
        "layer_budgets": layer_records,
        "adapter_budget": adapter_record,
        "matched_ok": all_matched,
        "artifact_sha256": art_sha,
    }
