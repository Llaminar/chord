# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 2 pivot diagnostics: physically pruned FFN ambient R^d projections & GDN/Attn pivot drift (`B13`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import extract_hybrid_layers_v80


def _subspace_energy_proj_gpu(u_pop: Tensor, rank_p: int | Tensor, g_norm: Tensor) -> Tensor:
    """Pure-GPU normalized energy ``tr(U_p^T G_norm U_p) / r_p`` supporting both int and GPU-tensor ranks."""
    c_p = int(u_pop.shape[1])
    if c_p == 0:
        return torch.zeros((), device=g_norm.device, dtype=torch.float64)
    u_d = u_pop.to(device=g_norm.device, dtype=torch.float64)
    if isinstance(rank_p, Tensor):
        r_t = rank_p.to(device=g_norm.device, dtype=torch.int64).clamp(0, c_p)
        m_f = (torch.arange(c_p, device=g_norm.device, dtype=torch.int64) < r_t).to(dtype=torch.float64)
        u_m = u_d * m_f.unsqueeze(0)
        tr = (u_m * (g_norm @ u_m)).sum()
        return torch.where(r_t > 0, tr / r_t.to(dtype=torch.float64).clamp_min(1.0), torch.zeros_like(tr))
    r_i = min(c_p, max(0, int(rank_p)))
    if r_i == 0:
        return torch.zeros((), device=g_norm.device, dtype=torch.float64)
    u_m = u_d[:, :r_i]
    return (u_m * (g_norm @ u_m)).sum() / float(r_i)


@torch.no_grad()
def compute_pruned_ffn_subspace_energy_gpu_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    bases_by_pop_site: Mapping[tuple[str, str], tuple[Tensor, int | Tensor]],
    *,
    populations: Sequence[str],
    pivot_hidden_drifts: Mapping[int, Tensor] | None = None,
) -> dict[str, dict[str, Any]]:
    """Pure-GPU ambient ``R^d`` pruned & kept FFN subspace projections (handles all 22 narrowed Iter-5 FFNs, `B13`)."""
    t_lays = extract_hybrid_layers_v80(teacher_model)
    s_lays = extract_hybrid_layers_v80(student_model)
    out: dict[str, dict[str, Any]] = {}
    for tl, sl in zip(t_lays, s_lays, strict=True):
        wt_d = getattr(getattr(tl.mlp, "down_proj", None), "weight", None)
        ws_d = getattr(getattr(sl.mlp, "down_proj", None), "weight", None)
        if wt_d is None or ws_d is None or int(wt_d.shape[0]) != int(ws_d.shape[0]):
            continue
        wt64 = wt_d.detach().to(dtype=torch.float64)
        ws64 = ws_d.detach().to(device=wt64.device, dtype=torch.float64)
        d_amb = int(wt64.shape[0])
        g_kept = ws64 @ ws64.transpose(0, 1)
        tr_k = g_kept.diagonal().sum()
        has_k = tr_k > 1e-24
        g_k_norm = torch.where(has_k, g_kept / tr_k.clamp_min(1e-300), torch.zeros_like(g_kept))
        ev_k, u_k_e, _, _, _ = jacobi_eigh_f64(0.5 * (g_kept + g_kept.transpose(0, 1)))
        wk = (ev_k > (1e-12 * ev_k[0].clamp_min(0.0))).to(dtype=torch.float64) * has_k.to(dtype=torch.float64)

        physically_pruned = int(wt64.shape[1]) != int(ws64.shape[1])
        if not physically_pruned:
            delta_w = wt64 - ws64
            g_pruned = delta_w @ delta_w.transpose(0, 1)
        else:
            # Exact orthogonal complement of kept column space Q_S: immune to OBS column rescaling (`B13`)!
            p_kept = (u_k_e * wk.unsqueeze(0)) @ u_k_e.transpose(0, 1)
            p_orth = torch.eye(d_amb, device=wt64.device, dtype=torch.float64) - p_kept
            g_t = wt64 @ wt64.transpose(0, 1)
            g_pruned = p_orth @ g_t @ p_orth

        tr_p = g_pruned.diagonal().sum()
        has_p = tr_p > 1e-24
        g_p_norm = torch.where(has_p, g_pruned / tr_p.clamp_min(1e-300), torch.zeros_like(g_pruned))

        site_key = f"ffn_out_{tl.layer_idx}"
        pruned_pop: dict[str, Tensor] = {}
        kept_pop: dict[str, Tensor] = {}
        for pop in populations:
            entry = bases_by_pop_site.get((pop, site_key)) or bases_by_pop_site.get((pop, "h_post"))
            if entry is None:
                continue
            u_p, r_p = entry
            pruned_pop[pop] = _subspace_energy_proj_gpu(u_p, r_p, g_p_norm)
            kept_pop[pop] = _subspace_energy_proj_gpu(u_p, r_p, g_k_norm)

        drift_proj: dict[str, Tensor] = {}
        if pivot_hidden_drifts is not None and tl.layer_idx in pivot_hidden_drifts:
            dh = pivot_hidden_drifts[tl.layer_idx].to(device=wt64.device, dtype=torch.float64).reshape(-1, d_amb)
            dh_sq = dh.square().sum(dim=-1).clamp_min(1e-300)
            ev_p, u_p_e, _, _, _ = jacobi_eigh_f64(0.5 * (g_pruned + g_pruned.transpose(0, 1)))
            wp = (ev_p > (1e-12 * ev_p[0].clamp_min(0.0))).to(dtype=torch.float64) * has_p.to(dtype=torch.float64)
            drift_proj["pivot_drift_pruned_subspace_frac"] = (((dh @ u_p_e).square() * wp).sum(dim=-1) / dh_sq).mean()
            drift_proj["pivot_drift_kept_subspace_frac"] = (((dh @ u_k_e).square() * wk).sum(dim=-1) / dh_sq).mean()
            drift_proj["pivot_drift_pruned_energy_align"] = ((dh * (dh @ g_p_norm)).sum(dim=-1) / dh_sq).mean()
            drift_proj["pivot_drift_kept_energy_align"] = ((dh * (dh @ g_k_norm)).sum(dim=-1) / dh_sq).mean()

        if pruned_pop or drift_proj:
            out[str(tl.layer_idx)] = {
                "has_pruned_delta": has_p,
                "physically_pruned": physically_pruned,
                "teacher_intermediate_size": int(wt64.shape[1]),
                "student_intermediate_size": int(ws64.shape[1]),
                "pruned_energy_by_pop": pruned_pop,
                "kept_energy_by_pop": kept_pop,
                "pivot_drift_projection": drift_proj,
            }
    return out


def serialize_pruned_ffn_energy_v80(raw: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Serialize pure-GPU pruned/kept FFN energy tensors into strict JSON floats."""
    out: dict[str, Any] = {}
    for l_key, rec in raw.items():
        has_p = bool(rec["has_pruned_delta"].detach().to("cpu").item())
        if not has_p and not rec["physically_pruned"]:
            continue
        p_map = {k: float(v.detach().to("cpu").item()) for k, v in rec["pruned_energy_by_pop"].items()}
        k_map = {k: float(v.detach().to("cpu").item()) for k, v in rec["kept_energy_by_pop"].items()}
        d_map = {k: float(v.detach().to("cpu").item()) for k, v in rec["pivot_drift_projection"].items()}
        if p_map or d_map:
            out[l_key] = {
                "teacher_intermediate_size": int(rec["teacher_intermediate_size"]),
                "student_intermediate_size": int(rec["student_intermediate_size"]),
                "physically_pruned": bool(rec["physically_pruned"]),
                "pruned_subspace_energy": p_map,
                "kept_subspace_energy": k_map,
                "pivot_hidden_drift_projection": d_map,
            }
    return out


@torch.no_grad()
def compute_pruned_ffn_subspace_energy_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    bases_by_pop_site: Mapping[tuple[str, str], tuple[Tensor, int | Tensor]],
    *,
    populations: Sequence[str],
    pivot_hidden_drifts: Mapping[int, Tensor] | None = None,
) -> dict[str, Any]:
    """Host-JSON wrapper around ``compute_pruned_ffn_subspace_energy_gpu_v80``."""
    raw = compute_pruned_ffn_subspace_energy_gpu_v80(
        teacher_model,
        student_model,
        bases_by_pop_site,
        populations=populations,
        pivot_hidden_drifts=pivot_hidden_drifts,
    )
    return serialize_pruned_ffn_energy_v80(raw)


@torch.no_grad()
def analyze_gdn_and_attn_at_pivots_gpu_v80(
    teacher_decoder: StatefulHybridDecoderV80,
    student_decoder: StatefulHybridDecoderV80,
    prefix_ids: Tensor,
    pivot_token_id: Tensor,
    *,
    teacher_prefix_ids: Tensor | None = None,
    teacher_pivot_token_id: Tensor | None = None,
    operand_mask: Tensor | None = None,
    teacher_operand_mask: Tensor | None = None,
    device: torch.device,
    dtype: torch.dtype,
    rank_metrics_fn: Any = None,
) -> dict[str, Any]:
    """Pure-GPU GDN state drift/spectrum/singular-decay & Full-Attn operand mass at pivots (ZERO ``.item()``!)."""
    if rank_metrics_fn is None:
        from chord_v80.reasoning_anatomy.subspace_geometry import compute_gram_rank_metrics_f64

        rank_metrics_fn = compute_gram_rank_metrics_f64

    s_pref = prefix_ids.to(device=device, dtype=torch.int64)
    t_pref = s_pref if teacher_prefix_ids is None else teacher_prefix_ids.to(device=device, dtype=torch.int64)
    bsz = int(s_pref.shape[0])
    s_piv = pivot_token_id.to(device=device, dtype=torch.int64).reshape(bsz)
    t_piv = (
        s_piv
        if teacher_pivot_token_id is None
        else teacher_pivot_token_id.to(device=device, dtype=torch.int64).reshape(bsz)
    )

    t_cache = teacher_decoder.allocate_cache(bsz, device=device, dtype=dtype)
    s_cache = student_decoder.allocate_cache(bsz, device=device, dtype=dtype)
    if int(t_pref.shape[1]) > 0:
        teacher_decoder.prefill(t_pref, t_cache)
    if int(s_pref.shape[1]) > 0:
        student_decoder.prefill(s_pref, s_cache)

    t_attn_w: dict[int, Tensor] = {}
    s_attn_w: dict[int, Tensor] = {}
    t_ffn_h: dict[int, Tensor] = {}
    s_ffn_h: dict[int, Tensor] = {}

    def _cap_t(l_i: int, name: str, ten: Tensor) -> None:
        if l_i >= 0 and name == "ffn_out":
            t_ffn_h[l_i] = ten.detach()

    def _cap_s(l_i: int, name: str, ten: Tensor) -> None:
        if l_i >= 0 and name == "ffn_out":
            s_ffn_h[l_i] = ten.detach()

    h_t = teacher_decoder.step_hidden(t_piv, t_cache, layer_hook=_cap_t, return_attn_weights=t_attn_w)
    h_s = student_decoder.step_hidden(s_piv, s_cache, layer_hook=_cap_s, return_attn_weights=s_attn_w)
    ffn_drifts = {li: (s_ffn_h[li].to(dtype=torch.float64) - t_ffn_h[li].to(dtype=torch.float64)) for li in t_ffn_h}

    gdn_report: dict[str, dict[str, Tensor]] = {}
    for l_idx, s_t in t_cache.gdn_states.items():
        s_s = s_cache.gdn_states[l_idx]
        st64, ss64 = s_t.to(dtype=torch.float64), s_s.to(dtype=torch.float64)
        rel_drift = torch.sqrt((ss64 - st64).square().sum().clamp_min(0.0)) / torch.sqrt(
            st64.square().sum().clamp_min(1e-300)
        )
        g_t = torch.einsum("bhvk,bhwk->vw", st64, st64) / float(max(1, int(st64.shape[0] * st64.shape[1])))
        g_s = torch.einsum("bhvk,bhwk->vw", ss64, ss64) / float(max(1, int(ss64.shape[0] * ss64.shape[1])))
        rt, rs = rank_metrics_fn(g_t), rank_metrics_fn(g_s)
        gdn_report[str(l_idx)] = {
            "relative_state_drift": rel_drift,
            "teacher_state_eff_rank": rt["spectral_entropy_rank"],
            "student_state_eff_rank": rs["spectral_entropy_rank"],
            "teacher_state_top1_frac": rt["top1_energy_frac"],
            "student_state_top1_frac": rs["top1_energy_frac"],
            "teacher_leading_singular_decay": rt["leading_singular_decay"],
            "student_leading_singular_decay": rs["leading_singular_decay"],
        }

    attn_report: dict[str, dict[str, Tensor]] = {}
    t_max, s_max = int(teacher_decoder.max_seq_len), int(student_decoder.max_seq_len)

    def _pad_op(mask: Tensor | None, cap: int) -> Tensor:
        if mask is None:
            return torch.zeros((bsz, cap), device=device, dtype=torch.float64)
        return torch.nn.functional.pad(
            mask.to(device=device, dtype=torch.float64), (0, max(0, cap - int(mask.shape[1])))
        )[:, :cap]

    op_m_s = _pad_op(operand_mask, s_max)
    op_m_t = _pad_op(operand_mask if teacher_operand_mask is None else teacher_operand_mask, t_max)
    for l_idx, wt in t_attn_w.items():
        ws = s_attn_w[l_idx]
        wt64, ws64 = wt.to(dtype=torch.float64), ws.to(dtype=torch.float64)
        op_t = (wt64 * op_m_t.unsqueeze(1)).sum(dim=-1).mean()
        op_s = (ws64 * op_m_s.unsqueeze(1)).sum(dim=-1).mean()
        c_max = max(int(wt64.shape[-1]), int(ws64.shape[-1]))
        wt_c = torch.nn.functional.pad(wt64, (0, c_max - int(wt64.shape[-1])))
        ws_c = torch.nn.functional.pad(ws64, (0, c_max - int(ws64.shape[-1])))
        if wt_c.shape == ws_c.shape:
            tv = (0.5 * (wt_c - ws_c).abs().sum(dim=-1)).mean()
        else:
            tv = (0.5 * (wt_c.mean(dim=1) - ws_c.mean(dim=1)).abs().sum(dim=-1)).mean()
        attn_report[str(l_idx)] = {
            "teacher_operand_mass": op_t,
            "student_operand_mass": op_s,
            "operand_mass_shift": op_s - op_t,
            "mean_attn_tv_distance": tv,
        }
    return {
        "gdn_layers": gdn_report,
        "attn_layers": attn_report,
        "h_teacher_post": h_t,
        "h_student_post": h_s,
        "ffn_hidden_drifts": ffn_drifts,
    }


@torch.no_grad()
def analyze_gdn_and_attn_at_pivots_v80(
    teacher_decoder: StatefulHybridDecoderV80,
    student_decoder: StatefulHybridDecoderV80,
    prefix_ids: Tensor,
    pivot_token_id: Tensor,
    *,
    teacher_prefix_ids: Tensor | None = None,
    teacher_pivot_token_id: Tensor | None = None,
    operand_mask: Tensor | None = None,
    teacher_operand_mask: Tensor | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Host-JSON wrapper around ``analyze_gdn_and_attn_at_pivots_gpu_v80`` (retains GDN singular decay vectors)."""
    raw = analyze_gdn_and_attn_at_pivots_gpu_v80(
        teacher_decoder,
        student_decoder,
        prefix_ids,
        pivot_token_id,
        teacher_prefix_ids=teacher_prefix_ids,
        teacher_pivot_token_id=teacher_pivot_token_id,
        operand_mask=operand_mask,
        teacher_operand_mask=teacher_operand_mask,
        device=device,
        dtype=dtype,
    )
    gdn_out: dict[str, dict[str, Any]] = {}
    for l_k, rec in raw["gdn_layers"].items():
        gdn_out[l_k] = {
            "relative_state_drift": float(rec["relative_state_drift"].detach().to("cpu").item()),
            "teacher_state_eff_rank": float(rec["teacher_state_eff_rank"].detach().to("cpu").item()),
            "student_state_eff_rank": float(rec["student_state_eff_rank"].detach().to("cpu").item()),
            "teacher_state_top1_frac": float(rec["teacher_state_top1_frac"].detach().to("cpu").item()),
            "student_state_top1_frac": float(rec["student_state_top1_frac"].detach().to("cpu").item()),
            "teacher_leading_singular_decay": [
                float(x) for x in rec["teacher_leading_singular_decay"].detach().to("cpu").tolist()
            ],
            "student_leading_singular_decay": [
                float(x) for x in rec["student_leading_singular_decay"].detach().to("cpu").tolist()
            ],
        }
    attn_out: dict[str, dict[str, float]] = {
        l_k: {k: float(v.detach().to("cpu").item()) for k, v in rec.items()}
        for l_k, rec in raw["attn_layers"].items()
    }
    return {
        "gdn_layers": gdn_out,
        "attn_layers": attn_out,
        "h_teacher_post": raw["h_teacher_post"],
        "h_student_post": raw["h_student_post"],
        "ffn_hidden_drifts": raw["ffn_hidden_drifts"],
    }
