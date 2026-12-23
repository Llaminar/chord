# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Population builders (locked post-</think> P_answer + Student FCD) and all-pivot causal suite (`B12`/`B15`/`B16`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.reasoning_anatomy.causal_patching import (
    run_single_layer_causal_sweep_v80,
    run_surgical_causal_patches_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.subspace_geometry import (
    analyze_gdn_and_attn_at_pivots_v80,
    decompose_logit_flip_attribution_v80,
)
from chord_v80.reasoning_anatomy.types import ReasoningObservatoryConfigV80


def _find_answer_start_index(pieces_t: Sequence[str], n_gen: int) -> int:
    """Lock everything strictly after ``</think>`` into ``P_answer``; only fall back to ``####`` if unclosed (`B12`)."""
    think_close: int | None = None
    hash_idx: int | None = None
    for i_p, piece in enumerate(pieces_t):
        low = str(piece).lower()
        if "</think>" in low:
            think_close = i_p + 1
        elif "####" in low and hash_idx is None:
            hash_idx = i_p + 1
    if think_close is not None:
        return think_close
    if hash_idx is not None:
        return hash_idx
    return n_gen


def build_population_sequences_v80(
    trace_bundle: Sequence[Mapping[str, Any]],
    fcd_pivots: Sequence[Mapping[str, Any]],
    wt2_windows: Sequence[Sequence[int]],
    device: torch.device,
    *,
    pivot_neighborhood: int = 2,
) -> dict[str, list[tuple[Tensor, Tensor]]]:
    """Build disjoint Teacher `{P_arith, P_think_prose, P_answer}`, Student `P_fcd +/- nbhd`, `P_wt2` (`B12`/`B17`)."""
    piv_by_id = {str(p["problem_id"]): int(p["t_star_fcd"]) for p in fcd_pivots if p.get("t_star_fcd") is not None}
    pops: dict[str, list[tuple[Tensor, Tensor]]] = {
        "P_fcd": [],
        "P_arith": [],
        "P_think_prose": [],
        "P_answer": [],
        "P_wt2": [],
    }
    nbhd = max(0, int(pivot_neighborhood))

    for tr in trace_bundle:
        p_ids = [int(x) for x in tr["prompt_ids"]]
        p_len = len(p_ids)
        pid = str(tr["problem_id"])

        sg = [int(x) for x in tr["student_gen_ids"]]
        if pid in piv_by_id and sg:
            full_s = p_ids + sg
            t_s = len(full_s)
            flags_fcd = [False] * t_s
            t_star = piv_by_id[pid]
            has_fcd = False
            for off in range(-nbhd, nbhd + 1):
                g_i = t_star + off
                pos = p_len + g_i - 1
                if 0 <= g_i < len(sg) and 0 <= pos < t_s:
                    flags_fcd[pos] = True
                    has_fcd = True
            if has_fcd:
                seq_s = torch.tensor([full_s], dtype=torch.int64).to(device=device)
                m_fcd = torch.tensor([flags_fcd], dtype=torch.bool).to(device=device)
                pops["P_fcd"].append((seq_s, m_fcd))

        tg = [int(x) for x in tr["teacher_gen_ids"]]
        roles_t = tr["roles_t"]
        pieces_t = tr["teacher_pieces"]
        if not tg:
            continue
        full_t = p_ids + tg
        t_tot = len(full_t)
        ans_start = _find_answer_start_index(pieces_t, len(tg))
        arith_i: list[int] = []
        prose_i: list[int] = []
        ans_i: list[int] = []
        for i_r, r_nm in enumerate(roles_t):
            if r_nm in ("think_delimiter_format", "repeat_loop_token"):
                continue
            if i_r >= ans_start:
                ans_i.append(i_r)
            elif r_nm in ("digit_number", "math_op_sign"):
                arith_i.append(i_r)
            else:
                prose_i.append(i_r)

        if arith_i or prose_i or ans_i:
            seq_t = torch.tensor([full_t], dtype=torch.int64).to(device=device)

            def _mask_for(idxs: Sequence[int], _tot: int = t_tot, _pl: int = p_len) -> Tensor:
                fl = [False] * _tot
                for g_i in idxs:
                    pos = _pl + int(g_i) - 1
                    if 0 <= pos < _tot:
                        fl[pos] = True
                return torch.tensor([fl], dtype=torch.bool).to(device=device)

            if arith_i:
                pops["P_arith"].append((seq_t, _mask_for(arith_i)))
            if prose_i:
                pops["P_think_prose"].append((seq_t, _mask_for(prose_i)))
            if ans_i:
                pops["P_answer"].append((seq_t, _mask_for(ans_i)))

    for win in wt2_windows:
        if len(win) >= 2:
            seq_w = torch.tensor([[int(x) for x in win]], dtype=torch.int64).to(device=device)
            pops["P_wt2"].append((seq_w, torch.ones_like(seq_w, dtype=torch.bool)))
    return pops


def build_operand_mask_v80(
    prompt_pieces: Sequence[str],
    prefix_roles: Sequence[str],
    device: torch.device,
) -> Tensor:
    """Operand mask covering digits/math ops in BOTH prompt AND generated thinking prefix (``B13``)."""
    flags: list[bool] = []
    for piece in prompt_pieces:
        s = str(piece).strip()
        flags.append(bool(s and (any(ch.isdigit() for ch in s) or s in {"+", "-", "*", "/", "=", "%"})))
    for r_nm in prefix_roles:
        flags.append(r_nm in ("digit_number", "math_op_sign"))
    return torch.tensor([flags], dtype=torch.bool).to(device=device)


def _mean_state_diagnostics(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Elementwise mean of per-layer GDN (scalars + singular decay vectors) and Full-Attn diagnostics across pivots."""
    if not items:
        return {"gdn_layers": {}, "attn_layers": {}}
    n = len(items)
    gdn_mean: dict[str, dict[str, Any]] = {}
    for l_k in items[0]["gdn_layers"]:
        recs = [it["gdn_layers"][l_k] for it in items]
        t_dec = recs[0]["teacher_leading_singular_decay"]
        s_dec = recs[0]["student_leading_singular_decay"]
        gdn_mean[l_k] = {
            "relative_state_drift": float(sum(r["relative_state_drift"] for r in recs) / n),
            "teacher_state_eff_rank": float(sum(r["teacher_state_eff_rank"] for r in recs) / n),
            "student_state_eff_rank": float(sum(r["student_state_eff_rank"] for r in recs) / n),
            "teacher_state_top1_frac": float(sum(r["teacher_state_top1_frac"] for r in recs) / n),
            "student_state_top1_frac": float(sum(r["student_state_top1_frac"] for r in recs) / n),
            "teacher_leading_singular_decay": [
                float(sum(r["teacher_leading_singular_decay"][i] for r in recs) / n) for i in range(len(t_dec))
            ],
            "student_leading_singular_decay": [
                float(sum(r["student_leading_singular_decay"][i] for r in recs) / n) for i in range(len(s_dec))
            ],
        }
    attn_mean: dict[str, dict[str, float]] = {}
    for l_k in items[0]["attn_layers"]:
        recs_a = [it["attn_layers"][l_k] for it in items]
        attn_mean[l_k] = {
            k: float(sum(r[k] for r in recs_a) / n)
            for k in ("teacher_operand_mass", "student_operand_mass", "operand_mass_shift", "mean_attn_tv_distance")
        }
    return {"gdn_layers": gdn_mean, "attn_layers": attn_mean}


def run_multi_pivot_causal_suite_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    t_dec: StatefulHybridDecoderV80,
    s_dec: StatefulHybridDecoderV80,
    trace_bundle: Sequence[Mapping[str, Any]],
    fcd_pivots: Sequence[Mapping[str, Any]],
    cfg: ReasoningObservatoryConfigV80,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Aggregate GDN/Attn drift, FFN pivot drifts, affine v_flip, surgical patches & B=L sweep across ALL pivots."""
    valid_pivots = [p for p in fcd_pivots if p.get("t_star_fcd") is not None]
    n_avail = len(valid_pivots)
    cap = cfg.max_surgical_pivots
    if n_avail == 0:
        return {
            "n_pivots": 0,
            "n_pivots_available": 0,
            "max_surgical_pivots_cap": cap,
            "status": "no_fcd_pivots",
            "gdn_and_full_attn_at_pivots": {},
            "logit_flip_attribution": {},
            "surgical_patches": {
                "n_pivots": 0,
                "status": "no_fcd_pivots",
                "patches": {},
                "unavailable_interventions": [],
            },
            "single_layer_causal_sweep": {"n_pivots": 0, "status": "no_fcd_pivots", "margin_recovery_by_layer": []},
            "_pivot_ffn_hidden_drifts": {},
        }

    by_id = {str(tr["problem_id"]): tr for tr in trace_bundle}
    selected = list(valid_pivots) if cap is None else list(valid_pivots)[: max(1, int(cap))]
    v_bb, v_vc, v_cr, v_res = [], [], [], []
    patch_acc: dict[str, list[dict[str, float]]] = {}
    sweep_recs: list[list[float]] = []
    sweep_revs: list[list[float]] = []
    aligned_list: list[dict[str, Any]] = []
    own_list: list[dict[str, Any]] = []
    per_pivot_state: list[dict[str, Any]] = []
    ffn_drift_acc: dict[int, list[Tensor]] = {}
    compat_meta: dict[str, Any] = {}
    n_used = 0
    n_earliest_cert = 0
    n_bracket_ver = 0

    for piv in selected:
        tr = by_id.get(str(piv["problem_id"]))
        if tr is None or not tr["student_gen_ids"]:
            continue
        p_ids = [int(x) for x in tr["prompt_ids"]]
        sg = [int(x) for x in tr["student_gen_ids"]]
        tg = [int(x) for x in tr["teacher_gen_ids"]]
        t_star = min(int(piv["t_star_fcd"]), len(sg) - 1)
        s_before = p_ids + sg[:t_star]
        t_before = p_ids + tg[: min(t_star, len(tg))]
        if len(s_before) < 1 or len(t_before) < 1:
            continue
        pref_s = torch.tensor([s_before[:-1]], dtype=torch.int64).to(device=device)
        piv_s = torch.tensor([s_before[-1]], dtype=torch.int64).to(device=device)
        pref_t = torch.tensor([t_before[:-1]], dtype=torch.int64).to(device=device)
        piv_t = torch.tensor([t_before[-1]], dtype=torch.int64).to(device=device)

        sc = tr.get("score_s")
        pos_idx = len(p_ids) - 1 + t_star
        if sc is not None and pos_idx < int(sc["teacher_top1_id"].shape[1]):
            t1 = sc["teacher_top1_id"][0, pos_idx : pos_idx + 1].to(device=device, dtype=torch.int64)
            t2 = sc["teacher_runnerup_id"][0, pos_idx : pos_idx + 1].to(device=device, dtype=torch.int64)
        else:
            t1_i = int(piv["teacher_token_at_t_star"])
            t1 = torch.tensor([t1_i], dtype=torch.int64).to(device=device)
            t2 = torch.tensor([0 if t1_i != 0 else 1], dtype=torch.int64).to(device=device)

        t_len_t = min(t_star, len(tg))
        op_mask = build_operand_mask_v80(tr["prompt_pieces"], tr["roles_s"][:t_star], device)
        roles_t_src = tr["roles_t"] if "roles_t" in tr else tr["roles_s"]
        op_mask_t = build_operand_mask_v80(tr["prompt_pieces"], roles_t_src[:t_len_t], device)
        ga_aligned = analyze_gdn_and_attn_at_pivots_v80(
            t_dec, s_dec, pref_s, piv_s, operand_mask=op_mask, device=device, dtype=dtype
        )
        ga_own = analyze_gdn_and_attn_at_pivots_v80(
            t_dec,
            s_dec,
            pref_s,
            piv_s,
            teacher_prefix_ids=pref_t,
            teacher_pivot_token_id=piv_t,
            operand_mask=op_mask,
            teacher_operand_mask=op_mask_t,
            device=device,
            dtype=dtype,
        )
        for li, dh_t in ga_aligned["ffn_hidden_drifts"].items():
            ffn_drift_acc.setdefault(li, []).append(dh_t)
        al_entry = {"gdn_layers": ga_aligned["gdn_layers"], "attn_layers": ga_aligned["attn_layers"]}
        ow_entry = {"gdn_layers": ga_own["gdn_layers"], "attn_layers": ga_own["attn_layers"]}
        aligned_list.append(al_entry)
        own_list.append(ow_entry)
        per_pivot_state.append(
            {
                "problem_id": str(piv["problem_id"]),
                "t_star_fcd": t_star,
                "bracket_verified": bool(piv.get("bracket_verified", True)),
                "earliest_certified": bool(piv.get("earliest_certified", False)),
                "aligned_prefix": al_entry,
                "own_prefix_trajectory_drift": ow_entry,
            }
        )
        n_bracket_ver += int(bool(piv.get("bracket_verified", True)))
        n_earliest_cert += int(bool(piv.get("earliest_certified", False)))

        attr = decompose_logit_flip_attribution_v80(
            t_dec.lm_head, s_dec.lm_head, ga_aligned["h_teacher_post"], ga_aligned["h_student_post"], t1, t2
        )
        v_bb.append(float(attr["mean_backbone_share"].detach().to("cpu").item()))
        v_vc.append(float(attr["mean_vocab_share"].detach().to("cpu").item()))
        v_cr.append(float(attr["mean_cross_share"].detach().to("cpu").item()))
        v_res.append(float(attr["max_identity_residual"].detach().to("cpu").item()))

        surg = run_surgical_causal_patches_v80(
            teacher_model,
            student_model,
            pref_s,
            piv_s,
            t1,
            t2,
            max_seq_len=cfg.max_seq_len,
            vocab_chunk_size=cfg.vocab_chunk_size,
            device=device,
            dtype=dtype,
        )
        if not compat_meta:
            compat_meta = {
                "cache_compatible": bool(surg["cache_compatible"]),
                "gdn_cache_compatible": bool(surg["gdn_cache_compatible"]),
                "attn_kv_cache_compatible": bool(surg["attn_kv_cache_compatible"]),
                "state_transfer_scope": str(surg["state_transfer_scope"]),
                "unavailable_interventions": list(surg["unavailable_interventions"]),
            }
        for p_nm, p_val in surg["patches"].items():
            patch_acc.setdefault(p_nm, []).append(p_val)
        swp = run_single_layer_causal_sweep_v80(
            teacher_model,
            student_model,
            pref_s,
            piv_s,
            t1,
            t2,
            max_seq_len=cfg.max_seq_len,
            vocab_chunk_size=cfg.vocab_chunk_size,
            device=device,
            dtype=dtype,
        )
        sweep_recs.append(swp["margin_recovery_by_layer"])
        sweep_revs.append([1.0 if r else 0.0 for r in swp["flip_reversed_by_layer"]])
        n_used += 1

    if n_used == 0:
        return {
            "n_pivots": 0,
            "n_pivots_available": n_avail,
            "max_surgical_pivots_cap": cap,
            "status": "no_valid_fcd_pivots",
            "gdn_and_full_attn_at_pivots": {},
            "logit_flip_attribution": {},
            "surgical_patches": {"n_pivots": 0, "patches": {}, "unavailable_interventions": []},
            "single_layer_causal_sweep": {"n_pivots": 0, "margin_recovery_by_layer": []},
            "_pivot_ffn_hidden_drifts": {},
        }

    mean_patches = {
        nm: {
            "patch": nm,
            "margin_recovery_fraction": float(sum(x["margin_recovery_fraction"] for x in lst) / len(lst)),
            "flip_reversal_rate": float(sum(x["flip_reversal_rate"] for x in lst) / len(lst)),
            "mean_patched_margin": float(sum(x["mean_patched_margin"] for x in lst) / len(lst)),
        }
        for nm, lst in patch_acc.items()
    }
    n_l = len(sweep_recs[0])
    mean_l_rec = [float(sum(r[i] for r in sweep_recs) / n_used) for i in range(n_l)]
    mean_l_rev = [float(sum(r[i] for r in sweep_revs) / n_used) for i in range(n_l)]
    mean_aligned = _mean_state_diagnostics(aligned_list)
    mean_own = _mean_state_diagnostics(own_list)
    stacked_drifts = {li: torch.cat(vs, dim=0) for li, vs in ffn_drift_acc.items()}
    return {
        "n_pivots": n_used,
        "n_pivots_available": n_avail,
        "n_pivots_bracket_verified": n_bracket_ver,
        "n_pivots_earliest_certified": n_earliest_cert,
        "max_surgical_pivots_cap": cap,
        "status": "ok",
        "gdn_and_full_attn_at_pivots": {
            "n_pivots": n_used,
            "n_pivots_bracket_verified": n_bracket_ver,
            "n_pivots_earliest_certified": n_earliest_cert,
            "aligned_prefix": mean_aligned,
            "own_prefix_trajectory_drift": mean_own,
            "per_pivot": per_pivot_state,
        },
        "logit_flip_attribution": {
            "n_pivots": n_used,
            "mean_backbone_share": float(sum(v_bb) / n_used),
            "mean_vocab_share": float(sum(v_vc) / n_used),
            "mean_cross_share": float(sum(v_cr) / n_used),
            "max_identity_residual": float(max(v_res)),
        },
        "surgical_patches": {
            "n_pivots": n_used,
            "n_pivots_available": n_avail,
            "n_pivots_bracket_verified": n_bracket_ver,
            "n_pivots_earliest_certified": n_earliest_cert,
            "max_surgical_pivots_cap": cap,
            **compat_meta,
            "patches": mean_patches,
        },
        "single_layer_causal_sweep": {
            "n_pivots": n_used,
            "n_layers": n_l,
            "margin_recovery_by_layer": mean_l_rec,
            "flip_reversal_rate_by_layer": mean_l_rev,
            "most_sensitive_layer": int(max(range(n_l), key=lambda i: mean_l_rec[i])),
        },
        "_pivot_ffn_hidden_drifts": stacked_drifts,
    }
