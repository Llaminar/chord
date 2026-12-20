# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streamed two-pass lossless 60-cell Bregman KL, Knuth EFT excess NLL, and partition KL chain evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from chord_v80.minimax_vocab.config import (
    _INT_DTYPES,
    CANONICAL_SCRIPTS_V80,
    NUM_FREQ_DECILES_V80,
    NUM_JOINT_GROUPS_V80,
    MinimaxVocabConfigV80,
    _check_int,
    _effective_vocab_chunk,
)
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80
from chord_v80.minimax_vocab.triton_bregman import (
    _HAS_TRITON,
    triton_bregman_pass1_tile_f64,
    triton_bregman_pass2_tile_f64,
)
from chord_v80.minimax_vocab.vocab_module import (
    StratifiedMultiSubspaceVocabV80,
    _iter_dense_or_stratified_tiles,
)
from chord_v80.numerics.knuth_bregman import two_diff_f64, two_sum_f64
from chord_v80.numerics.triton_eigh import can_use_cuda_triton


@torch.no_grad()
def evaluate_streamed_bregman_decomposition_v80(
    teacher_weight: torch.Tensor,
    student_head: StratifiedMultiSubspaceVocabV80 | torch.Tensor,
    teacher_hidden_batches: Sequence[torch.Tensor],
    student_hidden_batches: Sequence[torch.Tensor],
    target_id_batches: Sequence[torch.Tensor],
    taxonomy: VocabTaxonomyV80,
    cfg: MinimaxVocabConfigV80,
    *,
    teacher_bias: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    valid_mask_batches: Sequence[torch.Tensor | None] | None = None,
    sync_report: bool = True,
    _force_triton_interpreter: bool = False,
) -> dict[str, Any]:
    """Pure-GPU two-pass streamed lossless multi-axis evaluation (``MV16``, ``MV41``, ``MV49``)."""
    cfg.validate(vocab_size=taxonomy.vocab_size)
    taxonomy.validate_dtypes()
    n_batches = len(teacher_hidden_batches)
    if n_batches < 1 or len(student_hidden_batches) != n_batches or len(target_id_batches) != n_batches:
        raise ValueError(
            "teacher_hidden_batches, student_hidden_batches, and target_id_batches must be non-empty "
            "and match in length"
        )
    if valid_mask_batches is not None and len(valid_mask_batches) != n_batches:
        raise ValueError("valid_mask_batches length mismatch")

    dev = teacher_weight.device
    v_size = taxonomy.vocab_size
    if int(teacher_weight.shape[0]) != v_size:
        raise ValueError(
            f"teacher_weight vocab size ({int(teacher_weight.shape[0])}) != taxonomy.vocab_size ({v_size})"
        )
    if isinstance(student_head, StratifiedMultiSubspaceVocabV80):
        if student_head.vocab_size != v_size:
            raise ValueError(f"student_head.vocab_size ({student_head.vocab_size}) != taxonomy.vocab_size ({v_size})")
    elif int(student_head.shape[0]) != v_size:
        raise ValueError(f"student_head vocab size ({int(student_head.shape[0])}) != taxonomy.vocab_size ({v_size})")
    if teacher_bias is not None and (teacher_bias.ndim != 1 or int(teacher_bias.shape[0]) != v_size):
        raise ValueError(f"teacher_bias must be 1D ({v_size},), got {tuple(teacher_bias.shape)}")
    if student_bias is not None and (student_bias.ndim != 1 or int(student_bias.shape[0]) != v_size):
        raise ValueError(f"student_bias must be 1D ({v_size},), got {tuple(student_bias.shape)}")

    eff_v = _effective_vocab_chunk(cfg.vocab_chunk_size, v_size)
    eff_m = _check_int(cfg.context_chunk_size, "context_chunk_size", min_val=1)
    n_scripts = len(CANONICAL_SCRIPTS_V80)
    n_groups = NUM_JOINT_GROUPS_V80

    script_map = taxonomy.script_id.to(device=dev, dtype=torch.int64)
    freq_map = taxonomy.frequency_bin.to(device=dev, dtype=torch.int64)
    joint_map = taxonomy.joint_group_id.to(device=dev, dtype=torch.int64)
    if isinstance(student_head, StratifiedMultiSubspaceVocabV80):
        head_mask_v = student_head.is_head.to(device=dev, dtype=torch.bool)
    else:
        head_mask_v = torch.ones((v_size,), device=dev, dtype=torch.bool)

    total_tokens = torch.zeros((), device=dev, dtype=torch.int64)
    kl_direct_sum = torch.zeros((), device=dev, dtype=torch.float64)
    nll_t_sum = torch.zeros((), device=dev, dtype=torch.float64)
    nll_s_sum = torch.zeros((), device=dev, dtype=torch.float64)
    dnll_direct_sum = torch.zeros((), device=dev, dtype=torch.float64)
    top1_match_sum = torch.zeros((), device=dev, dtype=torch.float64)
    head_mass_sum = torch.zeros((), device=dev, dtype=torch.float64)
    script_mass_kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    within_script_kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    joint_kl_sum = torch.zeros((n_groups,), device=dev, dtype=torch.float64)
    joint_dnll_sum = torch.zeros((n_groups,), device=dev, dtype=torch.float64)
    script_gt_count = torch.zeros((n_scripts,), device=dev, dtype=torch.int64)
    decile_gt_count = torch.zeros((NUM_FREQ_DECILES_V80,), device=dev, dtype=torch.int64)
    min_breg_seen = torch.zeros((), device=dev, dtype=torch.float64)

    maps_sized = (
        int(script_map.numel()) == v_size
        and int(freq_map.numel()) == v_size
        and int(joint_map.numel()) == v_size
    )
    if not maps_sized:
        eval_ok = torch.zeros((), device=dev, dtype=torch.bool)
        script_map_safe = torch.zeros((v_size,), device=dev, dtype=torch.int64)
        freq_map_safe = torch.zeros((v_size,), device=dev, dtype=torch.int64)
        joint_map_safe = torch.zeros((v_size,), device=dev, dtype=torch.int64)
    else:
        eval_ok = (
            (script_map >= 0).all()
            & (script_map < n_scripts).all()
            & (freq_map >= 0).all()
            & (freq_map < NUM_FREQ_DECILES_V80).all()
            & (joint_map == (script_map * NUM_FREQ_DECILES_V80 + freq_map)).all()
        )
        script_map_safe = script_map.clamp(0, n_scripts - 1)
        freq_map_safe = freq_map.clamp(0, NUM_FREQ_DECILES_V80 - 1)
        joint_map_safe = joint_map.clamp(0, n_groups - 1)

    if isinstance(student_head, StratifiedMultiSubspaceVocabV80):
        eval_ok = eval_ok & student_head.verify_live_routing_bijective_device().to(device=dev, dtype=torch.bool)
    neg_inf = torch.full((), -torch.inf, device=dev, dtype=torch.float64)
    use_triton = _HAS_TRITON and (_force_triton_interpreter or can_use_cuda_triton(teacher_weight))

    for b_idx in range(n_batches):
        ht_b = teacher_hidden_batches[b_idx].to(device=dev)
        hs_b = student_hidden_batches[b_idx].to(device=dev)
        y_raw = target_id_batches[b_idx]
        if y_raw.dtype not in _INT_DTYPES:
            raise ValueError(f"target_id_batches[{b_idx}] must have an integer dtype, got {y_raw.dtype}")
        y_b = y_raw.to(device=dev, dtype=torch.int64)
        vm_b = None if valid_mask_batches is None else valid_mask_batches[b_idx]
        m_tot = int(ht_b.shape[0])
        if int(hs_b.shape[0]) != m_tot or int(y_b.shape[0]) != m_tot:
            raise ValueError(f"Batch {b_idx} row-count mismatch across teacher/student/targets")
        v_all = (
            torch.ones((m_tot,), device=dev, dtype=torch.bool)
            if vm_b is None
            else vm_b.to(device=dev, dtype=torch.bool)
        )

        eval_ok = eval_ok & ((~v_all) | ((y_b >= 0) & (y_b < v_size))).all()
        eval_ok = eval_ok & torch.isfinite(ht_b).all() & torch.isfinite(hs_b).all()

        for c0 in range(0, m_tot, eff_m):
            c1 = min(c0 + eff_m, m_tot)
            m_c = c1 - c0
            ht_c = ht_b[c0:c1]
            hs_c = hs_b[c0:c1]
            ht64 = ht_c.to(dtype=torch.float64)
            y_c = y_b[c0:c1]
            v_c = v_all[c0:c1]
            v_f = v_c.to(dtype=torch.float64)
            y_safe = torch.where(v_c & (y_c >= 0) & (y_c < v_size), y_c, torch.zeros_like(y_c))

            total_tokens = total_tokens + v_c.to(torch.int64).sum()
            script_gt_count.scatter_add_(0, script_map_safe.index_select(0, y_safe), v_c.to(torch.int64))
            decile_gt_count.scatter_add_(0, freq_map_safe.index_select(0, y_safe), v_c.to(torch.int64))

            zt_max = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            zt_sum = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            zs_max = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            zs_sum = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            t_sc_max = torch.full((m_c, n_scripts), -torch.inf, device=dev, dtype=torch.float64)
            t_sc_sum = torch.zeros((m_c, n_scripts), device=dev, dtype=torch.float64)
            s_sc_max = torch.full((m_c, n_scripts), -torch.inf, device=dev, dtype=torch.float64)
            s_sc_sum = torch.zeros((m_c, n_scripts), device=dev, dtype=torch.float64)
            max_t = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            arg_t = torch.full((m_c,), v_size, device=dev, dtype=torch.int64)
            max_s = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            arg_s = torch.full((m_c,), v_size, device=dev, dtype=torch.int64)
            p1_state = (
                {
                    "zt_max": zt_max, "zt_sum": zt_sum, "zs_max": zs_max, "zs_sum": zs_sum,
                    "max_t": max_t, "arg_t": arg_t, "max_s": max_s, "arg_s": arg_s,
                    "t_sc_max": t_sc_max, "t_sc_sum": t_sc_sum, "s_sc_max": s_sc_max, "s_sc_sum": s_sc_sum,
                    "row_ok": torch.ones((m_c,), device=dev, dtype=torch.int32),
                }
                if use_triton
                else None
            )

            for ids_tile, s_tile in _iter_dense_or_stratified_tiles(
                student_head,
                hs_c,
                vocab_size=v_size,
                vocab_chunk_size=eff_v,
                bias=student_bias,
                compute_dtype=torch.float64,
            ):
                ids_in_range = (ids_tile >= 0) & (ids_tile < v_size)
                eval_ok = eval_ok & ids_in_range.all()
                ids_tile_safe = ids_tile.clamp(0, v_size - 1)
                t_tile = ht64 @ teacher_weight.index_select(0, ids_tile_safe).to(dtype=torch.float64).transpose(0, 1)
                if teacher_bias is not None:
                    t_tile = t_tile + teacher_bias.index_select(0, ids_tile_safe).to(
                        device=dev, dtype=torch.float64
                    ).unsqueeze(0)
                sc_tile = script_map_safe.index_select(0, ids_tile_safe)
                if p1_state is not None:
                    triton_bregman_pass1_tile_f64(
                        t_tile, s_tile, ids_tile, sc_tile, p1_state,
                        v_size=v_size, use_cuda_graph=not _force_triton_interpreter,
                        use_interpreter=_force_triton_interpreter,
                    )
                    continue
                eval_ok = eval_ok & torch.isfinite(t_tile).all() & torch.isfinite(s_tile).all()
                t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))

                tm_val = t_safe.amax(dim=-1)
                nm_t = torch.maximum(zt_max, tm_val)
                os_t = torch.where(
                    torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max)
                )
                zt_sum = zt_sum * os_t + torch.exp(t_safe - nm_t.unsqueeze(-1)).sum(dim=-1)
                zt_max = nm_t

                sm_val = s_safe.amax(dim=-1)
                nm_s = torch.maximum(zs_max, sm_val)
                os_s = torch.where(
                    torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max)
                )
                zs_sum = zs_sum * os_s + torch.exp(s_safe - nm_s.unsqueeze(-1)).sum(dim=-1)
                zs_max = nm_s

                v_fill = torch.full((1, int(ids_tile_safe.numel())), v_size, device=dev, dtype=torch.int64)
                tm_gid = torch.where(t_safe == tm_val.unsqueeze(-1), ids_tile_safe.unsqueeze(0), v_fill).amin(dim=-1)
                better_t = (tm_val > max_t) | ((tm_val == max_t) & (tm_gid < arg_t))
                max_t = torch.where(better_t, tm_val, max_t)
                arg_t = torch.where(better_t, tm_gid, arg_t)

                sm_gid = torch.where(s_safe == sm_val.unsqueeze(-1), ids_tile_safe.unsqueeze(0), v_fill).amin(dim=-1)
                better_s = (sm_val > max_s) | ((sm_val == max_s) & (sm_gid < arg_s))
                max_s = torch.where(better_s, sm_val, max_s)
                arg_s = torch.where(better_s, sm_gid, arg_s)

                for s_idx in range(n_scripts):
                    in_s = (sc_tile == s_idx).unsqueeze(0)
                    t_s_max = torch.where(in_s, t_safe, neg_inf).amax(dim=-1)
                    nm_ts = torch.maximum(t_sc_max[:, s_idx], t_s_max)
                    old_ts_fin = torch.isfinite(t_sc_max[:, s_idx])
                    cur_ts_fin = torch.isfinite(t_s_max)
                    nm_ts_safe = torch.where(cur_ts_fin, nm_ts, torch.zeros_like(nm_ts))
                    os_ts = torch.where(
                        old_ts_fin & torch.isfinite(nm_ts),
                        torch.exp((t_sc_max[:, s_idx] - nm_ts).clamp_max(0.0)),
                        torch.zeros_like(nm_ts),
                    )
                    add_ts = torch.where(
                        in_s & cur_ts_fin.unsqueeze(-1),
                        torch.exp((t_safe - nm_ts_safe.unsqueeze(-1)).clamp_max(0.0)),
                        torch.zeros_like(t_safe),
                    ).sum(dim=-1)
                    t_sc_sum[:, s_idx] = t_sc_sum[:, s_idx] * os_ts + add_ts
                    t_sc_max[:, s_idx] = nm_ts

                    s_s_max = torch.where(in_s, s_safe, neg_inf).amax(dim=-1)
                    nm_ss = torch.maximum(s_sc_max[:, s_idx], s_s_max)
                    old_ss_fin = torch.isfinite(s_sc_max[:, s_idx])
                    cur_ss_fin = torch.isfinite(s_s_max)
                    nm_ss_safe = torch.where(cur_ss_fin, nm_ss, torch.zeros_like(nm_ss))
                    os_ss = torch.where(
                        old_ss_fin & torch.isfinite(nm_ss),
                        torch.exp((s_sc_max[:, s_idx] - nm_ss).clamp_max(0.0)),
                        torch.zeros_like(nm_ss),
                    )
                    add_ss = torch.where(
                        in_s & cur_ss_fin.unsqueeze(-1),
                        torch.exp((s_safe - nm_ss_safe.unsqueeze(-1)).clamp_max(0.0)),
                        torch.zeros_like(s_safe),
                    ).sum(dim=-1)
                    s_sc_sum[:, s_idx] = s_sc_sum[:, s_idx] * os_ss + add_ss
                    s_sc_max[:, s_idx] = nm_ss

            if p1_state is not None:
                eval_ok = eval_ok & (p1_state["row_ok"] == 1).all()

            top1_match_sum = top1_match_sum + ((arg_t == arg_s) & v_c).to(torch.float64).sum()

            lse_t = torch.log(zt_sum.clamp_min(1e-300))
            lse_s = torch.log(zs_sum.clamp_min(1e-300))
            has_sc_t = torch.isfinite(t_sc_max) & (t_sc_sum > 0.0)
            has_sc_s = torch.isfinite(s_sc_max) & (s_sc_sum > 0.0)
            t_sc_m_safe = torch.where(has_sc_t, t_sc_max, torch.zeros_like(t_sc_max))
            s_sc_m_safe = torch.where(has_sc_s, s_sc_max, torch.zeros_like(s_sc_max))
            t_sc_lse = torch.log(t_sc_sum.clamp_min(1e-300))
            s_sc_lse = torch.log(s_sc_sum.clamp_min(1e-300))

            log_p_script = torch.where(
                has_sc_t, (t_sc_m_safe - zt_max.unsqueeze(-1)) + t_sc_lse - lse_t.unsqueeze(-1), neg_inf
            )
            log_q_script = torch.where(
                has_sc_s, (s_sc_m_safe - zs_max.unsqueeze(-1)) + s_sc_lse - lse_s.unsqueeze(-1), neg_inf
            )
            p_sc = torch.exp(log_p_script)
            q_sc = torch.exp(log_q_script)

            within_kl_c = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            p2_acc = (
                {
                    "kl_row": torch.zeros((m_c,), device=dev, dtype=torch.float64),
                    "nll_t_row": torch.zeros((m_c,), device=dev, dtype=torch.float64),
                    "nll_s_row": torch.zeros((m_c,), device=dev, dtype=torch.float64),
                    "dnll_row": torch.zeros((m_c,), device=dev, dtype=torch.float64),
                    "hm_row": torch.zeros((m_c,), device=dev, dtype=torch.float64),
                    "wkl_row": within_kl_c,
                    "min_breg_row": torch.zeros((m_c,), device=dev, dtype=torch.float64),
                    "joint_kl_row": torch.zeros((m_c, n_groups), device=dev, dtype=torch.float64),
                    "joint_dnll_row": torch.zeros((m_c, n_groups), device=dev, dtype=torch.float64),
                }
                if use_triton
                else None
            )
            p1_stats = (zt_max, lse_t, zs_max, lse_s, t_sc_m_safe, t_sc_lse, s_sc_m_safe, s_sc_lse, p_sc)

            for ids_tile, s_tile in _iter_dense_or_stratified_tiles(
                student_head,
                hs_c,
                vocab_size=v_size,
                vocab_chunk_size=eff_v,
                bias=student_bias,
                compute_dtype=torch.float64,
            ):
                ids_in_range = (ids_tile >= 0) & (ids_tile < v_size)
                eval_ok = eval_ok & ids_in_range.all()
                ids_tile_safe = ids_tile.clamp(0, v_size - 1)
                t_tile = ht64 @ teacher_weight.index_select(0, ids_tile_safe).to(dtype=torch.float64).transpose(0, 1)
                if teacher_bias is not None:
                    t_tile = t_tile + teacher_bias.index_select(0, ids_tile_safe).to(
                        device=dev, dtype=torch.float64
                    ).unsqueeze(0)
                g_tile = joint_map_safe.index_select(0, ids_tile_safe)
                sc_tile = script_map_safe.index_select(0, ids_tile_safe)
                hm_tile_1d = head_mask_v.index_select(0, ids_tile_safe).to(dtype=torch.float64)
                if p2_acc is not None:
                    triton_bregman_pass2_tile_f64(
                        t_tile, s_tile, ids_tile, sc_tile, g_tile, hm_tile_1d, y_safe, v_f, p1_stats, p2_acc,
                        v_size=v_size, use_cuda_graph=not _force_triton_interpreter,
                        use_interpreter=_force_triton_interpreter,
                    )
                    continue
                t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))

                lp = (t_safe - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                lq = (s_safe - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                p = torch.exp(lp)
                q = torch.exp(lq)

                x = lq - lp
                small = x.abs() <= 16.0
                breg = torch.where(small, p * (torch.expm1(x.clamp(-16.0, 16.0)) - x), p * (lp - lq) - p + q)
                breg_v = breg * v_f.unsqueeze(-1)
                min_breg_seen = torch.minimum(min_breg_seen, breg_v.amin())
                kl_direct_sum = kl_direct_sum + breg_v.sum()

                joint_kl_sum.scatter_add_(0, g_tile, breg_v.sum(dim=0))

                hm_tile = hm_tile_1d.unsqueeze(0)
                head_mass_sum = head_mass_sum + (p * hm_tile * v_f.unsqueeze(-1)).sum()

                is_y = (
                    (y_safe.unsqueeze(-1) == ids_tile_safe.unsqueeze(0))
                    & v_c.unsqueeze(-1)
                    & ids_in_range.unsqueeze(0)
                )
                is_y_f = is_y.to(dtype=torch.float64)
                nll_t_sum = nll_t_sum + ((-lp) * is_y_f).sum()
                nll_s_sum = nll_s_sum + ((-lq) * is_y_f).sum()

                tm_col = zt_max.unsqueeze(-1)
                sm_col = zs_max.unsqueeze(-1)
                lse_diff = (lse_s - lse_t).unsqueeze(-1)
                # 4-term Knuth TwoSum/TwoDiff compensated excess NLL using shared chord_v80.numerics primitives
                e_hi, e_lo = two_diff_f64(t_safe, s_safe)
                m_hi, m_lo = two_diff_f64(sm_col, tm_col)
                s_hi, s_lo = two_sum_f64(e_hi, m_hi)
                res_b = s_hi + ((s_lo + (e_lo + m_lo)) + lse_diff)
                dt_hi, dt_lo = two_diff_f64(t_safe, tm_col)
                ds_hi, ds_lo = two_diff_f64(s_safe, sm_col)
                a_hi, a_lo = two_diff_f64(dt_hi, ds_hi)
                res_a = a_hi + ((a_lo + (dt_lo - ds_lo)) + lse_diff)
                dnll_centered = torch.where(torch.isfinite(res_b), res_b, res_a)
                dnll_direct_sum = dnll_direct_sum + (dnll_centered * is_y_f).sum()
                joint_dnll_sum.scatter_add_(0, g_tile, (dnll_centered * is_y_f).sum(dim=0))

                for s_idx in range(n_scripts):
                    in_s = (sc_tile == s_idx).unsqueeze(0)
                    lp_c = (t_safe - t_sc_m_safe[:, s_idx].unsqueeze(-1)) - t_sc_lse[:, s_idx].unsqueeze(-1)
                    lq_c = (s_safe - s_sc_m_safe[:, s_idx].unsqueeze(-1)) - s_sc_lse[:, s_idx].unsqueeze(-1)
                    x_c = lq_c - lp_c
                    small_c = x_c.abs() <= 16.0
                    q_cond = torch.exp(lq_c)
                    p_s_col = p_sc[:, s_idx].unsqueeze(-1)
                    breg_c = torch.where(
                        small_c,
                        p * (torch.expm1(x_c.clamp(-16.0, 16.0)) - x_c),
                        p * (lp_c - lq_c) - p + p_s_col * q_cond,
                    )
                    breg_c_v = torch.where(in_s, breg_c * v_f.unsqueeze(-1), torch.zeros_like(breg_c))
                    min_breg_seen = torch.minimum(min_breg_seen, breg_c_v.amin())
                    within_kl_c = within_kl_c + breg_c_v.sum(dim=-1)

            if p2_acc is not None:
                kl_direct_sum = kl_direct_sum + p2_acc["kl_row"].sum()
                nll_t_sum = nll_t_sum + p2_acc["nll_t_row"].sum()
                nll_s_sum = nll_s_sum + p2_acc["nll_s_row"].sum()
                dnll_direct_sum = dnll_direct_sum + p2_acc["dnll_row"].sum()
                head_mass_sum = head_mass_sum + p2_acc["hm_row"].sum()
                min_breg_seen = torch.minimum(min_breg_seen, p2_acc["min_breg_row"].amin())
                joint_kl_sum = joint_kl_sum + p2_acc["joint_kl_row"].sum(dim=0)
                joint_dnll_sum = joint_dnll_sum + p2_acc["joint_dnll_row"].sum(dim=0)

            has_lp = torch.isfinite(log_p_script)
            has_lq = torch.isfinite(log_q_script)
            has_p = has_lp & (p_sc > 0.0)
            eval_ok = eval_ok & (~(has_p & (~has_lq))).all()
            lp_sc_s = torch.where(has_lp, log_p_script, torch.zeros_like(log_p_script))
            lq_sc_s = torch.where(has_lq, log_q_script, torch.zeros_like(log_q_script))
            x_sc = lq_sc_s - lp_sc_s
            small_sc = has_p & has_lq & (x_sc.abs() <= 16.0)
            macro_breg = torch.where(
                small_sc,
                p_sc * (torch.expm1(x_sc.clamp(-16.0, 16.0)) - x_sc),
                torch.where(has_p & has_lq, p_sc * (lp_sc_s - lq_sc_s) - p_sc + q_sc, q_sc),
            ) * v_f.unsqueeze(-1)
            script_mass_kl_sum = script_mass_kl_sum + macro_breg.sum()
            within_script_kl_sum = within_script_kl_sum + within_kl_c.sum()

    denom = total_tokens.to(dtype=torch.float64).clamp_min(1.0)
    has_tok = total_tokens > 0
    kl_direct = kl_direct_sum / denom
    nll_t = nll_t_sum / denom
    nll_s = nll_s_sum / denom
    delta_nll = dnll_direct_sum / denom
    nan_f64 = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    ppl_t_raw = torch.exp(nll_t)
    ppl_s_raw = torch.exp(nll_s)
    rel_ppl_raw = torch.expm1(delta_nll)
    ppl_t = torch.where(torch.isfinite(ppl_t_raw), ppl_t_raw, nan_f64)
    ppl_s = torch.where(torch.isfinite(ppl_s_raw), ppl_s_raw, nan_f64)
    rel_ppl = torch.where(torch.isfinite(rel_ppl_raw), rel_ppl_raw, nan_f64)
    top1_agree = top1_match_sum / denom
    head_mass = head_mass_sum / denom
    script_mass_kl = script_mass_kl_sum / denom
    within_script_kl = within_script_kl_sum / denom
    joint_kl = joint_kl_sum / denom
    joint_dnll = joint_dnll_sum / denom

    kl_sum_err = torch.abs(kl_direct - joint_kl.sum())
    dnll_sum_err = torch.abs(delta_nll - joint_dnll.sum())
    chain_err = torch.abs(kl_direct - (script_mass_kl + within_script_kl))
    kl_tol = cfg.decomp_abs_tol + cfg.decomp_rel_tol * kl_direct.abs()
    dnll_tol = cfg.decomp_abs_tol + cfg.decomp_rel_tol * delta_nll.abs()
    decomp_ok = (
        eval_ok
        & has_tok
        & torch.isfinite(kl_direct)
        & torch.isfinite(nll_t)
        & torch.isfinite(nll_s)
        & torch.isfinite(script_mass_kl)
        & torch.isfinite(within_script_kl)
        & (kl_sum_err <= kl_tol)
        & (dnll_sum_err <= dnll_tol)
        & (chain_err <= kl_tol)
        & (min_breg_seen >= -1e-12)
    )

    device_out = {
        "scored_tokens": total_tokens,
        "kl_direct": kl_direct,
        "teacher_nll": nll_t,
        "student_nll": nll_s,
        "excess_nll": delta_nll,
        "teacher_ppl": ppl_t,
        "student_ppl": ppl_s,
        "relative_ppl_change": rel_ppl,
        "top1_agreement": top1_agree,
        "exact_head_coverage_mass": head_mass,
        "script_mass_kl": script_mass_kl,
        "within_script_kl": within_script_kl,
        "joint_kl": joint_kl,
        "joint_dnll": joint_dnll,
        "kl_sum_error": kl_sum_err,
        "dnll_sum_error": dnll_sum_err,
        "chain_rule_error": chain_err,
        "decomposition_verified": decomp_ok,
    }
    if not sync_report:
        return device_out

    j_kl = joint_kl.detach().to("cpu").reshape(n_scripts, NUM_FREQ_DECILES_V80).tolist()
    j_dn = joint_dnll.detach().to("cpu").reshape(n_scripts, NUM_FREQ_DECILES_V80).tolist()
    sc_cnts = script_gt_count.detach().to("cpu").tolist()
    dc_cnts = decile_gt_count.detach().to("cpu").tolist()

    script_bd: dict[str, Any] = {}
    for s_i, s_name in enumerate(CANONICAL_SCRIPTS_V80):
        script_bd[s_name] = {
            "kl": float(sum(j_kl[s_i])),
            "excess_nll": float(sum(j_dn[s_i])),
            "gt_tokens": int(sc_cnts[s_i]),
        }
    freq_bd: dict[str, Any] = {}
    for d_i in range(NUM_FREQ_DECILES_V80):
        freq_bd[f"decile_{d_i}"] = {
            "kl": float(sum(j_kl[s_i][d_i] for s_i in range(n_scripts))),
            "excess_nll": float(sum(j_dn[s_i][d_i] for s_i in range(n_scripts))),
            "gt_tokens": int(dc_cnts[d_i]),
        }
    sf_bd: dict[str, Any] = {}
    for s_i, s_name in enumerate(CANONICAL_SCRIPTS_V80):
        sf_bd[s_name] = {
            f"decile_{d_i}": {"kl": float(j_kl[s_i][d_i]), "excess_nll": float(j_dn[s_i][d_i])}
            for d_i in range(NUM_FREQ_DECILES_V80)
        }

    def _opt_finite(t: torch.Tensor) -> float | None:
        v = float(t.detach().to("cpu").item())
        return v if math.isfinite(v) else None

    rel_ppl_val = _opt_finite(rel_ppl)
    rel_ppl_pct_raw = (100.0 * rel_ppl_val) if rel_ppl_val is not None else None
    rel_ppl_pct = rel_ppl_pct_raw if (rel_ppl_pct_raw is not None and math.isfinite(rel_ppl_pct_raw)) else None
    return {
        "scored_tokens": int(total_tokens.detach().to("cpu").item()),
        "teacher_nll": float(nll_t.detach().to("cpu").item()),
        "student_nll": float(nll_s.detach().to("cpu").item()),
        "excess_nll": float(delta_nll.detach().to("cpu").item()),
        "teacher_ppl": _opt_finite(ppl_t),
        "student_ppl": _opt_finite(ppl_s),
        "relative_ppl_change": rel_ppl_val,
        "relative_ppl_change_pct": rel_ppl_pct,
        "forward_kl": float(kl_direct.detach().to("cpu").item()),
        "top1_agreement": float(top1_agree.detach().to("cpu").item()),
        "exact_head_coverage_mass": float(head_mass.detach().to("cpu").item()),
        "script_mass_kl": float(script_mass_kl.detach().to("cpu").item()),
        "within_script_kl": float(within_script_kl.detach().to("cpu").item()),
        "kl_sum_error": float(kl_sum_err.detach().to("cpu").item()),
        "dnll_sum_error": float(dnll_sum_err.detach().to("cpu").item()),
        "chain_rule_error": float(chain_err.detach().to("cpu").item()),
        "decomposition_verified": bool(decomp_ok.detach().to("cpu").item()),
        "script_breakdown": script_bd,
        "frequency_breakdown": freq_bd,
        "script_frequency_breakdown": sf_bd,
    }
