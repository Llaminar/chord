# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact per-problem black-box FCD localization & full-vocab tiled coarsened SFT/GKD updates."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.ledgers import _dd_ref_dot_f64_v80
from chord_v80.blackbox_recreation.numerics import (
    _bregman_kl_term_f64_v80,
    _dd_add_f64_v80,
    _kl_subnormal_uf_f64_v80,
    _two_diff_f64_v80,
    extract_bool_v80,
    extract_float_v80,
    has_duplicate_ids_2d_v80,
    safe_norm_f64_v80,
)
from chord_v80.blackbox_recreation.oracle import (
    OracleResponseV80,
    SealedTeacherOracleV80,
    compute_wire_bits_v80,
)
from chord_v80.blackbox_recreation.tiled_vocab import (
    effective_vocab_tile_v80,
    tiled_topk_and_tail_logp_v80,
)

__all__ = [
    "apply_on_policy_gkd_step_v80",
    "causal_answer_positions_v80",
    "locate_blackbox_fcd_v80",
]


def causal_answer_positions_v80(prompt_len: int, answer_len: int) -> tuple[int, int]:
    """Return exact causal predictor slice ``[start, end)`` for next-token answer prediction."""
    if isinstance(prompt_len, bool) or not isinstance(prompt_len, int) or prompt_len < 1:
        raise ValueError(f"prompt_len must be int >= 1, got {prompt_len!r}")
    if isinstance(answer_len, bool) or not isinstance(answer_len, int) or answer_len < 1:
        raise ValueError(f"answer_len must be int >= 1, got {answer_len!r}")
    return (prompt_len - 1, prompt_len + answer_len - 1)


@torch.no_grad()
def locate_blackbox_fcd_v80(
    oracle: SealedTeacherOracleV80,
    prompt_ids: Tensor,
    student_gen_ids: Tensor,
    *,
    counterfactual_window: int = 2,
    include_rationale: bool = True,
) -> dict[str, Any]:
    """Exact per-position & per-problem black-box FCD localization via sealed O3/O3+ prefix forcing."""
    if oracle.channel not in ("O3", "O3+"):
        raise ValueError(f"FCD localization requires O3 or O3+, got channel={oracle.channel!r}")
    if prompt_ids.ndim != 2 or student_gen_ids.ndim != 2:
        raise ValueError("prompt_ids [B, P] and student_gen_ids [B, H] must be 2D")
    if prompt_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"prompt_ids must have int32/int64 dtype, got {prompt_ids.dtype}")
    if student_gen_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"student_gen_ids must have int32/int64 dtype, got {student_gen_ids.dtype}")
    bsz, h_len = int(prompt_ids.shape[0]), int(student_gen_ids.shape[1])
    if int(student_gen_ids.shape[0]) != bsz or bsz == 0 or int(prompt_ids.shape[1]) == 0 or h_len == 0:
        raise ValueError("Non-empty matching batch dimensions required for FCD localization")
    if (
        isinstance(counterfactual_window, bool)
        or not isinstance(counterfactual_window, int)
        or counterfactual_window < 1
    ):
        raise ValueError(f"counterfactual_window must be int >= 1, got {counterfactual_window!r}")

    # Atomic budget reservation covering all H discovery calls + up to B counterfactual calls.
    emit_topk = oracle.channel == "O3+"
    disc_tokens = h_len * bsz
    cf_win_max = min(counterfactual_window, h_len)
    cf_tokens_max = bsz * cf_win_max
    disc_bits = h_len * compute_wire_bits_v80(
        channel=oracle.channel,
        vocab_size=oracle.vocab_map.shared_vocab_size,
        output_tokens=bsz,
        top_k=oracle.top_k if emit_topk else 0,
        quant_bits=oracle.quant_bits,
        include_tail_mass=emit_topk,
    )
    cf_bits_max = bsz * compute_wire_bits_v80(
        channel=oracle.channel,
        vocab_size=oracle.vocab_map.shared_vocab_size,
        output_tokens=cf_win_max,
        top_k=oracle.top_k if emit_topk else 0,
        quant_bits=oracle.quant_bits,
        include_tail_mass=emit_topk,
    )
    dev = prompt_ids.device
    vm = oracle.vocab_map
    stu_gen = student_gen_ids.to(device=dev, dtype=torch.int64)
    # Validate & map student rollout IDs onto common-event alphabet BEFORE reserving oracle budget!
    stu_common = vm.map_student_ids_to_common(stu_gen)
    teacher_priv_tok = vm.shared_vocab_size if vm.teacher_vocab_size > vm.shared_vocab_size else vm.pad_token_id
    stu_prefix_ctx = torch.where(
        vm.is_shared_event(stu_common), stu_common, torch.full_like(stu_common, teacher_priv_tok)
    )
    prefix_has_private = extract_bool_v80((~vm.is_shared_event(stu_common)).any(), fake_default=False)
    first_div = torch.full((bsz,), h_len, device=dev, dtype=torch.int64)
    cf_responses: list[dict[str, Any]] = []
    any_div = False
    res_calls, res_toks, res_bits = h_len + bsz, disc_tokens + cf_tokens_max, disc_bits + cf_bits_max
    oracle.meter._reserve_budget(calls=res_calls, output_tokens=res_toks, wire_bits=res_bits)
    rem_calls, rem_toks, rem_bits = res_calls, res_toks, res_bits
    own_calls = 0
    try:
        # Probe ALL positions 0 .. H-1 so no intermediate divergence is missed!
        for pos in range(h_len):
            prefix = stu_prefix_ctx[:, :pos] if pos > 0 else torch.empty((bsz, 0), device=dev, dtype=torch.int64)
            resp = oracle.query(
                prompt_ids,
                max_new_tokens=1,
                forced_prefix=prefix,
                include_rationale=False,
                query_kind="fcd_discovery",
                greedy=True,
                _use_existing_reservation=True,
            )
            if not resp.from_cache:
                own_calls += 1
                rem_calls -= 1
                rem_toks -= resp.output_tokens
                rem_bits -= resp.wire_bits
            diverged = resp.generated_ids[:, 0] != stu_common[:, pos]
            pos_t = torch.full((bsz,), pos, device=dev, dtype=torch.int64)
            first_div = torch.where(diverged & (pos_t < first_div), pos_t, first_div)

        any_div = extract_bool_v80((first_div < h_len).any(), fake_default=True)
        if any_div:
            if is_fake(first_div):
                win = min(counterfactual_window, h_len)
                cf_r = oracle.query(
                    prompt_ids[:1],
                    max_new_tokens=win,
                    forced_prefix=torch.empty((1, 0), device=dev, dtype=torch.int64),
                    include_rationale=include_rationale,
                    query_kind="counterfactual",
                    greedy=True,
                    _use_existing_reservation=True,
                )
                if not cf_r.from_cache:
                    own_calls += 1
                    rem_calls -= 1
                    rem_toks -= cf_r.output_tokens
                    rem_bits -= cf_r.wire_bits
                cf_responses.append({"problem_idx": 0, "div_pos": 0, "response": cf_r})
            else:
                div_list = first_div.detach().to("cpu").tolist()
                for i_prob, pos_i in enumerate(div_list):
                    if pos_i >= h_len:
                        continue
                    pref_i = (
                        stu_prefix_ctx[i_prob : i_prob + 1, :pos_i]
                        if pos_i > 0
                        else torch.empty((1, 0), device=dev, dtype=torch.int64)
                    )
                    win_i = min(counterfactual_window, h_len - pos_i)
                    cf_r: OracleResponseV80 = oracle.query(
                        prompt_ids[i_prob : i_prob + 1],
                        max_new_tokens=win_i,
                        forced_prefix=pref_i,
                        include_rationale=include_rationale,
                        query_kind="counterfactual",
                        greedy=True,
                        _use_existing_reservation=True,
                    )
                    if not cf_r.from_cache:
                        own_calls += 1
                        rem_calls -= 1
                        rem_toks -= cf_r.output_tokens
                        rem_bits -= cf_r.wire_bits
                    cf_responses.append({"problem_idx": i_prob, "div_pos": int(pos_i), "response": cf_r})
    finally:
        if rem_calls > 0 or rem_toks > 0 or rem_bits > 0:
            oracle.meter._release_reservation(
                calls=max(0, rem_calls), output_tokens=max(0, rem_toks), wire_bits=max(0, rem_bits)
            )

    min_div_pos = int(extract_float_v80(first_div.amin().to(torch.float64), fake_default=0.0)) if any_div else h_len
    div_rate = extract_float_v80((first_div < h_len).to(torch.float64).mean(), fake_default=0.5)
    eps_step = -math.log(max(1.0 - div_rate, 1.0e-6)) / float(h_len)
    off_policy_bound = min(1.0, float(h_len * h_len) * eps_step)
    on_policy_bound = min(1.0, float(h_len) * eps_step)
    return {
        "first_div_positions": first_div,
        "min_div_pos": min_div_pos,
        "any_diverged": any_div,
        "divergence_rate": div_rate,
        "counterfactual_responses": cf_responses,
        "charged_calls": own_calls,
        "horizon_len": h_len,
        "off_policy_h2_bound": off_policy_bound,
        "on_policy_h1_bound": on_policy_bound,
        "horizon_compression_ratio": off_policy_bound / max(on_policy_bound, 1.0e-12),
        "prefix_private_token_policy": "canonical_teacher_private_or_pad",
        "common_event_fcd_policy": "canonical_private_prefix_substitution",
        "prefix_contained_private_tokens": prefix_has_private,
    }


def _prob_diff_from_logs_f64(log_q: Tensor, log_p: Tensor) -> Tensor:
    """Cancellation-free ``exp(log_q) - exp(log_p)`` in FP64 (exact down to 1e-308 near 1.0)."""
    q_fin = torch.isfinite(log_q)
    p_fin = torch.isfinite(log_p)
    q = torch.where(q_fin, torch.exp(log_q.clamp_max(0.0)), torch.zeros_like(log_q))
    p = torch.where(p_fin, torch.exp(log_p.clamp_max(0.0)), torch.zeros_like(log_p))
    both = q_fin & p_fin
    lq_s = torch.where(both, log_q, torch.zeros_like(log_q))
    lp_s = torch.where(both, log_p, torch.zeros_like(log_p))
    diff_both = torch.where(
        lq_s <= lp_s,
        p * torch.expm1((lq_s - lp_s).clamp_max(0.0)),
        -q * torch.expm1((lp_s - lq_s).clamp_max(0.0)),
    )
    return torch.where(both, diff_both, q - p)


@torch.no_grad()
def apply_on_policy_gkd_step_v80(
    student_hidden: Tensor,
    student_lm_head: nn.Linear,
    *,
    target_ids: Tensor | None = None,
    topk_common_ids: Tensor | None = None,
    topk_logp_q: Tensor | None = None,
    tail_mass: Tensor | None = None,
    lr: float = 0.05,
    mode: str = "forward_kl",
    tile_v: int = 32,
    grad_projector: Tensor | None = None,
) -> dict[str, Any]:
    """Exact full-vocab tiled FP64 SFT / coarsened-forward-KL / coarsened-reverse-KL LM-head step.

    Zero ``[M, V]`` allocation (enforces ``tile_v < V``), exact agreement with FP64 autograd on
    BOTH selected top-K AND non-selected ``OTHER`` rows, upfront supervision validation, and
    atomic transactional rollback on any non-finite / corrupted input or weight overflow.
    """
    if student_hidden.ndim != 2 or not isinstance(student_lm_head, nn.Linear):
        raise ValueError("Expected student_hidden [M, d] and student_lm_head nn.Linear")
    m_rows, d_model = int(student_hidden.shape[0]), int(student_hidden.shape[1])
    v_stu = int(student_lm_head.weight.shape[0])
    if m_rows == 0 or d_model == 0 or v_stu == 0 or int(student_lm_head.weight.shape[1]) != d_model:
        raise ValueError("Shape mismatch or empty tensor between student_hidden and student_lm_head")
    if isinstance(lr, bool) or not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite > 0, got {lr!r}")
    if mode not in ("forward_kl", "reverse_kl", "sft"):
        raise ValueError(f"Unsupported mode {mode!r}; expected forward_kl, reverse_kl, or sft")

    dev = student_hidden.device
    orig_w = student_lm_head.weight.detach().clone()
    h64 = student_hidden.to(torch.float64)
    w64 = orig_w.to(device=dev, dtype=torch.float64)
    b64 = (
        student_lm_head.bias.detach().to(device=dev, dtype=torch.float64) if student_lm_head.bias is not None else None
    )
    step = effective_vocab_tile_v80(v_stu, tile_v)

    # Validate hidden, weight, shifted-weight & bias finiteness upfront (before any softmax or weight mutation!).
    w_ref = w64[0:1]
    w_rel = w64 - w_ref
    b_fin = torch.isfinite(b64).all() if b64 is not None else torch.ones((), device=dev, dtype=torch.bool)
    if not extract_bool_v80(
        torch.isfinite(h64).all() & torch.isfinite(w64).all() & torch.isfinite(w_rel).all() & b_fin, fake_default=True
    ):
        return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}
    # Shift constant bias offset before adding to h @ W^T (mathematically exact for softmax, preserves dot precision!).
    b_shift = b64.amax() if b64 is not None else torch.zeros((), device=dev, dtype=torch.float64)
    b_hi, b_lo = _two_diff_f64_v80(b64, b_shift) if b64 is not None else (None, None)
    # Scale-safe per-row log ||h|| + log(lr / M) to detect intermediate probability underflow before scaling!
    h_abs_all, log_lr_m = h64.abs(), math.log(float(lr)) - math.log(float(m_rows))
    h_mx = h_abs_all.amax(dim=-1)
    h_nz = h_mx > 0.0
    h_sc = h_abs_all / torch.where(h_nz, h_mx, 1.0).unsqueeze(-1)
    log_h_scale = torch.where(
        h_nz,
        torch.log(torch.where(h_nz, h_mx, 1.0)) + 0.5 * torch.log(h_sc.square().sum(dim=-1).clamp_min(1.0)) + log_lr_m,
        -float("inf"),
    )
    z_b, z_m = torch.zeros((), device=dev, dtype=torch.bool), torch.zeros((m_rows,), device=dev, dtype=torch.float64)
    grad_underflow, has_tiny_lp = z_b.clone(), z_b.clone()
    grad_w, grad_err = torch.zeros_like(w64), torch.zeros_like(w64)
    max_q_var, dz_row_sum = z_m.clone(), z_m.clone()
    eps_g, log_m_f = float(torch.finfo(torch.float64).eps), math.log(float(m_rows))
    h_nz_f = (h_abs_all > 0.0).to(torch.float64)

    def _tile_ch(st: int, en: int) -> tuple[Tensor, Tensor]:
        bh_sl = b_hi[st:en].unsqueeze(0) if b_hi is not None else None
        bl_sl = b_lo[st:en].unsqueeze(0) if b_lo is not None else None
        ch_h, ch_l, _, _, _, _, _ = _dd_ref_dot_f64_v80(h64, w64[st:en], w_ref, bh_sl, bl_sl)
        return ch_h, ch_l

    def _accum_tile(st: int, en: int, dz: Tensor) -> Tensor:
        nonlocal dz_row_sum
        dz_row_sum = dz_row_sum + dz.sum(dim=-1)
        grad_w[st:en] = dz.transpose(0, 1) @ h64
        dz_abs = dz.abs()
        gh_abs = dz_abs.transpose(0, 1) @ h_abs_all
        grad_err[st:en] = (float(m_rows + 1) * eps_g) * gh_abs
        dz_pos = dz_abs > 0.0
        ov_gh = dz_pos.to(torch.float64).transpose(0, 1) @ h_nz_f
        log_dz_m = torch.where(
            dz_pos,
            torch.log(torch.where(dz_pos, dz_abs, torch.ones_like(dz_abs))) + log_m_f,
            torch.full_like(dz_abs, -float("inf")),
        )
        return ((ov_gh > 0.0) & (gh_abs < 2.0**-1000)).any() & ((log_dz_m + log_h_scale.unsqueeze(-1)) > -745.0).any()

    tail_err = z_m
    if mode == "sft":
        if target_ids is None or target_ids.shape != (m_rows,):
            raise ValueError(f"sft mode requires target_ids of shape ({m_rows},)")
        if target_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"target_ids must have int32/int64 dtype, got {target_ids.dtype}")
        ids_1 = target_ids.to(device=dev, dtype=torch.int64)
        if not is_fake(ids_1):
            lo, hi = int(ids_1.amin().item()), int(ids_1.amax().item())
            if lo < 0 or hi >= v_stu:
                raise ValueError(f"target_ids out of [0, {v_stu}): [{lo}, {hi}]")
        tiled_s = tiled_topk_and_tail_logp_v80(h64, w64, ids_1.unsqueeze(1), lm_bias=b64, tile_v=step)
        if not extract_bool_v80(tiled_s["distribution_valid"].all(), fake_default=True):
            return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}
        row_max, row_max_lo, log_z_shifted = tiled_s["row_max"], tiled_s["row_max_lo"], tiled_s["log_z_shifted"]
        # Shift-centered exact full-vocab tiled SFT gradient: dL/dz = (q - 1[j==y]) / M
        for start in range(0, v_stu, step):
            end = min(v_stu, start + step)
            tile_ids = torch.arange(start, end, device=dev, dtype=torch.int64)
            ch_h, ch_l = _tile_ch(start, end)
            zh, zl = _dd_add_f64_v80(ch_h, ch_l, -row_max.unsqueeze(-1), -row_max_lo.unsqueeze(-1))
            lp_rel = zh + zl
            has_tiny_lp = has_tiny_lp | ((lp_rel != 0.0) & (lp_rel.abs() < 1.0e-9)).any()
            log_q_tile = (lp_rel - log_z_shifted.unsqueeze(-1)).clamp_max(0.0)
            max_q_var = torch.maximum(max_q_var, (torch.exp(log_q_tile) * (-torch.expm1(log_q_tile))).amax(dim=-1))
            is_tgt_b = tile_ids.unsqueeze(0) == ids_1.unsqueeze(1)
            q_uf = (~is_tgt_b) & (log_q_tile < -668.0) & ((log_q_tile + log_h_scale.unsqueeze(-1)) > -745.0)
            dz = torch.where(is_tgt_b, torch.expm1(log_q_tile), torch.exp(log_q_tile)) / float(m_rows)
            grad_underflow = grad_underflow | q_uf.any() | _accum_tile(start, end, dz)
        if not extract_bool_v80(~grad_underflow, fake_default=True):
            return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}
        logit_err, dot_uf_row = tiled_s["max_exact_logit_err"], tiled_s["has_dot_underflow"]
        loss_t = -tiled_s["topk_logp"][:, 0].mean()
    else:
        # Strict upfront KL supervision check: NEVER silently fall back to SFT!
        if topk_common_ids is None or topk_logp_q is None or tail_mass is None:
            raise ValueError(f"{mode} mode requires topk_common_ids, topk_logp_q, and tail_mass (no SFT fallback)")
        if topk_common_ids.ndim != 2 or tuple(topk_common_ids.shape) != tuple(topk_logp_q.shape):
            raise ValueError("topk_common_ids and topk_logp_q must have identical 2D [M, K] shapes")
        if (
            int(topk_common_ids.shape[0]) != m_rows
            or int(topk_common_ids.shape[1]) == 0
            or tail_mass.shape != (m_rows,)
        ):
            raise ValueError("topk and tail_mass batch sizes must be non-empty and match student_hidden")
        if topk_common_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"topk_common_ids must have int32/int64 dtype, got {topk_common_ids.dtype}")

        ids_k = topk_common_ids.to(device=dev, dtype=torch.int64)
        if not is_fake(ids_k):
            lo, hi = int(ids_k.amin().item()), int(ids_k.amax().item())
            if lo < 0 or hi >= v_stu:
                raise ValueError(f"topk_common_ids out of [0, {v_stu}): [{lo}, {hi}]")
        if extract_bool_v80(has_duplicate_ids_2d_v80(ids_k), fake_default=False):
            raise ValueError("topk_common_ids contains duplicate event IDs within a row")

        lp_t = topk_logp_q.to(device=dev, dtype=torch.float64)
        p_o = tail_mass.to(device=dev, dtype=torch.float64)
        # Reject +inf, NaN, >0 logp, non-finite/out-of-[0,1] tail_mass, or non-normalized teacher sum!
        lp_valid = (~torch.isnan(lp_t)).all() & (lp_t <= 1.0e-12).all() & (~torch.isposinf(lp_t)).all()
        po_valid = torch.isfinite(p_o).all() & (p_o >= 0.0).all() & (p_o <= 1.0).all()
        p_k = torch.where(torch.isfinite(lp_t), torch.exp(lp_t.clamp_max(0.0)), torch.zeros_like(lp_t))
        sum_ok = ((p_k.sum(dim=-1) + p_o - 1.0).abs() <= 1.0e-4).all()
        if not extract_bool_v80(lp_valid & po_valid & sum_ok, fake_default=True):
            return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}

        tiled = tiled_topk_and_tail_logp_v80(h64, w64, ids_k, lm_bias=b64, tile_v=step)
        if not extract_bool_v80(tiled["distribution_valid"].all(), fake_default=True):
            return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}
        log_q_k, log_q_o = tiled["topk_logp"], tiled["tail_logp"]
        row_max, row_max_lo, log_z_shifted = tiled["row_max"], tiled["row_max_lo"], tiled["log_z_shifted"]
        q_k = torch.exp(log_q_k.clamp_max(0.0))
        q_o = torch.where(torch.isfinite(log_q_o), torch.exp(log_q_o.clamp_max(0.0)), torch.zeros_like(log_q_o))
        log_p_o = torch.where(
            p_o > 0.0,
            torch.log(torch.where(p_o > 0.0, p_o, torch.ones_like(p_o))),
            torch.full_like(p_o, -float("inf")),
        )
        tail_err = torch.where(
            (p_o > 0.0) & torch.isfinite(log_q_o),
            2.0 * eps_g * q_o * (-torch.expm1(log_q_o.clamp_max(0.0))),
            0.0,
        )

        if mode == "forward_kl":
            row_loss = _bregman_kl_term_f64_v80(p_k, lp_t, q_k, log_q_k).sum(dim=-1) + _bregman_kl_term_f64_v80(
                p_o, log_p_o, q_o, log_q_o
            )
            grad_underflow = (
                grad_underflow
                | _kl_subnormal_uf_f64_v80(lp_t, log_q_k).any()
                | _kl_subnormal_uf_f64_v80(log_p_o, log_q_o).any()
            )
            loss_t = row_loss.mean()
            other_max, other_max_lo = tiled["other_max"], tiled["other_max_lo"]
            log_sum_oth, has_oth = tiled["log_sum_oth"], tiled["has_oth"]
            lp_t_fin = torch.isfinite(lp_t)
            lp_t_safe = torch.where(lp_t_fin, lp_t, torch.zeros_like(lp_t))
            diff_oth_mass = _prob_diff_from_logs_f64(log_q_o, log_p_o)
            grad_w = torch.zeros_like(w64)
            for start in range(0, v_stu, step):
                end = min(v_stu, start + step)
                tile_ids = torch.arange(start, end, device=dev, dtype=torch.int64)
                ch_h, ch_l = _tile_ch(start, end)
                zh, zl = _dd_add_f64_v80(ch_h, ch_l, -row_max.unsqueeze(-1), -row_max_lo.unsqueeze(-1))
                lp_rel = zh + zl
                has_tiny_lp = has_tiny_lp | ((lp_rel != 0.0) & (lp_rel.abs() < 1.0e-9)).any()
                log_q_tile = (lp_rel - log_z_shifted.unsqueeze(-1)).clamp_max(0.0)
                max_q_var = torch.maximum(max_q_var, (torch.exp(log_q_tile) * (-torch.expm1(log_q_tile))).amax(dim=-1))
                match = tile_ids.view(1, -1, 1) == ids_k.unsqueeze(1)
                in_k = match.any(dim=-1)
                p_fin_m = (match & lp_t_fin.unsqueeze(1)).any(dim=-1)
                lp_m_raw = (match.to(torch.float64) * lp_t_safe.unsqueeze(1)).sum(dim=-1)
                lp_m = torch.where(p_fin_m, lp_m_raw, torch.full_like(lp_m_raw, -float("inf")))
                oh_c, ol_c = _dd_add_f64_v80(ch_h, ch_l, -other_max.unsqueeze(-1), -other_max_lo.unsqueeze(-1))
                log_q_cond = ((oh_c + ol_c) - log_sum_oth.unsqueeze(-1)).clamp_max(0.0)
                log_p_o_tile = torch.where(
                    has_oth.unsqueeze(-1) & torch.isfinite(log_p_o).unsqueeze(-1),
                    log_q_cond + log_p_o.unsqueeze(-1),
                    torch.full_like(log_q_tile, -float("inf")),
                )
                lp_eff = torch.where(in_k, lp_m, log_p_o_tile)
                # Guard subnormal/underflow only on non-dominated terms (|diff| affected when partner < 40 nats larger)!
                q_uf = (
                    (log_q_tile < -668.0)
                    & (log_q_tile > lp_eff - 40.0)
                    & ((log_q_tile + log_h_scale.unsqueeze(-1)) > -745.0)
                )
                p_uf = (
                    torch.isfinite(lp_eff)
                    & (lp_eff < -668.0)
                    & (lp_eff > log_q_tile - 40.0)
                    & ((lp_eff + log_h_scale.unsqueeze(-1)) > -745.0)
                )
                grad_underflow = grad_underflow | q_uf.any() | p_uf.any()
                dz_in_k = _prob_diff_from_logs_f64(log_q_tile, lp_m)
                # Underflow-proof conditional OTHER distribution q(j | O) = exp((z_j - other_max) - log_sum_oth)!
                q_cond_oth = torch.where(in_k | (~has_oth.unsqueeze(-1)), torch.zeros_like(ch_h), torch.exp(log_q_cond))
                dz = torch.where(in_k, dz_in_k, q_cond_oth * diff_oth_mass.unsqueeze(-1)) / float(m_rows)
                grad_underflow = grad_underflow | _accum_tile(start, end, dz)
        else:
            row_loss = _bregman_kl_term_f64_v80(q_k, log_q_k, p_k, lp_t).sum(dim=-1) + _bregman_kl_term_f64_v80(
                q_o, log_q_o, p_o, log_p_o
            )
            grad_underflow = (
                grad_underflow
                | _kl_subnormal_uf_f64_v80(log_q_k, lp_t).any()
                | _kl_subnormal_uf_f64_v80(log_q_o, log_p_o).any()
            )
            loss_t = row_loss.mean()
            r_k = torch.where(q_k > 0.0, log_q_k - lp_t, torch.zeros_like(log_q_k))
            r_o = torch.where(q_o > 0.0, log_q_o - log_p_o, torch.zeros_like(log_q_o))
            # Anchor-centered reverse-KL derivative: r_i - E_q[r] = (r_i - r_a) - sum_{j!=a} q_j (r_j - r_a)!
            q_all_c = torch.cat([q_k, q_o.unsqueeze(-1)], dim=-1)  # [M, K+1]
            r_all_c = torch.cat([r_k, r_o.unsqueeze(-1)], dim=-1)  # [M, K+1]
            dom_c = q_all_c.argmax(dim=-1, keepdim=True)  # [M, 1]
            r_dom = r_all_c.gather(1, dom_c)  # [M, 1]
            dr_all = r_all_c - r_dom
            is_dom_c = torch.zeros_like(q_all_c, dtype=torch.bool).scatter_(1, dom_c, True)
            dr_all = torch.where(is_dom_c, torch.zeros_like(dr_all), dr_all)
            mu_dr = (q_all_c * dr_all).sum(dim=-1)  # [M] — dominant term is strictly 0, zero 0.693-0.693 cancellation!
            rc_k = dr_all[:, :-1] - mu_dr.unsqueeze(-1)  # [M, K]
            rc_o = dr_all[:, -1] - mu_dr  # [M]
            # Full log-ratio magnitude |log_q - log_p - r_dom| for underflow-aware reverse-KL derivative guard!
            raw_rk_fin = torch.isfinite(log_q_k) & torch.isfinite(lp_t)
            raw_ro_fin = torch.isfinite(log_q_o) & torch.isfinite(log_p_o)
            dr_k_abs = torch.where(raw_rk_fin, (log_q_k - lp_t - r_dom).abs(), torch.zeros_like(log_q_k))
            dr_o_abs = torch.where(raw_ro_fin, (log_q_o - log_p_o - r_dom.squeeze(-1)).abs(), torch.zeros_like(log_q_o))
            for start in range(0, v_stu, step):
                end = min(v_stu, start + step)
                tile_ids = torch.arange(start, end, device=dev, dtype=torch.int64)
                ch_h, ch_l = _tile_ch(start, end)
                zh, zl = _dd_add_f64_v80(ch_h, ch_l, -row_max.unsqueeze(-1), -row_max_lo.unsqueeze(-1))
                lp_rel = zh + zl
                has_tiny_lp = has_tiny_lp | ((lp_rel != 0.0) & (lp_rel.abs() < 1.0e-9)).any()
                log_q_tile = (lp_rel - log_z_shifted.unsqueeze(-1)).clamp_max(0.0)
                q_tile = torch.exp(log_q_tile)
                match = tile_ids.view(1, -1, 1) == ids_k.unsqueeze(1)
                in_k = match.any(dim=-1)
                rc_match = (match.to(torch.float64) * rc_k.unsqueeze(1)).sum(dim=-1)
                rc_tile = torch.where(in_k, rc_match, rc_o.unsqueeze(-1))
                dr_match = (match.to(torch.float64) * dr_k_abs.unsqueeze(1)).sum(dim=-1)
                dr_tile_abs = torch.where(in_k, dr_match, dr_o_abs.unsqueeze(-1))
                max_q_var = torch.maximum(
                    max_q_var, (q_tile * (-torch.expm1(log_q_tile)) * (1.0 + dr_tile_abs)).amax(dim=-1)
                )
                log_dr_tile = torch.log(dr_tile_abs.clamp_min(1.0))
                q_uf = (log_q_tile < -668.0) & ((log_q_tile + log_dr_tile + log_h_scale.unsqueeze(-1)) > -745.0)
                dz = q_tile * rc_tile / float(m_rows)
                grad_underflow = grad_underflow | q_uf.any() | _accum_tile(start, end, dz)
        if not extract_bool_v80(~grad_underflow, fake_default=True):
            return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}
        logit_err, dot_uf_row = tiled["max_exact_logit_err"], tiled["has_dot_underflow"]

    proj_uf = torch.zeros((), device=dev, dtype=torch.bool)
    h_eff_scale = log_h_scale
    if grad_projector is not None:
        if grad_projector.shape != (d_model, d_model):
            raise ValueError(
                f"grad_projector must have shape ({d_model}, {d_model}), got {tuple(grad_projector.shape)}"
            )
        proj64 = grad_projector.to(device=dev, dtype=torch.float64)
        proj_abs = proj64.abs()
        gw_abs = grad_w.abs()
        gp_abs = gw_abs @ proj_abs
        ov_gp = (gw_abs > 0.0).to(torch.float64) @ (proj_abs > 0.0).to(torch.float64)
        gw_mx, pr_mx = gw_abs.amax(), proj_abs.amax()
        log_gp_rep = (
            torch.log(torch.where(gw_mx > 0.0, gw_mx, torch.ones_like(gw_mx)))
            + torch.log(torch.where(pr_mx > 0.0, pr_mx, torch.ones_like(pr_mx)))
            + math.log(float(lr))
        )
        proj_uf = ((ov_gp > 0.0) & (gp_abs < 2.0**-1000)).any() & (log_gp_rep > -745.0)
        grad_err = grad_err @ proj_abs + (float(d_model + 1) * eps_g) * gp_abs
        grad_w = grad_w @ proj64
        hp_eff = (h64 @ proj64).abs()
        hp_mx = hp_eff.amax(dim=-1)
        hp_nz = hp_mx > 0.0
        hp_sc = hp_eff / torch.where(hp_nz, hp_mx, 1.0).unsqueeze(-1)
        h_eff_scale = torch.where(
            hp_nz,
            torch.log(torch.where(hp_nz, hp_mx, 1.0))
            + 0.5 * torch.log(hp_sc.square().sum(dim=-1).clamp_min(1.0))
            + log_lr_m,
            -float("inf"),
        )
    step_delta = -float(lr) * grad_w
    step_norm = safe_norm_f64_v80(step_delta)
    eff_prob_err = 2.0 * logit_err * max_q_var + torch.where(has_tiny_lp, 2.0 * eps_g * max_q_var, 0.0) + tail_err
    h_exp_s = torch.exp(h_eff_scale.clamp_max(700.0))
    logit_step_err = (eff_prob_err * h_exp_s).amax()
    cons_err = (dz_row_sum.abs() * float(m_rows) * h_exp_s).amax()
    abs_floor = torch.where(has_tiny_lp, torch.zeros_like(step_norm), torch.full_like(step_norm, 1.0e-12))
    err_lim = torch.maximum(1.0e-6 * step_norm, abs_floor)
    dot_uf_err = (dot_uf_row & ((h_eff_scale + math.log(float(d_model)) - 707.7) > -745.0)).any()
    logit_cancel = ((eff_prob_err > 0.0).any() & (logit_step_err > err_lim)) | (cons_err > err_lim) | dot_uf_err
    batch_cancel = (safe_norm_f64_v80(grad_err) > 1.0e-6 * safe_norm_f64_v80(grad_w)) | proj_uf | logit_cancel
    if extract_bool_v80(batch_cancel, fake_default=False):
        return {"ok": False, "loss": float("nan"), "weight_update_l2": 0.0}
    new_w = (w64 + step_delta).to(dtype=orig_w.dtype)
    prop_l2_t = safe_norm_f64_v80(step_delta)
    actual_delta = new_w.to(torch.float64) - w64
    dep_l2_t = safe_norm_f64_v80(actual_delta)
    round_err_t = safe_norm_f64_v80(actual_delta - step_delta)
    ok_t = (
        torch.isfinite(new_w).all()
        & torch.isfinite(loss_t)
        & torch.isfinite(grad_w).all()
        & torch.isfinite(prop_l2_t)
        & torch.isfinite(dep_l2_t)
        & torch.isfinite(round_err_t)
    )
    ok = extract_bool_v80(ok_t, fake_default=True)
    if ok:
        student_lm_head.weight.copy_(new_w)
    else:
        student_lm_head.weight.copy_(orig_w)
    dep_match_t = torch.where(prop_l2_t == 0.0, dep_l2_t == 0.0, (dep_l2_t > 0.0) & (round_err_t <= 0.05 * prop_l2_t))
    prop_l2 = extract_float_v80(prop_l2_t, fake_default=0.01) if ok else 0.0
    dep_l2 = extract_float_v80(dep_l2_t, fake_default=0.01) if ok else 0.0
    return {
        "ok": ok,
        "loss": extract_float_v80(loss_t, fake_default=0.1),
        "weight_update_l2": prop_l2,
        "proposed_update_l2": prop_l2,
        "deployed_update_l2": dep_l2,
        "deployed_matches_proposed": extract_bool_v80(dep_match_t, fake_default=True) if ok else False,
    }
