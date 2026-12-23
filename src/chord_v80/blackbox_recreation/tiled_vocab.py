# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Two-pass shift-centered vocab-tiled LM head operations (zero [M, V] allocation)."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.ledgers import (
    _dd_dot_f64_v80,
    _dd_ref_dot_f64_v80,
    _validate_lm_head_inputs_v80,
    effective_vocab_tile_v80,
    tiled_logsumexp_lm_head_v80,
    tiled_logsumexp_shifted_lm_head_v80,
)
from chord_v80.blackbox_recreation.numerics import (
    _abs_prob_diff_f64_v80,
    _bregman_kl_term_f64_v80,
    _dd_add_f64_v80,
    _kl_subnormal_uf_f64_v80,
    _refine_dom_step_logp_f64_v80,
    _two_diff_f64_v80,
    extract_bool_v80,
    has_duplicate_ids_2d_v80,
)

__all__ = [
    "effective_vocab_tile_v80",
    "tiled_logsumexp_lm_head_v80",
    "tiled_logsumexp_shifted_lm_head_v80",
    "tiled_topk_and_tail_logp_v80",
]


@torch.no_grad()
def tiled_topk_and_tail_logp_v80(
    hidden: Tensor,
    lm_weight: Tensor,
    topk_ids: Tensor,
    *,
    lm_bias: Tensor | None = None,
    tile_v: int = 32,
    compute_expected_w: bool = False,
) -> dict[str, Tensor]:
    """Two-pass shift-centered vocab-tiled top-K logp, exact log-space OTHER logp & optional ``E_q[w]``."""
    if topk_ids.ndim != 2:
        raise ValueError("Expected hidden [M, d], lm_weight [V, d], topk_ids [M, K]")
    h64, w64, b_raw = _validate_lm_head_inputs_v80(hidden, lm_weight, lm_bias, "tiled_topk_and_tail_logp_v80")
    m_rows, d_model = int(h64.shape[0]), int(h64.shape[1])
    v_size, k_top = int(w64.shape[0]), int(topk_ids.shape[1])
    if int(topk_ids.shape[0]) != m_rows or m_rows == 0 or k_top == 0:
        raise ValueError("Incompatible or empty shapes for tiled_topk_and_tail_logp_v80")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_ids must be int32/int64, got {topk_ids.dtype}")
    dev, ids = h64.device, topk_ids.to(device=h64.device, dtype=torch.int64)
    if not is_fake(ids):
        lo, hi = int(ids.amin().item()), int(ids.amax().item())
        if lo < 0 or hi >= v_size:
            raise ValueError(f"topk_ids out of [0, {v_size}): [{lo}, {hi}]")
    if extract_bool_v80(has_duplicate_ids_2d_v80(ids), fake_default=False):
        raise ValueError("topk_ids contains duplicate event IDs within a row")
    step = effective_vocab_tile_v80(v_size, tile_v)
    b_shift = b_raw.amax() if b_raw is not None else torch.zeros((), device=dev, dtype=torch.float64)
    b_hi, b_lo = _two_diff_f64_v80(b_raw, b_shift) if b_raw is not None else (None, None)

    # Pass 1: shift-invariant per-row global/OTHER DD max, consistent top-K logits & cancellation bound!
    z_m, neg_m = (
        torch.zeros((m_rows,), device=dev, dtype=torch.float64),
        torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64),
    )
    z_i = torch.zeros((m_rows,), device=dev, dtype=torch.int64)
    max_all, max_all_l, max_oth, max_oth_l = neg_m.clone(), z_m.clone(), neg_m.clone(), z_m.clone()
    argmax_all, argmax_oth = z_i.clone(), z_i.clone()
    logits_k_h, logits_k_l = (
        torch.zeros((m_rows, k_top), device=dev, dtype=torch.float64),
        torch.zeros((m_rows, k_top), device=dev, dtype=torch.float64),
    )
    max_cancel_err, max_exact_err = z_m.clone(), z_m.clone()
    has_dot_uf = torch.zeros((m_rows,), device=dev, dtype=torch.bool)
    eps_f64 = float(torch.finfo(torch.float64).eps)
    gamma_d, log_d_eps = float(d_model + 1) * eps_f64, float(math.ceil(math.log2(d_model + 1)) + 2) * eps_f64
    h_abs, w_ref = h64.abs(), w64[0:1]
    h_nz_f = (h_abs > 0.0).to(torch.float64)
    h_np2_f = ((h_abs > 0.0) & (torch.frexp(h_abs)[0] != 0.5)).to(torch.float64)
    z_ref, z_ref_l, ref_abs, _, _ = _dd_dot_f64_v80(h64, w_ref)
    ref_cancel = ((gamma_d * ref_abs > 1.0e-3) & (ref_abs > 2.0 * z_ref.abs())).squeeze(-1)
    w_fin = torch.ones((), device=dev, dtype=torch.bool)
    for start in range(0, v_size, step):
        end = min(v_size, start + step)
        tile_ids = torch.arange(start, end, device=dev, dtype=torch.int64)
        bh_sl = b_hi[start:end].unsqueeze(0) if b_hi is not None else None
        bl_sl = b_lo[start:end].unsqueeze(0) if b_lo is not None else None
        ch_h, ch_l, hw_abs, dot_chunk, w_diff, wd_lo, dd_used = _dd_ref_dot_f64_v80(
            h64, w64[start:end], w_ref, bh_sl, bl_sl
        )
        w_fin = w_fin & torch.isfinite(w_diff).all() & torch.isfinite(wd_lo).all()
        w_d_abs = w_diff.abs()
        ov_hw = h_nz_f @ ((w_d_abs > 0.0) | (wd_lo != 0.0)).to(torch.float64).transpose(0, 1)
        has_dot_uf = has_dot_uf | ((ov_hw > 0.0) & (hw_abs < 2.0**-1021)).any(dim=-1)
        err_chunk = gamma_d * hw_abs
        w_np2 = ((w_d_abs > 0.0) & (torch.frexp(w_d_abs)[0] != 0.5)) | (wd_lo != 0.0)
        exact_1 = (ov_hw == 0.0) | ((ov_hw == 1.0) & ((h_np2_f @ w_np2.to(torch.float64).transpose(0, 1)) == 0.0))
        ex_err = torch.where(
            exact_1,
            0.0,
            torch.where(
                dd_used,
                gamma_d * eps_f64 * hw_abs,
                gamma_d * (hw_abs - dot_chunk.abs()).clamp_min(0.0) + log_d_eps * dot_chunk.abs(),
            ),
        )
        if bh_sl is not None and bl_sl is not None:
            b_has_err = ((dot_chunk != 0.0) | (b_shift != 0.0)) & (bh_sl != 0.0)
            b_dd_err = (dot_chunk != 0.0) & ((bh_sl != 0.0) | (bl_sl != 0.0))
            err_chunk = err_chunk + torch.where(b_has_err, eps_f64 * (dot_chunk.abs() + bh_sl.abs()), 0.0)
            ex_err = ex_err + torch.where(
                b_dd_err, 3.0 * (eps_f64 * eps_f64) * (ch_h.abs() + ch_l.abs() + bl_sl.abs()), 0.0
            )
        max_cancel_err = torch.maximum(max_cancel_err, err_chunk.amax(dim=-1))
        max_exact_err = torch.maximum(max_exact_err, ex_err.amax(dim=-1))
        in_tile, local_ids = (ids >= start) & (ids < end), (ids - start).clamp(0, end - start - 1)
        logits_k_h = torch.where(in_tile, ch_h.gather(1, local_ids), logits_k_h)
        logits_k_l = torch.where(in_tile, ch_l.gather(1, local_ids), logits_k_l)
        cm_h = ch_h.amax(dim=-1)
        cm_l, ci = torch.where(ch_h == cm_h.unsqueeze(-1), ch_l, -float("inf")).max(dim=-1)
        bt = (cm_h > max_all) | ((cm_h == max_all) & (cm_l > max_all_l))
        max_all, max_all_l, argmax_all = (
            torch.where(bt, cm_h, max_all),
            torch.where(bt, cm_l, max_all_l),
            torch.where(bt, ci + start, argmax_all),
        )
        in_k = (tile_ids.view(1, -1, 1) == ids.unsqueeze(1)).any(dim=-1)
        oh_m = torch.where(in_k, torch.full_like(ch_h, -float("inf")), ch_h)
        om = oh_m.amax(dim=-1)
        om_l, oi = torch.where((~in_k) & (oh_m == om.unsqueeze(-1)), ch_l, -float("inf")).max(dim=-1)
        bt_o = (om > max_oth) | ((om == max_oth) & (om_l > max_oth_l))
        max_oth, max_oth_l, argmax_oth = (
            torch.where(bt_o, om, max_oth),
            torch.where(bt_o, om_l, max_oth_l),
            torch.where(bt_o, oi + start, argmax_oth),
        )

    # Pass 2: log1p-accurate Z_shifted, dominant OTHER complement & per-coordinate subnormal Fisher tracker!
    sum_non_max, sum_topk_nm, sum_oth, sum_oth_nm = z_m.clone(), z_m.clone(), z_m.clone(), z_m.clone()
    w_anchor = w64.index_select(0, argmax_all) if compute_expected_w else None
    oth_dw_num = torch.zeros((m_rows, d_model), device=dev, dtype=torch.float64) if compute_expected_w else None
    oth_dw_abs = torch.zeros((m_rows, d_model), device=dev, dtype=torch.float64) if compute_expected_w else None
    max_sub_log_e = (
        torch.full((m_rows, d_model), -float("inf"), device=dev, dtype=torch.float64) if compute_expected_w else None
    )
    log_v_ub, has_oth = math.log(float(v_size)), torch.isfinite(max_oth)
    safe_max_oth, safe_max_oth_l = torch.where(has_oth, max_oth, 0.0), torch.where(has_oth, max_oth_l, 0.0)

    for start in range(0, v_size, step):
        end = min(v_size, start + step)
        tile_ids = torch.arange(start, end, device=dev, dtype=torch.int64)
        w_tile = w64[start:end]
        bh_sl = b_hi[start:end].unsqueeze(0) if b_hi is not None else None
        bl_sl = b_lo[start:end].unsqueeze(0) if b_lo is not None else None
        ch_h, ch_l, _, _, _, _, _ = _dd_ref_dot_f64_v80(h64, w_tile, w_ref, bh_sl, bl_sl)
        is_argm = tile_ids.unsqueeze(0) == argmax_all.unsqueeze(1)
        zh, zl = _dd_add_f64_v80(ch_h, ch_l, -max_all.unsqueeze(-1), -max_all_l.unsqueeze(-1))
        lp_rel = zh + zl
        e_non_max = torch.where(is_argm, 0.0, torch.exp(lp_rel.clamp_max(0.0)))
        sum_non_max = sum_non_max + e_non_max.sum(dim=-1)
        in_k = (tile_ids.view(1, -1, 1) == ids.unsqueeze(1)).any(dim=-1)
        sum_topk_nm = sum_topk_nm + torch.where(in_k, e_non_max, 0.0).sum(dim=-1)
        is_oth_max = tile_ids.unsqueeze(0) == argmax_oth.unsqueeze(1)
        oh_d, ol_d = _dd_add_f64_v80(ch_h, ch_l, -safe_max_oth.unsqueeze(-1), -safe_max_oth_l.unsqueeze(-1))
        e_oth = torch.where(in_k | (~has_oth.unsqueeze(-1)), 0.0, torch.exp((oh_d + ol_d).clamp_max(0.0)))
        sum_oth = sum_oth + e_oth.sum(dim=-1)
        sum_oth_nm = sum_oth_nm + torch.where(is_oth_max, 0.0, e_oth).sum(dim=-1)
        if oth_dw_num is not None and oth_dw_abs is not None and max_sub_log_e is not None and w_anchor is not None:
            dw_tile = w_tile.unsqueeze(0) - w_anchor.unsqueeze(1)
            dw_abs_t = dw_tile.abs()
            oth_dw_num = oth_dw_num + torch.einsum("mt,mtd->md", e_oth, dw_tile)
            oth_dw_abs = oth_dw_abs + torch.einsum("mt,mtd->md", e_oth, dw_abs_t)
            dw_nz_d = dw_abs_t > 0.0
            log_dw2_d = 2.0 * torch.log(torch.where(dw_nz_d, dw_abs_t, torch.ones_like(dw_abs_t)))
            sub_mask_d = dw_nz_d & ((lp_rel - log_v_ub).unsqueeze(-1) < -708.0)
            sub_e_d = torch.where(
                sub_mask_d, lp_rel.unsqueeze(-1) + log_dw2_d, torch.full_like(dw_abs_t, -float("inf"))
            )
            t_mx = sub_e_d.amax(dim=1)
            t_fin = torch.isfinite(t_mx)
            t_safe = torch.where(t_fin, t_mx, torch.zeros_like(t_mx))
            t_sum = torch.where(sub_mask_d, torch.exp(sub_e_d - t_safe.unsqueeze(1)), 0.0).sum(dim=1)
            t_lse = torch.where(t_fin, t_safe + torch.log(t_sum.clamp_min(1.0)), t_mx)
            max_sub_log_e = torch.logaddexp(max_sub_log_e, t_lse)

    log_z_shifted = torch.log1p(sum_non_max.clamp_min(0.0))
    mz_h, mz_l = _dd_add_f64_v80(*_dd_add_f64_v80(max_all, max_all_l, b_shift, z_m), z_ref[:, 0], z_ref_l[:, 0])
    log_z = (mz_h + mz_l) + log_z_shifted
    lk_h, lk_l = _dd_add_f64_v80(logits_k_h, logits_k_l, -max_all.unsqueeze(-1), -max_all_l.unsqueeze(-1))
    topk_logp = (lk_h + lk_l) - log_z_shifted.unsqueeze(-1)
    zk = torch.zeros_like(logits_k_h)
    tk_h, tk_l = _dd_add_f64_v80(*_dd_add_f64_v80(logits_k_h, logits_k_l, b_shift, zk), z_ref, z_ref_l)

    oth_pos = has_oth & (sum_oth > 0.0)
    log_sum_oth = torch.log1p(sum_oth_nm.clamp_min(0.0))
    argmax_in_k = (argmax_all.unsqueeze(1) == ids).any(dim=-1)
    tail_dom_lp = torch.log1p((-sum_topk_nm / (1.0 + sum_non_max)).clamp(min=-0.999999999999, max=0.0))
    od_h, od_l = _dd_add_f64_v80(safe_max_oth, safe_max_oth_l, -max_all, -max_all_l)
    tail_std_lp = (od_h + od_l) + log_sum_oth - log_z_shifted
    tail_logp = torch.where(
        oth_pos,
        torch.where(~argmax_in_k, tail_dom_lp, tail_std_lp),
        torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64),
    )
    q_top_sum = torch.where(torch.isfinite(topk_logp), torch.exp(topk_logp.clamp_max(0.0)), 0.0).sum(dim=-1)
    q_tail_p = torch.where(oth_pos, torch.exp(tail_logp.clamp_max(0.0)), torch.zeros_like(tail_logp))
    dist_valid = (
        w_fin
        & torch.isfinite(z_ref[:, 0])
        & (~ref_cancel)
        & torch.isfinite(log_z)
        & torch.isfinite(topk_logp).all(dim=-1)
        & (topk_logp <= 1.0e-12).all(dim=-1)
        & ((q_top_sum + q_tail_p - 1.0).abs() <= 1.0e-6)
        & (max_cancel_err <= 1.0e-3)
    )

    out: dict[str, Tensor] = {
        "topk_logits": tk_h + tk_l,
        "topk_logp": topk_logp,
        "tail_logp": tail_logp,
        "logz": log_z,
        "row_max": max_all,
        "row_max_lo": max_all_l,
        "log_z_shifted": log_z_shifted,
        "other_max": safe_max_oth,
        "other_max_lo": safe_max_oth_l,
        "log_sum_oth": log_sum_oth,
        "has_oth": oth_pos,
        "max_logit_cancellation_err": max_cancel_err,
        "max_exact_logit_err": max_exact_err,
        "has_dot_underflow": has_dot_uf,
        "distribution_valid": dist_valid,
    }
    if oth_dw_num is not None and oth_dw_abs is not None and max_sub_log_e is not None and w_anchor is not None:
        denom_o = sum_oth.clamp_min(1.0e-320).unsqueeze(-1)
        out["w_anchor"] = w_anchor
        out["other_dw"] = torch.where(oth_pos.unsqueeze(-1), oth_dw_num / denom_o, 0.0)
        out["other_dw_abs_mean"] = torch.where(oth_pos.unsqueeze(-1), oth_dw_abs / denom_o, 0.0)
        out["max_subnormal_fisher_log_energy"] = max_sub_log_e
    return out


@torch.no_grad()
def _eval_student_tiled_v80(
    head_cfg: dict[str, Any],
    common_seqs: Tensor,
    *,
    prompt_len: int,
    v_sh: int,
    v_s: int,
    step: int,
    max_branches: int,
    t_tiles: list[tuple[int, int, Tensor, Tensor]],
    t_lp_tl: Tensor,
    t_p_tl: Tensor,
    t_exact: bool,
    tgt: Tensor,
    t_tok_dd: tuple[Tensor, Tensor, Tensor],
    t_dd_ok: Tensor,
    dd_ops: dict[str, Any],
) -> dict[str, Any]:
    """Zero-[M, V_S] vocab-tiled student evaluation across ALL (V_S, V_sh) configs (fast & OTHER-prefix)."""
    fwd_h, dev = head_cfg["forward_hidden"], common_seqs.device
    w64 = head_cfg["lm_weight"].detach().to(device=dev, dtype=torch.float64)
    if w64.ndim != 2 or int(w64.shape[0]) != v_s:
        raise ValueError(f"Student lm_weight must be [V_S={v_s}, d], got {tuple(w64.shape)}")
    b_raw = head_cfg.get("lm_bias")
    b64 = b_raw.detach().to(device=dev, dtype=torch.float64) if b_raw is not None else None
    if b64 is not None and (b64.ndim != 1 or int(b64.shape[0]) != v_s):
        raise ValueError(f"Student lm_bias must be [V_S={v_s}], got {tuple(b64.shape)}")
    if not is_fake(w64) and not bool(torch.isfinite(w64).all().item()):
        raise ValueError("Evaluator received non-finite student lm_weight")
    if b64 is not None and not is_fake(b64) and not bool(torch.isfinite(b64).all().item()):
        raise ValueError("Evaluator received non-finite student lm_bias")
    b_hi, b_lo = _two_diff_f64_v80(b64, b64.amax()) if b64 is not None else (None, None)
    bias_fn, bsz, t_len = head_cfg.get("sparse_bias_fn"), int(common_seqs.shape[0]), int(common_seqs.shape[1])
    ans_len = t_len - prompt_len
    eps_ev, dist_ok_t = float(torch.finfo(torch.float64).eps), torch.ones((), device=dev, dtype=torch.bool)
    gamma_ev, eps2_ev = float(int(w64.shape[1]) + 1) * eps_ev, eps_ev * eps_ev

    def _tile_chunk(
        h2d: Tensor, st: int, en: int, r_tok: Tensor | None, r_bst: Tensor | None, *, track_err: bool = False
    ) -> tuple[Tensor, Tensor]:
        nonlocal dist_ok_t
        bh_sl = b_hi[st:en].unsqueeze(0) if b_hi is not None else None
        bl_sl = b_lo[st:en].unsqueeze(0) if b_lo is not None else None
        ch_h, ch_l, hw_abs, dot_raw, _ = _dd_dot_f64_v80(h2d, w64[st:en], bh_sl, bl_sl)
        err_ch = gamma_ev * hw_abs if track_err else None
        if bh_sl is not None and err_ch is not None:
            err_ch = err_ch + eps_ev * (dot_raw.abs() + bh_sl.abs())
        if r_tok is not None and r_bst is not None:
            tids = torch.arange(st, en, device=dev, dtype=torch.int64).unsqueeze(0)
            r_add = torch.where(tids == r_tok.unsqueeze(1), r_bst.unsqueeze(1), 0.0)
            if err_ch is not None:
                err_ch = err_ch + eps_ev * (ch_h.abs() + r_add.abs())
            ch_h, ch_l = _dd_add_f64_v80(ch_h, ch_l, r_add, torch.zeros_like(r_add))
        if err_ch is not None:
            dist_ok_t = dist_ok_t & (err_ch <= 1.0e-3).all()
        if not is_fake(ch_h) and not bool(torch.isfinite(ch_h).all().item()):
            raise ValueError("Evaluator received non-finite student logits")
        return ch_h, ch_l

    def _norm_2d(h2d: Tensor) -> tuple[Any, ...]:
        nonlocal dist_ok_t
        if not is_fake(h2d) and not bool(torch.isfinite(h2d).all().item()):
            raise ValueError("Evaluator received non-finite student hidden states")
        m_r = int(h2d.shape[0])
        r_tok, r_bst = bias_fn(h2d) if bias_fn is not None else (None, None)
        neg_r = torch.full((m_r,), -float("inf"), device=dev, dtype=torch.float64)
        z_r = torch.zeros((m_r,), device=dev, dtype=torch.float64)
        mx_h, mx_l, mt_h, mt_l = neg_r.clone(), z_r.clone(), neg_r.clone(), z_r.clone()
        amx = torch.zeros((m_r,), device=dev, dtype=torch.int64)
        for st in range(0, v_s, step):
            en = min(v_s, st + step)
            ch_h, ch_l = _tile_chunk(h2d, st, en, r_tok, r_bst, track_err=True)
            cm_h = ch_h.amax(dim=-1)
            cm_l, ci = torch.where(ch_h == cm_h.unsqueeze(-1), ch_l, -float("inf")).max(dim=-1)
            bt = (cm_h > mx_h) | ((cm_h == mx_h) & (cm_l > mx_l))
            mx_h, mx_l, amx = torch.where(bt, cm_h, mx_h), torch.where(bt, cm_l, mx_l), torch.where(bt, ci + st, amx)
            if en > v_sh:
                s0 = max(0, v_sh - st)
                th_s, tl_s = ch_h[:, s0:], ch_l[:, s0:]
                tm_h = th_s.amax(dim=-1)
                tm_l = torch.where(th_s == tm_h.unsqueeze(-1), tl_s, -float("inf")).amax(dim=-1)
                bt_t = (tm_h > mt_h) | ((tm_h == mt_h) & (tm_l > mt_l))
                mt_h, mt_l = torch.where(bt_t, tm_h, mt_h), torch.where(bt_t, tm_l, mt_l)
        s_nm, s_tl, s_sh_raw = z_r.clone(), z_r.clone(), z_r.clone()
        has_tl = torch.isfinite(mt_h)
        safe_mth, safe_mtl = torch.where(has_tl, mt_h, 0.0), torch.where(has_tl, mt_l, 0.0)
        for st in range(0, v_s, step):
            en = min(v_s, st + step)
            ch_h, ch_l = _tile_chunk(h2d, st, en, r_tok, r_bst)
            tids = torch.arange(st, en, device=dev, dtype=torch.int64).unsqueeze(0)
            zh, zl = _dd_add_f64_v80(ch_h, ch_l, -mx_h.unsqueeze(-1), -mx_l.unsqueeze(-1))
            dist_ok_t = dist_ok_t & torch.isfinite(zh).all()
            e_all = torch.exp((zh + zl).clamp_max(0.0))
            s_nm = s_nm + torch.where(tids == amx.unsqueeze(1), 0.0, e_all).sum(dim=-1)
            if st < v_sh:
                s_sh_raw = s_sh_raw + e_all[:, : min(en, v_sh) - st].sum(dim=-1)
            if en > v_sh:
                s0 = max(0, v_sh - st)
                tdh, tdl = _dd_add_f64_v80(ch_h[:, s0:], ch_l[:, s0:], -safe_mth.unsqueeze(-1), -safe_mtl.unsqueeze(-1))
                s_tl = s_tl + torch.where(has_tl.unsqueeze(-1), torch.exp((tdh + tdl).clamp_max(0.0)), 0.0).sum(dim=-1)
        lzs = torch.log1p(s_nm.clamp_min(0.0))
        ok_tl = has_tl & (s_tl > 0.0)
        th_tl, tl_tl = _dd_add_f64_v80(safe_mth, safe_mtl, -mx_h, -mx_l)
        lp_tl = torch.where(ok_tl, (th_tl + tl_tl) + torch.log(s_tl.clamp_min(1.0e-320)) - lzs, -float("inf"))
        p_sh = s_sh_raw / (1.0 + s_nm)
        use_dom_tl = has_tl & (p_sh < 0.5) & (lp_tl > -0.7)
        lp_tl = torch.where(use_dom_tl, torch.log1p(-p_sh.clamp(0.0, 0.5)), lp_tl)
        dd_th, dd_tl = _dd_add_f64_v80(th_tl, tl_tl, torch.log(s_tl.clamp_min(1.0e-320)), z_r)
        use_dd_tl = ok_tl & (~use_dom_tl)
        s_h, s_l, s_z = (
            torch.where(use_dd_tl, dd_th, lp_tl),
            torch.where(use_dd_tl, dd_tl, 0.0),
            torch.where(use_dd_tl, lzs, 0.0),
        )
        return mx_h, mx_l, lzs, lp_tl, (s_h, s_l, s_z), r_tok, r_bst

    d_mod = int(w64.shape[1])

    def _checked_fwd_h(inp_ids: Tensor) -> Tensor:
        h_out = fwd_h(inp_ids)
        exp_h = (int(inp_ids.shape[0]), int(inp_ids.shape[1]), d_mod)
        if h_out.ndim != 3 or tuple(int(d) for d in h_out.shape) != exp_h:
            raise ValueError(f"Student forward_hidden must return shape {exp_h}, got {tuple(h_out.shape)}")
        return h_out

    def _chk_kl_uf(lp_a: Tensor, lp_b: Tensor) -> Tensor:
        return (~_kl_subnormal_uf_f64_v80(lp_a, lp_b).any()) & (~_kl_subnormal_uf_f64_v80(lp_b, lp_a).any())

    def _pack_eval(
        fwd_s: Tensor, rev_s: Tensor, tv_s: Tensor, s_dd: tuple[Tensor, Tensor, Tensor], bid: Tensor, exact_f: bool
    ) -> dict[str, Any]:
        mc_tv, diff_ok = dd_ops["mc_tv"](s_dd, t_tok_dd)
        ok_all = dist_ok_t & t_dd_ok & diff_ok
        return {
            "fwd_seq": fwd_s.sum(dim=-1),
            "fwd_step": fwd_s.mean(dim=-1),
            "rev_seq": rev_s.sum(dim=-1),
            "rev_step": rev_s.mean(dim=-1),
            "tv_step": tv_s.mean(dim=-1),
            "mc_seq_tv": mc_tv,
            "per_seq_token_agreement": (bid == tgt).to(torch.float64).mean(dim=-1),
            "fwd_support_mismatch": (~torch.isfinite(fwd_s)).any(),
            "rev_support_mismatch": (~torch.isfinite(rev_s)).any(),
            "distribution_valid": ok_all,
            "exact_marginalized": exact_f and extract_bool_v80(ok_all, fake_default=True),
        }

    cond_prefix = common_seqs[:, prompt_len : t_len - 1]
    has_cond_other = False if (ans_len <= 1 or is_fake(cond_prefix)) else bool((cond_prefix >= v_sh).any().item())
    if not has_cond_other:
        inp = common_seqs.clone()
        inp[:, -1] = torch.where(inp[:, -1] < v_sh, inp[:, -1], torch.zeros_like(inp[:, -1]))
        h_sl = _checked_fwd_h(inp)[:, prompt_len - 1 : t_len - 1, :].to(torch.float64)
        h2d = h_sl.reshape(bsz * ans_len, int(h_sl.shape[-1]))
        mx_h, mx_l, lzs, s_lp_tl_flat, s_tl_dd, r_tok, r_bst = _norm_2d(h2d)
        s_lp_tl = s_lp_tl_flat.reshape(bsz, ans_len)
        s_p_tl = torch.where(torch.isfinite(s_lp_tl), torch.exp(s_lp_tl.clamp_max(0.0)), 0.0)
        fwd_step = _bregman_kl_term_f64_v80(t_p_tl, t_lp_tl, s_p_tl, s_lp_tl)
        rev_step = _bregman_kl_term_f64_v80(s_p_tl, s_lp_tl, t_p_tl, t_lp_tl)
        tv_step = 0.5 * _abs_prob_diff_f64_v80(t_p_tl, t_lp_tl, s_p_tl, s_lp_tl)
        dist_ok_t = dist_ok_t & _chk_kl_uf(t_lp_tl, s_lp_tl)
        s_tok_hi = torch.where(tgt == v_sh, s_tl_dd[0].reshape(bsz, ans_len), 0.0)
        s_tok_lo = torch.where(tgt == v_sh, s_tl_dd[1].reshape(bsz, ans_len), 0.0)
        s_tok_lz = torch.where(tgt == v_sh, s_tl_dd[2].reshape(bsz, ans_len), lzs.reshape(bsz, ans_len))
        best_p = torch.full((bsz, ans_len), -1.0, device=dev, dtype=torch.float64)
        best_id = torch.zeros((bsz, ans_len), device=dev, dtype=torch.int64)
        for st, en, t_lpt, t_pt in t_tiles:
            ch_h, ch_l = _tile_chunk(h2d, st, en, r_tok, r_bst)
            zh_t, zl_t = _dd_add_f64_v80(ch_h, ch_l, -mx_h.unsqueeze(-1), -mx_l.unsqueeze(-1))
            slp = ((zh_t + zl_t) - lzs.unsqueeze(-1)).reshape(bsz, ans_len, en - st)
            sp = torch.where(torch.isfinite(slp), torch.exp(slp.clamp_max(0.0)), 0.0)
            dist_ok_t = dist_ok_t & _chk_kl_uf(t_lpt, slp)
            fwd_step = fwd_step + _bregman_kl_term_f64_v80(t_pt, t_lpt, sp, slp).sum(-1)
            rev_step = rev_step + _bregman_kl_term_f64_v80(sp, slp, t_pt, t_lpt).sum(-1)
            tv_step = tv_step + 0.5 * _abs_prob_diff_f64_v80(t_pt, t_lpt, sp, slp).sum(-1)
            m_t = tgt.unsqueeze(-1) == torch.arange(st, en, device=dev, dtype=torch.int64).view(1, 1, -1)
            s_tok_hi = s_tok_hi + torch.where(m_t, zh_t.reshape(bsz, ans_len, en - st), 0.0).sum(-1)
            s_tok_lo = s_tok_lo + torch.where(m_t, zl_t.reshape(bsz, ans_len, en - st), 0.0).sum(-1)
            cp, ci = sp.max(dim=-1)
            bt = cp > best_p
            best_p, best_id = torch.where(bt, cp, best_p), torch.where(bt, ci + st, best_id)
        best_id = torch.where(s_p_tl > best_p, torch.full_like(best_id, v_sh), best_id)
        return _pack_eval(fwd_step, rev_step, tv_step, (s_tok_hi, s_tok_lo, s_tok_lz), best_id, t_exact)

    # Slow path (OTHER in conditioning prefix): tile-streamed exact forward filter (ZERO [*, V_sh] or [*, V_S]!).
    n_priv, s_exact = max(0, v_s - v_sh), True
    priv_ids = torch.arange(v_sh, v_sh + n_priv, device=dev, dtype=torch.int64)
    z_ba = torch.zeros((bsz, ans_len), device=dev, dtype=torch.float64)
    fwd_step, rev_step, tv_step = z_ba.clone(), z_ba.clone(), z_ba.clone()
    s_tok_lo, s_tok_lz = z_ba.clone(), z_ba.clone()
    s_tok_hi = torch.full((bsz, ans_len), -float("inf"), device=dev, dtype=torch.float64)
    best_id = torch.zeros((bsz, ans_len), device=dev, dtype=torch.int64)

    def _accum_one(b_i: int, s_i: int, h_st: Tensor | None, lw_pair: Any, norm_tup: Any) -> None:
        nonlocal dist_ok_t
        tgt_id = int(tgt[b_i, s_i].item())
        z0_s = torch.zeros((), device=dev, dtype=torch.float64)
        th_acc, tl_acc, tz_acc = torch.full((), -float("inf"), device=dev, dtype=torch.float64), z0_s, z0_s
        if h_st is None or lw_pair is None or norm_tup is None:
            s_lptl = th_acc
            s_tiles_lp = [
                torch.full((en - st,), -float("inf"), device=dev, dtype=torch.float64) for st, en, _, _ in t_tiles
            ]
        else:
            lw_h, lw_l = lw_pair
            log_w = lw_h + lw_l
            mx_h, mx_l, lzs, lp_tl, (tl_h, tl_l, tl_z), r_tok, r_bst = norm_tup
            s_lptl = dd_ops["lse_f64"](log_w + lp_tl)
            s_tiles_lp = []
            for st, en, _, _ in t_tiles:
                ch_h, ch_l = _tile_chunk(h_st, st, en, r_tok, r_bst)
                zh, zl = _dd_add_f64_v80(ch_h, ch_l, -mx_h.unsqueeze(-1), -mx_l.unsqueeze(-1))
                s_tiles_lp.append(dd_ops["lse_f64"](log_w.unsqueeze(-1) + ((zh + zl) - lzs.unsqueeze(-1))))
            s_tiles_lp, s_lptl = _refine_dom_step_logp_f64_v80(s_tiles_lp, s_lptl)
            if tgt_id < v_sh or not bool((s_lptl > -0.7).item()):
                if tgt_id < v_sh:
                    cg_h, cg_l = _tile_chunk(h_st, tgt_id, tgt_id + 1, r_tok, r_bst)
                    zh_g, zl_g = _dd_add_f64_v80(cg_h[:, 0], cg_l[:, 0], -mx_h, -mx_l)
                    lz_g = lzs
                else:
                    zh_g, zl_g, lz_g = tl_h, tl_l, tl_z
                if bool((lz_g == lz_g[0]).all().item()):
                    th_acc, tl_acc = dd_ops["lse_1d"](*_dd_add_f64_v80(lw_h, lw_l, zh_g, zl_g))
                    tz_acc = lz_g[0]
                else:
                    dist_ok_t = dist_ok_t & ((lz_g == 0.0) | (8.0 * eps2_ev * zh_g.abs() <= 1.0e-9)).all()
                    bh, bl = _dd_add_f64_v80(zh_g, zl_g, -lz_g, torch.zeros_like(lz_g))
                    th_acc, tl_acc = dd_ops["lse_1d"](*_dd_add_f64_v80(lw_h, lw_l, bh, bl))
            else:
                th_acc = s_lptl
        s_ptl = torch.where(torch.isfinite(s_lptl), torch.exp(s_lptl.clamp_max(0.0)), 0.0)
        dist_ok_t = dist_ok_t & _chk_kl_uf(t_lp_tl[b_i, s_i], s_lptl)
        f_acc = _bregman_kl_term_f64_v80(t_p_tl[b_i, s_i], t_lp_tl[b_i, s_i], s_ptl, s_lptl)
        r_acc = _bregman_kl_term_f64_v80(s_ptl, s_lptl, t_p_tl[b_i, s_i], t_lp_tl[b_i, s_i])
        tv_acc = 0.5 * _abs_prob_diff_f64_v80(t_p_tl[b_i, s_i], t_lp_tl[b_i, s_i], s_ptl, s_lptl)
        bp, bid = torch.full((), -1.0, device=dev, dtype=torch.float64), torch.zeros((), device=dev, dtype=torch.int64)
        for (st, _en, t_lpt, t_pt), s_lp_t in zip(t_tiles, s_tiles_lp, strict=True):
            s_p_t = torch.where(torch.isfinite(s_lp_t), torch.exp(s_lp_t.clamp_max(0.0)), 0.0)
            dist_ok_t = dist_ok_t & _chk_kl_uf(t_lpt[b_i, s_i], s_lp_t)
            f_acc = f_acc + _bregman_kl_term_f64_v80(t_pt[b_i, s_i], t_lpt[b_i, s_i], s_p_t, s_lp_t).sum()
            r_acc = r_acc + _bregman_kl_term_f64_v80(s_p_t, s_lp_t, t_pt[b_i, s_i], t_lpt[b_i, s_i]).sum()
            tv_acc = tv_acc + 0.5 * _abs_prob_diff_f64_v80(t_pt[b_i, s_i], t_lpt[b_i, s_i], s_p_t, s_lp_t).sum()
            cp, ci = s_p_t.max(dim=0)
            if bool((cp > bp).item()):
                bp, bid = cp, ci + st
        if bool((s_ptl > bp).item()):
            bid = torch.full((), v_sh, device=dev, dtype=torch.int64)
        fwd_step[b_i, s_i], rev_step[b_i, s_i], tv_step[b_i, s_i] = f_acc, r_acc, tv_acc
        s_tok_hi[b_i, s_i], s_tok_lo[b_i, s_i], s_tok_lz[b_i, s_i], best_id[b_i, s_i] = th_acc, tl_acc, tz_acc, bid

    for b_idx in range(bsz):
        seq_b = common_seqs[b_idx]
        if not bool((seq_b[prompt_len : t_len - 1] >= v_sh).any().item()):
            inp_b = seq_b.clone().unsqueeze(0)
            inp_b[:, -1] = torch.where(inp_b[:, -1] < v_sh, inp_b[:, -1], torch.zeros_like(inp_b[:, -1]))
            hb = _checked_fwd_h(inp_b)[0, prompt_len - 1 : t_len - 1, :].to(torch.float64)
            z_w = torch.zeros((1,), device=dev, dtype=torch.float64)
            for s_i in range(ans_len):
                hs = hb[s_i : s_i + 1]
                _accum_one(b_idx, s_i, hs, (z_w, z_w), _norm_2d(hs))
            continue
        hist = seq_b[:prompt_len].unsqueeze(0)
        z1_w = torch.zeros((1,), device=dev, dtype=torch.float64)
        lw_hi, lw_lo, lw_abs, alive = z1_w.clone(), z1_w.clone(), z1_w.clone(), True
        for s_i in range(ans_len):
            if not alive:
                _accum_one(b_idx, s_i, None, None, None)
                continue
            h_st = _checked_fwd_h(hist)[:, -1, :].to(torch.float64)
            nt = _norm_2d(h_st)
            _accum_one(b_idx, s_i, h_st, (lw_hi, lw_lo), nt)
            if s_i == ans_len - 1:
                break
            mx_h, mx_l, lzs, _, _, r_tok, r_bst = nt
            obs_c = int(seq_b[prompt_len + s_i].item())
            if obs_c < v_sh:
                co_h, co_l = _tile_chunk(h_st, obs_c, obs_c + 1, r_tok, r_bst)
                zh_o, zl_o = _dd_add_f64_v80(co_h[:, 0], co_l[:, 0], -mx_h, -mx_l)
                nh, nl, n_abs = dd_ops["post_step"](lw_hi, lw_lo, lw_abs, zh_o, zl_o, lzs)
                hist = torch.cat([hist, torch.full((int(hist.shape[0]), 1), obs_c, device=dev, dtype=torch.int64)], 1)
            else:
                if n_priv == 0:
                    alive = False
                    continue
                k_cur = int(hist.shape[0])
                zh_p = torch.empty((k_cur, n_priv), device=dev, dtype=torch.float64)
                zl_p = torch.empty_like(zh_p)
                for st in range(v_sh, v_s, step):
                    en = min(v_s, st + step)
                    cp_h, cp_l = _tile_chunk(h_st, st, en, r_tok, r_bst)
                    zh_p[:, st - v_sh : en - v_sh], zl_p[:, st - v_sh : en - v_sh] = _dd_add_f64_v80(
                        cp_h, cp_l, -mx_h.unsqueeze(-1), -mx_l.unsqueeze(-1)
                    )
                nh, nl, n_abs = dd_ops["post_step"](
                    lw_hi.unsqueeze(-1).expand_as(zh_p),
                    lw_lo.unsqueeze(-1).expand_as(zh_p),
                    lw_abs.unsqueeze(-1).expand_as(zh_p),
                    zh_p,
                    zl_p,
                    lzs.repeat_interleave(n_priv),
                )
                hist = torch.cat([hist.repeat_interleave(n_priv, dim=0), priv_ids.repeat(k_cur).unsqueeze(1)], dim=1)
            if not bool(torch.isfinite(nh).any().item()):
                dist_ok_t, alive = torch.zeros((), device=dev, dtype=torch.bool), False
                continue
            if int(nh.shape[0]) > max_branches:
                s_exact = False
                _, top_idx = torch.topk(nh + nl, k=max_branches, dim=0)
                nh, nl, n_abs = nh.index_select(0, top_idx), nl.index_select(0, top_idx), n_abs.index_select(0, top_idx)
                hist = hist.index_select(0, top_idx)
            lw_hi, lw_lo, lw_abs, step_ok = dd_ops["post_renorm"](nh, nl, n_abs)
            dist_ok_t = dist_ok_t & step_ok

    return _pack_eval(fwd_step, rev_step, tv_step, (s_tok_hi, s_tok_lo, s_tok_lz), best_id, t_exact and s_exact)
