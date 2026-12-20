# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Diagnostic Probe 1 — Streaming Pure-GPU Attention Anatomy (§1.4, §2.3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import (
    _DEFAULT_ANATOMY_WINDOWS,
    _no_autocast_ctx,
    _validate_int_strict,
    compute_doc_starts_device_v80,
)


@dataclass
class AttentionAnatomyReportV80:
    """Per-(layer/group/head) streaming attention anatomy tensors on device."""

    windows: tuple[int, ...]
    sink_tokens: int
    local_mass: Tensor            # [H_kv, G_rep, n_win] FP64
    sink_mass: Tensor             # [H_kv, G_rep, n_win] FP64
    remote_mass: Tensor           # [H_kv, G_rep, n_win] FP64
    entropy: Tensor               # [H_kv, G_rep] FP64
    normalized_entropy: Tensor    # [H_kv, G_rep] FP64
    remote_copy_mass: Tensor      # [H_kv, G_rep] FP64
    remote_copy_score: Tensor     # [H_kv, G_rep] FP64
    induction_score: Tensor       # [H_kv, G_rep] FP64
    remote_logit_range: Tensor    # [H_kv, G_rep] FP64
    answer_source_margin: Tensor  # [H_kv, G_rep] FP64
    group_max_remote_copy: Tensor  # [H_kv] FP64
    group_max_remote_mass: Tensor  # [H_kv, n_win] FP64
    layer_max_remote_copy: Tensor  # [] FP64


def _resolve_optional_bool_mask(
    mask: Tensor | None,
    bsz: int,
    t_len: int,
    dev: torch.device,
    name: str,
    *,
    default_ones: bool = False,
) -> Tensor:
    if mask is not None:
        if tuple(mask.shape) != (bsz, t_len) or mask.device != dev:
            raise ValueError(f"{name} shape/device mismatch")
        return mask.to(dtype=torch.bool)
    if default_ones:
        return torch.ones((bsz, t_len), device=dev, dtype=torch.bool)
    return torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)


def gpu_attention_anatomy_probe_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    *,
    windows: Sequence[int] = _DEFAULT_ANATOMY_WINDOWS,
    sink_tokens: int = 4,
    doc_ids: Tensor | None = None,
    answer_source_mask: Tensor | None = None,
    distractor_mask: Tensor | None = None,
    induction_mask: Tensor | None = None,
    induction_control_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
    query_tile: int = 64,
    key_tile: int = 128,
) -> AttentionAnatomyReportV80:
    """Exact streaming tiled attention anatomy probe (§1.4, §2.3: ZERO ``[B, H, T, T]`` alloc, future-NaN isolated).

    Computes exact §1.4 definitions on device without ever materializing an ``O(T^2)`` matrix:
    - ``remote_copy_mass = E_t[sum_{j in C_t ∩ R_t} p_{tj}]`` (strictly excluding sinks and local window)
    - ``remote_copy_score = E_t[sum_{j in C_t ∩ R_t} p_{tj} - (|C_t ∩ R_t| / |R_t|) * sum_{j in R_t} p_{tj}]``
    - ``induction_score = E_t[sum_{j in I_t} p_{tj} - sum_{j in I_t^shuffled} p_{tj}]``
    - ``remote_logit_range`` uses the exact same reference remote set ``R_t`` (``w_ref = win_tup[0]``).
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, H, D] q and k, got {tuple(q.shape)}, {tuple(k.shape)}")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if int(k.size(0)) != bsz or int(k.size(1)) != t_len or int(k.size(3)) != d_k or h_q % h_kv != 0:
        raise ValueError("Incompatible q/k geometry for anatomy probe")
    if q.device != k.device:
        raise ValueError(f"Device mismatch q={q.device} vs k={k.device}")
    win_tup = tuple(_validate_int_strict(w, "window", min_val=1) for w in windows)
    if not win_tup:
        raise ValueError("windows must be nonempty")
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    q_chk_raw = _validate_int_strict(query_tile, "query_tile", min_val=1)
    k_chk_raw = _validate_int_strict(key_tile, "key_tile", min_val=1)
    q_chk = min(q_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    k_chk = min(k_chk_raw, max(1, t_len - 1)) if t_len > 1 else 1
    n_win = len(win_tup)
    g_rep = h_q // h_kv
    dev = q.device
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=torch.float64).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=torch.float64)
        q_fin = torch.isfinite(q_w).all(dim=-1)
        k_fin = torch.isfinite(k_w).all(dim=-1)
        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_safe = torch.where(torch.isfinite(k_w), k_w, torch.zeros_like(k_w))

        ans_m = _resolve_optional_bool_mask(answer_source_mask, bsz, t_len, dev, "answer_source_mask")
        dist_m = _resolve_optional_bool_mask(distractor_mask, bsz, t_len, dev, "distractor_mask")
        ind_m = _resolve_optional_bool_mask(induction_mask, bsz, t_len, dev, "induction_mask")
        has_ind_ctrl = induction_control_mask is not None
        ind_ctrl_m = _resolve_optional_bool_mask(induction_control_mask, bsz, t_len, dev, "induction_control_mask")
        q_sel_all = _resolve_optional_bool_mask(query_mask, bsz, t_len, dev, "query_mask", default_ones=True)

        acc_local = torch.zeros((h_kv, g_rep, n_win), device=dev, dtype=torch.float64)
        acc_sink = torch.zeros((h_kv, g_rep, n_win), device=dev, dtype=torch.float64)
        acc_remote = torch.zeros((h_kv, g_rep, n_win), device=dev, dtype=torch.float64)
        acc_ent = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_nent = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_rcopy_m = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_rcopy_s = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_ind = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_rrange = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_margin = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_qcnt = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)
        acc_mcnt = torch.zeros((h_kv, g_rep), device=dev, dtype=torch.float64)

        ref_w = win_tup[0]

        for q0 in range(0, t_len, q_chk):
            q1 = min(t_len, q0 + q_chk)
            ql = q1 - q0
            q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
            ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
            q_sub = q_safe[:, :, :, q0:q1, :]
            q_ok = q_fin[:, :, :, q0:q1] & q_sel_all[:, q0:q1].view(bsz, 1, 1, ql)

            m_cur = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=torch.float64)
            z_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=torch.float64)
            j_cur = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=torch.float64)
            m_loc = [torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64) for _ in range(n_win)]
            m_snk = [torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64) for _ in range(n_win)]
            m_rem = [torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64) for _ in range(n_win)]
            m_rcopy = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            m_rem_ref = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            cnt_ans_rem = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            cnt_rem_ref = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            m_ind = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            m_ind_ctrl = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            cnt_ind = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)
            rem_smax = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=torch.float64)
            rem_smin = torch.full((bsz, h_kv, g_rep, ql), float("inf"), device=dev, dtype=torch.float64)
            ans_smax = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=torch.float64)
            dist_smax = torch.full((bsz, h_kv, g_rep, ql), float("-inf"), device=dev, dtype=torch.float64)
            vis_cnt = torch.zeros((bsz, h_kv, g_rep, ql), device=dev, dtype=torch.float64)

            for k0 in range(0, q1, k_chk):
                k1 = min(q1, k0 + k_chk)
                kl = k1 - k0
                k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, kl)
                k_sub = k_safe[:, :, k0:k1, :].unsqueeze(2)
                kf_sub = k_fin[:, :, k0:k1].view(bsz, h_kv, 1, 1, kl)
                valid = (k_pos >= ss_q) & (k_pos <= q_pos) & kf_sub
                valid_g = valid.expand(bsz, h_kv, g_rep, ql, kl)

                scores = torch.einsum("bhgqd,bhgkd->bhgqk", q_sub, k_sub.expand(-1, -1, g_rep, -1, -1)) * inv_sqrt_d
                s_valid = valid_g & torch.isfinite(scores)
                s_neg = torch.where(s_valid, scores, torch.full_like(scores, float("-inf")))
                has_any = s_valid.any(dim=-1, keepdim=True)
                m_blk = s_neg.amax(dim=-1, keepdim=True)
                has_cur = z_cur > 0.0
                m_new = torch.where(has_cur & has_any, torch.maximum(m_cur, m_blk), torch.where(has_any, m_blk, m_cur))
                m_new_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                a_scale = torch.where(has_cur, torch.exp(m_cur - m_new_safe), torch.zeros_like(m_cur))
                w_blk = torch.where(s_valid, torch.exp(s_neg - m_new_safe), torch.zeros_like(scores))
                s_zero = torch.where(s_valid, scores, torch.zeros_like(scores))

                z_cur = a_scale * z_cur + w_blk.sum(dim=-1, keepdim=True)
                j_cur = a_scale * j_cur + (w_blk * s_zero).sum(dim=-1, keepdim=True)
                m_cur = m_new_safe
                a_sq = a_scale.squeeze(-1)

                lag = q_pos - k_pos
                is_sink_raw = (k_pos >= ss_q) & (k_pos < (ss_q + s_tok)) & (k_pos <= q_pos)
                for wi, w_val in enumerate(win_tup):
                    is_loc = s_valid & (lag < w_val)
                    is_snk = s_valid & (~is_loc) & is_sink_raw
                    is_rem = s_valid & (~is_loc) & (~is_snk)
                    m_loc[wi] = a_sq * m_loc[wi] + torch.where(is_loc, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                    m_snk[wi] = a_sq * m_snk[wi] + torch.where(is_snk, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                    m_rem[wi] = a_sq * m_rem[wi] + torch.where(is_rem, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)

                is_rem_ref = s_valid & (lag >= ref_w) & (~is_sink_raw)
                ans_k = ans_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                dist_k = dist_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                ind_k = ind_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                ind_ctrl_k = ind_ctrl_m[:, k0:k1].view(bsz, 1, 1, 1, kl)
                is_ans_rem = is_rem_ref & ans_k
                is_ind_v = s_valid & ind_k
                is_ind_cv = s_valid & ind_ctrl_k

                m_rcopy = a_sq * m_rcopy + torch.where(is_ans_rem, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                m_rem_ref = a_sq * m_rem_ref + torch.where(is_rem_ref, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                cnt_ans_rem = cnt_ans_rem + is_ans_rem.to(dtype=torch.float64).sum(dim=-1)
                cnt_rem_ref = cnt_rem_ref + is_rem_ref.to(dtype=torch.float64).sum(dim=-1)
                m_ind = a_sq * m_ind + torch.where(is_ind_v, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                m_ind_ctrl = a_sq * m_ind_ctrl + torch.where(is_ind_cv, w_blk, torch.zeros_like(w_blk)).sum(dim=-1)
                cnt_ind = cnt_ind + is_ind_v.to(dtype=torch.float64).sum(dim=-1)

                neg_inf = torch.full_like(scores, float("-inf"))
                pos_inf = torch.full_like(scores, float("inf"))
                rem_smax = torch.maximum(rem_smax, torch.where(is_rem_ref, scores, neg_inf).amax(dim=-1))
                rem_smin = torch.minimum(rem_smin, torch.where(is_rem_ref, scores, pos_inf).amin(dim=-1))
                ans_smax = torch.maximum(ans_smax, torch.where(s_valid & ans_k, scores, neg_inf).amax(dim=-1))
                dist_smax = torch.maximum(dist_smax, torch.where(s_valid & dist_k, scores, neg_inf).amax(dim=-1))
                vis_cnt = vis_cnt + s_valid.to(dtype=torch.float64).sum(dim=-1)

            z_sq = z_cur.squeeze(-1)
            j_sq = j_cur.squeeze(-1)
            m_sq = m_cur.squeeze(-1)
            row_ok = q_ok & (z_sq > 0.0) & torch.isfinite(z_sq)
            z_safe = torch.where(row_ok, z_sq, torch.ones_like(z_sq))
            rf = row_ok.to(dtype=torch.float64)

            ent_q = torch.where(
                row_ok, (m_sq + torch.log(z_safe) - j_sq / z_safe).clamp_min(0.0), torch.zeros_like(z_sq)
            )
            log_v = torch.log(vis_cnt.clamp_min(2.0))
            nent_q = torch.where(row_ok & (vis_cnt > 1.0), ent_q / log_v, torch.zeros_like(ent_q))
            rcopy_q = torch.where(row_ok, m_rcopy / z_safe, torch.zeros_like(z_sq))
            bg_copy_q = torch.where(
                row_ok & (cnt_rem_ref > 0.0),
                (cnt_ans_rem / cnt_rem_ref.clamp_min(1.0)) * (m_rem_ref / z_safe),
                torch.zeros_like(z_sq),
            )
            rcopy_score_q = torch.where(row_ok, rcopy_q - bg_copy_q, torch.zeros_like(z_sq))
            if has_ind_ctrl:
                ind_q = torch.where(row_ok, (m_ind - m_ind_ctrl) / z_safe, torch.zeros_like(z_sq))
            else:
                ind_q = torch.where(
                    row_ok & (vis_cnt > 0.0),
                    (m_ind / z_safe) - (cnt_ind / vis_cnt.clamp_min(1.0)),
                    torch.zeros_like(z_sq),
                )
            has_rem_r = row_ok & torch.isfinite(rem_smax) & torch.isfinite(rem_smin)
            rrange_q = torch.where(has_rem_r, (rem_smax - rem_smin).clamp_min(0.0), torch.zeros_like(z_sq))

            has_m = row_ok & torch.isfinite(ans_smax) & torch.isfinite(dist_smax)
            margin_q = torch.where(has_m, ans_smax - dist_smax, torch.zeros_like(z_sq))

            for wi in range(n_win):
                acc_local[:, :, wi] += torch.where(row_ok, m_loc[wi] / z_safe, torch.zeros_like(z_sq)).sum(dim=(0, 3))
                acc_sink[:, :, wi] += torch.where(row_ok, m_snk[wi] / z_safe, torch.zeros_like(z_sq)).sum(dim=(0, 3))
                acc_remote[:, :, wi] += torch.where(row_ok, m_rem[wi] / z_safe, torch.zeros_like(z_sq)).sum(dim=(0, 3))

            acc_ent += ent_q.sum(dim=(0, 3))
            acc_nent += nent_q.sum(dim=(0, 3))
            acc_rcopy_m += rcopy_q.sum(dim=(0, 3))
            acc_rcopy_s += rcopy_score_q.sum(dim=(0, 3))
            acc_ind += ind_q.sum(dim=(0, 3))
            acc_rrange += rrange_q.sum(dim=(0, 3))
            acc_margin += margin_q.sum(dim=(0, 3))
            acc_qcnt += rf.sum(dim=(0, 3))
            acc_mcnt += has_m.to(dtype=torch.float64).sum(dim=(0, 3))

        q_den = acc_qcnt.clamp_min(1.0)
        m_den = acc_mcnt.clamp_min(1.0)
        loc_out = acc_local / q_den.unsqueeze(-1)
        snk_out = acc_sink / q_den.unsqueeze(-1)
        rem_out = acc_remote / q_den.unsqueeze(-1)
        ent_out = acc_ent / q_den
        nent_out = acc_nent / q_den
        rcm_out = acc_rcopy_m / q_den
        rcs_out = acc_rcopy_s / q_den
        ind_out = acc_ind / q_den
        rrg_out = acc_rrange / q_den
        mrg_out = acc_margin / m_den
        grp_rc = rcs_out.amax(dim=1)
        grp_rm = rem_out.amax(dim=1)
        lyr_rc = grp_rc.amax()

        return AttentionAnatomyReportV80(
            windows=win_tup,
            sink_tokens=s_tok,
            local_mass=loc_out,
            sink_mass=snk_out,
            remote_mass=rem_out,
            entropy=ent_out,
            normalized_entropy=nent_out,
            remote_copy_mass=rcm_out,
            remote_copy_score=rcs_out,
            induction_score=ind_out,
            remote_logit_range=rrg_out,
            answer_source_margin=mrg_out,
            group_max_remote_copy=grp_rc,
            group_max_remote_mass=grp_rm,
            layer_max_remote_copy=lyr_rc,
        )
