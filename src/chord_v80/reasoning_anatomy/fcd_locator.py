# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1: Batched dual-prefix FP64 KL/margin scoring and batch-invariant dyadic+binary FCD locator."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.reasoning_anatomy.gsm8k_parser import (  # noqa: F401
    EosTokenSpecV80,
    classify_token_roles_v80,
    extract_gsm8k_answer_v80,
    max_ngram_repeat_v80,
    normalize_eos_token_ids_v80,
    normalize_numeric_answer_v80,
    resolve_prob_initial_think_depth_v80,
    strip_terminal_eos_ids_v80,
    summarize_role_stratified_metrics_v80,
    truncate_at_first_eos_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import (
    effective_vocab_chunk_v80,
    eval_vocab_logits_on_ids_f64_v80,
    iter_vocab_logit_chunks_v80,
)

_ORIG_GENERATE_BATCHED = StatefulHybridDecoderV80.generate_batched
_F64_MAX_V80 = float(torch.finfo(torch.float64).max)
_SUB_SH_V80 = 600.0 * math.log(2.0)


def _bregman_g_v80(xc: Tensor) -> Tensor:
    p = 1.0 + xc * (1.0 / 3.0 + xc * (1.0 / 12.0 + xc * (1.0 / 60.0 + xc * (
        1.0 / 360.0 + xc * (1.0 / 2520.0 + xc * (1.0 / 20160.0 + xc * (1.0 / 181440.0)))
    ))))
    return torch.where(xc.abs() <= 0.05, (0.5 * xc * xc) * p, torch.expm1(xc) - xc)


def _two_diff_f64_v80(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    s = a - b
    v = s - a
    return s, torch.where(torch.isfinite(s), (a - (s - v)) - (b + v), torch.zeros_like(s))


def _finish_kl_v80(
    kl_b: Tensor, sub_s: Tensor, big_s: Tensor, ki: Tensor, kf: Tensor, rh: Tensor, rl: Tensor, z_sum: Tensor
) -> Tensor:
    kl_f, z_s = kl_b + sub_s * (2.0**-600), z_sum.clamp_min(1e-300)
    q_b = big_s / z_s
    exc = ((ki + kf) / z_s) * _F64_MAX_V80 + ((rh / z_s) + (rl / z_s)) * (2.0**34) + kl_f
    return torch.where(
        q_b >= (0.5 * _F64_MAX_V80 * (2.0**-34)),
        _F64_MAX_V80 + exc,
        kl_f + torch.where(big_s > 0.0, q_b * (2.0**34), torch.zeros_like(kl_f)),
    )


def _tile_top2_smallest_id(z_s: Tensor, ids_s: Tensor, v_sz: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact deterministic smallest-ID top-1 and top-2 within a vocab tile (ZERO ``torch.topk``)."""
    m_tot, dev = int(z_s.shape[0]), z_s.device
    v_fill = torch.full((1, int(z_s.shape[1])), int(v_sz), device=dev, dtype=torch.int64)
    v1 = z_s.amax(dim=-1)
    i1 = torch.where(z_s == v1.unsqueeze(-1), ids_s.unsqueeze(0), v_fill).amin(dim=-1)
    z_wo1 = torch.where(ids_s.unsqueeze(0) != i1.unsqueeze(-1), z_s, torch.full_like(z_s, -torch.inf))
    v2 = z_wo1.amax(dim=-1)
    i2 = torch.where(
        torch.isfinite(v2),
        torch.where(z_wo1 == v2.unsqueeze(-1), ids_s.unsqueeze(0), v_fill).amin(dim=-1),
        torch.full((m_tot,), int(v_sz), device=dev, dtype=torch.int64),
    )
    return v1, i1, v2, i2


def _merge_top2_candidate(
    v1: Tensor, i1: Tensor, v2: Tensor, i2: Tensor, cv: Tensor, ci: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Insert one ``(cv, ci)`` candidate into running deterministic smallest-ID top-2."""
    is_new = ci != i1
    beat1 = is_new & ((cv > v1) | ((cv == v1) & (ci < i1)))
    beat2 = is_new & (~beat1) & (ci != i2) & ((cv > v2) | ((cv == v2) & (ci < i2)))
    nv2 = torch.where(beat1, v1, torch.where(beat2, cv, v2))
    ni2 = torch.where(beat1, i1, torch.where(beat2, ci, i2))
    nv1 = torch.where(beat1, cv, v1)
    ni1 = torch.where(beat1, ci, i1)
    return nv1, ni1, nv2, ni2


def _accum_kl_dir_v80(
    lp: Tensor, lq: Tensor, x: Tensor, dp_s: Tensor, p_num: Tensor, p: Tensor, q: Tensor,
    zq: Tensor, zq_max: Tensor, lse_q: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Shift/chunk-invariant Bregman KL with exact near-M overflow split & 2^600-scaled subnormal sum."""
    z0, p_norm = torch.zeros_like(p), p >= 1e-307
    x_ok = p_norm & torch.isfinite(x) & (x.abs() <= 16.0)
    tiny_x = x_ok & (x.abs() <= 1e-100)
    xs = torch.where(tiny_x, x * (2.0**300), z0)
    b_tiny = torch.where(tiny_x, p * (0.5 * xs * xs), z0)
    kl_sm = torch.where(x_ok & (~tiny_x), p * _bregman_g_v80(x.clamp(-16.0, 16.0)), z0)
    use_f = p_norm & (~x_ok) & ((~torch.isfinite(lq)) | (lq.abs() > 1e150))
    d_q = 0.25 * zq_max.unsqueeze(-1) - 0.25 * zq
    kl_lg_fin = torch.where(p_norm, p * (lp - lq) - p + q, z0)
    kl_lg_fac = p * (lp + lse_q.unsqueeze(-1)) - p + q
    sub_m = (~p_norm) & torch.isfinite(lp) & torch.isfinite(zq) & torch.isfinite(zq_max.unsqueeze(-1))
    x_sub = torch.where(torch.isfinite(x), x, torch.full_like(x, -100.0))
    g_mid = _bregman_g_v80(x_sub.clamp(-40.0, 40.0))
    s_mid = sub_m & (x_sub >= -40.0) & (x_sub <= 40.0) & (g_mid > 0.0)
    b_mid = torch.where(
        s_mid,
        torch.exp((lp + torch.log(torch.where(s_mid, g_mid, torch.ones_like(g_mid))) + _SUB_SH_V80).clamp_max(709.78)),
        z0,
    )
    d_q_sub = d_q + 0.25 * (lp + lse_q.unsqueeze(-1))
    s_lo = sub_m & (x_sub < -40.0) & ((d_q_sub - 0.25) > 0.0)
    log_lo = lp + torch.log(torch.where(s_lo, d_q_sub - 0.25, torch.ones_like(d_q_sub))) + math.log(4.0) + _SUB_SH_V80
    b_lo = torch.where(s_lo, torch.exp(log_lo.clamp_max(709.78)), z0)
    s_hi_all, q_norm = (sub_m & (x_sub > 40.0)) | ((~p_norm) & (lp == -torch.inf)), q >= 1e-307
    b_hi = torch.where(s_hi_all & (~q_norm) & torch.isfinite(lq), torch.exp((lq + _SUB_SH_V80).clamp_max(709.78)), z0)
    kl_sub = torch.where(s_hi_all & q_norm, q, z0)
    kl_term = torch.where(x_ok, kl_sm, torch.where(use_f, kl_lg_fac, torch.where(p_norm, kl_lg_fin, kl_sub)))
    b_sum = torch.where(use_f, p_num * (d_q * (2.0**-32)), z0).sum(dim=-1)
    q_sh = torch.where(zq_max >= 0.0, 0.25 * (zq_max - _F64_MAX_V80), 0.25 * zq_max - 0.25 * _F64_MAX_V80).unsqueeze(-1)
    d_use = q_sh - 0.25 * zq
    k_i = torch.where(use_f, torch.round(d_use / (0.25 * _F64_MAX_V80)), torch.full_like(p, -1.0))
    r_p1 = q_sh - 0.25 * (zq + _F64_MAX_V80)
    r_i = torch.where(use_f, torch.where(k_i > 0.5, r_p1, torch.where(k_i < -0.5, d_q, d_use)), z0)
    is_u = dp_s.abs() <= 1e-3
    em1 = torch.where(is_u, torch.expm1(dp_s.clamp(-1e-3, 0.0)), z0)
    dki = torch.where(is_u, k_i, z0).sum(dim=-1)
    dkf = torch.where(is_u, k_i * em1, p_num * k_i).sum(dim=-1)
    r_term, is_rh = p_num * (r_i * (2.0**-32)), r_i.abs() >= 1e300
    drh, drl = torch.where(is_rh, r_term, z0).sum(dim=-1), torch.where(~is_rh, r_term, z0).sum(dim=-1)
    return kl_term.sum(dim=-1), b_sum, dki, dkf, drh, drl, (b_mid + b_lo + b_hi + b_tiny).sum(dim=-1)


@torch.no_grad()
def score_dual_prefix_v80(
    teacher_decoder: StatefulHybridDecoderV80, student_decoder: StatefulHybridDecoderV80, seq_ids: Tensor,
    *, attention_mask: Tensor | None = None, vocab_chunk_size: int = 16384,
) -> dict[str, Tensor]:
    """Score Teacher ``T`` & Student ``S`` on ``[B, T]`` in strict ``C < V`` FP64 tiles (deterministic ties)."""
    if seq_ids.ndim != 2 or int(seq_ids.shape[1]) < 2:
        raise ValueError(f"Expected seq_ids [B, T>=2], got {tuple(seq_ids.shape)}")
    bsz, seqlen, dev = int(seq_ids.shape[0]), int(seq_ids.shape[1]), seq_ids.device
    w_dt, v_sz = next(teacher_decoder.model.parameters()).dtype, teacher_decoder.vocab_size
    if student_decoder.vocab_size != v_sz:
        raise ValueError(f"Teacher vocab ({v_sz}) != Student vocab ({student_decoder.vocab_size})")

    p_in = seq_ids[:, :-1]
    pref_mask = None if attention_mask is None else attention_mask[:, :-1].to(device=dev, dtype=torch.bool)
    t_cache = teacher_decoder.allocate_cache(bsz, device=dev, dtype=w_dt)
    s_cache = student_decoder.allocate_cache(bsz, device=dev, dtype=w_dt)
    h_t = teacher_decoder.prefill(p_in, t_cache, attention_mask=pref_mask).reshape(-1, teacher_decoder.hidden_size)
    h_s = student_decoder.prefill(p_in, s_cache, attention_mask=pref_mask).reshape(-1, student_decoder.hidden_size)
    targets, m_tot = seq_ids[:, 1:].reshape(-1).to(device=dev, dtype=torch.int64), int(h_t.shape[0])

    zt_max = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    zt_sum = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    zs_max, zs_sum, t1_v, t2_v, s1_v, s2_v = (zt_max.clone(), zt_sum.clone(), *(zt_max.clone() for _ in range(4)))
    t1_i = torch.full((m_tot,), v_sz, device=dev, dtype=torch.int64)
    t2_i, s1_i, s2_i = t1_i.clone(), t1_i.clone(), t1_i.clone()
    t_nonfin = torch.zeros((m_tot,), device=dev, dtype=torch.bool)
    s_nonfin = t_nonfin.clone()

    eff_c, h_t_f64 = effective_vocab_chunk_v80(vocab_chunk_size, v_sz), h_t.to(dtype=torch.float64)
    for ids_s, zs in iter_vocab_logit_chunks_v80(
        student_decoder.lm_head, h_s, vocab_size=v_sz, vocab_chunk_size=eff_c, compute_dtype=torch.float64
    ):
        zt = eval_vocab_logits_on_ids_f64_v80(teacher_decoder.lm_head, h_t_f64, ids_s)
        t_nonfin = t_nonfin | (~torch.isfinite(zt)).any(dim=-1)
        s_nonfin = s_nonfin | (~torch.isfinite(zs)).any(dim=-1)
        zt_s = torch.where(torch.isfinite(zt), zt, torch.full_like(zt, -torch.inf))
        zs_s = torch.where(torch.isfinite(zs), zs, torch.full_like(zs, -torch.inf))

        nm_t = torch.maximum(zt_max, zt_s.amax(dim=-1))
        os_t = torch.where(torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max))
        zt_sum, zt_max = zt_sum * os_t + torch.exp((zt_s - nm_t.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1), nm_t

        nm_s = torch.maximum(zs_max, zs_s.amax(dim=-1))
        os_s = torch.where(torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max))
        zs_sum, zs_max = zs_sum * os_s + torch.exp((zs_s - nm_s.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1), nm_s

        tv1, ti1, tv2, ti2 = _tile_top2_smallest_id(zt_s, ids_s, v_sz)
        t1_v, t1_i, t2_v, t2_i = _merge_top2_candidate(t1_v, t1_i, t2_v, t2_i, tv1, ti1)
        t1_v, t1_i, t2_v, t2_i = _merge_top2_candidate(t1_v, t1_i, t2_v, t2_i, tv2, ti2)

        sv1, si1, sv2, si2 = _tile_top2_smallest_id(zs_s, ids_s, v_sz)
        s1_v, s1_i, s2_v, s2_i = _merge_top2_candidate(s1_v, s1_i, s2_v, s2_i, sv1, si1)
        s1_v, s1_i, s2_v, s2_i = _merge_top2_candidate(s1_v, s1_i, s2_v, s2_i, sv2, si2)

    lse_t, lse_s = torch.log(zt_sum.clamp_min(1e-300)), torch.log(zs_sum.clamp_min(1e-300))

    s_logit_at_t1 = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    diff_z = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    for ids_s, zs in iter_vocab_logit_chunks_v80(
        student_decoder.lm_head, h_s, vocab_size=v_sz, vocab_chunk_size=eff_c, compute_dtype=torch.float64
    ):
        zt = eval_vocab_logits_on_ids_f64_v80(teacher_decoder.lm_head, h_t_f64, ids_s)
        dt_s, dt_lo = _two_diff_f64_v80(zt, zt_max.unsqueeze(-1))
        ds_s, ds_lo = _two_diff_f64_v80(zs, zs_max.unsqueeze(-1))
        d_ds = torch.where(
            torch.isfinite(ds_s) & torch.isfinite(dt_s),
            (ds_s - dt_s) + (ds_lo - dt_lo),
            ds_s.clamp_min(-800.0) - dt_s.clamp_min(-800.0),
        )
        diff_z = diff_z + torch.where(
            d_ds <= 0.0,
            torch.exp(dt_s.clamp_max(0.0)) * torch.expm1(d_ds.clamp_max(0.0)),
            -torch.exp(ds_s.clamp_max(0.0)) * torch.expm1((-d_ds).clamp_max(0.0)),
        ).sum(dim=-1)
        hit = ids_s.unsqueeze(0) == t1_i.unsqueeze(1)
        hit_val = torch.where(hit, zs, torch.zeros_like(zs)).sum(dim=-1)
        s_logit_at_t1 = torch.where(hit.any(dim=-1), hit_val, s_logit_at_t1)
    dlse_st = torch.where(
        diff_z.abs() < 0.25 * zt_sum, torch.log1p((diff_z / zt_sum.clamp_min(1e-300)).clamp_min(-0.99)), lse_s - lse_t
    )

    kl_fwd = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    kl_rev, big_f, big_r, ki_f, kf_f, rh_f, rl_f, ki_r, kf_r, rh_r, rl_r, sub_f, sub_r, ent_t = (
        kl_fwd.clone() for _ in range(14)
    )
    s_rank_t1 = torch.zeros((m_tot,), device=dev, dtype=torch.int64)

    for ids_s, zs in iter_vocab_logit_chunks_v80(
        student_decoder.lm_head, h_s, vocab_size=v_sz, vocab_chunk_size=eff_c, compute_dtype=torch.float64
    ):
        zt = eval_vocab_logits_on_ids_f64_v80(teacher_decoder.lm_head, h_t_f64, ids_s)
        dt_s, dt_lo = _two_diff_f64_v80(zt, zt_max.unsqueeze(-1))
        ds_s, ds_lo = _two_diff_f64_v80(zs, zs_max.unsqueeze(-1))
        p_num, q_num = torch.exp(dt_s.clamp_max(0.0)), torch.exp(ds_s.clamp_max(0.0))
        lp, lq = dt_s - lse_t.unsqueeze(-1), ds_s - lse_s.unsqueeze(-1)
        p, q = torch.exp(lp), torch.exp(lq)
        fin_d = torch.isfinite(ds_s) & torch.isfinite(dt_s)
        d_st = (ds_s - dt_s) + (ds_lo - dt_lo)
        xf = torch.where(fin_d, d_st - dlse_st.unsqueeze(-1), lq - lp)
        xr = torch.where(fin_d, -d_st + dlse_st.unsqueeze(-1), lp - lq)
        df, dbf, dkif, dkff, drhf, drlf, dsf = _accum_kl_dir_v80(lp, lq, xf, dt_s, p_num, p, q, zs, zs_max, lse_s)
        dr, dbr, dkir, dkfr, drhr, drlr, dsr = _accum_kl_dir_v80(lq, lp, xr, ds_s, q_num, q, p, zt, zt_max, lse_t)
        kl_fwd, big_f, ki_f, kf_f, rh_f, rl_f, sub_f = (
            kl_fwd + df, big_f + dbf, ki_f + dkif, kf_f + dkff, rh_f + drhf, rl_f + drlf, sub_f + dsf
        )
        kl_rev, big_r, ki_r, kf_r, rh_r, rl_r, sub_r = (
            kl_rev + dr, big_r + dbr, ki_r + dkir, kf_r + dkfr, rh_r + drhr, rl_r + drlr, sub_r + dsr
        )
        ent_t = ent_t + torch.where(p > 0.0, -p * lp, torch.zeros_like(p)).sum(dim=-1)
        s_rank_t1 = s_rank_t1 + (zs > s_logit_at_t1.unsqueeze(-1)).to(dtype=torch.int64).sum(dim=-1)

    kl_fwd = _finish_kl_v80(kl_fwd, sub_f, big_f, ki_f, kf_f, rh_f, rl_f, zt_sum)
    kl_rev = _finish_kl_v80(kl_rev, sub_r, big_r, ki_r, kf_r, rh_r, rl_r, zs_sum)
    ts_nonfin, nan_row = t_nonfin | s_nonfin, torch.full_like(kl_fwd, float("nan"))
    kl_fwd, kl_rev = torch.where(ts_nonfin, nan_row, kl_fwd), torch.where(ts_nonfin, nan_row, kl_rev)
    ent_t = torch.where(t_nonfin, nan_row, ent_t)
    p_t1, p_t2 = torch.exp((t1_v - zt_max) - lse_t), torch.exp((t2_v - zt_max) - lse_t)
    top2_t = torch.where(t_nonfin, nan_row, (p_t1 + p_t2).clamp(0.0, 1.0))
    t_len = seqlen - 1
    return {
        "kl_forward": kl_fwd.view(bsz, t_len), "kl_reverse": kl_rev.view(bsz, t_len),
        "teacher_top1_id": t1_i.view(bsz, t_len), "teacher_runnerup_id": t2_i.view(bsz, t_len),
        "student_top1_id": s1_i.view(bsz, t_len), "gamma_teacher": (t1_v - t2_v).view(bsz, t_len),
        "gamma_student": (s1_v - s2_v).view(bsz, t_len), "top2_mass_teacher": top2_t.view(bsz, t_len),
        "entropy_teacher": ent_t.view(bsz, t_len), "student_rank_of_teacher_top1": s_rank_t1.view(bsz, t_len),
        "is_flip": (targets != t1_i).view(bsz, t_len), "top1_disagree": (s1_i != t1_i).view(bsz, t_len),
    }


def first_raw_divergence_index_v80(teacher_gen: Sequence[int], student_gen: Sequence[int]) -> int | None:
    """Return earliest index ``t_0`` where ``student_gen[t_0] != teacher_gen[t_0]``, else ``None``."""
    m = min(len(teacher_gen), len(student_gen))
    for i in range(m):
        if int(teacher_gen[i]) != int(student_gen[i]):
            return i
    return m if len(teacher_gen) != len(student_gen) else None


def _pack_capacity_invariant_batches(
    order: Sequence[int], pref_lens: Sequence[int], rem_lens: Sequence[int], *, batch_size: int, max_seq_len: int
) -> list[list[int]]:
    """Group items so every batch obeys ``max(pref_len) + max(rem_len) <= max_seq_len`` (batch-invariant, `B10`)."""
    bsz_cap, batches, cur, cur_max_p, cur_max_r = max(1, int(batch_size)), [], [], 0, 0
    for idx in order:
        p_l, r_l = int(pref_lens[idx]), int(rem_lens[idx])
        cand_p, cand_r = max(cur_max_p, p_l), max(cur_max_r, r_l)
        if cur and (len(cur) >= bsz_cap or (cand_p + cand_r) > max_seq_len):
            batches.append(cur)
            cur, cur_max_p, cur_max_r = [idx], p_l, r_l
        else:
            cur.append(idx)
            cur_max_p, cur_max_r = cand_p, cand_r
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def generate_counterfactual_batch_gpu_v80(
    decoder: StatefulHybridDecoderV80, p_mat: Tensor, p_mask: Tensor | None,
    *, max_new_tokens: int, eos_token_id: EosTokenSpecV80, dtype: torch.dtype,
) -> Tensor:
    """Pure-GPU counterfactual continuation kernel (ZERO syncs, ZERO ``lift_fresh``, 4-dtype FakeCUDA pure, `B17`)."""
    if int(max_new_tokens) < 1:
        return torch.empty((int(p_mat.shape[0]), 0), device=p_mat.device, dtype=torch.int64)
    return decoder.generate_batched_gpu(
        p_mat, p_mask, max_new_tokens=int(max_new_tokens), eos_token_id=eos_token_id,
        dtype=dtype, early_stop_check_every=0,
    )


def _eval_counterfactual_batch(
    decoder: StatefulHybridDecoderV80, items: Sequence[tuple[list[int], list[int], int, str]], *,
    decode_tokens_fn: Any, max_new_tokens: int, eos_token_id: EosTokenSpecV80, device: torch.device,
    dtype: torch.dtype, batch_size: int, prompt_initial_think_depths: Sequence[int] | None = None,
    prompt_opens_think: Sequence[bool] | None = None,
) -> list[bool]:
    """Evaluate counterfactual continuations with batch-invariant budgets & deferred readout (`B08`/`B10`/`B17`)."""
    results: list[bool] = [False] * len(items)
    eos_ids = normalize_eos_token_ids_v80(eos_token_id)
    eos_set = set(eos_ids)
    pref_lens = [len(it[0]) for it in items]
    rem_lens = [
        min(max(0, max_new_tokens - len(it[1])), max(0, decoder.max_seq_len - len(it[0]))) for it in items
    ]
    order = sorted(range(len(items)), key=lambda i: (pref_lens[i], rem_lens[i]))
    batches = _pack_capacity_invariant_batches(
        order, pref_lens, rem_lens, batch_size=batch_size, max_seq_len=decoder.max_seq_len
    )
    v_cap = getattr(decoder, "vocab_size", None)
    pad_id = next((e for e in eos_ids if v_cap is None or e < int(v_cap)), 0)

    def _score_cont(idx: int, raw_cont: Sequence[int]) -> bool:
        cont, (_, s_pref, _, gold) = truncate_at_first_eos_v80(raw_cont, eos_ids), items[idx]
        full_gen = truncate_at_first_eos_v80(list(s_pref) + cont[: rem_lens[idx]], eos_ids)
        parse_ids = strip_terminal_eos_ids_v80(full_gen, eos_ids)
        ended_eos = bool(eos_set and full_gen and full_gen[-1] in eos_set)
        init_d = (
            max(0, int(prompt_initial_think_depths[idx]))
            if prompt_initial_think_depths is not None
            else (1 if (prompt_opens_think is not None and prompt_opens_think[idx]) else 0)
        )
        return bool(
            extract_gsm8k_answer_v80(
                decode_tokens_fn(parse_ids), gold_answer=gold, token_ids=full_gen,
                hit_max_tokens=(len(full_gen) >= max_new_tokens) and not ended_eos, initial_think_depth=init_d,
            )["correct_strict"]
        )

    gpu_batches: list[tuple[list[int], Tensor | None]] = []
    # Phase 1: Execute ALL GPU counterfactual generation batches without mid-loop host readouts!
    use_native_gpu = type(decoder).generate_batched is _ORIG_GENERATE_BATCHED
    if use_native_gpu:
        for chunk in batches:
            prefixes = [items[idx][0] for idx in chunk]
            rem_max = max(rem_lens[idx] for idx in chunk)
            if rem_max <= 0:
                gpu_batches.append((chunk, None))
                continue
            max_p = max(len(p) for p in prefixes)
            p_rows, m_rows, all_eq = [], [], True
            for seq in prefixes:
                pad_n = max_p - len(seq)
                all_eq = all_eq and (pad_n == 0)
                p_rows.append([pad_id] * pad_n + [int(x) for x in seq])
                m_rows.append([False] * pad_n + [True] * len(seq))
            p_mat = torch.tensor(p_rows, dtype=torch.int64).to(device=device)
            p_mask = None if all_eq else torch.tensor(m_rows, dtype=torch.bool).to(device=device)
            gen_t = generate_counterfactual_batch_gpu_v80(
                decoder, p_mat, p_mask, max_new_tokens=rem_max, eos_token_id=eos_token_id, dtype=dtype
            )
            gpu_batches.append((chunk, gen_t))
        # Phase 2: Single deferred host transfer + EOS-safe answer parsing AFTER all batches complete!
        for chunk, gen_t in gpu_batches:
            rows_cpu = [[] for _ in chunk] if gen_t is None else gen_t.detach().to("cpu").tolist()
            for idx, row in zip(chunk, rows_cpu, strict=True):
                results[idx] = _score_cont(idx, row)
    else:
        for chunk in batches:
            prefixes = [items[idx][0] for idx in chunk]
            rem_max = max(rem_lens[idx] for idx in chunk)
            conts = (
                decoder.generate_batched(
                    prefixes, max_new_tokens=rem_max, eos_token_id=eos_token_id, device=device, dtype=dtype
                )
                if rem_max > 0
                else [[] for _ in prefixes]
            )
            for idx, cont in zip(chunk, conts, strict=True):
                results[idx] = _score_cont(idx, cont)
    return results


def _build_dyadic_coarse_grid(lo: int, hi: int, coarse_grid_points: int) -> list[int]:
    """Dense local window ``lo..lo+8`` union dyadic ``lo + 2^k`` union uniform coarse grid (`B09`)."""
    span = max(0, hi - lo)
    pts: set[int] = {lo, hi}
    if span > 0:
        for off in range(1, min(9, span + 1)):
            pts.add(lo + off)
        step = 1
        while lo + step < hi:
            pts.add(lo + step)
            step *= 2
        n_pts = min(max(2, int(coarse_grid_points)), span + 1)
        for k in range(n_pts):
            pts.add(lo + (k * span) // max(1, n_pts - 1))
    return sorted(pts)


@torch.no_grad()
def locate_fcd_pivots_batched_v80(
    teacher_decoder: StatefulHybridDecoderV80, student_decoder: StatefulHybridDecoderV80,
    problems: Sequence[dict[str, Any]], *, decode_tokens_fn: Any, max_new_tokens: int,
    eos_token_id: EosTokenSpecV80, device: torch.device, dtype: torch.dtype,
    batch_size: int = 16, coarse_grid_points: int = 16,
) -> list[dict[str, Any]]:
    """Dyadic+uniform left-bracketed probe + batched ``O(log L)`` binary search + endpoint cert (`B09`/`B10`)."""
    n_prob = len(problems)
    if n_prob == 0:
        return []
    eos_ids = normalize_eos_token_ids_v80(eos_token_id)
    eos_set = set(eos_ids)

    states: list[dict[str, Any]] = []
    coarse_jobs: list[tuple[int, int]] = []
    coarse_items: list[tuple[list[int], list[int], int, str]] = []
    for p_i, p in enumerate(problems):
        t_gen = truncate_at_first_eos_v80(p["teacher_gen_ids"], eos_ids)
        s_gen = truncate_at_first_eos_v80(p["student_gen_ids"], eos_ids)
        p_ids = [int(x) for x in p["prompt_ids"]]
        t0 = first_raw_divergence_index_v80(t_gen, s_gen)
        init_d = resolve_prob_initial_think_depth_v80(p)
        s_ok, s_end_eos = False, False
        if len(s_gen) > 0:
            s_end_eos = bool(eos_set and s_gen[-1] in eos_set)
            s_ok = bool(
                extract_gsm8k_answer_v80(
                    decode_tokens_fn(strip_terminal_eos_ids_v80(s_gen, eos_ids)), gold_answer=str(p["gold_answer"]),
                    token_ids=s_gen, hit_max_tokens=(len(s_gen) >= max_new_tokens) and not s_end_eos,
                    initial_think_depth=init_d,
                )["correct_strict"]
            )
        eligible = (t0 is not None) and (len(s_gen) > 0) and (int(t0) < len(s_gen)) and (not s_ok)
        lo, hi = (int(t0), len(s_gen)) if eligible else (0, 0)  # type: ignore[arg-type]
        need_term = eligible and (hi < max_new_tokens) and (not s_end_eos)
        grid = _build_dyadic_coarse_grid(lo, hi, coarse_grid_points) if eligible else []
        states.append({
            "problem": p, "s_gen": s_gen, "eligible": eligible, "init_depth": init_d, "t0": t0,
            "init_lo": lo, "lo": lo, "hi": hi, "grid": grid,
            "eval_ok": {} if (not eligible or need_term) else {hi: False}, "rounds": 0, "nonmonotone": False,
        })
        if eligible:
            for g in grid:
                if g < hi or need_term:
                    coarse_jobs.append((p_i, g))
                    coarse_items.append((p_ids + s_gen[:g], s_gen[:g], g, str(p["gold_answer"])))

    if coarse_items:
        c_depths = [int(states[p_i]["init_depth"]) for p_i, _ in coarse_jobs]
        c_ok = _eval_counterfactual_batch(
            teacher_decoder, coarse_items, decode_tokens_fn=decode_tokens_fn, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id, device=device, dtype=dtype, batch_size=batch_size,
            prompt_initial_think_depths=c_depths,
        )
        for (p_i, g), ok in zip(coarse_jobs, c_ok, strict=True):
            states[p_i]["eval_ok"][g] = ok
        for st in states:
            if not st["eligible"]:
                continue
            if st["eval_ok"].get(st["hi"]) is True:
                st["eligible"], st["lo"], st["hi"], st["rounds"] = False, 0, 0, 0
                continue
            seen_false, first_false, last_true_before = False, st["hi"], st["lo"]
            for g in st["grid"]:
                ok_g = st["eval_ok"].get(g, False)
                if not ok_g and not seen_false:
                    seen_false, first_false = True, g
                elif ok_g and seen_false:
                    st["nonmonotone"] = True
                elif ok_g:
                    last_true_before = g
            st["lo"], st["hi"] = last_true_before, first_false
            st["rounds"] += 1

    max_rounds = max(1, int(math.ceil(math.log2(max(2, max_new_tokens + 1)))) + 1)
    for _ in range(max_rounds):
        active = [i for i, st in enumerate(states) if st["eligible"] and st["hi"] - st["lo"] > 1]
        if not active:
            break
        b_items, mids = [], []
        for idx in active:
            st = states[idx]
            mid, p = (st["lo"] + st["hi"]) // 2, st["problem"]
            p_ids, s_pref = [int(x) for x in p["prompt_ids"]], list(st["s_gen"][:mid])
            mids.append(mid)
            b_items.append((p_ids + s_pref, s_pref, mid, str(p["gold_answer"])))
        m_ok = _eval_counterfactual_batch(
            teacher_decoder, b_items, decode_tokens_fn=decode_tokens_fn, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id, device=device, dtype=dtype, batch_size=batch_size,
            prompt_initial_think_depths=[int(states[idx]["init_depth"]) for idx in active],
        )
        for idx, mid, ok in zip(active, mids, m_ok, strict=True):
            states[idx]["eval_ok"][mid], states[idx]["rounds"] = ok, states[idx]["rounds"] + 1
            states[idx]["lo" if ok else "hi"] = mid

    # Explicitly verify local bracket endpoints (t_star -> True, t_star + 1 -> False) before certifying!
    ver_jobs, ver_items = [], []
    for idx, st in enumerate(states):
        if not st["eligible"]:
            continue
        p, s_gen, t_s = st["problem"], st["s_gen"], int(st["lo"])
        p_ids = [int(x) for x in p["prompt_ids"]]
        for g in (t_s, min(len(s_gen), t_s + 1)):
            if g not in st["eval_ok"] and g < len(s_gen):
                ver_jobs.append((idx, g))
                ver_items.append((p_ids + s_gen[:g], s_gen[:g], g, str(p["gold_answer"])))
    if ver_items:
        v_ok = _eval_counterfactual_batch(
            teacher_decoder, ver_items, decode_tokens_fn=decode_tokens_fn, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id, device=device, dtype=dtype, batch_size=batch_size,
            prompt_initial_think_depths=[int(states[idx]["init_depth"]) for idx, _ in ver_jobs],
        )
        for (idx, g), ok in zip(ver_jobs, v_ok, strict=True):
            states[idx]["eval_ok"][g] = ok

    elig_idxs = [i for i, st in enumerate(states) if st["eligible"]]
    t_prefs: dict[int, list[int]] = {
        i: [int(x) for x in states[i]["problem"]["prompt_ids"]] + list(states[i]["s_gen"][: int(states[i]["lo"])])
        for i in elig_idxs
    }
    t_ones: list[int | None] = [None] * n_prob
    for b0 in range(0, len(elig_idxs), max(1, int(batch_size))):
        chunk_i = elig_idxs[b0 : b0 + batch_size]
        gens1 = teacher_decoder.generate_batched(
            [t_prefs[i] for i in chunk_i], max_new_tokens=1, eos_token_id=eos_token_id, device=device, dtype=dtype
        )
        for i, g in zip(chunk_i, gens1, strict=True):
            t_ones[i] = int(g[0])

    rescue_ok, cont_idxs, cont_items = [False] * n_prob, [], []
    for idx in elig_idxs:
        st, t_star, t_tok = states[idx], int(states[idx]["lo"]), int(t_ones[idx])  # type: ignore[arg-type]
        p = st["problem"]
        if t_tok == int(st["s_gen"][t_star]):
            continue
        s_pref_plus = list(st["s_gen"][:t_star]) + [t_tok]
        if t_tok in eos_set:
            parse_ids = strip_terminal_eos_ids_v80(s_pref_plus, eos_ids)
            parsed = extract_gsm8k_answer_v80(
                decode_tokens_fn(parse_ids), gold_answer=str(p["gold_answer"]), token_ids=s_pref_plus,
                hit_max_tokens=False, initial_think_depth=int(st["init_depth"]),
            )
            rescue_ok[idx] = bool(parsed["correct_strict"])
        else:
            cont_idxs.append(idx)
            cont_items.append((t_prefs[idx] + [t_tok], s_pref_plus, t_star + 1, str(p["gold_answer"])))
    if cont_items:
        r_ok = _eval_counterfactual_batch(
            student_decoder, cont_items, decode_tokens_fn=decode_tokens_fn, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id, device=device, dtype=dtype, batch_size=batch_size,
            prompt_initial_think_depths=[int(states[idx]["init_depth"]) for idx in cont_idxs],
        )
        for idx, ok in zip(cont_idxs, r_ok, strict=True):
            rescue_ok[idx] = ok

    out_list: list[dict[str, Any]] = []
    for idx, st in enumerate(states):
        p = st["problem"]
        if not st["eligible"]:
            out_list.append({
                "problem_id": str(p["problem_id"]), "t0_raw_divergence": st["t0"], "t_star_fcd": None,
                "bracket_verified": False, "earliest_certified": False, "nonmonotone_observed": False,
                "binary_search_rounds": 0, "student_token_at_t_star": None, "teacher_token_at_t_star": None,
                "single_token_swap_rescued": False,
            })
            continue
        t_star = int(st["lo"])
        s_gen, ev = st["s_gen"], st["eval_ok"]
        b_ver = bool(ev.get(t_star) is True and ev.get(min(len(s_gen), t_star + 1)) is False)
        init_lo = int(st["init_lo"])
        earliest_cert = bool(
            b_ver and (t_star == init_lo or all(ev.get(g) is True for g in range(init_lo, t_star + 1)))
        )
        out_list.append({
            "problem_id": str(p["problem_id"]), "t0_raw_divergence": st["t0"], "t_star_fcd": t_star,
            "bracket_verified": b_ver, "earliest_certified": earliest_cert,
            "nonmonotone_observed": bool(st["nonmonotone"]), "binary_search_rounds": int(st["rounds"]),
            "student_token_at_t_star": int(s_gen[t_star]),
            "teacher_token_at_t_star": int(t_ones[idx]),  # type: ignore[arg-type]
            "single_token_swap_rescued": bool(rescue_ok[idx]),
        })
    return out_list
