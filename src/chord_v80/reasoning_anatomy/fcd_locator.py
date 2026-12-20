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
    classify_token_roles_v80,
    extract_gsm8k_answer_v80,
    max_ngram_repeat_v80,
    normalize_numeric_answer_v80,
    strip_terminal_eos_ids_v80,
    summarize_role_stratified_metrics_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import (
    effective_vocab_chunk_v80,
    eval_vocab_logits_on_ids_f64_v80,
    iter_vocab_logit_chunks_v80,
)

_ORIG_GENERATE_BATCHED = StatefulHybridDecoderV80.generate_batched


def _tile_top2_smallest_id(z_s: Tensor, ids_s: Tensor, v_sz: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact deterministic smallest-ID top-1 and top-2 within a vocab tile (ZERO ``torch.topk``)."""
    m_tot = int(z_s.shape[0])
    dev = z_s.device
    v_fill = torch.full((1, int(z_s.shape[1])), int(v_sz), device=dev, dtype=torch.int64)
    v1 = z_s.amax(dim=-1)
    i1 = torch.where(z_s == v1.unsqueeze(-1), ids_s.unsqueeze(0), v_fill).amin(dim=-1)
    not_i1 = ids_s.unsqueeze(0) != i1.unsqueeze(-1)
    z_wo1 = torch.where(not_i1, z_s, torch.full_like(z_s, -torch.inf))
    v2 = z_wo1.amax(dim=-1)
    has2 = torch.isfinite(v2)
    i2 = torch.where(
        has2,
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


@torch.no_grad()
def score_dual_prefix_v80(
    teacher_decoder: StatefulHybridDecoderV80,
    student_decoder: StatefulHybridDecoderV80,
    seq_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    vocab_chunk_size: int = 16384,
) -> dict[str, Tensor]:
    """Score Teacher ``T`` & Student ``S`` on ``[B, T]`` in strict ``C < V`` FP64 tiles (deterministic ties)."""
    if seq_ids.ndim != 2 or int(seq_ids.shape[1]) < 2:
        raise ValueError(f"Expected seq_ids [B, T>=2], got {tuple(seq_ids.shape)}")
    bsz, seqlen = int(seq_ids.shape[0]), int(seq_ids.shape[1])
    dev = seq_ids.device
    w_dt = next(teacher_decoder.model.parameters()).dtype
    v_sz = teacher_decoder.vocab_size
    if student_decoder.vocab_size != v_sz:
        raise ValueError(f"Teacher vocab ({v_sz}) != Student vocab ({student_decoder.vocab_size})")

    pref_mask = None if attention_mask is None else attention_mask[:, :-1].to(device=dev, dtype=torch.bool)
    t_cache = teacher_decoder.allocate_cache(bsz, device=dev, dtype=w_dt)
    s_cache = student_decoder.allocate_cache(bsz, device=dev, dtype=w_dt)
    h_t = teacher_decoder.prefill(seq_ids[:, :-1], t_cache, attention_mask=pref_mask).reshape(
        -1, teacher_decoder.hidden_size
    )
    h_s = student_decoder.prefill(seq_ids[:, :-1], s_cache, attention_mask=pref_mask).reshape(
        -1, student_decoder.hidden_size
    )
    targets = seq_ids[:, 1:].reshape(-1).to(device=dev, dtype=torch.int64)
    m_tot = int(h_t.shape[0])

    zt_max = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    zt_sum = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    zs_max = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    zs_sum = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    t1_v = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    t2_v = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    t1_i = torch.full((m_tot,), v_sz, device=dev, dtype=torch.int64)
    t2_i = torch.full((m_tot,), v_sz, device=dev, dtype=torch.int64)
    s1_v = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    s2_v = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    s1_i = torch.full((m_tot,), v_sz, device=dev, dtype=torch.int64)
    s2_i = torch.full((m_tot,), v_sz, device=dev, dtype=torch.int64)

    eff_c = effective_vocab_chunk_v80(vocab_chunk_size, v_sz)
    h_t_f64 = h_t.to(dtype=torch.float64)
    for ids_s, zs in iter_vocab_logit_chunks_v80(
        student_decoder.lm_head, h_s, vocab_size=v_sz, vocab_chunk_size=eff_c, compute_dtype=torch.float64
    ):
        zt = eval_vocab_logits_on_ids_f64_v80(teacher_decoder.lm_head, h_t_f64, ids_s)
        zt_s = torch.where(torch.isfinite(zt), zt, torch.full_like(zt, -torch.inf))
        zs_s = torch.where(torch.isfinite(zs), zs, torch.full_like(zs, -torch.inf))

        tm = zt_s.amax(dim=-1)
        nm_t = torch.maximum(zt_max, tm)
        os_t = torch.where(torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max))
        zt_sum = zt_sum * os_t + torch.exp((zt_s - nm_t.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        zt_max = nm_t

        sm = zs_s.amax(dim=-1)
        nm_s = torch.maximum(zs_max, sm)
        os_s = torch.where(torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max))
        zs_sum = zs_sum * os_s + torch.exp((zs_s - nm_s.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        zs_max = nm_s

        tv1, ti1, tv2, ti2 = _tile_top2_smallest_id(zt_s, ids_s, v_sz)
        t1_v, t1_i, t2_v, t2_i = _merge_top2_candidate(t1_v, t1_i, t2_v, t2_i, tv1, ti1)
        t1_v, t1_i, t2_v, t2_i = _merge_top2_candidate(t1_v, t1_i, t2_v, t2_i, tv2, ti2)

        sv1, si1, sv2, si2 = _tile_top2_smallest_id(zs_s, ids_s, v_sz)
        s1_v, s1_i, s2_v, s2_i = _merge_top2_candidate(s1_v, s1_i, s2_v, s2_i, sv1, si1)
        s1_v, s1_i, s2_v, s2_i = _merge_top2_candidate(s1_v, s1_i, s2_v, s2_i, sv2, si2)

    lse_t = torch.log(zt_sum.clamp_min(1e-300))
    lse_s = torch.log(zs_sum.clamp_min(1e-300))

    s_logit_at_t1 = torch.full((m_tot,), -torch.inf, device=dev, dtype=torch.float64)
    for ids_s, zs in iter_vocab_logit_chunks_v80(
        student_decoder.lm_head, h_s, vocab_size=v_sz, vocab_chunk_size=eff_c, compute_dtype=torch.float64
    ):
        hit = ids_s.unsqueeze(0) == t1_i.unsqueeze(1)
        hit_val = torch.where(hit, zs, torch.zeros_like(zs)).sum(dim=-1)
        s_logit_at_t1 = torch.where(hit.any(dim=-1), hit_val, s_logit_at_t1)

    kl_fwd = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    kl_rev = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    ent_t = torch.zeros((m_tot,), device=dev, dtype=torch.float64)
    s_rank_t1 = torch.zeros((m_tot,), device=dev, dtype=torch.int64)

    for ids_s, zs in iter_vocab_logit_chunks_v80(
        student_decoder.lm_head, h_s, vocab_size=v_sz, vocab_chunk_size=eff_c, compute_dtype=torch.float64
    ):
        zt = eval_vocab_logits_on_ids_f64_v80(teacher_decoder.lm_head, h_t_f64, ids_s)
        lp = (zt - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
        lq = (zs - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
        p, q = torch.exp(lp), torch.exp(lq)

        x_f = lq - lp
        kl_fwd = kl_fwd + torch.where(
            x_f.abs() <= 16.0, p * (torch.expm1(x_f.clamp(-16.0, 16.0)) - x_f), p * (lp - lq) - p + q
        ).sum(dim=-1)
        x_r = lp - lq
        kl_rev = kl_rev + torch.where(
            x_r.abs() <= 16.0, q * (torch.expm1(x_r.clamp(-16.0, 16.0)) - x_r), q * (lq - lp) - q + p
        ).sum(dim=-1)
        ent_t = ent_t + (-p * lp).sum(dim=-1)
        s_rank_t1 = s_rank_t1 + (zs > s_logit_at_t1.unsqueeze(-1)).to(dtype=torch.int64).sum(dim=-1)

    p_t1 = torch.exp((t1_v - zt_max) - lse_t)
    p_t2 = torch.exp((t2_v - zt_max) - lse_t)
    t_len = seqlen - 1
    return {
        "kl_forward": kl_fwd.view(bsz, t_len),
        "kl_reverse": kl_rev.view(bsz, t_len),
        "teacher_top1_id": t1_i.view(bsz, t_len),
        "teacher_runnerup_id": t2_i.view(bsz, t_len),
        "student_top1_id": s1_i.view(bsz, t_len),
        "gamma_teacher": (t1_v - t2_v).view(bsz, t_len),
        "gamma_student": (s1_v - s2_v).view(bsz, t_len),
        "top2_mass_teacher": (p_t1 + p_t2).view(bsz, t_len),
        "entropy_teacher": ent_t.view(bsz, t_len),
        "student_rank_of_teacher_top1": s_rank_t1.view(bsz, t_len),
        "is_flip": (targets != t1_i).view(bsz, t_len),
        "top1_disagree": (s1_i != t1_i).view(bsz, t_len),
    }


def first_raw_divergence_index_v80(teacher_gen: Sequence[int], student_gen: Sequence[int]) -> int | None:
    """Return earliest index ``t_0`` where ``student_gen[t_0] != teacher_gen[t_0]``, else ``None``."""
    m = min(len(teacher_gen), len(student_gen))
    for i in range(m):
        if int(teacher_gen[i]) != int(student_gen[i]):
            return i
    return m if len(teacher_gen) != len(student_gen) else None


def _pack_capacity_invariant_batches(
    order: Sequence[int],
    pref_lens: Sequence[int],
    rem_lens: Sequence[int],
    *,
    batch_size: int,
    max_seq_len: int,
) -> list[list[int]]:
    """Group items so every batch obeys ``max(pref_len) + max(rem_len) <= max_seq_len`` (batch-invariant, `B10`)."""
    bsz_cap = max(1, int(batch_size))
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max_p = 0
    cur_max_r = 0
    for idx in order:
        p_l = int(pref_lens[idx])
        r_l = int(rem_lens[idx])
        cand_p = max(cur_max_p, p_l)
        cand_r = max(cur_max_r, r_l)
        if cur and (len(cur) >= bsz_cap or (cand_p + cand_r) > max_seq_len):
            batches.append(cur)
            cur = [idx]
            cur_max_p = p_l
            cur_max_r = r_l
        else:
            cur.append(idx)
            cur_max_p = cand_p
            cur_max_r = cand_r
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def generate_counterfactual_batch_gpu_v80(
    decoder: StatefulHybridDecoderV80,
    p_mat: Tensor,
    p_mask: Tensor | None,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
    dtype: torch.dtype,
) -> Tensor:
    """Pure-GPU counterfactual continuation kernel (ZERO syncs, ZERO ``lift_fresh``, 4-dtype FakeCUDA pure, `B17`)."""
    if int(max_new_tokens) < 1:
        return torch.empty((int(p_mat.shape[0]), 0), device=p_mat.device, dtype=torch.int64)
    return decoder.generate_batched_gpu(
        p_mat,
        p_mask,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=eos_token_id,
        dtype=dtype,
        early_stop_check_every=0,
    )


def _eval_counterfactual_batch(
    decoder: StatefulHybridDecoderV80,
    items: Sequence[tuple[list[int], list[int], int, str]],
    *,
    decode_tokens_fn: Any,
    max_new_tokens: int,
    eos_token_id: int | None,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> list[bool]:
    """Evaluate counterfactual continuations with batch-invariant budgets & deferred readout (`B08`/`B10`/`B17`)."""
    results: list[bool] = [False] * len(items)
    pref_lens = [len(it[0]) for it in items]
    rem_lens = [
        min(max(0, max_new_tokens - len(it[1])), max(0, decoder.max_seq_len - len(it[0]))) for it in items
    ]
    order = sorted(range(len(items)), key=lambda i: (pref_lens[i], rem_lens[i]))
    batches = _pack_capacity_invariant_batches(
        order, pref_lens, rem_lens, batch_size=batch_size, max_seq_len=decoder.max_seq_len
    )
    pad_id = 0 if eos_token_id is None else int(eos_token_id)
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
            p_rows: list[list[int]] = []
            m_rows: list[list[bool]] = []
            all_eq = True
            for seq in prefixes:
                pad_n = max_p - len(seq)
                if pad_n > 0:
                    all_eq = False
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
                if eos_token_id is not None and int(eos_token_id) in row:
                    cont = [int(x) for x in row[: row.index(int(eos_token_id)) + 1]]
                else:
                    cont = [int(x) for x in row]
                _, s_pref, _, gold = items[idx]
                full_gen = list(s_pref) + cont[: rem_lens[idx]]
                parse_ids = strip_terminal_eos_ids_v80(full_gen, eos_token_id)
                parsed = extract_gsm8k_answer_v80(
                    decode_tokens_fn(parse_ids),
                    gold_answer=gold,
                    token_ids=full_gen,
                    hit_max_tokens=len(full_gen) >= max_new_tokens,
                )
                results[idx] = bool(parsed["correct_strict"])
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
                _, s_pref, _, gold = items[idx]
                full_gen = list(s_pref) + cont[: rem_lens[idx]]
                parse_ids = strip_terminal_eos_ids_v80(full_gen, eos_token_id)
                parsed = extract_gsm8k_answer_v80(
                    decode_tokens_fn(parse_ids),
                    gold_answer=gold,
                    token_ids=full_gen,
                    hit_max_tokens=len(full_gen) >= max_new_tokens,
                )
                results[idx] = bool(parsed["correct_strict"])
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
    teacher_decoder: StatefulHybridDecoderV80,
    student_decoder: StatefulHybridDecoderV80,
    problems: Sequence[dict[str, Any]],
    *,
    decode_tokens_fn: Any,
    max_new_tokens: int,
    eos_token_id: int | None,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
    coarse_grid_points: int = 16,
) -> list[dict[str, Any]]:
    """Dyadic+uniform left-bracketed probe + batched ``O(log L)`` binary search + endpoint cert (`B09`/`B10`)."""
    n_prob = len(problems)
    if n_prob == 0:
        return []

    states: list[dict[str, Any]] = []
    coarse_jobs: list[tuple[int, int]] = []
    coarse_items: list[tuple[list[int], list[int], int, str]] = []
    for p_i, p in enumerate(problems):
        t_gen = [int(x) for x in p["teacher_gen_ids"]]
        s_gen = [int(x) for x in p["student_gen_ids"]]
        p_ids = [int(x) for x in p["prompt_ids"]]
        t0 = first_raw_divergence_index_v80(t_gen, s_gen)
        lo = 0 if t0 is None else min(t0, max(0, len(s_gen) - 1))
        hi = len(s_gen)
        grid = _build_dyadic_coarse_grid(lo, hi, coarse_grid_points)
        states.append(
            {
                "problem": p,
                "t0": t0,
                "init_lo": lo,
                "lo": lo,
                "hi": hi,
                "grid": grid,
                "eval_ok": {hi: False},
                "rounds": 0,
                "nonmonotone": False,
            }
        )
        for g in grid:
            if g < hi:
                coarse_jobs.append((p_i, g))
                coarse_items.append((p_ids + s_gen[:g], s_gen[:g], g, str(p["gold_answer"])))

    if coarse_items:
        c_ok = _eval_counterfactual_batch(
            teacher_decoder,
            coarse_items,
            decode_tokens_fn=decode_tokens_fn,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
        for (p_i, g), ok in zip(coarse_jobs, c_ok, strict=True):
            states[p_i]["eval_ok"][g] = ok
        for st in states:
            seen_false = False
            first_false = st["hi"]
            last_true_before = st["lo"]
            for g in st["grid"]:
                ok_g = st["eval_ok"].get(g, False)
                if not ok_g and not seen_false:
                    seen_false = True
                    first_false = g
                elif ok_g and seen_false:
                    st["nonmonotone"] = True
                elif ok_g and not seen_false:
                    last_true_before = g
            st["lo"], st["hi"] = last_true_before, first_false
            st["rounds"] += 1

    max_rounds = max(1, int(math.ceil(math.log2(max(2, max_new_tokens + 1)))) + 1)
    for _ in range(max_rounds):
        active = [i for i, st in enumerate(states) if st["hi"] - st["lo"] > 1]
        if not active:
            break
        b_items: list[tuple[list[int], list[int], int, str]] = []
        mids: list[int] = []
        for idx in active:
            st = states[idx]
            mid = (st["lo"] + st["hi"]) // 2
            mids.append(mid)
            p = st["problem"]
            p_ids = [int(x) for x in p["prompt_ids"]]
            s_pref = [int(x) for x in p["student_gen_ids"][:mid]]
            b_items.append((p_ids + s_pref, s_pref, mid, str(p["gold_answer"])))
        m_ok = _eval_counterfactual_batch(
            teacher_decoder,
            b_items,
            decode_tokens_fn=decode_tokens_fn,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
        for idx, mid, ok in zip(active, mids, m_ok, strict=True):
            states[idx]["eval_ok"][mid] = ok
            if ok:
                states[idx]["lo"] = mid
            else:
                states[idx]["hi"] = mid
            states[idx]["rounds"] += 1

    # Explicitly verify local bracket endpoints (t_star -> True, t_star + 1 -> False) before certifying!
    ver_jobs: list[tuple[int, int]] = []
    ver_items: list[tuple[list[int], list[int], int, str]] = []
    for idx, st in enumerate(states):
        p = st["problem"]
        s_gen = [int(x) for x in p["student_gen_ids"]]
        p_ids = [int(x) for x in p["prompt_ids"]]
        t_s = int(st["lo"])
        for g in (t_s, min(len(s_gen), t_s + 1)):
            if g not in st["eval_ok"] and g < len(s_gen):
                ver_jobs.append((idx, g))
                ver_items.append((p_ids + s_gen[:g], s_gen[:g], g, str(p["gold_answer"])))
    if ver_items:
        v_ok = _eval_counterfactual_batch(
            teacher_decoder,
            ver_items,
            decode_tokens_fn=decode_tokens_fn,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
        for (idx, g), ok in zip(ver_jobs, v_ok, strict=True):
            states[idx]["eval_ok"][g] = ok

    t_prefs = [
        [int(x) for x in st["problem"]["prompt_ids"]]
        + [int(x) for x in st["problem"]["student_gen_ids"][: int(st["lo"])]]
        for st in states
    ]
    t_ones: list[int] = []
    for b0 in range(0, n_prob, max(1, int(batch_size))):
        chunk_p = t_prefs[b0 : b0 + batch_size]
        gens1 = teacher_decoder.generate_batched(
            chunk_p, max_new_tokens=1, eos_token_id=eos_token_id, device=device, dtype=dtype
        )
        t_ones.extend(int(g[0]) for g in gens1)

    rescue_ok: list[bool] = [False] * n_prob
    cont_idxs: list[int] = []
    cont_items: list[tuple[list[int], list[int], int, str]] = []
    for idx, st in enumerate(states):
        p = st["problem"]
        t_star = int(st["lo"])
        t_tok = t_ones[idx]
        s_pref_plus = [int(x) for x in p["student_gen_ids"][:t_star]] + [t_tok]
        if eos_token_id is not None and t_tok == int(eos_token_id):
            parse_ids = strip_terminal_eos_ids_v80(s_pref_plus, eos_token_id)
            parsed = extract_gsm8k_answer_v80(
                decode_tokens_fn(parse_ids),
                gold_answer=str(p["gold_answer"]),
                token_ids=s_pref_plus,
                hit_max_tokens=len(s_pref_plus) >= max_new_tokens,
            )
            rescue_ok[idx] = bool(parsed["correct_strict"])
        else:
            cont_idxs.append(idx)
            cont_items.append((t_prefs[idx] + [t_tok], s_pref_plus, t_star + 1, str(p["gold_answer"])))
    if cont_items:
        r_ok = _eval_counterfactual_batch(
            student_decoder,
            cont_items,
            decode_tokens_fn=decode_tokens_fn,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
        for idx, ok in zip(cont_idxs, r_ok, strict=True):
            rescue_ok[idx] = ok

    out_list: list[dict[str, Any]] = []
    for idx, st in enumerate(states):
        p = st["problem"]
        t_star = int(st["lo"])
        s_gen = [int(x) for x in p["student_gen_ids"]]
        ev = st["eval_ok"]
        b_ver = bool(ev.get(t_star) is True and ev.get(min(len(s_gen), t_star + 1)) is False)
        earliest_cert = bool(
            b_ver
            and (
                t_star == int(st["init_lo"])
                or all(ev.get(g) is True for g in range(int(st["init_lo"]), t_star + 1))
            )
        )
        out_list.append(
            {
                "problem_id": str(p["problem_id"]),
                "t0_raw_divergence": st["t0"],
                "t_star_fcd": t_star,
                "bracket_verified": b_ver,
                "earliest_certified": earliest_cert,
                "nonmonotone_observed": bool(st["nonmonotone"]),
                "binary_search_rounds": int(st["rounds"]),
                "student_token_at_t_star": int(s_gen[t_star]) if t_star < len(s_gen) else None,
                "teacher_token_at_t_star": int(t_ones[idx]),
                "single_token_swap_rescued": bool(rescue_ok[idx]),
            }
        )
    return out_list
