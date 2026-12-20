# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Multi-depth retrieval probe builder and chunked-vocab protected exact-match evaluator (``B14``/``B16``)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.hf_wrapper import (
    _extract_model_final_hidden_v80,
    _shift_target_mask_to_pred_positions_v80,
)
from chord_v80.dense_to_hybrid.kl_interactions import streamed_terminal_kl_from_hidden_v80
from chord_v80.dense_to_hybrid.validators import _no_autocast_ctx, _validate_int_strict, _validate_seed_strict


def _pred_mask_to_token_mask_v80(pred_mask: Tensor) -> Tensor:
    """Convert causal prediction-position mask ``[B, T]`` (pos ``t-1``) to target-token mask (pos ``t``)."""
    tok_m = torch.zeros_like(pred_mask, dtype=torch.bool)
    if int(pred_mask.size(1)) > 1:
        tok_m[:, 1:] = pred_mask[:, :-1].to(dtype=torch.bool)
    return tok_m


@torch.no_grad()
def evaluate_protected_em_gpu_v80(
    model: nn.Module,
    input_ids: Tensor,
    protected_pred_mask: Tensor,
    *,
    h_teacher: Tensor,
    vocab_chunk_size: int = 8192,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU chunked-vocab protected `(token_em, span_em, protected_kl)` with ZERO host syncs (``B08``/``B12``)."""
    bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    lm_head_w = model.get_output_embeddings().weight.detach()
    v_size = int(lm_head_w.size(0))
    v_chk_raw = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    v_chk = min(v_chk_raw, max(1, v_size - 1)) if v_size > 1 else 1
    with _no_autocast_ctx(dev):
        h_s = _extract_model_final_hidden_v80(model, input_ids)
        pm_full = protected_pred_mask.reshape(-1).to(device=dev, dtype=torch.float64)
        kl_p, _ = streamed_terminal_kl_from_hidden_v80(
            h_teacher, h_s, lm_head_w, vocab_chunk_size=v_chk, token_weights=pm_full
        )
        tok_mask = _pred_mask_to_token_mask_v80(protected_pred_mask)
        h_pred = h_s.view(bsz, t_len, -1)[:, :-1, :].reshape(-1, int(h_s.size(-1))).to(dtype=torch.float64)
        tgt_ids = input_ids[:, 1:].reshape(-1)
        p_mask = tok_mask[:, 1:].to(device=dev, dtype=torch.bool).reshape(-1)
        n_pred = int(h_pred.size(0))
        best_val = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
        best_tok = torch.zeros((n_pred,), device=dev, dtype=torch.int64)
        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            logits_b = h_pred @ lm_head_w[v0:v1].to(dtype=torch.float64).t()
            blk_max, blk_arg = logits_b.max(dim=-1)
            upd = blk_max > best_val
            best_val = torch.where(upd, blk_max, best_val)
            best_tok = torch.where(upd, blk_arg + v0, best_tok)
        p_cnt = p_mask.to(dtype=torch.float64).sum().clamp_min(1.0)
        tok_em = ((best_tok == tgt_ids) & p_mask).to(dtype=torch.float64).sum() / p_cnt
        span_hit = ((best_tok == tgt_ids) | (~p_mask)).view(bsz, t_len - 1).all(dim=-1)
        has_span = p_mask.view(bsz, t_len - 1).any(dim=-1)
        span_num = (span_hit & has_span).to(dtype=torch.float64).sum()
        span_em = span_num / has_span.to(dtype=torch.float64).sum().clamp_min(1.0)
        return tok_em, span_em, kl_p


def build_multi_depth_retrieval_probe_batch_v80(
    tokenizer: Any,
    *,
    seqlen_diag: int = 512,
    seed: int = 20261219,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Build validated multi-depth NIAH + distractor + genuine shuffled-successor induction batch (``B14``)."""
    seq_i = _validate_int_strict(seqlen_diag, "seqlen_diag", min_val=64)
    seed_i = _validate_seed_strict(seed, "seed")
    dev = torch.device(device)

    cases = [
        ("K0", "73", "D0", "48", "P0", "Q0", "X0"),
        ("K1", "59", "D1", "20", "P1", "Q1", "X1"),
        ("K2", "84", "D2", "13", "P2", "Q2", "X2"),
    ]
    filler_text = " log ok."
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)
    if not filler_ids:
        filler_ids = [1, 2, 3, 4]

    rows_ids: list[list[int]] = []
    rows_ans_src: list[list[bool]] = []
    rows_dist: list[list[bool]] = []
    rows_ind: list[list[bool]] = []
    rows_ind_ctrl: list[list[bool]] = []
    rows_prot: list[list[bool]] = []
    target_spans: list[tuple[int, int]] = []

    for ci, (k_key, k_val, d_key, d_val, ind_a, ind_b, ind_shuf) in enumerate(cases):
        n_ids = tokenizer.encode(f" {k_key}={k_val}.", add_special_tokens=False)
        d_ids = tokenizer.encode(f" {d_key}={d_val}.", add_special_tokens=False)
        ia_ids = tokenizer.encode(f" {ind_a}", add_special_tokens=False)
        ib_ids = tokenizer.encode(f":{ind_b}.", add_special_tokens=False)
        ic_ids = tokenizer.encode(f":{ind_shuf}.", add_special_tokens=False)
        q_pre_ids = tokenizer.encode(f" {ind_a}:{ind_b} {k_key}=", add_special_tokens=False)
        q_ans_ids = tokenizer.encode(f"{k_val}", add_special_tokens=False)
        if not n_ids or not d_ids or not ia_ids or not ib_ids or not ic_ids or not q_pre_ids or not q_ans_ids:
            raise ValueError("Tokenizer produced empty segment for retrieval probe template (`B14`)")

        core_len = (
            len(n_ids)
            + len(d_ids)
            + len(ia_ids)
            + len(ib_ids)
            + len(ia_ids)
            + len(ic_ids)
            + len(q_pre_ids)
            + len(q_ans_ids)
        )
        if core_len + 6 > seq_i:
            raise ValueError(
                f"seqlen_diag={seq_i} too short to retain intact needle/distractor/induction/answer spans "
                f"(core tokenized length={core_len} + 6 min filler > {seq_i}, `B14`)."
            )
        budget_fill = seq_i - core_len
        depth_frac = (0.15, 0.45, 0.70)[ci]
        pre_n = max(2, min(budget_fill - 4, int(budget_fill * depth_frac)))
        mid_n = max(2, (budget_fill - pre_n) // 2)
        post_n = budget_fill - pre_n - mid_n

        def _tile_fill(n_tok: int, offset: int) -> list[int]:
            return [filler_ids[(offset + j) % len(filler_ids)] for j in range(n_tok)]

        seq: list[int] = []
        ans_m: list[bool] = []
        dist_m: list[bool] = []
        ind_m: list[bool] = []
        ind_cm: list[bool] = []
        prot_m: list[bool] = []

        def _append_seg(
            toks: list[int],
            is_ans: bool = False,
            is_dist: bool = False,
            is_ind: bool = False,
            is_ic: bool = False,
            is_prot: bool = False,
            _seq: list[int] = seq,
            _ans_m: list[bool] = ans_m,
            _dist_m: list[bool] = dist_m,
            _ind_m: list[bool] = ind_m,
            _ind_cm: list[bool] = ind_cm,
            _prot_m: list[bool] = prot_m,
        ) -> None:
            _seq.extend(toks)
            _ans_m.extend([is_ans] * len(toks))
            _dist_m.extend([is_dist] * len(toks))
            _ind_m.extend([is_ind] * len(toks))
            _ind_cm.extend([is_ic] * len(toks))
            _prot_m.extend([is_prot] * len(toks))

        _append_seg(_tile_fill(pre_n, seed_i + ci * 13))
        _append_seg(n_ids, is_ans=True)
        _append_seg(ia_ids)
        _append_seg(ic_ids, is_ic=True)
        _append_seg(_tile_fill(mid_n, seed_i + ci * 31))
        _append_seg(d_ids, is_dist=True)
        _append_seg(ia_ids)
        _append_seg(ib_ids, is_ind=True)
        _append_seg(_tile_fill(post_n, seed_i + ci * 43))
        ans_start = len(seq) + len(q_pre_ids)
        _append_seg(q_pre_ids, is_prot=False)
        _append_seg(q_ans_ids, is_prot=True)

        rows_ids.append(seq)
        rows_ans_src.append(ans_m)
        rows_dist.append(dist_m)
        rows_ind.append(ind_m)
        rows_ind_ctrl.append(ind_cm)
        rows_prot.append(prot_m)
        target_spans.append((ans_start, seq_i))

    prot_t = torch.tensor(rows_prot, dtype=torch.bool, device=dev)
    return {
        "input_ids": torch.tensor(rows_ids, dtype=torch.int64, device=dev),
        "answer_source_mask": torch.tensor(rows_ans_src, dtype=torch.bool, device=dev),
        "distractor_mask": torch.tensor(rows_dist, dtype=torch.bool, device=dev),
        "induction_mask": torch.tensor(rows_ind, dtype=torch.bool, device=dev),
        "induction_control_mask": torch.tensor(rows_ind_ctrl, dtype=torch.bool, device=dev),
        "protected_token_mask": prot_t,
        "protected_pred_mask": _shift_target_mask_to_pred_positions_v80(prot_t),
        "target_spans": target_spans,
    }


@torch.no_grad()
def evaluate_protected_retrieval_em_v80(
    model: nn.Module,
    input_ids: Tensor,
    protected_token_mask: Tensor,
    *,
    h_teacher: Tensor | None = None,
    vocab_chunk_size: int = 8192,
) -> dict[str, float]:
    """Compute exact chunked-vocab next-token EM, first-miss rate, target logit margin & protected KL."""
    bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    lm_head_w = model.get_output_embeddings().weight.detach()
    v_size = int(lm_head_w.size(0))
    v_chk_raw = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    v_chk = min(v_chk_raw, max(1, v_size - 1)) if v_size > 1 else 1

    h_s = _extract_model_final_hidden_v80(model, input_ids).view(bsz, t_len, -1)
    h_pred = h_s[:, :-1, :].reshape(-1, int(h_s.size(-1)))
    tgt_ids = input_ids[:, 1:].reshape(-1)
    p_mask = protected_token_mask[:, 1:].to(device=dev, dtype=torch.bool).reshape(-1)

    n_pred = int(h_pred.size(0))
    best_val = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
    best_tok = torch.zeros((n_pred,), device=dev, dtype=torch.int64)
    tgt_logit = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
    rival_logit = torch.full((n_pred,), float("-inf"), device=dev, dtype=torch.float64)
    h_f64 = h_pred.to(dtype=torch.float64)
    for v0 in range(0, v_size, v_chk):
        v1 = min(v_size, v0 + v_chk)
        logits_b = h_f64 @ lm_head_w[v0:v1].to(dtype=torch.float64).t()
        blk_max, blk_arg = logits_b.max(dim=-1)
        upd = blk_max > best_val
        best_val = torch.where(upd, blk_max, best_val)
        best_tok = torch.where(upd, blk_arg + v0, best_tok)
        v_ids = torch.arange(v0, v1, device=dev, dtype=torch.int64).unsqueeze(0)
        is_tgt = v_ids == tgt_ids.unsqueeze(1)
        t_blk = torch.where(is_tgt, logits_b, torch.full_like(logits_b, float("-inf"))).amax(dim=-1)
        r_blk = torch.where(~is_tgt, logits_b, torch.full_like(logits_b, float("-inf"))).amax(dim=-1)
        tgt_logit = torch.maximum(tgt_logit, t_blk)
        rival_logit = torch.maximum(rival_logit, r_blk)

    tok_hit = (best_tok == tgt_ids) & p_mask
    p_cnt = p_mask.to(dtype=torch.float64).sum().clamp_min(1.0)
    tok_em = float((tok_hit.to(dtype=torch.float64).sum() / p_cnt).item())
    span_hit_b = ((best_tok == tgt_ids) | (~p_mask)).view(bsz, t_len - 1).all(dim=-1)
    has_span_b = p_mask.view(bsz, t_len - 1).any(dim=-1)
    exact_span_em = float(
        (
            (span_hit_b & has_span_b).to(dtype=torch.float64).sum()
            / has_span_b.to(dtype=torch.float64).sum().clamp_min(1.0)
        ).item()
    )
    margin_vec = torch.where(
        p_mask & torch.isfinite(tgt_logit) & torch.isfinite(rival_logit),
        tgt_logit - rival_logit,
        torch.zeros_like(tgt_logit),
    )
    mean_margin = float((margin_vec.sum() / p_cnt).item())

    out_d: dict[str, float] = {
        "protected_token_em": tok_em,
        "protected_span_em": exact_span_em,
        "protected_first_miss_rate": 1.0 - exact_span_em,
        "protected_mean_logit_margin": mean_margin,
    }
    if h_teacher is not None:
        h_t_pred = h_teacher.view(bsz, t_len, -1)[:, :-1, :].reshape(-1, int(h_s.size(-1)))
        kl_p, _ = streamed_terminal_kl_from_hidden_v80(
            h_t_pred, h_pred, lm_head_w, vocab_chunk_size=v_chk, token_weights=p_mask.to(dtype=torch.float64)
        )
        out_d["protected_answer_kl"] = float(kl_p.item())
    return out_d
