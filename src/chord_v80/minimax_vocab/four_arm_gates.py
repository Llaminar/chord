# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""4-arm vocabulary-swap isolation (TT/TS/ST/SS) and strict Review Gap #1 acceptance gates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

import torch
import torch.nn as nn

from chord_v80.minimax_vocab.bregman_eval import evaluate_streamed_bregman_decomposition_v80
from chord_v80.minimax_vocab.config import (
    _INT_DTYPES,
    CANONICAL_DOMAINS_V80,
    MinimaxVocabConfigV80,
    _check_float,
    _check_int,
)
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80
from chord_v80.minimax_vocab.vocab_module import StratifiedMultiSubspaceVocabV80


def _unwrap_lm_backbone_v80(model: nn.Module) -> nn.Module:
    """Resolve causal LM backbone across Qwen3.5 VLM/LM, Qwen2, and miniature test models."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None:
            return lm
        if hasattr(inner, "embed_tokens") or hasattr(inner, "layers"):
            return inner
    return model


def _get_embed_and_head_refs_v80(model: nn.Module) -> tuple[nn.Module, str, nn.Module, str]:
    """Return ``(embed_parent, embed_attr, head_parent, head_attr)`` for safe temporary vocab swap."""
    bb = _unwrap_lm_backbone_v80(model)
    if hasattr(bb, "embed_tokens"):
        e_parent, e_attr = bb, "embed_tokens"
    elif hasattr(model, "embed_tokens"):
        e_parent, e_attr = model, "embed_tokens"
    elif hasattr(model, "tok_emb"):
        e_parent, e_attr = model, "tok_emb"
    else:
        raise AttributeError(f"Cannot locate input embedding on {type(model).__name__}")
    if hasattr(model, "lm_head"):
        h_parent, h_attr = model, "lm_head"
    else:
        raise AttributeError(f"Cannot locate lm_head on {type(model).__name__}")
    return e_parent, e_attr, h_parent, h_attr


@torch.no_grad()
def _forward_final_hidden_v80(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Extract final pre-``lm_head`` hidden states ``[B, T, d]`` without computing ``[B, T, V]`` logits."""
    if hasattr(model, "forward_hidden") and callable(model.forward_hidden):
        return model.forward_hidden(input_ids)
    bb = _unwrap_lm_backbone_v80(model)
    out = bb(input_ids=input_ids, use_cache=False, return_dict=True)
    h = getattr(out, "last_hidden_state", None)
    if h is None:
        h = out[0]
    return h


@torch.no_grad()
def evaluate_four_arm_vocab_swap_v80(
    teacher_model: nn.Module,
    student_backbone_model: nn.Module,
    student_vocab: StratifiedMultiSubspaceVocabV80,
    domain_token_batches: Mapping[str, Sequence[torch.Tensor]],
    taxonomy: VocabTaxonomyV80,
    cfg: MinimaxVocabConfigV80,
    *,
    cached_base: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exact 4-arm tied vocab-swap isolation (``TT``, ``TS``, ``ST``, ``SS``) + fixed-hidden output-only swap."""
    t_ep, t_ea, t_hp, t_ha = _get_embed_and_head_refs_v80(teacher_model)
    s_ep, s_ea, _, _ = _get_embed_and_head_refs_v80(student_backbone_model)
    orig_t_emb = getattr(t_ep, t_ea)
    orig_s_emb = getattr(s_ep, s_ea)
    t_head = getattr(t_hp, t_ha)
    w_teacher = t_head.weight.detach()
    b_teacher = None if getattr(t_head, "bias", None) is None else t_head.bias.detach()
    dev = w_teacher.device
    s_emb_wrap = student_vocab.as_input_embedding_wrapper()

    def _capture_domain_hiddens(
        mod: nn.Module, seqs: Sequence[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        hs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for seq in seqs:
            if seq.dtype not in _INT_DTYPES:
                raise ValueError(f"Evaluation token batch must have an integer dtype, got {seq.dtype}")
            seq_d = seq.to(device=dev, dtype=torch.int64)
            if seq_d.ndim != 2 or int(seq_d.shape[1]) < 2:
                raise ValueError(f"Evaluation token batch must be [B, T>=2], got {tuple(seq_d.shape)}")
            h = _forward_final_hidden_v80(mod, seq_d[:, :-1])
            hs.append(h.reshape(-1, int(h.shape[-1])))
            ys.append(seq_d[:, 1:].reshape(-1))
        return hs, ys

    same_backbone = student_backbone_model is teacher_model
    per_domain: dict[str, Any] = {}
    try:
        for d_name, seqs in domain_token_batches.items():
            if cached_base is not None and d_name in cached_base:
                entry = cached_base[d_name]
                h_tt, y_list, m_tt, m_st = entry["h_tt"], entry["y_list"], entry["m_tt"], entry["m_st"]
            else:
                setattr(t_ep, t_ea, orig_t_emb)
                h_tt, y_list = _capture_domain_hiddens(teacher_model, seqs)
                m_tt = evaluate_streamed_bregman_decomposition_v80(
                    w_teacher, w_teacher, h_tt, h_tt, y_list, taxonomy, cfg,
                    teacher_bias=b_teacher, student_bias=b_teacher,
                )
                if same_backbone:
                    m_st = dict(m_tt)
                else:
                    setattr(s_ep, s_ea, orig_t_emb)
                    h_st, _ = _capture_domain_hiddens(student_backbone_model, seqs)
                    setattr(s_ep, s_ea, orig_s_emb)
                    m_st = evaluate_streamed_bregman_decomposition_v80(
                        w_teacher, w_teacher, h_tt, h_st, y_list, taxonomy, cfg,
                        teacher_bias=b_teacher, student_bias=b_teacher,
                    )
                if cached_base is not None:
                    cached_base[d_name] = {"h_tt": h_tt, "y_list": y_list, "m_tt": m_tt, "m_st": m_st}

            setattr(t_ep, t_ea, s_emb_wrap)
            h_ts, _ = _capture_domain_hiddens(teacher_model, seqs)
            setattr(t_ep, t_ea, orig_t_emb)

            if same_backbone:
                h_ss = h_ts
            else:
                setattr(s_ep, s_ea, s_emb_wrap)
                h_ss, _ = _capture_domain_hiddens(student_backbone_model, seqs)
                setattr(s_ep, s_ea, orig_s_emb)

            m_ts = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, student_vocab, h_tt, h_ts, y_list, taxonomy, cfg, teacher_bias=b_teacher
            )
            m_ts_fixed = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, student_vocab, h_tt, h_tt, y_list, taxonomy, cfg, teacher_bias=b_teacher
            )
            m_ss = (
                dict(m_ts)
                if same_backbone
                else evaluate_streamed_bregman_decomposition_v80(
                    w_teacher, student_vocab, h_tt, h_ss, y_list, taxonomy, cfg, teacher_bias=b_teacher
                )
            )

            dn_ts = m_ts["excess_nll"]
            dn_ts_fixed = m_ts_fixed["excess_nll"]
            dn_st = m_st["excess_nll"]
            dn_ss = m_ss["excess_nll"]
            nll_interaction = dn_ss - dn_ts - dn_st
            input_embed_shift_nll = dn_ts - dn_ts_fixed
            per_domain[d_name] = {
                "TT": m_tt,
                "TS": m_ts,
                "TS_fixed_hidden_output_only": m_ts_fixed,
                "ST": m_st,
                "SS": m_ss,
                "exact_nll_accounting": {
                    "delta_nll_vocab_only_TS": dn_ts,
                    "delta_nll_output_only_TS_fixed_hidden": dn_ts_fixed,
                    "delta_nll_tied_input_embed_shift": input_embed_shift_nll,
                    "delta_nll_backbone_only_ST": dn_st,
                    "delta_nll_full_SS": dn_ss,
                    "nll_interaction_MV09": nll_interaction,
                    "identity_residual": abs(dn_ss - (dn_ts + dn_st + nll_interaction)),
                },
            }
    finally:
        setattr(t_ep, t_ea, orig_t_emb)
        setattr(s_ep, s_ea, orig_s_emb)

    return per_domain


def check_gap1_acceptance_gates_v80(
    *,
    total_params: int,
    max_total_params: int,
    domain_reports: Mapping[str, Mapping[str, Any]],
    vocab_params: int | None = None,
    max_vocab_params: int | None = None,
    compilation_verified: bool = True,
    four_arm_verified: bool | None = None,
    downstream_teacher_acc: float | None = None,
    downstream_student_acc: float | None = None,
    downstream_teacher_correct: int | None = None,
    downstream_student_correct: int | None = None,
    downstream_total_examples: int | None = None,
    downstream_protocol_verified: bool | None = None,
    gpu_purity_verified: bool | None = None,
    required_domains: Sequence[str] = CANONICAL_DOMAINS_V80,
) -> dict[str, Any]:
    """Exact Review Gap #1 acceptance gates (``MV13``, ``MV44``-``MV46``)."""
    _check_int(total_params, "total_params", min_val=1)
    _check_int(max_total_params, "max_total_params", min_val=1)
    if not isinstance(compilation_verified, bool):
        raise ValueError(f"compilation_verified must be a strict bool, got {compilation_verified!r}")
    if four_arm_verified is not None and not isinstance(four_arm_verified, bool):
        raise ValueError(f"four_arm_verified must be a strict bool or None, got {four_arm_verified!r}")
    if downstream_protocol_verified is not None and not isinstance(downstream_protocol_verified, bool):
        raise ValueError(
            f"downstream_protocol_verified must be a strict bool or None, got {downstream_protocol_verified!r}"
        )
    if gpu_purity_verified is not None and not isinstance(gpu_purity_verified, bool):
        raise ValueError(f"gpu_purity_verified must be a strict bool or None, got {gpu_purity_verified!r}")

    param_ok = total_params <= max_total_params
    vocab_ok: bool | None = None
    if vocab_params is not None or max_vocab_params is not None:
        if vocab_params is None or max_vocab_params is None:
            raise ValueError("vocab_params and max_vocab_params must be provided together")
        _check_int(vocab_params, "vocab_params", min_val=1)
        _check_int(max_vocab_params, "max_vocab_params", min_val=1)
        vocab_ok = vocab_params <= max_vocab_params

    all_dom_present = all(d in domain_reports for d in required_domains)
    log_5pct = math.log(21.0 / 20.0)

    required_domain_keys = (
        "excess_nll",
        "forward_kl",
        "teacher_nll",
        "student_nll",
        "scored_tokens",
        "decomposition_verified",
    )
    metrics_finite = len(domain_reports) > 0
    evidence_keys_complete = len(domain_reports) > 0
    kl_nonneg = len(domain_reports) > 0
    nll_nonneg = len(domain_reports) > 0
    nll_consistent = len(domain_reports) > 0
    finite_dnlls: dict[str, float] = {}
    decomp_ok = len(domain_reports) > 0
    for d_name, rep in domain_reports.items():
        if not isinstance(rep, Mapping):
            metrics_finite = False
            evidence_keys_complete = False
            kl_nonneg = False
            nll_nonneg = False
            nll_consistent = False
            decomp_ok = False
            continue
        if not all(k in rep for k in required_domain_keys):
            evidence_keys_complete = False
            metrics_finite = False
        raw_dnll = rep.get("excess_nll")
        dnll_val_ok = False
        ex_v = 0.0
        if isinstance(raw_dnll, bool) or not isinstance(raw_dnll, (int, float)) or not math.isfinite(float(raw_dnll)):
            metrics_finite = False
        else:
            ex_v = float(raw_dnll)
            finite_dnlls[str(d_name)] = ex_v
            dnll_val_ok = True
        parsed_nums: dict[str, float] = {}
        for req_num in ("forward_kl", "teacher_nll", "student_nll"):
            val_k = rep.get(req_num)
            if isinstance(val_k, bool) or not isinstance(val_k, (int, float)) or not math.isfinite(float(val_k)):
                metrics_finite = False
            else:
                fv = float(val_k)
                parsed_nums[req_num] = fv
                if req_num == "forward_kl" and fv < -1e-12:
                    kl_nonneg = False
                if req_num in ("teacher_nll", "student_nll") and fv < -1e-12:
                    nll_nonneg = False
        if dnll_val_ok and ("teacher_nll" in parsed_nums) and ("student_nll" in parsed_nums):
            t_v = parsed_nums["teacher_nll"]
            s_v = parsed_nums["student_nll"]
            nll_scale = max(abs(t_v), abs(s_v))
            cons_tol = max(1e-6, 1e-11 * nll_scale)
            if abs(ex_v - (s_v - t_v)) > cons_tol:
                nll_consistent = False
        else:
            nll_consistent = False
        st_k = rep.get("scored_tokens")
        if isinstance(st_k, bool) or not isinstance(st_k, int) or st_k < 1:
            metrics_finite = False
        dv = rep.get("decomposition_verified")
        if not (isinstance(dv, bool) and dv is True):
            decomp_ok = False

    if four_arm_verified is False:
        decomp_ok = False
        metrics_finite = False

    if (
        metrics_finite
        and evidence_keys_complete
        and kl_nonneg
        and nll_nonneg
        and nll_consistent
        and len(finite_dnlls) == len(domain_reports)
    ):
        worst_dom: str | None = max(finite_dnlls.keys(), key=lambda k: finite_dnlls[k])
        max_dnll: float | None = finite_dnlls[worst_dom]
        ppl_lt_5pct = bool(all_dom_present and decomp_ok and (max_dnll < log_5pct))
        try:
            rp_pct_raw = 100.0 * math.expm1(max_dnll)
            max_rel_ppl_pct: float | None = rp_pct_raw if math.isfinite(rp_pct_raw) else None
        except OverflowError:
            max_rel_ppl_pct = None
    else:
        worst_dom = None
        max_dnll = None
        ppl_lt_5pct = False
        max_rel_ppl_pct = None

    ds_drop: float | None = None
    ds_ok: bool | None = None
    if (
        downstream_teacher_correct is not None
        or downstream_student_correct is not None
        or downstream_total_examples is not None
    ):
        if (
            downstream_teacher_correct is None
            or downstream_student_correct is None
            or downstream_total_examples is None
        ):
            raise ValueError(
                "downstream_teacher_correct, downstream_student_correct, and downstream_total_examples "
                "must be provided together"
            )
        tot_ex = _check_int(downstream_total_examples, "downstream_total_examples", min_val=1)
        t_cor = _check_int(downstream_teacher_correct, "downstream_teacher_correct", min_val=0, max_val=tot_ex)
        s_cor = _check_int(downstream_student_correct, "downstream_student_correct", min_val=0, max_val=tot_ex)
        ds_drop = float(t_cor - s_cor) / float(tot_ex)
        ds_ok = bool(100 * (t_cor - s_cor) < tot_ex)
    elif downstream_teacher_acc is not None and downstream_student_acc is not None:
        acc_t = _check_float(downstream_teacher_acc, "downstream_teacher_acc", min_val=0.0, max_val=1.0)
        acc_s = _check_float(downstream_student_acc, "downstream_student_acc", min_val=0.0, max_val=1.0)
        ds_drop = acc_t - acc_s
        ds_ok = bool((Decimal(str(acc_t)) - Decimal(str(acc_s))) < Decimal("0.01"))
    elif downstream_teacher_acc is not None or downstream_student_acc is not None:
        raise ValueError("downstream_teacher_acc and downstream_student_acc must be provided together")

    vocab_pass_eff = True if vocab_ok is None else vocab_ok
    any_checked_failed = (
        (not param_ok)
        or (not vocab_pass_eff)
        or (not all_dom_present)
        or (not evidence_keys_complete)
        or (not metrics_finite)
        or (not kl_nonneg)
        or (not nll_nonneg)
        or (not nll_consistent)
        or (not ppl_lt_5pct)
        or (not decomp_ok)
        or (not compilation_verified)
        or (four_arm_verified is False)
        or (ds_ok is False)
        or (downstream_protocol_verified is False)
        or (gpu_purity_verified is False)
    )
    overall: bool | None
    if any_checked_failed:
        overall = False
    elif four_arm_verified is None or ds_ok is None or gpu_purity_verified is None:
        overall = None
    else:
        overall = True

    if ds_ok is None:
        ds_cert_level = "not_supplied"
    elif downstream_protocol_verified is True:
        ds_cert_level = "full_five_task_paired_ci"
    else:
        ds_cert_level = "aggregate_score_only"

    return {
        "parameter_cap_pass": param_ok,
        "vocab_budget_pass": vocab_ok,
        "compilation_verified": compilation_verified,
        "four_arm_verified": four_arm_verified,
        "evidence_complete": (
            evidence_keys_complete
            and (four_arm_verified is not None)
            and (ds_ok is not None)
            and (gpu_purity_verified is not None)
        ),
        "metrics_finite": metrics_finite,
        "kl_nonnegative": kl_nonneg,
        "nll_nonnegative": nll_nonneg,
        "nll_consistent": nll_consistent,
        "all_domains_present": all_dom_present,
        "log_5pct_threshold": log_5pct,
        "worst_domain": worst_dom,
        "max_excess_nll": max_dnll,
        "max_relative_ppl_change_pct": max_rel_ppl_pct,
        "all_domains_ppl_lt_5pct": ppl_lt_5pct,
        "downstream_acc_drop": ds_drop,
        "downstream_drop_lt_1pp": ds_ok,
        "downstream_protocol_verified": downstream_protocol_verified,
        "downstream_certification_level": ds_cert_level,
        "full_experimental_protocol_certified": bool((overall is True) and (downstream_protocol_verified is True)),
        "decomposition_verified": decomp_ok,
        "gpu_purity_verified": gpu_purity_verified,
        "overall_pass": overall,
    }
