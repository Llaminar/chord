# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Controlled multi-domain live HuggingFace minimax vocabulary benchmark runner (Exp A-F)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn

from chord_v80.minimax_vocab.benchmark_utils import (
    _audit_deployed_model_params_v80,
    _count_scored_tokens_v80,
    _is_four_arm_valid_v80,
    _measure_model_param_breakdown_v80,
    _pack_domain_token_streams_v80,
    _pack_domain_token_streams_with_doc_count_v80,
    _parse_downstream_callback_v80,
    _split_train_cal_val_docs_v80,
)
from chord_v80.minimax_vocab.config import (
    _MAX_VALID_SEED,
    CANONICAL_DOMAINS_V80,
    MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
    QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
    QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
    QWEN35_0P8B_HIDDEN_SIZE,
    QWEN35_0P8B_VOCAB_SIZE,
    MinimaxVocabConfigV80,
    _assert_strict_rfc8259_json,
    _check_int,
    _save_json_atomic,
    _select_live_cuda_dtype,
)
from chord_v80.minimax_vocab.exp_arms import (
    _build_live_provenance_envelope_v80,
    _evaluate_o6_repair_v80,
    build_exp_b_comparator_arms_v80,
)
from chord_v80.minimax_vocab.four_arm_gates import (
    _forward_final_hidden_v80,
    _get_embed_and_head_refs_v80,
    check_gap1_acceptance_gates_v80,
    evaluate_four_arm_vocab_swap_v80,
)
from chord_v80.minimax_vocab.ledger import StratifiedVocabPlanV80
from chord_v80.minimax_vocab.stats_svd import StreamedMultiDomainStatsV80
from chord_v80.minimax_vocab.taxonomy import build_vocab_taxonomy_v80
from chord_v80.minimax_vocab.vocab_module import StratifiedMultiSubspaceVocabV80


@torch.no_grad()
def run_live_hf_minimax_vocab_benchmark_v80(
    hf_model: str,
    *,
    cfg: MinimaxVocabConfigV80,
    max_vocab_params: int | None = None,
    fixed_core_params: int | None = None,
    max_total_params: int | None = None,
    n_cal_tokens: int = 81920,
    n_eval_tokens_per_domain: int = 8192,
    n_val_tokens_per_domain: int | None = None,
    seq_len: int = 256,
    student_backbone_model: nn.Module | None = None,
    o6_repair_fn: Callable[
        [StratifiedMultiSubspaceVocabV80, Mapping[str, Any]],
        tuple[StratifiedMultiSubspaceVocabV80, int] | tuple[StratifiedMultiSubspaceVocabV80, int, Mapping[str, Any]],
    ]
    | None = None,
    downstream_eval_fn: Callable[[nn.Module, nn.Module, StratifiedMultiSubspaceVocabV80], Mapping[str, Any]]
    | None = None,
    output_json: str | None = None,
    seed: int = 20260801,
) -> dict[str, Any]:
    """Run controlled live HF Gap #1 benchmark (Exp A-F) with disjoint val model selection."""
    if not isinstance(hf_model, str) or not hf_model.strip() or "\x00" in hf_model:
        raise ValueError(f"hf_model must be a clean non-empty locator, got {hf_model!r}")
    cfg.validate()
    _check_int(n_cal_tokens, "n_cal_tokens", min_val=10)
    if n_cal_tokens % len(CANONICAL_DOMAINS_V80) != 0:
        raise ValueError(f"n_cal_tokens ({n_cal_tokens}) must be divisible by {len(CANONICAL_DOMAINS_V80)}")
    _check_int(n_eval_tokens_per_domain, "n_eval_tokens_per_domain", min_val=16)
    per_dom_cal = n_cal_tokens // len(CANONICAL_DOMAINS_V80)
    val_tok_per_dom = (
        min(n_eval_tokens_per_domain, max(5, per_dom_cal))
        if n_val_tokens_per_domain is None
        else _check_int(n_val_tokens_per_domain, "n_val_tokens_per_domain", min_val=1)
    )
    _check_int(seq_len, "seq_len", min_val=8)
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    if max_vocab_params is not None:
        _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    if fixed_core_params is not None:
        _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    if max_total_params is not None:
        _check_int(max_total_params, "max_total_params", min_val=1)

    from datasets import load_dataset  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "AGENTS.md Rule 1 fail-closed: run_live_hf_minimax_vocab_benchmark_v80 requires an active CUDA GPU."
        )
    dev = torch.device("cuda")
    load_dt = _select_live_cuda_dtype(dev)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(dev)

    tok = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    )
    eval_backbone = model if student_backbone_model is None else student_backbone_model.to(dev).eval()
    backbone_mode = (
        "teacher_backbone_vocab_isolation" if student_backbone_model is None else "distinct_student_backbone"
    )

    _, _, h_parent, h_attr = _get_embed_and_head_refs_v80(model)
    lm_head = getattr(h_parent, h_attr)
    w_teacher = lm_head.weight.detach()
    b_teacher = None if getattr(lm_head, "bias", None) is None else lm_head.bias.detach()
    v_size, d_hid = int(w_teacher.shape[0]), int(w_teacher.shape[1])

    total_teacher_params, teacher_vocab_params, teacher_core_params, teacher_is_tied = (
        _measure_model_param_breakdown_v80(model)
    )
    _, _, actual_deployed_core_params, _ = _measure_model_param_breakdown_v80(eval_backbone)

    if max_vocab_params is None:
        max_vp = (
            QWEN35_0P8B_CAND_A_VOCAB_PARAMS
            if (v_size == QWEN35_0P8B_VOCAB_SIZE and d_hid == QWEN35_0P8B_HIDDEN_SIZE)
            else int(round(0.46 * (v_size * d_hid)))
        )
    else:
        max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)

    if fixed_core_params is not None and fixed_core_params != actual_deployed_core_params:
        raise ValueError(
            f"fixed_core_params ({fixed_core_params}) does not match actual deployed backbone non-vocab "
            f"core parameters ({actual_deployed_core_params}); pass a compressed student_backbone_model "
            "instead of overriding core params"
        )
    core_p = actual_deployed_core_params
    is_qwen35_ref = (v_size == QWEN35_0P8B_VOCAB_SIZE) and (d_hid == QWEN35_0P8B_HIDDEN_SIZE)
    if max_total_params is None:
        max_tp = QWEN35_0P8B_CAND_A_TOTAL_PARAMS if is_qwen35_ref else (core_p + max_vp)
    else:
        max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
    if core_p >= max_tp:
        raise ValueError(
            f"Actual deployed non-vocab core_params ({core_p}) >= max_total_params ({max_tp}); "
            "cannot certify total parameter cap without a compressed student_backbone_model"
        )
    eff_max_vp = min(max_vp, max_tp - core_p)

    wt_tr_all = [
        str(r["text"])
        for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        if len(str(r["text"]).strip()) > 60
    ]
    wt_te = [
        str(r["text"])
        for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        if len(str(r["text"]).strip()) > 60
    ]
    gsm_tr_all = [
        f"Question: {r['question']}\nAnswer: {r['answer']}\n"
        for r in load_dataset("openai/gsm8k", "main", split="train")
    ]
    gsm_te = [
        f"Question: {r['question']}\nAnswer: {r['answer']}\n"
        for r in load_dataset("openai/gsm8k", "main", split="test")
    ]
    mbpp_tr_all = [str(r["code"]) for r in load_dataset("google-research-datasets/mbpp", "full", split="train")]
    mbpp_te = [str(r["code"]) for r in load_dataset("google-research-datasets/mbpp", "full", split="test")]

    json_tr_all = [
        f'{{"record_id": {i}, "service": "shard_{i % 17}", "metrics": {{"latency_ms": {1.25 * (i + 1):.2f}, '
        f'"ok": {"true" if i % 2 == 0 else "false"}}}, "tags": ["v80", "k_{i % 31}"]}}\n'
        for i in range(1, 1600)
    ]
    json_te = [
        f'{{"record_id": {5000 + i}, "service": "eval_node_{i % 19}", '
        f'"metrics": {{"latency_ms": {0.85 * (i + 3):.2f}, "ok": {"true" if i % 3 != 0 else "false"}}}, '
        f'"tags": ["heldout", "m_{i % 29}"]}}\n'
        for i in range(1, 600)
    ]
    multi_tr_all = [
        f"中文数据第{i}条：大规模语言模型词表压缩与多语言覆盖分析。Русский текст номер {i}: "
        f"минимаксная оптимизация словаря. النص العربي رقم {i}: ضغط المفردات متعدد اللغات. "
        f"हिन्दी वाक्य संख्या {i}: बहुभाषी शब्दावली संपीड़न। Français numéro {i}: résumé multilingue.\n"
        for i in range(1, 1400)
    ]
    multi_te = [
        f"评估样本{5000 + i}：跨脚本词表表示与困惑度保持。Тестовый абзац {5000 + i}: "
        f"равномерное сохранение качества на редких скриптах. عينة اختبار {5000 + i}: "
        f"تقييم الأداء عبر النصوص المختلفة. परीक्षण अनुच्छेद {5000 + i}: "
        f"सटीक बहुभाषी मूल्यांकन। Español prueba {5000 + i}: evaluación controlada.\n"
        for i in range(1, 500)
    ]

    train_all = {
        "prose": wt_tr_all,
        "math": gsm_tr_all,
        "code": mbpp_tr_all,
        "json": json_tr_all,
        "multilingual": multi_tr_all,
    }
    cal_texts: dict[str, list[str]] = {}
    val_texts: dict[str, list[str]] = {}
    for d in CANONICAL_DOMAINS_V80:
        cal_texts[d], val_texts[d] = _split_train_cal_val_docs_v80(train_all[d], d)
    tst_texts = {"prose": wt_te, "math": gsm_te, "code": mbpp_te, "json": json_te, "multilingual": multi_te}

    cal_batches_uniform = {
        d: _pack_domain_token_streams_v80(tok, cal_texts[d], seq_len=seq_len, target_scored_tokens=per_dom_cal)
        for d in CANONICAL_DOMAINS_V80
    }
    cal_batches_eng_only = {
        "prose": _pack_domain_token_streams_v80(
            tok, cal_texts["prose"], seq_len=seq_len, target_scored_tokens=n_cal_tokens
        )
    }
    val_batches = {
        d: _pack_domain_token_streams_v80(tok, val_texts[d], seq_len=seq_len, target_scored_tokens=val_tok_per_dom)
        for d in CANONICAL_DOMAINS_V80
    }
    tst_batches: dict[str, list[torch.Tensor]] = {}
    tst_consumed_docs: dict[str, int] = {}
    for d in CANONICAL_DOMAINS_V80:
        tb_d, doc_d = _pack_domain_token_streams_with_doc_count_v80(
            tok, tst_texts[d], seq_len=seq_len, target_scored_tokens=n_eval_tokens_per_domain
        )
        tst_batches[d] = tb_d
        tst_consumed_docs[d] = doc_d

    eng_cal_scored = _count_scored_tokens_v80(cal_batches_eng_only["prose"])
    if eng_cal_scored != n_cal_tokens:
        raise ValueError(
            f"English-only calibration corpus shortfall: packed {eng_cal_scored} != requested {n_cal_tokens}"
        )
    for d in CANONICAL_DOMAINS_V80:
        c_got = _count_scored_tokens_v80(cal_batches_uniform[d])
        if c_got != per_dom_cal:
            raise ValueError(
                f"Multidomain calibration shortfall for '{d}': packed {c_got} != requested {per_dom_cal}"
            )
        v_got = _count_scored_tokens_v80(val_batches[d])
        if v_got != val_tok_per_dom:
            raise ValueError(
                f"Validation corpus shortfall for '{d}': packed {v_got} != requested {val_tok_per_dom}"
            )
        t_got = _count_scored_tokens_v80(tst_batches[d])
        if t_got != n_eval_tokens_per_domain:
            raise ValueError(
                f"Held-out test shortfall for '{d}': packed {t_got} != requested {n_eval_tokens_per_domain}"
            )

    ref_cnt_dev = torch.zeros((v_size,), device=dev, dtype=torch.float64)
    for seqs in cal_batches_uniform.values():
        for seq in seqs:
            flat_t = seq.to(device=dev, dtype=torch.int64).reshape(-1)
            in_b = (flat_t >= 0) & (flat_t < v_size)
            ref_cnt_dev.scatter_add_(0, flat_t.clamp(0, v_size - 1), in_b.to(dtype=torch.float64))
    ref_cnt = ref_cnt_dev.to("cpu").tolist()

    taxonomy = build_vocab_taxonomy_v80(v_size, tokenizer=tok, reference_counts=ref_cnt, device=dev)

    stats_eng = StreamedMultiDomainStatsV80(1, v_size, d_hid, domain_names=("prose",), device=dev)
    eng_cal_hiddens: list[torch.Tensor] = []
    for seq in cal_batches_eng_only["prose"]:
        seq_d = seq.to(device=dev, dtype=torch.int64)
        x_f = seq_d[:, :-1].reshape(-1)
        h_f = _forward_final_hidden_v80(model, seq_d[:, :-1]).reshape(-1, d_hid)
        y_f = seq_d[:, 1:].reshape(-1)
        stats_eng.update_domain_batch(
            0, h_f, y_f, w_teacher, input_ids=x_f, lm_head_bias=b_teacher,
            vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
        )
        eng_cal_hiddens.append(h_f)

    stats_multi = StreamedMultiDomainStatsV80(
        len(CANONICAL_DOMAINS_V80), v_size, d_hid, domain_names=CANONICAL_DOMAINS_V80, device=dev
    )
    domain_cal_hiddens: list[list[torch.Tensor]] = []
    for d_idx, d_name in enumerate(CANONICAL_DOMAINS_V80):
        d_hs: list[torch.Tensor] = []
        for seq in cal_batches_uniform[d_name]:
            seq_d = seq.to(device=dev, dtype=torch.int64)
            x_f = seq_d[:, :-1].reshape(-1)
            h_f = _forward_final_hidden_v80(model, seq_d[:, :-1]).reshape(-1, d_hid)
            y_f = seq_d[:, 1:].reshape(-1)
            stats_multi.update_domain_batch(
                d_idx, h_f, y_f, w_teacher, input_ids=x_f, lm_head_bias=b_teacher,
                vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
            )
            d_hs.append(h_f)
        domain_cal_hiddens.append(d_hs)

    arms = build_exp_b_comparator_arms_v80(
        w_teacher=w_teacher,
        b_teacher=b_teacher,
        taxonomy=taxonomy,
        stats_eng=stats_eng,
        stats_multi=stats_multi,
        eng_cal_hiddens=eng_cal_hiddens,
        domain_cal_hiddens=domain_cal_hiddens,
        ref_cnt=ref_cnt,
        cal_batches_eng_only=cal_batches_eng_only,
        eff_max_vp=eff_max_vp,
        core_p=core_p,
        max_tp=max_tp,
        cfg=cfg,
        deploy_dtype=load_dt,
        dev=dev,
    )

    valid_arms = [a for a in arms if a["compile_ok"]]
    if not valid_arms:
        raise RuntimeError(
            "Live compilation failed closed: zero candidate arms passed numerical verification "
            f"(statuses: { {a['name']: a['compile_ok'] for a in arms} })"
        )

    primary_eval_arm = "SS" if student_backbone_model is not None else "TS"

    val_scores_by_arm: dict[str, dict[str, float | None]] = {}
    val_base_cache: dict[str, dict[str, Any]] = {}
    for arm in valid_arms:
        val_4arm = evaluate_four_arm_vocab_swap_v80(
            model, eval_backbone, arm["vocab"], val_batches, taxonomy, cfg, cached_base=val_base_cache
        )
        arm["val_four_arm_ok"] = _is_four_arm_valid_v80(val_4arm)
        raw_val_scores = {d: float(val_4arm[d][primary_eval_arm]["excess_nll"]) for d in CANONICAL_DOMAINS_V80}
        val_scores_by_arm[arm["name"]] = {d: (v if math.isfinite(v) else None) for d, v in raw_val_scores.items()}
        vals_list = list(raw_val_scores.values())
        arm["val_worst_excess_nll"] = (
            max(vals_list) if (arm["val_four_arm_ok"] and all(math.isfinite(x) for x in vals_list)) else float("inf")
        )

    val_valid_arms = [
        a for a in valid_arms if a["val_four_arm_ok"] and math.isfinite(float(a["val_worst_excess_nll"]))
    ]
    if not val_valid_arms:
        raise RuntimeError(
            "Live validation failed closed: zero candidate arms passed 4-arm validation verification "
            f"(compiled_arms={[a['name'] for a in valid_arms]})"
        )
    best_arm = min(val_valid_arms, key=lambda a: float(a["val_worst_excess_nll"]))

    test_eval_by_arm: dict[str, dict[str, Any]] = {}
    test_base_cache: dict[str, dict[str, Any]] = {}
    for arm in valid_arms:
        test_eval_by_arm[arm["name"]] = evaluate_four_arm_vocab_swap_v80(
            model, eval_backbone, arm["vocab"], tst_batches, taxonomy, cfg, cached_base=test_base_cache
        )

    best_name = str(best_arm["name"])
    best_plan: StratifiedVocabPlanV80 = best_arm["plan"]
    best_eval = test_eval_by_arm[best_name]
    best_four_arm_ok = _is_four_arm_valid_v80(best_eval)
    dom_reports = {d: best_eval[d][primary_eval_arm] for d in CANONICAL_DOMAINS_V80}

    downstream_report: dict[str, Any] = {}
    ds_t_acc = ds_s_acc = None
    ds_t_cor = ds_s_cor = ds_tot = None
    ds_proto_v: bool | None = None
    if downstream_eval_fn is not None:
        raw_ds = dict(downstream_eval_fn(model, eval_backbone, best_arm["vocab"]))
        ds_t_acc, ds_s_acc, ds_t_cor, ds_s_cor, ds_tot, ds_proto_v = _parse_downstream_callback_v80(raw_ds)
        downstream_report = raw_ds

    zs_audit = _audit_deployed_model_params_v80(eval_backbone, best_arm["vocab"], row_tile_size=cfg.vocab_chunk_size)
    gates = check_gap1_acceptance_gates_v80(
        total_params=zs_audit["total_params"],
        max_total_params=max_tp,
        vocab_params=zs_audit["vocab_params"],
        max_vocab_params=max_vp,
        domain_reports=dom_reports,
        compilation_verified=bool(best_arm["compile_ok"]) and bool(zs_audit["deployed_parameters_finite"]),
        four_arm_verified=best_four_arm_ok,
        downstream_teacher_acc=ds_t_acc,
        downstream_student_acc=ds_s_acc,
        downstream_teacher_correct=ds_t_cor,
        downstream_student_correct=ds_s_cor,
        downstream_total_examples=ds_tot,
        downstream_protocol_verified=ds_proto_v,
        gpu_purity_verified=None,
    )

    if o6_repair_fn is not None:
        repair_record = _evaluate_o6_repair_v80(
            o6_repair_fn=o6_repair_fn,
            model=model,
            eval_backbone=eval_backbone,
            best_vocab=best_arm["vocab"],
            best_plan=best_plan,
            best_eval=best_eval,
            tst_batches=tst_batches,
            taxonomy=taxonomy,
            cfg=cfg,
            primary_eval_arm=primary_eval_arm,
            core_p=core_p,
            max_tp=max_tp,
            max_vp=max_vp,
            downstream_eval_fn=downstream_eval_fn,
        )
    else:
        repair_record = {
            "mode": "zero_step",
            "committed_training_updates": 0,
            "repair_tokens": 0,
            "optimizer_state": None,
            "trainable_core_params": 0,
            "trainable_vocab_params": 0,
            "trainable_params": 0,
            "selection_procedure": "disjoint_val_zero_step_only",
            "repair_metadata_complete": True,
        }

    dom_tok_counts = {d: int(dom_reports[d]["scored_tokens"]) for d in CANONICAL_DOMAINS_V80}
    provenance = _build_live_provenance_envelope_v80(
        dev=dev,
        teacher_config={
            "hf_model": hf_model,
            "vocab_size": v_size,
            "hidden_size": d_hid,
            "total_params": total_teacher_params,
            "is_tied": teacher_is_tied,
        },
        student_config={
            "selected_arch": best_name,
            "selection_split": "disjoint_val",
            "primary_eval_arm": primary_eval_arm,
            "backbone_mode": backbone_mode,
            "plan": best_plan.to_architecture_dict(),
            "cfg": asdict(cfg),
        },
        seed=seed,
        dom_tok_counts=dom_tok_counts,
        tst_consumed_docs=tst_consumed_docs,
    )

    arch_comparison: dict[str, Any] = {}
    for arm in arms:
        a_name = str(arm["name"])
        a_plan: StratifiedVocabPlanV80 = arm["plan"]
        entry: dict[str, Any] = {
            "compile_ok": bool(arm["compile_ok"]),
            "vocab_params": a_plan.vocab_params,
            "total_params": a_plan.total_params,
            "calibration": arm["calibration"],
            "optimization": arm["optimization"],
            "spectral_diagnostics": arm["spectral_diagnostics"],
        }
        if a_name in test_eval_by_arm:
            ev = test_eval_by_arm[a_name]
            rel_pcts = [ev[d][primary_eval_arm]["relative_ppl_change_pct"] for d in CANONICAL_DOMAINS_V80]
            val_w = arm["val_worst_excess_nll"]
            entry.update(
                {
                    "four_arm_verified": _is_four_arm_valid_v80(ev),
                    "validation_per_domain_excess_nll": val_scores_by_arm[a_name],
                    "validation_worst_domain_excess_nll": float(val_w) if math.isfinite(float(val_w)) else None,
                    "per_domain_ts_excess_nll": {d: ev[d]["TS"]["excess_nll"] for d in CANONICAL_DOMAINS_V80},
                    "per_domain_ss_excess_nll": {d: ev[d]["SS"]["excess_nll"] for d in CANONICAL_DOMAINS_V80},
                    "per_domain_primary_excess_nll": {
                        d: ev[d][primary_eval_arm]["excess_nll"] for d in CANONICAL_DOMAINS_V80
                    },
                    "per_domain_primary_rel_ppl_pct": {
                        d: ev[d][primary_eval_arm]["relative_ppl_change_pct"] for d in CANONICAL_DOMAINS_V80
                    },
                    "worst_domain_rel_ppl_pct": max(rel_pcts) if all(x is not None for x in rel_pcts) else None,
                    "four_arm_isolation": {d: ev[d]["exact_nll_accounting"] for d in CANONICAL_DOMAINS_V80},
                    "domains": {d: ev[d][primary_eval_arm] for d in CANONICAL_DOMAINS_V80},
                }
            )
        arch_comparison[a_name] = entry

    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    report: dict[str, Any] = {
        "schema_version": MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
        "mode": "live_hf_minimax_vocab_coverage",
        "backbone_mode": backbone_mode,
        "primary_eval_arm": primary_eval_arm,
        "selection_split": "disjoint_val",
        "selected_architecture": best_name,
        "teacher": {
            "model": hf_model,
            "vocab_size": v_size,
            "hidden_size": d_hid,
            "total_params": total_teacher_params,
            "core_params": teacher_core_params,
            "vocab_params": teacher_vocab_params,
            "is_tied": teacher_is_tied,
        },
        "budget": {
            "max_total_params": max_tp,
            "max_vocab_params": max_vp,
            "effective_max_vocab_params": eff_max_vp,
            "actual_deployed_core_params": core_p,
        },
        "architecture": best_plan.to_architecture_dict(),
        "calibration": best_arm["calibration"],
        "spectral_diagnostics": best_arm["spectral_diagnostics"],
        "optimization": best_arm["optimization"],
        "repair": repair_record,
        "architecture_comparison": arch_comparison,
        "evaluation": {
            "domains": {
                d: {k: v for k, v in dom_reports[d].items() if not k.endswith("_breakdown")}
                for d in CANONICAL_DOMAINS_V80
            },
            "four_arm_isolation": {d: best_eval[d]["exact_nll_accounting"] for d in CANONICAL_DOMAINS_V80},
            "script_breakdown": {d: dom_reports[d]["script_breakdown"] for d in CANONICAL_DOMAINS_V80},
            "frequency_breakdown": {d: dom_reports[d]["frequency_breakdown"] for d in CANONICAL_DOMAINS_V80},
            "script_frequency_breakdown": {
                d: dom_reports[d]["script_frequency_breakdown"] for d in CANONICAL_DOMAINS_V80
            },
            "downstream": downstream_report,
        },
        "gates": gates,
        "elapsed_sec": time.perf_counter() - t0,
        "peak_vram_bytes": peak_alloc,
        "provenance": provenance,
    }
    _assert_strict_rfc8259_json(report)
    if output_json is not None:
        _save_json_atomic(output_json, report)
    return report
