# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exp A/B comparator arm builders, O6 repair evaluation, and RFC-8259 live provenance assembly."""

from __future__ import annotations

import hashlib
import math
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import torch
import torch.nn as nn

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.minimax_vocab.benchmark_utils import (
    _audit_deployed_model_params_v80,
    _build_live_dataset_provenance_v80,
    _is_four_arm_valid_v80,
    _parse_downstream_callback_v80,
    build_four_tier_pooled_plan_and_taxonomy_v80,
)
from chord_v80.minimax_vocab.compiler import compile_stratified_vocab_from_plan_v80
from chord_v80.minimax_vocab.config import CANONICAL_DOMAINS_V80, MinimaxVocabConfigV80, _check_int
from chord_v80.minimax_vocab.four_arm_gates import (
    check_gap1_acceptance_gates_v80,
    evaluate_four_arm_vocab_swap_v80,
)
from chord_v80.minimax_vocab.ledger import (
    StratifiedVocabPlanV80,
    _build_m3_discrete_catalog_v80,
    build_dynamic_cluster_plan_v80,
    cluster_storage_params_v80,
)
from chord_v80.minimax_vocab.minimax_hedge import run_minimax_hedge_compiler_v80
from chord_v80.minimax_vocab.stats_svd import (
    StreamedMultiDomainStatsV80,
    compute_spectral_heterogeneity_diagnostics_v80,
)
from chord_v80.minimax_vocab.tail_bias import fit_tail_marginal_bias_minimax_v80
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80, _compute_taxonomy_sha256_v80
from chord_v80.minimax_vocab.vocab_module import StratifiedMultiSubspaceVocabV80


@torch.no_grad()
def _compile_and_bias_arm_v80(
    *,
    arm_name: str,
    w_teacher: torch.Tensor,
    b_teacher: torch.Tensor | None,
    arm_tax: VocabTaxonomyV80,
    arm_stats: StreamedMultiDomainStatsV80,
    arm_plan: StratifiedVocabPlanV80,
    bias_hiddens: Sequence[Sequence[torch.Tensor]],
    cal_coverage: str,
    cfg: MinimaxVocabConfigV80,
    deploy_dtype: torch.dtype,
    preserve_cluster_order: bool = False,
) -> dict[str, Any]:
    """Compile one comparator arm, fit optional tail bias, and compute spectral heterogeneity diagnostics."""
    d_hid = int(w_teacher.shape[1])
    comp = compile_stratified_vocab_from_plan_v80(
        w_teacher,
        arm_tax,
        arm_stats,
        arm_plan,
        cfg,
        deploy_dtype=deploy_dtype,
        preserve_cluster_order=preserve_cluster_order,
    )
    ok_flag = bool(comp["ok"].detach().to("cpu").item())
    if cfg.fit_tail_bias and ok_flag and arm_plan.tail_bias:
        tb_r = fit_tail_marginal_bias_minimax_v80(comp["vocab"], w_teacher, bias_hiddens, cfg, teacher_bias=b_teacher)
        ok_flag = ok_flag and bool(tb_r["ok"].detach().to("cpu").item())
    spec_d = compute_spectral_heterogeneity_diagnostics_v80(
        comp["cluster_q_bases"], comp["cluster_evals"], rank_probe=min(64, d_hid)
    )
    return {
        "name": arm_name,
        "plan": comp["plan"],
        "vocab": comp["vocab"],
        "compile_ok": ok_flag,
        "calibration": {
            "coverage": cal_coverage,
            "n_scored_tokens": int(arm_stats.n_tokens.sum().detach().to("cpu").item()),
            "domain_counts": [int(x) for x in arm_stats.n_tokens.detach().to("cpu").tolist()],
            "taxonomy_sha256": arm_tax.taxonomy_sha256,
        },
        "optimization": None,
        "spectral_diagnostics": spec_d,
    }


@torch.no_grad()
def build_exp_b_comparator_arms_v80(
    *,
    w_teacher: torch.Tensor,
    b_teacher: torch.Tensor | None,
    taxonomy: VocabTaxonomyV80,
    stats_eng: StreamedMultiDomainStatsV80,
    stats_multi: StreamedMultiDomainStatsV80,
    eng_cal_hiddens: Sequence[torch.Tensor],
    domain_cal_hiddens: Sequence[Sequence[torch.Tensor]],
    ref_cnt: Sequence[float],
    cal_batches_eng_only: Mapping[str, Sequence[torch.Tensor]],
    eff_max_vp: int,
    core_p: int,
    max_tp: int,
    cfg: MinimaxVocabConfigV80,
    deploy_dtype: torch.dtype,
    dev: torch.device,
) -> list[dict[str, Any]]:
    """Build and compile the full Exp A/B matched-budget matrix (A0_eng, A0_multi, A1, A2, M1, M2, M3)."""
    v_size, d_hid = int(w_teacher.shape[0]), int(w_teacher.shape[1])
    min_floor_frac = 0.08
    min_head_floors = tuple(
        min(sz, max(1, int(math.ceil(sz * min_floor_frac)))) if sz > 0 else 0 for sz in taxonomy.cluster_sizes
    )
    m1_plan = build_dynamic_cluster_plan_v80(
        name="M1",
        cluster_sizes=taxonomy.cluster_sizes,
        hidden_size=d_hid,
        max_vocab_params=eff_max_vp,
        min_head_floor_frac=min_floor_frac,
        residual_rank_per_cluster=0,
        tail_bias=True,
        fixed_core_params=core_p,
        max_total_params=max_tp,
    )
    m2_res_req = min(16, max(1, d_hid // 4)) if (v_size > 2 and d_hid >= 4) else 0
    m2_plan = build_dynamic_cluster_plan_v80(
        name="M2",
        cluster_sizes=taxonomy.cluster_sizes,
        hidden_size=d_hid,
        max_vocab_params=eff_max_vp,
        min_head_floor_frac=min_floor_frac,
        residual_rank_per_cluster=m2_res_req,
        tail_bias=True,
        fixed_core_params=core_p,
        max_total_params=max_tp,
    )

    m1_arm = _compile_and_bias_arm_v80(
        arm_name="M1", w_teacher=w_teacher, b_teacher=b_teacher, arm_tax=taxonomy, arm_stats=stats_multi,
        arm_plan=m1_plan, bias_hiddens=domain_cal_hiddens, cal_coverage="uniform_multidomain",
        cfg=cfg, deploy_dtype=deploy_dtype,
    )
    m2_arm = _compile_and_bias_arm_v80(
        arm_name="M2", w_teacher=w_teacher, b_teacher=b_teacher, arm_tax=taxonomy, arm_stats=stats_multi,
        arm_plan=m2_plan, bias_hiddens=domain_cal_hiddens, cal_coverage="uniform_multidomain",
        cfg=cfg, deploy_dtype=deploy_dtype,
    )

    rank_strict_cap = (v_size - 1) if v_size > 1 else 1
    global_freq_order = sorted(range(v_size), key=lambda tid: (-ref_cnt[tid], tid))
    a0_plan, a0_tax = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="A0_4tier_pooled_baseline", vocab_size=v_size, hidden_size=d_hid,
        global_freq_order=global_freq_order, max_vocab_params=eff_max_vp,
        fixed_core_params=core_p, max_total_params=max_tp, base_taxonomy=taxonomy, device=dev,
    )
    eng_cnt = [0.0] * v_size
    for seq in cal_batches_eng_only["prose"]:
        for tid in seq.reshape(-1).tolist():
            if 0 <= tid < v_size:
                eng_cnt[tid] += 1.0
    eng_freq_order = sorted(range(v_size), key=lambda tid: (-eng_cnt[tid], tid))
    a0_eng_plan, a0_eng_tax = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="A0_4tier_pooled_english_only", vocab_size=v_size, hidden_size=d_hid,
        global_freq_order=eng_freq_order, max_vocab_params=eff_max_vp,
        fixed_core_params=core_p, max_total_params=max_tp, base_taxonomy=taxonomy, device=dev,
    )

    m1_voc: StratifiedMultiSubspaceVocabV80 = m1_arm["vocab"]
    a1_head_ids = torch.cat([m1_voc.get_head_ids(c).detach().clone() for c in range(taxonomy.n_clusters)], dim=0)
    a1_tail_ids = torch.cat([m1_voc.get_tail_ids(c).detach().clone() for c in range(taxonomy.n_clusters)], dim=0)
    a1_head_n = int(a1_head_ids.numel())
    a1_tail_n = int(a1_tail_ids.numel())
    a1_order = torch.cat([a1_head_ids, a1_tail_ids], dim=0)
    a1_rem = max(0, eff_max_vp - a1_head_n * d_hid - a1_tail_n)
    a1_rank = min(a1_tail_n, d_hid, rank_strict_cap, a1_rem // max(1, a1_tail_n + d_hid)) if a1_tail_n > 0 else 0
    a1_tax = VocabTaxonomyV80(
        vocab_size=v_size, n_clusters=1, cluster_names=("stratified_head_pooled_tail",),
        script_names=taxonomy.script_names, cluster_sizes=(v_size,),
        cluster_id=torch.zeros((v_size,), device=dev, dtype=torch.int64),
        script_id=taxonomy.script_id, frequency_bin=taxonomy.frequency_bin, joint_group_id=taxonomy.joint_group_id,
        is_special=taxonomy.is_special, is_byte_fallback=taxonomy.is_byte_fallback,
        is_mixed_script=taxonomy.is_mixed_script, cluster_token_ids=(a1_order,),
        taxonomy_sha256=_compute_taxonomy_sha256_v80(
            v_size, ("stratified_head_pooled_tail",), (a1_order,), base_digest=taxonomy.taxonomy_sha256
        ),
    )
    a1_plan = StratifiedVocabPlanV80(
        name="A1_stratified_heads_pooled_tail", vocab_size=v_size, hidden_size=d_hid,
        cluster_names=("stratified_head_pooled_tail",), cluster_sizes=(v_size,),
        head_sizes=(a1_head_n,), tied_ranks=(a1_rank,), residual_ranks=(0,),
        tail_bias=True, fixed_core_params=core_p, max_total_params=max_tp,
    )
    a1_plan.validate()

    top_h_set = set(global_freq_order[:a1_head_n])
    a2_heads: list[int] = []
    a2_cluster_ids: list[torch.Tensor] = []
    for c in range(taxonomy.n_clusters):
        c_ids_list = taxonomy.cluster_token_ids[c].detach().to("cpu").tolist()
        in_top_h = [tid for tid in c_ids_list if tid in top_h_set]
        not_top_h = [tid for tid in c_ids_list if tid not in top_h_set]
        a2_heads.append(len(in_top_h))
        a2_cluster_ids.append(torch.tensor(in_top_h + not_top_h, device=dev, dtype=torch.int64))
    a2_tax = VocabTaxonomyV80(
        vocab_size=v_size, n_clusters=taxonomy.n_clusters, cluster_names=taxonomy.cluster_names,
        script_names=taxonomy.script_names, cluster_sizes=taxonomy.cluster_sizes,
        cluster_id=taxonomy.cluster_id, script_id=taxonomy.script_id,
        frequency_bin=taxonomy.frequency_bin, joint_group_id=taxonomy.joint_group_id,
        is_special=taxonomy.is_special, is_byte_fallback=taxonomy.is_byte_fallback,
        is_mixed_script=taxonomy.is_mixed_script, cluster_token_ids=tuple(a2_cluster_ids),
        taxonomy_sha256=_compute_taxonomy_sha256_v80(
            v_size, taxonomy.cluster_names, a2_cluster_ids, base_digest=taxonomy.taxonomy_sha256
        ),
    )
    a2_tails = [taxonomy.cluster_sizes[c] - a2_heads[c] for c in range(taxonomy.n_clusters)]
    a2_ranks = [0 for _ in range(taxonomy.n_clusters)]

    def _a2_cost() -> int:
        return sum(
            cluster_storage_params_v80(
                taxonomy.cluster_sizes[c], a2_heads[c], d_hid, a2_ranks[c], residual_rank=0, tail_bias=True
            )
            for c in range(taxonomy.n_clusters)
        )

    a2_step = min(16, max(1, d_hid // 4))
    prog = True
    while prog:
        prog = False
        for c in range(taxonomy.n_clusters):
            max_rc = min(a2_tails[c], d_hid, rank_strict_cap)
            if a2_tails[c] == 0 or a2_ranks[c] >= max_rc:
                continue
            st_c = min(a2_step, max_rc - a2_ranks[c])
            if _a2_cost() + (a2_tails[c] + d_hid) * st_c <= eff_max_vp:
                a2_ranks[c] += st_c
                prog = True
    a2_plan = StratifiedVocabPlanV80(
        name="A2_pooled_heads_clustered_tails", vocab_size=v_size, hidden_size=d_hid,
        cluster_names=taxonomy.cluster_names, cluster_sizes=taxonomy.cluster_sizes,
        head_sizes=tuple(a2_heads), tied_ranks=tuple(a2_ranks),
        residual_ranks=tuple(0 for _ in range(taxonomy.n_clusters)),
        tail_bias=True, fixed_core_params=core_p, max_total_params=max_tp,
    )
    a2_plan.validate()

    arms: list[dict[str, Any]] = [
        _compile_and_bias_arm_v80(
            arm_name="A0_pooled_english_only", w_teacher=w_teacher, b_teacher=b_teacher,
            arm_tax=a0_eng_tax, arm_stats=stats_eng, arm_plan=a0_eng_plan,
            bias_hiddens=[eng_cal_hiddens], cal_coverage="english_only",
            cfg=cfg, deploy_dtype=deploy_dtype, preserve_cluster_order=True,
        ),
        _compile_and_bias_arm_v80(
            arm_name="A0_pooled_uniform_multidomain", w_teacher=w_teacher, b_teacher=b_teacher,
            arm_tax=a0_tax, arm_stats=stats_multi, arm_plan=a0_plan,
            bias_hiddens=domain_cal_hiddens, cal_coverage="uniform_multidomain",
            cfg=cfg, deploy_dtype=deploy_dtype, preserve_cluster_order=True,
        ),
        _compile_and_bias_arm_v80(
            arm_name="A1_stratified_heads_pooled_tail", w_teacher=w_teacher, b_teacher=b_teacher,
            arm_tax=a1_tax, arm_stats=stats_multi, arm_plan=a1_plan,
            bias_hiddens=domain_cal_hiddens, cal_coverage="uniform_multidomain",
            cfg=cfg, deploy_dtype=deploy_dtype, preserve_cluster_order=True,
        ),
        _compile_and_bias_arm_v80(
            arm_name="A2_pooled_heads_clustered_tails", w_teacher=w_teacher, b_teacher=b_teacher,
            arm_tax=a2_tax, arm_stats=stats_multi, arm_plan=a2_plan,
            bias_hiddens=domain_cal_hiddens, cal_coverage="uniform_multidomain",
            cfg=cfg, deploy_dtype=deploy_dtype, preserve_cluster_order=True,
        ),
        m1_arm,
        m2_arm,
    ]

    m3_cat = _build_m3_discrete_catalog_v80(
        m1_plan, allow_residual_rank=m2_res_req, rank_delta=32, min_head_floors=min_head_floors
    )
    m3_comp = run_minimax_hedge_compiler_v80(
        w_teacher, taxonomy, stats_multi, m3_cat, eff_max_vp, cfg,
        plan_name="M3_minimax_hedge", min_head_floors=min_head_floors,
        fixed_core_params=core_p, max_total_params=max_tp, deploy_dtype=deploy_dtype,
    )
    m3_ok = bool(m3_comp["ok"].detach().to("cpu").item())
    if cfg.fit_tail_bias and m3_ok:
        m3_tb = fit_tail_marginal_bias_minimax_v80(
            m3_comp["vocab"], w_teacher, domain_cal_hiddens, cfg, teacher_bias=b_teacher,
            domain_weights=m3_comp["device_summary"]["best_domain_weights"],
        )
        m3_ok = m3_ok and bool(m3_tb["ok"].detach().to("cpu").item())
    m3_spec = compute_spectral_heterogeneity_diagnostics_v80(
        m3_comp["cluster_q_bases"], m3_comp["cluster_evals"], rank_probe=min(64, d_hid)
    )
    arms.append(
        {
            "name": "M3",
            "plan": m3_comp["plan"],
            "vocab": m3_comp["vocab"],
            "compile_ok": m3_ok,
            "calibration": {
                "coverage": "minimax_multidomain",
                "n_scored_tokens": int(stats_multi.n_tokens.sum().detach().to("cpu").item()),
                "domain_counts": [int(x) for x in stats_multi.n_tokens.detach().to("cpu").tolist()],
                "taxonomy_sha256": taxonomy.taxonomy_sha256,
            },
            "optimization": m3_comp["optimization"],
            "spectral_diagnostics": m3_spec,
        }
    )
    return arms


@torch.no_grad()
def _evaluate_o6_repair_v80(
    *,
    o6_repair_fn: Callable[[StratifiedMultiSubspaceVocabV80, Mapping[str, Any]], Any],
    model: nn.Module,
    eval_backbone: nn.Module,
    best_vocab: StratifiedMultiSubspaceVocabV80,
    best_plan: StratifiedVocabPlanV80,
    best_eval: Mapping[str, Mapping[str, Any]],
    tst_batches: Mapping[str, Sequence[torch.Tensor]],
    taxonomy: VocabTaxonomyV80,
    cfg: MinimaxVocabConfigV80,
    primary_eval_arm: str,
    core_p: int,
    max_tp: int,
    max_vp: int,
    downstream_eval_fn: Callable[[nn.Module, nn.Module, StratifiedMultiSubspaceVocabV80], Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Execute optional Exp E O6 repair callback with full deployed parameter audit & gates."""
    raw_o6 = o6_repair_fn(best_vocab, {"taxonomy": taxonomy, "plan": best_plan, "cfg": cfg})
    repair_meta: Mapping[str, Any] = {}
    if isinstance(raw_o6, tuple) and len(raw_o6) == 3:
        repaired_vocab, n_updates, repair_meta = raw_o6
    else:
        repaired_vocab, n_updates = raw_o6
    _check_int(n_updates, "o6_repair_updates", min_val=0)
    rep_audit = _audit_deployed_model_params_v80(eval_backbone, repaired_vocab, row_tile_size=cfg.vocab_chunk_size)
    rep_core_params = rep_audit["core_params"]
    rep_vocab_params = rep_audit["vocab_params"]
    rep_total_params = rep_audit["total_params"]
    rep_trainable_core = rep_audit["trainable_core_params"]
    rep_trainable_vocab = rep_audit["trainable_vocab_params"]
    rep_trainable_params = rep_audit["trainable_params"]
    rep_deploy_ok = bool(rep_audit["deployed_parameters_finite"])
    rep_eval = evaluate_four_arm_vocab_swap_v80(model, eval_backbone, repaired_vocab, tst_batches, taxonomy, cfg)
    rep_four_arm_ok = _is_four_arm_valid_v80(rep_eval)
    rep_dom_reports = {d: rep_eval[d][primary_eval_arm] for d in CANONICAL_DOMAINS_V80}
    rep_ds_report: dict[str, Any] = {}
    r_ta = r_sa = None
    r_tc = r_sc = r_tot = None
    r_proto: bool | None = None
    if downstream_eval_fn is not None:
        rep_ds_raw = dict(downstream_eval_fn(model, eval_backbone, repaired_vocab))
        r_ta, r_sa, r_tc, r_sc, r_tot, r_proto = _parse_downstream_callback_v80(rep_ds_raw)
        rep_ds_report = rep_ds_raw
    rep_gates = check_gap1_acceptance_gates_v80(
        total_params=rep_total_params,
        max_total_params=max_tp,
        vocab_params=rep_vocab_params,
        max_vocab_params=max_vp,
        domain_reports=rep_dom_reports,
        compilation_verified=rep_deploy_ok,
        four_arm_verified=rep_four_arm_ok,
        downstream_teacher_acc=r_ta,
        downstream_student_acc=r_sa,
        downstream_teacher_correct=r_tc,
        downstream_student_correct=r_sc,
        downstream_total_examples=r_tot,
        downstream_protocol_verified=r_proto,
        gpu_purity_verified=None,
    )
    rep_tokens_val = repair_meta.get("repair_tokens") if isinstance(repair_meta, Mapping) else None
    rep_opt_state = repair_meta.get("optimizer_state") if isinstance(repair_meta, Mapping) else None
    rep_sel_proc = repair_meta.get("selection_procedure") if isinstance(repair_meta, Mapping) else None
    meta_complete = (
        isinstance(rep_tokens_val, int)
        and not isinstance(rep_tokens_val, bool)
        and rep_tokens_val >= 0
        and isinstance(rep_opt_state, str)
        and bool(rep_opt_state.strip())
        and isinstance(rep_sel_proc, str)
        and bool(rep_sel_proc.strip())
    )
    zs_vals = [float(best_eval[d][primary_eval_arm]["excess_nll"]) for d in CANONICAL_DOMAINS_V80]
    rp_vals = [float(rep_eval[d][primary_eval_arm]["excess_nll"]) for d in CANONICAL_DOMAINS_V80]
    return {
        "mode": "o6_repaired",
        "committed_training_updates": int(n_updates),
        "repair_tokens": rep_tokens_val,
        "optimizer_state": rep_opt_state,
        "trainable_core_params": rep_trainable_core,
        "trainable_vocab_params": rep_trainable_vocab,
        "trainable_params": rep_trainable_params,
        "vocab_only_repair_verified": (rep_trainable_core == 0) and (rep_core_params == core_p),
        "selection_procedure": rep_sel_proc,
        "repair_metadata_complete": meta_complete,
        "repaired_core_params": rep_core_params,
        "backbone_core_unchanged": (rep_core_params == core_p),
        "repaired_vocab_params": rep_vocab_params,
        "repaired_total_params": rep_total_params,
        "repaired_core_parameters_finite": bool(rep_audit["core_parameters_finite"]),
        "repaired_vocab_parameters_finite": bool(rep_audit["vocab_parameters_finite"]),
        "repaired_deployed_parameters_finite": rep_deploy_ok,
        "zero_step_worst_domain_excess_nll": max(zs_vals) if all(math.isfinite(x) for x in zs_vals) else None,
        "repaired_worst_domain_excess_nll": max(rp_vals) if all(math.isfinite(x) for x in rp_vals) else None,
        "repaired_domains": rep_dom_reports,
        "repaired_four_arm_isolation": {d: rep_eval[d]["exact_nll_accounting"] for d in CANONICAL_DOMAINS_V80},
        "repaired_downstream": rep_ds_report,
        "repaired_gates": rep_gates,
    }


def _build_live_provenance_envelope_v80(
    *,
    dev: torch.device,
    teacher_config: Mapping[str, Any],
    student_config: Mapping[str, Any],
    seed: int,
    dom_tok_counts: Mapping[str, int],
    tst_consumed_docs: Mapping[str, int],
) -> dict[str, Any]:
    """Build a self-contained strict RFC-8259 provenance envelope without legacy benchmark imports."""
    datasets = _build_live_dataset_provenance_v80(dom_tok_counts, tst_consumed_docs)
    t_sha = hashlib.sha256(dumps_strict_rfc8259(dict(teacher_config)).encode()).hexdigest()
    s_sha = hashlib.sha256(dumps_strict_rfc8259(dict(student_config)).encode()).hexdigest()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "student_path_label": "minimax_vocab_coverage_live_hf",
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "hardware": {
            "device": str(dev),
            "cuda_available": bool(torch.cuda.is_available()),
            "ozaki_fp64_env": {
                k: os.environ.get(k)
                for k in (
                    "CUBLAS_EMULATE_DOUBLE_PRECISION",
                    "CUBLAS_EMULATION_STRATEGY",
                    "CUBLAS_WORKSPACE_CONFIG",
                    "TORCH_COMPILE_DISABLE",
                )
            },
        },
        "seeds": {"main": int(seed)},
        "teacher_config_sha256": t_sha,
        "student_config_sha256": s_sha,
        "datasets": datasets,
        "total_dataset_tokens": sum(int(d["token_count"]) for d in datasets),
    }
