# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Standalone plain-torch self-test & smoke runner for ``chord_v80.minimax_vocab`` (zero ``pytest`` dependency)."""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.minimax_vocab import (
    _MAX_VALID_SEED,
    CANONICAL_CLUSTERS_V80,
    CANONICAL_DOMAINS_V80,
    CANONICAL_SCRIPTS_V80,
    MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
    QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
    QWEN35_0P8B_M1_CLUSTER_SIZES,
    MinimaxVocabConfigV80,
    StratifiedVocabPlanV80,
    StreamedMultiDomainStatsV80,
    VocabTaxonomyV80,
    _assert_strict_rfc8259_json,
    _build_m3_discrete_catalog_v80,
    _check_int,
    _normalize_domain_weights_f64,
    _save_json_atomic,
    _verified_jacobi_eigh_f64,
    build_dynamic_cluster_plan_v80,
    build_qwen35_0p8b_reference_ledgers_v80,
    build_vocab_taxonomy_v80,
    check_gap1_acceptance_gates_v80,
    classify_token_string_v80,
    cluster_storage_params_v80,
    compile_stratified_vocab_from_plan_v80,
    device_spd_metric_factors_f64,
    evaluate_four_arm_vocab_swap_v80,
    evaluate_streamed_bregman_decomposition_v80,
    fit_cluster_weighted_svd_v80,
    fit_tail_marginal_bias_minimax_v80,
    pooled_vs_multi_subspace_param_gap_v80,
    reduce_exact_integer_budget_v80,
    run_minimax_hedge_compiler_v80,
    solve_exact_bellman_dp_device_v80,
)
from chord_v80.numerics.purity_spy import HardenedFakeCudaSpyV80


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


class _MiniTiedTransformerV80(nn.Module):
    """Minimal tied-embedding causal LM for synthetic 4-arm vocab-swap isolation verification."""

    def __init__(self, vocab_size: int, hidden_size: int, *, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, device=device, dtype=dtype)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.norm = nn.LayerNorm(hidden_size, device=device, dtype=dtype)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
        self.lm_head.weight = self.embed_tokens.weight

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        return self.norm(x + 0.15 * torch.tanh(self.proj(x)))


def _build_synthetic_multiscript_tokens_v80(vocab_size: int = 96) -> list[str]:
    """Deterministic multi-script synthetic vocabulary covering all 6 architecture clusters and 6 scripts."""
    _req(vocab_size >= 48 and vocab_size % 6 == 0, f"Invalid vocab_size={vocab_size}")
    per_c = vocab_size // 6
    toks: list[str] = []
    toks.extend([f"word{i}" for i in range(per_c)])
    toks.extend([f"def_{i}()" for i in range(per_c)])
    toks.extend([chr(0x4E00 + i) + chr(0x4E50 + i) for i in range(per_c)])
    toks.extend([chr(0x0410 + (i % 32)) + chr(0x0430 + (i % 32)) for i in range(per_c)])
    for i in range(per_c):
        if i % 2 == 0:
            toks.append(chr(0x0627 + (i % 20)) + chr(0x0628 + (i % 20)))
        else:
            toks.append(chr(0x0905 + (i % 20)) + chr(0x0915 + (i % 20)))
    toks.extend([f"<0x{i:02x}>" for i in range(per_c)])
    return toks


def _run_smoke(output_json: str | None = None, seed: int = 20260801) -> dict[str, Any]:
    """Synthetic multi-script smoke benchmark demonstrating equal-budget M1/M2/M3 dominance + 4-arm swap."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    v_size, d_hid, n_c = 96, 24, 6
    toks = _build_synthetic_multiscript_tokens_v80(v_size)
    tax = build_vocab_taxonomy_v80(v_size, token_strings=toks, device=dev)
    _req(tax.cluster_sizes == (16, 16, 16, 16, 16, 16), f"Unexpected cluster_sizes={tax.cluster_sizes}")

    teacher = _MiniTiedTransformerV80(v_size, d_hid, device=dev, dtype=torch.float64).eval()
    student_bb = _MiniTiedTransformerV80(v_size, d_hid, device=dev, dtype=torch.float64).eval()
    with torch.no_grad():
        student_bb.load_state_dict(teacher.state_dict())
        student_bb.proj.weight.add_(0.02 * torch.randn_like(student_bb.proj.weight))
        w_orth = torch.zeros((v_size, d_hid), device=dev, dtype=torch.float64)
        for c in range(n_c):
            c_ids = tax.cluster_token_ids[c]
            w_orth[c_ids, 4 * c : 4 * (c + 1)] = torch.randn((16, 4), device=dev, dtype=torch.float64) * 0.9
        teacher.embed_tokens.weight.copy_(w_orth)
        student_bb.embed_tokens.weight.copy_(w_orth)

    domain_batches: dict[str, list[torch.Tensor]] = {}
    for d_i, d_name in enumerate(CANONICAL_DOMAINS_V80):
        lo = 16 * d_i
        domain_batches[d_name] = [torch.randint(lo, lo + 16, (4, 12), device=dev, dtype=torch.int64)]

    cfg = MinimaxVocabConfigV80(
        vocab_chunk_size=24, context_chunk_size=16, hedge_rounds=8, jacobi_sweeps=10, fit_tail_bias=True
    )
    stats = StreamedMultiDomainStatsV80(5, v_size, d_hid, domain_names=CANONICAL_DOMAINS_V80, device=dev)
    dom_hiddens: list[list[torch.Tensor]] = []
    for d_i, d_name in enumerate(CANONICAL_DOMAINS_V80):
        seq = domain_batches[d_name][0]
        x_f = seq[:, :-1].reshape(-1)
        h_f = teacher.forward_hidden(seq[:, :-1]).reshape(-1, d_hid)
        y_f = seq[:, 1:].reshape(-1)
        stats.update_domain_batch(
            d_i, h_f, y_f, teacher.lm_head.weight, input_ids=x_f, vocab_chunk_size=24, context_chunk_size=16
        )
        dom_hiddens.append([h_f])

    m1_plan = StratifiedVocabPlanV80(
        name="M1_smoke", vocab_size=v_size, hidden_size=d_hid, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(2, 2, 2, 2, 2, 2),
        tied_ranks=(4, 4, 4, 4, 4, 4), residual_ranks=(0, 0, 0, 0, 0, 0), tail_bias=True,
    )
    m1_plan.validate()
    m2_plan = StratifiedVocabPlanV80(
        name="M2_smoke", vocab_size=v_size, hidden_size=d_hid, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(2, 2, 2, 2, 2, 2),
        tied_ranks=(3, 3, 3, 3, 3, 3), residual_ranks=(1, 1, 1, 1, 1, 1), tail_bias=True,
    )
    m2_plan.validate()
    pooled_tax = VocabTaxonomyV80(
        vocab_size=v_size, n_clusters=1, cluster_names=("pooled_all",), script_names=tax.script_names,
        cluster_sizes=(v_size,), cluster_id=torch.zeros((v_size,), device=dev, dtype=torch.int64),
        script_id=tax.script_id, frequency_bin=tax.frequency_bin, joint_group_id=tax.joint_group_id,
        is_special=tax.is_special, is_byte_fallback=tax.is_byte_fallback, is_mixed_script=tax.is_mixed_script,
        cluster_token_ids=(torch.cat(tax.cluster_token_ids, dim=0),), taxonomy_sha256=tax.taxonomy_sha256 + "_pooled",
    )
    p_head = 12
    p_tail = v_size - p_head
    p_rank = max(1, (m1_plan.vocab_params - p_head * d_hid - p_tail) // (p_tail + d_hid))
    pooled_plan = StratifiedVocabPlanV80(
        name="Pooled_smoke", vocab_size=v_size, hidden_size=d_hid, cluster_names=("pooled_all",),
        cluster_sizes=(v_size,), head_sizes=(p_head,), tied_ranks=(p_rank,), residual_ranks=(0,), tail_bias=True,
    )
    pooled_plan.validate()

    pooled_comp = compile_stratified_vocab_from_plan_v80(
        teacher.lm_head.weight, pooled_tax, stats, pooled_plan, cfg, deploy_dtype=torch.float64
    )
    m1_comp = compile_stratified_vocab_from_plan_v80(
        teacher.lm_head.weight, tax, stats, m1_plan, cfg, deploy_dtype=torch.float64
    )
    m2_comp = compile_stratified_vocab_from_plan_v80(
        teacher.lm_head.weight, tax, stats, m2_plan, cfg, deploy_dtype=torch.float64
    )
    tb_res = fit_tail_marginal_bias_minimax_v80(m1_comp["vocab"], teacher.lm_head.weight, dom_hiddens, cfg)

    cat_m3 = [[(2, 2, 0), (2, 3, 0), (2, 4, 0), (2, 3, 1)] for _ in range(n_c)]
    m3_comp = run_minimax_hedge_compiler_v80(
        teacher.lm_head.weight, tax, stats, cat_m3, m1_plan.vocab_params, cfg,
        plan_name="M3_smoke", deploy_dtype=torch.float64,
    )

    four_arm_pooled = evaluate_four_arm_vocab_swap_v80(
        teacher, student_bb, pooled_comp["vocab"], domain_batches, tax, cfg
    )
    four_arm = evaluate_four_arm_vocab_swap_v80(teacher, student_bb, m1_comp["vocab"], domain_batches, tax, cfg)
    four_arm_m2 = evaluate_four_arm_vocab_swap_v80(teacher, student_bb, m2_comp["vocab"], domain_batches, tax, cfg)
    pooled_max_ts_kl = max(four_arm_pooled[d]["TS"]["forward_kl"] for d in CANONICAL_DOMAINS_V80)
    max_ts_kl = max(four_arm[d]["TS"]["forward_kl"] for d in CANONICAL_DOMAINS_V80)
    m2_max_ts_kl = max(four_arm_m2[d]["TS"]["forward_kl"] for d in CANONICAL_DOMAINS_V80)
    max_id_res = max(four_arm[d]["exact_nll_accounting"]["identity_residual"] for d in CANONICAL_DOMAINS_V80)
    all_decomp_ok = all(four_arm[d]["SS"]["decomposition_verified"] for d in CANONICAL_DOMAINS_V80)

    report = {
        "schema_version": MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
        "mode": "synthetic_smoke",
        "pooled_vocab_params": pooled_comp["vocab"].parameter_count(),
        "pooled_max_ts_kl": pooled_max_ts_kl,
        "m1_vocab_params": m1_comp["vocab"].parameter_count(),
        "m1_max_ts_kl": max_ts_kl,
        "m2_vocab_params": m2_comp["vocab"].parameter_count(),
        "m2_max_ts_kl": m2_max_ts_kl,
        "m1_tail_bias_accepted": bool(tb_res["accepted"].detach().to("cpu").item()),
        "m3_vocab_params": m3_comp["vocab"].parameter_count(),
        "m3_best_worst_surrogate": m3_comp["optimization"]["best_worst_surrogate_loss"],
        "m3_deterministic_gap": m3_comp["optimization"]["deterministic_gap_bound"],
        "four_arm_max_identity_residual": max_id_res,
        "all_decompositions_verified": all_decomp_ok,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _assert_strict_rfc8259_json(report)
    if output_json is not None:
        _save_json_atomic(output_json, report)
    return report


def _run_fakecuda_purity_suite() -> dict[str, int]:
    """4-dtype FakeTensorMode(device='cuda:0') purity audit + R2-10 masked shape guard."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    fk_ops_by_dtype: dict[str, int] = {}
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda:0")
        v_fk, d_fk, m_fk = 96, 8, 16
        spy_ctrl = HardenedFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=m_fk * v_fk)
        with spy_ctrl:
            _ = torch.empty((m_fk, v_fk), device=fk_dev, dtype=torch.float32)
        _req(len(spy_ctrl.violations) > 0, "Positive control failed to catch [M, V] allocation")

        spy_cpu = HardenedFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=m_fk * v_fk)
        with spy_cpu:
            _ = torch.zeros((4,), device="cpu")
        _req(len(spy_cpu.violations) > 0, "Positive control failed to catch CPU tensor")

        fk_tax = VocabTaxonomyV80(
            vocab_size=v_fk, n_clusters=6, cluster_names=CANONICAL_CLUSTERS_V80, script_names=CANONICAL_SCRIPTS_V80,
            cluster_sizes=(16, 16, 16, 16, 16, 16),
            cluster_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) // 16,
            script_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6,
            frequency_bin=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10,
            joint_group_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6) * 10
            + (torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10),
            is_special=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=tuple(
                torch.arange(16 * c, 16 * (c + 1), device=fk_dev, dtype=torch.int64) for c in range(6)
            ),
            taxonomy_sha256="fake_tax",
        )
        fk_plan = StratifiedVocabPlanV80(
            name="M2_fake", vocab_size=v_fk, hidden_size=d_fk, cluster_names=CANONICAL_CLUSTERS_V80,
            cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(2, 2, 2, 2, 2, 2),
            tied_ranks=(2, 2, 2, 2, 2, 2), residual_ranks=(1, 1, 1, 1, 1, 1), tail_bias=True,
        )
        fk_plan_a0 = StratifiedVocabPlanV80(
            name="A0_fake", vocab_size=v_fk, hidden_size=d_fk, cluster_names=CANONICAL_CLUSTERS_V80,
            cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(16, 0, 0, 0, 0, 0),
            tied_ranks=(0, 4, 3, 2, 2, 1), residual_ranks=(0, 0, 0, 0, 0, 0),
            tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=True,
        )
        fk_cfg = MinimaxVocabConfigV80(vocab_chunk_size=16, context_chunk_size=8, hedge_rounds=2, jacobi_sweeps=4)
        fk_cat = [[(2, 1, 0), (2, 2, 0), (2, 1, 1)] for _ in range(6)]

        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            spy = HardenedFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=m_fk * v_fk)
            with spy:
                fk_w = torch.randn((v_fk, d_fk), device=fk_dev, dtype=fk_dt)
                fk_h = torch.randn((m_fk, d_fk), device=fk_dev, dtype=fk_dt)
                fk_y = torch.randint(0, v_fk, (m_fk,), device=fk_dev, dtype=torch.int64)
                fk_st = StreamedMultiDomainStatsV80(5, v_fk, d_fk, domain_names=CANONICAL_DOMAINS_V80, device=fk_dev)
                for di in range(5):
                    fk_st.update_domain_batch(
                        di, fk_h, fk_y, fk_w, input_ids=fk_y, vocab_chunk_size=16, context_chunk_size=8
                    )
                fk_comp = compile_stratified_vocab_from_plan_v80(
                    fk_w, fk_tax, fk_st, fk_plan, fk_cfg, deploy_dtype=fk_dt
                )
                fk_voc = fk_comp["vocab"]
                _ = fk_voc.verify_deployed_parameters_finite_device(row_tile_size=16)
                _ = fk_voc.forward_embed(fk_y.reshape(2, 8))
                fk_a0_comp = compile_stratified_vocab_from_plan_v80(
                    fk_w, fk_tax, fk_st, fk_plan_a0, fk_cfg, deploy_dtype=fk_dt, preserve_cluster_order=True
                )
                fk_a0_voc = fk_a0_comp["vocab"]
                _ = fk_a0_voc.verify_deployed_parameters_finite_device(row_tile_size=16)
                _ = fk_a0_voc.forward_embed(fk_y.reshape(2, 8))
                _ = evaluate_streamed_bregman_decomposition_v80(
                    fk_w, fk_a0_voc, [fk_h], [fk_h], [fk_y], fk_tax, fk_cfg, sync_report=False
                )
                fk_m3 = run_minimax_hedge_compiler_v80(
                    fk_w, fk_tax, fk_st, fk_cat, fk_plan.vocab_params, fk_cfg, deploy_dtype=fk_dt, sync_report=False
                )
                _ = fit_tail_marginal_bias_minimax_v80(
                    fk_voc, fk_w, [[fk_h] for _ in range(5)], fk_cfg,
                    domain_weights=fk_m3["device_summary"]["best_domain_weights"],
                )
                _ = evaluate_streamed_bregman_decomposition_v80(
                    fk_w, fk_voc, [fk_h], [fk_h], [fk_y], fk_tax, fk_cfg, sync_report=False
                )
            _req(len(spy.violations) == 0, f"FakeCUDA purity traps ({fk_dt}): {spy.violations[:5]}")
            fk_ops_by_dtype[str(fk_dt)] = int(spy.op_count)

        class _R210ShapeSpy(TorchDispatchMode):
            def __init__(self) -> None:
                self.bad_shapes: list[str] = []

            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                out = func(*args, **(kwargs or {}))
                stack = [out]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, torch.Tensor):
                        sh = tuple(int(s) for s in cur.shape)
                        if sh in ((7, 7), (13, 7), (7, 13)):
                            self.bad_shapes.append(f"{func}:{sh}")
                    elif isinstance(cur, (tuple, list)):
                        stack.extend(cur)
                return out

        fk_tax7 = VocabTaxonomyV80(
            vocab_size=7, n_clusters=1, cluster_names=("c0",), script_names=CANONICAL_SCRIPTS_V80,
            cluster_sizes=(7,), cluster_id=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            script_id=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            frequency_bin=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            joint_group_id=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            is_special=torch.zeros((7,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((7,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((7,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=(torch.arange(7, device=fk_dev, dtype=torch.int64),),
            taxonomy_sha256="0" * 64,
        )
        fk_cfg7 = MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=4, hedge_rounds=2, jacobi_sweeps=4)
        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            w7 = torch.randn((7, 9), device=fk_dev, dtype=fk_dt)
            h7 = torch.randn((13, 9), device=fk_dev, dtype=fk_dt)
            y7 = torch.randint(0, 7, (13,), device=fk_dev, dtype=torch.int64)
            st7 = StreamedMultiDomainStatsV80(2, 7, 9, domain_names=("d0", "d1"), device=fk_dev)
            st7.update_domain_batch(0, h7, y7, w7, input_ids=y7, vocab_chunk_size=2, context_chunk_size=4)
            st7.update_domain_batch(1, h7, y7, w7, input_ids=y7, vocab_chunk_size=2, context_chunk_size=4)
            spy7 = _R210ShapeSpy()
            with spy7:
                _ = run_minimax_hedge_compiler_v80(
                    w7, fk_tax7, st7, [[(0, 7, 0), (0, 1, 0)]], 200, fk_cfg7,
                    tail_bias=False, deploy_dtype=fk_dt, sync_report=False,
                )
            _req(len(spy7.bad_shapes) == 0, f"R2-10 FakeCUDA shape violation ({fk_dt}): {spy7.bad_shapes[:5]}")
    return fk_ops_by_dtype


def _run_self_test(output_json: str | None = None, seed: int = 20260801) -> dict[str, Any]:
    """Exhaustive synthetic verification suite (works under ``python -O``; zero ``pytest`` dependency)."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact Qwen3.5-0.8B parameter ledgers + Qwen-scale exact DP bin count
    ledgers = build_qwen35_0p8b_reference_ledgers_v80()
    _req(ledgers["teacher"]["total_params"] == 752_393_024, "teacher total_params mismatch")
    _req(ledgers["candidate_a"]["total_params"] == 601_726_784, "cand_a total_params mismatch")
    _req(ledgers["M1"].total_params == 601_662_784, "M1 total_params mismatch")
    _req(ledgers["M2"].residual_params == 3_547_136, "M2 residual_params mismatch")
    _req(ledgers["saving_vs_cand_a"] == 64_000, "saving_vs_cand_a mismatch")
    _req(pooled_vs_multi_subspace_param_gap_v80(6, 1000, 16) == 6 * 5 * 1000 * 16, "MV39 gap mismatch")
    for q_sizes in (QWEN35_0P8B_M1_CLUSTER_SIZES, (200003, 20011, 15013, 10007, 3269, 17)):
        q_plan = build_dynamic_cluster_plan_v80(
            name="Q_test", cluster_sizes=q_sizes, hidden_size=1024, max_vocab_params=QWEN35_0P8B_CAND_A_VOCAB_PARAMS
        )
        q_cat = _build_m3_discrete_catalog_v80(q_plan, allow_residual_rank=16, rank_delta=32)
        q_costs = [
            [
                cluster_storage_params_v80(q_sizes[c], h, 1024, r, residual_rank=u, tail_bias=True)
                for h, r, u in q_cat[c]
            ]
            for c in range(6)
        ]
        q_red = reduce_exact_integer_budget_v80(
            q_costs, [[True] * len(row) for row in q_costs], QWEN35_0P8B_CAND_A_VOCAB_PARAMS, max_bins=65536
        )
        _req(q_red.cap_bins <= 65536, f"Qwen exact DP exceeded max bins: {q_red.cap_bins}")

    # 2. 20 random 6-cluster exact integer-budget Bellman DP checks vs brute force
    torch.manual_seed(101)
    for trial in range(20):
        c_cnt, k_cnt = 6, 3
        raw_c = [[int(torch.randint(1, 5, ()).item()) * 32 for _ in range(k_cnt)] for _ in range(c_cnt)]
        val_c = [[True] * k_cnt for _ in range(c_cnt)]
        min_sum = sum(min(r) for r in raw_c)
        max_sum = sum(max(r) for r in raw_c)
        b_cap = min_sum + ((max_sum - min_sum) * ((trial % 4) + 1)) // 5
        red = reduce_exact_integer_budget_v80(raw_c, val_c, b_cap, max_bins=1024)
        losses = torch.rand((c_cnt, k_cnt), device=dev, dtype=torch.float64) * 5.0
        dp_r = solve_exact_bellman_dp_device_v80(
            losses,
            torch.tensor(red.option_bin_costs, device=dev, dtype=torch.int64),
            torch.tensor(red.option_valid, device=dev, dtype=torch.bool),
            red.cap_bins,
        )
        _req(bool(dp_r["ok"].item()) and float(dp_r["bellman_slack"].item()) < 1e-12, "DP slack failed")
        l_cpu = losses.detach().to("cpu").tolist()
        best_bf = float("inf")

        def _dfs(
            idx: int,
            cur_c: int,
            cur_l: float,
            *,
            _cap: int = b_cap,
            _c_cnt: int = c_cnt,
            _k_cnt: int = k_cnt,
            _raw_c: list[list[int]] = raw_c,
            _l_cpu: list[list[float]] = l_cpu,
        ) -> None:
            nonlocal best_bf
            if cur_c > _cap:
                return
            if idx == _c_cnt:
                if cur_l < best_bf:
                    best_bf = cur_l
                return
            for j in range(_k_cnt):
                _dfs(idx + 1, cur_c + _raw_c[idx][j], cur_l + _l_cpu[idx][j])

        _dfs(0, 0, 0.0)
        _req(abs(float(dp_r["opt_loss"].item()) - best_bf) < 1e-12, "DP opt_loss != brute force")

    # 3. Weighted SVD + Jacobi extreme scaling & dynamic range checks
    torch.manual_seed(202)
    for _ in range(10):
        e_m = torch.randn((32, 12), device=dev, dtype=torch.float64)
        w_m = torch.rand((32,), device=dev, dtype=torch.float64) + 0.05
        a_g = torch.randn((12, 12), device=dev, dtype=torch.float64)
        r_m, ri_m, ok_r = device_spd_metric_factors_f64(a_g.T @ a_g, reg=1e-3, n_sweeps=10)
        _req(bool(ok_r.item()), "SPD metric factors failed")
        svd_r = fit_cluster_weighted_svd_v80(e_m, w_m, r_m, ri_m, 4, row_tile_size=11, n_sweeps=10)
        _req(bool(svd_r["ok"].item()), "Weighted SVD failed")
        x_w = w_m.sqrt().unsqueeze(-1) * (e_m @ r_m)
        s_ref = torch.linalg.svdvals(x_w).square()
        _req(torch.allclose(svd_r["evals"][:12], s_ref, atol=1e-9, rtol=1e-8), "SVD eigenvalues mismatch")
        rec = svd_r["u"] @ svd_r["b"].transpose(0, 1)
        err_rec = (w_m.sqrt().unsqueeze(-1) * ((e_m - rec) @ r_m)).square().sum()
        _req(abs(float(err_rec.item()) - float(svd_r["ey_residuals"][4].item())) < 1e-9, "EY residual mismatch")

    ev_302, _, ok_302, _, _ = _verified_jacobi_eigh_f64(
        torch.eye(2, device=dev, dtype=torch.float64) * 1e-302, n_sweeps=6
    )
    _req(bool(ok_302.item()) and abs(float(ev_302[0].item()) - 1e-302) <= 1e-314, "1e-302 Jacobi failed")
    w_hi, ok_hi = _normalize_domain_weights_f64(torch.tensor([1e308, 1e308], device=dev, dtype=torch.float64), 2, dev)
    w_lo, ok_lo = _normalize_domain_weights_f64(torch.tensor([1e-310, 1e-310], device=dev, dtype=torch.float64), 2, dev)
    _req(bool(ok_hi.item()) and bool(ok_lo.item()), "Scale-invariant domain weight norm failed")
    _req(torch.allclose(w_hi, torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64), atol=1e-12), "w_hi mismatch")
    _req(torch.allclose(w_lo, torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64), atol=1e-12), "w_lo mismatch")

    # 4. Constructive multi-script separation + Hedge minimax + atomic rollback
    toks96 = _build_synthetic_multiscript_tokens_v80(96)
    tax96 = build_vocab_taxonomy_v80(96, token_strings=toks96, device=dev)
    w_sep = torch.zeros((96, 24), device=dev, dtype=torch.float64)
    torch.manual_seed(303)
    for c in range(6):
        w_sep[tax96.cluster_token_ids[c], 4 * c : 4 * (c + 1)] = torch.randn((16, 4), device=dev, dtype=torch.float64)
    st_sep = StreamedMultiDomainStatsV80(6, 96, 24, device=dev)
    for c in range(6):
        h_c = torch.randn((16, 24), device=dev, dtype=torch.float64) * 0.3
        y_c = tax96.cluster_token_ids[c]
        st_sep.update_domain_batch(c, h_c, y_c, w_sep, input_ids=y_c, vocab_chunk_size=24, context_chunk_size=8)
    cfg_sep = MinimaxVocabConfigV80(vocab_chunk_size=24, context_chunk_size=8, hedge_rounds=8, jacobi_sweeps=10)
    m1_sep_plan = StratifiedVocabPlanV80(
        name="M1_sep", vocab_size=96, hidden_size=24, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(0, 0, 0, 0, 0, 0),
        tied_ranks=(4, 4, 4, 4, 4, 4), residual_ranks=(0, 0, 0, 0, 0, 0), tail_bias=False,
    )
    m1_sep = compile_stratified_vocab_from_plan_v80(
        w_sep, tax96, st_sep, m1_sep_plan, cfg_sep, deploy_dtype=torch.float64
    )
    _req(bool(m1_sep["ok"].item()), "M1 separation compile failed")
    pooled_rank_eq = m1_sep_plan.vocab_params // (96 + 24)
    m1_rec_err = max(
        float(
            (w_sep.index_select(0, m1_sep["vocab"].get_tail_ids(c))
             - m1_sep["vocab"].tail_u[c] @ m1_sep["vocab"].tail_b[c].transpose(0, 1)).abs().amax().item()
        )
        for c in range(6)
    )
    pooled_err_sq = float(torch.linalg.svdvals(w_sep)[pooled_rank_eq:].square().sum().item())
    _req(m1_rec_err < 1e-10 and pooled_err_sq > 10.0, "Constructive separation failed")

    h_cat = [[(0, 2, 0), (0, 4, 0), (0, 3, 1)] for _ in range(6)]
    h_res = run_minimax_hedge_compiler_v80(
        w_sep, tax96, st_sep, h_cat, m1_sep_plan.vocab_params, cfg_sep, deploy_dtype=torch.float64
    )
    _req(bool(h_res["ok"].item()) and h_res["optimization"]["all_ok"] is True, "Hedge compiler failed")
    _req(
        h_res["optimization"]["dual_lower_bound"] <= h_res["optimization"]["best_worst_surrogate_loss"] + 1e-7,
        "Dual LB certificate violated",
    )

    # 5. Streamed 60-group Bregman + B23 witness + Knuth EFT excess NLL + Unicode + Gates
    torch.manual_seed(404)
    w_t = torch.randn((96, 24), device=dev, dtype=torch.float64) * 0.4
    w_s = w_t + torch.randn((96, 24), device=dev, dtype=torch.float64) * 0.15
    h_ev = torch.randn((20, 24), device=dev, dtype=torch.float64)
    y_ev = torch.randint(0, 96, (20,), device=dev, dtype=torch.int64)
    dec_res = evaluate_streamed_bregman_decomposition_v80(
        w_t, w_s, [h_ev], [h_ev], [y_ev], tax96, cfg_sep, sync_report=True
    )
    _req(dec_res["decomposition_verified"] is True, "Streamed Bregman decomposition failed")
    z_t_ref, z_s_ref = h_ev @ w_t.T, h_ev @ w_s.T
    lp_ref, lq_ref = F.log_softmax(z_t_ref, dim=-1), F.log_softmax(z_s_ref, dim=-1)
    kl_dense = float((lp_ref.exp() * (lp_ref - lq_ref)).sum(dim=-1).mean().item())
    _req(abs(dec_res["forward_kl"] - kl_dense) < 1e-12, "Streamed KL != dense reference")

    tax_b23 = build_vocab_taxonomy_v80(3, token_strings=["aa", "bb", "中"], device=dev)
    dec_b23 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.tensor([2], device=dev, dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, 0.0, -100.0], device=dev, dtype=torch.float64),
        student_bias=torch.tensor([-1e16, -1e16 + 2.0, 0.0], device=dev, dtype=torch.float64),
    )
    _req(
        dec_b23["decomposition_verified"]
        and abs(dec_b23["within_script_kl"] - (1.0 - math.log(2.0) + math.log(1.0 + math.exp(-2.0)))) < 1e-11,
        "B23 conditional KL witness failed",
    )
    for t_mag in (float(2**46), 1e16, 1e20):
        dec_r401 = evaluate_streamed_bregman_decomposition_v80(
            torch.zeros((3, 1), device=dev, dtype=torch.float64),
            torch.zeros((3, 1), device=dev, dtype=torch.float64),
            [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
            [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
            [torch.tensor([1], device=dev, dtype=torch.int64)],
            tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
            teacher_bias=torch.tensor([0.0, -t_mag, -t_mag], device=dev, dtype=torch.float64),
            student_bias=torch.tensor([t_mag, -0.05, 0.0], device=dev, dtype=torch.float64),
        )
        _req(abs(dec_r401["excess_nll"] - 0.05) < 1e-12, f"Knuth EFT excess NLL failed at T={t_mag}")

    _req(classify_token_string_v80("\U00016FE3")[1] == 1, "Unicode 16 CJK check failed")
    _req(classify_token_string_v80("\uAB65")[:2] == (3, 5), "Unicode 16 Greek check failed")
    ex_ok_val = math.log(21.0 / 20.0) - 1e-4
    dom_ok_mock = {
        d: {
            "excess_nll": ex_ok_val, "forward_kl": 0.04, "teacher_nll": 2.0,
            "student_nll": 2.0 + ex_ok_val, "scored_tokens": 100, "decomposition_verified": True,
        }
        for d in CANONICAL_DOMAINS_V80
    }
    g_pass = check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_ok_mock,
        four_arm_verified=True, downstream_teacher_correct=542, downstream_student_correct=533,
        downstream_total_examples=1000, gpu_purity_verified=True,
    )
    _req(g_pass["overall_pass"] is True, "Gap #1 passing gate check failed")

    # 6. 4-dtype FakeTensorMode CUDA purity audit
    fk_ops_by_dtype = _run_fakecuda_purity_suite()

    report = {
        "schema_version": MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
        "mode": "synthetic_self_test",
        "status": "PASS",
        "seed": seed,
        "qwen35_0p8b_m1_total_params": ledgers["M1"].total_params,
        "qwen35_0p8b_m2_residual_params": ledgers["M2"].residual_params,
        "equal_budget_m1_max_err": m1_rec_err,
        "equal_budget_pooled_err_sq": pooled_err_sq,
        "streamed_60group_kl_err": dec_res["kl_sum_error"],
        "streamed_partition_chain_err": dec_res["chain_rule_error"],
        "b23_conditional_kl_witness": dec_b23["within_script_kl"],
        "fake_cuda_purity_traps": 0,
        "fake_cuda_ops_by_dtype": fk_ops_by_dtype,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _assert_strict_rfc8259_json(report)
    if output_json is not None:
        _save_json_atomic(output_json, report)
    return report
