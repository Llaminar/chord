# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive 4-dtype FakeCUDA purity audit, positive controls & analytical self-test."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.blackbox_recreation.estimators_and_gates import (
    cluster_bootstrap_ci_v80,
    evaluate_blackbox_recreation_gates_v80,
)
from chord_v80.blackbox_recreation.evaluator import HeldOutEvaluatorV80
from chord_v80.blackbox_recreation.fact_retrieval import (
    ChordDyadicFactMemoryV80,
    build_independent_fact_corpus_v80,
)
from chord_v80.blackbox_recreation.fcd_and_gkd import (
    apply_on_policy_gkd_step_v80,
    locate_blackbox_fcd_v80,
)
from chord_v80.blackbox_recreation.ledgers import (
    CommonVocabMappingV80,
    check_l4_memory_admission_v80,
    compute_50_80_95_knee_ledger_v80,
    compute_fano_fact_bits_lower_bound_v80,
    qwen25_reference_pair_ledger_v80,
)
from chord_v80.blackbox_recreation.numerics import (
    coarsened_topk_kl_tv_f64_v80,
    solve_spd_f64_v80,
    symmetric_eigh_f64_v80,
)
from chord_v80.blackbox_recreation.oracle import (
    BudgetExceededError,
    OracleBudgetV80,
    SealedTeacherOracleV80,
)
from chord_v80.blackbox_recreation.pipeline_arms import score_arm_post_freeze_v80
from chord_v80.blackbox_recreation.pullback_and_frozen95 import (
    compute_behavioral_fisher_pullback_v80,
    detect_frozen95_feasibility_v80,
    fit_protected_blackbox_ridge_v80,
)
from chord_v80.blackbox_recreation.synthetic_models import MiniCausalLMV80
from chord_v80.blackbox_recreation.tiled_vocab import tiled_topk_and_tail_logp_v80

__all__ = [
    "FakeCudaGuardV80",
    "audit_four_dtype_fakecuda_v80",
    "run_self_test_v80",
]

_FORBIDDEN_OP_SUBSTRINGS: tuple[str, ...] = (
    "linalg",
    "cholesky",
    "symeig",
    "_local_scalar_dense",
    "lift_fresh",
    "nonzero",
    "_unique",
)


class FakeCudaGuardV80(TorchDispatchMode):
    """Strict dispatch monitor catching forbidden ops, CPU allocs/D2H copies & any dense ``[*, V]`` alloc."""

    def __init__(
        self,
        *,
        forbidden_vocab_dim: int | None = None,
        forbid_cpu: bool = True,
    ) -> None:
        super().__init__()
        self.forbidden_vocab_dim = forbidden_vocab_dim
        self.forbid_cpu = forbid_cpu
        self.op_count: int = 0
        self.violations: list[str] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kw = {} if kwargs is None else kwargs
        self.op_count += 1
        op_name = str(func)
        for bad in _FORBIDDEN_OP_SUBSTRINGS:
            if bad in op_name:
                self.violations.append(f"forbidden_op:{op_name}")
        out = func(*args, **kw)
        tensors = [out] if isinstance(out, torch.Tensor) else (list(out) if isinstance(out, (tuple, list)) else [])
        for t in tensors:
            if not isinstance(t, torch.Tensor):
                continue
            if self.forbid_cpu and t.device.type == "cpu":
                self.violations.append(f"forbidden_cpu_tensor:{tuple(t.shape)}@{op_name}")
            if self.forbidden_vocab_dim is not None and t.ndim >= 2 and int(t.shape[-1]) == self.forbidden_vocab_dim:
                self.violations.append(f"forbidden_vocab_alloc:{tuple(t.shape)}@{op_name}")
        return out


@torch.no_grad()
def _run_positive_controls_v80() -> dict[str, bool]:
    """Verify FakeCudaGuardV80 non-vacuously catches dense vocab allocs, CPU/D2H copies & host syncs."""
    # 1. Dense [M, V] AND singleton [1, V] vocab allocation traps
    g1 = FakeCudaGuardV80(forbidden_vocab_dim=96, forbid_cpu=True)
    with FakeTensorMode(allow_non_fake_inputs=True), g1:
        h = torch.randn((7, 8), device="cuda", dtype=torch.float32)
        w = torch.randn((96, 8), device="cuda", dtype=torch.float32)
        _ = h @ w.transpose(0, 1)
    ctrl_mv = any("forbidden_vocab_alloc" in v for v in g1.violations)

    g1s = FakeCudaGuardV80(forbidden_vocab_dim=96, forbid_cpu=True)
    with FakeTensorMode(allow_non_fake_inputs=True), g1s:
        h1 = torch.randn((1, 8), device="cuda", dtype=torch.float32)
        w1 = torch.randn((96, 8), device="cuda", dtype=torch.float32)
        _ = h1 @ w1.transpose(0, 1)
    ctrl_1v = any("forbidden_vocab_alloc" in v for v in g1s.violations)

    # 2. CPU tensor creation / D2H copy trap
    g2 = FakeCudaGuardV80(forbid_cpu=True)
    with FakeTensorMode(allow_non_fake_inputs=True), g2:
        x = torch.ones((4,), device="cuda", dtype=torch.float32)
        _ = x.to("cpu")
    ctrl_cpu = any("forbidden_cpu_tensor" in v for v in g2.violations)

    # 3. Host sync (_local_scalar_dense) trap on real CPU tensor
    g3 = FakeCudaGuardV80(forbid_cpu=False)
    with g3:
        _ = torch.tensor(1.0).item()
    ctrl_sync = any("_local_scalar_dense" in v for v in g3.violations)

    return {
        "vocab_alloc_trap": ctrl_mv,
        "singleton_vocab_alloc_trap": ctrl_1v,
        "cpu_d2h_trap": ctrl_cpu,
        "host_sync_trap": ctrl_sync,
    }


@torch.no_grad()
def audit_four_dtype_fakecuda_v80() -> dict[str, Any]:
    """Execute the full black-box recreation hot-path graph across BF16/FP16/FP32/FP64 FakeCUDA."""
    dtypes: tuple[tuple[str, torch.dtype], ...] = (
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
        ("fp64", torch.float64),
    )
    per_dtype: dict[str, dict[str, Any]] = {}
    total_ops = 0
    total_violations = 0

    m_rows, d_model, v_stu, k_top = 8, 6, 23, 4  # V=23 < default tile_v=32 tests effective_vocab_tile_v80!
    v_map = CommonVocabMappingV80(
        teacher_vocab_size=31,
        student_vocab_size=v_stu,
        shared_vocab_size=19,
        eos_token_id=0,
        pad_token_id=1,
    )

    for label, dt in dtypes:
        guard = FakeCudaGuardV80(forbidden_vocab_dim=v_stu, forbid_cpu=True)
        with FakeTensorMode(allow_non_fake_inputs=True), guard:
            dev = torch.device("cuda")
            h = torch.randn((m_rows, d_model), device=dev, dtype=dt)
            h_prot = torch.randn((4, d_model), device=dev, dtype=dt)
            lm_head = torch.nn.Linear(d_model, v_stu, bias=False, device=dev, dtype=dt)
            ids_k = torch.arange(k_top, device=dev, dtype=torch.int64).unsqueeze(0).expand(m_rows, k_top)
            lp_t = torch.full((m_rows, k_top), -2.0, device=dev, dtype=dt)
            tail_t = torch.full((m_rows,), 1.0 - float(k_top) * math.exp(-2.0), device=dev, dtype=dt)
            tgt = torch.zeros((m_rows,), device=dev, dtype=torch.int64)

            # 1. Two-pass shift-centered tiled top-K + exact OTHER logp + coarsened KL/TV (zero [M, V]!)
            tiled = tiled_topk_and_tail_logp_v80(h, lm_head.weight, ids_k, tile_v=32)
            _ = coarsened_topk_kl_tv_f64_v80(
                lp_t,
                tail_t,
                tiled["topk_logits"],
                tiled["logz"],
                student_topk_logp=tiled["topk_logp"],
                student_tail_logp=tiled["tail_logp"],
                topk_ids=ids_k,
            )

            # 2. Exact shift-invariant fisherPull + frozen95 + protected ridge + scaled Jacobi SPD
            fp_out = compute_behavioral_fisher_pullback_v80(h, lm_head.weight, ids_k, tile_v=32)
            _ = detect_frozen95_feasibility_v80(h, lp_t.to(torch.float64) - fp_out["student_topk_logp"])
            _ = fit_protected_blackbox_ridge_v80(h, lp_t, h_prot=h_prot, lambda_prot=1.0, lambda_ridge=0.1)
            gram_spd = (h.to(torch.float64).transpose(0, 1) @ h.to(torch.float64)) + torch.eye(
                d_model, device=dev, dtype=torch.float64
            )
            _ = solve_spd_f64_v80(gram_spd, torch.ones((d_model, 2), device=dev, dtype=torch.float64))

            # 3. Full-vocab tiled SFT, forward_kl AND reverse_kl GKD (zero [M, V]!)
            _ = apply_on_policy_gkd_step_v80(h, lm_head, target_ids=tgt, mode="sft", tile_v=32)
            _ = apply_on_policy_gkd_step_v80(
                h, lm_head, topk_common_ids=ids_k, topk_logp_q=lp_t, tail_mass=tail_t, mode="forward_kl", tile_v=32
            )
            _ = apply_on_policy_gkd_step_v80(
                h, lm_head, topk_common_ids=ids_k, topk_logp_q=lp_t, tail_mass=tail_t, mode="reverse_kl", tile_v=32
            )

            # 4. Sealed O3+ oracle + exact FCD locator (separate teacher vocab 31 != 23)
            t_lm = MiniCausalLMV80(vocab_size=31, d_model=6, d_ff=12, num_layers=1, device=dev, dtype=dt)
            o3p = SealedTeacherOracleV80(
                t_lm.forward, v_map, channel="O3+", top_k=k_top, quant_bits=8, budget=OracleBudgetV80(max_calls=12)
            )
            p_ids = torch.ones((2, 4), device=dev, dtype=torch.int64)
            s_gen = torch.full((2, 2), 2, device=dev, dtype=torch.int64)
            _ = locate_blackbox_fcd_v80(o3p, p_ids, s_gen, counterfactual_window=2)

            # 5. Chord dyadic branch-and-bound retrieval, A8 retrieval-aware post-freeze scoring & cluster bootstrap!
            keys = torch.randn((8, d_model), device=dev, dtype=dt)
            ans = torch.arange(8, device=dev, dtype=torch.int64)
            mem = ChordDyadicFactMemoryV80(keys, ans, block_size=4)
            _ = mem.query(keys[:4], initial_blocks=2)
            s_lm = MiniCausalLMV80(
                vocab_size=v_stu, d_model=d_model, d_ff=2 * d_model, num_layers=1, device=dev, dtype=dt
            )
            ev_fake = HeldOutEvaluatorV80(t_lm.forward, v_map)
            t_eval_seq = torch.ones((2, 6), device=dev, dtype=torch.int64)
            fake_suite = SimpleNamespace(
                vocab_map=v_map,
                eval_prompts=p_ids,
                protected_eval_prompts=p_ids,
                eval_cluster_ids=torch.arange(2, device=dev, dtype=torch.int64),
                evaluator=ev_fake,
            )
            _ = score_arm_post_freeze_v80(
                s_lm,
                fake_suite,  # type: ignore[arg-type]
                t_eval_seq,
                t_eval_seq,
                prompt_len=4,
                gen_tokens=2,
                tile_v=16,
                retrieval_memory=mem,
                retrieval_alpha=0.5,
            )
            _ = cluster_bootstrap_ci_v80(
                torch.ones((8,), device=dev, dtype=dt),
                torch.arange(8, device=dev, dtype=torch.int64) // 2,
                n_resamples=20,
                num_clusters=4,
            )
            _ = cluster_bootstrap_ci_v80(
                torch.ones((8,), device=dev, dtype=dt),
                torch.arange(8, device=dev, dtype=torch.int64) // 2,
                n_resamples=20,
                num_clusters=None,
            )

        n_viol = len(guard.violations)
        total_ops += guard.op_count
        total_violations += n_viol
        per_dtype[label] = {"ops": guard.op_count, "violations": n_viol, "sample_violations": guard.violations[:5]}

    controls = _run_positive_controls_v80()
    return {
        "per_dtype": per_dtype,
        "total_ops": total_ops,
        "total_violations": total_violations,
        "positive_controls": controls,
        "all_controls_passed": all(controls.values()),
        "passed": (total_violations == 0) and all(controls.values()) and (total_ops > 0),
    }


@torch.no_grad()
def run_self_test_v80() -> dict[str, Any]:
    """Run all 10 analytical, security, numerical & 4-dtype FakeCUDA self-test checks."""
    checks: dict[str, bool] = {}

    # 1. Exact Qwen2.5-7B -> 1.5B reference ledger & L4 admission
    ref = qwen25_reference_pair_ledger_v80()
    adm_sep = check_l4_memory_admission_v80(
        teacher_bytes=ref["teacher_bf16_bytes"],
        student_bytes=ref["student_bf16_bytes"],
        workspace_bytes=1_073_741_824,
        mode="phase_separated",
        optimizer_state_multiplier=4,
    )
    adm_opt = check_l4_memory_admission_v80(
        teacher_bytes=ref["teacher_bf16_bytes"],
        student_bytes=ref["student_bf16_bytes"],
        workspace_bytes=1_073_741_824,
        mode="coresident_dense_optimizer",
        optimizer_state_multiplier=6,
    )
    checks["C01_qwen25_ledger_and_l4_admission"] = (
        ref["teacher_params"] == 7_615_616_512
        and ref["teacher_decode_flops_per_token"] == 14_140_571_648
        and ref["student_params"] == 1_543_714_304
        and ref["student_decode_flops_per_token"] == 3_087_138_816
        and bool(adm_sep["admitted"]) is True
        and bool(adm_opt["admitted"]) is False
    )

    # 2. Exact 50% / 80% / 95% Zipf & approximation-floor knee law (plus overflow-safe beta=1.001)
    k0 = compute_50_80_95_knee_ledger_v80(zipf_beta=2.0, d_inf_floor=0.0)
    k49 = compute_50_80_95_knee_ledger_v80(zipf_beta=2.0, d_inf_floor=0.049)
    k50 = compute_50_80_95_knee_ledger_v80(zipf_beta=2.0, d_inf_floor=0.05)
    k_ov = compute_50_80_95_knee_ledger_v80(zipf_beta=1.001, d_inf_floor=0.0)
    checks["C02_knee_50_80_95_law"] = (
        abs(float(k0["passive_ratio_50_to_80"]) - 6.25) < 1.0e-12
        and abs(float(k0["passive_ratio_80_to_95"]) - 16.0) < 1.0e-12
        and abs(float(k0["targeted_ratio_80_to_95"]) - 4.0) < 1.0e-12
        and abs(float(k49["passive_ratio_80_to_95"]) - 22801.0) < 1.0e-6
        and bool(k50["feasible_95"]) is False
        and bool(k_ov["ratio_overflowed"]) is True
    )

    # 3. Exact binary Fano lower bound (27.807191 bits) & exact Chord dyadic retrieval recall
    f_bin = compute_fano_fact_bits_lower_bound_v80(num_facts=100, alphabet_size=2, target_retention=0.80)
    corpus = build_independent_fact_corpus_v80(num_train=8, num_eval=32, alphabet_size=16, key_dim=12, seed=7)
    mem = ChordDyadicFactMemoryV80(corpus.eval_keys, corpus.eval_answers, block_size=4)
    ret = mem.evaluate_fact_retention(
        corpus.eval_keys,
        corpus.eval_answers,
        alphabet_size=16,
        parametric_accuracy=1.0 / 16.0,
        parametric_bits_received=0.0,
    )
    checks["C03_fact_fano_and_dyadic_retrieval"] = (
        abs(float(f_bin["shannon_bits_lower_bound"]) - 27.80719051126377) < 1.0e-9
        and corpus.disjoint_verified
        and abs(float(ret["retrieval_accuracy"]) - 1.0) < 1.0e-12
        and bool(ret["parametric_respects_fano"]) is True
    )

    # 4. Sealed oracle isolation (no teacher callable on oracle) & budget enforcement
    v_map = CommonVocabMappingV80(
        teacher_vocab_size=32, student_vocab_size=24, shared_vocab_size=24, eos_token_id=0, pad_token_id=1
    )
    tiny_t = MiniCausalLMV80(vocab_size=32, d_model=8, d_ff=16, num_layers=1).eval()
    o1 = SealedTeacherOracleV80(tiny_t.forward, v_map, channel="O1", budget=OracleBudgetV80(max_calls=1))
    no_callable_attr = not any(callable(v) for v in vars(o1).values())
    blocked_prefix = False
    try:
        o1.query(
            torch.ones((1, 3), dtype=torch.int64), max_new_tokens=2, forced_prefix=torch.ones((1, 1), dtype=torch.int64)
        )
    except ValueError:
        blocked_prefix = True
    r_ok = o1.query(torch.ones((1, 3), dtype=torch.int64), max_new_tokens=2)
    blocked_budget = False
    try:
        o1.query(torch.full((1, 3), 2, dtype=torch.int64), max_new_tokens=2)
    except BudgetExceededError:
        blocked_budget = True
    checks["C04_sealed_oracle_isolation_and_budget"] = (
        no_callable_attr and blocked_prefix and blocked_budget and r_ok.topk_common_ids is None
    )

    # 5. Scaled Jacobi SPD solver rejects asymmetric 1e308, rank-1 singular, and unconverged indefinite
    a_asym_big = 1.0e308 * torch.tensor(
        [[1.0, 0.1, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64
    )
    b_big = 1.0e308 * torch.tensor([[0.1], [0.2], [0.3], [0.4]], dtype=torch.float64)
    s_asym_big = solve_spd_f64_v80(a_asym_big, b_big)
    g_indef = torch.tensor([[1.0, 0.71, 0.71], [0.71, 1.0, 0.0], [0.71, 0.0, 1.0]], dtype=torch.float64)
    s_indef_1 = solve_spd_f64_v80(g_indef, torch.empty((3, 0), dtype=torch.float64), max_sweeps=1)
    s_underflow = solve_spd_f64_v80(
        torch.tensor([[1.0e308]], dtype=torch.float64), torch.tensor([[1.0e-20]], dtype=torch.float64)
    )
    g_good = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    s_good = solve_spd_f64_v80(g_good, torch.tensor([[5.0], [4.0]], dtype=torch.float64))
    evals_g, _, eig_ok = symmetric_eigh_f64_v80(g_good)
    checks["C05_jacobi_spd_certification"] = (
        (not bool(s_asym_big["ok"]))
        and (not bool(s_indef_1["ok"]))
        and (not bool(s_underflow["ok"]))
        and bool(s_good["ok"])
        and bool(eig_ok.item())
        and float((s_good["solution"] - torch.ones((2, 1), dtype=torch.float64)).abs().max().item()) < 1.0e-10
        and float(evals_g[0].item()) > float(evals_g[1].item()) > 0.0
    )

    # 6. Coarsened KL/TV data processing & +1e16 shift invariance via tiled_topk_and_tail_logp_v80
    h_shift = torch.zeros((1, 2), dtype=torch.float64)
    w_shift = torch.zeros((2, 2), dtype=torch.float64)
    b_shift = torch.tensor([1.0e16, 1.0e16], dtype=torch.float64)
    t_sh = tiled_topk_and_tail_logp_v80(
        h_shift, w_shift, torch.tensor([[0]], dtype=torch.int64), lm_bias=b_shift, tile_v=1
    )
    kl_sh = coarsened_topk_kl_tv_f64_v80(
        torch.log(torch.tensor([[0.5]], dtype=torch.float64)),
        torch.tensor([0.5], dtype=torch.float64),
        t_sh["topk_logits"],
        t_sh["logz"],
        student_topk_logp=t_sh["topk_logp"],
        student_tail_logp=t_sh["tail_logp"],
    )
    checks["C06_coarsened_kl_tv_soundness"] = (
        bool(kl_sh["valid"][0].item())
        and float(kl_sh["kl_forward"][0].item()) < 1.0e-12
        and float(kl_sh["tv"][0].item()) < 1.0e-12
    )

    # 7. Exact shift-invariant fisherPull including OTHER derivative ([1,2] vs [2,3] both give 0.25!)
    h0 = torch.zeros((1, 1), dtype=torch.float64)
    fp1 = compute_behavioral_fisher_pullback_v80(
        h0, torch.tensor([[1.0], [2.0]], dtype=torch.float64), torch.tensor([[0]], dtype=torch.int64), tile_v=1
    )
    fp2 = compute_behavioral_fisher_pullback_v80(
        h0, torch.tensor([[2.0], [3.0]], dtype=torch.float64), torch.tensor([[0]], dtype=torch.int64), tile_v=1
    )
    checks["C07_fisher_pullback_shift_invariant_psd"] = (
        bool(fp1["psd_valid"])
        and bool(fp2["psd_valid"])
        and abs(float(fp1["fisher_pullback"][0, 0].item()) - 0.25) < 1.0e-12
        and abs(float(fp2["fisher_pullback"][0, 0].item()) - 0.25) < 1.0e-12
    )

    # 8. frozen95 exact separation + ill-conditioned diag(1, 1e-6) in-span retention
    h_span = torch.eye(4, 2, dtype=torch.float64)
    y_in = torch.tensor([[1.0], [2.0], [0.0], [0.0]], dtype=torch.float64)
    y_orth = torch.tensor([[2.0], [0.0], [1.0], [0.0]], dtype=torch.float64)
    f_in = detect_frozen95_feasibility_v80(h_span, y_in)
    f_out = detect_frozen95_feasibility_v80(h_span, y_orth)
    f_ill = detect_frozen95_feasibility_v80(
        torch.diag(torch.tensor([1.0, 1.0e-6], dtype=torch.float64)),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
    )
    checks["C08_frozen95_exact_separation"] = (
        bool(f_in["frozen95_feasible"]) is True
        and bool(f_out["frozen95_feasible"]) is False
        and abs(float(f_out["orth_energy_frac"]) - 0.2) < 1.0e-10
        and bool(f_ill["frozen95_feasible"]) is True
        and abs(float(f_ill["rho_zb"]) - 1.0) < 1.0e-9
    )

    # 9. Protected ridge & locked gate fail-closed rejection
    ha = torch.randn((16, 4), dtype=torch.float64)
    hp = torch.randn((16, 4), dtype=torch.float64)
    dy = torch.randn((16, 2), dtype=torch.float64)
    r_lo = fit_protected_blackbox_ridge_v80(ha, dy, h_prot=hp, lambda_prot=0.01, lambda_ridge=1.0e-3)
    r_hi = fit_protected_blackbox_ridge_v80(ha, dy, h_prot=hp, lambda_prot=100.0, lambda_ridge=1.0e-3)
    bad_gate_rejected = False
    try:
        evaluate_blackbox_recreation_gates_v80({"all_solvers_ok": "False"}, required_protected_tiers=("tier_a",))
    except ValueError:
        bad_gate_rejected = True
    checks["C09_protected_ridge_and_gate_fail_closed"] = (
        bool(r_lo["ok"])
        and bool(r_hi["ok"])
        and float(r_hi["protected_drift_ratio"]) < float(r_lo["protected_drift_ratio"])
        and bad_gate_rejected
    )

    # 10. Full 4-dtype FakeCUDA audit
    fake_audit = audit_four_dtype_fakecuda_v80()
    checks["C10_four_dtype_fakecuda_zero_violations"] = bool(fake_audit["passed"])

    all_passed = all(checks.values())
    return {
        "self_test_passed": all_passed,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "fakecuda_audit": fake_audit,
    }
