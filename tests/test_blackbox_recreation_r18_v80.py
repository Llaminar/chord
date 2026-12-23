# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 18 & 19 adversarial regressions closing ALL R17 & R18 Astra findings & mutation survivors."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.blackbox_recreation import (
    ChordDyadicFactMemoryV80,
    CommonVocabMappingV80,
    HeldOutEvaluatorV80,
    MiniCausalLMV80,
    SealedTeacherOracleV80,
    apply_on_policy_gkd_step_v80,
    compute_behavioral_fisher_pullback_v80,
    decode_o2_prob_grid_v80,
    encode_o2_prob_grid_v80,
    fit_protected_blackbox_ridge_v80,
    solve_spd_f64_v80,
    student_tiled_rollout_v80,
    tiled_logsumexp_lm_head_v80,
    tiled_topk_and_tail_logp_v80,
)
from chord_v80.blackbox_recreation.ledgers import tiled_logsumexp_shifted_lm_head_v80


def test_r18_close_all_9_astra_r17_findings_and_3_mutations_v80() -> None:
    """Close ALL 9 Astra R17 findings (5 P1, 4 P2) & kill ALL 3 confirmed full-suite survivors."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R17-P1-01: Per-col RHS scaling, off-diagonal erasure guard, exact power-of-2 scaling & act_res on success!
    r_mc = solve_spd_f64_v80(t64([[1.0, 2.0**-500], [2.0**-500, 1.0]]), t64([[2.0**-300, 2.0**500], [0.0, 0.0]]))
    assert r_mc["ok"] is True
    assert abs(float(r_mc["solution"][1, 0].item()) - (-1.4996968138956312e-241)) / 1.4996968138956312e-241 < 1.0e-12
    assert abs(float(r_mc["solution"][1, 1].item()) + 1.0) < 1.0e-12
    r_off = solve_spd_f64_v80(t64([[2.0**600, 2.0**-500], [2.0**-500, 2.0**600]]), t64([[2.0**1023], [0.0]]))
    assert r_off["ok"] is False
    r_ex = solve_spd_f64_v80(t64([[1.0e300]]), t64([[1.0e300]]), max_rel_residual=1.0e-15)
    assert r_ex["ok"] is True and float(r_ex["solution"][0, 0].item()) == 1.0 and r_ex["rel_residual"] == 0.0

    # 2. R17-P1-02 & R17-P2-02: Underflow-free protected drift (including Fraction exponent path) & nonfinite h_prot!
    ha_p2, y_p2 = t64([[0.0, 2.0**-500], [0.0, 0.0]]), t64([[2.0**300], [2.0**1000]])
    r_dr1 = fr(
        ha_p2,
        y_p2,
        h_prot=t64([[1.0, 2.0**-800]]),
        lambda_prot=0.0,
        lambda_ridge=2.0**-1000,
        normalize_by_samples=False,
    )
    assert r_dr1["ok"] is True and abs(r_dr1["protected_drift_ratio"] - 0.5) < 1.0e-6
    r_dr2 = fr(
        ha_p2,
        y_p2,
        h_prot=t64([[1.0, 2.0**-500]]),
        lambda_prot=0.0,
        lambda_ridge=2.0**-1000,
        normalize_by_samples=False,
    )
    assert r_dr2["ok"] is True and abs(r_dr2["protected_drift_ratio"] - (2.0**299)) / (2.0**299) < 1.0e-6
    # Double-underflow (hp_u * dw_u < 2^-1000) resolved in exact Fraction exponent!
    r_duf = fr(
        torch.eye(3, dtype=torch.float64),
        t64([[2.0**800], [2.0**300], [0.0]]),
        h_prot=t64([[0.0, 2.0**-800, 1.0]]),
        lambda_prot=0.0,
        lambda_ridge=1.0,
        normalize_by_samples=False,
    )
    assert r_duf["ok"] is True and abs(r_duf["protected_drift_ratio"] - (2.0**-501)) / (2.0**-501) < 1.0e-12
    # Nonfinite h_prot rejected even when lambda_prot == 0.0!
    for bad_v in (float("nan"), float("inf"), -float("inf")):
        r_nf = fr(t64([[1.0]]), t64([[1.0]]), h_prot=t64([[bad_v]]), lambda_prot=0.0, lambda_ridge=1.0)
        assert r_nf["ok"] is False

    # 3. R17-P1-03: Finite extreme logits causing DD subtraction overflow MUST fail certification (dense & OTHER)!
    vm2 = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1)

    def fn_ext(x: Tensor) -> Tensor:
        return t64([[-1.0e308, 1.0e308], [0.0, 0.0]]).unsqueeze(0).expand(int(x.shape[0]), -1, -1).clone()

    r_ext = HeldOutEvaluatorV80(fn_ext, vm2).evaluate_sequence_divergence(fn_ext, ti([[0, 0]]), prompt_len=1)
    assert r_ext["distribution_valid"] is False and r_ext["exact_marginalized"] is False

    vm4, eye4 = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1), torch.eye(4, dtype=torch.float64)

    def _mk_ext4(next_row: list[float]):
        def _fn(inp: Tensor) -> Tensor:
            out = torch.full((int(inp.shape[0]), int(inp.shape[1]), 4), -1.0e9, dtype=torch.float64)
            out[:, 0] = t64([1.0e308, 0.0, -1.0e308, -1.0e308])
            if int(inp.shape[1]) >= 2:
                out[:, 1] = t64(next_row)
            return out

        return _fn

    ev_ext4 = HeldOutEvaluatorV80(_mk_ext4([0.0, -1.0e9, -1.0e9, -1.0e9]), vm4)
    fn_s_ext4 = _mk_ext4([-1.0e9, 0.0, -1.0e9, -1.0e9])
    for r_e4 in (
        ev_ext4.evaluate_sequence_divergence(fn_s_ext4, ti([[0, 2, 0]]), prompt_len=1),
        ev_ext4.evaluate_sequence_divergence(
            None,
            ti([[0, 2, 0]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": fn_s_ext4, "lm_weight": eye4, "tile_v": 1},
        ),
    ):
        assert r_e4["distribution_valid"] is False and r_e4["exact_marginalized"] is False

    # 4. R17-P1-04 & Survivor B: Tiled bias recentering preserves -D - delta + unbiased low-word MC-TV + 4-step OTHER!
    d39, dl14, eye2 = 2.0**39, 2.0**-14, torch.eye(2, dtype=torch.float64)
    exp_tv14 = -math.expm1(-dl14)

    def _mk_r2(rows: list[list[float]]):
        base = t64(rows).unsqueeze(0)
        return lambda x: base.expand(int(x.shape[0]), -1, -1).clone()

    t_b14 = _mk_r2([[0.0, -1.0e9], [-d39, 0.0], [0.0, 0.0]])
    s_h14 = _mk_r2([[-d39, 0.0], [0.0, -1.0e9], [0.0, 0.0]])
    s_d14 = _mk_r2([[-d39, dl14], [0.0, -1.0e9 + dl14], [0.0, dl14]])
    s_sb14 = _mk_r2([[-d39, dl14], [0.0, -1.0e9], [0.0, 0.0]])
    ev_b14 = HeldOutEvaluatorV80(t_b14, vm2)
    for rr in (
        ev_b14.evaluate_sequence_divergence(s_d14, ti([[0, 0, 0]]), prompt_len=1),
        ev_b14.evaluate_sequence_divergence(
            None,
            ti([[0, 0, 0]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": s_h14, "lm_weight": eye2, "lm_bias": t64([0.0, dl14]), "tile_v": 1},
        ),
        # Unbiased Survivor B witness (kills zeroing sl/tl in evaluator.py)!
        ev_b14.evaluate_sequence_divergence(s_sb14, ti([[0, 0, 0]]), prompt_len=1),
        ev_b14.evaluate_sequence_divergence(
            None,
            ti([[0, 0, 0]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": s_sb14, "lm_weight": eye2, "tile_v": 1},
        ),
    ):
        assert rr["distribution_valid"] and rr["exact_marginalized"] and abs(rr["mc_seq_tv"] - exp_tv14) < 1.0e-12

    # 4-step OTHER-prefix identity with student bias across tile_v=1,2,3 (0 spurious TV/KL)!
    b_o4 = t64([0.0, dl14, 0.0, 0.0])

    def _h_id4(inp: Tensor) -> Tensor:
        bsz, tl = int(inp.shape[0]), int(inp.shape[1])
        out = torch.full((bsz, tl, 4), -1.0e9, dtype=torch.float64)
        out[:, 0] = t64([-1.0e9, -1.0e9, 0.0, -d39])
        if tl >= 2:
            out[:, 1] = torch.where(
                (inp[:, 1] == 2).unsqueeze(-1), t64([-d39, 0.0, -1.0e9, -1.0e9]), t64([0.0, -1.0e9, -1.0e9, -1.0e9])
            )
        if tl >= 3:
            out[:, 2] = torch.where(
                (inp[:, 1] == 2).unsqueeze(-1), t64([0.0, -1.0e9, -1.0e9, -1.0e9]), t64([-1.0e9, 0.0, -1.0e9, -1.0e9])
            )
        return out

    ev_id4 = HeldOutEvaluatorV80(lambda x: _h_id4(x) + b_o4.view(1, 1, 4), vm4)
    for tv in (1, 2, 3):
        r_id4 = ev_id4.evaluate_sequence_divergence(
            None,
            ti([[0, 2, 0, 0]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": _h_id4, "lm_weight": eye4, "lm_bias": b_o4, "tile_v": tv},
        )
        assert r_id4["distribution_valid"] and r_id4["exact_marginalized"]
        assert r_id4["mean_step_tv"] < 1.0e-12 and r_id4["mean_step_kl_forward"] < 1.0e-12

    # 5. R17-P1-05: GKD rejects erased unit-scale update (H=[2^-600, 2^600], W=[[0,0],[2^-500,0]], lr=2^502)!
    for mode_u in ("forward_kl", "reverse_kl"):
        hd_u = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            hd_u.weight.copy_(t64([[0.0, 0.0], [2.0**-500, 0.0]]))
        w0 = hd_u.weight.detach().clone()
        r_u = gkd(
            t64([[2.0**-600, 2.0**600]]),
            hd_u,
            topk_common_ids=ti([[0, 1]]),
            topk_logp_q=t64([[-math.log(2.0), -math.log(2.0)]]),
            tail_mass=t64([0.0]),
            lr=2.0**502,
            mode=mode_u,
            tile_v=1,
        )
        assert r_u["ok"] is False and torch.equal(hd_u.weight, w0)

    # 6. R17-P2-01: 3-scale MC-TV recovers exact 1 - 2^-L for L=1..4 on BOTH shared & OTHER targets!
    d120, m60 = 2.0**120, 2.0**60
    vm3 = CommonVocabMappingV80(3, 3, 3, eos_token_id=0, pad_token_id=1)
    mk_c3 = lambda r: lambda x: t64(r).view(1, 1, 3).expand(int(x.shape[0]), int(x.shape[1]), 3).clone()  # noqa: E731
    ev_c3 = HeldOutEvaluatorV80(mk_c3([-d120, m60, 0.0]), vm3)
    for ans_l in (1, 2, 3, 4):
        r_c3 = ev_c3.evaluate_sequence_divergence(
            mk_c3([-d120, m60, m60]), torch.zeros((1, 1 + ans_l), dtype=torch.int64), prompt_len=1
        )
        assert (
            r_c3["distribution_valid"]
            and r_c3["exact_marginalized"]
            and abs(r_c3["mc_seq_tv"] - (1.0 - 0.5**ans_l)) < 1.0e-12
        )
    vm3o = CommonVocabMappingV80(3, 3, 2, eos_token_id=0, pad_token_id=1)
    r_c3o = HeldOutEvaluatorV80(mk_c3([m60, 0.0, -d120]), vm3o).evaluate_sequence_divergence(
        mk_c3([m60, m60, -d120]), ti([[0, 2, 2]]), prompt_len=1
    )
    assert r_c3o["distribution_valid"] and r_c3o["exact_marginalized"] and abs(r_c3o["mc_seq_tv"] - 0.75) < 1.0e-12

    # 7. R17-P2-03: Exact asymmetric GKD equilibrium (W=0, bias=[1,2,3], exact teacher) accepted at H=1 & H=2^14!
    hd_a = torch.nn.Linear(1, 3, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_a.weight.zero_()
        hd_a.bias.copy_(t64([1.0, 2.0, 3.0]))
    ids3 = ti([[0, 1, 2]])
    t_asym = tiled_topk_and_tail_logp_v80(t64([[1.0]]), hd_a.weight, ids3, lm_bias=hd_a.bias, tile_v=1)
    for h_a in (1.0, 2.0**14):
        for mode_a in ("forward_kl", "reverse_kl"):
            r_a = gkd(
                t64([[h_a]]),
                hd_a,
                topk_common_ids=ids3,
                topk_logp_q=t_asym["topk_logp"],
                tail_mass=t64([0.0]),
                lr=1.0,
                mode=mode_a,
                tile_v=1,
            )
            assert r_a["ok"] is True and r_a["weight_update_l2"] == 0.0

    # 8. R17-P2-04 Survivor C: Rollout with retrieval_memory performs <= 7 _local_scalar_dense reads (not 10)!
    stu_s = MiniCausalLMV80(vocab_size=16, d_model=4, d_ff=8, num_layers=1, dtype=torch.float64).eval()
    pr_s = ti([[1, 2]])
    mem_s = ChordDyadicFactMemoryV80(stu_s.forward_hidden(pr_s)[:, -1, :].detach(), ti([5]), block_size=1)
    scalar_reads = [0]

    class _ScalarSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if "_local_scalar_dense" in str(func):
                scalar_reads[0] += 1
            return func(*args, **(kwargs or {}))

    with _ScalarSpy():
        student_tiled_rollout_v80(
            stu_s,
            pr_s,
            max_new_tokens=1,
            greedy=True,
            tile_v=4,
            retrieval_memory=mem_s,
            retrieval_shared_vocab=12,
            retrieval_alpha=10.0,
        )
    assert scalar_reads[0] <= 7


def test_r19_close_all_7_astra_r18_findings_and_2_mutations_v80() -> None:
    """Close ALL 7 real-domain Astra R18 findings (2 P1, 5 P2) & kill BOTH confirmed R18 survivors."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R18-P1-01: Per-coordinate & protected-subspace RHS cancellation rejects erased drift across BF16/FP32/FP64!
    u19 = 2.0**-19
    h_r18 = [[u19, 0.0], [u19, 0.0], [u19, 0.0], [0.0, u19]]
    y_orig = [[2.0**39], [1.0e-5], [-(2.0**39)], [4096.0]]
    y_swap = [[2.0**39], [-(2.0**39)], [1.0e-5], [4096.0]]
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        for y_v in (y_orig, y_swap):
            r_er = fr(
                torch.tensor(h_r18, dtype=dt),
                torch.tensor(y_v, dtype=dt),
                h_prot=torch.tensor([[1.0, 0.0]], dtype=dt),
                lambda_ridge=2.0**-38,
                lambda_prot=0.0,
                normalize_by_samples=False,
            )
            assert r_er["ok"] is False
    # Reject h_prot=None (coord_cancel) & 45-deg rotation (exclusively kills removing prot_rhs_cancel)!
    assert (
        fr(t64(h_r18), t64(y_orig), lambda_ridge=2.0**-38, lambda_prot=0.0, normalize_by_samples=False)["ok"] is False
    )
    q45 = t64([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    r_rot = fr(
        t64(h_r18) @ q45,
        t64(y_orig),
        h_prot=t64([[1.0, 0.0]]) @ q45,
        lambda_ridge=2.0**-38,
        lambda_prot=0.0,
        normalize_by_samples=False,
    )
    assert r_rot["ok"] is False
    h_had = t64([[1.0, 1.0], [1.0, -1.0]])
    r_had = fr(h_had, t64([[1.0], [1.0]]), h_prot=t64([[0.0, 1.0]]), lambda_prot=0.0, lambda_ridge=1.0)
    assert r_had["ok"] is True and r_had["protected_drift_ratio"] < 1.0e-12

    # 2. R18-P1-02: TwoDiff bias recentering preserves exact dense/tiled parity on hidden=[0,0,-1e11], bias=[0,b,1e11]!
    vm3 = CommonVocabMappingV80(3, 3, 3, eos_token_id=0, pad_token_id=1)
    seq5 = ti([[0, 1, 1, 1, 1]])
    for b_mid, dts in ((1.0e-6, (torch.bfloat16, torch.float32, torch.float64)), (0.1, (torch.float64,))):
        for dt in dts:
            eye3 = torch.eye(3, dtype=dt)
            h_vec = torch.tensor([0.0, 0.0, -1.0e11], dtype=dt)
            b_vec = torch.tensor([0.0, b_mid, 1.0e11], dtype=dt)

            def _mk_h3(hv: Tensor = h_vec):
                return lambda x: hv.view(1, 1, 3).expand(int(x.shape[0]), int(x.shape[1]), 3).clone()

            fn_h3 = _mk_h3()
            fn_dense3 = lambda x, fh=fn_h3, bv=b_vec: fh(x) + bv.view(1, 1, 3)  # noqa: E731
            ev3 = HeldOutEvaluatorV80(fn_dense3, vm3)
            r_dn = ev3.evaluate_sequence_divergence(fn_dense3, seq5, prompt_len=1)
            assert (
                r_dn["distribution_valid"]
                and r_dn["exact_marginalized"]
                and float(r_dn["per_seq_token_agreement"].mean().item()) == 1.0
            )
            for tv in (1, 2):
                r_tl = ev3.evaluate_sequence_divergence(
                    None,
                    seq5,
                    prompt_len=1,
                    student_tiled_head={"forward_hidden": fn_h3, "lm_weight": eye3, "lm_bias": b_vec, "tile_v": tv},
                )
                assert r_tl["distribution_valid"] and r_tl["exact_marginalized"]
                assert float(r_tl["per_seq_token_agreement"].mean().item()) == 1.0
                assert r_tl["mean_step_tv"] < 1.0e-12 and r_tl["mc_seq_tv"] < 1.0e-12

    # 3. R18-P2-01: Exact nonzero-weight GKD equilibrium accepted across BF16/FP16/FP32/FP64 in forward & reverse KL!
    ids3 = ti([[0, 1, 2]])
    for d_eq, lr_eq in ((2048, 0.05), (256, 1.0)):
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            h_eq = torch.ones((1, d_eq), dtype=dt)
            hd_eq = torch.nn.Linear(d_eq, 3, bias=False, dtype=dt)
            with torch.no_grad():
                for j in range(3):
                    hd_eq.weight[j].fill_(float(j + 1) / float(d_eq))
            t_eq = tiled_topk_and_tail_logp_v80(h_eq, hd_eq.weight, ids3, tile_v=1)
            for mode_eq in ("forward_kl", "reverse_kl"):
                r_eq = gkd(
                    h_eq,
                    hd_eq,
                    topk_common_ids=ids3,
                    topk_logp_q=t_eq["topk_logp"],
                    tail_mass=t64([0.0]),
                    lr=lr_eq,
                    mode=mode_eq,
                    tile_v=1,
                )
                assert r_eq["ok"] is True and r_eq["loss"] == 0.0 and r_eq["weight_update_l2"] == 0.0
                assert r_eq["deployed_matches_proposed"] is True
    # 106-bit DD resolves 1e8 cancellation accurately, while unresolved 106-bit cancellation at H[3]=1e12 fails closed!
    hd_ce = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_ce.weight.copy_(t64([[1.0e8, 1.0, -1.0e8], [0.0, 0.0, 0.0]]))
    t_ce = tiled_topk_and_tail_logp_v80(t64([[1.0, 1.0, 1.0]]), hd_ce.weight, ti([[0, 1]]), tile_v=1)
    r_ce = gkd(
        t64([[1.0, 1.0, 1.0]]),
        hd_ce,
        topk_common_ids=ti([[0, 1]]),
        topk_logp_q=t_ce["topk_logp"],
        tail_mass=t64([0.0]),
        lr=0.05,
        mode="forward_kl",
        tile_v=1,
    )
    assert r_ce["ok"] is True and r_ce["loss"] == 0.0 and r_ce["weight_update_l2"] == 0.0
    hd_ce2 = torch.nn.Linear(4, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_ce2.weight.copy_(t64([[1.0e11, 1.0, -1.0e11, 0.0], [0.0, 0.0, 0.0, 0.0]]))
    t_ce2 = tiled_topk_and_tail_logp_v80(t64([[1.0, 1.0, 1.0, 1.0e12]]), hd_ce2.weight, ti([[0, 1]]), tile_v=1)
    assert bool(t_ce2["distribution_valid"].all().item())
    assert (
        gkd(
            t64([[1.0, 1.0, 1.0, 1.0e12]]),
            hd_ce2,
            topk_common_ids=ti([[0, 1]]),
            topk_logp_q=t_ce2["topk_logp"],
            tail_mass=t64([0.0]),
            lr=0.05,
            mode="forward_kl",
            tile_v=1,
        )["ok"]
        is False
    )

    # 4. R18-P2-02: Oracle top-K ranks on finite scaled logits BEFORE exp (returns [0, 1] on [1000, 3, 2, 1, 0])!
    vm45 = CommonVocabMappingV80(5, 4, 4, eos_token_id=0, pad_token_id=1)
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        lg5 = torch.tensor([1000.0, 3.0, 2.0, 1.0, 0.0], dtype=dt)

        def _fn5(x: Tensor, lv: Tensor = lg5) -> Tensor:
            return lv.view(1, 1, 5).expand(int(x.shape[0]), int(x.shape[1]), 5).clone()

        for ch in ("O2", "O3+"):
            orc = SealedTeacherOracleV80(_fn5, vm45, channel=ch, top_k=2, quant_bits=8)
            rsp = orc.query(ti([[0]]), max_new_tokens=1, greedy=True)
            assert rsp.topk_common_ids is not None and rsp.topk_common_ids[0, 0].tolist() == [0, 1]

    # 5. R18-P2-03: Public encode_o2_prob_grid_v80 rejects NaN, +-inf, out-of-[0,1], sum > 1 & bad shapes!
    for bad_p in (
        t64([[float("nan"), 0.25]]),
        t64([[float("inf"), 0.25]]),
        t64([[-float("inf"), 0.25]]),
        t64([[0.9, 0.9]]),
        t64([[-0.1, 0.5]]),
        t64([[1.1, 0.0]]),
        t64([0.5, 0.5]),
        torch.empty((1, 0), dtype=torch.float64),
    ):
        with pytest.raises(ValueError):
            encode_o2_prob_grid_v80(bad_p, quant_bits=8)

    # 6. R18-P2-04 (Mutation Killer): BF16 deployment rounding guard rejects 42.68% > 5% rounding error!
    hd_bf = torch.nn.Linear(1, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        hd_bf.weight.fill_(1.0)
    r_bf_bad = gkd(
        torch.ones((1, 1), dtype=torch.bfloat16),
        hd_bf,
        topk_common_ids=ti([[0, 1]]),
        topk_logp_q=t64([[math.log(0.75), math.log(0.25)]]),
        tail_mass=t64([0.0]),
        lr=0.02,
        mode="forward_kl",
        tile_v=1,
    )
    assert r_bf_bad["ok"] is True and r_bf_bad["deployed_update_l2"] > 0.0
    assert r_bf_bad["deployed_matches_proposed"] is False
    with torch.no_grad():
        hd_bf.weight.fill_(1.0)
    r_bf_ok = gkd(
        torch.ones((1, 1), dtype=torch.bfloat16),
        hd_bf,
        topk_common_ids=ti([[0, 1]]),
        topk_logp_q=t64([[math.log(0.75), math.log(0.25)]]),
        tail_mass=t64([0.0]),
        lr=0.5,
        mode="forward_kl",
        tile_v=1,
    )
    assert r_bf_ok["ok"] is True and r_bf_ok["deployed_matches_proposed"] is True

    # 7. R18-P2-05 (Mutation Killer): SPD symmetry guard rejects A=[[1, 1e-7], [0, 1]] (defect 1e-7 > 1e-8)!
    r_sym = solve_spd_f64_v80(t64([[1.0, 1.0e-7], [0.0, 1.0]]), t64([[1.0], [1.0]]))
    assert r_sym["ok"] is False


def test_r20_close_all_11_astra_r19_findings_and_5_mutations_v80() -> None:
    """Close ALL 11 real-domain Astra R19 findings (4 P1, 7 P2) & kill ALL 5 confirmed R19 survivors."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R19-P1-01: 106-bit DD Gram + refinement resolves exact rational drift across row orders & BF16/FP32/FP64!
    d27 = 2.0**-27
    h_g0 = [[1.0, 1.0], [d27, d27], [1.0, -1.0], [1.0, 0.0]]
    h_g1 = [[1.0, 1.0], [1.0, -1.0], [d27, d27], [1.0, 0.0]]
    y_g = [[0.0], [0.0], [0.0], [2.0**39]]
    ex_dr_g = (2.0**-54) * (2.0**39) / 12.0
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        for h_cur in (h_g0, h_g1):
            r_g = fr(
                torch.tensor(h_cur, dtype=dt),
                torch.tensor(y_g, dtype=dt),
                h_prot=torch.tensor([[0.0, 1.0]], dtype=dt),
                lambda_ridge=1.0,
                lambda_prot=0.0,
                normalize_by_samples=False,
            )
            assert r_g["ok"] is True and abs(r_g["protected_drift_ratio"] - ex_dr_g) < 1.0e-12
    # Scaled variant (u=2^-12, lam=u^2) & protected Gram H_p^T H_p resolve exact rational drift!
    u12 = 2.0**-12
    r_u12 = fr(
        t64(h_g0) * u12,
        t64(y_g),
        h_prot=t64([[0.0, 1.0]]),
        lambda_ridge=u12 * u12,
        lambda_prot=0.0,
        normalize_by_samples=False,
    )
    assert r_u12["ok"] is True and abs(r_u12["protected_drift_ratio"] - (1.0 / 96.0)) < 1.0e-12
    r_hp = fr(
        t64([[1.0, 0.0]]),
        t64([[2.0**39]]),
        h_prot=t64([[1.0, 1.0], [d27, d27], [1.0, -1.0]]),
        lambda_ridge=1.0,
        lambda_prot=1.0,
        normalize_by_samples=False,
    )
    assert r_hp["ok"] is True and abs(r_hp["protected_drift_ratio"] - (float(1 << 37) / math.sqrt(2.0))) < 1.0
    # Cross-Gram cancellation between gram_a and gram_p still fails closed!
    assert (
        fr(
            t64([[1.0, 1.0], [d27, d27], [1.0, 0.0]]),
            t64([[0.0], [0.0], [2.0**39]]),
            h_prot=t64([[1.0, -1.0]]),
            lambda_ridge=1.0,
            lambda_prot=1.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )

    # 2. R19-P1-02: Compensated DD contraction gives exact tile-width invariance (V=67, tile_v=1,2,16) BF16/FP32/FP64!
    vm67 = CommonVocabMappingV80(67, 67, 67, eos_token_id=0, pad_token_id=1)
    seq67 = ti([[0, 1, 1, 1, 1]])
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        w67 = torch.zeros((67, 4), dtype=dt)
        w67[1] = torch.tensor([1.0, -1.0, 1.0, 0.0], dtype=dt)
        hv67 = torch.tensor([1.0e11, 1.0e11, 1.0e-6, 0.0], dtype=dt)
        fn_h67 = lambda x, hv=hv67: hv.view(1, 1, 4).expand(int(x.shape[0]), int(x.shape[1]), 4).clone()  # noqa: E731
        fn_d67 = lambda x, fh=fn_h67, ww=w67: fh(x) @ ww.transpose(0, 1)  # noqa: E731
        ev67 = HeldOutEvaluatorV80(fn_d67, vm67)
        for tv in (1, 2, 16):
            r67 = ev67.evaluate_sequence_divergence(
                None,
                seq67,
                prompt_len=1,
                student_tiled_head={"forward_hidden": fn_h67, "lm_weight": w67, "tile_v": tv},
            )
            assert r67["distribution_valid"] and r67["exact_marginalized"]
            assert float(r67["per_seq_token_agreement"].mean().item()) == 1.0
            assert r67["mean_step_tv"] < 1.0e-12 and r67["mc_seq_tv"] < 1.0e-12
    w67_64 = torch.zeros((67, 4), dtype=torch.float64)
    w67_64[1] = t64([1.0, -1.0, 1.0, 0.0])
    h67_64 = t64([[1.0e11, 1.0e11, 1.0e-6, 0.0]])
    lz1 = tiled_logsumexp_lm_head_v80(h67_64, w67_64, tile_v=1)
    lz16 = tiled_logsumexp_lm_head_v80(h67_64, w67_64, tile_v=16)
    assert abs(float(lz1[0].item()) - float(lz16[0].item())) < 1.0e-15

    # 3. R19-P1-03: Public tiled log-Z, top-K & downstream GKD preserve small biases [0, 1e-6, 1e11] & [0, 0.1, 1e11]!
    ids01 = ti([[0, 1]])
    for b_mid, dts in ((1.0e-6, (torch.bfloat16, torch.float32, torch.float64)), (0.1, (torch.float64,))):
        for dt in dts:
            w3 = torch.eye(3, dtype=dt)
            h3 = torch.tensor([[0.0, 0.0, -1.0e11]], dtype=dt)
            b3 = torch.tensor([0.0, b_mid, 1.0e11], dtype=dt)
            z_ref = h3.to(torch.float64) @ w3.to(torch.float64).T + b3.to(torch.float64).unsqueeze(0)
            lp_ref = torch.log_softmax(z_ref, dim=-1)
            lz_ref = torch.logsumexp(z_ref, dim=-1)
            for tv in (1, 2):
                lz_t = tiled_logsumexp_lm_head_v80(h3, w3, b3, tile_v=tv)
                tk_t = tiled_topk_and_tail_logp_v80(h3, w3, ids01, lm_bias=b3, tile_v=tv)
                assert bool(tk_t["distribution_valid"].all().item())
                assert abs(float(lz_t[0].item()) - float(lz_ref[0].item())) < 1.0e-12
                assert abs(float(tk_t["logz"][0].item()) - float(lz_ref[0].item())) < 1.0e-12
                assert (tk_t["topk_logits"] - z_ref[:, :2]).abs().amax().item() < 1.0e-12
                assert (tk_t["topk_logp"] - lp_ref[:, :2]).abs().amax().item() < 1.0e-12
    # Downstream SFT / forward_kl / reverse_kl preserve exact bias precision on [0, 0.1, 1e11]!
    h_b = t64([[0.0, 0.0, -1.0e11]])
    lp_b3 = torch.log_softmax(t64([[0.0, 0.1, 0.0]]), dim=-1)
    for mode_b in ("sft", "forward_kl", "reverse_kl"):
        hd_b = torch.nn.Linear(3, 3, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_b.weight.copy_(torch.eye(3, dtype=torch.float64))
            hd_b.bias.copy_(t64([0.0, 0.1, 1.0e11]))
        if mode_b == "sft":
            r_b = gkd(h_b, hd_b, target_ids=ti([1]), lr=1.0e-12, mode="sft", tile_v=1)
            assert r_b["ok"] is True and abs(r_b["loss"] + float(lp_b3[0, 1].item())) < 1.0e-12
        else:
            r_b = gkd(
                h_b,
                hd_b,
                topk_common_ids=ti([[0, 1, 2]]),
                topk_logp_q=lp_b3,
                tail_mass=t64([0.0]),
                lr=1.0e-12,
                mode=mode_b,
                tile_v=1,
            )
            assert r_b["ok"] is True and r_b["loss"] < 1.0e-15

    # 4. R19-P1-04 & R19-P2-06: GKD rejects erased material update (H=[32768, 32768, 1, 1e11]) across BF16/FP32/FP64!
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        for lp_t in (
            [[-math.log(2.0), -math.log(2.0)]],
            [[-math.log(2.0) - 1.0e-12, -math.log(2.0) + 1.0e-12]],
        ):
            for mode_m in ("forward_kl", "reverse_kl"):
                hd_m = torch.nn.Linear(4, 2, bias=False, dtype=dt)
                with torch.no_grad():
                    hd_m.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 2.0e-12, 0.0]], dtype=dt))
                w0_m = hd_m.weight.detach().clone()
                r_m = gkd(
                    torch.tensor([[32768.0, 32768.0, 1.0, 1.0e11]], dtype=dt),
                    hd_m,
                    topk_common_ids=ti([[0, 1]]),
                    topk_logp_q=t64(lp_t),
                    tail_mass=t64([0.0]),
                    lr=0.05,
                    mode=mode_m,
                    tile_v=1,
                )
                assert r_m["ok"] is False and torch.equal(hd_m.weight, w0_m)

    # 5. R19-P2-01: Wide-model exact nonnegative equilibria accepted across BF16/FP16/FP32/FP64 & both KL modes!
    ids3 = ti([[0, 1, 2]])
    for d_w, targets in ((8192, (1.0, 2.0, 65.0)), (4096, (1.0, 2.0, 129.0)), (8192, (1.0, 2.0, 3.0))):
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            h_w = torch.ones((1, d_w), dtype=dt)
            hd_w = torch.nn.Linear(d_w, 3, bias=False, dtype=dt)
            with torch.no_grad():
                for j, tv_j in enumerate(targets):
                    hd_w.weight[j].fill_(tv_j / float(d_w))
            t_w = tiled_topk_and_tail_logp_v80(h_w, hd_w.weight, ids3, tile_v=1)
            for mode_w in ("forward_kl", "reverse_kl"):
                r_w = gkd(
                    h_w,
                    hd_w,
                    topk_common_ids=ids3,
                    topk_logp_q=t_w["topk_logp"],
                    tail_mass=t64([0.0]),
                    lr=0.05,
                    mode=mode_w,
                    tile_v=1,
                )
                assert r_w["ok"] is True and r_w["loss"] == 0.0 and r_w["weight_update_l2"] == 0.0
                assert r_w["deployed_matches_proposed"] is True

    # 6. R19-P2-02: Public O2 decoder rejects malformed wire grids & independently kills all 4 minimal guards!
    for bad_q, bad_t in (
        (ti([[-1, 256]]), ti([0])),
        (ti([[200, 200]]), ti([55])),
        (ti([[255, 0]]), ti([-1])),
        (t64([[float("nan"), 0.0]]), t64([0.0])),
        (ti([[-1, 255]]), ti([1])),
        (ti([[255, 1]]), ti([-1])),
        (t64([[1.5, 0.5]]), t64([253.0])),
        (ti([[100, 0]]), ti([0])),
        (ti([100, 155]), ti([0])),
        (ti([[100, 155]]), ti([[0]])),
        (ti([[100, 155]]), ti([0, 0])),
        (torch.empty((1, 0), dtype=torch.int64), ti([255])),
    ):
        with pytest.raises(ValueError):
            decode_o2_prob_grid_v80(bad_q, bad_t, quant_bits=8)

    # 7. R19-P2-03 (Mutation Killer): Encoder rejects per-entry > 1.0 even when row sum <= 1 + 1e-6!
    with pytest.raises(ValueError):
        encode_o2_prob_grid_v80(t64([[1.0000005, 0.0]]), quant_bits=8)

    # 8. R19-P2-04 & R19-P2-05 (Mutation Killers): Intra-tile & inter-tile OTHER DD low-word tie selection!
    vm5 = CommonVocabMappingV80(5, 5, 2, eos_token_id=0, pad_token_id=1)
    eye5 = torch.eye(5, dtype=torch.float64)
    h5 = t64([2.0, 0.0, 0.0, 0.0, -1.0e11])
    b5 = t64([0.0, 0.0, 0.0, 1.0e-6, 1.0e11])
    fn_h5 = lambda x: h5.view(1, 1, 5).expand(int(x.shape[0]), int(x.shape[1]), 5).clone()  # noqa: E731
    fn_d5 = lambda x: fn_h5(x) + b5.view(1, 1, 5)  # noqa: E731
    ev5 = HeldOutEvaluatorV80(fn_d5, vm5)
    z5_ref = t64([[2.0, 0.0, 0.0, 1.0e-6, 0.0]])
    tl5_ref = float((torch.logsumexp(z5_ref[:, 2:], dim=-1) - torch.logsumexp(z5_ref, dim=-1))[0].item())
    for tv in (2, 1):
        r5 = ev5.evaluate_sequence_divergence(
            None,
            ti([[0, 2]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": fn_h5, "lm_weight": eye5, "lm_bias": b5, "tile_v": tv},
        )
        assert (
            r5["distribution_valid"]
            and r5["exact_marginalized"]
            and r5["mean_step_tv"] < 1.0e-12
            and r5["mc_seq_tv"] < 1.0e-12
        )
        tk5 = tiled_topk_and_tail_logp_v80(h5.unsqueeze(0), eye5, ids01, lm_bias=b5, tile_v=tv)
        assert bool(tk5["distribution_valid"].all().item())
        assert abs(float(tk5["tail_logp"][0].item()) - tl5_ref) < 1.0e-12


def test_r21_close_all_12_astra_r20_findings_and_6_mutations_v80() -> None:
    """Close ALL 12 blocking Astra R20 findings (4 P1, 8 P2) & kill ALL 6 confirmed R20 survivors."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R20-P1-01: Public tiled_topk_and_tail_logp_v80 is tile-width invariant on V=67 cancellation (M=1 & M=4)!
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        w67 = torch.zeros((67, 4), dtype=dt)
        w67[1] = torch.tensor([1.0, -1.0, 1.0, 0.0], dtype=dt)
        hv1 = torch.tensor([[1.0e11, 1.0e11, 1.0e-6, 0.0]], dtype=dt)
        exp_z1 = float(torch.tensor(1.0e-6, dtype=dt).to(torch.float64).item())
        z_ref67 = torch.zeros((1, 67), dtype=torch.float64)
        z_ref67[0, 1] = exp_z1
        lp_ref67 = torch.log_softmax(z_ref67, dim=-1)
        lz_ref67 = float(torch.logsumexp(z_ref67, dim=-1)[0].item())
        for m_cnt in (1, 4):
            hm = hv1.expand(m_cnt, 4).clone()
            ids_m = ti([[0, 1]]).expand(m_cnt, 2).clone()
            for tv in (1, 2, 16):
                tk = tiled_topk_and_tail_logp_v80(hm, w67, ids_m, tile_v=tv)
                lz = tiled_logsumexp_lm_head_v80(hm, w67, tile_v=tv)
                assert bool(tk["distribution_valid"].all().item())
                assert (tk["topk_logits"][:, 1] - exp_z1).abs().amax().item() < 1.0e-12
                assert (tk["topk_logp"] - lp_ref67[:, :2]).abs().amax().item() < 1.0e-12
                assert (tk["logz"] - lz_ref67).abs().amax().item() < 1.0e-12
                assert (tk["logz"] - lz).abs().amax().item() < 1.0e-12

    # 2. R20-P1-02: TwoDiff (W - W_ref) eliminates false GKD equilibrium & spurious update (W=[[2^36,0],[1e-6,0],0])!
    ids012 = ti([[0, 1, 2]])
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        h_r2 = torch.tensor([[1.0, 1.0e11]], dtype=dt)
        w_r2 = torch.tensor([[float(1 << 36), 0.0], [1.0e-6, 0.0], [0.0, 0.0]], dtype=dt)
        b_r2 = torch.tensor([-float(1 << 36), 0.0, 0.0], dtype=dt)
        exp_mid = float(torch.tensor(1.0e-6, dtype=dt).to(torch.float64).item())
        z_ex = t64([[0.0, exp_mid, 0.0]])
        lp_ex = torch.log_softmax(z_ex, dim=-1)
        lz_ex = float(torch.logsumexp(z_ex, dim=-1)[0].item())
        tk_r2 = tiled_topk_and_tail_logp_v80(h_r2, w_r2, ids012, lm_bias=b_r2, tile_v=1)
        assert bool(tk_r2["distribution_valid"].all().item())
        assert abs(float(tk_r2["topk_logits"][0, 1].item()) - exp_mid) < 1.0e-12
        assert abs(float(tk_r2["logz"][0].item()) - lz_ex) < 1.0e-12
        for mode_r2 in ("forward_kl", "reverse_kl"):
            hd_eq = torch.nn.Linear(2, 3, bias=True, dtype=dt)
            with torch.no_grad():
                hd_eq.weight.copy_(w_r2)
                hd_eq.bias.copy_(b_r2)
            # Exact equilibrium with student's own normalized tiled logp -> ok=True, loss=0, update=0!
            r_eq = gkd(
                h_r2,
                hd_eq,
                topk_common_ids=ids012,
                topk_logp_q=tk_r2["topk_logp"],
                tail_mass=t64([0.0]),
                lr=0.05,
                mode=mode_r2,
                tile_v=1,
            )
            assert r_eq["ok"] is True and r_eq["loss"] == 0.0 and r_eq["weight_update_l2"] == 0.0
            # Dense log_softmax teacher at H[1]=1e11 never commits spurious 1360.8 update (0 change or ok=False)!
            w_snap = hd_eq.weight.detach().clone()
            r_dn11 = gkd(
                h_r2,
                hd_eq,
                topk_common_ids=ids012,
                topk_logp_q=lp_ex,
                tail_mass=t64([0.0]),
                lr=0.05,
                mode=mode_r2,
                tile_v=1,
            )
            assert r_dn11["weight_update_l2"] < 1.0e-12 and torch.equal(hd_eq.weight, w_snap)
            # Dense log_softmax teacher at H[1]=1e4 succeeds with zero spurious update!
            r_dn4 = gkd(
                torch.tensor([[1.0, 1.0e4]], dtype=dt),
                hd_eq,
                topk_common_ids=ids012,
                topk_logp_q=lp_ex,
                tail_mass=t64([0.0]),
                lr=0.05,
                mode=mode_r2,
                tile_v=1,
            )
            assert r_dn4["ok"] is True and r_dn4["weight_update_l2"] < 1.0e-12
            # Uniform teacher must NOT return a false zero update!
            lp_unif = torch.full((1, 3), -math.log(3.0), dtype=torch.float64)
            r_un = gkd(
                h_r2,
                hd_eq,
                topk_common_ids=ids012,
                topk_logp_q=lp_unif,
                tail_mass=t64([0.0]),
                lr=0.05,
                mode=mode_r2,
                tile_v=1,
            )
            assert r_un["ok"] is True and r_un["weight_update_l2"] > 100.0

    # 3. R20-P1-03: Nonnegative contraction + cancelling bias ([2^18, 2^-19] & [1e11, 1e-6]) preserves exact logits!
    vm3 = CommonVocabMappingV80(3, 3, 3, eos_token_id=0, pad_token_id=1)
    seq3 = ti([[0, 1, 1]])
    for hv_l, w1_l, b_l in (
        ([float(1 << 18), 2.0**-19], [float(1 << 18), 1.0], [0.0, -float(1 << 36), 0.0]),
        ([1.0e11, 1.0e-6], [1.0, 1.0], [0.0, -1.0e11, 0.0]),
    ):
        for dt in (torch.bfloat16, torch.float32, torch.float64):
            hv_t = torch.tensor(hv_l, dtype=dt)
            w_t = torch.zeros((3, 2), dtype=dt)
            w_t[1] = torch.tensor(w1_l, dtype=dt)
            b_t = torch.tensor(b_l, dtype=dt)
            exp_z = float(hv_t[1].to(torch.float64).item())
            z_d = t64([0.0, exp_z, 0.0])
            fn_h = lambda x, hv=hv_t: hv.view(1, 1, 2).expand(int(x.shape[0]), int(x.shape[1]), 2).clone()  # noqa: E731
            fn_d = lambda x, zd=z_d: zd.view(1, 1, 3).expand(int(x.shape[0]), int(x.shape[1]), 3).clone()  # noqa: E731
            ev3 = HeldOutEvaluatorV80(fn_d, vm3)
            lz_ex3 = float(torch.logsumexp(z_d.unsqueeze(0), dim=-1)[0].item())
            for tv in (1, 2):
                r3 = ev3.evaluate_sequence_divergence(
                    None,
                    seq3,
                    prompt_len=1,
                    student_tiled_head={"forward_hidden": fn_h, "lm_weight": w_t, "lm_bias": b_t, "tile_v": tv},
                )
                assert r3["distribution_valid"] and r3["exact_marginalized"]
                assert float(r3["per_seq_token_agreement"].mean().item()) == 1.0
                assert r3["mean_step_tv"] < 1.0e-12 and r3["mc_seq_tv"] < 1.0e-12
                lz3 = tiled_logsumexp_lm_head_v80(hv_t.unsqueeze(0), w_t, b_t, tile_v=tv)
                assert abs(float(lz3[0].item()) - lz_ex3) < 1.0e-12

    # 4. R20-P1-04: Positive-only Gram rounding erasing protected drift rejects across BF16/FP32/FP64!
    d27, q38 = 2.0**-27, float(1 << 38)
    h_p4 = [[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [d27, d27]]
    y_p4 = [[q38], [q38], [2.0 * q38], [0.0]]
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        r_p4 = fr(
            torch.tensor(h_p4, dtype=dt),
            torch.tensor(y_p4, dtype=dt),
            h_prot=torch.tensor([[0.0, 1.0]], dtype=dt),
            lambda_ridge=1.0,
            lambda_prot=0.0,
            normalize_by_samples=False,
        )
        assert r_p4["ok"] is False

    # 5. R20-P2-02 & R20-P2-04: Decoder rejects fractional tails (16-bit) & 3D q_ints!
    for bad_q, bad_t, qb in (
        (ti([[65534, 0]]), t64([1.000000000002]), 16),
        (ti([[65535, 0]]), t64([2.0e-12]), 16),
        (ti([[[100, 155]]]), ti([0]), 8),
    ):
        with pytest.raises(ValueError):
            decode_o2_prob_grid_v80(bad_q, bad_t, quant_bits=qb)

    # 6. R20-P2-03: Standalone tiled_logsumexp fails closed on -inf/nonfinite W, H & bias across all 4 dtypes!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        w_inf = torch.eye(3, dtype=dt)
        w_inf[1, 1] = -float("inf")
        h_ok = torch.ones((1, 3), dtype=dt)
        for tv in (1, 2):
            with pytest.raises(ValueError):
                tiled_logsumexp_lm_head_v80(h_ok, w_inf, tile_v=tv)
    with pytest.raises(ValueError):
        tiled_logsumexp_lm_head_v80(t64([[float("nan"), 1.0, 1.0]]), torch.eye(3, dtype=torch.float64), tile_v=1)
    with pytest.raises(ValueError):
        tiled_logsumexp_lm_head_v80(
            t64([[1.0, 1.0, 1.0]]), torch.eye(3, dtype=torch.float64), t64([0.0, float("-inf"), 0.0]), tile_v=1
        )

    # 7. R20-P2-05..07 (Mutation Killers): Second-pass bias lo, TwoProd residual, acc low word & small-scale cancel!
    lz_p5 = tiled_logsumexp_lm_head_v80(
        t64([[0.0, 0.0, -1.0e11]]), torch.eye(3, dtype=torch.float64), t64([0.0, -1.0e-6, 1.0e11]), tile_v=1
    )
    assert abs(float(lz_p5[0].item()) - 1.0986119553348874) < 1.0e-12
    h_p6 = t64([[float(1 << 18) + 2.0**-10, float(1 << 36), 0.01]])
    w_p6 = t64([[0.0, 0.0, 0.0], [float(1 << 18) - 2.0**-10, -1.0, 1.0]])
    tk_p6 = tiled_topk_and_tail_logp_v80(h_p6, w_p6, ti([[0, 1]]), tile_v=1)
    assert abs(float(tk_p6["topk_logits"][0, 1].item()) - 0.009999046325683594) < 1.0e-12
    h_p7, w_p7 = t64([[1.0e11, 1.0e-6, 1.0e11]]), t64([[0.0, 0.0, 0.0], [1.0, 1.0, -1.0]])
    tk_p7 = tiled_topk_and_tail_logp_v80(h_p7, w_p7, ti([[0, 1]]), tile_v=1)
    assert abs(float(tk_p7["topk_logits"][0, 1].item()) - 1.0e-6) < 1.0e-12
    # Small-scale d=64 cancellation (hw_abs=2000 <= 4503, cancel > 1e-12) kills removing cancel term from need_dd!
    h_sc = torch.zeros((1, 64), dtype=torch.float64)
    h_sc[0, 0], h_sc[0, 1], h_sc[0, 2] = 1000.0, 2.0**-45, 1000.0
    w_sc = torch.zeros((2, 64), dtype=torch.float64)
    w_sc[1, 0], w_sc[1, 1], w_sc[1, 2] = 1.0, 1.0, -1.0
    tk_sc = tiled_topk_and_tail_logp_v80(h_sc, w_sc, ti([[0, 1]]), tile_v=1)
    assert abs(float(tk_sc["topk_logits"][0, 1].item()) - 2.0**-45) < 1.0e-20

    # 8. R20-P2-08 (Mutation Killer): Reverse-KL exact proposed_update_l2 on 3-tok [0, 1e-6, 1e11] bias witness!
    lp_t001 = torch.log_softmax(t64([[0.0, 0.0, 1.0]]), dim=-1)
    hd_r8 = torch.nn.Linear(3, 3, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_r8.weight.copy_(torch.eye(3, dtype=torch.float64))
        hd_r8.bias.copy_(t64([0.0, 1.0e-6, 1.0e11]))
    r_r8 = gkd(
        t64([[0.0, 0.0, -1.0e11]]),
        hd_r8,
        topk_common_ids=ids012,
        topk_logp_q=lp_t001,
        tail_mass=t64([0.0]),
        lr=1.0e-12,
        mode="reverse_kl",
        tile_v=1,
    )
    assert r_r8["ok"] is True and abs(r_r8["proposed_update_l2"] - 0.027216561769795516) < 1.0e-9


def test_r22_close_all_16_astra_r21_findings_and_10_mutations_v80() -> None:
    """Close ALL 16 blocking Astra R21 findings (5 P1, 11 P2) & kill ALL 10 R21 + R22 mutation survivors."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R21-P1-01: Per-entry DD gives exact tile-width invariance on positive contraction + bias cancellation!
    d256 = 256
    z17_ref = torch.zeros((1, 17), dtype=torch.float64)
    z17_ref[0, 1], z17_ref[0, 3] = 255.0 * (2.0**-42), 192.0 * (2.0**-42)
    lz17_ref = float(torch.logsumexp(z17_ref, dim=-1)[0].item())
    vm17 = CommonVocabMappingV80(17, 17, 17, eos_token_id=0, pad_token_id=1)
    seq17 = ti([[0, 1]])
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        h1 = torch.full((1, d256), 2.0**-20, dtype=dt)
        h1[0, 0] = 4096.0
        w1 = torch.zeros((17, d256), dtype=dt)
        w1[1, 0], w1[1, 1:], w1[2, 0], w1[3, 1] = 1.0, 2.0**-22, 2.0, 192.0 * (2.0**-22)
        b1 = torch.zeros((17,), dtype=dt)
        b1[1], b1[2] = -4096.0, -8192.0
        fn_h1 = lambda x, hv=h1: hv.unsqueeze(0).expand(int(x.shape[0]), int(x.shape[1]), d256).clone()  # noqa: E731
        fn_t1 = lambda x: z17_ref.unsqueeze(0).expand(int(x.shape[0]), int(x.shape[1]), 17).clone()  # noqa: E731
        ev17 = HeldOutEvaluatorV80(fn_t1, vm17)
        for tv in (1, 2, 3, 7, 16):
            tk1 = tiled_topk_and_tail_logp_v80(h1, w1, ti([[1, 3]]), lm_bias=b1, tile_v=tv)
            assert bool(tk1["distribution_valid"].all().item())
            assert (tk1["topk_logits"][0] * float(1 << 42) - t64([255.0, 192.0])).abs().amax().item() < 1.0e-6
            assert abs(float(tk1["logz"][0].item()) - lz17_ref) < 1.0e-12
            r17 = ev17.evaluate_sequence_divergence(
                None,
                seq17,
                prompt_len=1,
                student_tiled_head={"forward_hidden": fn_h1, "lm_weight": w1, "lm_bias": b1, "tile_v": tv},
            )
            assert r17["distribution_valid"] and r17["exact_marginalized"]
            assert float(r17["per_seq_token_agreement"].mean().item()) == 1.0 and r17["mc_seq_tv"] < 1.0e-12
    # Small-scale positive contraction + bias cancellation (dot_err < 1e-12) kills removing b_hi trigger in _dd_dot!
    tk_sb = tiled_topk_and_tail_logp_v80(
        t64([[1.0, 1.0]]), t64([[0.0, 0.0], [1.0, 2.0**-53]]), ti([[0, 1]]), lm_bias=t64([0.0, -1.0]), tile_v=1
    )
    assert abs(float(tk_sb["topk_logits"][0, 1].item()) - (2.0**-53)) < 1.0e-24

    # 2. R21-P1-02: Coarsened reverse/forward-KL equilibrium rejects amplified tail round-trip (zero weight change)!
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        h_e2 = torch.tensor([[1.0e10]], dtype=dt)
        for tv in (1, 2):
            for mode_e2 in ("reverse_kl", "forward_kl"):
                hd_e2 = torch.nn.Linear(1, 3, bias=True, dtype=dt)
                with torch.no_grad():
                    hd_e2.weight.zero_()
                    hd_e2.bias.copy_(torch.tensor([0.25, 0.0, -0.25], dtype=dt))
                u_e2 = tiled_topk_and_tail_logp_v80(h_e2, hd_e2.weight, ti([[0]]), lm_bias=hd_e2.bias, tile_v=tv)
                r_e2 = gkd(
                    h_e2,
                    hd_e2,
                    topk_common_ids=ti([[0]]),
                    topk_logp_q=u_e2["topk_logp"],
                    tail_mass=u_e2["tail_logp"].exp(),
                    lr=0.05,
                    mode=mode_e2,
                    tile_v=tv,
                )
                assert r_e2["ok"] is False and r_e2["weight_update_l2"] == 0.0
                assert float(hd_e2.weight.abs().amax().item()) == 0.0

    # 3. R21-P1-03 & R21-P2-01: Shared finite-input & 1D [V] bias-shape validation across standalone, top-K & Fisher!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        h_nf = torch.tensor([[1.0, 1.0]], dtype=dt)
        w_nf = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=dt)
        b_nf = torch.tensor([0.0, 0.0, -float("inf")], dtype=dt)
        for tv in (1, 2, 3):
            with pytest.raises(ValueError):
                tiled_logsumexp_shifted_lm_head_v80(h_nf, w_nf, b_nf, tile_v=tv)
            with pytest.raises(ValueError):
                tiled_topk_and_tail_logp_v80(h_nf, w_nf, ti([[0, 1]]), lm_bias=b_nf, tile_v=tv)
            with pytest.raises(ValueError):
                compute_behavioral_fisher_pullback_v80(h_nf, w_nf, ti([[0, 1]]), student_lm_bias=b_nf, tile_v=tv)
    for bad_b in (t64([[0.0], [1.0], [2.0]]), t64([0.0, 1.0, 2.0, 3.0])):
        z32 = torch.zeros((3, 2), dtype=torch.float64)
        with pytest.raises(ValueError):
            tiled_logsumexp_shifted_lm_head_v80(t64([[1.0, 1.0]]), z32, bad_b, tile_v=1)
        with pytest.raises(ValueError):
            tiled_topk_and_tail_logp_v80(t64([[1.0, 1.0]]), z32, ti([[0, 1]]), lm_bias=bad_b, tile_v=1)
        with pytest.raises(ValueError):
            compute_behavioral_fisher_pullback_v80(
                t64([[1.0, 1.0]]), z32, ti([[0, 1]]), student_lm_bias=bad_b, tile_v=1
            )

    # 4. R21-P1-04 (A, B, C) + exact ridge guard mutation killers!
    q38, d27, d55 = float(1 << 38), 2.0**-27, 2.0**-55
    eye2 = t64([[1.0, 0.0], [0.0, 1.0]])
    r_4a = fr(
        eye2,
        t64([[3.0 * q38], [q38 + 1.0]]),
        h_prot=t64([[1.0, 1.0]]),
        lambda_ridge=1.0,
        lambda_prot=1.0,
        normalize_by_samples=False,
    )
    assert r_4a["ok"] is True and abs(float(r_4a["delta_w"][1, 0].item()) - 0.375) < 1.0e-12
    r_4b = fr(
        eye2,
        t64([[2.0 * q38], [2.0 * q38 + 1.0]]),
        h_prot=t64([[1.0, -1.0]]),
        lambda_ridge=1.0,
        lambda_prot=1.0,
        normalize_by_samples=False,
    )
    assert r_4b["ok"] is True and abs(r_4b["protected_drift_ratio"] - (0.25 / math.sqrt(2.0))) < 1.0e-12
    q51 = float(1 << 51)
    assert (
        fr(
            eye2,
            t64([[2.0 * q51], [2.0 * q51 + 1.0]]),
            h_prot=t64([[1.0, -1.0]]),
            lambda_ridge=1.0,
            lambda_prot=1.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for rep in (1, 128, 500, 512):
            hc = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=dt).repeat(rep, 1)
            yc = torch.tensor([[8.0], [8.0], [16.0], [0.0]], dtype=dt).repeat(rep, 1)
            rc = fr(
                hc,
                yc,
                h_prot=torch.tensor([[0.0, 1.0]], dtype=dt),
                lambda_ridge=0.25,
                lambda_prot=0.0,
                normalize_by_samples=True,
            )
            assert rc["ok"] is True and abs(float(rc["delta_w"][0, 0].item()) - 8.0) < 1.0e-12
            assert abs(float(rc["delta_w"][1, 0].item())) < 1.0e-12 and rc["protected_drift_ratio"] == 0.0
    # Replicated h_prot (gp_dd), lam_p=2 exact, non-pow2 Gram/RHS div, g_sum_l, g_reg_l & >106-bit DD Gram!
    r_cp = fr(
        t64([[1.0, 0.0], [0.0, 1.0]]),
        t64([[24.0], [4.0]]),
        h_prot=t64([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]).repeat(1024, 1),
        lambda_ridge=0.25,
        lambda_prot=1.0,
        normalize_by_samples=True,
    )
    assert r_cp["ok"] is True and abs(float(r_cp["delta_w"][0, 0].item()) - 8.0) < 1.0e-12
    assert abs(float(r_cp["delta_w"][1, 0].item())) < 1.0e-12
    r_lp2 = fr(
        eye2,
        t64([[2.0 * q38], [q38 + 3.0]]),
        h_prot=t64([[1.0, 1.0]]),
        lambda_ridge=1.0,
        lambda_prot=2.0,
        normalize_by_samples=False,
    )
    assert r_lp2["ok"] is True and abs(float(r_lp2["delta_w"][1, 0].item()) - 1.0) < 1.0e-12
    assert (
        fr(
            t64([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
            t64([[7.0 * q38], [3.0 * q38 + 3.0], [0.0]]),
            h_prot=t64([[1.0, 1.0]]),
            lambda_ridge=1.0,
            lambda_prot=1.0,
            normalize_by_samples=True,
        )["ok"]
        is False
    )
    q40 = float(1 << 40)
    assert (
        fr(
            t64([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3),
            t64([[6.0 * q40], [0.0], [0.0], [6.0 * q40 + 2.0], [0.0], [0.0]]),
            h_prot=t64([[1.0, -1.0]]),
            lambda_ridge=0.5,
            lambda_prot=0.0,
            normalize_by_samples=True,
        )["ok"]
        is False
    )
    assert (
        fr(
            t64([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0]]),
            t64([[q38], [q38], [2.0 * q38]]),
            h_prot=t64([[d27, d27]]),
            lambda_ridge=1.0,
            lambda_prot=1.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )
    assert (
        fr(
            t64([[1.0, 1.0], [1.0, 0.0]]),
            t64([[q38], [q38]]),
            lambda_ridge=2.0**-54,
            lambda_prot=0.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )
    assert (
        fr(
            t64([[1.0, 1.0], [d55, d55], [1.0, -1.0], [1.0, 0.0]]),
            t64([[0.0], [0.0], [0.0], [2.0**95]]),
            h_prot=t64([[0.0, 1.0]]),
            lambda_ridge=1.0,
            lambda_prot=0.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )

    # 5. R21-P1-05: Ordinary full-vocab equilibria accepted after DD (d=512 ±1/16 across 4 dtypes + random d=512..4096)!
    ids012 = ti([[0, 1, 2]])
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        h512 = torch.ones((1, 512), dtype=dt)
        hd512 = torch.nn.Linear(512, 3, bias=True, dtype=dt)
        with torch.no_grad():
            hd512.weight.zero_()
            hd512.weight[1, ::2] = 1.0 / 16.0
            hd512.weight[1, 1::2] = -1.0 / 16.0
            hd512.weight[2].copy_(-hd512.weight[1])
            hd512.bias.copy_(torch.tensor([0.0, 1.0, -1.0], dtype=dt))
        u512 = tiled_topk_and_tail_logp_v80(h512, hd512.weight, ids012, lm_bias=hd512.bias, tile_v=1)
        for m5 in ("forward_kl", "reverse_kl"):
            r5 = gkd(
                h512,
                hd512,
                topk_common_ids=ids012,
                topk_logp_q=u512["topk_logp"],
                tail_mass=t64([0.0]),
                lr=0.05,
                mode=m5,
                tile_v=1,
            )
            assert r5["ok"] is True and r5["loss"] == 0.0 and r5["weight_update_l2"] == 0.0
    ids4 = ti([[0, 1, 2, 3]])
    for dr in (512, 1024, 2048, 4096):
        gen = torch.Generator().manual_seed(dr)
        hr = torch.randn((1, dr), generator=gen, dtype=torch.float32)
        hdr = torch.nn.Linear(dr, 4, bias=True, dtype=torch.float32)
        with torch.no_grad():
            hdr.weight.copy_(torch.randn((4, dr), generator=gen, dtype=torch.float32) * 0.02)
            hdr.bias.copy_(torch.randn((4,), generator=gen, dtype=torch.float32))
        ur = tiled_topk_and_tail_logp_v80(hr, hdr.weight, ids4, lm_bias=hdr.bias, tile_v=2)
        for mr in ("forward_kl", "reverse_kl"):
            rr = gkd(
                hr,
                hdr,
                topk_common_ids=ids4,
                topk_logp_q=ur["topk_logp"],
                tail_mass=t64([0.0]),
                lr=0.05,
                mode=mr,
                tile_v=2,
            )
            assert rr["ok"] is True and rr["loss"] == 0.0 and rr["weight_update_l2"] == 0.0

    # 6. ALL 10 R21 Mutation-Killer Witnesses (P2-02 through P2-11)!
    # P2-02: Strided d=2048 every-8-cols cancellation recovers exact 254 * 2^-44!
    h_p2, w_p2 = torch.zeros((1, 2048), dtype=torch.float64), torch.zeros((2, 2048), dtype=torch.float64)
    cols = list(range(0, 2048, 8))
    h_p2[0, cols[0]], w_p2[1, cols[0]] = 1024.0, 1.0
    h_p2[0, cols[-1]], w_p2[1, cols[-1]] = 1024.0, -1.0
    for c_i in cols[1:-1]:
        h_p2[0, c_i], w_p2[1, c_i] = 2.0**-20, 2.0**-24
    tk_p2 = tiled_topk_and_tail_logp_v80(h_p2, w_p2, ti([[0, 1]]), tile_v=1)
    assert abs(float(tk_p2["topk_logits"][0, 1].item()) - 254.0 * (2.0**-44)) < 1.0e-18
    # P2-03 & P2-04: Reference low word z_ref_l preserved in BOTH logz and topk_logits!
    tk_p34 = tiled_topk_and_tail_logp_v80(
        t64([[float(1 << 36), 1.0e-6]]),
        t64([[1.0, 1.0], [0.0, 0.0]]),
        ti([[0, 1]]),
        lm_bias=t64([-float(1 << 36), 0.0]),
        tile_v=1,
    )
    assert abs(float(tk_p34["logz"][0].item()) - 0.6931476805600704) < 1.0e-12
    assert abs(float(tk_p34["topk_logits"][0, 0].item()) - 1.0e-6) < 1.0e-12
    assert abs(float(tk_p34["topk_logits"][0, 1].item())) < 1.0e-12
    # P2-05: Second top-K pass TwoDiff preserves exact logz & normalized mass!
    tk_p5 = tiled_topk_and_tail_logp_v80(
        t64([[1.0]]),
        t64([[float(1 << 36)], [-1.0e-6], [0.0]]),
        ids012,
        lm_bias=t64([-float(1 << 36), 0.0, 0.0]),
        tile_v=1,
    )
    assert abs(float(tk_p5["logz"][0].item()) - 1.0986119553348874) < 1.0e-12
    assert abs(float(tk_p5["topk_logp"].exp().sum().item()) - 1.0) < 1.0e-12
    # P2-06 & P2-07: Single-product exact_1 guards (wd_lo != 0 & h_np2_f) killed with tail_mass=0!
    for h_m, w_m in (
        ([[1.5, 1.0e11]], [[2.0**-54, 0.0], [-1.0, 0.0]]),
        ([[3.0, 1.0e11]], [[0.0, 0.0], [1.0 / 3.0, 0.0]]),
    ):
        ht_m, wt_m = t64(h_m), t64(w_m)
        tk_m = tiled_topk_and_tail_logp_v80(ht_m, wt_m, ti([[0, 1]]), tile_v=1)
        assert float(tk_m["max_exact_logit_err"].item()) > 1.0e-16
        hd_m = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            hd_m.weight.copy_(wt_m)
        assert (
            gkd(
                ht_m,
                hd_m,
                topk_common_ids=ti([[0, 1]]),
                topk_logp_q=tk_m["topk_logp"],
                tail_mass=t64([0.0]),
                lr=0.05,
                mode="reverse_kl",
                tile_v=1,
            )["ok"]
            is False
        )
    # P2-08 & P2-09: DD bias error term (present AND 3*eps^2 not eps) killed with tail_mass=0!
    h_p8, w_p8, b_p8 = (
        t64([[1.0, 1.0e20]]),
        t64([[0.0, 0.0], [1.0, 0.0], [-1.0e11 - 0.25, 0.0]]),
        t64([0.25, -1.0, 1.0e11]),
    )
    tk_p8 = tiled_topk_and_tail_logp_v80(h_p8, w_p8, ids012, lm_bias=b_p8, tile_v=1)
    assert float(tk_p8["max_exact_logit_err"].item()) > 1.0e-22
    hd_p8 = torch.nn.Linear(2, 3, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_p8.weight.copy_(w_p8)
        hd_p8.bias.copy_(b_p8)
    assert (
        gkd(
            h_p8,
            hd_p8,
            topk_common_ids=ids012,
            topk_logp_q=tk_p8["topk_logp"],
            tail_mass=t64([0.0]),
            lr=0.05,
            mode="reverse_kl",
            tile_v=1,
        )["ok"]
        is False
    )
    h_p9, w_p9, b_p9 = t64([[1.0, 1.0e6]]), t64([[0.0, 0.0], [1.0, 0.0]]), t64([0.0, -0.5])
    tk_p9 = tiled_topk_and_tail_logp_v80(h_p9, w_p9, ti([[0, 1]]), lm_bias=b_p9, tile_v=1)
    hd_p9 = torch.nn.Linear(2, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_p9.weight.copy_(w_p9)
        hd_p9.bias.copy_(b_p9)
    r_p9 = gkd(
        h_p9,
        hd_p9,
        topk_common_ids=ti([[0, 1]]),
        topk_logp_q=tk_p9["topk_logp"],
        tail_mass=t64([0.0]),
        lr=0.05,
        mode="reverse_kl",
        tile_v=1,
    )
    assert r_p9["ok"] is True and r_p9["loss"] == 0.0 and r_p9["weight_update_l2"] == 0.0
    # P2-10 & P2-11: Protected positive-only Gram & lam_p=1/9 cross-Gram rounding!
    assert (
        fr(
            eye2,
            t64([[3.0 * q38], [q38]]),
            h_prot=t64([[1.0, 1.0], [d27, d27]]),
            lambda_ridge=1.0,
            lambda_prot=1.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )
    assert (
        fr(
            t64([[1.0, 1.0], [1.0, 0.0]]),
            t64([[0.0], [2.0 * q38]]),
            h_prot=t64([[3.0, -3.0]]),
            lambda_ridge=1.0,
            lambda_prot=1.0 / 9.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )


def test_r23_close_all_10_astra_r22_findings_and_7_mutations_v80() -> None:
    """Close ALL 10 blocking Astra R22 findings (2 P1, 8 P2) & kill ALL 7 R22 + new R23 mutation survivors."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R22-P1-01: Compensated DD RHS recovers exact 1.5384615384598164 drift & never certifies 0.0 across BF16/32/64!
    q38, u18, s17 = float(1 << 38), 2.0**-18, 2.0**-17
    ex_dr1 = 1.5384615384598164
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        h_r1 = torch.tensor([[1.0, u18], [1.0, 0.0], [u18, 0.0]] + [[0.0, u18]] * 5, dtype=dt)
        y_r1 = torch.tensor([[q38], [q38], [2.0 * u18 * q38]] + [[s17]] * 5, dtype=dt)
        p_r1 = torch.tensor([[0.0, 1.0]], dtype=dt)
        for norm_f, lam_v in ((False, u18 * u18), (True, (u18 * u18) / 8.0)):
            r1 = fr(h_r1, y_r1, h_prot=p_r1, lambda_prot=0.0, lambda_ridge=lam_v, normalize_by_samples=norm_f)
            assert r1["ok"] is False
            assert abs(float(r1["delta_w"][1, 0].item()) - ex_dr1) < 1.0e-12
            assert abs(r1["protected_drift_ratio"] - ex_dr1) < 1.0e-12
    # Exclusively kill rhs_pe (rh_h - rhs_p == 0, rhs_pe != 0) & rh_dd_err (>106-bit same-sign RHS loss)!
    q40 = float(1 << 40)
    assert (
        fr(
            t64([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3),
            t64([[2.0 * q40], [0.0], [0.0], [2.0 * q40], [0.0], [0.0]]),
            h_prot=t64([[1.0, -1.0]]),
            lambda_ridge=0.5,
            lambda_prot=0.0,
            normalize_by_samples=True,
        )["ok"]
        is False
    )
    assert (
        fr(
            t64([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
            t64([[2.0**120], [2.0**120], [2.0**120], [2.0**120]]),
            h_prot=t64([[1.0, -1.0]]),
            lambda_prot=0.0,
            lambda_ridge=(2.0**40) - 2.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )

    # 2. R22-P1-02: Unconditional multi-term DD eliminates tile_v=16 & bias-shift flips across ALL 4 dtypes!
    z17_r2 = torch.zeros((1, 17), dtype=torch.float64)
    z17_r2[0, 1], z17_r2[0, 2] = 3.0 * (2.0**-47), 2.0**-47
    vm17 = CommonVocabMappingV80(17, 17, 17, eos_token_id=0, pad_token_id=1)
    seq17 = ti([[0, 1]] * 4)
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        h2 = torch.tensor([[256.0, 2.0**-23, 256.0, 1.0]] * 4, dtype=dt)
        w2 = torch.zeros((17, 4), dtype=dt)
        w2[1] = torch.tensor([1.0, 3.0 * (2.0**-24), -1.0, 0.0], dtype=dt)
        w2[2, 1], w2[16, 0] = 2.0**-24, -2.0
        b2 = torch.zeros((17,), dtype=dt)
        b2[16] = 512.0
        ids2 = ti([[1, 2]] * 4)
        fn_h2 = lambda x, hv=h2: hv.unsqueeze(1).expand(int(x.shape[0]), int(x.shape[1]), 4).clone()  # noqa: E731
        fn_t2 = lambda x: z17_r2.unsqueeze(0).expand(int(x.shape[0]), int(x.shape[1]), 17).clone()  # noqa: E731
        ev2 = HeldOutEvaluatorV80(fn_t2, vm17)
        for b_use in (None, b2):
            for tv in (1, 2, 3, 7, 16):
                tk2 = tiled_topk_and_tail_logp_v80(h2, w2, ids2, lm_bias=b_use, tile_v=tv)
                assert bool(tk2["distribution_valid"].all().item())
                assert (tk2["topk_logits"] * float(1 << 47) - t64([[3.0, 1.0]])).abs().amax().item() < 1.0e-6
                if b_use is not None:
                    r2 = ev2.evaluate_sequence_divergence(
                        None,
                        seq17,
                        prompt_len=1,
                        student_tiled_head={"forward_hidden": fn_h2, "lm_weight": w2, "lm_bias": b2, "tile_v": tv},
                    )
                    assert r2["distribution_valid"] and r2["exact_marginalized"]
                    assert float(r2["per_seq_token_agreement"].mean().item()) == 1.0 and r2["mc_seq_tv"] < 1.0e-12
    # Bias-shift invariance at 192 contraction magnitude across shifts 120, 128, 136!
    for b_sh in (120.0, 128.0, 136.0):
        tk_sh = tiled_topk_and_tail_logp_v80(
            t64([[192.0, 2.0**-23, 2.0**-23]]),
            t64([[0.0, 0.0, 0.0], [1.0, 2.0**-24, 2.0**-24], [0.0, 0.0, 0.0]]),
            ti([[0, 1]]),
            lm_bias=t64([0.0, -192.0, b_sh]),
            tile_v=1,
        )
        assert abs(float(tk_sh["topk_logits"][0, 1].item()) * float(1 << 47) - 2.0) < 1.0e-6

    # 3. R22-P2-01: Empty tensor dimensions (M=0, V=0, d=0, K=0) raise ValueError before reductions/indexing!
    with pytest.raises(ValueError):
        tiled_logsumexp_shifted_lm_head_v80(
            torch.zeros((1, 2), dtype=torch.float64), torch.zeros((0, 2), dtype=torch.float64)
        )
    with pytest.raises(ValueError):
        tiled_logsumexp_shifted_lm_head_v80(
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros((0, 2), dtype=torch.float64),
            torch.zeros((0,), dtype=torch.float64),
        )
    with pytest.raises(ValueError):
        tiled_logsumexp_shifted_lm_head_v80(
            torch.zeros((0, 2), dtype=torch.float64), torch.zeros((3, 2), dtype=torch.float64)
        )
    with pytest.raises(ValueError):
        tiled_logsumexp_shifted_lm_head_v80(
            torch.zeros((1, 0), dtype=torch.float64), torch.zeros((3, 0), dtype=torch.float64)
        )
    with pytest.raises(ValueError):
        tiled_topk_and_tail_logp_v80(
            torch.zeros((1, 0), dtype=torch.float64), torch.zeros((3, 0), dtype=torch.float64), ti([[0]])
        )
    with pytest.raises(ValueError):
        compute_behavioral_fisher_pullback_v80(
            torch.zeros((1, 0), dtype=torch.float64), torch.zeros((3, 0), dtype=torch.float64), ti([[0]])
        )
    hd_e3 = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
    with pytest.raises(ValueError):
        gkd(
            torch.zeros((1, 2), dtype=torch.float64),
            hd_e3,
            topk_common_ids=torch.zeros((1, 0), dtype=torch.int64),
            topk_logp_q=torch.zeros((1, 0), dtype=torch.float64),
            tail_mass=t64([1.0]),
            mode="forward_kl",
            tile_v=1,
        )
    hd_d0 = torch.nn.Linear(1, 3, bias=False, dtype=torch.float64)
    hd_d0.weight = torch.nn.Parameter(torch.empty((3, 0), dtype=torch.float64))
    with pytest.raises(ValueError):
        gkd(torch.zeros((1, 0), dtype=torch.float64), hd_d0, target_ids=ti([0]), mode="sft")
    hd_v0 = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    hd_v0.weight = torch.nn.Parameter(torch.empty((0, 2), dtype=torch.float64))
    with pytest.raises(ValueError):
        gkd(torch.zeros((1, 2), dtype=torch.float64), hd_v0, target_ids=ti([0]), mode="sft")

    # 4. ALL 7 R22 Mutation-Killer Witnesses (P2-02 through P2-08)!
    # P2-02 & P2-03: Rank-3 hidden & weight checks in _validate_lm_head_inputs_v80!
    with pytest.raises(ValueError):
        tiled_logsumexp_shifted_lm_head_v80(
            torch.zeros((1, 2, 2), dtype=torch.float64), torch.zeros((2, 2), dtype=torch.float64)
        )
    with pytest.raises(ValueError):
        tiled_logsumexp_shifted_lm_head_v80(t64([[1.0]]), torch.ones((2, 1, 1), dtype=torch.float64))
    # P2-04: Odd DD tree unpaired low word sl[:, -1:]!
    tk_odd = tiled_topk_and_tail_logp_v80(
        t64([[float(1 << 36), 0.01, float(1 << 18) + 2.0**-10]]),
        t64([[0.0, 0.0, 0.0], [-1.0, 1.0, float(1 << 18) - 2.0**-10]]),
        ti([[0, 1]]),
        tile_v=1,
    )
    assert abs(float(tk_odd["topk_logits"][0, 1].item()) - 0.009999046325683594) < 1.0e-12
    # P2-05: SFT tiny-logit threshold 1e-9 (not 1e-12)!
    hd_s5 = torch.nn.Linear(2, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_s5.weight.copy_(t64([[0.0, 0.0], [32.0 / 3.0, 0.0]]))
        hd_s5.bias.copy_(t64([0.0, -32.0 + 1.0e-10]))
    w0_s5 = hd_s5.weight.detach().clone()
    r_s5 = gkd(t64([[3.0, 0.0], [3.0, 1.0e-8]]), hd_s5, target_ids=ti([0, 1]), lr=0.05, mode="sft", tile_v=1)
    assert r_s5["ok"] is False and torch.equal(hd_s5.weight, w0_s5)
    # P2-06 & P2-07: Exact TwoProd division remainders ga_pe & gp_pe!
    q37 = float(1 << 37)
    b_div = t64([[1.0, 0.0], [1.0, 1.5], [0.0, 1.0]])
    assert (
        fr(
            b_div,
            t64([[2.0 * q37], [q37], [0.0]]),
            h_prot=None,
            lambda_prot=1.0,
            lambda_ridge=1.0 - (2.0 / 3.0),
            normalize_by_samples=True,
        )["ok"]
        is False
    )
    assert (
        fr(
            t64([[0.5, 0.0], [0.0, 1.0]]),
            t64([[4.0 * q37], [q37]]),
            h_prot=b_div,
            lambda_prot=1.0,
            lambda_ridge=1.0 - (0.125 + 2.0 / 3.0),
            normalize_by_samples=True,
        )["ok"]
        is False
    )
    # P2-08: Final DD residual uncertainty guard gb_err!
    lam28 = 2.0**-28
    assert (
        fr(
            t64([[1.0, 1.0]]),
            t64([[(2.0 + lam28) * q37]]),
            h_prot=t64([[1.0, -1.0]]),
            lambda_prot=0.0,
            lambda_ridge=lam28,
            normalize_by_samples=False,
        )["ok"]
        is False
    )
