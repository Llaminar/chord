# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""0/0/0 sm_89/sm_80 spill, Philox KAT, statistical TV/stateExact, 4-dtype FakeCUDA, & TRITON_INTERPRET parity tests."""

from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

import chord_v80.dense_bridge_decode.triton_sampling_ops as ts_ops
import chord_v80.dense_bridge_decode.triton_sampling_src as ts_src
from chord_v80.dense_bridge_decode import (
    TRITON_DECODE_KERNEL_SRC,
    SamplingConfigV80,
    can_use_triton_sampling_v80,
    philox4x32_10_u32_v80,
    philox_uniform_v80,
    sample_from_hidden_v80,
    spec_verify_analytical_emitted_law_v80,
    triton_sample_next_token_v80,
    triton_spec_verify_sample_v80,
)
from chord_v80.dense_bridge_decode.triton_sampling_src import _load_triton_sampling_module_v80


def _assert_zero_spills(ptxas_path: str, ptx_text: str, arch: str, label: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as tf:
        tf.write(ptx_text)
        p_path = tf.name
    try:
        res = subprocess.run(
            [ptxas_path, "-v", f"--gpu-name={arch}", p_path, "-o", "/dev/null"],
            capture_output=True, text=True, check=False,
        )
        out = res.stderr + "\n" + res.stdout
        assert res.returncode == 0, f"{label} ({arch}) ptxas failed: {out}"
        assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in out, (
            f"{label} ({arch}) spilled/stacked: {out}"
        )
    finally:
        os.unlink(p_path)


def test_sm89_and_sm80_zero_spills_sampling_and_spec_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline sm_89 & sm_80 ptxas -v 0/0/0 spill & 0 .f64 audit across ALL 11 pure-FP32 sampling/verify kernels."""
    import re

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_INTERPRET", "0")
    assert hashlib.sha256(TRITON_DECODE_KERNEL_SRC.encode("utf-8")).hexdigest() == (
        "d0879a5fcbb334120a3b9307c5e37ff3f1328c30a1ec98c67cc51dbcd409a222"
    )
    ptxas = next(pathlib.Path(triton.__file__).parent.rglob("ptxas"), None)
    assert ptxas is not None
    mod = _load_triton_sampling_module_v80()
    assert mod is not None and _load_triton_sampling_module_v80() is mod

    for cc_n, arch in ((89, "sm_89"), (80, "sm_80")):
        tgt = GPUTarget("cuda", cc_n, 32)
        for dt in ("*bf16", "*fp16", "*fp32"):
            is_bf = dt == "*bf16"
            specs: list[tuple[str, Any, dict[str, str], dict[str, Any], int]] = [
                ("stats_split", mod._triton_sample_stats_split_kernel, {
                    "LOGITS_ptr": dt, "S_MAX_ptr": "*fp32", "S_ARG_ptr": "*i64", "S_NFIN_ptr": "*i64",
                    "S_HFIN_ptr": "*i8", "S_HBAD_ptr": "*i8", "S_MINO_ptr": "*i64", "S_MAXO_ptr": "*i64", "V": "i32",
                }, {"N_SPLITS": 64, "BLOCK_V": 256}, 4),
                ("stats_red", mod._triton_sample_stats_reduce_kernel, {
                    "S_MAX_ptr": "*fp32", "S_ARG_ptr": "*i64", "S_NFIN_ptr": "*i64", "S_HFIN_ptr": "*i8",
                    "S_HBAD_ptr": "*i8", "S_MINO_ptr": "*i64", "S_MAXO_ptr": "*i64", "R_MAX_ptr": "*fp32",
                    "R_ARG_ptr": "*i64", "R_NFIN_ptr": "*i64", "R_HFIN_ptr": "*i8", "R_HBAD_ptr": "*i8",
                    "R_MINO_ptr": "*i64", "R_MAXO_ptr": "*i64", "OUT_TOK_ptr": "*i64",
                    "HAS_NONFIN_ptr": "*i8", "V": "i32",
                }, {"N_SPLITS": 64, "WRITE_GREEDY": True}, 1),
                ("gumbel_split", mod._triton_sample_gumbel_split_kernel, {
                    "LOGITS_ptr": dt, "STEP_IDX_ptr": "*i64", "R_MAX_ptr": "*fp32", "R_HFIN_ptr": "*i8",
                    "S_BEST_ptr": "*fp32", "S_ARG_ptr": "*i64", "S_HFIN_ptr": "*i8",
                    "seed_lo": "i32", "seed_hi": "i32", "temp_f32": "fp32", "V": "i32",
                }, {"N_SPLITS": 64, "BLOCK_V": 256}, 4),
                ("gumbel_red", mod._triton_sample_gumbel_reduce_kernel, {
                    "S_BEST_ptr": "*fp32", "S_ARG_ptr": "*i64", "S_HFIN_ptr": "*i8", "R_HFIN_ptr": "*i8",
                    "R_HBAD_ptr": "*i8", "OUT_TOK_ptr": "*i64", "HAS_NONFIN_ptr": "*i8", "V": "i32",
                }, {"N_SPLITS": 64}, 1),
                ("topk_split", mod._triton_radix_topk_split_kernel, {
                    "LOGITS_ptr": dt, "R_HFIN_ptr": "*i8", "R_NFIN_ptr": "*i64", "PREFIX_ptr": "*i64",
                    "BIN_CNT_ptr": "*i64", "top_k_i64": "i64", "V": "i32",
                }, {"SHIFT": 24, "IS_FIRST": True, "N_SPLITS": 64, "BLOCK_V": 256}, 4),
                ("topk_red", mod._triton_radix_topk_reduce_kernel, {
                    "R_HFIN_ptr": "*i8", "R_NFIN_ptr": "*i64", "R_MINO_ptr": "*i64", "PREFIX_ptr": "*i64",
                    "GT_CNT_ptr": "*i64", "BIN_CNT_ptr": "*i64", "TAU_K_ptr": "*i64", "EQ_K_ptr": "*i64",
                    "top_k_i64": "i64", "V": "i32",
                }, {"IS_FIRST": False, "IS_LAST": True, "IS_BF16": is_bf}, 1),
                ("topp_split", mod._triton_radix_topp_split_kernel, {
                    "LOGITS_ptr": dt, "R_MAX_ptr": "*fp32", "R_HFIN_ptr": "*i8", "R_MAXO_ptr": "*i64",
                    "TAU_K_ptr": "*i64", "PREFIX_ptr": "*i64", "BIN_MASS_ptr": "*i64",
                    "temp_f32": "fp32", "min_p_f32": "fp32", "V": "i32",
                }, {"HAS_TOPK": True, "SHIFT": 16, "IS_FIRST": False, "N_SPLITS": 64, "BLOCK_V": 256}, 4),
                ("topp_red", mod._triton_radix_topp_reduce_kernel, {
                    "R_MAX_ptr": "*fp32", "R_HFIN_ptr": "*i8", "R_MAXO_ptr": "*i64", "TAU_K_ptr": "*i64",
                    "EQ_K_ptr": "*i64", "PREFIX_ptr": "*i64", "GT_MASS_ptr": "*i64", "TGT_Q_ptr": "*i64",
                    "BIN_MASS_ptr": "*i64", "TAU_P_ptr": "*i64", "EQ_P_ptr": "*i64",
                    "temp_f32": "fp32", "min_p_f32": "fp32", "top_p_q_i64": "i64",
                }, {"HAS_TOPK": True, "SHIFT": 16, "IS_FIRST": False, "IS_LAST": True, "IS_BF16": is_bf}, 1),
                ("cdf_split", mod._triton_cdf_split_kernel, {
                    "LOGITS_ptr": dt, "R_MAX_ptr": "*fp32", "R_HFIN_ptr": "*i8", "R_MAXO_ptr": "*i64",
                    "TAU_P_ptr": "*i64", "S_GT_MASS_ptr": "*i64", "S_EQ_CNT_ptr": "*i64",
                    "temp_f32": "fp32", "min_p_f32": "fp32", "V": "i32",
                }, {"N_SPLITS": 64, "BLOCK_V": 256}, 4),
                ("cdf_pick", mod._triton_cdf_pick_kernel, {
                    "LOGITS_ptr": dt, "STEP_IDX_ptr": "*i64", "R_MAX_ptr": "*fp32", "R_HFIN_ptr": "*i8",
                    "R_HBAD_ptr": "*i8", "R_MAXO_ptr": "*i64", "TAU_P_ptr": "*i64", "EQ_P_ptr": "*i64",
                    "S_GT_MASS_ptr": "*i64", "S_EQ_CNT_ptr": "*i64", "OUT_TOK_ptr": "*i64",
                    "HAS_NONFIN_ptr": "*i8", "seed_lo": "i32", "seed_hi": "i32",
                    "temp_f32": "fp32", "min_p_f32": "fp32", "V": "i32",
                }, {"N_SPLITS": 64, "BLOCK_V": 256}, 4),
                ("spec_verify", mod._triton_spec_verify_sample_kernel, {
                    "TARGET_ptr": dt, "DRAFT_TOK_ptr": "*i64", "DRAFT_LOGITS_ptr": dt, "SUPPORT_IDX_ptr": "*i64",
                    "STEP_IDX_ptr": "*i64", "OUT_TOK_ptr": "*i64", "N_EMITTED_ptr": "*i64",
                    "N_ACCEPTED_ptr": "*i64", "HAS_NONFIN_ptr": "*i8", "seed_lo": "i32", "seed_hi": "i32",
                    "temp_f32": "fp32", "V": "i32", "V_draft": "i32", "Gamma": "i32",
                }, {"DO_SAMPLE": True, "IS_SLICED": True, "BSEARCH_STEPS": 20, "BLOCK_V": 256}, 4),
            ]
            for name, fn, sig, cx, nw in specs:
                attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
                cc = triton.compile(
                    ASTSource(fn=fn, signature=sig, attrs=attrs, constexprs=cx),
                    target=tgt, options={"num_warps": nw, "maxnreg": 128, "enable_fp_fusion": False},
                )
                ptx = cc.asm["ptx"]
                assert not re.search(r"\.f64\b", ptx), f"{name}_{dt} ({arch}) emitted .f64!"
                _assert_zero_spills(str(ptxas), ptx, arch, f"{name}_{dt}")


def test_philox_kat_crn_and_exact_statistical_distributions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify official Random123 Philox KATs, CRN reproducibility, 20K-draw TV < 1e-2, & Lean #51 stateExact."""
    monkeypatch.setenv("TRITON_INTERPRET", "0")

    # 1. Official Random123 Philox-4x32-10 Known-Answer Tests (KAT0 and KATF)
    z0 = torch.tensor([0], dtype=torch.int64)
    o0 = tuple(int(t.item()) for t in philox4x32_10_u32_v80(z0, z0, z0, z0, seed=0))
    assert o0 == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    ff = torch.tensor([0xFFFFFFFF], dtype=torch.int64)
    of = tuple(int(t.item()) for t in philox4x32_10_u32_v80(ff, ff, ff, ff, seed=0xFFFFFFFFFFFFFFFF))
    assert of == (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)
    u_open = philox_uniform_v80(z0, z0, z0, seed=0, open_unit=True)
    u_half = philox_uniform_v80(z0, z0, z0, seed=0, open_unit=False)
    assert 0.0 < float(u_open.item()) < 1.0 and 0.0 <= float(u_half.item()) < 1.0
    # P1-01: Reachable all-1s Philox output (0xffffffff, 0xffffffff) MUST stay strictly < 1.0 for open_unit=True!
    u_ext = philox_uniform_v80(
        torch.tensor([-7649857783081094246], dtype=torch.int64),
        torch.tensor([2497938391], dtype=torch.int64),
        torch.tensor([2324584118], dtype=torch.int64),
        seed=0, open_unit=True,
    )
    assert 0.0 < float(u_ext.item()) < 1.0 and torch.isfinite(-torch.log(-torch.log(u_ext))).all()

    # 2. Greedy smallest-index tie-break, CRN reproducibility, preallocated out buffers, & sample_from_hidden_v80
    lg_tie = torch.tensor([[1.0, 2.5, 2.5, 0.5], [-float("inf"), -2.0, -2.0, -3.0]], dtype=torch.float32)
    r_g = triton_sample_next_token_v80(lg_tie, SamplingConfigV80(temperature=0.0, do_sample=False))
    assert r_g.tokens.tolist() == [1, 1] and r_g.has_nonfin.tolist() == [False, False]
    cfg_qwen = SamplingConfigV80(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0, seed=4242, do_sample=True)
    torch.manual_seed(1973)
    lg_crn = torch.randn(4, 64, dtype=torch.float32)
    out_t = torch.empty(4, dtype=torch.int64)
    out_nf = torch.empty(4, dtype=torch.bool)
    r1 = triton_sample_next_token_v80(lg_crn, cfg_qwen, step_idx=7, out_tokens=out_t, out_nonfin=out_nf)
    r2 = triton_sample_next_token_v80(lg_crn, cfg_qwen, step_idx=torch.tensor(7), out_tokens=None, out_nonfin=None)
    assert r1.tokens is out_t and torch.equal(r1.tokens, r2.tokens) and not r1.has_nonfin.any()
    lm = nn.Linear(8, 32, bias=False)
    h2 = torch.randn(2, 8)
    assert torch.equal(
        sample_from_hidden_v80(h2, lm, cfg_qwen, step_idx=3).tokens,
        sample_from_hidden_v80(h2.unsqueeze(1), lm, cfg_qwen, step_idx=3).tokens,
    )

    # 3. 20,000-draw Monte-Carlo TV < 1e-2 across all 4 sampling regimes (Qwen T=0.6/k=20/p=0.95, min_p, Gumbel, Pivot)
    n_draws = 20000
    base_lg = torch.tensor(
        [2.2, 1.9, 1.4, 1.1, 0.7, 0.4, 0.1, -0.3, -0.7, -1.2, -1.8, -2.5] + [-4.0] * 20, dtype=torch.float32
    )
    lg_rep = base_lg.unsqueeze(0).expand(n_draws, -1)
    steps = torch.arange(n_draws, dtype=torch.int64)

    def _exact_dist(lg: Tensor, cfg: SamplingConfigV80) -> Tensor:
        v = int(lg.size(0))
        vals, idxs = torch.sort(lg.to(torch.float64), descending=True, stable=True)
        keep = torch.ones(v, dtype=torch.bool)
        if 0 < cfg.top_k < v:
            keep[cfg.top_k :] = False
        w = torch.where(keep, torch.exp((vals - vals[0]) / cfg.temperature), torch.zeros_like(vals))
        keep_mp = keep & ((torch.arange(v) == 0) | (w >= cfg.min_p))
        w_mp = torch.where(keep_mp, w, torch.zeros_like(w))
        z = w_mp.sum()
        if cfg.top_p < 1.0:
            prev = torch.cumsum(w_mp, dim=0) - w_mp
            keep_n = keep_mp & ((torch.arange(v) == 0) | (prev < cfg.top_p * z))
        else:
            keep_n = keep_mp
        wn = torch.where(keep_n, w_mp, torch.zeros_like(w_mp))
        out = torch.zeros(v, dtype=torch.float64)
        out.scatter_(0, idxs, wn / wn.sum())
        return out

    for cfg_t in (
        SamplingConfigV80(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0, seed=11, do_sample=True),
        SamplingConfigV80(temperature=0.8, top_k=20, top_p=1.0, min_p=0.08, seed=22, do_sample=True),
        SamplingConfigV80(temperature=0.8, top_k=0, top_p=1.0, min_p=0.0, seed=33, do_sample=True),
        SamplingConfigV80(temperature=0.7, top_k=0, top_p=0.90, min_p=0.05, seed=44, do_sample=True),
    ):
        res_mc = triton_sample_next_token_v80(lg_rep, cfg_t, step_idx=steps)
        emp = torch.bincount(res_mc.tokens, minlength=int(base_lg.size(0))).to(torch.float64) / float(n_draws)
        ref = _exact_dist(base_lg, cfg_t)
        tv = 0.5 * float((emp - ref).abs().sum().item())
        assert tv < 1.0e-2, f"TV={tv:.5f} exceeded 1e-2 for {cfg_t}"

    # 4. Lean Module #51 stateExact: analytical pure-FP32 ||p_emitted - p_target||_1 < 1e-6 + 20K-draw MC TV < 1e-2!
    t_row = torch.tensor([1.8, 0.9, 0.3, -0.2, -0.8, 1.2, -1.5, 0.5], dtype=torch.float32)
    q_row = torch.tensor([-0.5, 1.6, 0.7, 0.4, 0.9, -1.0, 0.2, -0.3], dtype=torch.float32)
    p_em_f, p_tgt_f = spec_verify_analytical_emitted_law_v80(t_row, q_row, temperature=0.8)
    assert float((p_em_f - p_tgt_f).abs().sum().item()) < 1.0e-6
    sup_unsorted = torch.tensor([5, 1, 3, 0], dtype=torch.int64)
    q_sliced = torch.tensor([0.3, 1.7, -0.2, 0.8], dtype=torch.float32)
    p_em_s, p_tgt_s = spec_verify_analytical_emitted_law_v80(
        t_row, q_sliced, temperature=0.8, support_indices=sup_unsorted
    )
    assert float((p_em_s - p_tgt_s).abs().sum().item()) < 1.0e-6

    # Direct 20K-draw Monte-Carlo verification of triton_spec_verify_sample_v80 (full & sliced!)
    t_mc = t_row.view(1, 1, 8).expand(n_draws, 2, 8).contiguous()
    for sup_t, q_in in ((None, q_row), (sup_unsorted, q_sliced)):
        q_mc = q_in.view(1, 1, -1).expand(n_draws, 1, -1).contiguous()
        d_res = triton_sample_next_token_v80(
            q_in.unsqueeze(0).expand(n_draws, -1),
            SamplingConfigV80(temperature=0.8, seed=999, do_sample=True),
            step_idx=steps,
        )
        d_toks = sup_t[d_res.tokens].unsqueeze(1) if sup_t is not None else d_res.tokens.unsqueeze(1)
        sv_mc = triton_spec_verify_sample_v80(
            t_mc, d_toks, q_mc, temperature=0.8, seed=777, step_idx=steps, support_indices=sup_t, do_sample=True
        )
        emp_sv = torch.bincount(sv_mc.out_tokens[:, 0], minlength=8).to(torch.float64) / float(n_draws)
        tv_sv = 0.5 * float((emp_sv - p_tgt_f).abs().sum().item())
        assert tv_sv < 1.0e-2, f"spec_verify MC TV={tv_sv:.5f} >= 1e-2 (sliced={sup_t is not None})"

    # P0-01: End-to-end default seed=0 speculative losslessness (disjoint proposal vs accept/residual/bonus streams!)
    t_two = torch.tensor([0.0, float(torch.log(torch.tensor(3.0)).item())], dtype=torch.float32)  # p = (0.25, 0.75)
    q_two = torch.zeros(2, dtype=torch.float32)  # uniform q = (0.5, 0.5)
    for d_cfg in (
        SamplingConfigV80(temperature=1.0, top_k=2, seed=0, do_sample=True),
        SamplingConfigV80(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=0, do_sample=True),
    ):
        d_def = triton_sample_next_token_v80(q_two.unsqueeze(0).expand(n_draws, -1), d_cfg, step_idx=steps)
        sv_def = triton_spec_verify_sample_v80(
            t_two.view(1, 1, 2).expand(n_draws, 2, 2), d_def.tokens.unsqueeze(1),
            q_two.view(1, 1, 2).expand(n_draws, 1, 2), temperature=1.0, seed=0, step_idx=steps, do_sample=True,
        )
        p0_obs = float((sv_def.out_tokens[:, 0] == 0).to(torch.float64).mean().item())
        assert abs(p0_obs - 0.25) < 0.015, f"Default-seed spec verify biased: p0={p0_obs:.4f} != 0.25"

    # P0-03 & real-domain acceptance checks (q(d)=0 -> reject, identical p==q -> accept)
    sv_q0 = triton_spec_verify_sample_v80(
        torch.tensor([[[0.0, 0.0], [0.0, 0.0]]]), torch.tensor([[1]]),
        torch.tensor([[[0.0, -float("inf")]]]), temperature=1.0, seed=0, do_sample=True,
    )
    assert sv_q0.n_accepted.tolist() == [0]  # Lean acceptProb: q(d)=0 -> acc_p=0 even when p(d)>0!
    sv_eq_ext = triton_spec_verify_sample_v80(
        torch.tensor([[[0.0, -10.0], [0.0, 0.0]]]), torch.tensor([[1]]),
        torch.tensor([[[0.0, -10.0]]]), temperature=1.0, seed=0, do_sample=True,
    )
    assert sv_eq_ext.n_accepted.tolist() == [1]

    # Exact p == q edge (Z_res == 0), impossible token (q=0, p=0 -> never accepted), & greedy spec verify
    t_eq = t_row.view(1, 1, 8).expand(1, 3, 8).clone()
    d_eq = torch.tensor([[0, 5]], dtype=torch.int64)
    sv_eq = triton_spec_verify_sample_v80(t_eq, d_eq, t_eq[:, :2, :], temperature=0.8, seed=5, do_sample=True)
    assert int(sv_eq.n_accepted[0].item()) == 2 and int(sv_eq.n_emitted[0].item()) == 3
    t_imp = torch.tensor([[[1.0, -float("inf")], [1.0, 0.0]]], dtype=torch.float32)
    q_imp = torch.tensor([[[1.0, -float("inf")]]], dtype=torch.float32)
    sv_imp = triton_spec_verify_sample_v80(t_imp, torch.tensor([[1]]), q_imp, temperature=1.0, seed=0, do_sample=True)
    assert int(sv_imp.n_accepted[0].item()) == 0 and int(sv_imp.out_tokens[0, 0].item()) == 0
    sv_gr = triton_spec_verify_sample_v80(
        t_eq, torch.tensor([[0, 1]]), t_eq[:, :2, :], temperature=0.0, do_sample=False
    )
    assert sv_gr.n_accepted.tolist() == [1] and sv_gr.n_emitted.tolist() == [2]
    assert sv_gr.out_tokens[0].tolist() == [0, 0, -1]

    # Real-domain translation invariance ([1e4, 1e4 - 2], T=3.0) + FP32 underflow clamp ([0, -100])
    p_tr = torch.tensor([1.0e4, 9998.0], dtype=torch.float32)
    q_tr = torch.tensor([0.0, 0.0], dtype=torch.float32)
    pe_tr, pt_tr = spec_verify_analytical_emitted_law_v80(p_tr, q_tr, temperature=3.0)
    ref_tr = torch.softmax(torch.tensor([0.0, -2.0], dtype=torch.float64) / 3.0, dim=0)
    assert float((pt_tr - ref_tr).abs().sum().item()) < 1.0e-6
    assert float((pe_tr - ref_tr).abs().sum().item()) < 1.0e-6
    for tp_z, dp_z, exp_z in (([0.0, -float("inf")], [0.0, -float("inf")], 0), ([0.0, -100.0], [0.0, -100.0], 1)):
        tz = torch.tensor([[tp_z, tp_z]], dtype=torch.float32)
        dz = torch.tensor([[dp_z]], dtype=torch.float32)
        rz = triton_spec_verify_sample_v80(tz, torch.tensor([[1]], dtype=torch.int64), dz, step_idx=3)
        assert rz.n_accepted.tolist() == [exp_z] and not rz.has_nonfin.any()

    # R5 P1-R5-04: Small positive residual tail (V=16386, t=[0,0,-21..], d=[0,0,-50..]) NEVER erased by Q30!
    t_r54 = torch.full((1, 2, 16386), -21.0, dtype=torch.float32)
    t_r54[:, :, :2] = 0.0
    d_r54 = torch.full((1, 1, 16386), -50.0, dtype=torch.float32)
    d_r54[:, :, :2] = 0.0
    sv_r54 = triton_spec_verify_sample_v80(
        t_r54, torch.tensor([[0]], dtype=torch.int64), d_r54, temperature=1.0, seed=0, step_idx=229960, do_sample=True
    )
    assert sv_r54.n_accepted.tolist() == [0] and int(sv_r54.out_tokens[0, 0].item()) >= 2

    # R3 Mutant killers: exact small-k tie cutoff (< vs <=) & PyTorch multi-chunk V_draft=260 support monotonicity!
    tie_x = torch.tensor([[0.0, 0.0, 0.0, -1.0, 5.0]], dtype=torch.float32)
    _, tie_idx = ts_ops._exact_small_topk_ordered_v80(tie_x, torch.isfinite(tie_x), 3)
    assert tie_idx[0].tolist() == [4, 0, 1]
    for bad_256 in (510, 509):
        sup_260 = (torch.arange(260, dtype=torch.int64) * 2).unsqueeze(0)
        sup_260[0, 256] = bad_256
        r_mc_b = ts_ops._pytorch_spec_verify_sample_v80(
            torch.zeros((1, 2, 600), dtype=torch.float32), torch.tensor([[510]], dtype=torch.int64),
            torch.zeros((1, 1, 260), dtype=torch.float32), sup_260, torch.zeros((1,), dtype=torch.int64),
            temperature=1.0, seed=0, eff_sample=True,
        )
        assert r_mc_b.has_nonfin.tolist() == [True] and r_mc_b.n_accepted.tolist() == [0]


def test_sampling_guards_fake_cuda_4dtype_and_loader_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate config/shape guards, 4-dtype FakeCUDA V=248320 purity (0 traps), & full loader/dispatch branches."""
    # 1. Config, buffer, aliasing & analytical precondition guards
    for bad_kw in (
        {"temperature": -0.1}, {"temperature": float("nan")}, {"temperature": True},
        {"top_k": -1}, {"top_k": 1 << 30}, {"top_k": True}, {"top_k": 0.5}, {"top_k": "5"},
        {"top_p": 0.0}, {"top_p": 1.1}, {"top_p": True},
        {"min_p": -0.01}, {"min_p": float("inf")}, {"min_p": False},
        {"seed": True}, {"seed": 1.5}, {"do_sample": "False"},
    ):
        with pytest.raises(ValueError):
            SamplingConfigV80(**bad_kw)  # type: ignore[arg-type]
    cfg0 = SamplingConfigV80()
    with pytest.raises(ValueError, match="2D"):
        triton_sample_next_token_v80(torch.zeros(4), cfg0)
    with pytest.raises(ValueError, match="floating-point"):
        triton_sample_next_token_v80(torch.zeros(2, 8, dtype=torch.int64), cfg0)
    with pytest.raises(ValueError, match="out_tokens"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, out_tokens=torch.zeros(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="zero stride"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, out_tokens=torch.empty(1, dtype=torch.int64).expand(2))
    with pytest.raises(ValueError, match="out_nonfin"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, out_nonfin=torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="out_nonfin"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, out_nonfin=torch.zeros(2, dtype=torch.float32))
    # Overlapping output storage (shared, distinct frombuffer, partial-byte) rejected; disjoint interleaved allowed!
    raw_buf = torch.zeros(16, dtype=torch.int64)
    alias_tok = raw_buf[:2]
    alias_nf = raw_buf.view(torch.bool)[:2]
    with pytest.raises(ValueError, match="overlap"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, out_tokens=alias_tok, out_nonfin=alias_nf)
    with pytest.raises(ValueError, match="overlap"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, step_idx=alias_tok, out_tokens=alias_tok)
    fb_raw = bytearray(48)
    fb_a = torch.frombuffer(fb_raw, dtype=torch.int64, count=2, offset=8)
    fb_b = torch.frombuffer(fb_raw, dtype=torch.bool, count=2, offset=16)
    with pytest.raises(ValueError, match="overlap"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, out_tokens=fb_a, out_nonfin=fb_b)
    inter_raw = torch.empty(32, dtype=torch.uint8)
    inter_tok = inter_raw.view(torch.int64)[::2]
    assert triton_sample_next_token_v80(
        torch.zeros(2, 8), cfg0, out_tokens=inter_tok, out_nonfin=inter_raw[8::16].view(torch.bool)
    ).tokens is inter_tok
    with pytest.raises(ValueError, match="overlap"):
        triton_sample_next_token_v80(
            torch.zeros(2, 8), cfg0, out_tokens=inter_tok, out_nonfin=inter_raw[6::16].view(torch.bool)
        )
    # _neg_view inputs resolved & alias-checked BEFORE resolve_neg; neg/conj/sparse out rejected (P1-03/P2-05)!
    base_nv = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    neg_l = torch._neg_view(base_nv)
    assert neg_l.is_neg() and triton_sample_next_token_v80(neg_l, cfg0).tokens.tolist() == [0]
    with pytest.raises(ValueError, match="overlap"):
        triton_sample_next_token_v80(neg_l, cfg0, out_tokens=base_nv.view(torch.int64)[0, :1])
    assert base_nv.tolist() == [[1.0, 2.0, 3.0, 4.0]]
    out_tok_guard = torch.tensor([-44], dtype=torch.int64)
    out_nf_nv = torch._neg_view(torch.empty(1, dtype=torch.bool))
    with pytest.raises(ValueError, match="negated"):
        triton_sample_next_token_v80(neg_l, cfg0, out_tokens=torch._neg_view(torch.empty(1, dtype=torch.int64)))
    with pytest.raises(ValueError, match="negated"):
        triton_sample_next_token_v80(neg_l, cfg0, out_tokens=out_tok_guard, out_nonfin=out_nf_nv)
    assert out_tok_guard.tolist() == [-44]
    # R8 P1-R7-01: inference-mode out buffer rejected outside inference_mode WITHOUT mutating out_tokens!
    with torch.inference_mode():
        inf_nf = torch.empty(1, dtype=torch.bool)
        inf_tok = torch.empty(1, dtype=torch.int64)
        r_inf_ok = triton_sample_next_token_v80(
            torch.tensor([[1.0, 3.0, 2.0]]), cfg0, out_tokens=inf_tok, out_nonfin=inf_nf
        )
        assert r_inf_ok.tokens.tolist() == [1] and inf_tok.tolist() == [1]
    with pytest.raises(ValueError, match="inference-mode"):
        triton_sample_next_token_v80(neg_l, cfg0, out_tokens=out_tok_guard, out_nonfin=inf_nf)
    assert out_tok_guard.tolist() == [-44]
    with pytest.raises(ValueError, match="inference-mode"):
        triton_sample_next_token_v80(neg_l, cfg0, out_tokens=inf_tok)
    sp_i = torch.sparse_coo_tensor(
        torch.zeros((1, 0), dtype=torch.int64), torch.zeros((0,), dtype=torch.int64), (1,), check_invariants=True
    )
    sp_b = torch.sparse_coo_tensor(
        torch.zeros((1, 0), dtype=torch.int64), torch.zeros((0,), dtype=torch.bool), (1,), check_invariants=True
    )
    sp_f = torch.sparse_coo_tensor(
        torch.zeros((2, 0), dtype=torch.int64), torch.zeros((0,), dtype=torch.float32), (1, 2), check_invariants=True
    )
    for bad_kw_o in (
        {"out_tokens": "bad"}, {"out_nonfin": 123}, {"out_tokens": sp_i}, {"out_nonfin": sp_b},
        {"step_idx": sp_i}, {"out_tokens": out_tok_guard, "step_idx": sp_i},
    ):
        with pytest.raises(ValueError):
            triton_sample_next_token_v80(torch.zeros(1, 4), cfg0, **bad_kw_o)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strided"):
        triton_sample_next_token_v80(sp_f, cfg0)
    with pytest.raises(ValueError, match="Tensor"):
        triton_sample_next_token_v80("not_a_tensor", cfg0)  # type: ignore[arg-type]
    # R7 P1-04 + R8 P1-R7-02: oversized neg-view Tensor & nested containers/objects -> bounded ValueError (0 OOM!)
    huge_nv_p = torch._neg_view(torch.zeros((1, 1), dtype=torch.float32)).expand((1 << 20), (1 << 10))

    class _ExplodingRepr:
        def __repr__(self) -> str:
            raise AssertionError("repr() must never be called on arbitrary objects!")

    for bad_cfg_kw in (
        {"temperature": huge_nv_p}, {"top_p": huge_nv_p}, {"min_p": huge_nv_p},
        {"top_k": huge_nv_p}, {"seed": huge_nv_p}, {"do_sample": huge_nv_p},
        {"temperature": [huge_nv_p]}, {"top_p": (huge_nv_p,)}, {"seed": {"a": huge_nv_p}},
        {"do_sample": _ExplodingRepr()}, {"temperature": "x" * 100},
    ):
        with pytest.raises(ValueError):
            SamplingConfigV80(**bad_cfg_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Tensor\\(shape="):
        spec_verify_analytical_emitted_law_v80(
            torch.zeros(4), torch.zeros(4), temperature=huge_nv_p  # type: ignore[arg-type]
        )
    # R7 P2-06 + R8 P2-05 + R9 P2-R8-01/02: philox early validation (0 dispatches on invalid/oversized/mismatch!)
    z1 = torch.zeros(1, dtype=torch.int64)
    huge_c = torch._neg_view(torch.zeros((1,), dtype=torch.int64)).expand(1 << 30)
    huge_pos_c = torch.zeros((1,), dtype=torch.int64).expand(1 << 34)
    for bad_ou in (1, 0, float("nan"), float("inf"), huge_nv_p, [huge_nv_p]):
        with pytest.raises(ValueError, match="open_unit"):
            philox_uniform_v80(z1, z1, z1, open_unit=bad_ou)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        philox_uniform_v80(huge_c, huge_c, huge_c, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        philox4x32_10_u32_v80(z1, z1, z1, z1, seed=True)  # type: ignore[arg-type]
    for bad_ctr in (sp_i, "bad", torch.zeros(1, dtype=torch.bool), torch._neg_view(z1)):
        with pytest.raises(ValueError):
            philox_uniform_v80(bad_ctr, z1, z1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            philox4x32_10_u32_v80(bad_ctr, z1, z1, z1)  # type: ignore[arg-type]
    with FakeTensorMode():
        with pytest.raises(ValueError, match="device"):
            philox_uniform_v80(torch.zeros(1, device="cuda:0", dtype=torch.int64), z1, z1)
        with pytest.raises(ValueError, match="device"):
            philox4x32_10_u32_v80(torch.zeros(1, device="cuda:0", dtype=torch.int64), z1, z1, z1)
    # R7 P2-04(a)(b) + R9 P1-R8-02 & P2-R8-01: 0-dispatch guards under TorchDispatchMode!
    disp_ops: list[str] = []

    class _CountOpsMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            disp_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    c4_a, c3_b = torch.zeros(4, dtype=torch.int64), torch.zeros(3, dtype=torch.int64)
    huge_i32 = torch.zeros((1,), dtype=torch.int32).expand(1 << 34)
    emp_01 = torch.empty((0, 1), dtype=torch.int32)
    emp_big = torch.empty((0, 1), dtype=torch.int32).expand(0, 1 << 34)
    # R11 P1-R10-02 & P2-R10-01: multidimensional & zero-axis products > 2^30 (0 tensor dispatches!)
    md_big = torch.zeros((1, 1), dtype=torch.int32).expand(1 << 20, 1 << 20)
    z0_big = torch.zeros((1,), dtype=torch.int32).expand(0, 1 << 20, 1 << 20)
    z0_a = torch.zeros((1,), dtype=torch.int32).expand(0, 1 << 20, 1)
    z0_b = torch.zeros((1,), dtype=torch.int32).expand(0, 1, 1 << 20)
    for fn_ph in (
        lambda: philox4x32_10_u32_v80(huge_pos_c, huge_pos_c, huge_pos_c, huge_pos_c),
        lambda: philox_uniform_v80(huge_pos_c, huge_pos_c, huge_pos_c),
        lambda: philox4x32_10_u32_v80(huge_i32, emp_01, z1, z1),
        lambda: philox_uniform_v80(huge_i32, emp_01, z1),
        lambda: philox_uniform_v80(emp_big, z1, z1),
        lambda: philox4x32_10_u32_v80(md_big, z1, z1, z1),
        lambda: philox_uniform_v80(md_big, z1, z1),
        lambda: philox4x32_10_u32_v80(z0_big, z1, z1, z1),
        lambda: philox_uniform_v80(z0_big, z1, z1),
        lambda: philox4x32_10_u32_v80(z0_a, z0_b, z1, z1),
        lambda: philox_uniform_v80(z0_a, z0_b, z1),
        lambda: philox4x32_10_u32_v80(c4_a, c3_b, c4_a, c4_a),
        lambda: philox_uniform_v80(c4_a, c3_b, c4_a),
    ):
        disp_ops.clear()
        with _CountOpsMode():
            with pytest.raises(ValueError):
                fn_ph()
        assert not disp_ops, f"Philox dispatched ops before rejecting oversized/incompatible counters: {disp_ops}"
    # R9 P1-R8-02: sample_from_hidden_v80 MUST reject bad config/lm_head/hidden_last/step_idx with ZERO lm_head ops!
    lm_lin = torch.nn.Linear(4, 8, bias=False)
    h2_ok, h0_bad, h3_bad = torch.zeros(2, 4), torch.zeros(0, 4), torch.zeros(2, 2, 4)
    st3_bad = torch.zeros(3, dtype=torch.int64)
    for fn_sh in (
        lambda: sample_from_hidden_v80(h2_ok, lm_lin, cfg0, step_idx=st3_bad),
        lambda: sample_from_hidden_v80(h2_ok, lm_lin, "bad_cfg"),  # type: ignore[arg-type]
        lambda: sample_from_hidden_v80(h2_ok, "not_callable", cfg0),  # type: ignore[arg-type]
        lambda: sample_from_hidden_v80("not_tensor", lm_lin, cfg0),  # type: ignore[arg-type]
        lambda: sample_from_hidden_v80(h0_bad, lm_lin, cfg0),
        lambda: sample_from_hidden_v80(h3_bad, lm_lin, cfg0),
        lambda: triton_sample_next_token_v80(h2_ok, "bad_cfg"),  # type: ignore[arg-type]
    ):
        disp_ops.clear()
        with _CountOpsMode():
            with pytest.raises(ValueError):
                fn_sh()
        assert not disp_ops, f"sample_from_hidden_v80 dispatched before validating inputs: {disp_ops}"

    huge_t3 = torch._neg_view(torch.zeros((1, 1, 1), dtype=torch.float32)).expand(1, 2, (1 << 30) - 1)
    dt_z, dq_z = torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1, 1))
    sup_z, bad_st2 = torch.zeros((1,), dtype=torch.int64), torch.zeros((2,), dtype=torch.int64)
    disp_ops.clear()
    with _CountOpsMode():
        with pytest.raises(ValueError):
            triton_spec_verify_sample_v80(huge_t3, dt_z, dq_z, support_indices=sup_z, step_idx=bad_st2)
    assert not any("clone" in op or "neg" in op for op in disp_ops), f"Cloned oversized target_logits: {disp_ops}"
    lg_ok1, bad_ot2 = torch.zeros(1, 4), torch.zeros(2, dtype=torch.int64)
    disp_ops.clear()
    with _CountOpsMode():
        with pytest.raises(ValueError):
            triton_sample_next_token_v80(lg_ok1, cfg0, step_idx=0, out_tokens=bad_ot2)
    assert not any("full" in op or "zeros" in op for op in disp_ops), f"Allocated before out_tokens check: {disp_ops}"
    with pytest.raises(ValueError, match="step_idx"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, step_idx=torch.zeros(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="step_idx"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, step_idx=torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="step_idx"):
        triton_sample_next_token_v80(torch.zeros(2, 8), cfg0, step_idx=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_logits"):
        triton_spec_verify_sample_v80(torch.zeros(2, 8), torch.zeros(2, 1, dtype=torch.int64), torch.zeros(2, 1, 8))
    with pytest.raises(ValueError, match="draft_tokens"):
        triton_spec_verify_sample_v80(torch.zeros(2, 3, 8), torch.zeros(2, 2, dtype=torch.bool), torch.zeros(2, 2, 8))
    with pytest.raises(ValueError, match="draft_tokens"):
        triton_spec_verify_sample_v80(torch.zeros(2, 3, 8), torch.zeros(2, 1, dtype=torch.int64), torch.zeros(2, 2, 8))
    with pytest.raises(ValueError, match="draft_logits"):
        triton_spec_verify_sample_v80(torch.zeros(2, 3, 8), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 1, 8))
    with pytest.raises(ValueError, match="temperature"):
        triton_spec_verify_sample_v80(
            torch.zeros(2, 3, 8), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 8), temperature=-1.0
        )
    with pytest.raises(ValueError, match="do_sample"):
        triton_spec_verify_sample_v80(
            torch.zeros(2, 3, 8), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 8),
            do_sample="True",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="support_indices"):
        triton_spec_verify_sample_v80(torch.zeros(2, 3, 8), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 4))
    with pytest.raises(ValueError, match="support_indices"):
        triton_spec_verify_sample_v80(
            torch.zeros(2, 3, 8), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 4),
            support_indices=torch.zeros(3, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="non-empty 1D"):
        spec_verify_analytical_emitted_law_v80(torch.zeros(1, 8), torch.zeros(8))
    with pytest.raises(ValueError, match="non-empty 1D"):
        spec_verify_analytical_emitted_law_v80(torch.empty(0), torch.empty(0))
    with pytest.raises(ValueError, match="temperature"):
        spec_verify_analytical_emitted_law_v80(torch.zeros(8), torch.zeros(8), temperature=0.0)
    with pytest.raises(ValueError, match="finite"):
        spec_verify_analytical_emitted_law_v80(torch.full((4,), -float("inf")), torch.zeros(4))
    with pytest.raises(ValueError, match="unique"):
        spec_verify_analytical_emitted_law_v80(torch.zeros(4), torch.zeros(2), support_indices=torch.tensor([0, 0]))
    with pytest.raises(ValueError, match="unique"):
        spec_verify_analytical_emitted_law_v80(torch.zeros(4), torch.zeros(2), support_indices=torch.tensor([0, 4]))
    with pytest.raises(ValueError, match="1D matching"):
        spec_verify_analytical_emitted_law_v80(torch.zeros(4), torch.zeros(2), support_indices=torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="length must match"):
        spec_verify_analytical_emitted_law_v80(torch.zeros(4), torch.zeros(2))
    with pytest.raises(ValueError, match="hidden_last"):
        sample_from_hidden_v80(torch.zeros(2, 3, 8), nn.Linear(8, 16), cfg0)
    # R6 P1-02 / P2-02: expanded huge negative-view logits + invalid step_idx -> zero-clone ValueError; int64/10**400!
    huge_nv = torch._neg_view(torch.zeros((1, 1), dtype=torch.float32)).expand((1 << 30) + 2, (1 << 30) - 1)
    for bad_step in (torch.tensor([0, 1], dtype=torch.int64), 1 << 63, -(1 << 63) - 1, True):
        with pytest.raises(ValueError):
            triton_sample_next_token_v80(huge_nv[:1, :], cfg0, step_idx=bad_step)
    with pytest.raises(ValueError):
        triton_sample_next_token_v80(huge_nv, cfg0, step_idx=torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        SamplingConfigV80(temperature=10 ** 400)
    with pytest.raises(ValueError):
        triton_spec_verify_sample_v80(
            torch.zeros(1, 2, 4), torch.zeros(1, 1, dtype=torch.int64), torch.zeros(1, 1, 4), temperature=10 ** 400
        )
    with pytest.raises(ValueError):
        triton_spec_verify_sample_v80(
            torch.zeros(1, 2, 4), torch.zeros(1, 1, dtype=torch.int64), torch.zeros(1, 1, 4),
            temperature=1.0, step_idx=1 << 63,
        )

    # 2. 4-dtype FakeCUDA purity across V in (32000, 151936, 248320): 0 traps & 0 global [B, V] sorts for small top_k!
    forbidden = ("_local_scalar_dense", "lift_fresh", "linalg")
    traps: list[str] = []
    trap_large_sort = [False]

    class _PurityMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            nm = str(func)
            if any(b in nm for b in forbidden):
                traps.append(nm)
            is_big_sort = (
                trap_large_sort[0] and "sort" in nm and args
                and isinstance(args[0], Tensor) and int(args[0].size(-1)) > 128
            )
            if is_big_sort:
                traps.append(f"global_sort:{nm}:{tuple(args[0].shape)}")
            return func(*args, **(kwargs or {}))

    with FakeTensorMode(), _PurityMode():
        dev = torch.device("cuda:0")
        # Reject CPU / wrong-CUDA-device inputs & outputs (zero silent _to_copy!) & Philox 30-bit limits!
        lg_chk = torch.zeros((2, 16), device=dev, dtype=torch.float32)
        with pytest.raises(ValueError, match="out_tokens"):
            triton_sample_next_token_v80(lg_chk, cfg0, out_tokens=torch.zeros(2, device="cpu", dtype=torch.int64))
        with pytest.raises(ValueError, match="out_nonfin"):
            triton_sample_next_token_v80(lg_chk, cfg0, out_nonfin=torch.zeros(2, device="cuda:1", dtype=torch.bool))
        with pytest.raises(ValueError, match="device"):
            triton_sample_next_token_v80(lg_chk, cfg0, step_idx=torch.zeros(2, device="cpu", dtype=torch.int64))
        with pytest.raises(ValueError, match="int64"):
            triton_sample_next_token_v80(lg_chk, cfg0, step_idx=1 << 63)
        with pytest.raises(ValueError, match="device"):
            triton_spec_verify_sample_v80(
                torch.zeros((1, 2, 8), device=dev), torch.zeros((1, 1), device="cpu", dtype=torch.int64),
                torch.zeros((1, 1, 8), device=dev),
            )
        with pytest.raises(ValueError, match="device"):
            triton_spec_verify_sample_v80(
                torch.zeros((1, 2, 8), device=dev), torch.zeros((1, 1), device=dev, dtype=torch.int64),
                torch.zeros((1, 1, 8), device="cpu"),
            )
        with pytest.raises(ValueError, match="device"):
            spec_verify_analytical_emitted_law_v80(
                torch.zeros(4, device=dev), torch.zeros(2, device=dev),
                support_indices=torch.zeros(2, device="cpu", dtype=torch.int64),
            )
        with pytest.raises(ValueError, match="Philox"):
            triton_sample_next_token_v80(torch.empty((1, 1 << 30), device=dev, dtype=torch.float32), cfg0)
        with pytest.raises(ValueError, match="Philox"):
            triton_sample_next_token_v80(torch.empty((1 << 32, 2), device=dev, dtype=torch.float32), cfg0)
        with pytest.raises(ValueError, match="Philox"):
            triton_spec_verify_sample_v80(
                torch.empty((1, (1 << 30) + 1, 2), device=dev),
                torch.empty((1, 1 << 30), device=dev, dtype=torch.int64),
                torch.empty((1, 1 << 30, 2), device=dev),
            )
        with pytest.raises(ValueError, match="Philox"):
            triton_spec_verify_sample_v80(
                torch.empty((1, 2, 1 << 30), device=dev),
                torch.empty((1, 1), device=dev, dtype=torch.int64),
                torch.empty((1, 1, 2), device=dev),
                support_indices=torch.zeros(2, device=dev, dtype=torch.int64),
            )
        with pytest.raises(ValueError, match="Philox"):
            triton_spec_verify_sample_v80(
                torch.empty((1, 2, 4), device=dev),
                torch.empty((1, 1), device=dev, dtype=torch.int64),
                torch.empty((1, 1, 1 << 30), device=dev),
                support_indices=torch.zeros(1 << 30, device=dev, dtype=torch.int64),
            )
        with pytest.raises(ValueError, match="Philox"):
            triton_spec_verify_sample_v80(
                torch.empty((1 << 32, 2, 2), device=dev),
                torch.empty((1 << 32, 1), device=dev, dtype=torch.int64),
                torch.empty((1 << 32, 1, 2), device=dev),
            )
        # R5 P1-01: Negative-view oversized expanded tensors MUST raise ValueError BEFORE resolve_neg!
        nv_big_d = torch._neg_view(torch.zeros((1, 1, 1), device=dev, dtype=torch.float64)).expand(1, 1, 1 << 60)
        with pytest.raises(ValueError, match="Philox"):
            triton_spec_verify_sample_v80(
                torch.zeros((1, 2, 4), device=dev, dtype=torch.float64),
                torch.zeros((1, 1), device=dev, dtype=torch.int64), nv_big_d,
            )
        nv_big_t = torch._neg_view(torch.zeros((1, 2, 1), device=dev, dtype=torch.float64)).expand(1, 2, 1 << 60)
        with pytest.raises(ValueError, match="Philox"):
            triton_spec_verify_sample_v80(
                nv_big_t, torch.zeros((1, 1), device=dev, dtype=torch.int64),
                torch.zeros((1, 1, 4), device=dev, dtype=torch.float64),
            )
        fk_raw = torch.zeros(16, device=dev, dtype=torch.int64)
        with pytest.raises(ValueError, match="overlap"):
            triton_sample_next_token_v80(
                lg_chk, cfg0, out_tokens=fk_raw[:2], out_nonfin=fk_raw.view(torch.bool)[:2]
            )
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            assert not can_use_triton_sampling_v80(torch.zeros((1, 16), device=dev, dtype=dt))
            for v_sz in (32000, 151936, 248320):
                lg_fk = torch.zeros((2, v_sz), device=dev, dtype=dt)
                st_fk = torch.zeros(2, device=dev, dtype=torch.int64)
                trap_large_sort[0] = True
                for tk_s in (1, 3, 20, 63, 127, 128):
                    r_sk = triton_sample_next_token_v80(
                        lg_fk, SamplingConfigV80(temperature=0.6, top_k=tk_s, top_p=0.95, seed=1, do_sample=True),
                        step_idx=st_fk,
                    )
                    assert r_sk.tokens.shape == (2,) and r_sk.tokens.device.type == "cuda"
                trap_large_sort[0] = False
                for cfg_f in (
                    SamplingConfigV80(temperature=0.0, do_sample=False),
                    SamplingConfigV80(temperature=0.8, top_k=0, top_p=1.0, min_p=0.0, seed=2, do_sample=True),
                    SamplingConfigV80(temperature=0.7, top_k=0, top_p=0.9, min_p=0.05, seed=3, do_sample=True),
                ):
                    r_fk = triton_sample_next_token_v80(lg_fk, cfg_f, step_idx=st_fk)
                    assert r_fk.tokens.shape == (2,) and r_fk.tokens.device.type == "cuda"
            t_fk = torch.zeros((2, 3, 1024), device=dev, dtype=dt)
            dt_fk = torch.zeros((2, 2), device=dev, dtype=torch.int64)
            dq_fk = torch.zeros((2, 2, 1024), device=dev, dtype=dt)
            dq_sl = torch.zeros((2, 2, 32), device=dev, dtype=dt)
            sup_fk = torch.arange(32, device=dev, dtype=torch.int64)
            assert triton_spec_verify_sample_v80(t_fk, dt_fk, dq_fk, temperature=0.8, seed=1).out_tokens.shape == (2, 3)
            assert triton_spec_verify_sample_v80(
                t_fk, dt_fk, dq_sl, temperature=0.8, seed=1, support_indices=sup_fk
            ).out_tokens.shape == (2, 3)
    assert not traps, f"FakeCUDA purity traps detected: {traps}"

    # 3. Loader, guard, and Triton launcher dispatch coverage (verifying num_warps=8, maxnreg=128)
    t_cpu = torch.zeros((2, 32), dtype=torch.float32)
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    assert not can_use_triton_sampling_v80(t_cpu)
    assert not can_use_triton_sampling_v80(t_cpu.double())
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert can_use_triton_sampling_v80(t_cpu)
    assert ts_src._load_triton_sampling_module_v80() is None  # JIT-first tl.sum mismatch -> fail-closed None

    launched: list[str] = []

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid: Any) -> Any:
            def _run(*args: Any, **kwargs: Any) -> None:
                assert kwargs.get("maxnreg") == 128 and kwargs.get("enable_fp_fusion") is False
                launched.append(f"{self.tag}:{grid}")
                if self.tag == "spec":
                    for i in (5, 6, 7, 8):
                        args[i].zero_()
                elif self.tag == "stats_red" and kwargs.get("WRITE_GREEDY"):
                    args[14].zero_()
                    args[15].zero_()
                elif self.tag == "gumbel_red":
                    args[5].zero_()
                    args[6].zero_()
                elif self.tag == "cdf_pick":
                    args[10].zero_()
                    args[11].zero_()
            return _run

    fake_mod = SimpleNamespace(
        _triton_sample_stats_split_kernel=_FakeKernel("stats_split"),
        _triton_sample_stats_reduce_kernel=_FakeKernel("stats_red"),
        _triton_sample_gumbel_split_kernel=_FakeKernel("gumbel_split"),
        _triton_sample_gumbel_reduce_kernel=_FakeKernel("gumbel_red"),
        _triton_radix_topk_split_kernel=_FakeKernel("topk_split"),
        _triton_radix_topk_reduce_kernel=_FakeKernel("topk_red"),
        _triton_radix_topp_split_kernel=_FakeKernel("topp_split"),
        _triton_radix_topp_reduce_kernel=_FakeKernel("topp_red"),
        _triton_cdf_split_kernel=_FakeKernel("cdf_split"),
        _triton_cdf_pick_kernel=_FakeKernel("cdf_pick"),
        _triton_spec_verify_sample_kernel=_FakeKernel("spec"),
    )
    with monkeypatch.context() as mp:
        mp.setattr(ts_ops, "_load_triton_sampling_module_v80", lambda: None)
        assert triton_sample_next_token_v80(t_cpu, cfg0).backend == "pytorch_ref"
        assert triton_spec_verify_sample_v80(
            torch.zeros(2, 3, 16), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 16)
        ).backend == "pytorch_ref"

        mp.setattr(ts_ops, "_load_triton_sampling_module_v80", lambda: fake_mod)
        ts_ops.clear_sampling_workspace_cache_v80()
        assert triton_sample_next_token_v80(t_cpu, SamplingConfigV80(do_sample=False)).backend == "triton_topkp"
        assert triton_sample_next_token_v80(
            t_cpu, SamplingConfigV80(temperature=0.6, top_k=20, top_p=0.95, do_sample=True)
        ).backend == "triton_topkp"
        assert triton_sample_next_token_v80(
            t_cpu, SamplingConfigV80(temperature=0.6, top_k=20, top_p=1.0, do_sample=True)
        ).backend == "triton_topkp"
        assert triton_sample_next_token_v80(
            t_cpu, SamplingConfigV80(temperature=0.8, top_k=0, top_p=1.0, min_p=0.05, do_sample=True)
        ).backend == "triton_pivot"
        assert triton_sample_next_token_v80(
            t_cpu, SamplingConfigV80(temperature=0.8, top_k=0, top_p=1.0, do_sample=True)
        ).backend == "triton_gumbel"
        assert triton_sample_next_token_v80(
            t_cpu, SamplingConfigV80(temperature=0.8, top_k=0, top_p=0.9, do_sample=True)
        ).backend == "triton_pivot"
        assert triton_spec_verify_sample_v80(
            torch.zeros(2, 3, 16), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 16)
        ).backend == "triton_spec_verify"
        assert triton_spec_verify_sample_v80(
            torch.zeros(2, 3, 16), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, 4),
            support_indices=torch.tensor([0, 2, 5, 9]),
        ).backend == "triton_spec_verify"
        ts_ops.clear_sampling_workspace_cache_v80()
    assert len(launched) >= 8

    monkeypatch.setenv("TRITON_INTERPRET", "0")
    with monkeypatch.context() as mp_ld:
        with tempfile.TemporaryDirectory() as tmp_d:
            mp_ld.setattr(tempfile, "gettempdir", lambda: tmp_d)
            mp_ld.setattr(ts_src, "_TRITON_SAMPLING_MOD_CACHE", {})
            assert ts_src._load_triton_sampling_module_v80() is not None
            mp_ld.setattr(ts_src, "_TRITON_SAMPLING_MOD_CACHE", {})
            assert ts_src._load_triton_sampling_module_v80() is not None
            stub_tl = SimpleNamespace(constexpr=Any)
            stub_triton = SimpleNamespace(jit=lambda fn: fn, language=stub_tl)
            mp_ld.setitem(sys.modules, "triton", stub_triton)
            mp_ld.setitem(sys.modules, "triton.language", stub_tl)
            mp_ld.setattr(ts_src, "_TRITON_SAMPLING_MOD_CACHE", {})
            assert ts_src._load_triton_sampling_module_v80() is not None
        mp_ld.setattr(ts_src, "_TRITON_SAMPLING_MOD_CACHE", {})
        mp_ld.setattr(ts_src.importlib.util, "spec_from_file_location", lambda *a, **k: None)
        assert ts_src._load_triton_sampling_module_v80() is None
        mp_ld.setitem(sys.modules, "triton", None)
        mp_ld.setenv("TRITON_INTERPRET", "1")
        assert not can_use_triton_sampling_v80(t_cpu)
        assert ts_src._load_triton_sampling_module_v80() is None



def test_triton_sampling_gpu_first_parity_nonfin_batch_inv_and_cold_jit() -> None:
    """GPU-first bit-exact parity vs PyTorch across ALL 4 backends, batch invariance, nonfin & cold JIT toggle."""
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    def _run_suite(device: torch.device, use_interpret: bool) -> None:
        from chord_v80.dense_bridge_decode.triton_sampling_ops import (
            _pytorch_sample_next_token_v80,
            _pytorch_spec_verify_sample_v80,
        )

        g = torch.Generator(device="cpu").manual_seed(1973)
        lg = torch.randn(4, 300, generator=g, dtype=torch.float32).to(device)
        lg[0, [5, 17, 42]] = 3.5
        lg[1, 0:50] = -float("inf")
        lg[2, 10:15] = -0.0
        steps = torch.tensor([0, 7, 1234567890123, 99], device=device, dtype=torch.int64)

        cfgs = [
            ("greedy", SamplingConfigV80(temperature=0.0, do_sample=False), "triton_topkp"),
            ("topkp_qwen", SamplingConfigV80(temperature=0.6, top_k=20, top_p=0.95, seed=101, do_sample=True),
             "triton_topkp"),
            ("topkp_minp", SamplingConfigV80(temperature=0.8, top_k=20, top_p=0.9, min_p=0.05, seed=202,
             do_sample=True), "triton_topkp"),
            ("gumbel", SamplingConfigV80(temperature=0.7, top_k=0, top_p=1.0, seed=303, do_sample=True),
             "triton_gumbel"),
            ("pivot_nuc", SamplingConfigV80(temperature=0.7, top_k=0, top_p=0.85, min_p=0.02, seed=404,
             do_sample=True), "triton_pivot"),
            ("pivot_tk140", SamplingConfigV80(temperature=0.7, top_k=140, top_p=0.9, min_p=0.01, seed=505,
             do_sample=True), "triton_pivot"),
            ("pivot_minp_only", SamplingConfigV80(temperature=0.7, top_k=0, top_p=1.0, min_p=0.05, seed=606,
             do_sample=True), "triton_pivot"),
        ]
        for tag, cfg, exp_be in cfgs:
            for dt in (torch.float32, torch.bfloat16):
                lg_d = lg.to(dt)
                r_ref = _pytorch_sample_next_token_v80(lg_d, cfg, steps, None, None)
                r_tri = triton_sample_next_token_v80(lg_d, cfg, step_idx=steps)
                assert r_tri.backend == exp_be, f"{tag}: got {r_tri.backend}"
                assert torch.equal(r_ref.tokens, r_tri.tokens), f"{tag} {dt}: {r_ref.tokens} != {r_tri.tokens}"
                assert torch.equal(r_ref.has_nonfin, r_tri.has_nonfin)
                assert not r_tri.has_nonfin.any(), f"{tag}: legal -inf flagged nonfin!"
                r_b1 = triton_sample_next_token_v80(lg_d[:1], cfg, step_idx=steps[:1])
                assert torch.equal(r_tri.tokens[:1], r_b1.tokens), f"{tag} BI drift!"

        lg_nf = torch.randn(4, 64, generator=g, dtype=torch.float32).to(device)
        lg_nf[0, 3] = float("nan")
        lg_nf[1, 7] = float("inf")
        lg_nf[2, :] = -float("inf")
        lg_nf[3, 0:10] = -float("inf")
        for cfg_nf in (
            SamplingConfigV80(temperature=0.0, do_sample=False),
            SamplingConfigV80(temperature=0.6, top_k=20, top_p=0.95, seed=7, do_sample=True),
            SamplingConfigV80(temperature=0.8, top_k=0, top_p=1.0, seed=8, do_sample=True),
            SamplingConfigV80(temperature=0.7, top_k=0, top_p=0.9, min_p=0.02, seed=9, do_sample=True),
        ):
            rn_r = _pytorch_sample_next_token_v80(
                lg_nf, cfg_nf, torch.ones(4, device=device, dtype=torch.int64), None, None
            )
            rn_t = triton_sample_next_token_v80(lg_nf, cfg_nf, step_idx=1)
            assert rn_t.has_nonfin.tolist() == [True, True, True, False]
            assert torch.equal(rn_r.has_nonfin, rn_t.has_nonfin)
            assert torch.equal(rn_r.tokens, rn_t.tokens)

        t_lg = torch.randn(3, 5, 64, generator=g, dtype=torch.float32).to(device)
        q_lg = torch.randn(3, 4, 64, generator=g, dtype=torch.float32).to(device)
        d_tk = torch.randint(0, 64, (3, 4), generator=g, dtype=torch.int64).to(device)
        q_lg[2] = t_lg[2, :4]
        d_tk[2] = torch.argmax(t_lg[2, :4], dim=-1)
        sup_u = torch.tensor([19, 3, 45, 7, 12, 60, 0, 28], device=device, dtype=torch.int64)
        st_sv = torch.tensor([1, 2, 3], device=device, dtype=torch.int64)
        for do_s, temp, sup_i, q_in in (
            (False, 0.0, None, q_lg),
            (True, 0.8, None, q_lg),
            (True, 0.8, sup_u, q_lg[:, :, sup_u]),
        ):
            sup_s = None
            q_ord = q_in
            if sup_i is not None:
                sup_e = sup_i.unsqueeze(0).expand(3, int(sup_i.size(0))).contiguous()
                sup_s, perm = torch.sort(sup_e, dim=-1, stable=True)
                q_ord = torch.gather(q_in, 2, perm.unsqueeze(1).expand(3, 4, int(sup_i.size(0)))).contiguous()
            sv_r = _pytorch_spec_verify_sample_v80(
                t_lg, d_tk, q_ord, sup_s, st_sv, temperature=temp, seed=77, eff_sample=bool(do_s and temp > 0.0),
            )
            sv_t = triton_spec_verify_sample_v80(
                t_lg, d_tk, q_in, temperature=temp, seed=77, step_idx=st_sv, support_indices=sup_i, do_sample=do_s,
            )
            assert sv_t.backend == "triton_spec_verify"
            assert torch.equal(sv_r.out_tokens, sv_t.out_tokens)
            assert torch.equal(sv_r.n_emitted, sv_t.n_emitted)
            assert torch.equal(sv_r.n_accepted, sv_t.n_accepted)
            assert torch.equal(sv_r.has_nonfin, sv_t.has_nonfin)

        v_list = (1, 600, 152064) if device.type == "cuda" else (1, 600)
        for v_sz in v_list:
            lg_v = (torch.randn(2, v_sz, generator=g, dtype=torch.float32) * 3.0).to(
                device=device, dtype=torch.bfloat16
            )
            cfg_v = SamplingConfigV80(temperature=0.8, top_k=0, top_p=0.95, min_p=0.05, seed=17, do_sample=True)
            st_v = torch.tensor([5, 6], device=device, dtype=torch.int64)
            rv_t = triton_sample_next_token_v80(lg_v, cfg_v, step_idx=st_v)
            rv_r = _pytorch_sample_next_token_v80(lg_v, cfg_v, st_v, None, None)
            assert torch.equal(rv_t.tokens, rv_r.tokens), f"V={v_sz} mismatch: {rv_t.tokens} vs {rv_r.tokens}"
            rv_b1 = triton_sample_next_token_v80(lg_v[:1], cfg_v, step_idx=st_v[:1])
            assert torch.equal(rv_t.tokens[:1], rv_b1.tokens), f"V={v_sz} BI mismatch!"
        if not use_interpret:
            ts_ops.clear_sampling_workspace_cache_v80()

    if use_cuda:
        _run_suite(dev, use_interpret=False)
    else:
        sub_code = (
            "import os, torch\n"
            "os.environ['TRITON_INTERPRET'] = '1'\n"
            "from chord_v80.dense_bridge_decode import SamplingConfigV80, triton_sample_next_token_v80, "
            "triton_spec_verify_sample_v80\n"
            "from chord_v80.dense_bridge_decode.triton_sampling_ops import _pytorch_sample_next_token_v80, "
            "_pytorch_spec_verify_sample_v80\n"
            "g = torch.Generator().manual_seed(1973)\n"
            "for dt in (torch.float32, torch.bfloat16):\n"
            "    lg = torch.randn(2, 600, generator=g, dtype=dt)\n"
            "    st = torch.tensor([3, 7], dtype=torch.int64)\n"
            "    for cfg in (\n"
            "        SamplingConfigV80(do_sample=False),\n"
            "        SamplingConfigV80(temperature=0.8, do_sample=True, seed=1),\n"
            "        SamplingConfigV80(temperature=0.8, top_k=20, top_p=0.9, min_p=0.05, do_sample=True, seed=2),\n"
            "        SamplingConfigV80(temperature=0.8, top_k=0, top_p=0.95, min_p=0.05, do_sample=True, seed=3),\n"
            "    ):\n"
            "        rt = triton_sample_next_token_v80(lg, cfg, step_idx=st)\n"
            "        rp = _pytorch_sample_next_token_v80(lg, cfg, st, None, None)\n"
            "        assert torch.equal(rt.tokens, rp.tokens) and torch.equal(rt.has_nonfin, rp.has_nonfin)\n"
            "p_l, q_l = torch.randn(2, 3, 64, generator=g), torch.randn(2, 2, 16, generator=g)\n"
            "sup = torch.arange(16, dtype=torch.int64); dr = torch.zeros(2, 2, dtype=torch.int64)\n"
            "vt = triton_spec_verify_sample_v80(p_l, dr, q_l, temperature=0.8, seed=9, support_indices=sup)\n"
            "vp = _pytorch_spec_verify_sample_v80(p_l, dr, q_l, sup.unsqueeze(0).expand(2, 16), "
            "torch.zeros(2, dtype=torch.int64), temperature=0.8, seed=9, eff_sample=True)\n"
            "assert torch.equal(vt.out_tokens, vp.out_tokens) and torch.equal(vt.n_emitted, vp.n_emitted)\n"
        )
        env = dict(os.environ, OMP_NUM_THREADS="1", TRITON_INTERPRET="1", TRITON_DEFAULT_FP_FUSION="1")
        proc = subprocess.run(
            [sys.executable, "-B", "-Werror", "-c", sub_code], env=env, capture_output=True, text=True
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    jit_script = (
        "import os, torch\n"
        "os.environ['TRITON_INTERPRET'] = '0'\n"
        "from chord_v80.dense_bridge_decode import SamplingConfigV80, triton_sample_next_token_v80\n"
        "from chord_v80.dense_bridge_decode.triton_sampling_src import _load_triton_sampling_module_v80\n"
        "assert _load_triton_sampling_module_v80() is not None\n"
        "os.environ['TRITON_INTERPRET'] = '1'\n"
        "assert _load_triton_sampling_module_v80() is None\n"
        "assert triton_sample_next_token_v80(torch.randn(2, 16), SamplingConfigV80(do_sample=False)).backend == "
        "'pytorch_ref'\n"
    )
    env0 = dict(os.environ, OMP_NUM_THREADS="1", TRITON_INTERPRET="0")
    proc0 = subprocess.run(
        [sys.executable, "-B", "-Werror", "-c", jit_script], env=env0, capture_output=True, text=True
    )
    assert proc0.returncode == 0, f"stdout={proc0.stdout}\nstderr={proc0.stderr}"
