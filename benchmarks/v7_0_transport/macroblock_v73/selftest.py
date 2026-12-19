# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 macro-block comprehensive FP64 Lean-identity & HF schema self-test.

Preserves every scalar reference test and CLI `--self-test` verbatim from the monolithic
`benchmarks/v7_0_transport/chord_v70_macroblock.py`.

Run via:
  python3 -B -Werror benchmarks/v7_0_transport/chord_v70_macroblock.py --self-test
  python3 -B -Werror -m benchmarks.v7_0_transport.macroblock_v73.selftest --self-test
"""
from __future__ import annotations

import argparse
import ast
import copy
from fractions import Fraction
import inspect
import json
import math
import sys
import textwrap
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

if not __package__:
    import importlib as _importlib

    _v70_dir = str(Path(__file__).resolve().parents[1])
    _added_v70_dir = False
    if _v70_dir not in sys.path:
        sys.path.insert(0, _v70_dir)
        _added_v70_dir = True
    try:
        _importlib.import_module("macroblock_v73")
    finally:
        if _added_v70_dir and _v70_dir in sys.path:
            sys.path.remove(_v70_dir)
    __package__ = "macroblock_v73"
    del _importlib, _v70_dir, _added_v70_dir

from .config_and_norms import (
    AlternatingRailSwiGLUV70,
    ChordV70Config,
    Clos3LinearV70,
    QwenHybridTeacherConfig,
    RMSNormGatedV70,
    RMSNormV70,
    _all_safe_normal_or_zero_f64,
    _compute_doc_segment_ids,
    _gamma_f64,
    _has_ieee_subnormal_or_nonfinite,
    _is_safe_normal_f64,
    _max_cert_f64,
    _scaled_l2_norm,
    _validated_spectral_ub_f64,
    planted_128_teacher_config,
    qwen35_0p8b_config,
    qwen38_27b_config,
    rms_norm_v70,
)
from .delta_net import (
    ChordV70DeltaBank,
    OscillatoryRoPEScanV70,
    QwenGatedDeltaNetMixer,
    SegConjConv4SiLU,
    delta_post_read_from_pre_read,
    doc_masked_causal_conv1d,
    run_gated_delta_recurrence,
)
from .grouped_paged import (
    PositiveNullAnchorPagedAttentionV70,
    _exact_attn_fp_bound,
)
from .model import (
    ChordV70Model,
    QwenHybridTeacher,
    _export_hf_rmsnorm_weight,
    _resolve_norm_gain,
    count_parameters,
    expected_hf_qwen_tensor_shapes,
    export_teacher_to_hf_state_dict,
    extract_qwen35_or_38_macroblocks,
)


# ============================================================================
# SECTION 8: Comprehensive Self-Test (`-B -Werror`, FP64 Exactness + Schema)
# ============================================================================

def _max_err_nan_prop(a: float, b: float) -> float:
    """NaN-propagating maximum for self-test error aggregation (never swallows NaN, A9!)."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _assert_finite_le(val: float, bound: float, label: str) -> None:
    if (not math.isfinite(val)) or (not math.isfinite(bound)) or (val > bound):
        raise AssertionError(f"{label}: got {val!r}, expected finite <= {bound!r}")


def _assert_raises(exc_type: type[BaseException], fn: Any, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} to be raised")


def self_test() -> dict[str, Any]:
    torch.manual_seed(20260701)

    # 0. Self-test helper sanity: NaN propagation must never be swallowed (A9)
    if not math.isnan(_max_err_nan_prop(0.0, float("nan"))) or not math.isnan(_max_err_nan_prop(float("nan"), 0.0)):
        raise AssertionError("A9 _max_err_nan_prop failed to propagate NaN")
    _assert_raises(AssertionError, lambda: _assert_finite_le(float("nan"), 1.0, "nan-check"), "A9 _assert_finite_le NaN")

    # 1. Exact FP64 Clos-3 Lean `closDense` identity (square & rectangular) + transactional & aliased set_factors (B12)
    clos_max_err = 0.0
    for in_f, out_f, b_fac, a_mid in ((4, 4, 2, 2), (64, 64, 8, 8), (64, 96, 8, 6), (96, 64, 8, 10)):
        c3 = Clos3LinearV70(in_f, out_f, b=b_fac, a_mid=a_mid, bias=True).double()
        x = torch.randn(3, 5, in_f, dtype=torch.float64)
        y_fac = c3(x)
        w_dense = c3.to_dense()
        y_ref = x @ w_dense.T + c3.bias
        err = float((y_fac - y_ref).abs().max().item())
        clos_max_err = _max_err_nan_prop(clos_max_err, err)
        for i in range(b_fac):
            for j in range(b_fac):
                blk = w_dense[i * c3.a_out : (i + 1) * c3.a_out, j * c3.a_in : (j + 1) * c3.a_in]
                blk_ref = c3.b3[i] @ torch.diag(c3.b2[:, i, j]) @ c3.b1[j]
                clos_max_err = _max_err_nan_prop(clos_max_err, float((blk - blk_ref).abs().max().item()))
    _assert_finite_le(clos_max_err, 1.0e-13, "Clos3LinearV70 FP64 mismatch")
    c3_fp16 = Clos3LinearV70(4, 4, b=2, a_mid=2, bias=False).half()
    b1_orig = c3_fp16.b1.detach().clone()
    _assert_raises(
        ValueError,
        lambda: c3_fp16.set_factors(
            torch.ones_like(c3_fp16.b1, dtype=torch.float32),
            torch.full_like(c3_fp16.b2, 1.0e5, dtype=torch.float32),
            torch.ones_like(c3_fp16.b3, dtype=torch.float32),
        ),
        "Clos3LinearV70 transactional FP16 overflow rejection",
    )
    if not torch.equal(c3_fp16.b1, b1_orig):
        raise AssertionError("Clos3LinearV70.set_factors mutated b1 before failing validation")
    # B12: Aliased factor swap `set_factors(b3, b2, b1)` & overlapping transposed view `b2.transpose(0, 1)`
    c3_al = Clos3LinearV70(4, 4, b=2, a_mid=2, bias=False)
    with torch.no_grad():
        c3_al.b1.fill_(1.0)
        c3_al.b2.copy_(torch.arange(8, dtype=torch.float32).view(2, 2, 2))
        c3_al.b3.fill_(3.0)
    b2_before_t = c3_al.b2.detach().clone()
    c3_al.set_factors(c3_al.b3, c3_al.b2, c3_al.b1)
    if not (torch.equal(c3_al.b1, torch.full_like(c3_al.b1, 3.0)) and torch.equal(c3_al.b3, torch.ones_like(c3_al.b3))):
        raise AssertionError("B12 Clos3LinearV70.set_factors(b3, b2, b1) corrupted aliased swap")
    c3_al.set_factors(c3_al.b1, c3_al.b2.transpose(0, 1), c3_al.b3)
    if not torch.equal(c3_al.b2, b2_before_t.transpose(0, 1)):
        raise AssertionError("B12 Clos3LinearV70.set_factors with b2.transpose(0, 1) failed")

    # 2. Exact FP64 pre->post-read Delta lift (asymmetric r_k != r_v) + B5/B6 HF Delta & CPU FP16 autocast checks
    bsz, seqlen, h_k, h_v, r_k, r_v = 2, 12, 2, 4, 7, 11
    q_d = torch.randn(bsz, seqlen, h_k, r_k, dtype=torch.float64)
    k_d = torch.randn(bsz, seqlen, h_k, r_k, dtype=torch.float64)
    v_d = torch.randn(bsz, seqlen, h_v, r_v, dtype=torch.float64)
    a_d = torch.rand(bsz, seqlen, h_v, dtype=torch.float64) * 0.8 + 0.1
    b_d = torch.rand(bsz, seqlen, h_v, dtype=torch.float64) * 0.8 + 0.1
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2], [0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.long)
    out_lift, s_lift, _ = run_gated_delta_recurrence(
        q_d, k_d, v_d, a_d, b_d, doc_ids=doc_ids, l2_norm_qk=True, use_post_read_lift=True
    )
    out_direct, s_direct, _ = run_gated_delta_recurrence(
        q_d, k_d, v_d, a_d, b_d, doc_ids=doc_ids, l2_norm_qk=True, use_post_read_lift=False
    )
    delta_lift_err = _max_err_nan_prop(
        float((out_lift - out_direct).abs().max().item()),
        float((s_lift - s_direct).abs().max().item()),
    )
    _assert_finite_le(delta_lift_err, 1.0e-13, "Delta pre->post-read lift FP64 drift")

    # B6: FP64 fixed eps=1e-6, FP16 q=300 overflow immunity, FP16 zero-q finite grad, l2_norm_qk=False scaling,
    #     AND CPU FP16 autocast immunity (q=k=[e1, e2, e1+e2], v=[60000, 60000, 1], beta=0.95 -> ~2008)!
    q_tiny = torch.tensor([[[[1.0e-5, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
    v_unit = torch.ones((1, 1, 1, 4), dtype=torch.float64)
    a_one = torch.ones((1, 1, 1), dtype=torch.float64)
    b_half = torch.full((1, 1, 1), 0.5, dtype=torch.float64)
    out_tiny, _, _ = run_gated_delta_recurrence(q_tiny, q_tiny, v_unit, a_one, b_half, l2_norm_qk=True)
    _assert_finite_le(abs(float(out_tiny[0, 0, 0, 0].item()) - 2.4997500249975e-5), 1.0e-12, "B6 FP64 fixed eps=1e-6")
    q_big16 = torch.tensor([[[[300.0, 0.0, 0.0, 0.0]]]], dtype=torch.float16)
    out_big16, _, _ = run_gated_delta_recurrence(
        q_big16, q_big16, v_unit.half(), a_one.half(), b_half.half(), l2_norm_qk=True
    )
    _assert_finite_le(abs(float(out_big16[0, 0, 0, 0].item()) - 0.25), 1.0e-3, "B6 FP16 q=300 overflow immunity")
    q_z16 = torch.zeros((1, 1, 1, 4), dtype=torch.float16, requires_grad=True)
    out_z16, _, _ = run_gated_delta_recurrence(
        q_z16, torch.ones((1, 1, 1, 4), dtype=torch.float16), v_unit.half(), a_one.half(), b_half.half()
    )
    out_z16.sum().backward()
    if q_z16.grad is None or not bool(torch.isfinite(q_z16.grad).all().item()):
        raise AssertionError("B6 FP16 zero-query Delta backward produced nonfinite grad")
    q_e0 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
    out_unnorm, _, _ = run_gated_delta_recurrence(
        q_e0, q_e0, v_unit, a_one, b_half, l2_norm_qk=False, scale_q_by_inv_sqrt_rk=True
    )
    _assert_finite_le(abs(float(out_unnorm[0, 0, 0, 0].item()) - 0.25), 1.0e-14, "B6 l2_norm_qk=False 1/sqrt(r_k) scale")
    # B6 CPU FP16 autocast regression: direct & lifted paths must both produce finite state and ~2008!
    q_ac = torch.tensor(
        [[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[1.0, 1.0, 0.0, 0.0]]]], dtype=torch.float16
    )
    v_ac = torch.tensor(
        [[[[60000.0] * 4], [[60000.0] * 4], [[1.0] * 4]]], dtype=torch.float16
    )
    a_ac = torch.ones((1, 3, 1), dtype=torch.float16)
    b_ac = torch.full((1, 3, 1), 0.95, dtype=torch.float16)
    out_ac_ref, _, _ = run_gated_delta_recurrence(q_ac, q_ac, v_ac, a_ac, b_ac, use_post_read_lift=False)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        out_ac_dir, s_ac_dir, _ = run_gated_delta_recurrence(q_ac, q_ac, v_ac, a_ac, b_ac, use_post_read_lift=False)
        out_ac_lft, s_ac_lft, _ = run_gated_delta_recurrence(q_ac, q_ac, v_ac, a_ac, b_ac, use_post_read_lift=True)
    if not (bool(torch.isfinite(s_ac_dir).all().item()) and bool(torch.isfinite(s_ac_lft).all().item())):
        raise AssertionError("B6 CPU FP16 autocast Delta recurrence produced nonfinite state")
    _assert_finite_le(abs(float(out_ac_dir[0, 2, 0, 0].float().item()) - 2008.0), 4.0, "B6 autocast direct ~2008")
    _assert_finite_le(abs(float(out_ac_lft[0, 2, 0, 0].float().item()) - 2008.0), 4.0, "B6 autocast lifted ~2008")
    _assert_finite_le(
        float((out_ac_dir.float() - out_ac_ref.float()).abs().max().item()), 1.0e-3, "B6 autocast direct vs ref"
    )
    _assert_finite_le(
        float((out_ac_lft.float() - out_ac_ref.float()).abs().max().item()), 1.0e-3, "B6 autocast lifted vs ref"
    )
    # B6.1 & B6.2: Mixed FP32-weight/FP16-or-BF16-act autocast + FP16 in_proj_a overflow + standalone lift FP16 promotion!
    b6_cfg = QwenHybridTeacherConfig(
        vocab_size=16, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=4, delta_head_v_dim=4,
        attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=8,
    )
    b6_qwen = QwenGatedDeltaNetMixer(b6_cfg)
    b6_chord = ChordV70DeltaBank(
        hidden_size=16, num_k_heads=1, num_v_heads=1, head_k_dim=4, head_v_dim=4,
        use_clos3_out=False, use_oscillatory_rope=False,
    )
    for dt_ac in (torch.float16, torch.bfloat16):
        x_mix = torch.randn(1, 3, 16, dtype=dt_ac)
        with torch.amp.autocast(device_type="cpu", dtype=dt_ac):
            y_qm = b6_qwen(x_mix)
            y_cm = b6_chord(x_mix)
        if not (bool(torch.isfinite(y_qm).all().item()) and bool(torch.isfinite(y_cm).all().item())):
            raise AssertionError(f"B6.1 mixed-dtype autocast {dt_ac} produced nonfinite mixer output")
    exp_b62_decay = math.exp(-math.exp(-12.0) * math.log1p(math.exp(80000.0)) if 80000.0 < 50.0 else -math.exp(-12.0) * 80000.0)
    for mod_b62 in (b6_qwen.half(), b6_chord.half()):
        with torch.no_grad():
            mod_b62.in_proj_a.weight.fill_(5000.0)
            mod_b62.A_log.fill_(-12.0)
            mod_b62.dt_bias.zero_()
        _, tr_b62 = mod_b62(torch.ones((1, 2, 16), dtype=torch.float16), return_trace=True)
        _assert_finite_le(abs(float(tr_b62["a"][0, 0, 0].item()) - exp_b62_decay), 1.0e-4, "B6.2 FP16 in_proj_a overflow")
    # Standalone delta_post_read_from_pre_read FP16 intermediate overflow immunity:
    # s_pre @ k = 40000 + 40000 = 80000 (overflows FP16!), while v - a*b = 40000 - 80000 = -40000 & kq = 0.5 -> finite FP16!
    s_l16 = torch.tensor([[[[40000.0, 40000.0], [0.0, 0.0]]]], dtype=torch.float16)
    k_l16 = torch.tensor([[[1.0, 1.0]]], dtype=torch.float16)
    q_l16 = torch.tensor([[[0.5, 0.0]]], dtype=torch.float16)
    v_l16 = torch.tensor([[[40000.0, 0.0]]], dtype=torch.float16)
    a_l16 = torch.ones((1, 1), dtype=torch.float16)
    b_l16 = torch.full((1, 1), 0.5, dtype=torch.float16)
    r_p16, s_p16, _, _ = delta_post_read_from_pre_read(a_l16, b_l16, k_l16, q_l16, v_l16, s_l16)
    if not (bool(torch.isfinite(r_p16).all().item()) and bool(torch.isfinite(s_p16).all().item())):
        raise AssertionError("B6.2 standalone delta_post_read_from_pre_read overflowed FP16 intermediate")
    _assert_finite_le(abs(float(r_p16[0, 0, 0].float().item()) - 10000.0), 16.0, "B6.2 standalone lift FP16 value")
    # B5: Unclamped A_log=12, dt_bias=-12 decay matches HF exp(-exp(12)*softplus(-12)) = 0.3678805713
    b5_cfg = QwenHybridTeacherConfig(
        vocab_size=16, hidden_size=8, n_macro_blocks=1, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=4, delta_head_v_dim=4,
        attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=8,
    )
    b5_mix = QwenGatedDeltaNetMixer(b5_cfg)
    with torch.no_grad():
        b5_mix.in_proj_a.weight.zero_()
        b5_mix.A_log.fill_(12.0)
        b5_mix.dt_bias.fill_(-12.0)
    _, b5_tr = b5_mix(torch.randn(1, 2, 8), return_trace=True)
    exp_a_hf = math.exp(-math.exp(12.0) * math.log1p(math.exp(-12.0)))
    _assert_finite_le(abs(float(b5_tr["a"][0, 0, 0].item()) - exp_a_hf), 1.0e-5, "B5 unclamped A_log=12 decay")

    # 3. Exact FP64 `conj3` SiLU depthwise conv + B11 FP16/BF16 cancellation immunity + A6 live third branch
    conv_c = 16
    x_c = torch.randn(bsz, seqlen, conv_c, dtype=torch.float64)
    w_c1d = torch.randn(conv_c, 1, 4, dtype=torch.float64)
    b_c1d = torch.randn(conv_c, dtype=torch.float64)
    conj_conv = SegConjConv4SiLU(conv_c, kernel_size=4).double()
    conj_conv.load_from_silu_conv1d(w_c1d, b_c1d)
    y_conj = conj_conv(x_c, doc_ids=doc_ids)
    y_silu = F.silu(doc_masked_causal_conv1d(x_c, w_c1d, b_c1d, doc_ids=doc_ids))
    conj_silu_err = float((y_conj - y_silu).abs().max().item())
    _assert_finite_le(conj_silu_err, 1.0e-13, "SegConjConv4SiLU FP64 drift vs SiLU(conv1d)")
    for dt_c in (torch.float16, torch.bfloat16):
        cc_low = SegConjConv4SiLU(4, kernel_size=4).to(dt_c)
        x_neg = torch.full((1, 2, 4), -10.0, dtype=dt_c, requires_grad=True)
        y_neg = cc_low(x_neg)
        y_ref_neg = F.silu(x_neg.float()).to(dt_c)
        _assert_finite_le(float((y_neg.float() - y_ref_neg.float()).abs().max().item()), 1.0e-4, f"B11 {dt_c} SiLU(-10)")
        y_neg.sum().backward()
        if x_neg.grad is None or not bool(torch.isfinite(x_neg.grad).all().item()) or float(x_neg.grad.abs().max().item()) == 0.0:
            raise AssertionError(f"B11 {dt_c} SegConjConv4SiLU(-10) collapsed or nonfinite grad")
        if cc_low.m3.grad is None or (not bool(torch.isfinite(cc_low.m3.grad).all().item())) or float(cc_low.m3.grad.abs().max().item()) == 0.0:
            raise AssertionError(f"A6/A9 {dt_c} SegConjConv4SiLU default init had nonfinite or zero m3 grad")

    # 4. Exact FP64 Positive-Null Anchor + B7 Autocast/FP-Certs + B1 Reciprocal Secant + B2 Sound FP Certs + B3/B4/A8!
    attn_mod = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="anchor_exact",
        window_size=4, page_size=4, secant_rank=4, page_open_tol=None,
    ).double()
    x_a = torch.randn(2, 16, 32, dtype=torch.float64)
    doc_a = torch.tensor([[0] * 10 + [1] * 6, [0] * 16], dtype=torch.long)
    y_exact, cert_exact_a = attn_mod(x_a, doc_ids=doc_a, mode="exact")
    y_anchor, cert_anchor_a = attn_mod(x_a, doc_ids=doc_a, mode="anchor_exact")
    anchor_exact_err = float((y_exact - y_anchor).abs().max().item())
    _assert_finite_le(anchor_exact_err, 1.0e-13, "Positive-null anchor FP64 drift vs exact softmax")
    for lbl_c, cd_c in (("exact", cert_exact_a), ("anchor_exact", cert_anchor_a)):
        if float(cd_c["eps_r_analytical_max"]) != 0.0 or not bool(cd_c["all_certified"]):
            raise AssertionError(f"B7 {lbl_c} cert fields invalid: {cd_c}")
        if not (math.isfinite(float(cd_c["eps_r_fp_max"])) and float(cd_c["eps_r_fp_max"]) > 0.0):
            raise AssertionError(f"B7 {lbl_c} failed to report positive FP rounding enclosure: {cd_c}")

    # Explicit shift-invariance check for centered page covariance C'_c = C_c
    kp = torch.randn(8, 8, dtype=torch.float64)
    vp = torch.randn(8, 8, dtype=torch.float64)
    v_anc = torch.randn(8, dtype=torch.float64)
    cov_orig = (vp - vp.mean(0, keepdim=True)).T @ (kp - kp.mean(0, keepdim=True))
    vp_shift = vp - v_anc.unsqueeze(0)
    cov_shift = (vp_shift - vp_shift.mean(0, keepdim=True)).T @ (kp - kp.mean(0, keepdim=True))
    cov_shift_err = float((cov_orig - cov_shift).abs().max().item())
    _assert_finite_le(cov_shift_err, 1.0e-13, "Anchor page covariance shift-invariance drift")

    # B7: Anchor-exact cancellation (v=[1, 1e16]) + CPU FP16 autocast public exact/anchor_exact tests
    attn_1d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=2, secant_rank=1,
    ).double()
    q_b7 = torch.tensor([[[[0.0]], [[1.0]]]], dtype=torch.float64)
    k_b7 = torch.tensor([[[[0.0]], [[-100.0]]]], dtype=torch.float64)
    v_b7 = torch.tensor([[[[1.0]], [[1.0e16]]]], dtype=torch.float64)
    r_b7_anc, _ = attn_1d._compute_anchor_exact(q_b7, k_b7, v_b7, None)
    _assert_finite_le(abs(float(r_b7_anc[0, 1, 0, 0].item()) - 1.0), 1.0e-12, "B7 anchor_exact v=[1,1e16] cancellation")
    # CPU FP16 autocast public forward: v=[40000,40000,40000] & v=[40000,1,-40000] (zero scores)
    attn_b7_1d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=1, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="anchor_exact", window_size=1, page_size=2, secant_rank=0,
    )
    with torch.no_grad():
        attn_b7_1d.q_proj.weight.zero_()
        attn_b7_1d.k_proj.weight.zero_()
        attn_b7_1d.v_proj.weight.fill_(1.0)
        attn_b7_1d.o_proj.weight.fill_(1.0)
    x_40k_all = torch.tensor([[[40000.0], [40000.0], [40000.0]]], dtype=torch.float16)
    x_40k_can = torch.tensor([[[40000.0], [1.0], [-40000.0]]], dtype=torch.float16)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        _, tr_40k_ex = attn_b7_1d(x_40k_all, mode="exact", return_trace=True)
        _, tr_40k_an = attn_b7_1d(x_40k_all, mode="anchor_exact", return_trace=True)
        _, tr_can_ex = attn_b7_1d(x_40k_can, mode="exact", return_trace=True)
        _, tr_can_an = attn_b7_1d(x_40k_can, mode="anchor_exact", return_trace=True)
    for lbl_40, tr_40, tgt_40, tol_40 in (
        ("B7 autocast exact 40k", tr_40k_ex, 40000.0, 16.0),
        ("B7 autocast anchor 40k", tr_40k_an, 40000.0, 16.0),
        ("B7 autocast exact 40k/1/-40k", tr_can_ex, 1.0 / 3.0, 1.0e-3),
        ("B7 autocast anchor 40k/1/-40k", tr_can_an, 1.0 / 3.0, 1.0e-3),
    ):
        val_40 = float(tr_40["attn_out"][0, 2, 0, 0].float().item())
        _assert_finite_le(abs(val_40 - tgt_40), tol_40, lbl_40)
        _assert_finite_le(abs(val_40 - tgt_40), float(tr_40["cert"]["eps_r_max"]), f"{lbl_40} fp cert")
        if not bool(tr_40["cert"]["all_certified"]):
            raise AssertionError(f"{lbl_40} unexpectedly uncertified: {tr_40['cert']}")
    # CPU FP16 autocast score-formation counterexample: q_last=(128,1,0,0), k1=(128,1,0,0), k2=(128,-1,0,0)
    attn_b7_4d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="anchor_exact", window_size=1, page_size=1, secant_rank=0,
    )
    q_sc16 = torch.tensor([[[[128.0, 1.0, 0.0, 0.0]], [[128.0, 1.0, 0.0, 0.0]]]], dtype=torch.float16)
    k_sc16 = torch.tensor([[[[128.0, 1.0, 0.0, 0.0]], [[128.0, -1.0, 0.0, 0.0]]]], dtype=torch.float16)
    v_sc16 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float16)
    exact_b7_sc = math.e / (math.e + 1.0)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        r_sc16_an, cert_sc16_an = attn_b7_4d._compute_anchor_exact(q_sc16, k_sc16, v_sc16, None)
    _assert_finite_le(abs(float(r_sc16_an[0, 1, 0, 0].float().item()) - exact_b7_sc), 2.0e-3, "B7 autocast score 128")
    _assert_finite_le(
        abs(float(r_sc16_an[0, 1, 0, 0].double().item()) - exact_b7_sc),
        float(cert_sc16_an["eps_r_max"]),
        "B7 autocast score 128 fp cert",
    )

    # B1: Exact 1D symmetric-ball secant + reciprocal-scaled L=2^650 counterexample (no radius underflow!)
    q_b1 = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=torch.float64)
    k_b1 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    v_b1 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    r_b1_sec, cert_b1 = attn_1d._compute_paged_secant(q_b1, k_b1, v_b1, None)
    r_b1_ex, _ = attn_1d._compute_anchor_exact(q_b1, k_b1, v_b1, None)
    b1_ref_val = (math.e - math.exp(-1.0)) / (math.e + 1.0 + math.exp(-1.0))  # 0.5752103826044414
    secant_b1_err = abs(float(r_b1_sec[0, 2, 0, 0].item()) - b1_ref_val)
    _assert_finite_le(secant_b1_err, 1.0e-15, "B1 Lean symmetric-ball secant 1D exact identity")
    _assert_finite_le(float((r_b1_sec - r_b1_ex).norm(dim=-1).max().item()), float(cert_b1["eps_r_max"]), "B1 cert check")
    # B1 Reciprocal scaling: L = 2**650, q=[0,0,L], k=[-1/L, 1/L, 0], v=[-1,1,0], tol=1e-10
    big_l = 2.0 ** 650
    attn_b1_l = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant",
        window_size=1, page_size=2, secant_rank=1, page_open_tol=1.0e-10,
    ).double()
    q_b1l = torch.tensor([[[[0.0]], [[0.0]], [[big_l]]]], dtype=torch.float64)
    k_b1l = torch.tensor([[[[-1.0 / big_l]], [[1.0 / big_l]], [[0.0]]]], dtype=torch.float64)
    r_b1l, cert_b1l = attn_b1_l._compute_paged_secant(q_b1l, k_b1l, v_b1, None)
    b1l_err = abs(float(r_b1l[0, 2, 0, 0].item()) - b1_ref_val)
    _assert_finite_le(b1l_err, 1.0e-14, "B1 reciprocal L=2^650 secant exactness")
    _assert_finite_le(b1l_err, float(cert_b1l["eps_r_max"]), "B1 reciprocal L=2^650 cert soundness")
    if not (bool(cert_b1l["all_certified"]) and bool(cert_b1l["tol_satisfied"])):
        raise AssertionError(f"B1 reciprocal L=2^650 failed certification/tol: {cert_b1l}")

    # Independent Lean symmetric-ball secant reference across rank=0, 2, 4 + A8 ZERO SVD/svdvals at rank=0!
    q_ind = torch.randn(1, 7, 1, 4, dtype=torch.float64)
    k_ind = torch.randn(1, 7, 1, 4, dtype=torch.float64)
    v_ind = torch.randn(1, 7, 1, 4, dtype=torch.float64)
    secant_indep_ref_err = 0.0
    for rk_test in (0, 2, 4):
        am_rk = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=2, page_size=5, secant_rank=rk_test,
        ).double()
        if rk_test == 0:
            svd_calls = [0, 0]
            orig_svd, orig_svdvals = torch.linalg.svd, torch.linalg.svdvals
            def _cnt_svd(*args: Any, **kwargs: Any) -> Any:
                svd_calls[0] += 1
                return orig_svd(*args, **kwargs)
            def _cnt_svdvals(*args: Any, **kwargs: Any) -> Any:
                svd_calls[1] += 1
                return orig_svdvals(*args, **kwargs)
            torch.linalg.svd = _cnt_svd  # type: ignore[assignment]
            torch.linalg.svdvals = _cnt_svdvals  # type: ignore[assignment]
            try:
                r_rk, c_rk = am_rk._compute_paged_secant(q_ind, k_ind, v_ind, None)
            finally:
                torch.linalg.svd = orig_svd  # type: ignore[assignment]
                torch.linalg.svdvals = orig_svdvals  # type: ignore[assignment]
            if svd_calls != [0, 0]:
                raise AssertionError(f"A8 rank=0 invoked svd/svdvals: {svd_calls}")
        else:
            r_rk, c_rk = am_rk._compute_paged_secant(q_ind, k_ind, v_ind, None)
        qs_i = q_ind[0, 6, 0] / math.sqrt(4.0)
        kp_i, vp_i = k_ind[0, :5, 0], v_ind[0, :5, 0]
        kbar_i, vbar_i = kp_i.mean(0), vp_i.mean(0)
        dk_i, dv_i = kp_i - kbar_i, vp_i - vbar_i
        rc_i = float(_scaled_l2_norm(dk_i, dim=-1).max().item())
        mc_i = float(torch.dot(kbar_i, qs_i).item())
        dc_i = float(_scaled_l2_norm(qs_i, dim=-1).item()) * rc_i
        cov_i = dv_i.T @ dk_i
        if rk_test == 0:
            cov_rk = torch.zeros_like(cov_i)
        elif rk_test >= 4:
            cov_rk = cov_i
        else:
            uu, ss, vvh = torch.linalg.svd(cov_i, full_matrices=False)
            cov_rk = (uu[:, :rk_test] * ss[:rk_test]) @ vvh[:rk_test, :]
        s_loc = k_ind[0, 5:7, 0] @ qs_i
        m_i = max(float(s_loc.max().item()), mc_i + dc_i)
        w_loc = torch.exp(s_loc - m_i)
        uc_i = math.exp(mc_i - m_i) * math.cosh(dc_i)
        bc_i = math.exp(mc_i - m_i) * (1.0 if dc_i == 0.0 else math.sinh(dc_i) / dc_i)
        z_ref_i = float(w_loc.sum().item()) + 5.0 * uc_i
        n_ref_i = (w_loc.unsqueeze(-1) * v_ind[0, 5:7, 0]).sum(0) + uc_i * vp_i.sum(0) + bc_i * (cov_rk @ qs_i)
        y_ref_i = n_ref_i / z_ref_i
        secant_indep_ref_err = _max_err_nan_prop(secant_indep_ref_err, float((r_rk[0, 6, 0] - y_ref_i).abs().max().item()))
        r_ex_i, _ = am_rk._compute_anchor_exact(q_ind, k_ind, v_ind, None)
        per_q_err = _scaled_l2_norm(r_rk - r_ex_i, dim=-1)
        if not (
            bool(c_rk["all_certified"])
            and bool(torch.isfinite(per_q_err).all().item())
            and bool(torch.isfinite(c_rk["eps_r"]).all().item())
            and bool((per_q_err <= c_rk["eps_r"]).all().item())
        ):
            raise AssertionError(f"Per-query secant cert violated or uncertified for rank={rk_test}")
    _assert_finite_le(secant_indep_ref_err, 1.0e-13, "Independent Lean symmetric-ball secant reference mismatch")

    # B2: Exact-rational Counterexample A (1000/3), B (v=[1,1e16]), C (+-2^60), D (cast/nonfinite), E (1e200),
    #     B2.1 (v=1e-200), B2.2 (u=2^-420, w=2^-130), B2.2-v2 (u=2^-550, w=2^-550, dv*dk=2^-1100 underflow!),
    #     AND direct high-Delta (Delta_c = 40, 40.01, 100, 800)!
    # Counterexample A (exact Fraction(1000, 3) oracle — A9!):
    q_ca = torch.zeros((1, 3, 1, 1), dtype=torch.float64)
    v_ca = torch.tensor([[[[0.0]], [[0.0]], [[1000.0]]]], dtype=torch.float64)
    r_ca, cert_ca = attn_1d._compute_paged_secant(q_ca, q_ca, v_ca, None)
    err_ca = float(abs(Fraction.from_float(float(r_ca[0, 2, 0, 0].item())) - Fraction(1000, 3)))
    if not (err_ca > 0.0 and bool(cert_ca["all_certified"])):
        raise AssertionError(f"B2 Counterexample A rational error invalid: err={err_ca}, cert={cert_ca}")
    _assert_finite_le(err_ca, float(cert_ca["eps_r"][0, 2, 0].item()), "B2 Counterexample A (exact 1000/3)")

    # B2.1: Tiny value norm v=[[0,0],[0,0],[1e-200,0]], exact Fraction oracle, tol=1e-250
    attn_2d_b21 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=2,
        partial_rotary_factor=0.0, default_mode="paged_secant",
        window_size=1, page_size=2, secant_rank=0, page_open_tol=1.0e-250,
    ).double()
    q_b21 = torch.zeros((1, 3, 1, 2), dtype=torch.float64)
    v_b21 = torch.tensor([[[[0.0, 0.0]], [[0.0, 0.0]], [[1.0e-200, 0.0]]]], dtype=torch.float64)
    r_b21, cert_b21 = attn_2d_b21._compute_paged_secant(q_b21, q_b21, v_b21, None)
    err_b21 = float(abs(Fraction.from_float(float(r_b21[0, 2, 0, 0].item())) - Fraction.from_float(1.0e-200) / 3))
    if not (err_b21 > 0.0 and bool(cert_b21["all_certified"]) and (not bool(cert_b21["tol_satisfied"]))):
        raise AssertionError(f"B2.1 tiny v=1e-200 cert/tol flags invalid: err={err_b21}, cert={cert_b21}")
    _assert_finite_le(err_b21, float(cert_b21["eps_r"][0, 2, 0].item()), "B2.1 tiny v=1e-200 rational error <= cert")

    # B2.2 & B2.2-v2: Genuinely truncated rank-1 page with tiny covariance residual (u=2^-420,w=2^-130 AND u=w=2^-550!)
    for lbl_b22, u_22, w_22, q_22, tol_22 in (
        ("B2.2 u=2^-420,w=2^-130", 2.0 ** -420, 2.0 ** -130, 2.0 ** 401, 1.0e-50),
        ("B2.2-v2 u=w=2^-550", 2.0 ** -550, 2.0 ** -550, 2.0 ** 521, 1.0e-177),
    ):
        q_22t = torch.tensor(
            [[[[0.0, 0.0, 0.0, 0.0]] for _ in range(4)] + [[[0.0, q_22, 0.0, 0.0]]]], dtype=torch.float64
        )
        k_22t = torch.tensor(
            [[[[-u_22, 0.0, 0.0, 0.0]], [[u_22, 0.0, 0.0, 0.0]], [[0.0, -u_22, 0.0, 0.0]], [[0.0, u_22, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]],
            dtype=torch.float64,
        )
        v_22t = torch.tensor(
            [[[[-2.0 * w_22, 0.0, 0.0, 0.0]], [[2.0 * w_22, 0.0, 0.0, 0.0]], [[0.0, -w_22, 0.0, 0.0]], [[0.0, w_22, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]],
            dtype=torch.float64,
        )
        for need_g22 in (False, True):
            am_22_u = PositiveNullAnchorPagedAttentionV70(
                hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
                partial_rotary_factor=0.0, default_mode="paged_secant",
                window_size=1, page_size=4, secant_rank=1, page_open_tol=None,
            ).double()
            k_in22 = k_22t.clone().requires_grad_(need_g22)
            v_in22 = v_22t.clone().requires_grad_(need_g22)
            r_22_ex, _ = am_22_u._compute_anchor_exact(q_22t, k_22t, v_22t, None)
            r_22_sc, c_22_sc = am_22_u._compute_paged_secant(q_22t, k_in22, v_in22, None)
            err_22 = float(_scaled_l2_norm(r_22_sc[0, 4, 0].detach() - r_22_ex[0, 4, 0], dim=-1).item())
            if not (err_22 > 0.0 and bool(c_22_sc["all_certified"])):
                raise AssertionError(f"{lbl_b22} grad={need_g22} invalid err={err_22} cert={c_22_sc}")
            _assert_finite_le(err_22, float(c_22_sc["eps_r"][0, 4, 0].item()), f"{lbl_b22} grad={need_g22} unopened cert")
        am_22_open = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=1, page_size=4, secant_rank=1, page_open_tol=tol_22,
        ).double()
        r_22_op, c_22_op = am_22_open._compute_paged_secant(q_22t, k_22t, v_22t, None)
        r_22_ex_op, _ = am_22_open._compute_anchor_exact(q_22t, k_22t, v_22t, None)
        err_22_op = float(_scaled_l2_norm(r_22_op[0, 4, 0] - r_22_ex_op[0, 4, 0], dim=-1).item())
        _assert_finite_le(err_22_op, float(c_22_op["eps_r"][0, 4, 0].item()), f"{lbl_b22} adaptive opened cert")
        if int(c_22_op["opened_pages"]) == 0 or (not bool(c_22_op["tol_satisfied"])):
            raise AssertionError(f"{lbl_b22} failed to open page under tol={tol_22}: {c_22_op}")

    # B2, B7 & B9 under CPU flush-denormal mode (preserving and restoring caller's prior flush state!):
    prior_flush = float(torch.tensor([0x00400000], dtype=torch.int32).view(torch.float32).double().item()) == 0.0
    torch.set_flush_denormal(True)
    try:
        # B2: Flushed query scaling (q_last = 2^-1022, d=4 -> q/2 flushes to 0) MUST fail closed!
        am_fd_b2 = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=1, page_size=1, secant_rank=0, page_open_tol=2.0e-14,
        ).double()
        q_fd2 = torch.tensor([[[[0.0, 0.0, 0.0, 0.0]], [[2.0 ** -1022] * 4]]], dtype=torch.float64)
        k_fd2 = torch.tensor([[[[2.0 ** 979, 0.0, 0.0, 0.0]], [[-(2.0 ** 979), 0.0, 0.0, 0.0]]]], dtype=torch.float64)
        v_fd2 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0, 0.0]]]], dtype=torch.float64)
        _, cert_fd2 = am_fd_b2._compute_paged_secant(q_fd2, k_fd2, v_fd2, None)
        if (not math.isinf(float(cert_fd2["eps_r_max"]))) or bool(cert_fd2["all_certified"]) or bool(cert_fd2["tol_satisfied"]):
            raise AssertionError(f"B2 flush-denormal query scaling did not fail closed: {cert_fd2}")

        # B2 stored subnormal: FP32 v = 2^-127 (0x00400000) under flush_denormal(True) MUST fail closed!
        am_fd_b2_sub = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=1, page_size=1, secant_rank=0, page_open_tol=1.0e-40,
        )
        v_sub32 = torch.zeros((1, 4, 1, 4), dtype=torch.int32)
        v_sub32[0, 2:, 0, :] = 0x00400000  # exact IEEE-754 FP32 2^-127 subnormal bit pattern
        v_sub32_f = v_sub32.view(torch.float32)
        z_sub32 = torch.zeros((1, 4, 1, 4), dtype=torch.float32)
        _, cert_sub32 = am_fd_b2_sub._compute_paged_secant(z_sub32, z_sub32, v_sub32_f, None)
        if (not math.isinf(float(cert_sub32["eps_r_max"]))) or bool(cert_sub32["all_certified"]) or bool(cert_sub32["tol_satisfied"]):
            raise AssertionError(f"B2 stored FP32 subnormal v=2^-127 did not fail closed: {cert_sub32}")

        # B2 destination-subnormal cast (normal v=2^-126 -> y=2^-127 in FP32/BF16) under both worker-flush orders!
        for warm_fl, run_fl in ((False, True), (True, False)):
            torch.set_flush_denormal(warm_fl)
            _ = torch.ones((64, 64), dtype=torch.float32) @ torch.ones((64, 64), dtype=torch.float32)
            torch.set_flush_denormal(run_fl)
            for dt_ds in (torch.float32, torch.bfloat16):
                am_ds = PositiveNullAnchorPagedAttentionV70(
                    hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=64,
                    partial_rotary_factor=0.0, default_mode="paged_secant",
                    window_size=1, page_size=1, secant_rank=0, page_open_tol=1.0e-35,
                ).to(dt_ds)
                z_ds = torch.zeros((2, 2, 1, 64), dtype=dt_ds)
                v_ds = torch.zeros((2, 2, 1, 64), dtype=dt_ds)
                v_ds[:, 0, 0, :] = 2.0 ** -126  # exact normal FP32/BF16 -> mean at t=1 is 2^-127 (subnormal!)
                _, cert_ds = am_ds._compute_paged_secant(z_ds, z_ds, v_ds, None)
                if (
                    (not math.isinf(float(cert_ds["eps_r_max"])))
                    or bool(cert_ds["all_certified"])
                    or bool(cert_ds["tol_satisfied"])
                ):
                    raise AssertionError(
                        f"B2 destination-subnormal cast ({dt_ds}, warm={warm_fl}->run={run_fl}) did not fail closed: {cert_ds}"
                    )
        torch.set_flush_denormal(True)

        # B7: Flushed exact/anchor_exact dot-product bound (d=64, q_last=2^-1020, A=1.5*2^1023, B=1.5*2^976)
        am_fd_b7 = PositiveNullAnchorPagedAttentionV70(
            hidden_size=64, num_q_heads=1, num_kv_heads=1, head_dim=64,
            partial_rotary_factor=0.0, default_mode="anchor_exact",
        ).double()
        q_fd7 = torch.zeros((1, 2, 1, 64), dtype=torch.float64)
        q_fd7[0, 1, 0, :] = 2.0 ** -1020
        a_fd7, b_fd7 = 1.5 * (2.0 ** 1023), 1.5 * (2.0 ** 976)
        k_fd7 = torch.zeros((1, 2, 1, 64), dtype=torch.float64)
        k_fd7[0, 0, 0, :32] = a_fd7
        k_fd7[0, 0, 0, 32:] = b_fd7
        k_fd7[0, 1, 0, :32] = b_fd7
        k_fd7[0, 1, 0, 32:] = a_fd7
        v_fd7 = torch.zeros((1, 2, 1, 64), dtype=torch.float64)
        v_fd7[0, 0, 0, 0] = 1.0
        v_fd7[0, 1, 0, 0] = -1.0
        r_fd7_an, c_fd7_an = am_fd_b7._compute_anchor_exact(q_fd7, k_fd7, v_fd7, None)
        err_fd7_an = float(_scaled_l2_norm(r_fd7_an[0, 1, 0], dim=-1).item())
        _assert_finite_le(err_fd7_an, float(c_fd7_an["eps_r_max"]), "B7 flush-denormal anchor_exact fp cert")
        # Also check exact mode via _exact_attn_fp_bound
        qh_7 = q_fd7.permute(0, 2, 1, 3)
        kh_7 = k_fd7.permute(0, 2, 1, 3)
        vh_7 = v_fd7.permute(0, 2, 1, 3)
        val_7 = torch.tril(torch.ones((2, 2), dtype=torch.bool)).view(1, 1, 2, 2)
        sc_7 = (torch.matmul(qh_7, kh_7.transpose(-1, -2)) * (1.0 / 8.0)).masked_fill(~val_7, float("-inf"))
        out_7 = torch.matmul(torch.softmax(sc_7, dim=-1), vh_7)
        eps_7_ex, ok_7_ex = _exact_attn_fp_bound(qh_7, kh_7, vh_7, val_7, out_7, out_7, torch.float64)
        err_fd7_ex = float(_scaled_l2_norm(out_7[0, 0, 1], dim=-1).item())
        if not ok_7_ex:
            raise AssertionError("B7 flush-denormal exact mode unexpectedly uncertified")
        _assert_finite_le(err_fd7_ex, eps_7_ex, "B7 flush-denormal exact fp cert")

        # B7 stored subnormal: FP32 & BF16 stored q=2^-127 with large k MUST fail closed in both anchor_exact & exact!
        for lbl_q7, q_sub_bits, q_dt in (
            ("FP32 2^-127", torch.tensor([[[[0x00400000]]]], dtype=torch.int32).view(torch.float32), torch.float32),
            ("BF16 2^-127", torch.tensor([[[[0x0040]]]], dtype=torch.int16).view(torch.bfloat16), torch.bfloat16),
        ):
            q_sub7 = torch.cat([torch.zeros((1, 1, 1, 1), dtype=q_dt), q_sub_bits], dim=1)
            k_sub7 = torch.tensor([[[[8.0e37]], [[-8.0e37]]]], dtype=q_dt)
            v_sub7 = torch.tensor([[[[1.0]], [[-1.0]]]], dtype=q_dt)
            am_sub7 = PositiveNullAnchorPagedAttentionV70(
                hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
                partial_rotary_factor=0.0, default_mode="anchor_exact",
            ).to(q_dt)
            _, c_sub7_an = am_sub7._compute_anchor_exact(q_sub7, k_sub7, v_sub7, None)
            if (not math.isinf(float(c_sub7_an["eps_r_max"]))) or bool(c_sub7_an["all_certified"]):
                raise AssertionError(f"B7 stored subnormal {lbl_q7} anchor_exact did not fail closed: {c_sub7_an}")
            qh_s7 = q_sub7.permute(0, 2, 1, 3).float()
            kh_s7 = k_sub7.permute(0, 2, 1, 3).float()
            vh_s7 = v_sub7.permute(0, 2, 1, 3).float()
            out_s7 = torch.zeros_like(vh_s7)
            eps_s7_ex, ok_s7_ex = _exact_attn_fp_bound(
                qh_s7, kh_s7, vh_s7, val_7, out_s7, out_s7.to(q_dt), torch.float32,
                q_src=q_sub7, k_src=k_sub7, v_src=v_sub7,
            )
            if (not math.isinf(eps_s7_ex)) or ok_s7_ex:
                raise AssertionError(f"B7 stored subnormal {lbl_q7} exact did not fail closed: {eps_s7_ex}, {ok_s7_ex}")

        # B9 stored subnormal: FP32 2^-127, BF16 2^-127, FP64 2^-1023 standard gains MUST raise ValueError under flushing!
        for lbl_b9s, bits_b9s, dt_b9s in (
            ("FP32 2^-127", torch.full((4,), 0x00400000, dtype=torch.int32).view(torch.float32), torch.float32),
            ("BF16 2^-127", torch.full((4,), 0x0040, dtype=torch.int16).view(torch.bfloat16), torch.bfloat16),
            ("FP64 2^-1023", torch.full((4,), 0x0008000000000000, dtype=torch.int64).view(torch.float64), torch.float64),
        ):
            rn_sub = RMSNormV70(4, unit_offset=False).to(dt_b9s)
            with torch.no_grad():
                rn_sub.weight.copy_(bits_b9s)
            _assert_raises(ValueError, lambda m_s=rn_sub: _export_hf_rmsnorm_weight(m_s), f"B9 stored subnormal {lbl_b9s}")
    finally:
        torch.set_flush_denormal(prior_flush)

    # Counterexample B: q=[0,1], k=[0,-100], v=[1, 1e16], W=1, P=1
    attn_1d_p1 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=1, secant_rank=1,
    ).double()
    r_cb, cert_cb = attn_1d_p1._compute_paged_secant(q_b7, k_b7, v_b7, None)
    err_cb = abs(float(r_cb[0, 1, 0, 0].item()) - 1.0)
    _assert_finite_le(err_cb, 1.0e-12, "B2 Counterexample B output accuracy")
    _assert_finite_le(err_cb, float(cert_cb["eps_r"][0, 1, 0].item()), "B2 Counterexample B cert soundness")

    # Counterexample C: head_dim=4, q=(+-2^60, 2, 0, 0), k1=(1,1,0,0), k2=(1,0,0,0), v1=(1,0,0,0), v2=(0,0,0,0)
    attn_4d = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=1, secant_rank=0,
    ).double()
    exact_cc = math.e / (math.e + 1.0)  # 0.7310585786300049
    for sign_c in (1.0, -1.0):
        for dt_cc in (torch.float64, torch.float32, torch.bfloat16):
            q_cc = torch.tensor([[[[0.0, 0.0, 0.0, 0.0]], [[sign_c * (2.0 ** 60), 2.0, 0.0, 0.0]]]], dtype=dt_cc)
            k_cc = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]]], dtype=dt_cc)
            v_cc = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=dt_cc)
            r_cc, cert_cc = attn_4d._compute_paged_secant(q_cc, k_cc, v_cc, None)
            err_cc = abs(float(r_cc[0, 1, 0, 0].double().item()) - exact_cc)
            _assert_finite_le(err_cc, float(cert_cc["eps_r"][0, 1, 0].item()), f"B2 Counterexample C sign={sign_c} {dt_cc}")

    # Counterexample D: k=[3,-3,0], v=[0.75*finfo.max, -0.75*finfo.max, 0], rank=1 across FP32, BF16, FP16
    for dt_cd in (torch.float32, torch.bfloat16, torch.float16):
        mx_cd = 0.75 * float(torch.finfo(dt_cd).max)
        q_cd = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=dt_cd)
        k_cd = torch.tensor([[[[3.0]], [[-3.0]], [[0.0]]]], dtype=dt_cd)
        v_cd = torch.tensor([[[[mx_cd]], [[-mx_cd]], [[0.0]]]], dtype=dt_cd)
        r_cd, cert_cd = attn_1d._compute_paged_secant(q_cd, k_cd, v_cd, None)
        r_cd_ex, _ = attn_1d._compute_anchor_exact(q_cd.double(), k_cd.double(), v_cd.double(), None)
        if not (bool(torch.isfinite(r_cd).all().item()) and bool(cert_cd["all_certified"])):
            raise AssertionError(f"B2 Counterexample D {dt_cd} unexpectedly overflowed under symmetric-ball secant")
        err_cd = float(_scaled_l2_norm(r_cd.double() - r_cd_ex, dim=-1).max().item())
        _assert_finite_le(err_cd, float(cert_cd["eps_r_max"]), f"B2 Counterexample D {dt_cd} cert")
    v_inf_bad = torch.tensor([[[[float("inf")]], [[0.0]]]], dtype=torch.float16)
    _, cert_inf_bad = attn_1d_p1._compute_paged_secant(
        torch.zeros((1, 2, 1, 1), dtype=torch.float16),
        torch.zeros((1, 2, 1, 1), dtype=torch.float16),
        v_inf_bad,
        None,
    )
    if (not math.isinf(float(cert_inf_bad["eps_r_max"]))) or bool(cert_inf_bad["all_certified"]):
        raise AssertionError("B2 nonfinite input did not fail closed to eps_r_max=+inf")

    # Counterexample E: q=k=[0, 1e200], v=[1, 0] -> score overflows -> eps_r_max MUST be +inf, NOT 1e-14!
    q_ce = torch.tensor([[[[0.0]], [[1.0e200]]]], dtype=torch.float64)
    v_ce = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64)
    _, cert_ce = attn_1d_p1._compute_paged_secant(q_ce, q_ce, v_ce, None)
    if (not math.isinf(float(cert_ce["eps_r_max"]))) or bool(cert_ce["all_certified"]):
        raise AssertionError(f"B2 Counterexample E failed to fail closed: cert={cert_ce}")

    # Direct high-Delta regime (Delta_c = 40, 40.01, 100, 800, bypassing q_norm/k_norm!)
    secant_high_delta_err = 0.0
    secant_high_delta_cert = 0.0
    for d_val in (40.0, 40.01, 100.0, 800.0):
        q_hd = torch.tensor([[[[0.0]], [[0.0]], [[d_val]]]], dtype=torch.float64)
        k_hd = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
        v_hd = torch.tensor([[[[-2.0]], [[3.0]], [[0.5]]]], dtype=torch.float64)
        r_hd_s, cert_hd = attn_1d._compute_paged_secant(q_hd, k_hd, v_hd, None)
        r_hd_e, _ = attn_1d._compute_anchor_exact(q_hd, k_hd, v_hd, None)
        err_hd = float(_scaled_l2_norm(r_hd_s - r_hd_e, dim=-1).max().item())
        _assert_finite_le(err_hd, float(cert_hd["eps_r_max"]), f"High-Delta={d_val} secant cert")
        secant_high_delta_err = _max_err_nan_prop(secant_high_delta_err, err_hd)
        secant_high_delta_cert = _max_err_nan_prop(secant_high_delta_cert, float(cert_hd["eps_r_max"]))

    # Standard + adaptive page-opening checks on full PositiveNullAnchorPagedAttentionV70
    y_sec, sec_tr = attn_mod(x_a, doc_ids=doc_a, mode="paged_secant", return_trace=True)
    _, ex_tr = attn_mod(x_a, doc_ids=doc_a, mode="exact", return_trace=True)
    actual_r_err = float(_scaled_l2_norm(ex_tr["attn_out"] - sec_tr["attn_out"], dim=-1).max().item())
    cert_eps_r = float(sec_tr["cert"]["eps_r_max"])
    _assert_finite_le(actual_r_err, cert_eps_r, "Secant page certificate violated")
    attn_open = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=0.1,
    ).double()
    attn_open.load_state_dict(attn_mod.state_dict())
    _, open_tr = attn_open(x_a, doc_ids=doc_a, mode="paged_secant", return_trace=True)
    open_err = float(_scaled_l2_norm(ex_tr["attn_out"] - open_tr["attn_out"], dim=-1).max().item())
    _assert_finite_le(open_err, float(open_tr["cert"]["eps_r_max"]), "Adaptive page opening cert")
    if int(open_tr["cert"]["opened_pages"]) == 0 or (not bool(open_tr["cert"]["tol_satisfied"])):
        raise AssertionError(f"Adaptive page opening failed: cert={open_tr['cert']}")

    # B3: Singleton-page paged_secant gradient matches BOTH analytical derivative AND actual central FD (A9!)
    attn_b3 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=1, secant_rank=0,
    ).double()
    q_b3 = torch.tensor([[[[0.0]], [[1.0]]]], dtype=torch.float64, requires_grad=True)
    k_b3 = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64, requires_grad=True)
    v_b3 = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64)
    r_b3, _ = attn_b3._compute_paged_secant(q_b3, k_b3, v_b3, None)
    r_b3[0, 1, 0, 0].backward()
    expected_dq = math.exp(-1.0) / ((1.0 + math.exp(-1.0)) ** 2)  # sigmoid'(1) = 0.19661193324148185
    h_fd = 1.0e-5
    with torch.no_grad():
        rp_q, _ = attn_b3._compute_paged_secant(
            torch.tensor([[[[0.0]], [[1.0 + h_fd]]]], dtype=torch.float64), k_b3.detach(), v_b3, None
        )
        rm_q, _ = attn_b3._compute_paged_secant(
            torch.tensor([[[[0.0]], [[1.0 - h_fd]]]], dtype=torch.float64), k_b3.detach(), v_b3, None
        )
        fd_dq = float((rp_q[0, 1, 0, 0] - rm_q[0, 1, 0, 0]).item()) / (2.0 * h_fd)
        rp_k, _ = attn_b3._compute_paged_secant(
            q_b3.detach(), torch.tensor([[[[1.0 + h_fd]], [[0.0]]]], dtype=torch.float64), v_b3, None
        )
        rm_k, _ = attn_b3._compute_paged_secant(
            q_b3.detach(), torch.tensor([[[[1.0 - h_fd]], [[0.0]]]], dtype=torch.float64), v_b3, None
        )
        fd_dk = float((rp_k[0, 1, 0, 0] - rm_k[0, 1, 0, 0]).item()) / (2.0 * h_fd)
    _assert_finite_le(abs(float(q_b3.grad[0, 1, 0, 0].item()) - expected_dq), 1.0e-12, "B3 singleton q grad analytical")
    _assert_finite_le(abs(float(k_b3.grad[0, 0, 0, 0].item()) - expected_dq), 1.0e-12, "B3 singleton k grad analytical")
    _assert_finite_le(abs(float(q_b3.grad[0, 1, 0, 0].item()) - fd_dq), 1.0e-9, "B3 singleton q grad central FD")
    _assert_finite_le(abs(float(k_b3.grad[0, 0, 0, 0].item()) - fd_dk), 1.0e-9, "B3 singleton k grad central FD")
    # B3 full-rank zero-covariance pages: constant-k (d/dk[0] == -1/3) & constant-v (d/dv[0] == 0.09003057317)!
    am_b3_fr = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=2, secant_rank=1,
    ).double()
    q_fr1 = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=torch.float64)
    k_fr1 = torch.tensor([[[[0.0]], [[0.0]], [[0.0]]]], dtype=torch.float64, requires_grad=True)
    v_fr1 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    r_fr1, _ = am_b3_fr._compute_paged_secant(q_fr1, k_fr1, v_fr1, None)
    r_fr1[0, 2, 0, 0].backward()
    _assert_finite_le(abs(float(k_fr1.grad[0, 0, 0, 0].item()) - (-1.0 / 3.0)), 1.0e-12, "B3 full-rank zero-k d/dk[0]")
    k_fr2 = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    v_fr2 = torch.tensor([[[[1.0]], [[1.0]], [[0.0]]]], dtype=torch.float64, requires_grad=True)
    r_fr2, _ = am_b3_fr._compute_paged_secant(q_fr1, k_fr2, v_fr2, None)
    r_fr2[0, 2, 0, 0].backward()
    exp_dv0 = (math.cosh(1.0) - math.sinh(1.0)) / (1.0 + 2.0 * math.cosh(1.0))  # 0.09003057317038049
    _assert_finite_le(abs(float(v_fr2.grad[0, 0, 0, 0].item()) - exp_dv0), 1.0e-12, "B3 full-rank zero-v d/dv[0]")

    # B4: Genuinely truncated repeated/zero singular values (page_size=4, head_dim=4, rank=1 < min(4,3)=3 -> svd_proj!)
    for lbl_b4, k_b4_base, v_b4_base in (
        ("constant-zero-sv", torch.ones((1, 5, 1, 4), dtype=torch.float64), torch.ones((1, 5, 1, 4), dtype=torch.float64)),
        (
            "repeated-nonzero-sv",
            torch.tensor(
                [[[[-1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [[0.0, -1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[0.2, 0.3, 0.0, 0.0]]]],
                dtype=torch.float64,
            ),
            torch.tensor(
                [[[[-1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [[0.0, -1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[0.5, -0.5, 0.0, 0.0]]]],
                dtype=torch.float64,
            ),
        ),
    ):
        for rk_b4 in (1, 2, 4):
            am_b4 = PositiveNullAnchorPagedAttentionV70(
                hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
                partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=4, secant_rank=rk_b4,
            ).double()
            q_c4 = torch.ones((1, 5, 1, 4), dtype=torch.float64, requires_grad=True)
            k_c4 = k_b4_base.clone().requires_grad_(True)
            v_c4 = v_b4_base.clone().requires_grad_(True)
            r_c4, _ = am_b4._compute_paged_secant(q_c4, k_c4, v_c4, None)
            r_c4.sum().backward()
            for nm_g, ten_g in (("q", q_c4.grad), ("k", k_c4.grad), ("v", v_c4.grad)):
                if ten_g is None or not bool(torch.isfinite(ten_g).all().item()):
                    raise AssertionError(f"B4 {lbl_b4} rank={rk_b4} nonfinite {nm_g}.grad")
            if lbl_b4 == "constant-zero-sv":
                x_const = torch.ones((1, 5, 4), dtype=torch.float64, requires_grad=True)
                y_const, _ = am_b4(x_const, mode="paged_secant")
                y_const.sum().backward()
                for pn, pp in am_b4.named_parameters():
                    if pp.grad is None or not bool(torch.isfinite(pp.grad).all().item()):
                        raise AssertionError(f"B4 public forward constant input nonfinite grad on {pn}")

    # 5. Exact FP64 Oscillatory RoPE BIBO + B10 (zero pole, BF16, FP32 overflow, FP64 underflow, aliased set_poles!)
    osc = OscillatoryRoPEScanV70(4, init_rho=0.8).double()
    v_osc = torch.randn(2, 16, 4, dtype=torch.float64)
    r_osc = osc(v_osc)
    rho_v = osc.rho()
    th_v = osc.theta
    b_v = osc.b
    r_closed = torch.zeros_like(r_osc)
    for t in range(16):
        acc = torch.zeros((2, 4, 2), dtype=torch.float64)
        for j in range(t + 1):
            ang = float(j) * th_v
            c_a, s_a = torch.cos(ang), torch.sin(ang)
            rb_x = b_v[:, 0] * c_a - b_v[:, 1] * s_a
            rb_y = b_v[:, 0] * s_a + b_v[:, 1] * c_a
            rb = torch.stack((rb_x, rb_y), dim=-1).unsqueeze(0)
            acc = acc + (rho_v ** j).view(1, 4, 1) * v_osc[:, t - j].unsqueeze(-1) * rb
        r_closed[:, t] = acc
    osc_conv_err = float((r_osc - r_closed).abs().max().item())
    v_inf = float(v_osc.abs().max().item())
    bibo_ub = osc.bibo_gain_bound(v_inf)
    r_norms = _scaled_l2_norm(r_osc, dim=-1).amax(dim=(0, 1))
    _assert_finite_le(osc_conv_err, 1.0e-13, "OscillatoryRoPEScanV70 convolution identity")
    if not (
        bool(torch.isfinite(r_norms).all().item())
        and bool(torch.isfinite(bibo_ub).all().item())
        and bool((r_norms <= bibo_ub + 1.0e-12).all().item())
    ):
        raise AssertionError(f"OscillatoryRoPEScanV70 BIBO bound violated or nonfinite: {r_norms} vs {bibo_ub}")
    # B10 checks: exact zero pole, BF16 contraction, FP16 numerical BIBO, B10.1 FP32 overflow, B10.2 FP64 underflow, B10.3 aliased b.T
    osc_zero = OscillatoryRoPEScanV70(2, init_rho=0.0).double()
    if float(osc_zero.rho().abs().max().item()) != 0.0:
        raise AssertionError(f"B10 init_rho=0 not exact 0.0: {osc_zero.rho()}")
    osc_zero.set_poles(torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64), torch.ones(2, 2, dtype=torch.float64))
    if float(osc_zero.rho().abs().max().item()) != 0.0:
        raise AssertionError(f"B10 set_poles(rho=0) not exact 0.0: {osc_zero.rho()}")
    osc_bf16 = OscillatoryRoPEScanV70(2, init_rho=0.998).bfloat16()
    if not (bool((osc_bf16.rho() < 1.0).all().item()) and bool(torch.isfinite(osc_bf16.bibo_gain_bound(1.0)).all().item())):
        raise AssertionError(f"B10 BF16 init_rho=0.998 lost contraction: rho={osc_bf16.rho()}")
    osc_fp16 = OscillatoryRoPEScanV70(1, init_rho=0.1).half()
    osc_fp16.set_poles(torch.tensor([0.1]), torch.tensor([0.0]), torch.tensor([[1.0, 0.0]]))
    r_osc16 = osc_fp16(torch.ones((1, 20, 1), dtype=torch.float16))
    obs16 = float(_scaled_l2_norm(r_osc16.double(), dim=-1).max().item())
    num_ub16 = float(osc_fp16.numerical_bibo_bound(1.0, exec_dtype=torch.float16).max().item())
    _assert_finite_le(obs16, num_ub16, "B10 FP16 numerical BIBO bound")
    # B10.1: FP32 work_dtype overflow (b=(2^70, 0), v_max=2^60 -> actual inf => numerical_bibo_bound MUST be +inf!)
    osc_b101 = OscillatoryRoPEScanV70(1, init_rho=0.0)
    osc_b101.set_poles(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([[2.0 ** 70, 0.0]]))
    ub_b101 = float(osc_b101.numerical_bibo_bound(2.0 ** 60, exec_dtype=torch.float32)[0].item())
    if not math.isinf(ub_b101):
        raise AssertionError(f"B10.1 FP32 overflow received finite numerical_bibo_bound={ub_b101}")
    # B10.2: FP64 underflow-prone b=(2^-650, 0), v=2^650 -> actual norm 1.0, analytical=1.0, numerical >= 1.0!
    osc_b102 = OscillatoryRoPEScanV70(1, init_rho=0.0).double()
    osc_b102.set_poles(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([[2.0 ** -650, 0.0]], dtype=torch.float64),
    )
    r_b102 = osc_b102(torch.full((1, 2, 1), 2.0 ** 650, dtype=torch.float64))
    obs_b102 = float(_scaled_l2_norm(r_b102, dim=-1).max().item())
    an_b102 = float(osc_b102.bibo_gain_bound(2.0 ** 650, exec_dtype=torch.float64)[0].item())
    num_b102 = float(osc_b102.numerical_bibo_bound(2.0 ** 650, exec_dtype=torch.float64)[0].item())
    _assert_finite_le(abs(an_b102 - 1.0), 1.0e-14, "B10.2 FP64 analytical BIBO b=2^-650")
    _assert_finite_le(obs_b102, num_b102, "B10.2 FP64 numerical BIBO b=2^-650")
    # B10.3: Aliased set_poles with b=osc.b.T succeeds cleanly without partial commit!
    osc_b103 = OscillatoryRoPEScanV70(2, init_rho=0.5)
    with torch.no_grad():
        osc_b103.b.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    b_t_exp = osc_b103.b.detach().T.clone()
    osc_b103.set_poles(torch.tensor([0.2, 0.3]), torch.tensor([0.4, 0.5]), osc_b103.b.T)
    if not torch.equal(osc_b103.b, b_t_exp):
        raise AssertionError("B10.3 aliased set_poles(b=osc.b.T) failed")
    # B10.4: FP64 theta=2^130 overflows FP32/BF16 execution rotation -> numerical_bibo_bound MUST be +inf!
    osc_b104 = OscillatoryRoPEScanV70(1, init_rho=0.5).double()
    osc_b104.set_poles(
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([2.0 ** 130], dtype=torch.float64),
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
    )
    for dt_th in (torch.float32, torch.bfloat16):
        ub_th = float(osc_b104.numerical_bibo_bound(1.0, exec_dtype=dt_th)[0].item())
        if not math.isinf(ub_th):
            raise AssertionError(f"B10.4 theta=2^130 in {dt_th} received finite numerical_bibo_bound={ub_th}")
    _assert_raises(
        ValueError,
        lambda: osc_zero.set_poles(torch.tensor([float("nan"), 0.0]), torch.zeros(2), torch.ones(2, 2)),
        "B10 NaN pole rejection",
    )
    _assert_raises(ValueError, lambda: osc_zero.bibo_gain_bound(-1.0), "B10 negative v_max rejection")
    _assert_raises(ValueError, lambda: osc_zero.bibo_gain_bound(float("nan")), "B10 NaN v_max rejection")

    # 6. Exact FP64 Reversible Multi-Stage SwiGLU Rail Inversion + B12 FP16 40000 overflow check
    rail_ffn = AlternatingRailSwiGLUV70(32, 64, n_stages=3, gain_free=True).double()
    u0 = torch.randn(2, 6, 32, dtype=torch.float64)
    v0 = torch.randn(2, 6, 32, dtype=torch.float64)
    u_out, v_out = rail_ffn.forward_rails(u0, v0)
    u_rec, v_rec = rail_ffn.inverse(u_out, v_out)
    rail_inv_err = _max_err_nan_prop(float((u0 - u_rec).abs().max().item()), float((v0 - v_rec).abs().max().item()))
    _assert_finite_le(rail_inv_err, 1.0e-13, "AlternatingRailSwiGLUV70 inversion error")
    rail_fp16 = AlternatingRailSwiGLUV70(4, 8, n_stages=2, gain_free=True).half()
    with torch.no_grad():
        for stg in rail_fp16.stages:
            stg.down_proj.weight.zero_()
    y_rail16 = rail_fp16(torch.full((1, 2, 4), 40000.0, dtype=torch.float16))
    _assert_finite_le(float((y_rail16.float() - 40000.0).abs().max().item()), 1.0, "B12 FP16 rail 40000 overflow")

    # 7. Exact Width-Reduction RMSNorm Identity + B12 FP32 1e20 + B8 BF16 1+0.001 & Mixed-Precision RMSNormGatedV70
    d_t_w, d_s_w = 16, 8
    eps_t_w, eps_s_w = 1.0e-6, 1.0e-6
    q_orth, _ = torch.linalg.qr(torch.randn(d_t_w, d_t_w, dtype=torch.float64))
    u_iso = q_orth[:, :d_s_w]
    y_sub = torch.randn(4, d_s_w, dtype=torch.float64)
    x_ret = y_sub @ u_iso.T
    lam = math.sqrt((d_s_w * eps_s_w) / (d_t_w * eps_t_w))
    lhs_rn = rms_norm_v70(lam * (x_ret @ u_iso), eps=eps_s_w)
    rhs_rn = math.sqrt(d_s_w / d_t_w) * (rms_norm_v70(x_ret, eps=eps_t_w) @ u_iso)
    width_rn_err = float((lhs_rn - rhs_rn).abs().max().item())
    _assert_finite_le(width_rn_err, 1.0e-13, "RMSNorm width-reduction transport identity drift")
    y_1e20 = rms_norm_v70(torch.tensor([[1.0e20]], dtype=torch.float32), eps=1.0e-6)
    _assert_finite_le(abs(float(y_1e20.item()) - 1.0), 1.0e-5, "B12 rms_norm_v70 FP32 1e20 overflow")
    w_bf16 = torch.tensor([0.001], dtype=torch.bfloat16)
    g_bf16 = _resolve_norm_gain(w_bf16, unit_offset=True)
    _assert_finite_le(abs(float(g_bf16.item()) - (1.0 + float(w_bf16.float().item()))), 1.0e-7, "B8 BF16 1+0.001 gain")
    if float(g_bf16.item()) == 1.0:
        raise AssertionError("B8 BF16 1+0.001 collapsed to 1.0")
    rn_g = RMSNormGatedV70(4).to(torch.bfloat16)
    xg_b = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    zg_b = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    yg_b = rn_g(xg_b, zg_b)
    hg_ref = (xg_b.float() * torch.rsqrt(xg_b.float().pow(2).mean(-1, keepdim=True) + 1.0e-6)).to(torch.bfloat16)
    hg_ref = (rn_g.weight * hg_ref * F.silu(zg_b.float())).to(torch.bfloat16)
    if not torch.equal(yg_b, hg_ref):
        raise AssertionError("B8 RMSNormGatedV70 BF16 cast order mismatch vs HF Qwen3_5RMSNormGated")
    # B8 mixed-precision: FP32 weight=50000 with FP16 x=[1,0], z=[0.5,0.5] -> finite ~22000 (NOT inf!)
    rn_g_mix = RMSNormGatedV70(2)  # FP32 weight!
    with torch.no_grad():
        rn_g_mix.weight.fill_(50000.0)
    yg_mix = rn_g_mix(
        torch.tensor([[1.0, 0.0]], dtype=torch.float16),
        torch.tensor([[0.5, 0.5]], dtype=torch.float16),
    )
    _assert_finite_le(abs(float(yg_mix[0, 0].float().item()) - 22000.0), 256.0, "B8 mixed-precision RMSNormGatedV70")

    # 8. Forward/Backward Finiteness, Parameter Budgets & Traces for Teacher + Student (including paged_secant backward!)
    t_cfg = planted_128_teacher_config()
    teacher = QwenHybridTeacher(t_cfg)
    s_cfg = ChordV70Config(
        vocab_size=t_cfg.vocab_size,
        hidden_size=64,
        n_macro_blocks=t_cfg.n_macro_blocks,
        delta_per_macro=t_cfg.delta_per_macro,
        ffn_size=128,
        delta_num_k_heads=4,
        delta_num_v_heads=4,
        delta_head_k_dim=(10, 12),
        delta_head_v_dim=(16, 16),
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=16,
        use_clos3=True,
        clos_b=8,
        use_oscillatory_rope=True,
        osc_pairs=8,
        attn_mode="paged_secant",
        window_size=4,
        page_size=4,
        secant_rank=2,
        use_reversible_rails=True,
        ffn_stages_per_rail=2,
    )
    student = ChordV70Model(s_cfg)
    toks = torch.randint(0, t_cfg.vocab_size, (2, 12))
    t_logits, t_tr = teacher(toks, doc_ids=doc_ids, return_trace=True)
    s_logits, s_tr = student(toks, doc_ids=doc_ids, return_trace=True)
    if not (bool(torch.isfinite(t_logits).all().item()) and bool(torch.isfinite(s_logits).all().item())):
        raise AssertionError("Nonfinite teacher or student logits")
    loss = t_logits.pow(2).mean() + s_logits.pow(2).mean()
    loss.backward()
    for lbl, mod in (("teacher", teacher), ("student", student)):
        for n, p in mod.named_parameters():
            if p.grad is None or (not bool(torch.isfinite(p.grad).all().item())):
                raise AssertionError(f"Missing or nonfinite grad on {lbl}.{n}")
    if len(t_tr["macro_traces"]) != t_cfg.n_macro_blocks or len(s_tr["macro_traces"]) != s_cfg.n_macro_blocks:
        raise AssertionError("Macro-block trace length mismatch")

    # 9. HF Adapter Round-Trip + B9.1/B9.2 BF16 & Same-Config Export/Extract + B13 Tied + Full 0.8B & 27B Schema Checks!
    with torch.no_grad():
        teacher.final_norm.weight.fill_(0.25)  # type: ignore[union-attr]
        teacher.macro_blocks[0].deltas[0].input_norm.weight.fill_(-0.1)  # type: ignore[union-attr]
    canon_internal = extract_qwen35_or_38_macroblocks(teacher.state_dict(), t_cfg)
    hf_vlm_sd = export_teacher_to_hf_state_dict(teacher, vlm_prefix=True)
    hf_txt_sd = export_teacher_to_hf_state_dict(teacher, vlm_prefix=False)
    hf_cfg_dict = {
        "tie_word_embeddings": t_cfg.tie_word_embeddings,
        "text_config": {
            "vocab_size": t_cfg.vocab_size,
            "hidden_size": t_cfg.hidden_size,
            "num_hidden_layers": t_cfg.num_hidden_layers,
            "full_attention_interval": t_cfg.delta_per_macro + 1,
            "layer_types": [
                "full_attention" if ((i + 1) % (t_cfg.delta_per_macro + 1) == 0) else "linear_attention"
                for i in range(t_cfg.num_hidden_layers)
            ],
            "intermediate_size": t_cfg.ffn_size,
            "linear_num_key_heads": t_cfg.delta_num_k_heads,
            "linear_num_value_heads": t_cfg.delta_num_v_heads,
            "linear_key_head_dim": t_cfg.delta_head_k_dim,
            "linear_value_head_dim": t_cfg.delta_head_v_dim,
            "linear_conv_kernel_dim": t_cfg.conv_kernel_size,
            "num_attention_heads": t_cfg.attn_num_q_heads,
            "num_key_value_heads": t_cfg.attn_num_kv_heads,
            "head_dim": t_cfg.attn_head_dim,
            "rope_parameters": {
                "partial_rotary_factor": t_cfg.partial_rotary_factor,
                "rope_theta": t_cfg.rope_theta,
            },
            "rms_norm_eps": t_cfg.rms_norm_eps,
        },
    }
    canon_vlm = extract_qwen35_or_38_macroblocks(hf_vlm_sd, hf_cfg_dict)
    canon_txt = extract_qwen35_or_38_macroblocks(hf_txt_sd, hf_cfg_dict)
    if canon_vlm.source_format != "hf_vlm" or canon_txt.source_format != "hf_text":
        raise AssertionError("HF source_format detection failed")
    if not torch.allclose(canon_vlm.final_norm_gain, torch.full((t_cfg.hidden_size,), 1.25)):
        raise AssertionError("HF 1+w final_norm_gain resolution failed")
    if not torch.allclose(canon_vlm.macro_blocks[0].deltas[0].input_norm_gain, torch.full((t_cfg.hidden_size,), 0.9)):
        raise AssertionError("HF 1+w input_norm_gain resolution failed")
    if not torch.equal(canon_internal.lm_head, canon_vlm.lm_head):
        raise AssertionError("HF VLM round-trip lm_head mismatch")
    if not torch.equal(canon_internal.macro_blocks[1].attn.q_proj, canon_txt.macro_blocks[1].attn.q_proj):
        raise AssertionError("HF Text round-trip attn.q_proj mismatch")

    # B9.1 & B9.2: Standard-gain FP32 + BF16 (gain=0.001) export + SAME-CONFIG extraction round-trip (VLM & text!)
    cfg_std_gain = planted_128_teacher_config()
    cfg_std_gain.rmsnorm_unit_offset = False
    t_std = QwenHybridTeacher(cfg_std_gain)
    with torch.no_grad():
        t_std.final_norm.weight.fill_(1.35)  # type: ignore[union-attr]
        t_std.macro_blocks[0].attn.mixer.q_norm.weight.fill_(0.8)  # type: ignore[union-attr]
    for vlm_p in (True, False):
        hf_std_sd = export_teacher_to_hf_state_dict(t_std, vlm_prefix=vlm_p)
        # Same config (rmsnorm_unit_offset=False!) MUST recover exact gains (B9.2)!
        canon_std_rt = extract_qwen35_or_38_macroblocks(hf_std_sd, cfg_std_gain)
        _assert_finite_le(float((canon_std_rt.final_norm_gain - 1.35).abs().max().item()), 1.0e-6, f"B9.2 vlm={vlm_p} final")
        _assert_finite_le(
            float((canon_std_rt.macro_blocks[0].attn.q_norm_gain - 0.8).abs().max().item()), 1.0e-6, f"B9.2 vlm={vlm_p} q_norm"
        )
    # B9.1: BF16 teacher with standard gain=0.001 preserves exact effective gain 0.00099945068359375!
    t_std_bf16 = QwenHybridTeacher(cfg_std_gain).to(torch.bfloat16)
    with torch.no_grad():
        t_std_bf16.final_norm.weight.fill_(0.001)  # type: ignore[union-attr]
    expected_bf16_gain = float(torch.tensor(0.001, dtype=torch.bfloat16).float().item())
    for vlm_p in (True, False):
        hf_bf16_sd = export_teacher_to_hf_state_dict(t_std_bf16, vlm_prefix=vlm_p)
        canon_bf16_rt = extract_qwen35_or_38_macroblocks(hf_bf16_sd, cfg_std_gain)
        _assert_finite_le(
            float((canon_bf16_rt.final_norm_gain - expected_bf16_gain).abs().max().item()),
            1.0e-7,
            f"B9.1 BF16 gain=0.001 round-trip vlm={vlm_p}",
        )
    # B9.1: Explicitly reject unrepresentable standard gains across BF16, FP32, and FP64 under HF FP32 `1 + w.float()`
    for lbl_er, dt_er, val_er in (
        ("BF16 1e-20", torch.bfloat16, 1.0e-20),
        ("FP32 3.1665e-8 (+88.2% drift)", torch.float32, 3.166496753692627e-08),
        ("FP64 2^-30 (HF FP32 erasure)", torch.float64, 2.0 ** -30),
    ):
        rn_er = RMSNormV70(4, unit_offset=False).to(dt_er)
        with torch.no_grad():
            rn_er.weight.fill_(val_er)
        _assert_raises(ValueError, lambda m_er=rn_er: _export_hf_rmsnorm_weight(m_er), f"B9.1 reject {lbl_er}")

    # B13: Tied-embedding extraction validates equality if lm_head.weight is present & rejects mismatch!
    cfg_tied = planted_128_teacher_config()
    cfg_tied.tie_word_embeddings = True
    t_tied = QwenHybridTeacher(cfg_tied)
    hf_tied_sd = export_teacher_to_hf_state_dict(t_tied, vlm_prefix=True)
    if "lm_head.weight" in hf_tied_sd:
        raise AssertionError("Tied HF export should omit separate lm_head.weight")
    canon_tied = extract_qwen35_or_38_macroblocks(hf_tied_sd, cfg_tied)
    if not torch.equal(canon_tied.embed_tokens, canon_tied.lm_head):
        raise AssertionError("Tied HF extraction did not link lm_head to embed_tokens")
    hf_tied_bad = dict(hf_tied_sd)
    hf_tied_bad["lm_head.weight"] = hf_tied_sd["model.language_model.embed_tokens.weight"] + 1.0
    _assert_raises(ValueError, lambda: extract_qwen35_or_38_macroblocks(hf_tied_bad, cfg_tied), "B13 tied mismatch")
    hf_tied_dup = dict(hf_tied_sd)
    hf_tied_dup["lm_head.weight"] = hf_tied_sd["model.language_model.embed_tokens.weight"].clone()
    canon_tied_dup = extract_qwen35_or_38_macroblocks(hf_tied_dup, cfg_tied)
    if canon_tied_dup.lm_head is not canon_tied_dup.embed_tokens:
        raise AssertionError("B13 tied duplicate lm_head was not canonicalized to embed_tokens")

    # Full-scale schema checks for official Qwen3.5-0.8B & Qwen3.8-27B configs (zero RAM via meta tensors!)
    cfg_08b = qwen35_0p8b_config()
    cfg_27b = qwen38_27b_config()
    schema_08b = expected_hf_qwen_tensor_shapes(cfg_08b, vlm_prefix=True)
    schema_27b = expected_hf_qwen_tensor_shapes(cfg_27b, vlm_prefix=True)
    if len(schema_08b) != 2 + 18 * 14 + 6 * 11:
        raise AssertionError(f"Unexpected Qwen3.5-0.8B tensor count: {len(schema_08b)}")
    if len(schema_27b) != 3 + 48 * 14 + 16 * 11:
        raise AssertionError(f"Unexpected Qwen3.8-27B tensor count: {len(schema_27b)}")
    meta_08b = {k: torch.empty(sh, device="meta") for k, sh in schema_08b.items()}
    meta_27b = {k: torch.empty(sh, device="meta") for k, sh in schema_27b.items()}
    c_meta_08b = extract_qwen35_or_38_macroblocks(meta_08b, cfg_08b)
    c_meta_27b = extract_qwen35_or_38_macroblocks(meta_27b, cfg_27b)
    if len(c_meta_08b.macro_blocks) != 6 or len(c_meta_27b.macro_blocks) != 16:
        raise AssertionError("Meta-tensor HF extraction macro-block count mismatch")

    # 10. End-to-End Exact FP64 Zero-Shot Equivalence: `QwenHybridTeacher` -> `extract_qwen35_or_38_macroblocks`
    #     -> Matched-Width `ChordV70Model` -> Logit Diff MUST be < 1e-13!
    eq_t_cfg = QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=3, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8, partial_rotary_factor=0.25,
        rmsnorm_unit_offset=True, tie_word_embeddings=False,
    )
    eq_teacher = QwenHybridTeacher(eq_t_cfg).double()
    with torch.no_grad():
        for n, p in eq_teacher.named_parameters():
            if n.endswith("norm.weight"):
                p.uniform_(-0.2, 0.2)
    eq_canon = extract_qwen35_or_38_macroblocks(export_teacher_to_hf_state_dict(eq_teacher, vlm_prefix=True), eq_t_cfg)
    eq_s_cfg = ChordV70Config(
        vocab_size=eq_t_cfg.vocab_size, hidden_size=eq_t_cfg.hidden_size,
        n_macro_blocks=eq_t_cfg.n_macro_blocks, delta_per_macro=eq_t_cfg.delta_per_macro,
        ffn_size=eq_t_cfg.ffn_size, delta_num_k_heads=eq_t_cfg.delta_num_k_heads,
        delta_num_v_heads=eq_t_cfg.delta_num_v_heads, delta_head_k_dim=eq_t_cfg.delta_head_k_dim,
        delta_head_v_dim=eq_t_cfg.delta_head_v_dim, attn_num_q_heads=eq_t_cfg.attn_num_q_heads,
        attn_num_kv_heads=eq_t_cfg.attn_num_kv_heads, attn_head_dim=eq_t_cfg.attn_head_dim,
        partial_rotary_factor=eq_t_cfg.partial_rotary_factor, rope_theta=eq_t_cfg.rope_theta,
        rms_norm_eps=eq_t_cfg.rms_norm_eps, use_clos3=False, use_oscillatory_rope=True, osc_pairs=4,
        attn_mode="anchor_exact", use_reversible_rails=True, ffn_stages_per_rail=2, absorbed_rms_gains=True,
    )
    eq_student = ChordV70Model(eq_s_cfg).double()
    with torch.no_grad():
        eq_student.embed_tokens.weight.copy_(eq_canon.embed_tokens)
        eq_student.lm_head.weight.copy_(eq_canon.lm_head * eq_canon.final_norm_gain.unsqueeze(0))
        for m_i, mb_w in enumerate(eq_canon.macro_blocks):
            sb = eq_student.macro_blocks[m_i]
            for j, dw in enumerate(mb_w.deltas):
                sd = sb.deltas[j]
                g_in = dw.input_norm_gain.unsqueeze(0)
                sd.mixer.in_proj_qkv.weight.copy_(dw.in_proj_qkv * g_in)
                sd.mixer.in_proj_z.weight.copy_(dw.in_proj_z * g_in)
                sd.mixer.in_proj_a.weight.copy_(dw.in_proj_a * g_in)
                sd.mixer.in_proj_b.weight.copy_(dw.in_proj_b * g_in)
                sd.mixer.conv.load_from_silu_conv1d(dw.conv1d_weight, dw.conv1d_bias)
                sd.mixer.A_log.copy_(dw.A_log)
                sd.mixer.dt_bias.copy_(dw.dt_bias)
                sd.mixer.norm.weight.copy_(dw.norm_weight)
                sd.mixer.out_proj.weight.copy_(dw.out_proj)
                g_post = dw.post_attn_norm_gain.unsqueeze(0)
                sd.mlp.gate_proj.weight.copy_(dw.gate_proj * g_post)
                sd.mlp.up_proj.weight.copy_(dw.up_proj * g_post)
                sd.mlp.down_proj.weight.copy_(dw.down_proj)
            aw = mb_w.attn
            sa = sb.attn
            g_in = aw.input_norm_gain.unsqueeze(0)
            sa.mixer.q_proj.weight.copy_(aw.q_proj * g_in)
            sa.mixer.k_proj.weight.copy_(aw.k_proj * g_in)
            sa.mixer.v_proj.weight.copy_(aw.v_proj * g_in)
            sa.mixer.q_norm.weight.copy_(aw.q_norm_gain)
            sa.mixer.k_norm.weight.copy_(aw.k_norm_gain)
            sa.mixer.o_proj.weight.copy_(aw.o_proj)
            g_post = aw.post_attn_norm_gain.unsqueeze(0)
            sa.mlp.gate_proj.weight.copy_(aw.gate_proj * g_post)
            sa.mlp.up_proj.weight.copy_(aw.up_proj * g_post)
            sa.mlp.down_proj.weight.copy_(aw.down_proj)
    eq_toks = torch.randint(0, eq_t_cfg.vocab_size, (2, 12))
    eq_logits_t = eq_teacher(eq_toks, doc_ids=doc_ids)
    eq_logits_s = eq_student(eq_toks, doc_ids=doc_ids)
    e2e_exact_transport_err = float((eq_logits_t - eq_logits_s).abs().max().item())
    _assert_finite_le(e2e_exact_transport_err, 1.0e-13, "E2E matched-width exact Teacher->Student transport drift")

    # 11. Empty-sequence (`T = 0`) & FP32/FP16/BF16 secant certificate rounding soundness checks (A9 finiteness-guarded!)
    empty_ids = torch.empty((2, 0), dtype=torch.long)
    empty_doc = torch.empty((2, 0), dtype=torch.long)
    for mod_chk in (teacher, student, eq_student):
        out_empty = mod_chk(empty_ids, doc_ids=empty_doc)
        if tuple(out_empty.shape) != (2, 0, mod_chk.cfg.vocab_size):
            raise AssertionError(f"Empty-sequence shape mismatch: {tuple(out_empty.shape)}")
    for dt_chk in (torch.float32, torch.float16, torch.bfloat16):
        attn_dt = PositiveNullAnchorPagedAttentionV70(
            hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=4, page_size=4, secant_rank=2, page_open_tol=None,
        ).to(dt_chk)
        q_dt = (torch.randn(2, 12, 4, 8) * 3.0).to(dt_chk)
        k_dt = (torch.randn(2, 12, 4, 8) * 3.0).to(dt_chk)
        v_dt = (torch.randn(2, 12, 4, 8) * 50.0).to(dt_chk)
        r_ex_dt, _ = attn_dt._compute_anchor_exact(q_dt.double(), k_dt.double(), v_dt.double(), None)
        r_sc_dt, cert_dt = attn_dt._compute_paged_secant(q_dt, k_dt, v_dt, None)
        per_q_dt = _scaled_l2_norm(r_sc_dt.double() - r_ex_dt, dim=-1)
        if not (
            bool(cert_dt["all_certified"])
            and bool(torch.isfinite(per_q_dt).all().item())
            and bool(torch.isfinite(cert_dt["eps_r"]).all().item())
            and bool((per_q_dt <= cert_dt["eps_r"]).all().item())
        ):
            raise AssertionError(f"Per-query secant cert violated or uncertified for {dt_chk}")

    # 12. `#698`/`#666` Vectorized GPU `paged_secant` Oracle Parity, AST Purity & Live Runtime Sync Trap!
    def _paged_secant_scalar_oracle(
        attn_m: PositiveNullAnchorPagedAttentionV70,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        seg_in: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reference scalar Lean §VI.4 oracle retained strictly inside `--self-test` for parity audits."""
        b_o, t_o, h_o, dh_o = q_in.shape
        orig_dt_o = q_in.dtype
        sc_o = 1.0 / math.sqrt(float(dh_o))
        u64_o = 1.1102230246251565e-16
        tiny64_o = float(torch.finfo(torch.float64).tiny)
        need_kv_o = bool(k_in.requires_grad or v_in.requires_grad)
        with torch.amp.autocast(device_type=q_in.device.type, enabled=False):
            qd_o, kd_o, vd_o = q_in.double(), k_in.double(), v_in.double()
            out_r_o: list[list[list[torch.Tensor]]] = [
                [[torch.zeros((dh_o,), device=q_in.device, dtype=orig_dt_o) for _ in range(h_o)] for _ in range(t_o)]
                for _ in range(b_o)
            ]
            eps_grid_o = torch.zeros((b_o, t_o, h_o), device=q_in.device, dtype=torch.float64)
            max_er_o, max_ea_o, max_ef_o = 0.0, 0.0, 0.0
            all_cert_o = True
            tot_rem_o, open_o = 0, 0
            pg_sz_o, win_sz_o, rk_o = attn_m.page_size, attn_m.window_size, attn_m.secant_rank
            for bi in range(b_o):
                for hi in range(h_o):
                    kr_bh, vr_bh, qr_bh = k_in[bi, :, hi, :], v_in[bi, :, hi, :], q_in[bi, :, hi, :]
                    kb_bh, vb_bh, qb_bh = kd_o[bi, :, hi, :], vd_o[bi, :, hi, :], qd_o[bi, :, hi, :]
                    pages_o: list[dict[str, Any]] = []
                    ps = 0
                    while ps < t_o:
                        pe_idx = min(t_o, ps + pg_sz_o)
                        if seg_in is not None:
                            s0 = int(seg_in[bi, ps].item())
                            while pe_idx > ps + 1 and int(seg_in[bi, pe_idx - 1].item()) != s0:
                                pe_idx -= 1
                            sval = s0
                        else:
                            sval = 0
                        kp_o, vp_o = kb_bh[ps:pe_idx], vb_bh[ps:pe_idx]
                        ml = pe_idx - ps
                        kbar_o, vsum_o, vbar_o = kp_o.mean(dim=0), vp_o.sum(dim=0), vp_o.mean(dim=0)
                        dk_o, dv_o = kp_o - kbar_o.unsqueeze(0), vp_o - vbar_o.unsqueeze(0)
                        r_rad_o = _scaled_l2_norm(dk_o, dim=-1).max()
                        with torch.no_grad():
                            pg_fin_o = bool(
                                (not _has_ieee_subnormal_or_nonfinite(kr_bh[ps:pe_idx]))
                                and (not _has_ieee_subnormal_or_nonfinite(vr_bh[ps:pe_idx]))
                                and _all_safe_normal_or_zero_f64(kp_o.detach())
                                and _all_safe_normal_or_zero_f64(vp_o.detach())
                                and _all_safe_normal_or_zero_f64(kbar_o.detach())
                                and _all_safe_normal_or_zero_f64(vsum_o.detach())
                                and _all_safe_normal_or_zero_f64(dk_o.detach())
                                and _all_safe_normal_or_zero_f64(dv_o.detach())
                                and torch.isfinite(r_rad_o.detach()).all().item()
                            )
                            kam = kp_o.detach().abs().max(dim=0).values if pg_fin_o else torch.full((dh_o,), float("inf"), dtype=torch.float64)
                            kam_n = float(_scaled_l2_norm(kam, dim=-1).item()) if pg_fin_o else float("inf")
                            rk_raw = float(r_rad_o.detach().item()) if pg_fin_o else float("inf")
                            if not (pg_fin_o and _is_safe_normal_f64(rk_raw) and _is_safe_normal_f64(kam_n)):
                                pg_fin_o, rk_ub_o, cr_ub_o = False, float("inf"), float("inf")
                            elif ml <= 1:
                                rk_ub_o, cr_ub_o = 0.0, 0.0
                            else:
                                rk_ub_o = rk_raw * (1.0 + 2.0 * _gamma_f64(dh_o + 6)) + 2.0 * _gamma_f64(dh_o + 6) * kam_n
                                cr_ub_o = float(_scaled_l2_norm(dk_o.detach().sum(dim=0), dim=-1).item()) + float(ml) * 2.0 * _gamma_f64(ml + 4) * (
                                    float(_scaled_l2_norm(kp_o.detach(), dim=-1).max().item()) + float(_scaled_l2_norm(kbar_o.detach(), dim=-1).item())
                                )
                            vnp = _scaled_l2_norm(vp_o.detach(), dim=-1) if pg_fin_o else torch.full((ml,), float("inf"), dtype=torch.float64)
                            vn_max_o = float(vnp.max().item()) if pg_fin_o else float("inf")
                            vn_sum_o = float(vnp.sum().item()) if pg_fin_o else float("inf")
                            sdv_o = float(dv_o.detach().abs().max().item()) if pg_fin_o else float("inf")
                            sdk_o = float(dk_o.detach().abs().max().item()) if pg_fin_o else float("inf")
                        ck_o, bf_o, af_o, up_o = "zero", None, None, None
                        eta_o, cl1_o = float("inf"), float("inf")
                        if pg_fin_o:
                            if ml <= 1:
                                eta_o, cl1_o = 0.0, 0.0
                            elif sdv_o == 0.0 or sdk_o == 0.0:
                                ck_o = "exact_factors" if rk_o >= min(dh_o, ml - 1) else "zero"
                                eta_o, cl1_o = 0.0, 0.0
                            else:
                                with torch.no_grad():
                                    dvu_o, dku_o = dv_o.detach() / sdv_o, dk_o.detach() / sdk_o
                                    dd_l1_o = float((_scaled_l2_norm(dvu_o, dim=-1) * _scaled_l2_norm(dku_o, dim=-1)).sum().item())
                                    covu_o = dvu_o.T @ dku_o
                                if rk_o == 0:
                                    cl1_o = 0.0
                                    eta_o = _validated_spectral_ub_f64(covu_o) + 2.0 * _gamma_f64(ml + 8) * dd_l1_o
                                elif rk_o >= min(dh_o, ml - 1):
                                    ck_o, eta_o, cl1_o = "exact_factors", 2.0 * _gamma_f64(ml + 8) * dd_l1_o, dd_l1_o
                                else:
                                    with torch.no_grad():
                                        uu_o, ss_o, vh_o = torch.linalg.svd(covu_o, full_matrices=False)
                                        re_o = min(rk_o, int(ss_o.numel()))
                                        if need_kv_o:
                                            ck_o = "svd_proj"
                                            up_o = uu_o[:, :re_o].detach()
                                            em_o = covu_o - up_o @ (up_o.T @ covu_o)
                                            cl1_o = (1.0 + float(re_o)) * dd_l1_o
                                        else:
                                            ck_o = "svd_factors"
                                            bf_o = (uu_o[:, :re_o] * ss_o[:re_o]).detach()
                                            af_o = vh_o[:re_o, :].T.detach()
                                            em_o = covu_o - bf_o @ af_o.T
                                            cl1_o = float((_scaled_l2_norm(bf_o, dim=0) * _scaled_l2_norm(af_o, dim=0)).sum().item())
                                        eta_o = _validated_spectral_ub_f64(em_o) + 2.0 * _gamma_f64(ml + 8) * dd_l1_o + 2.0 * _gamma_f64(dh_o + 8) * cl1_o
                        pages_o.append({
                            "start": ps, "end": pe_idx, "seg": sval, "m_len": ml, "W": float(ml),
                            "k_bar": kbar_o, "v_sum": vsum_o, "dk": dk_o, "dv": dv_o,
                            "s_dv": sdv_o, "s_dk": sdk_o, "R_k_t": r_rad_o, "R_k_ub": rk_ub_o,
                            "k_abs_max": kam, "cent_res_ub": cr_ub_o, "v_norm_max": vn_max_o,
                            "v_norm_sum": vn_sum_o, "v_norms_p": vnp, "cov_kind": ck_o,
                            "b_fac": bf_o, "a_fac": af_o, "u_proj": up_o, "eta_u_ub": eta_o,
                            "cov_l1_u_ub": cl1_o, "pg_finite": pg_fin_o, "kp": kp_o, "vp": vp_o,
                        })
                        ps = pe_idx
                    for ti in range(t_o):
                        st = int(seg_in[bi, ti].item()) if seg_in is not None else 0
                        wlo = max(0, ti - win_sz_o + 1)
                        if seg_in is not None:
                            while wlo < ti and int(seg_in[bi, wlo].item()) != st:
                                wlo += 1
                        qt_o = qb_bh[ti]
                        qsc_o = qt_o * sc_o
                        vt_o = vb_bh[ti]
                        qn_o = _scaled_l2_norm(qsc_o, dim=-1)
                        qn_f = float(qn_o.detach().item())
                        qn_ub_o = qn_f * (1.0 + 2.0 * _gamma_f64(dh_o + 6))
                        qabs_o = qsc_o.detach().abs()
                        kw_o, vw_o = kb_bh[wlo : ti + 1], vb_bh[wlo : ti + 1]
                        rem_o: list[dict[str, Any]] = []
                        ext_o: list[tuple[int, int]] = []
                        for pg_i in pages_o:
                            if pg_i["seg"] != st:
                                continue
                            if pg_i["end"] <= wlo:
                                rem_o.append(pg_i)
                            elif pg_i["start"] < wlo < pg_i["end"]:
                                ext_o.append((pg_i["start"], wlo))
                        exk_o = torch.cat([kb_bh[s:e] for s, e in ext_o] + [kw_o], dim=0) if ext_o else kw_o
                        exv_o = torch.cat([vb_bh[s:e] for s, e in ext_o] + [vw_o], dim=0) if ext_o else vw_o
                        svis_o = torch.matmul(exk_o, qsc_o)
                        tot_rem_o += len(rem_o)
                        ex_vn_o = _scaled_l2_norm(exv_o.detach(), dim=-1)
                        ex_vd_o = _scaled_l2_norm(exv_o.detach() - vt_o.detach().unsqueeze(0), dim=-1)
                        mad_o = float((exk_o.detach().abs() @ qabs_o).max().item())
                        mvn_o = float(ex_vn_o.max().item())
                        mvd_o = float(ex_vd_o.max().item())
                        mcde_o = 0.0
                        pevs_o: list[dict[str, Any]] = []
                        for pg_i in rem_o:
                            sb_t = torch.dot(pg_i["k_bar"], qsc_o)
                            dl_t = qn_o * pg_i["R_k_t"]
                            sb_f, dl_f = float(sb_t.detach().item()), float(dl_t.detach().item())
                            dl_ub = 0.0 if (qn_ub_o == 0.0 or pg_i["R_k_ub"] == 0.0) else qn_ub_o * pg_i["R_k_ub"] * (1.0 + 4.0 * u64_o)
                            svsq = 0.0 if (pg_i["s_dv"] == 0.0 or pg_i["s_dk"] == 0.0 or qn_ub_o == 0.0) else pg_i["s_dv"] * (pg_i["s_dk"] * qn_ub_o)
                            pad_o = float(torch.dot(pg_i["k_abs_max"], qabs_o).item())
                            mad_o = max(mad_o, pad_o)
                            mcde_o = max(mcde_o, 2.0 * _gamma_f64(pg_i["m_len"] + 4) * pad_o)
                            mvn_o = max(mvn_o, pg_i["v_norm_max"])
                            mvd_o = max(mvd_o, float(_scaled_l2_norm(pg_i["vp"].detach() - vt_o.detach().unsqueeze(0), dim=-1).max().item()))
                            pevs_o.append({"pg": pg_i, "s_bar_t": sb_t, "delta_t": dl_t, "s_bar_f": sb_f, "delta_f": dl_f, "delta_ub": dl_ub, "sv_sk_q": svsq, "opened": False})
                        mv_ub_o = min(mvn_o, mvd_o) * (1.0 + 2.0 * _gamma_f64(dh_o + 6))
                        ds_o = 2.0 * _gamma_f64(dh_o + 6) * mad_o + mcde_o
                        esc_o = 2.0 * mv_ub_o * math.tanh(min(ds_o, 100.0) * 0.5)
                        while True:
                            ms_o = float(svis_o.detach().max().item())
                            for pev in pevs_o:
                                if pev["opened"]:
                                    ms_o = max(ms_o, float(torch.matmul(pev["pg"]["kp"].detach(), qsc_o.detach()).max().item()))
                                else:
                                    ms_o = max(ms_o, pev["s_bar_f"] + pev["delta_f"])
                            vw_e = torch.exp(svis_o - ms_o)
                            zv_o = vw_e.sum()
                            nv_o = (vw_e.unsqueeze(-1) * exv_o).sum(dim=0)
                            zr_o = torch.zeros((), device=q_in.device, dtype=torch.float64)
                            nr_o = torch.zeros((dh_o,), device=q_in.device, dtype=torch.float64)
                            l1_o = float((vw_e.detach() * ex_vn_o).sum().item())
                            ntok_o = int(exv_o.size(0))
                            es_tot_o, eq_tot_o, cln_o, cld_o = 0.0, 0.0, 0.0, 0.0
                            unop_o: list[tuple[float, dict[str, Any]]] = []
                            for pev in pevs_o:
                                pg_i = pev["pg"]
                                ntok_o += pg_i["m_len"]
                                if pev["opened"]:
                                    sp_o = torch.matmul(pg_i["kp"], qsc_o)
                                    wp_o = torch.exp(sp_o - ms_o)
                                    zr_o = zr_o + wp_o.sum()
                                    nr_o = nr_o + (wp_o.unsqueeze(-1) * pg_i["vp"]).sum(dim=0)
                                    l1_o += float((wp_o.detach() * pg_i["v_norms_p"]).sum().item())
                                else:
                                    eh_t = torch.exp((pev["s_bar_t"] - ms_o) + pev["delta_t"])
                                    uc_t = eh_t * 0.5 * (1.0 + torch.exp(-2.0 * pev["delta_t"]))
                                    td_o = 2.0 * pev["delta_t"]
                                    std_o = torch.where(td_o > 1.0e-7, td_o, torch.ones_like(td_o))
                                    bc_t = eh_t * torch.where(td_o > 1.0e-7, -torch.expm1(-std_o) / std_o, 1.0 - pev["delta_t"] + (2.0 / 3.0) * pev["delta_t"] * pev["delta_t"])
                                    zr_o = zr_o + pg_i["W"] * uc_t
                                    ck_i = pg_i["cov_kind"]
                                    if ck_i == "zero":
                                        cq_o = torch.zeros((dh_o,), device=q_in.device, dtype=torch.float64)
                                    elif ck_i == "exact_factors":
                                        cq_o = pg_i["dv"].T @ (pg_i["dk"] @ qsc_o)
                                    elif ck_i == "svd_factors":
                                        cq_o = pg_i["s_dv"] * (pg_i["b_fac"] @ (pg_i["a_fac"].T @ (pg_i["s_dk"] * qsc_o)))
                                    else:
                                        cq_o = pg_i["u_proj"] @ (pg_i["u_proj"].T @ (pg_i["dv"].T @ (pg_i["dk"] @ qsc_o)))
                                    nr_o = nr_o + uc_t * pg_i["v_sum"] + bc_t * cq_o
                                    dub_o = pev["delta_ub"]
                                    ea_ub = (pev["s_bar_f"] - ms_o) + dub_o
                                    eh_ub = math.exp(ea_ub) if ea_ub <= 700.0 else float("inf")
                                    em1_o = -math.expm1(-dub_o)
                                    es_c = pg_i["W"] * 0.5 * eh_ub * em1_o * em1_o * (1.0 + 8.0 * u64_o)
                                    bc_ub = eh_ub * (1.0 - dub_o + (2.0 / 3.0) * dub_o * dub_o) if dub_o <= 1.0e-7 else eh_ub * (-math.expm1(-2.0 * dub_o)) / (2.0 * dub_o)
                                    bc_ub = max(bc_ub, float(bc_t.detach().item())) * (1.0 + 8.0 * u64_o)
                                    dvc_o = bc_ub * 2.0 * _gamma_f64(pg_i["m_len"] + 4) * pg_i["W"] * pg_i["v_norm_max"] * dub_o
                                    qet_o = bc_ub * pev["sv_sk_q"] * pg_i["eta_u_ub"] + dvc_o
                                    cd_o = bc_ub * qn_ub_o * pg_i["cent_res_ub"] if pg_i["cent_res_ub"] > 0.0 else 0.0
                                    cn_o = cd_o * pg_i["v_norm_max"]
                                    es_tot_o += es_c
                                    eq_tot_o += qet_o
                                    cld_o += cd_o
                                    cln_o += cn_o
                                    l1_o += float(uc_t.detach().item()) * pg_i["v_norm_sum"] + bc_ub * pev["sv_sk_q"] * pg_i["cov_l1_u_ub"]
                                    unop_o.append((2.0 * mv_ub_o * es_c + qet_o, pev))
                            zh_o = zv_o + zr_o
                            yh_o = (nv_o + nr_o) / zh_o
                            zh_f = float(zh_o.detach().item())
                            no_o = ntok_o + dh_o + 24
                            gd_o, gn_o = 2.0 * _gamma_f64(no_o + 8), 2.0 * _gamma_f64(no_o + dh_o + 12)
                            zlb_o = zh_f * (1.0 - gd_o)
                            yhn_o = float(_scaled_l2_norm(yh_o.detach(), dim=-1).item())
                            ea_o = (2.0 * mv_ub_o * es_tot_o + eq_tot_o + cln_o + mv_ub_o * cld_o) / zlb_o
                            yr_o = yh_o if orig_dt_o == torch.float64 else yh_o.to(dtype=orig_dt_o)
                            ef64_o = (gn_o * l1_o + yhn_o * gd_o * zh_f) / zlb_o + 4.0 * u64_o * math.sqrt(float(dh_o)) * yhn_o + float(no_o) * tiny64_o * math.sqrt(float(dh_o))
                            if orig_dt_o != torch.float64:
                                ycd_o = yr_o.detach().double()
                                ec_o = float(_scaled_l2_norm(ycd_o - yh_o.detach(), dim=-1).item()) * (1.0 + 2.0 * _gamma_f64(dh_o + 6)) + 2.0 * u64_o * math.sqrt(float(dh_o)) * (yhn_o + float(_scaled_l2_norm(ycd_o, dim=-1).item()))
                            else:
                                ec_o = 0.0
                            ef_o = (esc_o + ef64_o + ec_o) * (1.0 + 8.0 * u64_o)
                            er_o = (ea_o + ef_o) * (1.0 + 8.0 * u64_o)
                            if attn_m.page_open_tol is not None and ((not math.isfinite(er_o)) or er_o > attn_m.page_open_tol) and len(unop_o) > 0:
                                wsc_o, wpe_o = -1.0, unop_o[0][1]
                                for sv_i, cp_i in unop_o:
                                    if not math.isfinite(sv_i):
                                        wpe_o = cp_i
                                        break
                                    if sv_i > wsc_o:
                                        wsc_o, wpe_o = sv_i, cp_i
                                wpe_o["opened"] = True
                                open_o += 1
                                continue
                            out_r_o[bi][ti][hi] = yr_o
                            eps_grid_o[bi, ti, hi] = er_o
                            max_er_o = _max_cert_f64(max_er_o, er_o)
                            max_ea_o = _max_cert_f64(max_ea_o, ea_o)
                            max_ef_o = _max_cert_f64(max_ef_o, ef_o)
                            if not math.isfinite(er_o):
                                all_cert_o = False
                            break
            out_f_o = torch.stack([torch.stack([torch.stack(out_r_o[bi][ti], dim=0) for ti in range(t_o)], dim=0) for bi in range(b_o)], dim=0)
            tol_ok_o = all_cert_o and (attn_m.page_open_tol is None or max_er_o <= attn_m.page_open_tol)
        return out_f_o, {
            "mode": "paged_secant", "eps_r_max": max_er_o, "eps_r": eps_grid_o,
            "eps_r_analytical_max": max_ea_o, "eps_r_fp_max": max_ef_o,
            "all_certified": all_cert_o, "tol_satisfied": tol_ok_o,
            "opened_pages": open_o, "total_remote_pages": tot_rem_o,
        }

    # 12a. Exact oracle parity sweep: FP64 (< 1e-11) & FP32 (< 1e-5) across tol=None, finite tol partial opens,
    #      multi-doc doc_ids (singleton + short + partial + multi-page), GQA, odd seq_len, ranks 0/2/4, and grads!
    oracle_fp64_out_max_diff = 0.0
    oracle_fp64_eps_max_diff = 0.0
    oracle_fp64_grad_max_diff = 0.0
    oracle_fp32_out_max_diff = 0.0
    oracle_fp32_eps_max_diff = 0.0
    parity_cases = [
        # (label, bsz, seqlen, heads, d_h, win, page, rank, tol, doc_pattern, dtype, check_grad)
        ("fp64_odd_multidoc_tol_none_r0", 2, 19, 4, 8, 5, 4, 0, None, "mixed", torch.float64, True),
        ("fp64_odd_multidoc_tol_none_r2", 2, 19, 4, 8, 5, 4, 2, None, "mixed", torch.float64, True),
        ("fp64_odd_multidoc_tol_none_r4", 2, 19, 4, 8, 5, 4, 4, None, "mixed", torch.float64, True),
        ("fp64_odd_multidoc_tol_partial", 2, 19, 4, 8, 4, 4, 2, 0.25, "mixed", torch.float64, True),
        ("fp64_odd7_single_tol_partial", 2, 23, 2, 8, 3, 7, 2, 0.15, "none", torch.float64, False),
        ("fp32_odd_multidoc_tol_none", 2, 19, 4, 8, 4, 4, 2, None, "mixed", torch.float32, False),
        ("fp32_odd_multidoc_tol_partial", 2, 19, 4, 8, 4, 4, 2, 0.25, "mixed", torch.float32, False),
    ]
    for lbl_p, b_p, t_p, h_p, dh_p, w_p, pg_p, rk_p, tol_p, dp_p, dt_p, chk_g in parity_cases:
        torch.manual_seed(7000 + len(lbl_p) + rk_p)
        am_p = PositiveNullAnchorPagedAttentionV70(
            hidden_size=h_p * dh_p, num_q_heads=h_p, num_kv_heads=max(1, h_p // 2), head_dim=dh_p,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=w_p, page_size=pg_p, secant_rank=rk_p, page_open_tol=tol_p,
        ).to(dt_p)
        q_p = (torch.randn(b_p, t_p, h_p, dh_p) * 0.4).to(dt_p)
        k_p = (torch.randn(b_p, t_p, h_p, dh_p) * 0.4).to(dt_p)
        v_p = (torch.randn(b_p, t_p, h_p, dh_p) * 0.5).to(dt_p)
        if dp_p == "mixed":
            doc_p = torch.zeros((b_p, t_p), dtype=torch.long)
            # Row 0: singleton doc [0], short doc [1..3], long doc [4..18]; Row 1: two medium docs [0..9], [10..18]
            doc_p[0, 0] = 0
            doc_p[0, 1:4] = 1
            doc_p[0, 4:] = 2
            doc_p[1, :10] = 10
            doc_p[1, 10:] = 11
            seg_p = _compute_doc_segment_ids(doc_p)
        else:
            seg_p = None
        qv = q_p.clone().requires_grad_(chk_g)
        kv = k_p.clone().requires_grad_(chk_g)
        vv = v_p.clone().requires_grad_(chk_g)
        qo = q_p.clone().requires_grad_(chk_g)
        ko = k_p.clone().requires_grad_(chk_g)
        vo = v_p.clone().requires_grad_(chk_g)

        out_v, cert_v = am_p._compute_paged_secant(qv, kv, vv, seg_p)
        out_o, cert_o = _paged_secant_scalar_oracle(am_p, qo, ko, vo, seg_p)
        out_diff = float((out_v.double() - out_o.double()).abs().max().item())
        eps_diff = float((cert_v["eps_r"] - cert_o["eps_r"]).abs().max().item())
        if int(cert_v["opened_pages"]) != int(cert_o["opened_pages"]):
            raise AssertionError(f"{lbl_p}: opened_pages mismatch vec={cert_v['opened_pages']} vs oracle={cert_o['opened_pages']}")
        if int(cert_v["total_remote_pages"]) != int(cert_o["total_remote_pages"]):
            raise AssertionError(f"{lbl_p}: total_remote_pages mismatch vec={cert_v['total_remote_pages']} vs oracle={cert_o['total_remote_pages']}")
        if bool(cert_v["all_certified"]) != bool(cert_o["all_certified"]) or bool(cert_v["tol_satisfied"]) != bool(cert_o["tol_satisfied"]):
            raise AssertionError(f"{lbl_p}: cert flags mismatch vec={cert_v} vs oracle={cert_o}")
        if dt_p == torch.float64:
            oracle_fp64_out_max_diff = _max_err_nan_prop(oracle_fp64_out_max_diff, out_diff)
            oracle_fp64_eps_max_diff = _max_err_nan_prop(oracle_fp64_eps_max_diff, eps_diff)
            _assert_finite_le(out_diff, 1.0e-11, f"{lbl_p} FP64 output parity")
            _assert_finite_le(eps_diff, 1.0e-11, f"{lbl_p} FP64 eps_r parity")
            if chk_g:
                g_w = torch.randn_like(out_v)
                (out_v * g_w).sum().backward()
                (out_o * g_w).sum().backward()
                for nm_pg, gv_t, go_t in (("q", qv.grad, qo.grad), ("k", kv.grad, ko.grad), ("v", vv.grad, vo.grad)):
                    assert gv_t is not None and go_t is not None
                    gd_err = float((gv_t - go_t).abs().max().item())
                    oracle_fp64_grad_max_diff = _max_err_nan_prop(oracle_fp64_grad_max_diff, gd_err)
                    _assert_finite_le(gd_err, 1.0e-11, f"{lbl_p} FP64 {nm_pg}.grad parity")
        else:
            oracle_fp32_out_max_diff = _max_err_nan_prop(oracle_fp32_out_max_diff, out_diff)
            oracle_fp32_eps_max_diff = _max_err_nan_prop(oracle_fp32_eps_max_diff, eps_diff)
            _assert_finite_le(out_diff, 1.0e-5, f"{lbl_p} FP32 output parity")
            _assert_finite_le(eps_diff, 1.0e-5, f"{lbl_p} FP32 eps_r parity")

    # 12b. Thin-QR [P x P] SVD high-d_h (`d_h = 80 > 64, P = 6 < d_h`) parity & cert soundness (ranks 0, 2, 5)!
    torch.manual_seed(7080)
    q_qr = torch.randn(1, 15, 2, 80, dtype=torch.float64) * 0.25
    k_qr = torch.randn(1, 15, 2, 80, dtype=torch.float64) * 0.25
    v_qr = torch.randn(1, 15, 2, 80, dtype=torch.float64) * 0.5
    thin_qr_out_max_diff = 0.0
    for rk_qr in (0, 2, 5):
        for nkg_qr in (False, True):
            am_qr = PositiveNullAnchorPagedAttentionV70(
                hidden_size=160, num_q_heads=2, num_kv_heads=1, head_dim=80,
                partial_rotary_factor=0.25, default_mode="paged_secant",
                window_size=3, page_size=6, secant_rank=rk_qr, page_open_tol=None,
            ).double()
            qv_qr = q_qr.clone().requires_grad_(nkg_qr)
            kv_qr = k_qr.clone().requires_grad_(nkg_qr)
            vv_qr = v_qr.clone().requires_grad_(nkg_qr)
            out_qr_v, cert_qr_v = am_qr._compute_paged_secant(qv_qr, kv_qr, vv_qr, None)
            out_qr_o, _ = _paged_secant_scalar_oracle(am_qr, q_qr, k_qr.clone().requires_grad_(nkg_qr), v_qr.clone().requires_grad_(nkg_qr), None)
            out_qr_ex, _ = am_qr._compute_anchor_exact(q_qr, k_qr, v_qr, None)
            qr_diff = float((out_qr_v.detach() - out_qr_o.detach()).abs().max().item())
            thin_qr_out_max_diff = _max_err_nan_prop(thin_qr_out_max_diff, qr_diff)
            _assert_finite_le(qr_diff, 1.0e-11, f"Thin-QR d_h=80 rank={rk_qr} grad={nkg_qr} output parity")
            per_q_qr = _scaled_l2_norm(out_qr_v.detach() - out_qr_ex, dim=-1)
            if not (bool(cert_qr_v["all_certified"]) and bool((per_q_qr <= cert_qr_v["eps_r"]).all().item())):
                raise AssertionError(f"Thin-QR d_h=80 rank={rk_qr} grad={nkg_qr} cert violated")
            if nkg_qr:
                out_qr_v.sum().backward()
                for g_t in (qv_qr.grad, kv_qr.grad, vv_qr.grad):
                    if g_t is None or not bool(torch.isfinite(g_t).all().item()):
                        raise AssertionError(f"Thin-QR d_h=80 rank={rk_qr} nonfinite grad")

    # 12c. Fast FP32 training path (`need_cert=False, tol=None`) parity + extreme value overflow immunity + causal inf isolation!
    am_fast = PositiveNullAnchorPagedAttentionV70(
        hidden_size=160, num_q_heads=2, num_kv_heads=1, head_dim=80,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=3, page_size=6, secant_rank=2, page_open_tol=None,
    )
    q_f32 = q_qr.float().clone().requires_grad_(True)
    k_f32 = k_qr.float().clone().requires_grad_(True)
    v_f32 = v_qr.float().clone().requires_grad_(True)
    out_fast, _ = am_fast._compute_paged_secant(q_f32, k_f32, v_f32, None, need_cert=False)
    out_cert_f32, _ = am_fast._compute_paged_secant(q_f32.detach(), k_f32.detach(), v_f32.detach(), None, need_cert=True)
    fast_fp32_diff = float((out_fast.detach() - out_cert_f32).abs().max().item())
    _assert_finite_le(fast_fp32_diff, 1.0e-5, "Fast FP32 path vs certified FP64 parity (d_h=80 thin-QR)")
    out_fast.sum().backward()
    for g_t in (q_f32.grad, k_f32.grad, v_f32.grad):
        if g_t is None or not bool(torch.isfinite(g_t).all().item()):
            raise AssertionError("Fast FP32 path produced nonfinite gradients")
    # Extreme 0.75 * finfo(fp32).max overflow immunity in fast FP32 path
    mx_f32 = 0.75 * float(torch.finfo(torch.float32).max)
    am_fast1 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=1,
        partial_rotary_factor=0.0, default_mode="paged_secant", window_size=1, page_size=2, secant_rank=1,
    )
    r_ext_f32, _ = am_fast1._compute_paged_secant(
        torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]], dtype=torch.float32),
        torch.tensor([[[[3.0]], [[-3.0]], [[0.0]]]], dtype=torch.float32),
        torch.tensor([[[[mx_f32]], [[-mx_f32]], [[0.0]]]], dtype=torch.float32),
        None,
        need_cert=False,
    )
    if not bool(torch.isfinite(r_ext_f32).all().item()):
        raise AssertionError(f"Fast FP32 path overflowed on 0.75*finfo.max: {r_ext_f32}")
    # Causal isolation against future-token +inf and cross-doc NaN on BOTH certified FP64 AND fast FP32/BF16 paths (B1!)
    r_iso, cert_iso = am_fast1._compute_paged_secant(
        torch.zeros((1, 2, 1, 1), dtype=torch.float64),
        torch.zeros((1, 2, 1, 1), dtype=torch.float64),
        torch.tensor([[[[1.0]], [[float("inf")]]]], dtype=torch.float64),
        None,
    )
    _assert_finite_le(abs(float(r_iso[0, 0, 0, 0].item()) - 1.0), 1.0e-14, "Causal isolation t=0 contaminated by future inf")
    if (not math.isfinite(float(cert_iso["eps_r"][0, 0, 0].item()))) or (not math.isinf(float(cert_iso["eps_r"][0, 1, 0].item()))):
        raise AssertionError(f"Causal isolation per-query eps_r invalid: {cert_iso['eps_r']}")
    for dt_b1 in (torch.float32, torch.bfloat16):
        am_b1_f = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="paged_secant",
            window_size=2, page_size=2, secant_rank=1, page_open_tol=None,
        ).to(dt_b1)
        # 6 tokens: doc 0 = [0..3] (remote page [0:2], local [2:4]), doc 1 = [4..5] with inf k & NaN v!
        q_b1f = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        k_b1f = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        v_b1f = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 2.0
        k_b1f[0, 4, 0, 0] = float("inf")
        v_b1f[0, 5, 0, 0] = float("nan")
        seg_b1f = _compute_doc_segment_ids(torch.tensor([[0, 0, 0, 0, 1, 1]], dtype=torch.long))
        # Also test future inf inside the SAME doc (t=3 has v=+inf -> t=0,1,2 MUST stay exact 2.0!)
        r_b1_cross, _ = am_b1_f._compute_paged_secant(q_b1f, k_b1f, v_b1f, seg_b1f, need_cert=False)
        _assert_finite_le(float((r_b1_cross[0, :4, 0].float() - 2.0).abs().max().item()), 1.0e-2, f"B1 fast {dt_b1} cross-doc inf/NaN isolation")
        if not bool(torch.isnan(r_b1_cross[0, 4:, 0]).all().item()):
            raise AssertionError(f"B1 fast {dt_b1} failed to propagate NaN on affected doc 1: {r_b1_cross[0, 4:, 0]}")
        v_b1_fut = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 2.0
        v_b1_fut[0, 3, 0, 0] = float("inf")
        q_b1_fut = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        k_b1_fut = torch.ones((1, 6, 1, 4), dtype=dt_b1) * 0.25
        r_b1_fut, _ = am_b1_f._compute_paged_secant(q_b1_fut, k_b1_fut, v_b1_fut, None, need_cert=False)
        _assert_finite_le(float((r_b1_fut[0, :3, 0].float() - 2.0).abs().max().item()), 1.0e-2, f"B1 fast {dt_b1} future-inf causal isolation")
        if not bool(torch.isnan(r_b1_fut[0, 3:, 0]).all().item()):
            raise AssertionError(f"B1 fast {dt_b1} failed to propagate NaN for t>=3: {r_b1_fut[0, 3:, 0]}")

    # 12c1. Round-2 B1 Backward Isolation Regression (invalid query with large remote scores s_rem ~ 99):
    # Reproduces B=2, H=2, T=256, d=256, W=P=16, r=7, q=k=1.5 (every 16th key negated), final v = inf/NaN,
    # loss = out[:, 0].sum() -> token-0 q/k/v grads MUST stay finite & match clean reference in FP32 & BF16!
    am_b1_bwd = PositiveNullAnchorPagedAttentionV70(
        hidden_size=512, num_q_heads=2, num_kv_heads=1, head_dim=256,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=16, page_size=16, secant_rank=7, page_open_tol=None,
    )
    for dt_b1b in (torch.float32, torch.bfloat16):
        q_cln = torch.full((2, 256, 2, 256), 1.5, dtype=dt_b1b, requires_grad=True)
        k_cln_base = torch.full((2, 256, 2, 256), 1.5, dtype=dt_b1b)
        k_cln_base[:, ::16, :, :] = -1.5
        k_cln = k_cln_base.clone().requires_grad_(True)
        v_cln = torch.ones((2, 256, 2, 256), dtype=dt_b1b, requires_grad=True)
        out_cln, _ = am_b1_bwd._compute_paged_secant(q_cln, k_cln, v_cln, None, need_cert=False)
        out_cln[:, 0].float().sum().backward()
        for bad_val in (float("inf"), float("nan")):
            q_bad = torch.full((2, 256, 2, 256), 1.5, dtype=dt_b1b, requires_grad=True)
            k_bad = k_cln_base.clone().requires_grad_(True)
            v_bad_base = torch.ones((2, 256, 2, 256), dtype=dt_b1b)
            v_bad_base[:, -1, :, :] = bad_val
            v_bad = v_bad_base.clone().requires_grad_(True)
            out_bad, _ = am_b1_bwd._compute_paged_secant(q_bad, k_bad, v_bad, None, need_cert=False)
            out_bad[:, 0].float().sum().backward()
            for nm_g, g_b, g_c in (
                ("q", q_bad.grad, q_cln.grad),
                ("k", k_bad.grad, k_cln.grad),
                ("v", v_bad.grad, v_cln.grad),
            ):
                assert g_b is not None and g_c is not None
                if not bool(torch.isfinite(g_b[:, 0]).all().item()):
                    raise AssertionError(f"Round-2 B1 {dt_b1b} bad={bad_val}: nonfinite token-0 {nm_g}.grad")
                _assert_finite_le(
                    float((g_b[:, 0].float() - g_c[:, 0].float()).abs().max().item()),
                    1.0e-5,
                    f"Round-2 B1 {dt_b1b} bad={bad_val} token-0 {nm_g}.grad parity",
                )
    # Also verify certified FP64 backward isolation when invalid query has s_rem > 709 (FP64 exp overflow threshold!)
    am_b1_f64 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="paged_secant",
        window_size=1, page_size=2, secant_rank=1, page_open_tol=None,
    ).double()
    q_f64b = torch.full((1, 4, 1, 4), 25.0, dtype=torch.float64, requires_grad=True)
    k_f64b = torch.tensor([[[[25.0] * 4], [[-25.0] * 4], [[25.0] * 4], [[25.0] * 4]]], dtype=torch.float64, requires_grad=True)
    v_f64b = torch.tensor([[[[1.0] * 4], [[2.0] * 4], [[3.0] * 4], [[float("inf")] * 4]]], dtype=torch.float64, requires_grad=True)
    out_f64b, _ = am_b1_f64._compute_paged_secant(q_f64b, k_f64b, v_f64b, None, need_cert=True)
    out_f64b[:, 0].sum().backward()
    for nm_g, g_b in (("q", q_f64b.grad), ("k", k_f64b.grad), ("v", v_f64b.grad)):
        if g_b is None or not bool(torch.isfinite(g_b[:, 0]).all().item()):
            raise AssertionError(f"Round-2 B1 certified FP64 s_rem>709: nonfinite token-0 {nm_g}.grad")
    # Round-3 B1: certified FP64 intermediate nonfinite query q[t] (`T=16` & `T=256`, `inf` and `nan`)
    # MUST NOT contaminate token-0 q.grad / k.grad / v.grad via 0 * Inf/NaN in backward!
    for t_r3, wp_r3 in ((16, 4), (256, 16)):
        am_r3 = PositiveNullAnchorPagedAttentionV70(
            hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=wp_r3, page_size=wp_r3, secant_rank=2, page_open_tol=None,
        ).double()
        torch.manual_seed(7300 + t_r3)
        q_r3_base = torch.randn((1, t_r3, 2, 8), dtype=torch.float64) * 0.5
        k_r3_base = torch.randn((1, t_r3, 2, 8), dtype=torch.float64) * 0.5
        v_r3_base = torch.randn((1, t_r3, 2, 8), dtype=torch.float64) * 0.5
        q_r3_c = q_r3_base.clone().requires_grad_(True)
        k_r3_c = k_r3_base.clone().requires_grad_(True)
        v_r3_c = v_r3_base.clone().requires_grad_(True)
        o_r3_c, _ = am_r3._compute_paged_secant(q_r3_c, k_r3_c, v_r3_c, None, need_cert=True)
        o_r3_c[:, 0].sum().backward()
        mid_t = t_r3 // 2
        for bad_q_val in (float("inf"), float("nan")):
            q_r3_b = q_r3_base.clone()
            q_r3_b[:, mid_t, 0, 0] = bad_q_val
            q_r3_b.requires_grad_(True)
            k_r3_b = k_r3_base.clone().requires_grad_(True)
            v_r3_b = v_r3_base.clone().requires_grad_(True)
            o_r3_b, cert_r3_b = am_r3._compute_paged_secant(q_r3_b, k_r3_b, v_r3_b, None, need_cert=True)
            if bool(cert_r3_b["all_certified"]) or (not math.isinf(float(cert_r3_b["eps_r"][0, mid_t, 0].item()))):
                raise AssertionError(f"Round-3 B1 T={t_r3} bad_q={bad_q_val}: failed to fail closed at mid_t")
            o_r3_b[:, 0].sum().backward()
            for nm_g, g_b, g_c in (
                ("q", q_r3_b.grad, q_r3_c.grad),
                ("k", k_r3_b.grad, k_r3_c.grad),
                ("v", v_r3_b.grad, v_r3_c.grad),
            ):
                assert g_b is not None and g_c is not None
                if not bool(torch.isfinite(g_b[:, 0]).all().item()):
                    raise AssertionError(f"Round-3 B1 T={t_r3} bad_q={bad_q_val}: nonfinite token-0 {nm_g}.grad")
                _assert_finite_le(
                    float((g_b[:, 0] - g_c[:, 0]).abs().max().item()),
                    1.0e-12,
                    f"Round-3 B1 T={t_r3} bad_q={bad_q_val} token-0 {nm_g}.grad parity",
                )

    # 12c2. B2 Large-workload exact value-difference & adaptive-opening parity counterexample!
    # Exact analytical construction (`B=8, H=8, d=256, W=P=16, r=4, tol=0.6`, 32-tok doc + singleton docs,
    # total B*H*T*T*d_h = 8*8*34*34*256 = 18.9M > 4M forcing the bounded-memory striped/centroid-shifted path!):
    am_b2_lg = PositiveNullAnchorPagedAttentionV70(
        hidden_size=2048, num_q_heads=8, num_kv_heads=2, head_dim=256,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=16, page_size=16, secant_rank=4, page_open_tol=0.6,
    ).double()
    t_b2_lg = 34  # 32-token doc [0..31] + 2 singleton docs [32], [33] -> B*H*T*T*d_h = 18.9M > 4M!
    q_b2_lg = torch.zeros((8, t_b2_lg, 8, 256), dtype=torch.float64)
    k_b2_lg = torch.zeros((8, t_b2_lg, 8, 256), dtype=torch.float64)
    v_b2_lg = torch.zeros((8, t_b2_lg, 8, 256), dtype=torch.float64)
    k_b2_lg[:, 0, :, 0] = 1.0
    k_b2_lg[:, 1, :, 0] = -1.0
    v_b2_lg[:, :16, :, 0] = 3.0
    v_b2_lg[:, 16:32, :, 0] = 2.0
    q_b2_lg[:, 31, :, 0] = 16.0  # q_s = 16 / sqrt(256) = 1.0 -> Delta_c = 1.0!
    doc_b2_lg = torch.zeros((8, t_b2_lg), dtype=torch.long)
    doc_b2_lg[:, 32] = 1
    doc_b2_lg[:, 33] = 2
    seg_b2_lg = _compute_doc_segment_ids(doc_b2_lg)
    out_b2_lg, cert_b2_lg = am_b2_lg._compute_paged_secant(q_b2_lg, k_b2_lg, v_b2_lg, seg_b2_lg)
    # Oracle on slice [0:1, :, 0:1, :] (all 8x8 batch/head slices are identical!)
    out_b2_o, cert_b2_o = _paged_secant_scalar_oracle(
        am_b2_lg, q_b2_lg[:1, :, :1, :], k_b2_lg[:1, :, :1, :], v_b2_lg[:1, :, :1, :], seg_b2_lg[:1, :]
    )
    b2_lg_out_diff = float((out_b2_lg[0, :, 0, :] - out_b2_o[0, :, 0, :]).abs().max().item())
    b2_lg_eps_diff = float((cert_b2_lg["eps_r"][0, :, 0] - cert_b2_o["eps_r"][0, :, 0]).abs().max().item())
    _assert_finite_le(b2_lg_out_diff, 1.0e-11, "B2 large-workload exact value-diff output parity")
    _assert_finite_le(b2_lg_eps_diff, 1.0e-11, "B2 large-workload exact value-diff eps_r parity")
    if int(cert_b2_lg["opened_pages"]) != 64 * int(cert_b2_o["opened_pages"]) or int(cert_b2_lg["opened_pages"]) != 0:
        raise AssertionError(
            f"B2 large-workload spurious page opening: vec={cert_b2_lg['opened_pages']} vs 64*oracle={64 * int(cert_b2_o['opened_pages'])}"
        )
    # Also verify non-constant remote page values on large-workload striped path (B=8, H=8, T=34, d=256),
    # BOTH unit scale (abs <= 1e-11) AND huge common offset=1e6 (rel <= 1e-13, immune to offset cancellation!)
    torch.manual_seed(7256)
    q_b2_r = torch.randn((8, 34, 8, 256), dtype=torch.float64) * 0.2
    k_b2_r = torch.randn((8, 34, 8, 256), dtype=torch.float64) * 0.2
    v_b2_r0 = torch.randn((8, 34, 8, 256), dtype=torch.float64) * 0.5
    out_b2_r0v, cert_b2_r0v = am_b2_lg._compute_paged_secant(q_b2_r, k_b2_r, v_b2_r0, seg_b2_lg)
    out_b2_r0o, cert_b2_r0o = _paged_secant_scalar_oracle(
        am_b2_lg, q_b2_r[:1, :, :1, :], k_b2_r[:1, :, :1, :], v_b2_r0[:1, :, :1, :], seg_b2_lg[:1, :]
    )
    _assert_finite_le(
        float((out_b2_r0v[0, :, 0, :] - out_b2_r0o[0, :, 0, :]).abs().max().item()),
        1.0e-11,
        "B2 large-workload non-constant unit-scale output parity",
    )
    _assert_finite_le(
        float((cert_b2_r0v["eps_r"][0, :, 0] - cert_b2_r0o["eps_r"][0, :, 0]).abs().max().item()),
        1.0e-11,
        "B2 large-workload non-constant unit-scale eps_r parity",
    )
    v_b2_r = v_b2_r0 + 1.0e6  # huge common offset (1 FP64 ULP ~ 1.16e-10; tests offset-cancellation immunity!)
    out_b2_rv, cert_b2_rv = am_b2_lg._compute_paged_secant(q_b2_r, k_b2_r, v_b2_r, seg_b2_lg)
    out_b2_ro, cert_b2_ro = _paged_secant_scalar_oracle(
        am_b2_lg, q_b2_r[:1, :, :1, :], k_b2_r[:1, :, :1, :], v_b2_r[:1, :, :1, :], seg_b2_lg[:1, :]
    )
    _assert_finite_le(
        float((out_b2_rv[0, :, 0, :] - out_b2_ro[0, :, 0, :]).abs().max().item()) / 1.0e6,
        1.0e-13,
        "B2 large-workload non-constant offset=1e6 rel output parity",
    )
    _assert_finite_le(
        float((cert_b2_rv["eps_r"][0, :, 0] - cert_b2_ro["eps_r"][0, :, 0]).abs().max().item()),
        1.0e-9,
        "B2 large-workload non-constant offset=1e6 eps_r parity",
    )

    # 12d. Long-context striped path (`seq_len = 544 > 512`, O(B*H*T*(W+P+N_p)) linear memory!)
    torch.manual_seed(7544)
    q_lc = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.25
    k_lc = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.25
    v_lc = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.5
    doc_lc = torch.zeros((1, 544), dtype=torch.long)
    doc_lc[:, 270:] = 1
    seg_lc = _compute_doc_segment_ids(doc_lc)
    for tol_lc in (None, 0.5):
        am_lc = PositiveNullAnchorPagedAttentionV70(
            hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
            partial_rotary_factor=0.25, default_mode="paged_secant",
            window_size=16, page_size=16, secant_rank=2, page_open_tol=tol_lc,
        ).double()
        out_lc, cert_lc = am_lc._compute_paged_secant(q_lc, k_lc, v_lc, seg_lc)
        out_lc_ex, _ = am_lc._compute_anchor_exact(q_lc, k_lc, v_lc, seg_lc)
        err_lc = _scaled_l2_norm(out_lc - out_lc_ex, dim=-1)
        if not (bool(cert_lc["all_certified"]) and bool(cert_lc["tol_satisfied"]) and bool((err_lc <= cert_lc["eps_r"]).all().item())):
            raise AssertionError(f"Long-context T=544 tol={tol_lc} cert violated: {cert_lc}")

    # 12e. AST Purity Audit (`#666`/`#698`): STRICTLY 0 `.cpu()`, `.item()`, `.tolist()`, `.numpy()`, `while` loops!
    forbidden_attrs = {"cpu", "item", "tolist", "numpy"}
    for meth_obj in (
        PositiveNullAnchorPagedAttentionV70._compute_paged_secant,
        PositiveNullAnchorPagedAttentionV70._compute_paged_secant_fast_fp32,
        PositiveNullAnchorPagedAttentionV70._paged_secant_partition,
    ):
        tree_m = ast.parse(textwrap.dedent(inspect.getsource(meth_obj)))
        for node_m in ast.walk(tree_m):
            if isinstance(node_m, ast.While):
                raise AssertionError(f"AST purity violation: while-loop found in {meth_obj.__name__}")
            if isinstance(node_m, ast.Call) and isinstance(node_m.func, ast.Attribute) and node_m.func.attr in forbidden_attrs:
                raise AssertionError(f"AST purity violation: .{node_m.func.attr}() found in {meth_obj.__name__}")

    # 12f. Live Runtime Host-Sync Trap (`#666`/`#698`): monkeypatch Tensor.{cpu,item,tolist,numpy} -> 0 calls allowed!
    orig_t_cpu = torch.Tensor.cpu
    orig_t_item = torch.Tensor.item
    orig_t_tolist = torch.Tensor.tolist
    orig_t_numpy = torch.Tensor.numpy
    sync_calls: list[str] = []

    def _make_sync_trap(name_s: str):
        def _trapped(self_t: Any, *args_t: Any, **kwargs_t: Any) -> Any:
            sync_calls.append(name_s)
            raise AssertionError(f"Runtime host-sync trap triggered: Tensor.{name_s}() called inside _compute_paged_secant!")
        return _trapped

    am_trap_none = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=None,
    ).double()
    am_trap_tol = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=0.25,
    ).double()
    am_trap_bf16 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=160, num_q_heads=2, num_kv_heads=1, head_dim=80,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=3, page_size=6, secant_rank=2, page_open_tol=None,
    ).to(torch.bfloat16)
    am_trap_r0 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=0, page_open_tol=None,
    )
    q_tr = torch.randn(2, 19, 4, 8, dtype=torch.float64, requires_grad=True)
    k_tr = torch.randn(2, 19, 4, 8, dtype=torch.float64, requires_grad=True)
    v_tr = torch.randn(2, 19, 4, 8, dtype=torch.float64, requires_grad=True)
    seg_tr = _compute_doc_segment_ids(torch.cat([torch.zeros((2, 11), dtype=torch.long), torch.ones((2, 8), dtype=torch.long)], dim=1))
    q_tr_bf = torch.randn(2, 15, 2, 80, dtype=torch.bfloat16, requires_grad=True)
    k_tr_bf = torch.randn(2, 15, 2, 80, dtype=torch.bfloat16, requires_grad=True)
    v_tr_bf = torch.randn(2, 15, 2, 80, dtype=torch.bfloat16, requires_grad=True)
    mdl_trap_cfg = ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=1, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.25, use_clos3=False, attn_mode="paged_secant",
        window_size=4, page_size=4, secant_rank=2, page_open_tol=None, tie_word_embeddings=True,
    )
    mdl_trap = ChordV70Model(mdl_trap_cfg).to(torch.bfloat16)
    ids_trap = torch.randint(0, 64, (2, 19), dtype=torch.long)

    torch.Tensor.cpu = _make_sync_trap("cpu")  # type: ignore[method-assign]
    torch.Tensor.item = _make_sync_trap("item")  # type: ignore[method-assign]
    torch.Tensor.tolist = _make_sync_trap("tolist")  # type: ignore[method-assign]
    torch.Tensor.numpy = _make_sync_trap("numpy")  # type: ignore[method-assign]
    try:
        o_t1, c_t1 = am_trap_none._compute_paged_secant(q_tr, k_tr, v_tr, seg_tr)
        o_t1.sum().backward()
        o_t2, c_t2 = am_trap_tol._compute_paged_secant(q_tr.detach().requires_grad_(True), k_tr.detach().requires_grad_(True), v_tr.detach().requires_grad_(True), seg_tr)
        o_t2.sum().backward()
        o_t3, _ = am_trap_bf16._compute_paged_secant(q_tr_bf, k_tr_bf, v_tr_bf, None, need_cert=False)
        o_t3.float().sum().backward()
        o_t4, _ = am_trap_r0._compute_paged_secant(q_tr.detach().float(), k_tr.detach().float(), v_tr.detach().float(), seg_tr)
        o_mdl = mdl_trap(ids_trap, doc_ids=seg_tr, attn_mode="paged_secant", return_trace=False)
        o_mdl.float().sum().backward()
    finally:
        torch.Tensor.cpu = orig_t_cpu  # type: ignore[method-assign]
        torch.Tensor.item = orig_t_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_t_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_t_numpy  # type: ignore[method-assign]

    if sync_calls:
        raise AssertionError(f"Runtime host-sync trap recorded calls: {sync_calls}")
    # Verify _LazyPagedSecantCert materializes exact Python float/bool/int types AFTER exiting trap!
    if not (
        isinstance(c_t2, dict)
        and isinstance(c_t2["all_certified"], bool)
        and isinstance(c_t2["tol_satisfied"], bool)
        and isinstance(c_t2["eps_r_max"], float)
        and isinstance(c_t2["opened_pages"], int)
        and isinstance(c_t2["total_remote_pages"], int)
        and bool(c_t2["all_certified"])
        and bool(c_t2["tol_satisfied"])
        and int(c_t2["opened_pages"]) > 0
        and c_t2.copy()["opened_pages"] == c_t2["opened_pages"]
    ):
        raise AssertionError(f"_LazyPagedSecantCert post-trap materialization failed: {c_t2}")

    # 13. Nonuniform `per_layer_ffn_sizes` hook (`#718` Track 2): validation, model shapes,
    #     JSON round-trip (`to_dict`/`from_dict`), exact `parameter_summary()` & `forward_flops()`.
    nonunif_widths = (48, 32, 64, 40, 24, 56, 36, 52)
    cfg_nonunif = ChordV70Config(
        vocab_size=64,
        hidden_size=32,
        n_macro_blocks=2,
        delta_per_macro=3,
        ffn_size=44,
        delta_num_k_heads=2,
        delta_num_v_heads=4,
        delta_head_k_dim=(8, 12),
        delta_head_v_dim=(12, 8),
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        use_clos3=False,
        tie_word_embeddings=True,
        absorbed_rms_gains=False,
        per_layer_ffn_sizes=nonunif_widths,
    )
    cfg_rt = ChordV70Config.from_dict(json.loads(json.dumps(cfg_nonunif.to_dict())))
    if cfg_rt != cfg_nonunif:
        raise AssertionError(f"ChordV70Config JSON round-trip mismatch: {cfg_rt} vs {cfg_nonunif}")
    m_nonunif = ChordV70Model(cfg_nonunif)
    for m_i in range(cfg_nonunif.n_macro_blocks):
        for j_i in range(cfg_nonunif.delta_per_macro):
            w_exp = nonunif_widths[m_i * 4 + j_i]
            if m_nonunif.macro_blocks[m_i].deltas[j_i].mlp.ffn_size != w_exp:
                raise AssertionError(f"Delta FFN width mismatch at ({m_i},{j_i})")
        w_exp_a = nonunif_widths[m_i * 4 + 3]
        if m_nonunif.macro_blocks[m_i].attn.mlp.ffn_size != w_exp_a:
            raise AssertionError(f"Attn FFN width mismatch at macro {m_i}")
    # Verify exact parameter_summary() across uniform, nonuniform, tied/untied, Clos-3, osc-RoPE, rails
    for chk_cfg in (
        cfg_nonunif,
        ChordV70Config(vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=2, ffn_size=48, use_clos3=True, clos_b=4),
        ChordV70Config(
            vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=2, ffn_size=32,
            use_clos3=False, use_oscillatory_rope=True, osc_pairs=4, use_reversible_rails=True,
            ffn_stages_per_rail=2, absorbed_rms_gains=False, tie_word_embeddings=False,
            per_layer_ffn_sizes=(24, 40, 36),
        ),
    ):
        chk_m = ChordV70Model(chk_cfg)
        ps = chk_cfg.parameter_summary()
        actual_p = count_parameters(chk_m)
        if ps["total_params"] != actual_p:
            raise AssertionError(f"parameter_summary mismatch: {ps['total_params']} vs actual {actual_p} for {chk_cfg}")
    # Verify forward + backward + return_trace on nonuniform model & exact FFN FLOPs conservation
    inp_nu = torch.randint(0, 64, (2, 16))
    logits_nu, tr_nu = m_nonunif(inp_nu, return_trace=True)
    logits_nu.sum().backward()
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all().item()) for p in m_nonunif.parameters()):
        raise AssertionError("Nonuniform per_layer_ffn_sizes backward produced missing or non-finite grad")
    cfg_unif_same_budget = ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=3, ffn_size=44,
        delta_num_k_heads=2, delta_num_v_heads=4, delta_head_k_dim=(8, 12), delta_head_v_dim=(12, 8),
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8, use_clos3=False,
        tie_word_embeddings=True, absorbed_rms_gains=False, per_layer_ffn_sizes=None,
    )
    # sum(nonunif_widths) == 352 == 8 * 44 -> identical FFN params & FLOPs!
    if cfg_nonunif.parameter_summary()["ffn_params"] != cfg_unif_same_budget.parameter_summary()["ffn_params"]:
        raise AssertionError("Same-budget nonuniform vs uniform FFN param mismatch")
    if cfg_nonunif.forward_flops(64)["ffn_flops_per_tok"] != cfg_unif_same_budget.forward_flops(64)["ffn_flops_per_tok"]:
        raise AssertionError("Same-budget nonuniform vs uniform FFN FLOPs mismatch")
    # Fail-closed validation checks
    for bad_ffn in ((32, 32), (32, 0, 32, 32), (32, -8, 32, 32), (True, 32, 32, 32), (32.0, 32, 32, 32), "32,32,32,32"):
        try:
            ChordV70Config(n_macro_blocks=1, delta_per_macro=3, per_layer_ffn_sizes=bad_ffn)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for invalid per_layer_ffn_sizes={bad_ffn!r}")
    for bad_m, bad_s in ((-1, 0), (2, 0), (0, -1), (0, 4), (True, 0)):
        try:
            cfg_nonunif.ffn_size_for_layer(bad_m, bad_s)
        except IndexError:
            pass
        else:
            raise AssertionError(f"Expected IndexError for ffn_size_for_layer({bad_m!r}, {bad_s!r})")
    try:
        ChordV70Config.from_dict({**cfg_nonunif.to_dict(), "unknown_extra_key": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unknown key in ChordV70Config.from_dict")
    for bad_patch in (
        {"use_reversible_rails": "false"},
        {"use_clos3": 1},
        {"ffn_size": 3.5},
        {"vocab_size": True},
        {"hidden_size": None},
        {"rope_theta": "10000"},
        {"rope_theta": True},
        {"page_open_tol": float("nan")},
        {"attn_mode": 123},
        {"delta_head_k_dim": "8"},
        {"per_layer_ffn_sizes": "48,32,64,40,24,56,36,52"},
        {"sink_tokens": -1},
        {"sink_tokens": True},
        {"sink_tokens": 2.5},
        {"page_outliers": -1},
        {"page_outliers": False},
        {"page_outliers": 1.0},
    ):
        try:
            ChordV70Config.from_dict({**cfg_nonunif.to_dict(), **bad_patch})
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError in ChordV70Config.from_dict for {bad_patch!r}")

    # 14. Chord v7.3 Unified Grouped-Paged Estimator (`attn_mode="grouped_paged"`):
    #     independent expanded-token surrogate oracle (forward + 5-way autograd), tie-breaking,
    #     dual Lean 4 `closedPages` + `ratioCert` certificates, nonfinite/subnormal isolation,
    #     buffer precision/legacy checkpoint compat, exact O(1) FLOPs, and `#666`/`#786` purity traps!
    def _grouped_paged_scalar_oracle(
        q_o: torch.Tensor,
        k_o: torch.Tensor,
        v_o: torch.Tensor,
        seg_o: torch.Tensor | None,
        beta_o: torch.Tensor,
        bias_o: torch.Tensor,
        *,
        sink_sz: int,
        win_sz: int,
        page_sz: int,
        page_outliers: int,
    ) -> torch.Tensor:
        """Independent token-level surrogate-score oracle matching Lean `grouped_eq: grouped I a v = mix (a o I) v`."""
        b_o, t_o, h_qo, d_ko = q_o.shape
        h_ko = int(k_o.size(2))
        h_vo = int(v_o.size(2))
        d_vo = int(v_o.size(3))
        scale_o = 1.0 / math.sqrt(float(d_ko))
        k_full_o = k_o.repeat_interleave(h_qo // h_ko, dim=2) if h_ko < h_qo else k_o
        v_full_o = v_o.repeat_interleave(h_qo // h_vo, dim=2) if h_vo < h_qo else v_o
        out_rows: list[list[list[torch.Tensor]]] = []
        for bi in range(b_o):
            segs = [0] * t_o if seg_o is None else [int(seg_o[bi, ti].item()) for ti in range(t_o)]
            # Contiguous segment bounds
            s_start = [0] * t_o
            s_end = [t_o] * t_o
            cur_s = 0
            for ti in range(t_o):
                if ti > 0 and segs[ti] != segs[ti - 1]:
                    for u in range(cur_s, ti):
                        s_end[u] = ti
                    cur_s = ti
                s_start[ti] = cur_s
            for u in range(cur_s, t_o):
                s_end[u] = t_o
            b_rows: list[list[torch.Tensor]] = []
            for ti in range(t_o):
                st = s_start[ti]
                wl = max(st, ti - (win_sz - 1))
                re = st + ((wl - st) // page_sz) * page_sz
                t_rows: list[torch.Tensor] = []
                for hi in range(h_qo):
                    q_vec = q_o[bi, ti, hi] * scale_o
                    # Build exact disjoint partition of [st..ti] -> list of (group_indices, is_compressed)
                    groups: list[tuple[list[int], bool]] = []
                    # Local exact window [re..ti]
                    for j in range(re, ti + 1):
                        groups.append(([j], False))
                    # Remote full pages [st, st+P), ..., [re-P, re)
                    for p0 in range(st, re, page_sz):
                        sinks_p = [j for j in range(p0, p0 + page_sz) if (j - st) < sink_sz]
                        cands_p = [j for j in range(p0, p0 + page_sz) if (j - st) >= sink_sz]
                        for j in sinks_p:
                            groups.append(([j], False))
                        rem_c = list(cands_p)
                        for _ in range(min(page_outliers, max(0, page_sz - 1))):
                            if len(rem_c) < 2:
                                break
                            k_m = sum(k_full_o[bi, j, hi].detach() for j in rem_c) / float(len(rem_c))
                            best_j = rem_c[0]
                            best_d = -1.0
                            for j in rem_c:
                                dj = float(_scaled_l2_norm(k_full_o[bi, j, hi].detach() - k_m, dim=-1).item())
                                if dj > best_d:  # strict > enforces smallest-position tie-break!
                                    best_d = dj
                                    best_j = j
                            groups.append(([best_j], False))
                            rem_c.remove(best_j)
                        if len(rem_c) == 1:
                            groups.append((rem_c, False))
                        elif len(rem_c) > 1:
                            groups.append((rem_c, True))
                    # Verify exact disjoint partition of [st..ti]
                    covered = sorted(j for grp_js, _ in groups for j in grp_js)
                    if covered != list(range(st, ti + 1)):
                        raise AssertionError(f"Oracle partition mismatch at (b={bi}, t={ti}): {covered}")
                    # Token-level surrogate scores matching Lean `grouped_eq`
                    tok_scores: list[torch.Tensor] = []
                    tok_vals: list[torch.Tensor] = []
                    for grp_js, is_comp in groups:
                        if not is_comp:
                            j0 = grp_js[0]
                            tok_scores.append(torch.dot(q_vec, k_full_o[bi, j0, hi]))
                            tok_vals.append(v_full_o[bi, j0, hi])
                        else:
                            c_g = sum(k_full_o[bi, j, hi] for j in grp_js) / float(len(grp_js))
                            a_g = beta_o[hi] * torch.dot(q_vec, c_g) + bias_o[hi]
                            for j in grp_js:
                                tok_scores.append(a_g)
                                tok_vals.append(v_full_o[bi, j, hi])
                    sc_t = torch.stack(tok_scores, dim=0)
                    vl_t = torch.stack(tok_vals, dim=0)
                    w_t = torch.softmax(sc_t, dim=0)
                    t_rows.append(torch.matmul(w_t, vl_t))
                b_rows.append(t_rows)
            out_rows.append(b_rows)
        return torch.stack([torch.stack([torch.stack(tr, dim=0) for tr in br], dim=0) for br in out_rows], dim=0)

    # 14a. FP64 Forward + 5-way Autograd Parity across (S, W, P, page_outliers), GQA & arbitrary d_v!
    gp_oracle_out_max = 0.0
    gp_oracle_grad_max = 0.0
    gp_seg = _compute_doc_segment_ids(
        torch.tensor(
            [
                [0] * 14 + [1] * 11,
                [0] * 5 + [1] * 20,
            ],
            dtype=torch.long,
        )
    )
    gp_cases = (
        (0, 4, 4, 0, 2, 2, 8),
        (4, 4, 4, 0, 2, 2, 8),
        (4, 6, 8, 1, 2, 2, 8),
        (3, 4, 4, 1, 2, 1, 13),  # Track C arbitrary d_v=13 & H_v=1!
        (2, 4, 4, 1, 4, 2, 8),
        (6, 4, 4, 1, 2, 4, 11),  # S > P and H_v=H_q > H_k!
        (4, 4, 8, 2, 2, 2, 8),   # page_outliers = 2!
        (4, 4, 1, 1, 2, 2, 8),   # P = 1 exact!
    )
    for ci, (s_c, w_c, p_c, ko_c, hk_c, hv_c, dv_c) in enumerate(gp_cases):
        torch.manual_seed(7300 + ci)
        am_gp = PositiveNullAnchorPagedAttentionV70(
            hidden_size=32,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=8,
            partial_rotary_factor=0.25,
            default_mode="grouped_paged",
            window_size=w_c,
            page_size=p_c,
            sink_tokens=s_c,
            page_outliers=ko_c,
        ).double()
        with torch.no_grad():
            am_gp.grouped_page_beta.copy_(torch.tensor([0.75, 1.0, 1.15, 0.6], dtype=torch.float64))
            am_gp.grouped_page_bias.copy_(torch.tensor([-0.35, 0.0, 0.42, -0.18], dtype=torch.float64))
        am_gp.grouped_page_beta.requires_grad_(True)
        am_gp.grouped_page_bias.requires_grad_(True)

        q_g = (torch.randn(2, 25, 4, 8, dtype=torch.float64) * 0.4).requires_grad_(True)
        k_g = (torch.randn(2, 25, hk_c, 8, dtype=torch.float64) * 0.4).requires_grad_(True)
        v_g = (torch.randn(2, 25, hv_c, dv_c, dtype=torch.float64) * 0.6).requires_grad_(True)
        w_loss = torch.randn(2, 25, 4, dv_c, dtype=torch.float64)

        out_gp, cert_gp = am_gp._compute_grouped_paged(q_g, k_g, v_g, gp_seg, need_cert=True)
        (out_gp * w_loss).sum().backward()
        grads_v = (
            q_g.grad.detach().clone(),  # type: ignore[union-attr]
            k_g.grad.detach().clone(),  # type: ignore[union-attr]
            v_g.grad.detach().clone(),  # type: ignore[union-attr]
            am_gp.grouped_page_beta.grad.detach().clone(),  # type: ignore[union-attr]
            am_gp.grouped_page_bias.grad.detach().clone(),  # type: ignore[union-attr]
        )

        q_o = q_g.detach().clone().requires_grad_(True)
        k_o = k_g.detach().clone().requires_grad_(True)
        v_o = v_g.detach().clone().requires_grad_(True)
        beta_o = am_gp.grouped_page_beta.detach().clone().requires_grad_(True)
        bias_o = am_gp.grouped_page_bias.detach().clone().requires_grad_(True)
        out_o = _grouped_paged_scalar_oracle(
            q_o, k_o, v_o, gp_seg, beta_o, bias_o, sink_sz=s_c, win_sz=w_c, page_sz=p_c, page_outliers=ko_c
        )
        (out_o * w_loss).sum().backward()
        grads_o = (q_o.grad, k_o.grad, v_o.grad, beta_o.grad, bias_o.grad)

        od = float((out_gp.detach() - out_o.detach()).abs().max().item())
        gp_oracle_out_max = max(gp_oracle_out_max, od)
        _assert_finite_le(od, 1.0e-13, f"grouped_paged oracle forward parity case {ci}")
        for gi, (gv, go) in enumerate(zip(grads_v, grads_o)):
            if go is None:
                if float(gv.abs().max().item()) != 0.0:
                    raise AssertionError(f"Expected 0 grad[{gi}] when oracle unused (case {ci}), got {gv}")
                continue
            gd = float((gv - go).abs().max().item())
            gp_oracle_grad_max = max(gp_oracle_grad_max, gd)
            _assert_finite_le(gd, 1.0e-12, f"grouped_paged oracle grad[{gi}] parity case {ci}")

        # Verify BOTH Lean 4 certificates (`closedPages` + `ratioCert`) vs exact dense attention!
        k_ex_g = k_g.detach().repeat_interleave(4 // hk_c, dim=2) if hk_c < 4 else k_g.detach()
        v_ex_g = v_g.detach().repeat_interleave(4 // hv_c, dim=2) if hv_c < 4 else v_g.detach()
        out_ex_g, _ = am_gp._compute_anchor_exact(q_g.detach(), k_ex_g, v_ex_g, gp_seg)
        err_g = _scaled_l2_norm(out_gp.detach() - out_ex_g, dim=-1)
        if not (
            cert_gp["mode"] == "grouped_paged"
            and bool(cert_gp["all_certified"])
            and bool(cert_gp["tol_satisfied"])
            and int(cert_gp["opened_pages"]) == 0
            and bool((err_g <= cert_gp["eps_r"]).all().item())
            and bool((err_g <= cert_gp["eps_r_closed_pages"]).all().item())
            and bool((err_g <= cert_gp["eps_r_ratio_cert"]).all().item())
            and float((cert_gp["eps_r"] - torch.minimum(cert_gp["eps_r_closed_pages"], cert_gp["eps_r_ratio_cert"])).abs().max().item()) == 0.0
        ):
            raise AssertionError(f"grouped_paged cert violation on case {ci}: max_err={float(err_g.max().item())}, cert={cert_gp}")

        # Exact-singleton degeneracies MUST have eps_r_analytical_max == 0.0!
        if p_c == 1:
            if float(cert_gp["eps_r_analytical_max"]) != 0.0:
                raise AssertionError(f"Expected 0.0 analytical error for P=1, got {cert_gp['eps_r_analytical_max']}")
            _assert_finite_le(float(err_g.max().item()), 1.0e-13, "P=1 exact dense match")

    # 14b. Exact smallest-position tie-breaking for static outlier + all-singleton exactness (P=2, K=1)
    am_tie = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=4, page_size=8, sink_tokens=0, page_outliers=1,
    ).double()
    k_tie = torch.zeros((1, 16, 1, 8), dtype=torch.float64)
    k_tie[0, 1, 0, 0] = 10.0  # identical farthest outlier at local idx 1
    k_tie[0, 5, 0, 0] = 10.0  # identical farthest outlier at local idx 5
    summ_tie = am_tie.build_grouped_paged_summaries(k_tie, None, None)
    if int(summ_tie["page_outlier_local_idx"][0, 0, 0, 0].item()) != 1:
        raise AssertionError(
            f"Static outlier tie-break violated smallest-position rule: got {int(summ_tie['page_outlier_local_idx'][0, 0, 0, 0].item())}"
        )
    am_p2k1 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=4, page_size=2, sink_tokens=2, page_outliers=1,
    ).double()
    torch.manual_seed(7310)
    q_p2 = torch.randn(1, 14, 2, 8, dtype=torch.float64)
    k_p2 = torch.randn(1, 14, 1, 8, dtype=torch.float64)
    v_p2 = torch.randn(1, 14, 1, 8, dtype=torch.float64)
    o_p2, c_p2 = am_p2k1._compute_grouped_paged(q_p2, k_p2, v_p2, None, need_cert=True)
    o_p2_ex, _ = am_p2k1._compute_anchor_exact(q_p2, k_p2.repeat_interleave(2, dim=2), v_p2.repeat_interleave(2, dim=2), None)
    _assert_finite_le(float((o_p2 - o_p2_ex).abs().max().item()), 1.0e-13, "P=2 K=1 exactness")
    if float(c_p2["eps_r_analytical_max"]) != 0.0:
        raise AssertionError(f"Expected 0.0 analytical err for P=2 K=1, got {c_p2['eps_r_analytical_max']}")

    # 14c. Page-sensitive `ratioCert` sharpness (`ratioCert << closedPages`), extreme D_g fallback,
    #      offset=1e6 shift-invariance, BF16/FP16/FP32 dtypes, and long-context T=544 striped cert!
    am_sharp = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=0, page_outliers=0,
    ).double()
    q_sh = torch.zeros((1, 8, 2, 8), dtype=torch.float64)
    k_sh = torch.zeros((1, 8, 1, 8), dtype=torch.float64)
    v_sh = torch.zeros((1, 8, 1, 8), dtype=torch.float64)
    q_sh[:, 7, :, 0] = 4.0 * math.sqrt(8.0)  # q_s = [4, 0, ...]
    k_sh[:, 4:8, :, 0] = 3.0  # local exact tokens have score +12
    k_sh[:, 0:4, :, 0] = -1.5  # irrelevant remote page center score -6
    k_sh[:, 0, :, 1] = 1.0
    k_sh[:, 1, :, 1] = -1.0  # radius r_g = 1 -> D_g = 4 -> closedPages saturates near 2*M!
    v_sh[:, 0:4, :, 0] = 5.0
    v_sh[:, 4:8, :, 0] = -5.0
    o_sh, c_sh = am_sharp._compute_grouped_paged(q_sh, k_sh, v_sh, None, need_cert=True)
    o_sh_ex, _ = am_sharp._compute_anchor_exact(q_sh, k_sh.repeat_interleave(2, dim=2), v_sh.repeat_interleave(2, dim=2), None)
    err_sh = float(_scaled_l2_norm(o_sh - o_sh_ex, dim=-1)[0, 7, 0].item())
    cl_sh = float(c_sh["eps_r_closed_pages"][0, 7, 0].item())
    rc_sh = float(c_sh["eps_r_ratio_cert"][0, 7, 0].item())
    if not (err_sh <= rc_sh and err_sh <= cl_sh and rc_sh < 0.05 * cl_sh):
        raise AssertionError(f"ratioCert sharpness failed: err={err_sh}, ratio={rc_sh}, closed={cl_sh}")

    # Extreme D_g = 800: ratioCert shifts to +inf while closedPages stays strictly finite & sound!
    k_ext_d = k_sh.clone()
    k_ext_d[:, 0, :, 1] = 200.0
    k_ext_d[:, 1, :, 1] = -200.0
    o_ed, c_ed = am_sharp._compute_grouped_paged(q_sh, k_ext_d, v_sh, None, need_cert=True)
    o_ed_ex, _ = am_sharp._compute_anchor_exact(q_sh, k_ext_d.repeat_interleave(2, dim=2), v_sh.repeat_interleave(2, dim=2), None)
    err_ed = _scaled_l2_norm(o_ed - o_ed_ex, dim=-1)
    if not (bool(c_ed["all_certified"]) and bool((err_ed <= c_ed["eps_r"]).all().item()) and math.isinf(float(c_ed["eps_r_ratio_cert"][0, 7, 0].item())) and math.isfinite(float(c_ed["eps_r_closed_pages"][0, 7, 0].item()))):
        raise AssertionError(f"Extreme D_g fallback failed: {c_ed}")

    # Shift-invariance on v + 1e6 + BF16/FP16/FP32 certified soundness + long-context T=544!
    torch.manual_seed(7320)
    am_lc_gp = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="grouped_paged",
        window_size=16, page_size=8, sink_tokens=4, page_outliers=1,
    )
    with torch.no_grad():
        am_lc_gp.grouped_page_beta.copy_(torch.tensor([0.92, 0.85, 1.05, 0.98]))
        am_lc_gp.grouped_page_bias.copy_(torch.tensor([0.12, -0.08, 0.05, -0.15]))
    for dt_gp in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        am_dt_gp = PositiveNullAnchorPagedAttentionV70(
            hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
            partial_rotary_factor=0.25, default_mode="grouped_paged",
            window_size=8, page_size=4, sink_tokens=4, page_outliers=1,
        ).to(dt_gp)
        with torch.no_grad():
            am_dt_gp.grouped_page_beta.copy_(torch.tensor([0.9, 1.0, 1.1, 0.85], dtype=am_dt_gp.grouped_page_beta.dtype))
            am_dt_gp.grouped_page_bias.copy_(torch.tensor([-0.1, 0.0, 0.2, -0.05], dtype=am_dt_gp.grouped_page_bias.dtype))
        q_dtg = (torch.randn(2, 24, 4, 8) * 0.35).to(dt_gp)
        k_dtg = (torch.randn(2, 24, 2, 8) * 0.35).to(dt_gp)
        v_dtg = (torch.randn(2, 24, 2, 8) * 0.5).to(dt_gp)
        o_dtg, c_dtg = am_dt_gp._compute_grouped_paged(q_dtg, k_dtg, v_dtg, None, need_cert=True)
        o_dtg_ex, _ = am_dt_gp._compute_anchor_exact(
            q_dtg.double(), k_dtg.double().repeat_interleave(2, dim=2), v_dtg.double().repeat_interleave(2, dim=2), None
        )
        err_dtg = _scaled_l2_norm(o_dtg.double() - o_dtg_ex, dim=-1)
        if not (bool(c_dtg["all_certified"]) and bool((err_dtg <= c_dtg["eps_r"]).all().item())):
            raise AssertionError(f"grouped_paged dtype={dt_gp} cert failed: max_err={float(err_dtg.max().item())}, max_cert={c_dtg['eps_r_max']}")
        if dt_gp in (torch.float32, torch.bfloat16):
            q_fg = q_dtg.detach().clone().requires_grad_(True)
            k_fg = k_dtg.detach().clone().requires_grad_(True)
            v_fg = v_dtg.detach().clone().requires_grad_(True)
            o_fast_gp, c_fast_gp = am_dt_gp._compute_grouped_paged(q_fg, k_fg, v_fg, None, need_cert=False)
            tol_fast = 1.0e-5 if dt_gp == torch.float32 else 1.5e-2
            _assert_finite_le(float((o_fast_gp.detach().double() - o_dtg.detach().double()).abs().max().item()), tol_fast, f"grouped_paged fast vs cert ({dt_gp})")
            if c_fast_gp.get("mode") != "grouped_paged":
                raise AssertionError(f"Expected fast cert mode='grouped_paged', got {c_fast_gp}")
            if dt_gp == torch.float32:
                w_fg = torch.randn_like(o_fast_gp)
                am_dt_gp.grouped_page_beta.requires_grad_(True)
                am_dt_gp.grouped_page_bias.requires_grad_(True)
                am_dt_gp.grouped_page_beta.grad = None
                am_dt_gp.grouped_page_bias.grad = None
                o_fast_gp2, _ = am_dt_gp._compute_grouped_paged(q_fg, k_fg, v_fg, None, need_cert=False)
                (o_fast_gp2 * w_fg).sum().backward()
                fg_grads = (
                    q_fg.grad.detach().clone(),  # type: ignore[union-attr]
                    k_fg.grad.detach().clone(),  # type: ignore[union-attr]
                    v_fg.grad.detach().clone(),  # type: ignore[union-attr]
                    am_dt_gp.grouped_page_beta.grad.detach().clone(),  # type: ignore[union-attr]
                    am_dt_gp.grouped_page_bias.grad.detach().clone(),  # type: ignore[union-attr]
                )
                q_cg = q_dtg.detach().clone().requires_grad_(True)
                k_cg = k_dtg.detach().clone().requires_grad_(True)
                v_cg = v_dtg.detach().clone().requires_grad_(True)
                am_dt_gp.grouped_page_beta.grad = None
                am_dt_gp.grouped_page_bias.grad = None
                o_cert_gp2, _ = am_dt_gp._compute_grouped_paged(q_cg, k_cg, v_cg, None, need_cert=True)
                (o_cert_gp2 * w_fg).sum().backward()
                cg_grads = (
                    q_cg.grad.detach().clone(),  # type: ignore[union-attr]
                    k_cg.grad.detach().clone(),  # type: ignore[union-attr]
                    v_cg.grad.detach().clone(),  # type: ignore[union-attr]
                    am_dt_gp.grouped_page_beta.grad.detach().clone(),  # type: ignore[union-attr]
                    am_dt_gp.grouped_page_bias.grad.detach().clone(),  # type: ignore[union-attr]
                )
                am_dt_gp.grouped_page_beta.requires_grad_(False)
                am_dt_gp.grouped_page_bias.requires_grad_(False)
                for g_i, (gf_i, gc_i) in enumerate(zip(fg_grads, cg_grads)):
                    _assert_finite_le(float((gf_i - gc_i).abs().max().item()), 1.0e-5, f"grouped_paged fast FP32 vs cert grad[{g_i}]")
    # Verify `.to(bfloat16)` preserves FP32 calibration buffers (NO BF16 quantization drift!)
    am_bf_buf = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, default_mode="grouped_paged"
    )
    with torch.no_grad():
        am_bf_buf.grouped_page_beta.copy_(torch.tensor([0.9531234, 1.0468765], dtype=torch.float32))
        am_bf_buf.grouped_page_bias.copy_(torch.tensor([-0.1234567, 0.2345678], dtype=torch.float32))
    am_bf_buf = am_bf_buf.to(torch.bfloat16)
    if am_bf_buf.grouped_page_beta.dtype != torch.float32 or am_bf_buf.grouped_page_bias.dtype != torch.float32:
        raise AssertionError("grouped_page_beta/bias unexpectedly downcast below FP32 on .to(bfloat16)")
    _assert_finite_le(float((am_bf_buf.grouped_page_beta - torch.tensor([0.9531234, 1.0468765])).abs().max().item()), 1.0e-7, "beta precision after .to(bfloat16)")
    am_bf_buf = am_bf_buf.double()
    if am_bf_buf.grouped_page_beta.dtype != torch.float64:
        raise AssertionError("grouped_page_beta failed to promote on .double()")

    # Legacy state_dict without grouped_page_beta/bias loads cleanly under strict=True & resets to 1/0!
    legacy_sd = {k_s: v_s for k_s, v_s in am_bf_buf.state_dict().items() if "grouped_page_" not in k_s}
    am_bf_buf.load_state_dict(legacy_sd, strict=True)
    if float((am_bf_buf.grouped_page_beta - 1.0).abs().max().item()) != 0.0 or float(am_bf_buf.grouped_page_bias.abs().max().item()) != 0.0:
        raise AssertionError("Legacy state_dict strict=True load did not reset grouped_page_beta/bias to 1/0")

    # Long-context T=544 striped path (also triggers large-workload exact_v_diff=False branch!) + offset=1e6!
    torch.manual_seed(7545)
    q_lcg = torch.randn(1, 544, 4, 8, dtype=torch.float64) * 0.25
    k_lcg = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.25
    v_lcg = torch.randn(1, 544, 2, 8, dtype=torch.float64) * 0.5 + 1.0e6
    out_lcg, cert_lcg = am_lc_gp.double()._compute_grouped_paged(q_lcg, k_lcg, v_lcg, seg_lc, need_cert=True)
    out_lcg_ex, _ = am_lc_gp.double()._compute_anchor_exact(q_lcg, k_lcg.repeat_interleave(2, dim=2), v_lcg.repeat_interleave(2, dim=2), seg_lc)
    err_lcg = _scaled_l2_norm(out_lcg - out_lcg_ex, dim=-1)
    if not (bool(cert_lcg["all_certified"]) and bool((err_lcg <= cert_lcg["eps_r"]).all().item()) and float(cert_lcg["eps_r_max"]) < 10.0):
        raise AssertionError(f"Long-context T=544 offset=1e6 grouped_paged cert failed: max_err={float(err_lcg.max().item())}, cert_max={cert_lcg['eps_r_max']}")

    # 14d. Nonfinite / subnormal fail-closed & cross-document / per-head isolation!
    am_iso_gp = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
    )
    torch.manual_seed(7330)
    q_ig = torch.randn(1, 20, 2, 8, dtype=torch.float32) * 0.3
    k_ig = torch.randn(1, 20, 1, 8, dtype=torch.float32) * 0.3
    v_ig = torch.randn(1, 20, 1, 8, dtype=torch.float32) * 0.5
    seg_ig = _compute_doc_segment_ids(torch.cat([torch.zeros((1, 10), dtype=torch.long), torch.ones((1, 10), dtype=torch.long)], dim=1))
    o_ig_cln, _ = am_iso_gp._compute_grouped_paged(q_ig, k_ig, v_ig, seg_ig, need_cert=False)
    k_ig_bad = k_ig.clone()
    k_ig_bad[0, 12, 0, 0] = float("nan")
    v_ig_bad = v_ig.clone()
    v_ig_bad[0, 13, 0, 0] = float("inf")
    o_ig_bad_f, _ = am_iso_gp._compute_grouped_paged(q_ig, k_ig_bad, v_ig_bad, seg_ig, need_cert=False)
    o_ig_bad_c, c_ig_bad = am_iso_gp._compute_grouped_paged(q_ig.double(), k_ig_bad.double(), v_ig_bad.double(), seg_ig, need_cert=True)
    if float((o_ig_cln[0, :10] - o_ig_bad_f[0, :10]).abs().max().item()) != 0.0:
        raise AssertionError("Cross-doc NaN/Inf polluted Doc 0 in grouped_paged fast path")
    if not (bool(torch.isfinite(o_ig_bad_c[0, :10]).all().item()) and bool(torch.isfinite(c_ig_bad["eps_r"][0, :10]).all().item()) and (not bool(c_ig_bad["all_certified"])) and math.isinf(float(c_ig_bad["eps_r"][0, 19, 0].item()))):
        raise AssertionError("Cross-doc NaN/Inf fail-closed isolation failed in grouped_paged cert path")
    # Per-head bad beta[1] = NaN: Head 0 stays 100% certified; Head 1 singleton queries stay finite, compressed fail closed!
    am_iso_gp_d = am_iso_gp.double()
    with torch.no_grad():
        am_iso_gp_d.grouped_page_beta[1] = float("nan")
    o_hbad, c_hbad = am_iso_gp_d._compute_grouped_paged(q_ig.double(), k_ig.double(), v_ig.double(), None, need_cert=True)
    if not (bool(torch.isfinite(c_hbad["eps_r"][0, :, 0]).all().item()) and bool(torch.isfinite(c_hbad["eps_r"][0, :11, 1]).all().item()) and math.isinf(float(c_hbad["eps_r"][0, 19, 1].item()))):
        raise AssertionError(f"Per-head bad beta isolation failed: {c_hbad['eps_r'][0]}")
    # Subnormal FP64 input must fail closed!
    q_sub64 = q_ig.double()
    q_sub64[0, 19, 0, 0] = 1.0e-315
    with torch.no_grad():
        am_iso_gp_d.grouped_page_beta.fill_(1.0)
    _, c_sub64 = am_iso_gp_d._compute_grouped_paged(q_sub64, k_ig.double(), v_ig.double(), None, need_cert=True)
    if bool(c_sub64["all_certified"]) or not math.isinf(float(c_sub64["eps_r"][0, 19, 0].item())):
        raise AssertionError("Subnormal FP64 input did not fail closed in grouped_paged")
    # Extreme value scale |v| ~ 1e20 on fast FP32 path
    o_v20, _ = am_iso_gp._compute_grouped_paged(q_ig, k_ig, v_ig * 1.0e20, None, need_cert=False)
    if not bool(torch.isfinite(o_v20).all().item()):
        raise AssertionError("Extreme |v|=1e20 overflowed grouped_paged fast FP32 path")
    # Cross-document NaN backward isolation (Doc 0 gradients MUST be bit-identical to clean!)
    q_b0 = q_ig.detach().clone().requires_grad_(True)
    k_b0 = k_ig.detach().clone().requires_grad_(True)
    v_b0 = v_ig.detach().clone().requires_grad_(True)
    ob_cln, _ = am_iso_gp._compute_grouped_paged(q_b0, k_b0, v_b0, seg_ig, need_cert=False)
    ob_cln[0, :10].sum().backward()
    q_b1 = q_ig.detach().clone().requires_grad_(True)
    k_b1 = k_ig_bad.detach().clone().requires_grad_(True)
    v_b1 = v_ig_bad.detach().clone().requires_grad_(True)
    ob_bad, _ = am_iso_gp._compute_grouped_paged(q_b1, k_b1, v_b1, seg_ig, need_cert=False)
    ob_bad[0, :10].sum().backward()
    for lbl_b, g0_b, g1_b in (("dq", q_b0.grad, q_b1.grad), ("dk", k_b0.grad, k_b1.grad), ("dv", v_b0.grad, v_b1.grad)):
        assert g0_b is not None and g1_b is not None
        if float((g0_b[0, :10] - g1_b[0, :10]).abs().max().item()) != 0.0:
            raise AssertionError(f"Cross-doc NaN polluted Doc 0 {lbl_b} gradient in grouped_paged")
    # Negative beta_h / bias_h + page_open_tol fail-closed + S > T + empty seqlen=0 + Track C fast FP32 (H_v=1, d_v=13)
    am_neg_cal = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1, page_open_tol=1.0e-9,
    ).double()
    with torch.no_grad():
        am_neg_cal.grouped_page_beta.copy_(torch.tensor([-0.5, 0.0, 1.8, -1.2], dtype=torch.float64))
        am_neg_cal.grouped_page_bias.copy_(torch.tensor([-3.0, 2.5, -1.0, 0.7], dtype=torch.float64))
    q_nc = torch.randn(1, 20, 4, 8, dtype=torch.float64) * 0.4
    k_nc = torch.randn(1, 20, 2, 8, dtype=torch.float64) * 0.4
    v_nc = torch.randn(1, 20, 1, 13, dtype=torch.float64) * 0.6
    o_nc, c_nc = am_neg_cal._compute_grouped_paged(q_nc, k_nc, v_nc, None, need_cert=True)
    o_nc_ex, _ = am_neg_cal._compute_anchor_exact(q_nc, k_nc.repeat_interleave(2, dim=2), v_nc.repeat_interleave(4, dim=2), None)
    err_nc = _scaled_l2_norm(o_nc - o_nc_ex, dim=-1)
    if not (bool(c_nc["all_certified"]) and (not bool(c_nc["tol_satisfied"])) and bool((err_nc <= c_nc["eps_r"]).all().item())):
        raise AssertionError(f"Negative beta/bias + page_open_tol check failed: {c_nc}")
    o_nc_f32, _ = am_neg_cal.float()._compute_grouped_paged(q_nc.float(), k_nc.float(), v_nc.float(), None, need_cert=False)
    _assert_finite_le(float((o_nc_f32.double() - o_nc).abs().max().item()), 1.0e-5, "Track C fast FP32 (H_v=1, d_v=13) parity")
    am_sbig = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        default_mode="grouped_paged", window_size=2, page_size=4, sink_tokens=100, page_outliers=1,
    ).double()
    o_sb, c_sb = am_sbig._compute_grouped_paged(torch.randn(1, 10, 2, 8, dtype=torch.float64), torch.randn(1, 10, 1, 8, dtype=torch.float64), torch.randn(1, 10, 1, 8, dtype=torch.float64), None, need_cert=True)
    if not (bool(c_sb["all_certified"]) and float(c_sb["eps_r_analytical_max"]) == 0.0):
        raise AssertionError(f"S=100 > T=10 exactness failed: {c_sb}")
    o_z0, c_z0 = am_sbig._compute_grouped_paged(torch.empty(1, 0, 2, 8, dtype=torch.float64), torch.empty(1, 0, 1, 8, dtype=torch.float64), torch.empty(1, 0, 1, 8, dtype=torch.float64), None, need_cert=True)
    o_z0f, _ = am_sbig.float()._compute_grouped_paged(torch.empty(1, 0, 2, 8), torch.empty(1, 0, 1, 8), torch.empty(1, 0, 1, 8), None, need_cert=False)
    if o_z0.shape != (1, 0, 2, 8) or o_z0f.shape != (1, 0, 2, 8) or not bool(c_z0["all_certified"]):
        raise AssertionError("Empty seqlen=0 grouped_paged check failed")

    # 14e. ChordV70Config round-trip, legacy dict compat, param invariance & exact O(1) forward_flops!
    cfg_gp = ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=2, ffn_size=48,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8, use_clos3=False,
        attn_mode="grouped_paged", window_size=8, page_size=4, sink_tokens=4, page_outliers=1,
        tie_word_embeddings=True,
    )
    if ChordV70Config.from_dict(json.loads(json.dumps(cfg_gp.to_dict()))) != cfg_gp:
        raise AssertionError("ChordV70Config grouped_paged JSON round-trip mismatch")
    legacy_cfg_dict = {k_c: v_c for k_c, v_c in cfg_gp.to_dict().items() if k_c not in ("sink_tokens", "page_outliers")}
    if ChordV70Config.from_dict(legacy_cfg_dict) != cfg_gp:
        raise AssertionError("ChordV70Config.from_dict legacy dict missing sink_tokens/page_outliers mismatch")
    mdl_gp = ChordV70Model(cfg_gp)
    if cfg_gp.parameter_summary()["total_params"] != count_parameters(mdl_gp):
        raise AssertionError("grouped_paged changed count_parameters() vs parameter_summary()")
    # Public ChordV70Model return_trace=True end-to-end check with attn_mode="grouped_paged"
    logits_gp_tr, tr_gp_full = mdl_gp(torch.randint(0, 64, (2, 25)), doc_ids=gp_seg, attn_mode="grouped_paged", return_trace=True)
    gp_cert_tr = tr_gp_full["macro_traces"][0]["attn_trace"]["cert"]
    if not (logits_gp_tr.shape == (2, 25, 64) and gp_cert_tr["mode"] == "grouped_paged" and bool(gp_cert_tr["all_certified"])):
        raise AssertionError(f"ChordV70Model grouped_paged return_trace=True check failed: {gp_cert_tr}")
    # Exact O(1) forward_flops check vs explicit token-by-token group count
    for t_fl, s_fl, w_fl, p_fl, ko_fl in ((12, 4, 4, 4, 0), (25, 4, 6, 8, 1), (32, 6, 4, 4, 1), (40, 0, 8, 8, 1), (16, 4, 4, 1, 1)):
        c_fl = ChordV70Config(
            vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
            attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8, use_clos3=False,
            attn_mode="grouped_paged", window_size=w_fl, page_size=p_fl, sink_tokens=s_fl, page_outliers=ko_fl,
        )
        c_ex = ChordV70Config(**{**c_fl.to_dict(), "attn_mode": "exact"})
        # Explicit group count across t = 0..t_fl-1
        exp_grps = 0
        for ti in range(t_fl):
            wl = max(0, ti - (w_fl - 1))
            re = (wl // p_fl) * p_fl
            exp_grps += (ti - re + 1)
            for p0 in range(0, re, p_fl):
                sp = sum(1 for j in range(p0, p0 + p_fl) if j < s_fl)
                cp = p_fl - sp
                exp_grps += sp + min(cp, min(ko_fl, max(0, p_fl - 1)) + 1)
        eff_exp = float(exp_grps) / float(t_fl)
        diff_fl = (c_fl.forward_flops(t_fl)["attn_flops_per_tok"] - c_ex.forward_flops(t_fl)["attn_flops_per_tok"])
        expected_diff_fl = 4.0 * 4 * 8 * (eff_exp - 0.5 * (t_fl + 1))
        _assert_finite_le(abs(diff_fl - expected_diff_fl), 1.0e-9, f"grouped_paged forward_flops exactness {(t_fl, s_fl, w_fl, p_fl, ko_fl)}")

    # 14f. `#666`/`#786` AST Purity + Live Runtime Zero-Sync / Zero-Nonzero / Zero-SVD-QR Trap!
    gp_forbidden_attrs = {"cpu", "item", "tolist", "numpy", "nonzero", "svd", "qr"}
    for meth_gp in (
        PositiveNullAnchorPagedAttentionV70.build_grouped_paged_summaries,
        PositiveNullAnchorPagedAttentionV70._compute_grouped_paged_fast_fp32,
        PositiveNullAnchorPagedAttentionV70._compute_grouped_paged,
    ):
        tree_gp = ast.parse(textwrap.dedent(inspect.getsource(meth_gp)))
        for node_gp in ast.walk(tree_gp):
            if isinstance(node_gp, ast.While):
                raise AssertionError(f"AST purity violation: while-loop found in {meth_gp.__name__}")
            if isinstance(node_gp, ast.Call) and isinstance(node_gp.func, ast.Attribute) and node_gp.func.attr in gp_forbidden_attrs:
                raise AssertionError(f"AST purity violation: .{node_gp.func.attr}() found in {meth_gp.__name__}")

    from torch.utils._python_dispatch import TorchDispatchMode

    class _NoDynamicIndexingMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name_f = str(func)
            if (
                "nonzero" in name_f
                or "linalg_svd" in name_f
                or "linalg_qr" in name_f
                or "_local_scalar_dense" in name_f
            ):
                raise AssertionError(f"Forbidden op dispatched in grouped_paged: {name_f}")
            if "aten.index.Tensor" in name_f and len(args) >= 2 and isinstance(args[1], (list, tuple)):
                if any(isinstance(ix, torch.Tensor) and ix.dtype == torch.bool for ix in args[1]):
                    raise AssertionError(f"Boolean-mask indexing dispatched in grouped_paged: {name_f}")
            return func(*args, **(kwargs or {}))

    mdl_gp_bf16 = ChordV70Model(cfg_gp).to(torch.bfloat16)
    ids_gp_trap = torch.randint(0, 64, (2, 25), dtype=torch.long)
    am_gp_t_f64 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=4, page_outliers=1,
    ).double()
    am_gp_t_bf = PositiveNullAnchorPagedAttentionV70(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=8,
        partial_rotary_factor=0.25, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=4, page_outliers=1,
    ).to(torch.bfloat16)
    q_gt64 = torch.randn(2, 25, 4, 8, dtype=torch.float64, requires_grad=True)
    k_gt64 = torch.randn(2, 25, 2, 8, dtype=torch.float64, requires_grad=True)
    v_gt64 = torch.randn(2, 25, 2, 8, dtype=torch.float64, requires_grad=True)
    q_gtbf = torch.randn(2, 25, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    k_gtbf = torch.randn(2, 25, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    v_gtbf = torch.randn(2, 25, 2, 8, dtype=torch.bfloat16, requires_grad=True)

    gp_sync_calls: list[str] = []

    def _make_gp_trap(name_s: str):
        def _trapped_gp(self_t: Any, *args_t: Any, **kwargs_t: Any) -> Any:
            gp_sync_calls.append(name_s)
            raise AssertionError(f"Runtime host-sync trap triggered: Tensor.{name_s}() in grouped_paged!")
        return _trapped_gp

    torch.Tensor.cpu = _make_gp_trap("cpu")  # type: ignore[method-assign]
    torch.Tensor.item = _make_gp_trap("item")  # type: ignore[method-assign]
    torch.Tensor.tolist = _make_gp_trap("tolist")  # type: ignore[method-assign]
    torch.Tensor.numpy = _make_gp_trap("numpy")  # type: ignore[method-assign]
    try:
        with _NoDynamicIndexingMode():
            _ = am_gp_t_bf.build_grouped_paged_summaries(k_gtbf, v_gtbf, gp_seg)
            og1, cg1 = am_gp_t_f64._compute_grouped_paged(q_gt64, k_gt64, v_gt64, gp_seg, need_cert=True)
            og1.sum().backward()
            og2, _ = am_gp_t_bf._compute_grouped_paged(q_gtbf, k_gtbf, v_gtbf, gp_seg, need_cert=False)
            og2.float().sum().backward()
            om_gp = mdl_gp_bf16(ids_gp_trap, doc_ids=gp_seg, attn_mode="grouped_paged", return_trace=False)
            om_gp.float().sum().backward()
    finally:
        torch.Tensor.cpu = orig_t_cpu  # type: ignore[method-assign]
        torch.Tensor.item = orig_t_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_t_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_t_numpy  # type: ignore[method-assign]

    if gp_sync_calls:
        raise AssertionError(f"Runtime host-sync trap recorded calls in grouped_paged: {gp_sync_calls}")
    if not (
        isinstance(cg1, dict)
        and cg1["mode"] == "grouped_paged"
        and isinstance(cg1["all_certified"], bool)
        and bool(cg1["all_certified"])
        and isinstance(cg1["eps_r_max"], float)
        and isinstance(cg1["opened_pages"], int)
        and int(cg1["opened_pages"]) == 0
        and isinstance(cg1["total_remote_pages"], int)
        and int(cg1["total_remote_pages"]) > 0
        and len(cg1) == len(cg1.copy())
    ):
        raise AssertionError(f"grouped_paged _LazyPagedSecantCert post-trap materialization failed: {cg1}")

    # 14g. Round-2 Astra Adversarial Regressions (B1-B7):
    # B1: Reused non-contiguous seg_ids `[7,7,7,7,7,3,7]` on direct helper calls MUST have 0 cross-doc leakage!
    am_b1g = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=1, page_size=4, sink_tokens=2, page_outliers=1,
    ).double()
    seg_reused = torch.tensor([[7, 7, 7, 7, 7, 3, 7]], dtype=torch.long)
    q_r7 = torch.ones((1, 7, 2, 8), dtype=torch.float64) * 0.2
    k_r7 = torch.ones((1, 7, 1, 8), dtype=torch.float64) * 0.2
    v_r7 = torch.zeros((1, 7, 1, 8), dtype=torch.float64)
    v_r7[:, :5, :, :] = 10.0  # earlier run with same label `7`
    v_r7[:, 6, :, :] = 0.0    # new run `[6]` with reused label `7` -> MUST output 0.0, NEVER 10.0!
    o_r7_c, _ = am_b1g._compute_grouped_paged(q_r7, k_r7, v_r7, seg_reused, need_cert=True)
    o_r7_f, _ = am_b1g.float()._compute_grouped_paged(q_r7.float(), k_r7.float(), v_r7.float(), seg_reused, need_cert=False)
    if float(o_r7_c[0, 6].abs().max().item()) != 0.0 or float(o_r7_f[0, 6].abs().max().item()) != 0.0:
        raise AssertionError(f"B1 reused seg_ids leaked earlier doc run: cert={o_r7_c[0, 6]}, fast={o_r7_f[0, 6]}")

    # B2: Future 1e30 value MUST NOT erase earlier 7.31e-19 output/grads OR blow up 1e9 upstream grad!
    am_b2g = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
    )
    q_b2g = torch.randn(1, 12, 2, 8, dtype=torch.float32) * 0.1
    k_b2g = torch.randn(1, 12, 1, 8, dtype=torch.float32) * 0.1
    v_b2g_clean = torch.full((1, 12, 1, 8), 7.31e-19, dtype=torch.float32)
    v_b2g_fut = v_b2g_clean.clone()
    v_b2g_fut[:, 10:, :, :] = 1.0e30
    q_b2a, k_b2a, v_b2a = q_b2g.clone().requires_grad_(True), k_b2g.clone().requires_grad_(True), v_b2g_clean.clone().requires_grad_(True)
    o_b2a, _ = am_b2g._compute_grouped_paged(q_b2a, k_b2a, v_b2a, None, need_cert=False)
    (o_b2a[:, :4] * 1.0e9).sum().backward()
    q_b2b, k_b2b, v_b2b = q_b2g.clone().requires_grad_(True), k_b2g.clone().requires_grad_(True), v_b2g_fut.clone().requires_grad_(True)
    o_b2b, _ = am_b2g._compute_grouped_paged(q_b2b, k_b2b, v_b2b, None, need_cert=False)
    (o_b2b[:, :4] * 1.0e9).sum().backward()
    if (
        float((o_b2a[:, :4] - o_b2b[:, :4]).abs().max().item()) != 0.0
        or not bool(torch.isfinite(q_b2b.grad).all().item())  # type: ignore[arg-type]
        or not bool(torch.isfinite(k_b2b.grad).all().item())  # type: ignore[arg-type]
        or not bool(torch.isfinite(v_b2b.grad).all().item())  # type: ignore[arg-type]
        or float((v_b2a.grad[:, :4] - v_b2b.grad[:, :4]).abs().max().item()) != 0.0  # type: ignore[index]
    ):
        raise AssertionError("B2 future 1e30 leaked into earlier 7.31e-19 output or 1e9 upstream grad!")
    # Also verify extreme |v| = 1e37 stays finite without overflow on fast FP32 path!
    o_v37, _ = am_b2g._compute_grouped_paged(q_b2g, k_b2g, torch.full((1, 12, 1, 8), 1.0e37, dtype=torch.float32), None, need_cert=False)
    if not bool(torch.isfinite(o_v37).all().item()):
        raise AssertionError("B2 extreme |v|=1e37 overflowed convex p@v fast FP32 path")

    # B3: Cross-doc masked score overflow (1e20*1e20=Inf FP32 & 1e160*1e160=Inf FP64) MUST NOT produce dbeta=NaN!
    for dt_b3, mag_b3, need_c3 in ((torch.float32, 1.0e20, False), (torch.float64, 1.0e160, True)):
        am_b3g = PositiveNullAnchorPagedAttentionV70(
            hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8,
            partial_rotary_factor=0.0, default_mode="grouped_paged",
            window_size=2, page_size=4, sink_tokens=0, page_outliers=0,
        ).to(dt_b3)
        am_b3g.grouped_page_beta.requires_grad_(True)
        am_b3g.grouped_page_bias.requires_grad_(True)
        seg_b3 = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
        q_b3 = torch.ones((1, 16, 2, 8), dtype=dt_b3) * 0.25
        k_b3 = torch.ones((1, 16, 1, 8), dtype=dt_b3) * 0.25
        v_b3 = torch.ones((1, 16, 1, 8), dtype=dt_b3) * 0.5
        # Doc 0 remote keys = mag_b3, Doc 1 queries = mag_b3 -> cross-doc score = Inf (masked inactive!)
        # Keep Doc 0 queries & Doc 1 keys small so all active same-doc scores stay finite!
        k_b3[:, :4, :, 0] = mag_b3
        q_b3[:, :8, :, 0] = 0.0
        q_b3[:, 8:, :, 0] = mag_b3
        k_b3[:, 8:, :, 0] = 0.0
        o_b3, _ = am_b3g._compute_grouped_paged(q_b3, k_b3, v_b3, seg_b3, need_cert=need_c3)
        o_b3.sum().backward()
        if am_b3g.grouped_page_beta.grad is None or not bool(torch.isfinite(am_b3g.grouped_page_beta.grad).all().item()):
            raise AssertionError(f"B3 cross-doc masked score overflow produced nonfinite dbeta ({dt_b3}): {am_b3g.grouped_page_beta.grad}")

    # B4: Exact post-shift multiplicity weighting at huge logits (1e8 FP32 / 1e16 FP64 -> 2/3 vs 1/3, NEVER 0.5!)
    #     AND exact FP64 peeling tie-break on `[1, 1+u, 1+u, 1+2u]` -> strictly picks smallest index 0!
    for dt_b4, s_big, need_c4 in ((torch.float32, 1.0e8, False), (torch.float64, 1.0e16, True)):
        am_b4m = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="grouped_paged",
            window_size=1, page_size=2, sink_tokens=0, page_outliers=0,
        ).to(dt_b4)
        # T=3: at t=2, local=[2] (v=0), remote page 0=[0,1] (n_g=2, v=1), all scores equal s_big -> exact 2/3!
        q_b4 = torch.zeros((1, 3, 1, 4), dtype=dt_b4)
        k_b4 = torch.zeros((1, 3, 1, 4), dtype=dt_b4)
        v_b4 = torch.zeros((1, 3, 1, 4), dtype=dt_b4)
        q_b4[:, 2, :, 0] = 2.0  # q_s = 1.0
        k_b4[:, :, :, 0] = s_big
        v_b4[:, :2, :, 0] = 1.0
        o_b4, _ = am_b4m._compute_grouped_paged(q_b4, k_b4, v_b4, None, need_cert=need_c4)
        _assert_finite_le(abs(float(o_b4[0, 2, 0, 0].item()) - (2.0 / 3.0)), 1.0e-6, f"B4 huge-logit multiplicity ({dt_b4})")
    for dt_tie, eps_u in ((torch.float32, 2.0**-23), (torch.float64, 2.0**-52)):
        am_b4t = PositiveNullAnchorPagedAttentionV70(
            hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
            partial_rotary_factor=0.0, default_mode="grouped_paged",
            window_size=1, page_size=4, sink_tokens=0, page_outliers=1,
        ).to(dt_tie)
        k_b4t = torch.zeros((1, 5, 1, 4), dtype=dt_tie)
        k_b4t[0, 0, 0, 0] = 1.0
        k_b4t[0, 1, 0, 0] = 1.0 + eps_u
        k_b4t[0, 2, 0, 0] = 1.0 + eps_u
        k_b4t[0, 3, 0, 0] = 1.0 + 2.0 * eps_u
        s_b4t = am_b4t.build_grouped_paged_summaries(k_b4t, None, None)
        if int(s_b4t["page_outlier_local_idx"][0, 0, 0, 0].item()) != 0:
            raise AssertionError(f"B4 tie-break failed for {dt_tie}: picked {int(s_b4t['page_outlier_local_idx'][0, 0, 0, 0].item())} instead of 0")

    # B5: Amplified centroid FP rounding at huge beta_h = 3 * 2^54 -> eps_r_fp_max MUST enclose actual vs exact-real!
    am_b5g = PositiveNullAnchorPagedAttentionV70(
        hidden_size=4, num_q_heads=1, num_kv_heads=1, head_dim=4,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=1, page_size=3, sink_tokens=0, page_outliers=0,
    ).double()
    with torch.no_grad():
        am_b5g.grouped_page_beta.fill_(3.0 * float(2**54))
    q_b5 = torch.zeros((1, 4, 1, 4), dtype=torch.float64)
    k_b5 = torch.zeros((1, 4, 1, 4), dtype=torch.float64)
    v_b5 = torch.zeros((1, 4, 1, 4), dtype=torch.float64)
    q_b5[0, 3, 0, 0] = 2.0  # q_s = [1, 0, 0, 0]
    k_b5[0, 0, 0, 0] = 1.0
    k_b5[0, 1, 0, 0] = 1.0
    k_b5[0, 2, 0, 0] = -2.0 + float(2**-50)  # sum/3 = 2^-50 / 3 (inexact in binary FP64, amplified by 3*2^54!)
    k_b5[0, 3, 0, 0] = 0.0
    v_b5[0, :3, 0, 0] = 1.0
    v_b5[0, 3, 0, 0] = 0.0
    o_b5, c_b5 = am_b5g._compute_grouped_paged(q_b5, k_b5, v_b5, None, need_cert=True)
    # Exact real centroid = 2^-50 / 3 -> exact real a_g = (3*2^54)*(2^-50 / 3) = 16.0 -> exact real grouped out = 3*e^16/(1+3*e^16)
    exact_real_b5 = (3.0 * math.exp(16.0)) / (1.0 + 3.0 * math.exp(16.0))
    fp_err_b5 = abs(float(o_b5[0, 3, 0, 0].item()) - exact_real_b5)
    if not (bool(c_b5["all_certified"]) and fp_err_b5 <= float(c_b5["eps_r_fp_max"])):
        raise AssertionError(f"B5 amplified centroid FP bound violated: fp_err={fp_err_b5} > eps_r_fp_max={c_b5['eps_r_fp_max']}")

    # B6: Checkpoint & dtype guards (reject NaN/Inf/FP64-overflow/<FP32 assign, meta assign=True legacy, deepcopy leaf!)
    am_b6 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, default_mode="grouped_paged"
    )
    am_b6.grouped_page_beta.requires_grad_(True)
    am_b6_d = am_b6.double()
    if not (am_b6_d.grouped_page_beta.is_leaf and am_b6_d.grouped_page_beta.requires_grad):
        raise AssertionError("B6 _apply broke leaf/requires_grad status on .double()")
    _ = copy.deepcopy(am_b6_d)
    am_b6_f32 = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, default_mode="grouped_paged"
    )
    sd_b6 = am_b6_f32.state_dict()
    for bad_name, bad_val, use_assign in (
        ("nan", torch.tensor([float("nan"), 1.0]), False),
        ("inf", torch.tensor([float("inf"), 1.0]), False),
        ("fp64_overflow", torch.tensor([1.0e100, 1.0], dtype=torch.float64), False),
        ("bf16_assign", torch.tensor([1.0, 1.0], dtype=torch.bfloat16), True),
    ):
        sd_bad = {**sd_b6, "grouped_page_beta": bad_val}
        try:
            am_b6_f32.load_state_dict(sd_bad, strict=True, assign=use_assign)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"B6 load_state_dict failed to reject {bad_name}")
    # Legacy checkpoint without calibration buffers loaded onto meta module with assign=True -> materialized on cpu!
    am_b6_meta = PositiveNullAnchorPagedAttentionV70(
        hidden_size=16, num_q_heads=2, num_kv_heads=1, head_dim=8, default_mode="grouped_paged"
    ).to("meta")
    sd_legacy_b6 = {k_s: v_s for k_s, v_s in sd_b6.items() if "grouped_page_" not in k_s}
    am_b6_meta.load_state_dict(sd_legacy_b6, strict=True, assign=True)
    if am_b6_meta.grouped_page_beta.is_meta or am_b6_meta.grouped_page_bias.is_meta:
        raise AssertionError("B6 meta module assign=True did not materialize missing legacy calibration buffers")
    if float((am_b6_meta.grouped_page_beta - 1.0).abs().max().item()) != 0.0:
        raise AssertionError("B6 meta assign=True legacy beta not initialized to 1.0")

    # B7: Independent GQA repeat factors `(H_q, H_k, H_v) = (6, 2, 3)` + fail-closed `d_v == 0`!
    am_b7g = PositiveNullAnchorPagedAttentionV70(
        hidden_size=24, num_q_heads=6, num_kv_heads=2, head_dim=4,
        partial_rotary_factor=0.0, default_mode="grouped_paged",
        window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
    ).double()
    torch.manual_seed(7377)
    q_623 = torch.randn(1, 16, 6, 4, dtype=torch.float64) * 0.3
    k_623 = torch.randn(1, 16, 2, 4, dtype=torch.float64) * 0.3
    v_623 = torch.randn(1, 16, 3, 7, dtype=torch.float64) * 0.5
    o_623_c, c_623 = am_b7g._compute_grouped_paged(q_623, k_623, v_623, None, need_cert=True)
    o_623_o = _grouped_paged_scalar_oracle(
        q_623, k_623, v_623, None, am_b7g.grouped_page_beta, am_b7g.grouped_page_bias,
        sink_sz=2, win_sz=4, page_sz=4, page_outliers=1,
    )
    _assert_finite_le(float((o_623_c - o_623_o).abs().max().item()), 1.0e-13, "B7 GQA (6, 2, 3) FP64 oracle parity")
    o_623_f, _ = am_b7g.float()._compute_grouped_paged(q_623.float(), k_623.float(), v_623.float(), None, need_cert=False)
    _assert_finite_le(float((o_623_f.double() - o_623_o).abs().max().item()), 1.0e-5, "B7 GQA (6, 2, 3) fast FP32 parity")
    if not bool(c_623["all_certified"]):
        raise AssertionError(f"B7 GQA (6, 2, 3) cert failed: {c_623}")
    for dv_zero_call in (
        lambda: am_b7g.build_grouped_paged_summaries(k_623, torch.empty(1, 16, 3, 0, dtype=torch.float64)),
        lambda: am_b7g._compute_grouped_paged(q_623, k_623, torch.empty(1, 16, 3, 0, dtype=torch.float64), None),
    ):
        try:
            dv_zero_call()
        except ValueError:
            pass
        else:
            raise AssertionError("B7 expected ValueError for d_v == 0")

    return {
        "clos3_fp64_max_err": clos_max_err,
        "delta_pre_to_post_read_fp64_err": delta_lift_err,
        "conj3_silu_conv_fp64_err": conj_silu_err,
        "positive_null_anchor_fp64_err": anchor_exact_err,
        "anchor_page_cov_shift_err": cov_shift_err,
        "secant_b1_1d_exact_err": secant_b1_err,
        "secant_b1_reciprocal_l2_650_err": b1l_err,
        "secant_indep_ref_err": secant_indep_ref_err,
        "secant_actual_r_err": actual_r_err,
        "secant_cert_eps_r": cert_eps_r,
        "secant_high_delta_actual_err": secant_high_delta_err,
        "secant_high_delta_cert_eps_r": secant_high_delta_cert,
        "secant_adaptive_opened_pages": int(open_tr["cert"]["opened_pages"]),
        "secant_vec_oracle_fp64_out_max_diff": oracle_fp64_out_max_diff,
        "secant_vec_oracle_fp64_eps_max_diff": oracle_fp64_eps_max_diff,
        "secant_vec_oracle_fp64_grad_max_diff": oracle_fp64_grad_max_diff,
        "secant_vec_oracle_fp32_out_max_diff": oracle_fp32_out_max_diff,
        "secant_vec_oracle_fp32_eps_max_diff": oracle_fp32_eps_max_diff,
        "secant_thin_qr_dh80_out_max_diff": thin_qr_out_max_diff,
        "secant_fast_fp32_vs_cert_max_diff": fast_fp32_diff,
        "secant_ast_and_runtime_zero_sync_ok": True,
        "grouped_paged_oracle_fp64_out_max_diff": gp_oracle_out_max,
        "grouped_paged_oracle_fp64_grad_max_diff": gp_oracle_grad_max,
        "grouped_paged_ratio_vs_closed_sharpness": rc_sh / max(cl_sh, 1.0e-30),
        "grouped_paged_v73_all_ok": True,
        "per_layer_ffn_sizes_ok": True,
        "oscillatory_rope_conv_fp64_err": osc_conv_err,
        "reversible_rail_inv_fp64_err": rail_inv_err,
        "width_rmsnorm_transport_fp64_err": width_rn_err,
        "e2e_hf_teacher_to_student_exact_fp64_err": e2e_exact_transport_err,
        "teacher_128_params": count_parameters(teacher),
        "student_64_params": count_parameters(student),
        "hf_vlm_and_text_adapter_ok": True,
        "hf_tied_0p8b_schema_tensors": len(schema_08b),
        "hf_untied_27b_schema_tensors": len(schema_27b),
        "round6_all_b1_to_b13_a8_a9_ok": True,
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 Macro-Block Student & Qwen3.5/3.8 Hybrid Teacher")
    parser.add_argument("--self-test", action="store_true", help="Run full FP64 Lean-identity & HF schema self-test")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        print("Use --self-test to run Chord v7.0 macro-block & HF adapter verification.")


if __name__ != "__main__":
    _this_selftest_mod = sys.modules.get(__name__)
    if _this_selftest_mod is not None:
        _other_macroblock_pkg = (
            "macroblock_v73"
            if __package__ == "benchmarks.v7_0_transport.macroblock_v73"
            else "benchmarks.v7_0_transport.macroblock_v73"
        )
        if _other_macroblock_pkg in sys.modules:
            sys.modules.setdefault(f"{_other_macroblock_pkg}.selftest", _this_selftest_mod)
        del _other_macroblock_pkg
    del _this_selftest_mod


if __name__ == "__main__":
    main()
