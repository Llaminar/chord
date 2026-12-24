# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive Phase 2A + Rule 6 Layer 3 test suite (PTX 0/0/0 spills, K1/K2/R/BI/MTP/Telemetry/FakeCUDA)."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import chord_v80.dense_bridge_decode.triton_batch_invariant_ops as bi_mod
import chord_v80.dense_bridge_decode.triton_frontier_ops as tf_ops
import chord_v80.dense_bridge_decode.triton_frontier_src as tf_src
import chord_v80.dense_bridge_decode.triton_kernel_selftest_v80 as st_mod
import chord_v80.dense_bridge_decode.triton_mtp_ops as mtp_ops
import chord_v80.dense_bridge_decode.triton_mtp_src as mtp_src
import chord_v80.dense_bridge_decode.triton_resident_attn_ops as k2_ops
import chord_v80.dense_bridge_decode.triton_resident_attn_src as k2_src
import chord_v80.dense_bridge_decode.triton_rope_append_ops as rp_ops
import chord_v80.dense_bridge_decode.triton_rope_append_src as rp_src
from chord_v80.dense_bridge_decode import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    TRITON_DECODE_KERNEL_SRC,
    BridgeDecodeConfigV80,
    FrontierTelemetryV80,
    IncrementalDyadicBridgeCacheV80,
    IncrementalLayerTreeStateV80,
    can_use_triton_bi_v80,
    can_use_triton_frontier_v80,
    can_use_triton_k2_v80,
    can_use_triton_mtp_v80,
    can_use_triton_rope_append_v80,
    clear_k2_workspace_cache_v80,
    compute_optimal_head_budgets_v80,
    evaluate_stochastic_parity_v80,
    measure_batch_drift_bound_v80,
    run_incremental_bridge_attn_v80,
    tau_wake_to_thresh_lo_f32_v80,
    triton_append_kv_masked_v80,
    triton_bi_linear_v80,
    triton_bi_rmsnorm_v80,
    triton_fused_rope_append_kv_v80,
    triton_k2_resident_attn_v80,
    triton_mtp_predict_hidden_all_v80,
    triton_mtp_sliced_logits_all_v80,
    triton_rollback_kv_tree_v80,
    triton_select_frontier_v80,
    validate_budget_policy_v80,
)
from chord_v80.dense_bridge_decode.decode_frontier_fast import compute_cell_enclosures_sparse_v80


def _ptxas_audit(
    ptxas: str,
    ptx: str,
    arch: str,
    label: str,
    *,
    forbid_f64: bool = True,
    forbid_shared: bool = False,
    forbid_b8_shared: bool = False,
    require_mma: bool = False,
) -> tuple[int, tuple[int, int, int]]:
    if forbid_f64:
        assert not re.search(r"\.f64\b", ptx), f"{label} ({arch}) emitted .f64 instructions!"
    if forbid_shared:
        assert not re.search(r"\bst\.shared\b", ptx), f"{label} ({arch}) emitted st.shared!"
        assert not re.search(r"\bld\.shared\b", ptx), f"{label} ({arch}) emitted ld.shared!"
        assert not re.search(r"\bbar\.sync\b", ptx), f"{label} ({arch}) emitted bar.sync!"
    if forbid_b8_shared:
        assert not re.search(r"\bst\.shared\.b8\b", ptx), f"{label} ({arch}) emitted multi-warp st.shared.b8 WAW!"
    if require_mma:
        assert re.search(r"\bmma\.sync\b", ptx), f"{label} ({arch}) omitted Tensor Core mma.sync!"
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as tf:
        tf.write(ptx)
        p_path = tf.name
    try:
        res = subprocess.run(
            [ptxas, "-v", f"-arch={arch}", p_path, "-o", "/dev/null"],
            capture_output=True, text=True, check=False,
        )
        out = res.stderr + "\n" + res.stdout
        assert res.returncode == 0, f"{label} ({arch}) ptxas failed: {out}"
        m_r = re.search(r"Used (\d+) registers", out)
        m_s = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", out)
        regs = int(m_r.group(1)) if m_r else -1
        sp = tuple(int(x) for x in m_s.groups()) if m_s else (0, 0, 0)
        assert sp == (0, 0, 0), f"{label} ({arch}) spilled {sp}: {out}"
        return regs, sp
    finally:
        os.unlink(p_path)


def test_phase2a_ptx_zero_spills_zero_fp64_sm80_sm89(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline sm_80 & sm_89 ptxas -v audit: K2, Fused R, Rollback, BI Linear/RMSNorm, MTP (0 .f64, 0/0/0 spills)."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_INTERPRET", "0")
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "1")
    # Lean #66 decode kernel SHA pin (zero-FP64, zero-slack m_cert, clipped secant-minimax tilt b*)
    assert hashlib.sha256(TRITON_DECODE_KERNEL_SRC.encode("utf-8")).hexdigest() == (
        "a2f2089d74bdaea6138681bd53f68ccc3ec25462a6a4fe6bb066c9ead3a8bd40"
    )

    ptxas = next(pathlib.Path(triton.__file__).parent.rglob("ptxas"), None)
    assert ptxas is not None
    targets = (("sm_80", GPUTarget("cuda", 80, 32)), ("sm_89", GPUTarget("cuda", 89, 32)))

    k2_m = k2_src._load_triton_k2_module_v80()
    rp_m = rp_src._load_triton_rope_append_module_v80()
    bi_m = bi_mod._load_triton_bi_module_v80()
    mtp_m = mtp_src._load_triton_mtp_module_v80()
    assert k2_m is not None and rp_m is not None and bi_m is not None and mtp_m is not None

    # 1. K2 Split Resident Attention (K2a/K2b/K2c): {bf16 dv128, fp16 dv64, fp32 dv64} x {sm_80, sm_89}
    tf_m = tf_src._load_triton_frontier_module_v80()
    assert tf_m is not None
    k1_sig = {
        "Q_SC_ptr": "*fp32", "K_ptr": "*bf16", "CNT_ptr": "*fp32", "KMIN_ptr": "*bf16", "KMAX_ptr": "*bf16",
        "KMEAN_ptr": "*fp32", "RAD_ptr": "*fp32", "CONST_ptr": "*i8", "NODE_START_ptr": "*i64",
        "LCHILD_ptr": "*i64", "RCHILD_ptr": "*i64", "LEAF_PAGE_ptr": "*i64", "LVL_OFF_ptr": "*i64",
        "SLOW_MASK_ptr": "*i8", "SLOW_ACT_ptr": "*i8",
        "Q_POS_ptr": "*i64", "ROW_LENS_ptr": "*i64", "ROW_LEAVES_ptr": "*i64", "HEAD_BOPEN_ptr": "*i32",
        "PHI_OUT_ptr": "*i64", "CN_OUT_ptr": "*i64", "CV_OUT_ptr": "*i8", "CLO_OUT_ptr": "*fp32",
        "CW_OUT_ptr": "*fp32", "CBX_OUT_ptr": "*fp32", "OP_OUT_ptr": "*i64", "OV_OUT_ptr": "*i8",
        "ALARM_OUT_ptr": "*i8", "ALARM_CL_OUT_ptr": "*i8", "ZLOW_OUT_ptr": "*fp32", "MAXU_OUT_ptr": "*fp32",
        **dict.fromkeys(("Q_len", "Max_T", "H_q", "H_kv", "G_rep", "N_nodes", "Sink_len", "Local_win", "Page_sz"),
                        "i32"),
        "gamma_d_safe": "fp32", "wake_thresh_lo": "fp32", "width_thresh": "fp32",
    }
    for arch_s, tgt in targets:
        for lt_k1, bm_k1 in ((11, 2), (13, 4), (16, 4)):
            bc_k1, fc_k1, bf_k1 = tf_src.frontier_workspace_dims_v80(lt_k1, 64, bm_k1)
            ck1 = triton.compile(
                ASTSource(
                    fn=tf_m._triton_frontier_select_kernel, signature=k1_sig,
                    constexprs={
                        "D_HEAD": 128, "BLOCK_K": 8, "LVL_TOP": lt_k1, "B_OPEN": 64, "BEAM_W": bm_k1,
                        "BLOCK_C": bc_k1, "F_CLOSED": fc_k1, "BLOCK_F": bf_k1,
                        "COMPUTE_ALARM": True, "GATE_BY_ALARM": False, "HAS_WIDTH_THRESH": True,
                    },
                ),
                target=tgt, options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 168},
            )
            _ptxas_audit(
                str(ptxas), ck1.asm["ptx"], arch_s, f"k1_b64_bm{bm_k1}_lt{lt_k1}",
                forbid_f64=True, forbid_b8_shared=True,
            )
        for dt_s, lowp, aff, bdv in (
            ("*bf16", True, True, 128), ("*fp16", True, False, 64), ("*fp32", False, False, 64)
        ):
            sig_a = {
                "Q_SC_ptr": dt_s, "K_ptr": dt_s, "V_ptr": dt_s, "Q_POS_ptr": "*i64", "ROW_LENS_ptr": "*i64",
                "PHI_ptr": "*i64", "HEAD_BOPEN_ptr": "*i32", "OP_ptr": "*i64", "OV_ptr": "*i8",
                "PART_M_ptr": "*fp32", "PART_Z_ptr": "*fp32", "PART_Y_ptr": "*fp32", "PART_V_ptr": "*i32",
                **dict.fromkeys(
                    ("H_q", "H_kv", "G_rep", "Q_len", "N_m_tiles", "Max_T", "Sink_len", "Page_sz",
                     "B_OPEN_LEN", "D_HEAD"),
                    "i32",
                ),
            }
            sig_b = {
                "Q_SC_ptr": dt_s, "K_ptr": dt_s, "V_ptr": dt_s, "Q_POS_ptr": "*i64", "ROW_LENS_ptr": "*i64",
                "PHI_ptr": "*i64", "CN_ptr": "*i64", "CV_ptr": "*i8", "CLO_ptr": "*fp32", "CW_ptr": "*fp32",
                "CBX_ptr": "*fp32", "CAL_ptr": "*fp32", "CNT_ptr": "*fp32", "VSUM_ptr": "*fp32",
                "KMEAN_ptr": "*fp32", "NODE_START_ptr": "*i64", "C_HI_ptr": "*fp32",
                "PART_M_ptr": "*fp32", "PART_Z_ptr": "*fp32", "PART_Y_ptr": "*fp32", "PART_V_ptr": "*i32",
                **dict.fromkeys(
                    ("H_q", "H_kv", "G_rep", "Q_len", "N_m_tiles", "Max_T", "N_nodes", "N_hi_slots",
                     "Cross_start_off", "Sink_len", "Page_sz", "F_CLOSED_LEN", "D_HEAD"),
                    "i32",
                ),
            }
            sig_c = {
                "Q_POS_ptr": "*i64", "ROW_LENS_ptr": "*i64", "PART_M_ptr": "*fp32", "PART_Z_ptr": "*fp32",
                "PART_Y_ptr": "*fp32", "PART_V_ptr": "*i32", "O_OUT_ptr": "*fp32", "LSE_OUT_ptr": "*fp32",
                **dict.fromkeys(("H_q", "H_kv", "G_rep", "Q_len", "N_m_tiles", "Max_T", "D_HEAD"), "i32"),
            }
            aa = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig_a.items()) if v.startswith("*")}
            ab = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig_b.items()) if v.startswith("*")}
            ac = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig_c.items()) if v.startswith("*")}
            for ns in (1, 16, 32):
                ca = triton.compile(
                    ASTSource(
                        fn=k2_m._triton_k2_exact_partial_kernel, signature=sig_a, attrs=aa,
                        constexprs={"BLOCK_DK": 32, "BLOCK_DV": bdv, "N_SHARDS": ns, "USE_TC_LOWP": lowp},
                    ),
                    target=tgt, options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 255},
                )
                _ptxas_audit(
                    str(ptxas), ca.asm["ptx"], arch_s, f"k2a_{dt_s}_NS{ns}",
                    forbid_f64=True, forbid_b8_shared=True, require_mma=lowp,
                )
                cb = triton.compile(
                    ASTSource(
                        fn=k2_m._triton_k2_closed_partial_kernel, signature=sig_b, attrs=ab,
                        constexprs={"BLOCK_DK": 16, "BLOCK_DV": bdv, "N_SHARDS": ns, "HAS_CAL": True,
                                    "USE_TC_LOWP": lowp, "USE_TC_AFF": aff},
                    ),
                    target=tgt, options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 255},
                )
                _ptxas_audit(
                    str(ptxas), cb.asm["ptx"], arch_s, f"k2b_{dt_s}_NS{ns}",
                    forbid_f64=True, forbid_b8_shared=True, require_mma=lowp,
                )
            cc = triton.compile(
                ASTSource(
                    fn=k2_m._triton_k2_merge_partials_kernel, signature=sig_c, attrs=ac,
                    constexprs={"BLOCK_DV": bdv, "SUB_DV": 16},
                ),
                target=tgt, options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 128},
            )
            _ptxas_audit(str(ptxas), cc.asm["ptx"], arch_s, f"k2c_{dt_s}", forbid_f64=True, forbid_b8_shared=True)

    # 2. Fused R (RoPE+Append), Masked Append, and O(log T) Rollback: D in {64, 128, 256} x {sm_80, sm_89}
    rope_sig = {
        "Q_IN_ptr": "*bf16", "K_IN_ptr": "*bf16", "V_IN_ptr": "*bf16",
        "COS_ptr": "*fp32", "SIN_ptr": "*fp32",
        "Q_OUT_ptr": "*bf16", "K_BUF_ptr": "*bf16", "V_BUF_ptr": "*bf16",
        "ROW_LENS_ptr": "*i64", "VM_ptr": "*i8", "REL_POS_ptr": "*i64",
        "T_new": "i32", "H_q": "i32", "H_kv": "i32", "Max_T": "i32",
    }
    mask_sig = {
        "K_NEW_ptr": "*bf16", "V_NEW_ptr": "*bf16", "K_BUF_ptr": "*bf16", "V_BUF_ptr": "*bf16",
        "ROW_LENS_ptr": "*i64", "VM_ptr": "*i8", "REL_POS_ptr": "*i64",
        "T_new": "i32", "H_kv": "i32", "Max_T": "i32",
    }
    rb_sig = {
        "K_BUF_ptr": "*bf16", "V_BUF_ptr": "*bf16",
        "CNT_ptr": "*fp32", "KMIN_ptr": "*bf16", "KMAX_ptr": "*bf16", "KMEAN_ptr": "*fp32",
        "VSUM_ptr": "*fp32", "RAD_ptr": "*fp32", "CONST_ptr": "*i8", "CCENT_HI_ptr": "*bf16",
        "LVL_OFF_ptr": "*i64", "ROW_LENS_ptr": "*i64", "ROW_LEAVES_ptr": "*i64", "TARGET_LENS_ptr": "*i64",
        "Sink_len": "i32", "Page_sz": "i32", "Max_T": "i32", "H_kv": "i32",
        "Num_levels": "i32", "N_nodes": "i32", "N_cross": "i32", "Cross_start_off": "i32", "Min_cross_lvl": "i32",
    }
    for arch_s, tgt in targets:
        for d_h in (64, 128, 256):
            for name_r, fn_r, sig_r, c_r in (
                (
                    f"fused_rope_D{d_h}", rp_m._triton_fused_rope_append_kv_kernel, rope_sig,
                    {"HAS_VM": True, "SHARED_CS": False, "BLOCK_T": 16, "D_HALF": d_h // 2},
                ),
                (
                    f"masked_app_D{d_h}", rp_m._triton_append_kv_masked_kernel, mask_sig,
                    {"HAS_VM": True, "BLOCK_T": 16, "D_HEAD": d_h},
                ),
                (
                    f"rollback_crop_D{d_h}", rp_m._triton_rollback_kv_tree_kernel, rb_sig,
                    {"ZERO_KV": False, "D_HEAD": d_h},
                ),
                (
                    f"rollback_scrub_D{d_h}", rp_m._triton_rollback_kv_tree_kernel, rb_sig,
                    {"ZERO_KV": True, "D_HEAD": d_h},
                ),
            ):
                cc = triton.compile(
                    ASTSource(fn=fn_r, signature=sig_r, constexprs=c_r),
                    target=tgt,
                    options={"num_warps": 1, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 128},
                )
                _ptxas_audit(str(ptxas), cc.asm["ptx"], arch_s, name_r, forbid_f64=True, forbid_shared=True)

    # 3. Batch-Invariant Linear (BF16 + unaligned FP32 IEEE, P1-9!) & RMSNorm + MTP & Sliced LM Head
    for arch_s, tgt in targets:
        bi_bf16_sig = {
            "X_ptr": "*bf16", "W_ptr": "*bf16", "B_ptr": "*bf16", "Y_ptr": "*fp32",
            "M": "i32", "N": "i32", "K": "i32",
        }
        bi_fp32_sig = {
            "X_ptr": "*fp32", "W_ptr": "*fp32", "B_ptr": "*fp32", "Y_ptr": "*fp32",
            "M": "i32", "N": "i32", "K": "i32",
        }
        for bi_lbl, bi_sig, bi_ieee, bi_st in (
            ("bi_linear_bf16", bi_bf16_sig, False, 2),
            ("bi_linear_fp32_gen", bi_fp32_sig, True, 1),
        ):
            for has_b in (False, True):
                cc_lin = triton.compile(
                    ASTSource(
                        fn=bi_m._triton_bi_linear_kernel,
                        signature=bi_sig,
                        constexprs={
                            "HAS_BIAS": has_b, "BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "USE_IEEE": bi_ieee
                        },
                    ),
                    target=tgt,
                    options={"num_warps": 4, "num_stages": bi_st, "enable_fp_fusion": False, "maxnreg": 128},
                )
                _ptxas_audit(str(ptxas), cc_lin.asm["ptx"], arch_s, f"{bi_lbl}_b{int(has_b)}", forbid_f64=True)

        cc_rms = triton.compile(
            ASTSource(
                fn=bi_m._triton_bi_rmsnorm_kernel,
                signature={"X_ptr": "*bf16", "W_ptr": "*bf16", "Y_ptr": "*bf16", "D": "i32", "eps": "fp32"},
                constexprs={"BLOCK_D": 128},
            ),
            target=tgt,
            options={"num_warps": 1, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 128},
        )
        _ptxas_audit(str(ptxas), cc_rms.asm["ptx"], arch_s, "bi_rmsnorm", forbid_f64=True, forbid_shared=True)

        cc_mtp = triton.compile(
            ASTSource(
                fn=mtp_m._triton_mtp_shared_u_kernel,
                signature={
                    "H_ptr": "*bf16", "LOW_ptr": "*bf16", "U_ptr": "*bf16", "HPRED_ptr": "*bf16",
                    "Gamma": "i32", "R_dim": "i32", "D_model": "i32",
                },
                constexprs={"BLOCK_G": 16, "BLOCK_D": 32, "BLOCK_R": 16, "USE_IEEE": False},
            ),
            target=tgt,
            options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 128},
        )
        _ptxas_audit(str(ptxas), cc_mtp.asm["ptx"], arch_s, "mtp_shared_u", forbid_f64=True)

        for si, sv in ((True, True), (True, False), (False, True), (False, False)):
            cc_sl = triton.compile(
                ASTSource(
                    fn=mtp_m._triton_indirect_vocab_gemm_kernel,
                    signature={
                        "HPRED_ptr": "*bf16", "WLM_ptr": "*bf16", "BLM_ptr": "*bf16",
                        "SUP_IDX_ptr": "*i64", "SUP_VAL_ptr": "*i8", "OUT_ptr": "*fp32",
                        "Gamma": "i32", "D_model": "i32", "C_cap": "i32", "V_size": "i32",
                    },
                    constexprs={
                        "HAS_BIAS": True, "HAS_VALID": True, "SHARED_IDX": si, "SHARED_VAL": sv,
                        "BLOCK_G": 16, "BLOCK_C": 32, "BLOCK_D": 32, "USE_IEEE": False,
                    },
                ),
                target=tgt,
                options={"num_warps": 4, "num_stages": 2, "enable_fp_fusion": False, "maxnreg": 128},
            )
            _ptxas_audit(
                str(ptxas), cc_sl.asm["ptx"], arch_s, f"mtp_sliced_lm_{int(si)}_{int(sv)}",
                forbid_f64=True, require_mma=True,
            )
        # P1-10: Unaligned generic & ptr16 FP32 IEEE Indirect Vocab GEMM (num_stages=1, 0/0/0 spills!)
        fp32_ind_sig = {
            "HPRED_ptr": "*fp32", "WLM_ptr": "*fp32", "BLM_ptr": "*fp32",
            "SUP_IDX_ptr": "*i64", "SUP_VAL_ptr": "*i8", "OUT_ptr": "*fp32",
            "Gamma": "i32", "D_model": "i32", "C_cap": "i32", "V_size": "i32",
        }
        for al_name, al_attrs in (
            ("generic", {}),
            ("ptr16", {(i,): [["tt.divisibility", 16]] for i in range(6)}),
        ):
            for hb in (False, True):
                for hv in (False, True):
                    cc_f32 = triton.compile(
                        ASTSource(
                            fn=mtp_m._triton_indirect_vocab_gemm_kernel,
                            signature=fp32_ind_sig,
                            constexprs={
                                "HAS_BIAS": hb, "HAS_VALID": hv, "SHARED_IDX": True, "SHARED_VAL": True,
                                "BLOCK_G": 16, "BLOCK_C": 32, "BLOCK_D": 32, "USE_IEEE": True,
                            },
                            attrs=al_attrs,
                        ),
                        target=tgt,
                        options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 128},
                    )
                    _ptxas_audit(
                        str(ptxas), cc_f32.asm["ptx"], arch_s,
                        f"mtp_ind_fp32_{al_name}_b{int(hb)}_v{int(hv)}",
                        forbid_f64=True,
                    )


def test_phase2a_rule6_budgeting_telemetry_and_stochastic_parity() -> None:
    """Rule 6 Layer 3: validate_budget_policy, #61 optimal budgets, FrontierTelemetry, stochastic parity, config."""
    hb2 = torch.tensor([[1, 4, 2, 0], [2, 2, 1, 3]], dtype=torch.int32)
    validate_budget_policy_v80(BUDGET_POLICY_UNIFORM_V80, None)
    validate_budget_policy_v80(BUDGET_POLICY_OPTIMAL_V80, hb2, num_layers=2, num_heads=4, require_calibrated=True)
    with pytest.raises(ValueError, match="Unknown budget_policy"):
        validate_budget_policy_v80("bad_policy", None)
    with pytest.raises(ValueError, match="requires budget_policy"):
        validate_budget_policy_v80(BUDGET_POLICY_UNIFORM_V80, None, require_calibrated=True)
    with pytest.raises(ValueError, match="requires an explicit"):
        validate_budget_policy_v80(BUDGET_POLICY_OPTIMAL_V80, None)
    with pytest.raises(ValueError, match="int32/int64"):
        validate_budget_policy_v80(BUDGET_POLICY_OPTIMAL_V80, torch.ones((2, 4), dtype=torch.float32))
    with pytest.raises(ValueError, match="layers"):
        validate_budget_policy_v80(BUDGET_POLICY_OPTIMAL_V80, hb2, num_layers=3)
    with pytest.raises(ValueError, match="heads"):
        validate_budget_policy_v80(BUDGET_POLICY_OPTIMAL_V80, hb2, num_heads=5)

    # Lean #61 optimalHeadBudget strictly beats uniform on skewed sensitivities!
    sens = torch.tensor([64.0, 8.0, 1.0, 1.0], dtype=torch.float32)
    b_opt = compute_optimal_head_budgets_v80(sens, total_budget=16, exponent_p=2.0, min_open=1, max_open=16)
    assert b_opt.dtype == torch.int32 and int(b_opt.sum().item()) == 16
    assert int(b_opt[0].item()) > int(b_opt[2].item())
    err_opt = float((sens.double() / b_opt.double().pow(2.0)).sum().item())
    err_uni = float((sens.double() / torch.full((4,), 4.0, dtype=torch.float64).pow(2.0)).sum().item())
    assert err_opt < err_uni

    # P1-7: Exact discrete convex optimality on Astra counterexamples + int32 overflow/negative rejection!
    b_91 = compute_optimal_head_budgets_v80(
        torch.tensor([9.0, 1.0], dtype=torch.float64), total_budget=4, exponent_p=2.0, min_open=1, max_open=12
    )
    assert b_91.tolist() == [3, 1]
    b_64 = compute_optimal_head_budgets_v80(
        torch.tensor([64.0, 8.0, 1.0, 1.0], dtype=torch.float64),
        total_budget=16, exponent_p=2.0, min_open=1, max_open=12,
    )
    assert b_64.tolist() == [8, 4, 2, 2]
    with pytest.raises(ValueError, match="must lie in"):
        validate_budget_policy_v80(
            BUDGET_POLICY_OPTIMAL_V80,
            torch.tensor([-1, 2**32, 2**31, -(2**32) + 1], dtype=torch.int64),
            max_open_cap=4, require_calibrated=True,
        )
    with pytest.raises(ValueError, match="Invalid bounds"):
        compute_optimal_head_budgets_v80(torch.tensor([1.0]), total_budget=2**31, min_open=0, max_open=2**31)
    with pytest.raises(ValueError, match="total_budget"):
        compute_optimal_head_budgets_v80(torch.tensor([1.0]), total_budget=-1, min_open=0, max_open=4)
    with pytest.raises(ValueError, match="max_open_cap"):
        validate_budget_policy_v80(BUDGET_POLICY_UNIFORM_V80, None, max_open_cap=-1)

    # P1-10: Telemetry preserves nonfinite widths (+inf -> residual 1.0, NaN -> NaN) & conservatively rounds upward!
    tel_nf = FrontierTelemetryV80.create(1, 4, "cpu")
    fr_nf = SimpleNamespace(
        closed_valid=torch.ones((1, 4, 1, 1), dtype=torch.bool),
        closed_width=torch.tensor([[[[1.0]], [[4.0]], [[float("inf")]], [[float("nan")]]]], dtype=torch.float32),
        open_valid=torch.zeros((1, 4, 1, 0), dtype=torch.bool),
        alarm_mask=torch.zeros((1, 4, 1), dtype=torch.bool),
    )
    tel_nf.record_frontier(0, fr_nf)  # type: ignore[arg-type]
    sn_nf = tel_nf.snapshot_cpu()
    assert sn_nf["max_certified_residual_mass"][0][0] >= 0.11600295709682586
    assert sn_nf["max_certified_residual_mass"][0][1] >= 0.8117246261823647
    assert sn_nf["max_closed_width"][0][2] == float("inf") and sn_nf["max_certified_residual_mass"][0][2] == 1.0
    assert sn_nf["max_closed_width"][0][3] != sn_nf["max_closed_width"][0][3]
    assert sn_nf["max_certified_residual_mass"][0][3] != sn_nf["max_certified_residual_mass"][0][3]
    snap_dev = tel_nf.snapshot_device()
    tel_nf.reset()
    tel_nf.restore_device(snap_dev)
    assert tel_nf.snapshot_cpu()["step_count"] == [1]

    # P1-11: Stochastic parity rejects invalid laws, handles 1e308 / 1e-320 / 1e-20 without overflow or cancellation!
    for bad_c, bad_d in (
        (torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])),
        (torch.tensor([-1.0, 1.0]), torch.tensor([0.0, 1.0])),
        (torch.tensor([float("nan"), 1.0]), torch.tensor([0.0, 1.0])),
        (torch.tensor([float("inf"), 1.0]), torch.tensor([0.0, 1.0])),
    ):
        with pytest.raises(ValueError):
            evaluate_stochastic_parity_v80(bad_c, bad_d)
    eq_big = evaluate_stochastic_parity_v80(
        torch.tensor([1.0e308, 1.0e308], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)
    )
    assert eq_big["max_tv"] == 0.0 and eq_big["max_forward_kl"] == 0.0
    sub_kl = evaluate_stochastic_parity_v80(
        torch.tensor([1.0, 1.0e-320], dtype=torch.float64), torch.tensor([0.0, 1.0], dtype=torch.float64)
    )
    assert sub_kl["support_mismatch"] is False and sub_kl["max_forward_kl"] < 800.0
    tiny_tv = evaluate_stochastic_parity_v80(
        torch.tensor([1.0, 1.0e-20, 0.0], dtype=torch.float64), torch.tensor([1.0, 0.0, 1.0e-20], dtype=torch.float64)
    )
    assert tiny_tv["pass_k_tv_bounds"][1] > 0.0 and tiny_tv["pass_k_tv_bounds"][4] > 0.0
    assert tiny_tv["pass_k_tv_bounds"][8] > 0.0

    # P2-2: Drift bound overflow immunity at T = 1e308 & NaN propagation!
    dr_big = measure_batch_drift_bound_v80(
        torch.tensor([0.0, 1.0e308], dtype=torch.float64),
        torch.tensor([1.0e308, 0.0], dtype=torch.float64),
        temperature=1.0e308,
    )
    assert dr_big["bound_holds"] is True and dr_big["tanh_tv_bound"] >= 0.4621
    dr_nan = measure_batch_drift_bound_v80(torch.tensor([float("nan"), 0.0]), torch.tensor([0.0, 0.0]))
    assert dr_nan["tanh_tv_bound"] != dr_nan["tanh_tv_bound"]
    from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import dual_priority_select_per_head_v80

    sm0, si0, so0 = dual_priority_select_per_head_v80(
        torch.zeros((1, 2, 1, 2)), torch.zeros((1, 2, 1, 2)), torch.ones((1, 2, 1, 2), dtype=torch.bool),
        torch.zeros((1, 2, 1, 2), dtype=torch.int64), 0, torch.zeros((2,), dtype=torch.int64),
    )
    assert sm0.shape == (1, 2, 1, 2) and si0.shape == (1, 2, 1, 0) and so0.shape == (1, 2, 1, 0)

    # Edge cases: zero sensitivities -> uniform fallback; empty tensor; clamping to max_open; error checks
    b_zero = compute_optimal_head_budgets_v80(torch.zeros((2, 3)), total_budget=12, min_open=0, max_open=4)
    assert b_zero.shape == (2, 3) and int(b_zero.sum().item()) == 12
    b_empty = compute_optimal_head_budgets_v80(torch.empty((0,)), total_budget=0)
    assert b_empty.numel() == 0 and b_empty.dtype == torch.int32
    b_zero_rem = compute_optimal_head_budgets_v80(torch.tensor([1.0, 2.0]), total_budget=0, min_open=1, max_open=4)
    assert b_zero_rem.tolist() == [1, 1]
    b_cap = compute_optimal_head_budgets_v80(torch.tensor([100.0, 1.0, 1.0]), total_budget=10, min_open=0, max_open=5)
    assert int(b_cap.sum().item()) == 10 and int(b_cap.max().item()) <= 5
    with pytest.raises(ValueError, match="1D"):
        compute_optimal_head_budgets_v80(torch.ones((1, 2, 3)), total_budget=6)
    with pytest.raises(ValueError, match="exponent_p"):
        compute_optimal_head_budgets_v80(sens, total_budget=8, exponent_p=0.0)
    with pytest.raises(ValueError, match="Invalid bounds"):
        compute_optimal_head_budgets_v80(sens, total_budget=8, min_open=4, max_open=2)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        compute_optimal_head_budgets_v80(torch.tensor([1.0, -1.0]), total_budget=4)

    # Config Rule 6 integration: 1D & 2D head_budgets, layer_head_b_open, to_rule6_binding, errors
    cfg_r6 = BridgeDecodeConfigV80(
        budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=hb2, head_b_open_cap=4,
    )
    cfg_r6.validate()
    cap0, row0 = cfg_r6.layer_head_b_open(0, 2, 4, device=torch.device("cpu"))
    assert cap0 == 4 and row0.tolist() == [1, 4, 2, 0]
    r6_bind = cfg_r6.to_rule6_binding(32768)
    assert r6_bind["budget_policy"] == BUDGET_POLICY_OPTIMAL_V80 and r6_bind["has_head_budgets"] is True

    cfg_1d = BridgeDecodeConfigV80(
        budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=torch.tensor([1, 3], dtype=torch.int32),
    )
    cfg_1d.validate()
    cap1, row1 = cfg_1d.layer_head_b_open(0, 2, 2, device=torch.device("cpu"))
    assert cap1 == 64 and row1.tolist() == [1, 3]
    with pytest.raises(ValueError, match="head_b_open_cap"):
        BridgeDecodeConfigV80(head_b_open_cap=-1).validate()
    with pytest.raises(ValueError, match="head_budgets shape"):
        cfg_r6.layer_head_b_open(0, 3, 4, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="head_budgets shape"):
        cfg_1d.layer_head_b_open(0, 1, 3, device=torch.device("cpu"))
    cfg_bad3 = BridgeDecodeConfigV80(head_budgets=torch.zeros((1, 2, 2), dtype=torch.int32))
    with pytest.raises(ValueError, match="1D"):
        cfg_bad3.layer_head_b_open(0, 1, 2, device=torch.device("cpu"))

    # FrontierTelemetryV80 create / record / snapshot_cpu / reset / errors
    with pytest.raises(ValueError, match="num_layers"):
        FrontierTelemetryV80.create(0, 4, "cpu")
    tele = FrontierTelemetryV80.create(2, 4, "cpu")
    with pytest.raises(ValueError, match="layer_idx"):
        tele.record_frontier(2, SimpleNamespace())  # type: ignore[arg-type]
    fake_fr = SimpleNamespace(
        closed_valid=torch.ones((1, 4, 2, 3), dtype=torch.bool),
        closed_width=torch.tensor([0.5, 1.0, 2.0, 0.25]).view(1, 4, 1, 1).expand(1, 4, 2, 3),
        open_valid=torch.ones((1, 4, 2, 2), dtype=torch.bool),
        alarm_mask=torch.tensor([True, False, True, False]).view(1, 4, 1).expand(1, 4, 2),
    )
    tele.record_frontier(0, fake_fr)  # type: ignore[arg-type]
    empty_fr = SimpleNamespace(
        closed_valid=torch.zeros((1, 4, 1, 0), dtype=torch.bool),
        closed_width=torch.zeros((1, 4, 1, 0), dtype=torch.float32),
        open_valid=torch.zeros((1, 4, 1, 0), dtype=torch.bool),
        alarm_mask=torch.zeros((1, 4, 1), dtype=torch.bool),
    )
    tele.record_frontier(1, empty_fr)  # type: ignore[arg-type]
    snap = tele.snapshot_cpu()
    assert snap["step_count"] == [2, 1]
    assert snap["mean_closed_competitors"][0] == [3.0, 3.0, 3.0, 3.0]
    assert snap["mean_opened_pages"][0] == [2.0, 2.0, 2.0, 2.0]
    assert snap["alarm_count"][0] == [2, 0, 2, 0]
    tele.reset()
    assert tele.snapshot_cpu()["step_count"] == [0, 0]

    # evaluate_stochastic_parity_v80: exact match, perturbed, support mismatch, errors
    p_d = torch.tensor([[0.5, 0.3, 0.2], [0.25, 0.75, 0.0]], dtype=torch.float32)
    p_c = torch.tensor([[0.48, 0.32, 0.2], [0.25, 0.75, 0.0]], dtype=torch.float32)
    sp_ok = evaluate_stochastic_parity_v80(p_c, p_d)
    assert sp_ok["support_mismatch"] is False and sp_ok["max_tv"] < 0.03 and sp_ok["max_forward_kl"] >= 0.0
    assert sp_ok["pass_k_tv_bounds"][1] == pytest.approx(sp_ok["max_tv"])
    p_miss = torch.tensor([[0.5, 0.5, 0.0], [0.25, 0.75, 0.0]], dtype=torch.float32)
    sp_miss = evaluate_stochastic_parity_v80(p_miss, p_d)
    assert sp_miss["support_mismatch"] is True and sp_miss["max_forward_kl"] == float("inf")
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_stochastic_parity_v80(torch.zeros((2, 3)), torch.zeros((2, 4)))

    # measure_batch_drift_bound_v80: exact + perturbed + errors
    z_s = torch.tensor([[3.0, 0.0, -1.0], [1.0, 2.5, 0.0]], dtype=torch.float32)
    z_v = z_s + 1.0e-3
    dr = measure_batch_drift_bound_v80(z_v, z_s, temperature=1.0)
    assert dr["bound_holds"] is True and dr["greedy_match"] is True and dr["margin_certifies_no_flip"] is True
    with pytest.raises(ValueError, match="shape mismatch"):
        measure_batch_drift_bound_v80(z_v, z_s[:, :2])
    with pytest.raises(ValueError, match="temperature"):
        measure_batch_drift_bound_v80(z_v, z_s, temperature=0.0)


def test_phase2a_guards_loaders_errors_and_fakecuda_4dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process branch coverage for Phase 2A guards, loaders, error checks, fallbacks, and 4-dtype FakeCUDA."""
    # 1. tau_wake_to_thresh_lo_f32_v80 & _step_f32_down_ulp
    assert tf_src._step_f32_down_ulp(0.0) < 0.0
    assert tf_src._step_f32_down_ulp(-0.0) < 0.0
    assert tf_src._step_f32_down_ulp(1.0) < 1.0
    assert tf_src._step_f32_down_ulp(-1.0) < -1.0
    assert tau_wake_to_thresh_lo_f32_v80(1.0e-40) == float("-inf")
    assert tau_wake_to_thresh_lo_f32_v80(0.2) < -3.688
    with pytest.raises(ValueError, match="finite real"):
        tau_wake_to_thresh_lo_f32_v80(True)
    with pytest.raises(ValueError, match="finite and in"):
        tau_wake_to_thresh_lo_f32_v80(0.0)
    with pytest.raises(ValueError, match="finite and in"):
        tau_wake_to_thresh_lo_f32_v80(1.5)

    # 2. #2040 §2.1 PyTorch fallback nonfinite q_norm box-only enclosure check
    st_o = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=64, sink_len=4, page_size=16,
        min_cross_level=1, device=torch.device("cpu"), kv_dtype=torch.float32,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    k_o = torch.zeros((1, 1, 36, 64), dtype=torch.float32)
    k_o[0, 0, 4:20:2, 0] = 1.0
    k_o[0, 0, 5:20:2, 0] = -1.0
    st_o.append_tokens(k_o, torch.zeros_like(k_o))
    q_o = torch.zeros((1, 1, 1, 64), dtype=torch.float32)
    q_o[0, 0, 0, :32] = 2.0**126
    lo_o, hi_o, w_o, _, _ = compute_cell_enclosures_sparse_v80(q_o, st_o, torch.zeros((1, 1, 1, 1), dtype=torch.int64))
    assert bool(torch.isfinite(lo_o).all().item()) and bool(torch.isfinite(hi_o).all().item())
    assert float(lo_o.item()) <= -(2.0**126) and float(hi_o.item()) >= (2.0**126) and float(w_o.item()) > 0.0

    # 3. Guards across K1, K2, Rope/Append, BI, MTP (TRITON_INTERPRET=0 vs 1, invalid dtypes/shapes, missing triton)
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    x_cpu = torch.randn((1, 2, 2, 64), dtype=torch.float32)
    k_cpu = torch.randn((1, 1, 32, 64), dtype=torch.float32)
    assert not can_use_triton_k2_v80(x_cpu, acc_dtype=torch.float32, head_dim=64, page_size=16)
    assert not can_use_triton_k2_v80(x_cpu, acc_dtype=torch.float64, head_dim=64, page_size=16)
    assert not can_use_triton_k2_v80(x_cpu, acc_dtype=torch.float32, head_dim=48, page_size=16)
    assert not can_use_triton_k2_v80(x_cpu, acc_dtype=torch.float32, head_dim=64, page_size=7)
    assert not can_use_triton_k2_v80(x_cpu.double(), acc_dtype=torch.float32, head_dim=64, page_size=16)
    assert not can_use_triton_rope_append_v80(x_cpu, k_cpu, head_dim=64)
    assert not can_use_triton_rope_append_v80(x_cpu.double(), k_cpu, head_dim=64)
    assert not can_use_triton_rope_append_v80(x_cpu, k_cpu, head_dim=48)
    assert not can_use_triton_bi_v80(torch.randn((2, 64)), torch.randn((32, 64)))
    assert not can_use_triton_bi_v80(torch.randn((2, 64)).double(), torch.randn((32, 64)))
    assert not can_use_triton_mtp_v80(torch.randn((2, 64)), torch.randn((64, 16)), torch.randn((128, 64)))
    assert not can_use_triton_mtp_v80(torch.randn((2, 64)).double(), torch.randn((64, 16)), torch.randn((128, 64)))
    assert not can_use_triton_frontier_v80(
        torch.zeros((1, 1, 1, 48)), acc_dtype=torch.float32, num_levels=4, b_open=2, beam_width=2,
    )

    # 4. K2, Rope/Append, BI, MTP dispatcher error checks & fallback paths (TRITON_INTERPRET=0)
    z11 = torch.zeros((1, 1))
    z10 = torch.zeros((1, 0))
    dummy_ns: Any = SimpleNamespace()
    with pytest.raises(ValueError, match="4D"):
        triton_k2_resident_attn_v80(torch.zeros((2, 64)), st_o, z11, z11, dummy_ns)
    with pytest.raises(ValueError, match="row_idx"):
        triton_k2_resident_attn_v80(torch.zeros((1, 1, 1, 64)), st_o, z11, z11, dummy_ns, row_idx=5)
    with pytest.raises(ValueError, match="batch"):
        triton_k2_resident_attn_v80(
            torch.zeros((2, 1, 1, 64)), st_o, torch.zeros((2, 1)), torch.zeros((2, 1)), dummy_ns
        )
    with pytest.raises(ValueError, match="head_dim"):
        triton_k2_resident_attn_v80(torch.zeros((1, 1, 1, 32)), st_o, z11, z11, dummy_ns)
    with pytest.raises(ValueError, match="q_pos"):
        triton_k2_resident_attn_v80(torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((2, 1)), z11, dummy_ns)
    with pytest.raises(ValueError, match="p_hi"):
        triton_k2_resident_attn_v80(torch.zeros((1, 1, 1, 64)), st_o, z11, torch.zeros((2, 1)), dummy_ns)
    with pytest.raises(ValueError, match="not divisible"):
        st_2kv = IncrementalLayerTreeStateV80(
            batch_size=1, num_kv_heads=2, head_dim=64, max_seq_len=64, sink_len=4, page_size=16,
            min_cross_level=1, device=torch.device("cpu"), kv_dtype=torch.float32,
            acc_dtype=torch.float32, cross_dtype=torch.float32,
        )
        triton_k2_resident_attn_v80(torch.zeros((1, 3, 1, 64)), st_2kv, z11, z11, dummy_ns)
    # P0-3: K1 raw-pointer bounds validation (batch mismatch, q_pos mismatch, row_idx, > int32 max, 4D)
    with pytest.raises(ValueError, match="int32"):
        triton_select_frontier_v80(
            torch.zeros((1, 1, 1, 64)), st_o, z11.long(), q_start=0, q_end=1, local_window=16, b_open=2**31
        )
    with pytest.raises(ValueError, match="4D"):
        triton_select_frontier_v80(
            torch.zeros((1, 64)), st_o, z11.long(), q_start=0, q_end=1, local_window=16, b_open=1
        )
    with pytest.raises(ValueError, match="row_idx"):
        triton_select_frontier_v80(
            torch.zeros((1, 1, 1, 64)), st_o, z11.long(), q_start=0, q_end=1, local_window=16, b_open=1, row_idx=5
        )
    with pytest.raises(ValueError, match="batch"):
        triton_select_frontier_v80(
            torch.zeros((2, 1, 1, 64)), st_o, z11.long(), q_start=0, q_end=1, local_window=16, b_open=1
        )
    with pytest.raises(ValueError, match="q_pos"):
        triton_select_frontier_v80(
            torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((2, 1), dtype=torch.int64),
            q_start=0, q_end=1, local_window=16, b_open=1,
        )
    # P0-3: step-1 append structural, device, and capacity validation
    from chord_v80.dense_bridge_decode.triton_tree_ops import triton_append_kv_step1_v80

    with pytest.raises(ValueError, match="Step-1 K/V"):
        triton_append_kv_step1_v80(st_o, torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)))
    with pytest.raises(ValueError, match="Device mismatch"):
        triton_append_kv_step1_v80(
            st_o, torch.empty((1, 1, 1, 64), device="meta"), torch.empty((1, 1, 1, 64), device="meta")
        )
    with pytest.raises(ValueError, match="valid_mask"):
        triton_append_kv_step1_v80(
            st_o, torch.zeros((1, 1, 1, 64)), torch.zeros((1, 1, 1, 64)), valid_mask=torch.ones((2, 1))
        )
    st_s1cap = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=4, sink_len=2, page_size=2,
        min_cross_level=1, device=torch.device("cpu"), kv_dtype=torch.float32,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st_s1cap.append_tokens(torch.zeros((1, 1, 4, 64)), torch.zeros((1, 1, 4, 64)))
    with pytest.raises(ValueError, match="exceeds cache max_seq_len"):
        triton_append_kv_step1_v80(st_s1cap, torch.zeros((1, 1, 1, 64)), torch.zeros((1, 1, 1, 64)))
    eo = triton_k2_resident_attn_v80(torch.zeros((1, 1, 0, 64)), st_o, z10, z10, dummy_ns)
    assert isinstance(eo, torch.Tensor) and eo.shape == (1, 1, 0, 64)
    eo2_res = triton_k2_resident_attn_v80(
        torch.zeros((1, 1, 0, 64)), st_o, z10, z10, dummy_ns, return_lse=True,
    )
    assert isinstance(eo2_res, tuple) and eo2_res[0].shape == (1, 1, 0, 64) and eo2_res[1].shape == (1, 1, 0)
    assert triton_k2_resident_attn_v80(torch.zeros((1, 1, 1, 64)), st_o, z11, z11, dummy_ns) is None
    clear_k2_workspace_cache_v80()
    ws1 = k2_ops._get_k2_workspace(torch.device("cpu"), 2, 64, stream_id=11)
    ws2 = k2_ops._get_k2_workspace(torch.device("cpu"), 2, 64, stream_id=11)
    ws3 = k2_ops._get_k2_workspace(torch.device("cpu"), 2, 64, stream_id=22)
    assert ws1 is ws2 and ws1 is not ws3
    clear_k2_workspace_cache_v80()

    # Rope/Append dispatcher errors & empty-T fast-paths (P0-2, P2-4)
    z164 = torch.zeros((1, 64))
    z264 = torch.zeros((2, 64))
    z11264 = torch.zeros((1, 1, 2, 64))
    z11064 = torch.zeros((1, 1, 0, 64))
    with pytest.raises(ValueError, match="4D"):
        triton_fused_rope_append_kv_v80(z164, k_cpu, k_cpu, z164, z164, st_o)
    with pytest.raises(ValueError, match="shape mismatch"):
        triton_fused_rope_append_kv_v80(
            torch.zeros((2, 1, 2, 64)), k_cpu[:, :, :2, :], k_cpu[:, :, :2, :], z264, z264, st_o,
        )
    with pytest.raises(ValueError, match="K/V shape mismatch"):
        triton_fused_rope_append_kv_v80(z11264, z11264, torch.zeros((1, 1, 3, 64)), z264, z264, st_o)
    with pytest.raises(ValueError, match="K/V shape mismatch"):
        triton_fused_rope_append_kv_v80(
            torch.zeros((1, 1, 1, 64)), torch.zeros((1, 1, 1, 32)), torch.zeros((1, 1, 1, 32)),
            z164, z164, st_o,
        )
    with pytest.raises(ValueError, match="K/V shape mismatch"):
        triton_append_kv_masked_v80(st_o, torch.zeros((1, 1, 1, 32)), torch.zeros((1, 1, 1, 32)))
    with pytest.raises(ValueError, match="4D"):
        triton_append_kv_masked_v80(st_o, z164, z164)
    st_cap6 = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=6, sink_len=2, page_size=2,
        min_cross_level=1, device=torch.device("cpu"), kv_dtype=torch.float32,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    with pytest.raises(ValueError, match="exceeds cache max_seq_len"):
        triton_append_kv_masked_v80(st_cap6, torch.zeros((1, 1, 8, 64)), torch.zeros((1, 1, 8, 64)))
    with pytest.raises(ValueError, match="exceeds cache max_seq_len"):
        triton_append_kv_masked_v80(
            st_cap6, torch.zeros((1, 1, 8, 64)), torch.zeros((1, 1, 8, 64)),
            valid_mask=torch.ones((1, 8), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="Device mismatch"):
        triton_fused_rope_append_kv_v80(
            torch.empty((1, 1, 1, 64), device="meta"), torch.empty((1, 1, 1, 64), device="meta"),
            torch.empty((1, 1, 1, 64), device="meta"), z164, z164, st_o,
        )
    with pytest.raises(ValueError, match="valid_mask"):
        triton_fused_rope_append_kv_v80(
            z11264, z11264, z11264, z264, z264, st_o, valid_mask=torch.ones((1, 3), dtype=torch.bool)
        )
    with pytest.raises(ValueError, match="Device mismatch"):
        triton_append_kv_masked_v80(
            st_o, torch.empty((1, 1, 1, 64), device="meta"), torch.empty((1, 1, 1, 64), device="meta")
        )
    with pytest.raises(ValueError, match="valid_mask"):
        triton_append_kv_masked_v80(st_o, z11264, z11264, valid_mask=torch.ones((1, 3), dtype=torch.bool))
    # Masked append within capacity when host_len + t_new > max_seq_len but valid count <= max_seq_len
    vm_ok = torch.tensor([[True, True, True, True, False, False, False, False]])
    assert triton_append_kv_masked_v80(
        st_cap6, torch.zeros((1, 1, 8, 64)), torch.zeros((1, 1, 8, 64)), valid_mask=vm_ok
    ) is False
    # P1-6: PyTorch fallback per-head head_b_open error check & enforcement
    from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_step1_batched_v80

    with pytest.raises(ValueError, match="head_b_open"):
        select_decode_frontier_step1_batched_v80(
            torch.zeros((1, 2, 1, 64)), st_o, torch.tensor([[35]], dtype=torch.int64),
            local_window=8, b_open=2, head_b_open=torch.zeros((3,), dtype=torch.int32),
        )
    _, fr_fb_h = select_decode_frontier_step1_batched_v80(
        torch.zeros((1, 2, 1, 64)), st_o, torch.tensor([[35]], dtype=torch.int64),
        local_window=8, b_open=2, head_b_open=torch.tensor([0, 1], dtype=torch.int32),
    )
    assert [int(fr_fb_h.open_valid[0, h, 0].sum().item()) for h in range(2)] == [0, 1]
    eq = triton_fused_rope_append_kv_v80(z11064, z11064, z11064, torch.zeros((0, 64)), torch.zeros((0, 64)), st_o)
    assert eq is not None and eq.shape == (1, 1, 0, 64)
    assert triton_fused_rope_append_kv_v80(z11264, z11264, z11264, z264, z264, st_o) is None
    assert triton_append_kv_masked_v80(st_o, z11064, z11064) is True
    assert triton_append_kv_masked_v80(st_o, z11264, z11264) is False
    with pytest.raises(ValueError, match="target_lens"):
        triton_rollback_kv_tree_v80(st_o, torch.zeros((2,), dtype=torch.int64))
    with pytest.raises(ValueError, match="sync_host_lens"):
        triton_rollback_kv_tree_v80(st_o, torch.zeros((1,), dtype=torch.int64), sync_host_lens=[0, 0])
    assert triton_rollback_kv_tree_v80(st_o, torch.zeros((1,), dtype=torch.int64)) is False
    assert st_o.rollback_tokens(torch.tensor([10]), zero_kv=True) is True
    assert st_o.host_row_lens == [10] and st_o.row_lens_t.tolist() == [10]

    # P2-1: RMSNorm eps validation
    for bad_eps in (-1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            triton_bi_rmsnorm_v80(torch.zeros((2, 64)), torch.ones((64,)), eps=bad_eps, use_triton=False)

    # BI Linear & RMSNorm PyTorch fallback + error checks
    x_bi = torch.randn((2, 3, 64), dtype=torch.float32)
    w_bi = torch.randn((32, 64), dtype=torch.float32)
    b_bi = torch.randn((32,), dtype=torch.float32)
    assert triton_bi_linear_v80(x_bi, w_bi, b_bi, use_triton=False).shape == (2, 3, 32)
    assert triton_bi_linear_v80(torch.empty((0, 64)), w_bi, use_triton=False).shape == (0, 32)
    assert triton_bi_rmsnorm_v80(x_bi, torch.ones((64,)), use_triton=False).shape == (2, 3, 64)
    assert triton_bi_rmsnorm_v80(torch.empty((0, 64)), torch.ones((64,)), use_triton=False).shape == (0, 64)
    with pytest.raises(ValueError, match="weight"):
        triton_bi_linear_v80(x_bi, torch.ones((32,)), use_triton=False)
    with pytest.raises(ValueError, match="weight K"):
        triton_bi_linear_v80(x_bi, torch.ones((32, 32)), use_triton=False)
    with pytest.raises(ValueError, match="bias shape"):
        triton_bi_linear_v80(x_bi, w_bi, torch.ones((16,)), use_triton=False)
    with pytest.raises(ValueError, match="1D weight"):
        triton_bi_rmsnorm_v80(x_bi, torch.ones((2, 64)), use_triton=False)
    with pytest.raises(ValueError, match="weight D"):
        triton_bi_rmsnorm_v80(x_bi, torch.ones((32,)), use_triton=False)
    with pytest.raises(ValueError, match="D > 0"):
        triton_bi_rmsnorm_v80(torch.zeros((2, 0)), torch.zeros((0,)), use_triton=False)

    # MTP PyTorch fallback + 1D/2D + error checks
    h_m = torch.randn((2, 64), dtype=torch.float32)
    u_m = torch.randn((64, 16), dtype=torch.float32)
    b_m = torch.randn((4, 16, 64), dtype=torch.float32)
    w_lm = torch.randn((128, 64), dtype=torch.float32)
    b_lm = torch.randn((128,), dtype=torch.float32)
    sup = torch.arange(0, 32, dtype=torch.int64)
    hp1 = triton_mtp_predict_hidden_all_v80(h_m[0], u_m, b_m, num_horizons=2, use_triton=False)
    assert hp1.shape == (2, 64)
    hp2, z2 = triton_mtp_sliced_logits_all_v80(h_m, u_m, b_m, w_lm, sup, lm_bias=b_lm, num_horizons=2, use_triton=False)
    assert hp2.shape == (2, 2, 64) and z2.shape == (2, 2, 32)
    hp1s, z1s = triton_mtp_sliced_logits_all_v80(h_m[0], u_m, b_m, w_lm, sup, use_triton=False)
    assert hp1s.shape == (4, 64) and z1s.shape == (4, 32)
    with pytest.raises(ValueError, match="1D"):
        triton_mtp_predict_hidden_all_v80(torch.zeros((1, 2, 64)), u_m, b_m, use_triton=False)
    with pytest.raises(ValueError, match="basis_u"):
        triton_mtp_predict_hidden_all_v80(h_m, torch.zeros((32, 16)), b_m, use_triton=False)
    with pytest.raises(ValueError, match="basis_u"):
        triton_mtp_predict_hidden_all_v80(h_m, u_m, torch.zeros((4, 8, 64)), use_triton=False)
    with pytest.raises(ValueError, match="projectors_b"):
        triton_mtp_predict_hidden_all_v80(h_m, u_m, torch.zeros((4, 64)), use_triton=False)
    with pytest.raises(ValueError, match="num_horizons"):
        triton_mtp_predict_hidden_all_v80(h_m, u_m, b_m, num_horizons=5, use_triton=False)
    with pytest.raises(ValueError, match="feat_dim_n"):
        triton_mtp_predict_hidden_all_v80(h_m, u_m, torch.zeros((4, 16, 128)), use_triton=False)
    assert triton_mtp_predict_hidden_all_v80(torch.empty((0, 64)), u_m, b_m, use_triton=False).shape == (0, 4, 64)
    with pytest.raises(ValueError, match="1D"):
        triton_mtp_sliced_logits_all_v80(torch.zeros((1, 2, 64)), u_m, b_m, w_lm, sup, use_triton=False)
    with pytest.raises(ValueError, match="lm_weight"):
        triton_mtp_sliced_logits_all_v80(h_m, u_m, b_m, torch.zeros((128, 32)), sup, use_triton=False)
    with pytest.raises(ValueError, match="lm_weight"):
        triton_mtp_sliced_logits_all_v80(h_m, u_m, b_m, torch.zeros((64,)), sup, use_triton=False)
    with pytest.raises(ValueError, match="support_indices"):
        triton_mtp_sliced_logits_all_v80(
            h_m, u_m, b_m, w_lm, torch.zeros((3, 16), dtype=torch.int64), use_triton=False,
        )
    # P0-1: lm_bias and support_valid shape checks + all 1D/2D combinations
    with pytest.raises(ValueError, match="lm_bias"):
        triton_mtp_sliced_logits_all_v80(h_m, u_m, b_m, w_lm, sup, lm_bias=torch.zeros((1,)), use_triton=False)
    with pytest.raises(ValueError, match="support_valid"):
        triton_mtp_sliced_logits_all_v80(
            h_m, u_m, b_m, w_lm, sup, support_valid=torch.ones((3, 32), dtype=torch.bool), use_triton=False
        )
    with pytest.raises(ValueError, match="support_valid"):
        triton_mtp_sliced_logits_all_v80(
            h_m, u_m, b_m, w_lm, sup, support_valid=torch.ones((16,), dtype=torch.bool), use_triton=False
        )
    assert triton_mtp_sliced_logits_all_v80(
        h_m, u_m, b_m, w_lm, sup, support_valid=torch.ones((32,), dtype=torch.bool), use_triton=False
    )[1].shape == (2, 4, 32)
    # P2-6a: Single batched projection launch for all gamma horizons (not gamma separate calls!)
    lin_calls = 0
    orig_bi_lin = mtp_ops.triton_bi_linear_v80

    def _cnt_lin(*a: Any, **k: Any) -> torch.Tensor:
        nonlocal lin_calls
        lin_calls += 1
        return orig_bi_lin(*a, **k)

    with monkeypatch.context() as mp_mtp:
        mp_mtp.setattr(mtp_ops, "triton_bi_linear_v80", _cnt_lin)
        _ = triton_mtp_predict_hidden_all_v80(h_m, u_m, b_m, num_horizons=4, use_triton=False)
    assert lin_calls == 1
    hp_2d, z_2d = triton_mtp_sliced_logits_all_v80(
        h_m, u_m, b_m, w_lm, sup.unsqueeze(0).expand(2, 32),
        support_valid=torch.ones((2, 32), dtype=torch.bool), use_triton=False,
    )
    assert hp_2d.shape == (2, 4, 64) and z_2d.shape == (2, 4, 32)
    hp_e, z_e = triton_mtp_sliced_logits_all_v80(
        h_m, u_m, b_m, w_lm, torch.empty((0,), dtype=torch.int64), use_triton=False,
    )
    assert hp_e.shape == (2, 4, 64) and z_e.shape == (2, 4, 0)
    with pytest.raises(RuntimeError, match="fail-closed"):
        st_mod._fail_if(True, "probe")
    with pytest.raises(RuntimeError, match="fail-closed"):
        st_mod._require(None, "probe_none")

    # 5. Mock-kernel launcher branches & loader cache/warm-reload/stub/missing-triton coverage!
    class _NoOpK:
        def __getitem__(self, grid: Any) -> Any:
            return lambda *a, **k: None

    with monkeypatch.context() as mp:
        mp.setenv("TRITON_INTERPRET", "1")
        # K2 launcher branches (n_shards invalid, mod None, mock kernel, HAS_CAL=True/False, return_lse)
        mp.setattr(k2_ops, "_load_triton_k2_module_v80", lambda: None)
        assert triton_k2_resident_attn_v80(
            torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
            torch.zeros((1, 1), dtype=torch.int64), SimpleNamespace(),  # type: ignore[arg-type]
        ) is None
        mp.setattr(
            k2_ops, "_load_triton_k2_module_v80",
            lambda: SimpleNamespace(
                _triton_k2_exact_partial_kernel=_NoOpK(),
                _triton_k2_closed_partial_kernel=_NoOpK(),
                _triton_k2_merge_partials_kernel=_NoOpK(),
            ),
        )
        fr_m: Any = SimpleNamespace(
            open_pages=torch.zeros((1, 1, 1, 1), dtype=torch.int64),
            open_valid=torch.ones((1, 1, 1, 1), dtype=torch.bool),
            closed_nodes=torch.zeros((1, 1, 1, 1), dtype=torch.int64),
            closed_valid=torch.ones((1, 1, 1, 1), dtype=torch.bool),
            closed_lo=torch.zeros((1, 1, 1, 1)), closed_width=torch.zeros((1, 1, 1, 1)),
            closed_bar_x=torch.zeros((1, 1, 1, 1)),
        )
        with pytest.raises(ValueError, match="n_shards"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_m, n_shards=7,
            )
        # P0-3: K2 frontier & calib_offset shape mismatches
        fr_bad_op = SimpleNamespace(**{**fr_m.__dict__, "open_valid": torch.ones((2, 1, 1, 1), dtype=torch.bool)})
        with pytest.raises(ValueError, match="frontier open"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_bad_op, n_shards=1,  # type: ignore[arg-type]
            )
        fr_bad_cl = SimpleNamespace(**{**fr_m.__dict__, "closed_width": torch.zeros((1, 1, 1, 2))})
        with pytest.raises(ValueError, match="frontier.closed_width"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_bad_cl, n_shards=1,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="calib_offset"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_m, calib_offset=torch.zeros((1, 1, 1, 2)), n_shards=1,
            )
        with pytest.raises(ValueError, match="head_b_open shape"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_m, head_b_open=torch.zeros((2,), dtype=torch.int32),
                n_shards=1,
            )
        with pytest.raises(ValueError, match="head_b_open dtype"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_m, head_b_open=torch.zeros((1,), dtype=torch.float32),
                n_shards=1,
            )
        # P1-R6-03: wrong-device head_b_open & q_len==0 head_b_open validation in K2 and K1
        with pytest.raises(ValueError, match="head_b_open device"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.int64), fr_m,
                head_b_open=torch.empty((1,), dtype=torch.int32, device="meta"), n_shards=1,
            )
        with pytest.raises(ValueError, match="head_b_open dtype"):
            triton_k2_resident_attn_v80(
                torch.zeros((1, 1, 0, 64)), st_o, torch.zeros((1, 0), dtype=torch.int64),
                torch.zeros((1, 0), dtype=torch.int64), fr_m, head_b_open=torch.zeros((1,), dtype=torch.float32),
            )
        k2_r = triton_k2_resident_attn_v80(
            torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
            torch.zeros((1, 1), dtype=torch.int64), fr_m, calib_offset=torch.zeros((1, 1, 1, 1)),
            n_shards=16, return_lse=True,
        )
        assert isinstance(k2_r, tuple) and k2_r[0].shape == (1, 1, 1, 64) and k2_r[1].shape == (1, 1, 1)
        k2_nolse = triton_k2_resident_attn_v80(
            torch.zeros((1, 1, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
            torch.zeros((1, 1), dtype=torch.int64), fr_m, n_shards=1, return_lse=False,
        )
        assert isinstance(k2_nolse, torch.Tensor) and k2_nolse.shape == (1, 1, 1, 64)

        # K1 head_b_open error branches + anchor b_open=64 (BLOCK_C=128, num_warps=4) mock launch!
        mp.setattr(
            tf_ops, "_load_triton_frontier_module_v80",
            lambda: SimpleNamespace(_triton_frontier_select_kernel=_NoOpK()),
        )
        with pytest.raises(ValueError, match="head_b_open"):
            triton_select_frontier_v80(
                torch.zeros((1, 2, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                q_start=0, q_end=1, local_window=16, b_open=2, head_b_open=torch.zeros((3,), dtype=torch.int32),
            )
        with pytest.raises(ValueError, match="int32/int64"):
            triton_select_frontier_v80(
                torch.zeros((1, 2, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                q_start=0, q_end=1, local_window=16, b_open=2, head_b_open=torch.zeros((2,), dtype=torch.float32),
            )
        with pytest.raises(ValueError, match="head_b_open device"):
            triton_select_frontier_v80(
                torch.zeros((1, 2, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
                q_start=0, q_end=1, local_window=16, b_open=2,
                head_b_open=torch.empty((2,), dtype=torch.int32, device="meta"),
            )
        assert triton_select_frontier_v80(
            torch.zeros((1, 2, 1, 64)), st_o, torch.zeros((1, 1), dtype=torch.int64),
            q_start=0, q_end=1, local_window=16, b_open=64, head_b_open=torch.tensor([64, 32], dtype=torch.int32),
        ) is not None

        # Rope/Append launcher branches (mod None, cos/sin 2D/3D/4D & mismatch, mock kernel with/without valid_mask)
        mp.setattr(rp_ops, "_load_triton_rope_append_module_v80", lambda: None)
        assert triton_fused_rope_append_kv_v80(
            torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)),
            torch.zeros((2, 64)), torch.zeros((2, 64)), st_o,
        ) is None
        assert triton_append_kv_masked_v80(st_o, torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64))) is False
        fake_rp = SimpleNamespace(
            _triton_fused_rope_append_kv_kernel=_NoOpK(),
            _triton_append_kv_masked_kernel=_NoOpK(),
            _triton_rollback_kv_tree_kernel=_NoOpK(),
        )
        mp.setattr(rp_ops, "_load_triton_rope_append_module_v80", lambda: fake_rp)
        assert triton_fused_rope_append_kv_v80(
            torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)),
            torch.zeros((3, 64)), torch.zeros((3, 64)), st_o,
        ) is None
        assert triton_fused_rope_append_kv_v80(
            torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)),
            torch.zeros((2, 64)), torch.zeros((3, 64)), st_o,
        ) is None
        assert triton_fused_rope_append_kv_v80(
            torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)),
            torch.zeros((1, 2, 64)), torch.zeros((1, 2, 64)), st_o, valid_mask=torch.ones((1, 2), dtype=torch.bool),
        ) is not None
        assert triton_fused_rope_append_kv_v80(
            torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)),
            torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)), st_o,
        ) is not None
        assert triton_append_kv_masked_v80(
            st_o, torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64)),
            valid_mask=torch.ones((1, 2), dtype=torch.bool),
        ) is True
        assert triton_append_kv_masked_v80(st_o, torch.zeros((1, 1, 2, 64)), torch.zeros((1, 1, 2, 64))) is True
        assert triton_rollback_kv_tree_v80(st_o, torch.tensor([10]), sync_host_lens=[10]) is True
        assert triton_rollback_kv_tree_v80(st_o, torch.tensor([10]), sync_host_lens=None) is True

        # BI & MTP mock-kernel branches
        fake_bi = SimpleNamespace(_triton_bi_linear_kernel=_NoOpK(), _triton_bi_rmsnorm_kernel=_NoOpK())
        mp.setattr(bi_mod, "_load_triton_bi_module_v80", lambda: fake_bi)
        assert triton_bi_linear_v80(h_m, w_bi, b_bi).shape == (2, 32)
        assert triton_bi_rmsnorm_v80(h_m, torch.ones((64,))).shape == (2, 64)
        mp.setattr(mtp_ops, "_load_triton_mtp_module_v80", lambda: None)
        assert triton_mtp_predict_hidden_all_v80(h_m, u_m, b_m).shape == (2, 4, 64)
        assert triton_mtp_sliced_logits_all_v80(h_m, u_m, b_m, w_lm, sup)[1].shape == (2, 4, 32)
        fake_mtp = SimpleNamespace(
            _triton_mtp_shared_u_kernel=_NoOpK(), _triton_indirect_vocab_gemm_kernel=_NoOpK(),
        )
        mp.setattr(mtp_ops, "_load_triton_mtp_module_v80", lambda: fake_mtp)
        assert triton_mtp_predict_hidden_all_v80(h_m, u_m, b_m).shape == (2, 4, 64)
        assert triton_mtp_sliced_logits_all_v80(h_m, u_m, b_m, w_lm, sup, lm_bias=b_lm)[1].shape == (2, 4, 32)

        # In-process self-test branch coverage + P1-12 mutation killers (K2 zero/-inf, Fused R NaN, MTP NaN)!
        from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_ologt_v80
        from chord_v80.dense_bridge_decode.frontier_ops import _build_cover_for_state_v80
        from chord_v80.dense_bridge_decode.triton_decode_kernels import _bridge_decode_pytorch_fallback_v80
        from chord_v80.dense_bridge_decode.triton_rope_append_ops import apply_rotary_half_fp32_v80

        def _mock_k1(q_sc: torch.Tensor, st: Any, qp: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, Any]:
            del qp
            cov_m = _build_cover_for_state_v80(
                st, q_start=int(kw["q_start"]), q_end=int(kw["q_end"]),
                local_window=int(kw["local_window"]), n_leaves_valid=st.host_row_leaves[0], device=q_sc.device,
            )
            fr_m = select_decode_frontier_ologt_v80(
                q_sc, st, cov_m, cur_tlen=st.host_row_lens[0],
                b_open=int(kw["b_open"]), head_b_open=kw.get("head_b_open"),
            )
            return cov_m.p_hi_q.unsqueeze(0), fr_m

        def _mock_k2(
            q_sc: torch.Tensor, st: Any, qp: torch.Tensor, phi: torch.Tensor, fr: Any, **kw: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del kw
            q_raw = q_sc * (float(q_sc.size(-1)) ** 0.5)
            ref = _bridge_decode_pytorch_fallback_v80(
                q_raw, st, qp, phi, fr.closed_nodes, fr.closed_valid, fr.closed_lo, fr.closed_width,
                fr.closed_bar_x, fr.open_pages, fr.open_valid, local_window=16, use_cross_moment=True,
            )
            return ref["o_out"].to(q_sc.dtype), ref["lse_out"].to(torch.float32)

        def _mock_fused_r(
            q_i: torch.Tensor, k_i: torch.Tensor, v_i: torch.Tensor,
            cos_i: torch.Tensor, sin_i: torch.Tensor, st_i: Any, **kw: Any,
        ) -> torch.Tensor:
            del kw
            kr = apply_rotary_half_fp32_v80(k_i, cos_i, sin_i, out_dtype=st_i.kv_dtype)
            st_i.k_buf[0, :, :20].copy_(kr[0, :, 4:])
            st_i.v_buf[1, :, :24].copy_(v_i[1])
            return apply_rotary_half_fp32_v80(q_i, cos_i, sin_i, out_dtype=q_i.dtype)

        def _mock_rb(st_i: Any, tgt_i: torch.Tensor, **kw: Any) -> bool:
            del kw
            st_i.row_lens_t.copy_(tgt_i)
            st_i.row_leaves_t.copy_((tgt_i - st_i.sink_len).clamp_min(0) // st_i.page_size)
            return True

        with mp.context() as mp_st:
            mp_st.setenv("TRITON_INTERPRET", "0")
            mp_st.setattr(st_mod, "triton_select_frontier_v80", _mock_k1)
            mp_st.setattr(st_mod, "triton_k2_resident_attn_v80", _mock_k2)
            mp_st.setattr(st_mod, "triton_fused_rope_append_kv_v80", _mock_fused_r)
            mp_st.setattr(st_mod, "triton_rollback_kv_tree_v80", _mock_rb)
            rep_m = st_mod.run_kernel_self_test_v80("cpu")
            assert rep_m["passed"] is True and rep_m["batch_invariance_ok"] is True
            assert rep_m["k2_oracle_parity_pass"] is True and rep_m["rule6_eager_vs_cudagraph_pass"] is True
            # P1-12 mutation killer #1: K2 constant 0 / -inf MUST raise!
            mp_st.setattr(
                st_mod, "triton_k2_resident_attn_v80",
                lambda q_sc, *a, **k: (torch.zeros_like(q_sc), torch.full(q_sc.shape[:3], -float("inf"))),
            )
            with pytest.raises(RuntimeError, match="oracle"):
                st_mod.run_kernel_self_test_v80("cpu")
            mp_st.setattr(st_mod, "triton_k2_resident_attn_v80", _mock_k2)
            # P1-12 mutation killer #2: Fused R NaN MUST raise!
            mp_st.setattr(
                st_mod, "triton_fused_rope_append_kv_v80",
                lambda q_i, *a, **k: torch.full_like(q_i, float("nan")),
            )
            with pytest.raises(RuntimeError, match="nonfinite"):
                st_mod.run_kernel_self_test_v80("cpu")
            mp_st.setattr(st_mod, "triton_fused_rope_append_kv_v80", _mock_fused_r)
            # P1-12 mutation killer #3: MTP NaN MUST raise!
            mp_st.setattr(
                st_mod, "triton_mtp_sliced_logits_all_v80",
                lambda h_i, u_i, b_i, w_i, s_i, **k: (
                    torch.full((int(h_i.size(0)), int(b_i.size(0)), int(h_i.size(1))), float("nan")),
                    torch.full((int(h_i.size(0)), int(b_i.size(0)), int(s_i.size(0))), float("nan")),
                ),
            )
            with pytest.raises(RuntimeError, match="nonfinite"):
                st_mod.run_kernel_self_test_v80("cpu")

        # In-process frontier_ops K2 + telemetry + cache prewritten_kv dispatch coverage!
        import chord_v80.dense_bridge_decode.frontier_ops as f_ops

        with mp.context() as mp_fo:
            mp_fo.setenv("TRITON_INTERPRET", "0")
            mp_fo.setattr(f_ops, "can_use_triton_k2_v80", lambda *a, **k: True)
            mp_fo.setattr(f_ops, "triton_k2_resident_attn_v80", lambda q_sc, *a, **k: torch.zeros_like(q_sc))
            cfg_k2 = BridgeDecodeConfigV80(
                arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
                middle_b_open=2, anchor_b_open=2, use_cuda_graph=False, use_resident_k2=True,
                kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
            )
            c_k2 = IncrementalDyadicBridgeCacheV80(
                n_layers=1, batch_size=1, num_kv_heads=1, head_dim=64, config=cfg_k2,
                device=torch.device("cpu"), kv_dtype=torch.float32,
            )
            c_k2.telemetry = FrontierTelemetryV80.create(1, 2, "cpu")
            k_pf = torch.zeros((1, 1, 52, 64), dtype=torch.float32)
            ol_p, nl_p = c_k2.layers[0].append_tokens(k_pf, k_pf, prewritten_kv=True)
            o_p = run_incremental_bridge_attn_v80(
                torch.zeros((1, 2, 52, 64)), c_k2.layers[0], ol_p, nl_p,
                layer_idx=0, n_layers=1, config=cfg_k2, telemetry=c_k2.telemetry,
            )
            assert o_p.shape == (1, 2, 52, 64)
            ol_d, nl_d = c_k2.layers[0].append_tokens(k_pf[:, :, :1, :], k_pf[:, :, :1, :], prewritten_kv=True)
            o_d = run_incremental_bridge_attn_v80(
                torch.zeros((1, 2, 1, 64)), c_k2.layers[0], ol_d, nl_d,
                layer_idx=0, n_layers=1, config=cfg_k2, telemetry=c_k2.telemetry,
            )
            assert o_d.shape == (1, 2, 1, 64) and c_k2.telemetry.snapshot_cpu()["step_count"][0] > 0
            c_k2.reset()
            assert c_k2.telemetry.snapshot_cpu()["step_count"] == [0]

    # Loader cold/warm/stub/spec-None/no-triton branches for all 4 new kernel loaders
    with monkeypatch.context() as mp:
        mp.setenv("TRITON_INTERPRET", "0")
        loader_specs = (
            (
                k2_src, "_TRITON_K2_MOD_CACHE", "_load_triton_k2_module_v80",
                lambda: can_use_triton_k2_v80(x_cpu, acc_dtype=torch.float32, head_dim=64, page_size=16),
            ),
            (
                rp_src, "_TRITON_ROPE_MOD_CACHE", "_load_triton_rope_append_module_v80",
                lambda: can_use_triton_rope_append_v80(x_cpu, k_cpu, head_dim=64),
            ),
            (bi_mod, "_TRITON_BI_MOD_CACHE", "_load_triton_bi_module_v80", lambda: can_use_triton_bi_v80(h_m, w_bi)),
            (
                mtp_src, "_TRITON_MTP_MOD_CACHE", "_load_triton_mtp_module_v80",
                lambda: can_use_triton_mtp_v80(h_m, u_m, w_lm),
            ),
        )
        for mod_l, cache_attr, fn_name, can_call in loader_specs:
            loader = getattr(mod_l, fn_name)
            with tempfile.TemporaryDirectory() as tmp_d:
                with mp.context() as mp_tmp:
                    mp_tmp.setattr(tempfile, "gettempdir", lambda _d=tmp_d: _d)
                    mp_tmp.setattr(mod_l, cache_attr, {})
                    assert loader() is not None
                    assert loader() is not None  # memory cache hit
                    mp_tmp.setattr(mod_l, cache_attr, {})
                    assert loader() is not None  # warm on-disk file hit
                    stub_tl = SimpleNamespace(constexpr=Any)
                    stub_tr = SimpleNamespace(jit=lambda fn: fn, language=stub_tl)
                    with mp.context() as mp2:
                        mp2.setitem(sys.modules, "triton", stub_tr)
                        mp2.setitem(sys.modules, "triton.language", stub_tl)
                        mp2.setattr(mod_l, cache_attr, {})
                        assert loader() is not None
                    with mp.context() as mp3:
                        mp3.setattr(mod_l, cache_attr, {})
                        mp3.setattr(mod_l.importlib.util, "spec_from_file_location", lambda *a, **k: None)
                        assert loader() is None
                    with mp.context() as mp4:
                        mp4.setitem(sys.modules, "triton", None)
                        mp4.setenv("TRITON_INTERPRET", "1")
                        assert can_call() is False
                        assert loader() is None
            with mp.context() as mp5:
                mp5.setenv("TRITON_INTERPRET", "1")
                assert loader() is None  # JIT-first tl.sum mismatch fails closed

    # 6. 4-dtype FakeTensorMode purity across all Phase 2A ops + Rule 6 telemetry + bridge attention!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode():
            xf = torch.empty((2, 64), device="cuda", dtype=dt)
            wf = torch.empty((32, 64), device="cuda", dtype=dt)
            wr = torch.empty((64,), device="cuda", dtype=dt)
            assert triton_bi_linear_v80(xf, wf).dtype == dt
            assert triton_bi_rmsnorm_v80(xf, wr).dtype == dt
            uf = torch.empty((64, 16), device="cuda", dtype=dt)
            bf = torch.empty((4, 16, 64), device="cuda", dtype=dt)
            wlm = torch.empty((128, 64), device="cuda", dtype=dt)
            sup_f = torch.empty((32,), device="cuda", dtype=torch.int64)
            hp_f, z_f = triton_mtp_sliced_logits_all_v80(xf, uf, bf, wlm, sup_f)
            assert hp_f.dtype == dt and z_f.dtype == torch.float32
            q4 = torch.empty((1, 4, 1, 64), device="cuda", dtype=dt)
            k4 = torch.empty((1, 2, 64, 64), device="cuda", dtype=dt)
            assert not can_use_triton_frontier_v80(q4, acc_dtype=torch.float32, num_levels=4, b_open=2, beam_width=2)
            assert not can_use_triton_k2_v80(q4, acc_dtype=torch.float32, head_dim=64, page_size=16)
            assert not can_use_triton_rope_append_v80(q4, k4, head_dim=64)
            assert not can_use_triton_bi_v80(xf, wf)
            assert not can_use_triton_mtp_v80(xf, uf, wlm)
            hb_f = torch.empty((1, 4), device="cuda", dtype=torch.int32)
            cfg_f = BridgeDecodeConfigV80(
                arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
                middle_b_open=2, anchor_b_open=2, use_cuda_graph=False,
                budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=hb_f, head_b_open_cap=2,
            )
            c_f = IncrementalDyadicBridgeCacheV80(
                n_layers=1, batch_size=1, num_kv_heads=2, head_dim=64,
                config=cfg_f, device=torch.device("cuda"), kv_dtype=dt,
            )
            c_f.telemetry = FrontierTelemetryV80.create(1, 4, "cuda")
            ol_f, nl_f = c_f.layers[0].append_tokens(k4, k4)
            o_f = run_incremental_bridge_attn_v80(
                q4, c_f.layers[0], ol_f, nl_f, layer_idx=0, n_layers=1, config=cfg_f, telemetry=c_f.telemetry
            )
            assert o_f.shape == (1, 4, 1, 64) and o_f.dtype == dt
            # P2-5: compute_optimal_head_budgets_v80 MUST be 100% 4-dtype FakeCUDA pure!
            sens_f = torch.empty((4,), device="cuda", dtype=dt)
            b_opt_f = compute_optimal_head_budgets_v80(sens_f, total_budget=16, min_open=1, max_open=8)
            assert b_opt_f.shape == (4,) and b_opt_f.dtype == torch.int32 and b_opt_f.device.type == "cuda"
            # Rollback under FakeCUDA (sync-free!)
            assert c_f.layers[0].rollback_tokens(torch.empty((1,), device="cuda", dtype=torch.int64)) is True


def test_phase2a_interpret_e2e_selftest_k1_k2_fused_r_rollback_bi_mtp() -> None:
    """Strict -Werror GPU-first E2E (native CUDA when available, else TRITON_INTERPRET=1): self-test + K1/K2 + R2."""
    use_cuda = torch.cuda.is_available()
    script = r"""
import contextlib, dataclasses, math, os, torch
DEV_S = "cuda" if torch.cuda.is_available() else "cpu"
DEV = torch.device(DEV_S)
if DEV_S == "cpu":
    os.environ["TRITON_INTERPRET"] = "1"
else:
    os.environ["TRITON_INTERPRET"] = "0"

from chord_v80.dense_bridge_decode import (
    BUDGET_POLICY_OPTIMAL_V80, BridgeDecodeConfigV80, FrontierTelemetryV80,
    IncrementalDyadicBridgeCacheV80, IncrementalLayerTreeStateV80,
    run_incremental_bridge_attn_v80, run_kernel_self_test_v80,
    triton_fused_rope_append_kv_v80, triton_k2_resident_attn_v80,
    triton_mtp_sliced_logits_all_v80, triton_select_frontier_v80,
)
from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
from chord_v80.dense_bridge_decode.decode_frontier_fast import (
    compute_cell_enclosures_sparse_v80,
    select_decode_frontier_step1_batched_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_kernels import _bridge_decode_pytorch_fallback_v80
from chord_v80.dense_bridge_decode.triton_rope_append_ops import apply_rotary_half_fp32_v80
from chord_v80.dense_bridge_decode.triton_tree_ops import triton_append_kv_step1_v80
from chord_v80.dense_bridge_decode import triton_frontier_ops as _tf_ops
from chord_v80.dense_bridge_decode import triton_kernel_selftest_v80 as _st_m

@contextlib.contextmanager
def _pytorch_frontier_mode():
    if DEV_S == "cpu":
        os.environ["TRITON_INTERPRET"] = "0"
        try:
            yield
        finally:
            os.environ["TRITON_INTERPRET"] = "1"
    else:
        orig = _tf_ops.can_use_triton_frontier_v80
        _tf_ops.can_use_triton_frontier_v80 = lambda *a, **kw: False
        try:
            yield
        finally:
            _tf_ops.can_use_triton_frontier_v80 = orig

# 1. Fail-closed Phase 2A + Rule 6 self-test (all 10 checks!)
rep = run_kernel_self_test_v80(DEV_S)
assert rep["passed"] is True and rep["rule6_heterogeneous_head_budgets_pass"] is True
assert rep["m61_strictly_beats_uniform_pass"] is True and rep["k2_nshards_1_16_32_bit_identical"] is True

# 2. K1 (heterogeneous head_b_open=[1,4,2,0]) + K2 (NS=1==16==32 & calib_offset) vs PyTorch Phase-3 reference!
g = torch.Generator(device="cpu").manual_seed(2040)
b_sz, h_q, h_kv, q_len, t_len, d_h = 2, 4, 2, 3, 100, 64
st = IncrementalLayerTreeStateV80(
    batch_size=b_sz, num_kv_heads=h_kv, head_dim=d_h, max_seq_len=128, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
k = (torch.randn((b_sz, h_kv, t_len, d_h), generator=g) * 0.25).to(DEV)
v = (torch.randn((b_sz, h_kv, t_len, d_h), generator=g) * 0.5).to(DEV)
st.append_tokens(k, v)
q = (torch.randn((b_sz, h_q, q_len, d_h), generator=g) * 0.25).to(DEV)
q_sc = q * (1.0 / math.sqrt(d_h))
q_pos = torch.tensor([[97, 98, 99], [97, 98, 99]], dtype=torch.int64, device=DEV)
hb = torch.tensor([1, 4, 2, 0], dtype=torch.int32, device=DEV)
k1_out = triton_select_frontier_v80(
    q_sc, st, q_pos, q_start=97, q_end=100, local_window=16, b_open=4, head_b_open=hb, compute_alarm=True,
)
assert k1_out is not None
p_hi, fr = k1_out
assert [int(fr.open_valid[0, h, 2].sum().item()) for h in range(h_q)] == [1, 4, 2, 0]
cal = torch.full_like(fr.closed_width, 0.05)
o1, l1 = triton_k2_resident_attn_v80(q_sc, st, q_pos, p_hi, fr, calib_offset=cal, n_shards=1, return_lse=True)
o16, l16 = triton_k2_resident_attn_v80(q_sc, st, q_pos, p_hi, fr, calib_offset=cal, n_shards=16, return_lse=True)
o32, l32 = triton_k2_resident_attn_v80(q_sc, st, q_pos, p_hi, fr, calib_offset=cal, n_shards=32, return_lse=True)
assert torch.equal(o1, o16) and torch.equal(o1, o32) and torch.equal(l1, l16) and torch.equal(l1, l32)
for qi in range(q_len):
    ref = _bridge_decode_pytorch_fallback_v80(
        q[:, :, qi : qi + 1, :], st, q_pos[:, qi : qi + 1], p_hi[:, qi : qi + 1],
        fr.closed_nodes[:, :, qi : qi + 1, :], fr.closed_valid[:, :, qi : qi + 1, :],
        fr.closed_lo[:, :, qi : qi + 1, :], fr.closed_width[:, :, qi : qi + 1, :],
        fr.closed_bar_x[:, :, qi : qi + 1, :], fr.open_pages[:, :, qi : qi + 1, :],
        fr.open_valid[:, :, qi : qi + 1, :], local_window=16, use_cross_moment=True,
        calib_log_bias=cal[:, :, qi : qi + 1, :],
    )["o_out"]
    assert float((o1[:, :, qi : qi + 1, :] - ref).abs().max().item()) <= 1.0e-5

# 3. End-to-end frontier_ops K1+K2 dispatch + Rule 6 telemetry + masked append + O(log T) rollback & re-append parity!
cfg = BridgeDecodeConfigV80(
    arm="A7", max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
    middle_b_open=4, anchor_b_open=4, use_cuda_graph=False, use_resident_k2=True,
    budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=hb.unsqueeze(0), head_b_open_cap=4,
    kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
cache = IncrementalDyadicBridgeCacheV80(
    n_layers=1, batch_size=2, num_kv_heads=2, head_dim=64, config=cfg,
    device=DEV, kv_dtype=torch.float32,
)
cache.telemetry = FrontierTelemetryV80.create(1, 4, DEV_S)
vm = torch.ones((2, 80), dtype=torch.bool, device=DEV)
vm[0, :12] = False
ol, nl = cache.layers[0].append_tokens(k[:, :, :80, :], v[:, :, :80, :], valid_mask=vm)
assert nl == [68, 80]
o_pf = run_incremental_bridge_attn_v80(
    torch.randn((2, 4, 80, 64), generator=g).to(DEV), cache.layers[0], ol, nl,
    layer_idx=0, n_layers=1, config=cfg, valid_mask=vm, telemetry=cache.telemetry,
)
assert o_pf.shape == (2, 4, 80, 64)
ol1, nl1 = cache.layers[0].append_tokens(k[:, :, 80:81, :], v[:, :, 80:81, :])
o_s1 = run_incremental_bridge_attn_v80(
    torch.randn((2, 4, 1, 64), generator=g).to(DEV), cache.layers[0], ol1, nl1,
    layer_idx=0, n_layers=1, config=cfg, telemetry=cache.telemetry,
)
assert o_s1.shape == (2, 4, 1, 64)
snap = cache.telemetry.snapshot_cpu()
assert snap["step_count"][0] > 0
assert snap["mean_opened_pages"][0][3] == 0.0 and snap["mean_opened_pages"][0][1] > snap["mean_opened_pages"][0][0]
assert cache.layers[0].rollback_tokens(torch.tensor([36, 40], device=DEV), sync_host_lens=[36, 40]) is True
assert cache.layers[0].host_row_lens == [36, 40] and cache.layers[0].row_lens_t.tolist() == [36, 40]
cache.reset()
assert cache.telemetry.snapshot_cpu()["step_count"] == [0]

# 4. Real-Domain Regression Witnesses (P0-1, P0-3, P1-1, P1-3, P1-4, P1-5, P1-6, P1-8, P1-9, R2 P1-6/7/8)!
# P0-1: 1D indices + 2D validity & 2D indices + 1D validity match PyTorch identically!
h_p01 = torch.ones((2, 16), dtype=torch.float32, device=DEV)
u_p01 = torch.zeros((16, 4), dtype=torch.float32, device=DEV)
b_p01 = torch.zeros((1, 4, 16), dtype=torch.float32, device=DEV)
w_p01 = torch.full((3, 16), 0.25, dtype=torch.float32, device=DEV)
_, z_12_t = triton_mtp_sliced_logits_all_v80(
    h_p01, u_p01, b_p01, w_p01, torch.tensor([0, 2], device=DEV),
    support_valid=torch.tensor([[True, False], [False, True]], device=DEV), use_triton=True,
)
_, z_12_r = triton_mtp_sliced_logits_all_v80(
    h_p01, u_p01, b_p01, w_p01, torch.tensor([0, 2], device=DEV),
    support_valid=torch.tensor([[True, False], [False, True]], device=DEV), use_triton=False,
)
assert torch.equal(z_12_t, z_12_r) and float(z_12_t[1, 0, 1].item()) == 4.0 and torch.isneginf(z_12_t[1, 0, 0])
_, z_21_t = triton_mtp_sliced_logits_all_v80(
    h_p01, u_p01, b_p01, w_p01, torch.tensor([[0, 2], [0, 2]], device=DEV),
    support_valid=torch.tensor([True, False], device=DEV), use_triton=True,
)
_, z_21_r = triton_mtp_sliced_logits_all_v80(
    h_p01, u_p01, b_p01, w_p01, torch.tensor([[0, 2], [0, 2]], device=DEV),
    support_valid=torch.tensor([True, False], device=DEV), use_triton=False,
)
assert torch.equal(z_21_t, z_21_r)

# P1-1: Padded query q_pos=-1 emits out=0, lse=-inf in K2!
st_p1 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=32, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
st_p1.append_tokens(torch.zeros((1, 1, 20, 64), device=DEV), torch.ones((1, 1, 20, 64), device=DEV))
fr_empty = triton_select_frontier_v80(
    torch.zeros((1, 1, 1, 64), device=DEV), st_p1, torch.tensor([[-1]], dtype=torch.int64, device=DEV),
    q_start=0, q_end=1, local_window=8, b_open=0, compute_alarm=False,
)[1]
o_pad, lse_pad = triton_k2_resident_attn_v80(
    torch.zeros((1, 1, 1, 64), device=DEV), st_p1, torch.tensor([[-1]], dtype=torch.int64, device=DEV),
    torch.tensor([[0]], dtype=torch.int64, device=DEV), fr_empty, n_shards=1, return_lse=True,
)
assert float(o_pad.abs().max().item()) == 0.0 and bool(torch.isneginf(lse_pad).all().item())

# P0-3: K2 in-kernel guards ignore out-of-range closed node == n_nodes and open page == -1!
fr_oob = AdaptiveFrontierV80(
    q_start=0, q_end=1,
    closed_nodes=torch.tensor([[[[st_p1.n_nodes]]]], dtype=torch.int64, device=DEV),
    closed_valid=torch.ones((1, 1, 1, 1), dtype=torch.bool, device=DEV),
    closed_lo=torch.zeros((1, 1, 1, 1), device=DEV), closed_width=torch.zeros((1, 1, 1, 1), device=DEV),
    closed_bar_x=torch.zeros((1, 1, 1, 1), device=DEV),
    open_pages=torch.tensor([[[[-1]]]], dtype=torch.int64, device=DEV),
    open_valid=torch.ones((1, 1, 1, 1), dtype=torch.bool, device=DEV),
    alarm_mask=torch.zeros((1, 1, 1), dtype=torch.bool, device=DEV),
    alarm_closed=torch.zeros((1, 1, 1), dtype=torch.bool, device=DEV),
    z_low_log=torch.zeros((1, 1, 1), device=DEV), max_init_u=torch.zeros((1, 1, 1), device=DEV),
)
o_oob = triton_k2_resident_attn_v80(
    torch.zeros((1, 1, 1, 64), device=DEV), st_p1, torch.tensor([[10]], dtype=torch.int64, device=DEV),
    torch.tensor([[0]], dtype=torch.int64, device=DEV), fr_oob, n_shards=1,
)
assert bool(torch.isfinite(o_oob).all().item()) and abs(float(o_oob[0, 0, 0, 0].item()) - 1.0) < 1e-5
st_full = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=8, sink_len=2, page_size=8,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
st_full.row_lens_t.fill_(8)
assert triton_append_kv_step1_v80(
    st_full, torch.ones((1, 1, 1, 64), device=DEV), torch.ones((1, 1, 1, 64), device=DEV),
    valid_mask=torch.ones((1, 1), dtype=torch.bool, device=DEV),
) is True
assert st_full.row_lens_t.tolist() == [8]

# P1-3: Wide-cell calibration & Phase-3 parity (cal in {0, -40, +40})!
st_p3 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=32, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
k_p3 = torch.zeros((1, 1, 28, 64), dtype=torch.float32, device=DEV)
k_p3[0, 0, 4:20:2, 0] = 100.0
k_p3[0, 0, 0, 0] = 80.0
v_p3 = torch.ones((1, 1, 28, 64), dtype=torch.float32, device=DEV)
v_p3[:, :, 4:20] = 3.0
st_p3.append_tokens(k_p3, v_p3)
q_p3 = torch.zeros((1, 1, 1, 64), dtype=torch.float32, device=DEV)
q_p3[..., 0] = 8.0
q_p3_sc = q_p3 / 8.0
qp_p3 = torch.tensor([[27]], dtype=torch.int64, device=DEV)
phi_p3, fr_p3 = triton_select_frontier_v80(
    q_p3_sc, st_p3, qp_p3, q_start=27, q_end=28, local_window=8, b_open=0, compute_alarm=False,
)
for cal_v in (0.0, -40.0, 40.0):
    cal_t = torch.full_like(fr_p3.closed_width, cal_v)
    o_k2_c, l_k2_c = triton_k2_resident_attn_v80(
        q_p3_sc, st_p3, qp_p3, phi_p3, fr_p3, calib_offset=cal_t, n_shards=1, return_lse=True,
    )
    ref_c = _bridge_decode_pytorch_fallback_v80(
        q_p3, st_p3, qp_p3, phi_p3, fr_p3.closed_nodes, fr_p3.closed_valid,
        fr_p3.closed_lo, fr_p3.closed_width, fr_p3.closed_bar_x, fr_p3.open_pages, fr_p3.open_valid,
        local_window=8, use_cross_moment=True, calib_log_bias=cal_t,
    )
    assert float((o_k2_c - ref_c["o_out"]).abs().max().item()) < 1e-4
    assert float((l_k2_c - ref_c["lse_out"].float()).abs().max().item()) < 1e-3

# P1-4 & P1-5: PyTorch outward width (lo + w >= hi) & exact K1 vs PyTorch wake-decision parity!
st_p4 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=32, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
k_p4 = torch.zeros((1, 1, 28, 64), dtype=torch.float32, device=DEV)
k_p4[0, 0, 4:12, 0] = -2.25
k_p4[0, 0, 12:20, 0] = 1.0
st_p4.append_tokens(k_p4, torch.zeros_like(k_p4))
q_p4 = torch.zeros((1, 1, 1, 64), dtype=torch.float32, device=DEV)
q_p4[..., 0] = 1.0
lo4, hi4, w4, _, _ = compute_cell_enclosures_sparse_v80(
    q_p4, st_p4, torch.zeros((1, 1, 1, 1), dtype=torch.int64, device=DEV)
)
assert float((lo4 + w4).item()) >= float(hi4.item())
for sink_sc, alt_v, tw in ((35.0, 0.0, 1.0e-20), (4.36, 1.0, 0.2)):
    st_w = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=32, sink_len=4, page_size=16,
        min_cross_level=1, device=DEV, kv_dtype=torch.float32,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    k_w = torch.zeros((1, 1, 28, 64), dtype=torch.float32, device=DEV)
    k_w[0, 0, 0, 0] = sink_sc
    k_w[0, 0, 4:20:2, 0] = alt_v
    k_w[0, 0, 5:20:2, 0] = -alt_v
    st_w.append_tokens(k_w, torch.zeros_like(k_w))
    qp_w = torch.tensor([[27]], dtype=torch.int64, device=DEV)
    _, fr_k1 = triton_select_frontier_v80(
        q_p4, st_w, qp_w, q_start=27, q_end=28, local_window=8, b_open=1, tau_wake=tw,
        compute_alarm=True, gate_by_alarm=True,
    )
    with _pytorch_frontier_mode():
        _, fr_pt = select_decode_frontier_step1_batched_v80(
            q_p4, st_w, qp_w, local_window=8, b_open=1, tau_wake=tw, gate_by_alarm=True,
        )
    assert bool(fr_k1.alarm_closed.item()) == bool(fr_pt.alarm_closed.item())

# P1-6: Per-head head_b_open enforced identically on PyTorch fallback (including cap=64!)
st_p6 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=2, head_dim=64, max_seq_len=256, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
st_p6.append_tokens(torch.randn((1, 2, 120, 64), generator=g).to(DEV), torch.zeros((1, 2, 120, 64), device=DEV))
with _pytorch_frontier_mode():
    _, fr_p6 = select_decode_frontier_step1_batched_v80(
        torch.randn((1, 4, 1, 64), generator=g).to(DEV), st_p6, torch.tensor([[119]], dtype=torch.int64, device=DEV),
        local_window=16, b_open=64, head_b_open=torch.tensor([0, 1, 2, 4], dtype=torch.int32, device=DEV),
    )
assert [int(fr_p6.open_valid[0, h, 0].sum().item()) for h in range(4)] == [0, 1, 2, 4]

# P1-8: Rollback with default sync_host_lens=None keeps host/device consistent on re-append!
st_p8 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=64, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
st_p8.append_tokens(
    torch.randn((1, 1, 36, 64), generator=g).to(DEV), torch.randn((1, 1, 36, 64), generator=g).to(DEV)
)
assert st_p8.rollback_tokens(torch.tensor([18], device=DEV)) is True
assert st_p8.host_row_lens == [18] and st_p8.host_row_leaves == [0]
st_p8.append_tokens(
    torch.randn((1, 1, 2, 64), generator=g).to(DEV), torch.randn((1, 1, 2, 64), generator=g).to(DEV)
)
assert st_p8.host_row_lens == [20] and st_p8.host_row_leaves == [1]
assert st_p8.row_lens_t.tolist() == [20] and st_p8.row_leaves_t.tolist() == [1]

# P1-9: Exact FP32-intermediate RoPE parity across FP32->FP16, FP16->FP32, FP32->BF16, FP16->FP16!
for in_dt, kv_dt in (
    (torch.float32, torch.float16),
    (torch.float16, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.float16, torch.float16),
):
    st_p9 = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=16, sink_len=4, page_size=8,
        min_cross_level=1, device=DEV, kv_dtype=kv_dt,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    k_p9 = torch.zeros((1, 1, 1, 64), dtype=in_dt, device=DEV)
    k_p9[0, 0, 0, 0] = 1.0002
    k_p9[0, 0, 0, 32] = 1.0
    q_p9 = k_p9.clone()
    ang_p9 = torch.full((1, 1, 1, 64), math.pi / 4.0, dtype=torch.float32, device=DEV)
    q_f9 = triton_fused_rope_append_kv_v80(q_p9, k_p9, k_p9, ang_p9.cos(), ang_p9.sin(), st_p9)
    q_r9 = apply_rotary_half_fp32_v80(q_p9, ang_p9.cos(), ang_p9.sin(), out_dtype=in_dt)
    k_r9 = apply_rotary_half_fp32_v80(k_p9, ang_p9.cos(), ang_p9.sin(), out_dtype=kv_dt)
    assert torch.equal(q_f9, q_r9) and torch.equal(st_p9.k_buf[:, :, :1, :], k_r9)

# R2 P1-6 & P1-7: Extreme-width alignment w in {100, 200, 1000} & closed-node causality!
def _mk_fr_r2(b_i, h_i, q_i, f_i, w_v=0.0):
    return AdaptiveFrontierV80(
        q_start=0, q_end=q_i,
        closed_nodes=torch.zeros((b_i, h_i, q_i, f_i), dtype=torch.int64, device=DEV),
        closed_valid=torch.ones((b_i, h_i, q_i, f_i), dtype=torch.bool, device=DEV),
        closed_lo=torch.zeros((b_i, h_i, q_i, f_i), dtype=torch.float32, device=DEV),
        closed_width=torch.full((b_i, h_i, q_i, f_i), w_v, dtype=torch.float32, device=DEV),
        closed_bar_x=torch.zeros((b_i, h_i, q_i, f_i), dtype=torch.float32, device=DEV),
        open_pages=torch.zeros((b_i, h_i, q_i, 0), dtype=torch.int64, device=DEV),
        open_valid=torch.zeros((b_i, h_i, q_i, 0), dtype=torch.bool, device=DEV),
        alarm_mask=torch.zeros((b_i, h_i, q_i), dtype=torch.bool, device=DEV),
        alarm_closed=torch.zeros((b_i, h_i, q_i, f_i), dtype=torch.bool, device=DEV),
        z_low_log=torch.zeros((b_i, h_i, q_i), dtype=torch.float32, device=DEV),
        max_init_u=torch.zeros((b_i, h_i, q_i), dtype=torch.float32, device=DEV),
    )

st_r6 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=36, sink_len=4, page_size=16,
    min_cross_level=1, device=DEV, kv_dtype=torch.float32,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
v_r6 = torch.ones((1, 1, 28, 64), dtype=torch.float32, device=DEV)
v_r6[0, 0, 4:20, :] = 3.0
st_r6.append_tokens(torch.zeros((1, 1, 28, 64), device=DEV), v_r6)
q_r6 = torch.zeros((1, 1, 1, 64), device=DEV)
qp_r6 = torch.tensor([[27]], dtype=torch.int64, device=DEV)
ph_r6 = torch.tensor([[1]], dtype=torch.int64, device=DEV)
for w_v in (100.0, 200.0, 1000.0):
    fr_r6 = _mk_fr_r2(1, 1, 1, 1, w_v)
    o6k, l6k = triton_k2_resident_attn_v80(q_r6, st_r6, qp_r6, ph_r6, fr_r6, n_shards=1, return_lse=True)
    r6p = _bridge_decode_pytorch_fallback_v80(
        q_r6, st_r6, qp_r6, ph_r6, fr_r6.closed_nodes, fr_r6.closed_valid, fr_r6.closed_lo,
        fr_r6.closed_width, fr_r6.closed_bar_x, fr_r6.open_pages, fr_r6.open_valid, local_window=8,
    )
    # Lean #63/#64 zero-slack m_cert (w_v in {100,200,1000} -> narrow_boost=0, m_eff=bar_x=0): 12*(v=1) + 16*(v=3)
    assert abs(float(o6k[0, 0, 0, 0].item()) - (60.0 / 28.0)) < 1e-5
    assert abs(float(l6k[0, 0, 0].item()) - math.log(28.0)) < 1e-5
    assert abs(float(r6p["o_out"][0, 0, 0, 0].item()) - (60.0 / 28.0)) < 1e-5
    assert abs(float(r6p["lse_out"][0, 0, 0].item()) - math.log(28.0)) < 1e-5
z0_1 = torch.tensor([[0]], dtype=torch.int64, device=DEV)
o7k, l7k = triton_k2_resident_attn_v80(q_r6, st_r6, z0_1, z0_1, fr_r6, n_shards=1, return_lse=True)
assert abs(float(o7k[0, 0, 0, 0].item()) - 1.0) < 1e-6 and abs(float(l7k[0, 0, 0].item())) < 1e-6

# R5 Regressions (P0-R5-01 causal V NaN/inf, P1-R5-02 FP16 C_HI rescale, P1-R5-03 head_b_open int32/64 & wrap)!
for _bv in (float("nan"), float("inf"), float("-inf")):
    st_r51 = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=32, sink_len=4, page_size=16,
        min_cross_level=1, device=DEV, kv_dtype=torch.float32,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    v_r51 = torch.full((1, 1, 4, 64), 2.0, device=DEV)
    v_r51[0, 0, 1, 0] = _bv
    st_r51.append_tokens(torch.zeros((1, 1, 4, 64), device=DEV), v_r51)
    o_r51 = triton_k2_resident_attn_v80(
        torch.zeros((1, 1, 2, 64), device=DEV), st_r51, torch.tensor([[0, 1]], dtype=torch.int64, device=DEV),
        torch.zeros((1, 2), dtype=torch.int64, device=DEV), _mk_fr_r2(1, 1, 2, 0), n_shards=1,
    )
    assert abs(float(o_r51[0, 0, 0, 0].item()) - 2.0) < 1e-6
    assert bool(torch.isnan(o_r51[0, 0, 1, 0]).item()) if _bv != _bv else float(o_r51[0, 0, 1, 0].item()) == _bv

st_r52 = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=36, sink_len=4, page_size=16,
    min_cross_level=0, device=DEV, kv_dtype=torch.float16,
    acc_dtype=torch.float32, cross_dtype=torch.float32,
)
k_r52 = torch.zeros((1, 1, 28, 64), dtype=torch.float16, device=DEV)
k_r52[0, 0, 4:12, 0] = 100.0
k_r52[0, 0, 12:20, 0] = -100.0
v_r52 = torch.ones((1, 1, 28, 64), dtype=torch.float16, device=DEV)
v_r52[0, 0, 4:12, 0] = 100.0
v_r52[0, 0, 12:20, 0] = -100.0
st_r52.append_tokens(k_r52, v_r52)
q_r52 = torch.zeros((1, 1, 1, 64), dtype=torch.float32, device=DEV)
q_r52[0, 0, 0, 0] = 0.04
qp_r52 = torch.tensor([[27]], dtype=torch.int64, device=DEV)
ph_r52, fr_r52 = triton_select_frontier_v80(
    q_r52 / 8.0, st_r52, qp_r52, q_start=27, q_end=28, local_window=8, b_open=0, compute_alarm=False,
)
o_r52 = triton_k2_resident_attn_v80(q_r52 / 8.0, st_r52, qp_r52, ph_r52, fr_r52, n_shards=1)
ref_r52 = _bridge_decode_pytorch_fallback_v80(
    q_r52, st_r52, qp_r52, ph_r52, fr_r52.closed_nodes, fr_r52.closed_valid, fr_r52.closed_lo,
    fr_r52.closed_width, fr_r52.closed_bar_x, fr_r52.open_pages, fr_r52.open_valid,
    local_window=8, use_cross_moment=True,
)["o_out"]
assert bool(torch.isfinite(o_r52).all().item())
assert abs(float(o_r52[0, 0, 0, 0].item()) - float(ref_r52[0, 0, 0, 0].item())) < 5e-2
for _bad_hb in (torch.tensor([0.75], device=DEV), torch.tensor([True], device=DEV)):
    try:
        triton_k2_resident_attn_v80(q_r52 / 8.0, st_r52, qp_r52, ph_r52, fr_r52, head_b_open=_bad_hb, n_shards=1)
        raise AssertionError("head_b_open non-int accepted!")
    except ValueError:
        pass
ph_r53, fr_r53 = triton_select_frontier_v80(
    q_r52 / 8.0, st_r52, qp_r52, q_start=27, q_end=28, local_window=8, b_open=1, compute_alarm=True,
)
o_r53a = triton_k2_resident_attn_v80(
    q_r52 / 8.0, st_r52, qp_r52, ph_r53, fr_r53,
    head_b_open=torch.tensor([1], dtype=torch.int64, device=DEV), n_shards=1,
)
o_r53b = triton_k2_resident_attn_v80(
    q_r52 / 8.0, st_r52, qp_r52, ph_r53, fr_r53,
    head_b_open=torch.tensor([2**31], dtype=torch.int64, device=DEV), n_shards=1,
)
assert torch.equal(o_r53a, o_r53b)

# R2 P1-8: All 3 Astra self-test mutations killed!
def _mk_mut_k1(orig):
    def _w(*a, **kw):
        p, f = orig(*a, **kw)
        return p, dataclasses.replace(f, open_pages=torch.zeros_like(f.open_pages))
    return _w
def _mk_mut_sm(orig):
    return lambda *a, **kw: dataclasses.replace(orig(*a, **kw), tokens=torch.zeros_like(orig(*a, **kw).tokens))
def _mk_mut_sv(orig):
    def _w(*a, **kw):
        r = orig(*a, **kw)
        return dataclasses.replace(r, out_tokens=torch.zeros_like(r.out_tokens))
    return _w
for _attr, _fn in (
    ("triton_select_frontier_v80", _mk_mut_k1),
    ("triton_sample_next_token_v80", _mk_mut_sm),
    ("triton_spec_verify_sample_v80", _mk_mut_sv),
):
    _orig = getattr(_st_m, _attr)
    setattr(_st_m, _attr, _fn(_orig))
    try:
        try:
            _st_m.run_kernel_self_test_v80(DEV_S)
            raise AssertionError(f"Self-test mutation {_attr} survived!")
        except RuntimeError:
            pass
    finally:
        setattr(_st_m, _attr, _orig)

print("PHASE2A_INTERPRET_E2E_OK")
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env["TRITON_INTERPRET"] = "0" if use_cuda else "1"
    cmd = [sys.executable, "-B", "-Werror"]
    if use_cuda:
        cmd.extend(["-W", "ignore:AnnAssign:DeprecationWarning"])
    cmd.extend(["-c", script])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PHASE2A_INTERPRET_E2E_OK" in proc.stdout


def test_r2_audit_closures_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent regression coverage for Astra R2 P0-1..P0-2, P1-1..P1-3, P1-10, P2-1..P2-5."""
    from types import SimpleNamespace

    from torch.utils._python_dispatch import TorchDispatchMode

    from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
    from chord_v80.dense_bridge_decode import triton_rope_append_ops as rp_ops
    from chord_v80.dense_bridge_decode.triton_tree_ops import (
        triton_append_kv_step1_v80,
        triton_compute_leaf_range_v80,
        triton_merge_parent_range_v80,
    )

    st2 = IncrementalLayerTreeStateV80(
        batch_size=2, num_kv_heads=1, head_dim=64, max_seq_len=36, sink_len=4, page_size=16,
        min_cross_level=1, device=torch.device("cpu"), kv_dtype=torch.float32,
        acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    q2 = torch.zeros((2, 1, 1, 64), dtype=torch.float32)

    # P0-1: Unsafe cos/sin layouts never dispatch and never raise IndexError
    launches: list[int] = []
    class _SpyK:
        def __getitem__(self, g: Any) -> Any:
            return lambda *a, **kw: launches.append(1)
    monkeypatch.setattr(rp_ops, "can_use_triton_rope_append_v80", lambda *a, **kw: True)
    monkeypatch.setattr(
        rp_ops, "_load_triton_rope_append_module_v80",
        lambda: SimpleNamespace(_triton_fused_rope_append_kv_kernel=_SpyK(), _triton_rollback_kv_tree_kernel=_SpyK()),
    )
    for bad_sh in ((2, 2, 1, 64), (2, 0, 1, 64), (1, 64, 1, 1, 0), (64,)):
        cs = torch.zeros(bad_sh)
        assert triton_fused_rope_append_kv_v80(q2, q2, q2, cs, cs, st2) is None
    assert len(launches) == 0
    with pytest.raises(ValueError, match="Device mismatch"):
        triton_fused_rope_append_kv_v80(
            q2, q2, q2, torch.zeros((2, 1, 1, 64), device="meta"), torch.zeros((2, 1, 1, 64), device="meta"), st2
        )

    # P2-1: Rollback rejects missing sync_host_lens during capture BEFORE launching kernel!
    monkeypatch.setattr(st2, "device", torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="sync_host_lens"):
        triton_rollback_kv_tree_v80(st2, torch.tensor([0, 0], dtype=torch.int64), sync_host_lens=None)
    assert len(launches) == 0
    monkeypatch.setattr(st2, "device", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # P0-2: Unchecked leaf and parent ranges rejected before dispatch
    for p0, p1 in ((-1, 0), (2, 3), (1, 0)):
        with pytest.raises(ValueError, match="Leaf range"):
            triton_compute_leaf_range_v80(st2, slice(None), p0, p1)
    for lvl_i, pa0, pa1, nvl in ((0, 0, 1, 2), (1, 1, 2, 2), (1, -1, 0, 2), (1, 0, 1, 3), (1, 0, 1, 1)):
        with pytest.raises(ValueError):
            triton_merge_parent_range_v80(st2, slice(None), lvl_i, pa0, pa1, nvl)

    # P2-4: Step-1 valid_mask shape & boolean conversion (256 -> True -> 1)
    with pytest.raises(ValueError, match="valid_mask shape"):
        triton_append_kv_step1_v80(st2, q2, q2, valid_mask=torch.ones((1, 2), dtype=torch.int32))
    assert triton_append_kv_step1_v80(st2, q2, q2, valid_mask=torch.tensor([256, 0], dtype=torch.int64)) is False

    # P1-1 & P2-3: Log-space global optimality witnesses + 0-sync validate_values=False
    for s_l, p_v, tot_b, lo, hi, exp in (
        ([1.0, 2.0, 3.0], 1.0e-12, 10, 0, 4, [2, 4, 4]),
        ([1.0, 2.0, 3.0], 1.0e-6, 10, 1, 4, [2, 4, 4]),
        ([1.0e-310, 0.0], 2.0, 4, 1, 4, [3, 1]),
    ):
        got = compute_optimal_head_budgets_v80(
            torch.tensor(s_l, dtype=torch.float64), tot_b, exponent_p=p_v, min_open=lo, max_open=hi
        ).tolist()
        assert got == exp

    class _SyncSpy(TorchDispatchMode):
        def __init__(self) -> None:
            self.n = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if "local_scalar_dense" in str(func):
                self.n += 1
            return func(*args, **(kwargs or {}))

    with _SyncSpy() as spy:
        _ = compute_optimal_head_budgets_v80(
            torch.tensor([1.0, 8.0, 64.0]), 16, min_open=1, max_open=12, validate_values=False
        )
    assert spy.n == 0

    # P1-2: FP64 residual telemetry never underbounds FP64 widths (incl. 1.8187190885323647 & 1e-46)
    for w_v, min_r in ((1.8187190885323647, 0.3268355727472938), (1.0e-46, 1.25e-93), (5.0e-324, 1.0e-324)):
        tel_r = FrontierTelemetryV80.create(1, 1, "cpu")
        fr_r = AdaptiveFrontierV80(
            q_start=0, q_end=1, closed_nodes=torch.zeros((1, 1, 1, 1), dtype=torch.int64),
            closed_valid=torch.ones((1, 1, 1, 1), dtype=torch.bool),
            closed_lo=torch.zeros((1, 1, 1, 1), dtype=torch.float64),
            closed_width=torch.tensor([[[[w_v]]]], dtype=torch.float64),
            closed_bar_x=torch.zeros((1, 1, 1, 1), dtype=torch.float64),
            open_pages=torch.zeros((1, 1, 1, 0), dtype=torch.int64),
            open_valid=torch.zeros((1, 1, 1, 0), dtype=torch.bool),
            alarm_mask=torch.zeros((1, 1, 1), dtype=torch.bool),
            alarm_closed=torch.zeros((1, 1, 1, 1), dtype=torch.bool),
            z_low_log=torch.zeros((1, 1, 1), dtype=torch.float32),
            max_init_u=torch.zeros((1, 1, 1), dtype=torch.float32),
        )
        tel_r.record_frontier(0, fr_r)
        assert float(tel_r.max_certified_residual_mass[0, 0].item()) >= min_r

    # P1-3: Sound forward KL [1e308, 1e-30] & tiny-TV [1, 1e-20]
    sp1 = evaluate_stochastic_parity_v80(
        torch.tensor([[1.0e308, 1.0e-30]], dtype=torch.float64), torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    )
    assert abs(sp1["max_forward_kl"] - 388.4437335354338) < 1.0e-9
    sp2 = evaluate_stochastic_parity_v80(
        torch.tensor([[1.0, 1.0e-20]], dtype=torch.float64),
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        pass_k=(8,),
    )
    assert sp2["max_tv"] >= 1.0e-20 and sp2["pass_k_tv_bounds"][8] >= 7.999999e-20

    # P1-10 & P2-2: Calibrated effective-cap check & strict int validation
    with pytest.raises(ValueError, match="head_budgets entries"):
        BridgeDecodeConfigV80(
            budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=torch.tensor([65], dtype=torch.int32)
        ).validate()
    for bad_i in (1.5, -0.5, True):
        with pytest.raises(ValueError, match="must be an int"):
            bad_any: Any = bad_i
            validate_budget_policy_v80(
                BUDGET_POLICY_OPTIMAL_V80, torch.tensor([1], dtype=torch.int32), max_open_cap=bad_any
            )
        with pytest.raises(ValueError, match="must be an int"):
            BridgeDecodeConfigV80(head_b_open_cap=bad_i).validate()  # type: ignore[arg-type]

    # P2-5: Empty vocab consistency across Triton & PyTorch fallback
    _, z_mt = triton_mtp_sliced_logits_all_v80(
        torch.randn(1, 64), torch.randn(64, 8), torch.randn(2, 8, 64), torch.empty(0, 64), torch.tensor([0, 1]),
        use_triton=False,
    )
    assert z_mt.shape == (1, 2, 2) and bool(torch.isneginf(z_mt).all().item())


def test_phase2a_r4_closure_regressions_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent regressions for all R3 findings (P0-1, P1-1..P1-9, P2-1..P2-2) + in-process coverage."""
    import math
    import subprocess
    import sys
    import unittest.mock as _mock
    import warnings as _warnings
    from types import SimpleNamespace

    from torch import Tensor
    from torch.utils._python_dispatch import TorchDispatchMode as _DispatchMode

    import chord_v80.dense_bridge_decode.triton_resident_attn_ops as k2_ops
    from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80
    from chord_v80.dense_bridge_decode.triton_decode_kernels import _bridge_decode_pytorch_fallback_v80
    from chord_v80.dense_bridge_decode.triton_kernel_selftest_v80 import _check_bi_mtp_sampling
    from chord_v80.dense_bridge_decode.triton_resident_attn_ops import triton_k2_resident_attn_v80

    # P0-1: Zero-width BI Linear (2D, 3D, with and without bias)
    y0 = triton_bi_linear_v80(torch.empty(2, 0), torch.empty(3, 0))
    assert y0.shape == (2, 3) and torch.equal(y0, torch.zeros(2, 3))
    b0 = torch.tensor([1.5, -2.0, 3.25])
    y0b = triton_bi_linear_v80(torch.empty(2, 4, 0), torch.empty(3, 0), b0)
    assert y0b.shape == (2, 4, 3) and torch.equal(y0b, b0.view(1, 1, 3).expand(2, 4, 3))

    # P1-1: Adjacent-FP64 exact head budget allocation (p=1e-12 near 1.0 & p=2 near 1e300)
    al1 = compute_optimal_head_budgets_v80(
        torch.tensor([1.0, math.nextafter(1.0, math.inf)], dtype=torch.float64),
        total_budget=3, exponent_p=1.0e-12, min_open=1, max_open=4,
    )
    assert al1.tolist() == [1, 2]
    al2 = compute_optimal_head_budgets_v80(
        torch.tensor([1.0e300, math.nextafter(1.0e300, math.inf)], dtype=torch.float64),
        total_budget=3, exponent_p=2.0, min_open=1, max_open=4,
    )
    assert al2.tolist() == [1, 2]

    # P1-2: Cancellation-free TV, forward KL, and pass@8 on near-identical & tiny-tail laws
    sp_adj = evaluate_stochastic_parity_v80(
        torch.tensor([1.0, 7.0], dtype=torch.float64),
        torch.tensor([1.0, math.nextafter(7.0, math.inf)], dtype=torch.float64),
        pass_k=(8,),
    )
    assert sp_adj["max_tv"] >= 1.3877787807814455e-17
    assert sp_adj["pass_k_tv_bounds"][8] >= 1.1102230246251564e-16
    sp_tiny = evaluate_stochastic_parity_v80(
        torch.tensor([1.0, 1.0e-20], dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        pass_k=(8,),
    )
    assert sp_tiny["max_forward_kl"] >= 9.99e-21 and sp_tiny["max_tv"] >= 1.0e-20

    def _mk_st(
        k_t: Tensor, v_t: Tensor, *, sink_len: int = 4, min_cross_level: int = 0, allow_ovf: bool = False
    ) -> IncrementalLayerTreeStateV80:
        b, hkv, t, d = k_t.shape
        st = IncrementalLayerTreeStateV80(
            batch_size=b, num_kv_heads=hkv, head_dim=d, max_seq_len=max(t, 36),
            sink_len=sink_len, page_size=16, min_cross_level=min_cross_level,
            device=k_t.device, kv_dtype=k_t.dtype, acc_dtype=torch.float32, cross_dtype=torch.float32,
        )
        if allow_ovf:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore", RuntimeWarning)
                st.append_tokens(k_t, v_t)
        else:
            st.append_tokens(k_t, v_t)
        return st

    def _mk_fr(
        op: Tensor, ov: Tensor, cn: Tensor, cv: Tensor, clo: Tensor, cw: Tensor, cbx: Tensor
    ) -> AdaptiveFrontierV80:
        b, h, q, _ = op.shape
        z3 = torch.zeros((b, h, q), dtype=torch.float32)
        return AdaptiveFrontierV80(
            q_start=0, q_end=q, open_pages=op, open_valid=ov, closed_nodes=cn, closed_valid=cv,
            closed_lo=clo, closed_width=cw, closed_bar_x=cbx,
            alarm_mask=torch.zeros((b, h, q), dtype=torch.bool),
            alarm_closed=torch.zeros((b, h, q), dtype=torch.bool),
            z_low_log=z3, max_init_u=z3,
        )

    # In-process Phase-3 & K2 dispatcher CSOK + head_b_open coverage (P1-3, P1-4, P1-5, P1-6, P1-8, P1-9, P2-1, P2-2)
    qp, ph = torch.tensor([[27]], dtype=torch.int64), torch.tensor([[1]], dtype=torch.int64)
    efr = _mk_fr(
        torch.zeros(1, 1, 1, 0, dtype=torch.int64), torch.zeros(1, 1, 1, 0, dtype=torch.bool),
        torch.zeros(1, 1, 1, 0, dtype=torch.int64), torch.zeros(1, 1, 1, 0, dtype=torch.bool),
        torch.zeros(1, 1, 1, 0, dtype=torch.float32), torch.zeros(1, 1, 1, 0, dtype=torch.float32),
        torch.zeros(1, 1, 1, 0, dtype=torch.float32),
    )
    fr_c = _mk_fr(
        torch.zeros(1, 1, 1, 0, dtype=torch.int64), torch.zeros(1, 1, 1, 0, dtype=torch.bool),
        torch.tensor([[[[0]]]], dtype=torch.int64), torch.tensor([[[[True]]]], dtype=torch.bool),
        torch.tensor([[[[0.0]]]], dtype=torch.float32), torch.tensor([[[[2.0]]]], dtype=torch.float32),
        torch.tensor([[[[1.0]]]], dtype=torch.float32),
    )
    # In-process head_b_open validation in triton_k2_resident_attn_v80
    class _RecK:
        def __init__(self) -> None:
            self.hb: list[Tensor] = []

        def __getitem__(self, _grid: Any) -> Any:
            def _call(*args: Any, **_kw: Any) -> None:
                if len(args) > 6 and isinstance(args[6], Tensor) and args[6].dtype == torch.int32:
                    self.hb.append(args[6].clone())

            return _call

    rec_k = _RecK()
    with monkeypatch.context() as mp:
        mp.setattr(k2_ops, "can_use_triton_k2_v80", lambda *a, **k: True)
        mp.setattr(
            k2_ops, "_load_triton_k2_module_v80",
            lambda: SimpleNamespace(
                _triton_k2_exact_partial_kernel=rec_k,
                _triton_k2_closed_partial_kernel=rec_k,
                _triton_k2_merge_partials_kernel=rec_k,
            ),
        )
        st_s = _mk_st(torch.zeros(1, 1, 28, 64), torch.ones(1, 1, 28, 64), min_cross_level=0)
        q_s = torch.zeros(1, 1, 1, 64, dtype=torch.float32)
        triton_k2_resident_attn_v80(
            q_s, st_s, qp, ph, fr_c, head_b_open=torch.tensor([0], dtype=torch.int32),
            calib_offset=torch.zeros(1, 1, 1, 1, dtype=torch.float32), n_shards=1,
        )
        assert rec_k.hb and rec_k.hb[-1].tolist() == [0]
        with pytest.raises(ValueError, match="head_b_open shape"):
            triton_k2_resident_attn_v80(
                torch.zeros(1, 1, 1, 64), st_s, qp, ph, fr_c, head_b_open=torch.tensor([1, 2], dtype=torch.int32),
            )

    # In-process Phase-3: equal ±inf peaks, w=200, 0-sync
    qp3, ph0 = torch.tensor([[3]], dtype=torch.int64), torch.tensor([[0]], dtype=torch.int64)
    for sgn in (1.0, -1.0):
        k_i = torch.zeros(1, 1, 4, 64, dtype=torch.float32)
        k_i[0, 0, :, 0] = sgn * 2.0e38
        k_i[0, 0, :, 16] = sgn * 2.0e38
        v_i = torch.tensor([2.0, 4.0, 6.0, 8.0]).view(1, 1, 4, 1).expand(1, 1, 4, 64).clone()
        st_i = _mk_st(k_i, v_i, allow_ovf=True)
        q_i = torch.zeros(1, 1, 1, 64, dtype=torch.float32)
        q_i[0, 0, 0, 0] = 8.0
        q_i[0, 0, 0, 16] = 8.0
        rp3_i = _bridge_decode_pytorch_fallback_v80(
            q_i, st_i, qp3, ph0, efr.closed_nodes, efr.closed_valid, efr.closed_lo,
            efr.closed_width, efr.closed_bar_x, efr.open_pages, efr.open_valid, local_window=8,
        )
        assert torch.allclose(rp3_i["o_out"], torch.full_like(rp3_i["o_out"], 5.0))
        assert float(rp3_i["lse_out"][0, 0, 0]) == sgn * float("inf")

    k_w = torch.zeros(1, 1, 28, 64, dtype=torch.float32)
    v_w = torch.ones(1, 1, 28, 64, dtype=torch.float32)
    for i in range(16):
        k_w[0, 0, 4 + i, 0] = 2.0e-36 if (i % 2 == 0) else 0.0
        v_w[0, 0, 4 + i, 0] = 3.0 if (i % 2 == 0) else 1.0
    st_w = _mk_st(k_w, v_w, min_cross_level=0)
    q_w = torch.zeros(1, 1, 1, 64, dtype=torch.float32)
    q_w[0, 0, 0, 0] = 8.0
    fr_w = _mk_fr(
        torch.zeros(1, 1, 1, 0, dtype=torch.int64), torch.zeros(1, 1, 1, 0, dtype=torch.bool),
        torch.tensor([[[[0]]]], dtype=torch.int64), torch.tensor([[[[True]]]], dtype=torch.bool),
        torch.tensor([[[[0.0]]]], dtype=torch.float32), torch.tensor([[[[200.0]]]], dtype=torch.float32),
        torch.tensor([[[[1.0e-36]]]], dtype=torch.float32),
    )
    rp3_w = _bridge_decode_pytorch_fallback_v80(
        q_w, st_w, qp, ph, fr_w.closed_nodes, fr_w.closed_valid, fr_w.closed_lo,
        fr_w.closed_width, fr_w.closed_bar_x, fr_w.open_pages, fr_w.open_valid, local_window=8,
    )
    # Lean #63/#64 zero-slack m_cert (w=200 > 1 -> narrow_boost=0.0): exact 12 exact(v=1) + 16 closed(vmean=2) = 44/28
    assert abs(float(rp3_w["o_out"][0, 0, 0, 0]) - (44.0 / 28.0)) < 1.0e-4

    # P1-6 in-process: full zero-output MTP substitution killed by independent raw-PyTorch oracle
    def _zero_mtp(
        h_base: Tensor, basis: Tensor, proj: Tensor, lm_w: Tensor, sup_idx: Tensor, **kw: Any
    ) -> tuple[Tensor, Tensor]:
        return torch.zeros(h_base.size(0), proj.size(0), h_base.size(1), dtype=h_base.dtype), torch.zeros(
            h_base.size(0), proj.size(0), sup_idx.size(-1), dtype=torch.float32
        )

    with _mock.patch(
        "chord_v80.dense_bridge_decode.triton_kernel_selftest_v80.triton_mtp_sliced_logits_all_v80",
        side_effect=_zero_mtp,
    ):
        with pytest.raises(RuntimeError, match="MTP"):
            _check_bi_mtp_sampling(torch.device("cpu"))

    # P1-8, P2-1, P2-2 in-process
    _, lf_m = triton_mtp_sliced_logits_all_v80(
        torch.ones(1, 16), torch.zeros(16, 16), torch.zeros(1, 16, 16), torch.ones(8, 16),
        torch.tensor([0, 1]), support_valid=torch.tensor([256, 0]), use_triton=False,
    )
    assert float(lf_m[0, 0, 0]) == 16.0 and float(lf_m[0, 0, 1]) == -float("inf")

    st_r = _mk_st(torch.zeros(1, 1, 4, 64), torch.zeros(1, 1, 4, 64))
    for c_shp, s_shp in (((1, 64), (1, 1, 64)), ((2, 1, 64), (2, 1, 1, 64)), ((1, 64), (1, 1, 1, 64))):
        assert triton_fused_rope_append_kv_v80(
            torch.zeros(1, 1, 1, 64), torch.zeros(1, 1, 1, 64), torch.zeros(1, 1, 1, 64),
            torch.ones(c_shp), torch.zeros(s_shp), st_r,
        ) is None

    class _CountSync(_DispatchMode):
        def __init__(self) -> None:
            self.n = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if "_local_scalar_dense" in str(func):
                self.n += 1
            return func(*args, **(kwargs or {}))

    cs = _CountSync()
    with cs:
        _bridge_decode_pytorch_fallback_v80(
            torch.zeros(1, 1, 1, 64), st_w, qp, ph, fr_c.closed_nodes, fr_c.closed_valid, fr_c.closed_lo,
            fr_c.closed_width, fr_c.closed_bar_x, fr_c.open_pages, fr_c.open_valid,
            local_window=8, allow_exact_fallback_sync=False,
        )
    assert cs.n == 0

    # GPU-First real-kernel E2E check: native CUDA when available (0 CPU interpreter overhead!), else TRITON_INTERPRET!
    use_cuda_r4 = torch.cuda.is_available()
    sub_code = (
        "import math, torch\n"
        f"dev = torch.device('{'cuda' if use_cuda_r4 else 'cpu'}')\n"
        "from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80\n"
        "from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80\n"
        "from chord_v80.dense_bridge_decode.triton_mtp_ops import triton_mtp_sliced_logits_all_v80\n"
        "from chord_v80.dense_bridge_decode.triton_resident_attn_ops import triton_k2_resident_attn_v80\n"
        "def mk_st(k, v, mcl=0):\n"
        "    st = IncrementalLayerTreeStateV80(batch_size=k.size(0), num_kv_heads=k.size(1), head_dim=k.size(3), "
        "max_seq_len=36, sink_len=4, page_size=16, min_cross_level=mcl, device=k.device, kv_dtype=k.dtype, "
        "acc_dtype=torch.float32, cross_dtype=torch.float32)\n"
        "    st.append_tokens(k, v)\n"
        "    return st\n"
        "def mk_fr(op, ov, cn, cv, clo, cw, cbx):\n"
        "    b, h, q, _ = op.shape; z3 = torch.zeros(b, h, q, device=dev)\n"
        "    return AdaptiveFrontierV80(q_start=0, q_end=q, open_pages=op, open_valid=ov, closed_nodes=cn, "
        "closed_valid=cv, closed_lo=clo, closed_width=cw, closed_bar_x=cbx, "
        "alarm_mask=torch.zeros(b, h, q, device=dev, dtype=torch.bool), "
        "alarm_closed=torch.zeros(b, h, q, device=dev, dtype=torch.bool), z_low_log=z3, max_init_u=z3)\n"
        "qp, ph = torch.tensor([[27]], device=dev), torch.tensor([[1]], device=dev)\n"
        "vh = torch.ones(1, 1, 28, 64, device=dev); vh[0, 0, 4:20, :] = 3.0\n"
        "sth = mk_st(torch.zeros(1, 1, 28, 64, device=dev), vh)\n"
        "fr1 = mk_fr(torch.tensor([[[[0,0]]]], device=dev), torch.tensor([[[[True,False]]]], device=dev), "
        "torch.zeros(1,1,1,0,device=dev,dtype=torch.int64), torch.zeros(1,1,1,0,device=dev,dtype=torch.bool), "
        "torch.zeros(1,1,1,0,device=dev), torch.zeros(1,1,1,0,device=dev), torch.zeros(1,1,1,0,device=dev))\n"
        "fr2 = mk_fr(torch.tensor([[[[0,0]]]], device=dev), torch.tensor([[[[False,True]]]], device=dev), "
        "torch.zeros(1,1,1,0,device=dev,dtype=torch.int64), torch.zeros(1,1,1,0,device=dev,dtype=torch.bool), "
        "torch.zeros(1,1,1,0,device=dev), torch.zeros(1,1,1,0,device=dev), torch.zeros(1,1,1,0,device=dev))\n"
        "o1 = triton_k2_resident_attn_v80(torch.zeros(1,1,1,64,device=dev), sth, qp, ph, fr1, n_shards=1)\n"
        "o2 = triton_k2_resident_attn_v80(torch.zeros(1,1,1,64,device=dev), sth, qp, ph, fr2, n_shards=1)\n"
        "assert torch.equal(o1, o2)\n"
        "frh = mk_fr(torch.zeros(1,2,1,2,device=dev,dtype=torch.int64), "
        "torch.ones(1,2,1,2,device=dev,dtype=torch.bool), "
        "torch.zeros(1,2,1,0,device=dev,dtype=torch.int64), torch.zeros(1,2,1,0,device=dev,dtype=torch.bool), "
        "torch.zeros(1,2,1,0,device=dev), torch.zeros(1,2,1,0,device=dev), torch.zeros(1,2,1,0,device=dev))\n"
        "oh = triton_k2_resident_attn_v80(torch.zeros(1,2,1,64,device=dev), sth, qp, ph, frh, "
        "head_b_open=torch.tensor([0,1], device=dev, dtype=torch.int32), n_shards=1)\n"
        "assert abs(float(oh[0,0,0,0]) - 1.0) < 1e-6 and abs(float(oh[0,1,0,0]) - 2.1428573) < 1e-5\n"
        "_, lt = triton_mtp_sliced_logits_all_v80(torch.ones(1,16,device=dev), torch.zeros(16,16,device=dev), "
        "torch.zeros(1,16,16,device=dev), torch.ones(8,16,device=dev), torch.tensor([0,1], device=dev), "
        "support_valid=torch.tensor([256,0], device=dev), use_triton=True)\n"
        "assert float(lt[0,0,0]) == 16.0 and float(lt[0,0,1]) == -float('inf')\n"
        # R7 Regressions (P0-R6-01 FP16 causal/GQA, P0-R6-02 NaN/inf K2b/merge/K2c, b_open=64 BLOCK_C=128 K1!)
        "from chord_v80.dense_bridge_decode.config import BridgeDecodeConfigV80\n"
        "from chord_v80.dense_bridge_decode.frontier_ops import run_incremental_bridge_attn_v80, "
        "_build_cover_for_state_v80\n"
        "from chord_v80.dense_bridge_decode.triton_frontier_ops import triton_select_frontier_v80\n"
        "from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_ologt_v80\n"
        "k16 = torch.zeros(1,1,24,64,device=dev,dtype=torch.float16)\n"
        "k16[0,0,:8,0]=1.0; k16[0,0,8:16,0]=-1.0; k16[0,0,:8,1]=8.0; k16[0,0,8:16,1]=-8.0\n"
        "v16 = torch.zeros(1,1,24,64,device=dev,dtype=torch.float16)\n"
        "v16[0,0,:8,0]=1.0; v16[0,0,8:16,0]=-1.0\n"
        "st16 = IncrementalLayerTreeStateV80(batch_size=1,num_kv_heads=1,head_dim=64,max_seq_len=32,sink_len=0,"
        "page_size=16,min_cross_level=1,device=dev,kv_dtype=torch.float16,acc_dtype=torch.float32,"
        "cross_dtype=torch.float32); st16.append_tokens(k16, v16)\n"
        "q16a = torch.zeros(1,1,24,64,device=dev,dtype=torch.float16); q16a[0,0,19,0]=0.004\n"
        "q16b = q16a.clone(); q16b[0,0,20,1]=64.0\n"
        "cfg16 = BridgeDecodeConfigV80(max_seq_len=32,sink_len=0,local_window=4,page_size=16,min_cross_level=1,"
        "middle_b_open=0,anchor_b_open=0,use_cuda_graph=False,use_resident_k2=True)\n"
        "assert torch.equal(run_incremental_bridge_attn_v80(q16a,st16,[0],[24],layer_idx=0,n_layers=1,config=cfg16)"
        "[:,:,:20,:], run_incremental_bridge_attn_v80(q16b,st16,[0],[24],layer_idx=0,n_layers=1,config=cfg16)"
        "[:,:,:20,:])\n"
        "qg0 = torch.zeros(1,2,1,64,device=dev,dtype=torch.float16); qg0[0,0,0,0]=0.004\n"
        "qg1 = qg0.clone(); qg1[0,1,0,1]=64.0\n"
        "assert torch.equal(run_incremental_bridge_attn_v80(qg0,st16,[23],[24],layer_idx=0,n_layers=1,config=cfg16)"
        "[:,0], run_incremental_bridge_attn_v80(qg1,st16,[23],[24],layer_idx=0,n_layers=1,config=cfg16)[:,0])\n"
        "for bv in (float('nan'), float('inf'), -float('inf')):\n"
        "    vn = torch.full((1,1,24,64),2.0,device=dev); vn[0,0,15,:]=bv\n"
        "    stn = IncrementalLayerTreeStateV80(batch_size=1,num_kv_heads=1,head_dim=64,max_seq_len=32,sink_len=0,"
        "page_size=16,min_cross_level=1,device=dev,kv_dtype=torch.float32,acc_dtype=torch.float32,"
        "cross_dtype=torch.float32); stn.append_tokens(torch.zeros(1,1,24,64,device=dev), vn)\n"
        "    qpn = torch.arange(0,16,device=dev,dtype=torch.int64).unsqueeze(0); qpn[0,0]=-1\n"
        "    phn = torch.zeros(1,16,device=dev,dtype=torch.int64); phn[0,15]=1\n"
        "    frn = mk_fr(torch.zeros(1,1,16,0,device=dev,dtype=torch.int64),"
        "torch.zeros(1,1,16,0,device=dev,dtype=torch.bool),torch.zeros(1,1,16,1,device=dev,dtype=torch.int64),"
        "torch.ones(1,1,16,1,device=dev,dtype=torch.bool),torch.zeros(1,1,16,1,device=dev),"
        "torch.zeros(1,1,16,1,device=dev),torch.zeros(1,1,16,1,device=dev))\n"
        "    on = triton_k2_resident_attn_v80(torch.zeros(1,1,16,64,device=dev),stn,qpn,phn,frn,n_shards=1)\n"
        "    assert torch.all(on[0,0,0]==0.0) and torch.allclose(on[0,0,14], torch.full((64,),2.0,device=dev))\n"
        "    kz = torch.zeros(1,1,20,64,device=dev); kz[0,0,:16,0]=-200.0\n"
        "    vz = torch.full((1,1,20,64),2.0,device=dev); vz[0,0,0,:]=bv\n"
        "    stz = IncrementalLayerTreeStateV80(batch_size=1,num_kv_heads=1,head_dim=64,max_seq_len=32,sink_len=0,"
        "page_size=16,min_cross_level=1,device=dev,kv_dtype=torch.float32,acc_dtype=torch.float32,"
        "cross_dtype=torch.float32); stz.append_tokens(kz, vz)\n"
        "    qz = torch.zeros(1,1,1,64,device=dev); qz[0,0,0,0]=1.0\n"
        "    frz = mk_fr(torch.zeros(1,1,1,1,device=dev,dtype=torch.int64),"
        "torch.ones(1,1,1,1,device=dev,dtype=torch.bool),torch.zeros(1,1,1,0,device=dev,dtype=torch.int64),"
        "torch.zeros(1,1,1,0,device=dev,dtype=torch.bool),torch.zeros(1,1,1,0,device=dev),"
        "torch.zeros(1,1,1,0,device=dev),torch.zeros(1,1,1,0,device=dev))\n"
        "    oz = triton_k2_resident_attn_v80(qz,stz,torch.tensor([[19]],device=dev),"
        "torch.tensor([[1]],device=dev),frz,n_shards=1)\n"
        "    assert torch.allclose(oz[0,0,0], torch.full((64,),2.0,device=dev))\n"
        "g64 = torch.Generator().manual_seed(77)\n"
        "st64 = IncrementalLayerTreeStateV80(batch_size=1,num_kv_heads=1,head_dim=64,max_seq_len=1200,sink_len=4,"
        "page_size=16,min_cross_level=4,device=dev,kv_dtype=torch.float32,acc_dtype=torch.float32,"
        "cross_dtype=torch.float32)\n"
        "st64.append_tokens(torch.randn(1,1,1100,64,generator=g64).to(dev),"
        "torch.randn(1,1,1100,64,generator=g64).to(dev))\n"
        "q64 = torch.randn(1,2,1,64,generator=g64).to(dev)\n"
        "r64 = triton_select_frontier_v80(q64,st64,torch.tensor([[1099]],device=dev),q_start=1099,q_end=1100,"
        "local_window=64,b_open=64,compute_alarm=True)\n"
        "assert r64 is not None\n"
        "c64 = _build_cover_for_state_v80(st64,q_start=1099,q_end=1100,local_window=64,"
        "n_leaves_valid=st64.host_row_leaves[0],device=dev)\n"
        "f64 = select_decode_frontier_ologt_v80(q64,st64,c64,cur_tlen=1100,b_open=64)\n"
        "assert torch.equal(r64[1].open_pages[r64[1].open_valid], f64.open_pages[f64.open_valid])\n"
        "assert torch.equal(r64[1].closed_nodes[r64[1].closed_valid], f64.closed_nodes[f64.closed_valid])\n"
    )
    env = dict(os.environ, TRITON_INTERPRET="0" if use_cuda_r4 else "1", TRITON_DEFAULT_FP_FUSION="1")
    w_flag = ["-Werror", "-W", "ignore:AnnAssign:DeprecationWarning"] if use_cuda_r4 else ["-Werror"]
    proc = subprocess.run([sys.executable, "-B", *w_flag, "-c", sub_code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"R5 E2E failed:\n{proc.stderr}"


def test_frontier_ops_and_k2_ops_branch_coverage_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast CPU-only mocked branch coverage for frontier_ops.py (hetero B>1 K1+K2) & triton_resident_attn_ops.py."""
    import chord_v80.dense_bridge_decode.frontier_ops as f_ops
    from chord_v80.dense_bridge.adaptive_frontier import AdaptiveFrontierV80

    dev = torch.device("cpu")
    cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        middle_b_open=2, anchor_b_open=2, use_cuda_graph=False, use_resident_k2=True,
        kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st = IncrementalLayerTreeStateV80(
        batch_size=2, num_kv_heads=1, head_dim=64, max_seq_len=96, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    # 1. max_n == 0 early returns (step1 & hetero prefill)
    q0 = torch.zeros(2, 2, 1, 64)
    assert torch.equal(
        f_ops.run_incremental_bridge_attn_v80(q0, st, [0, 0], [0, 0], layer_idx=0, n_layers=1, config=cfg), q0
    )
    q02 = torch.zeros(2, 2, 2, 64)
    assert torch.equal(
        f_ops._run_heterogeneous_prefill_v80(q02, st, [0, 0], [0, 0], None, layer_idx=0, n_layers=1, config=cfg), q02
    )

    # 2. Hetero local-only SDPA fast-path (p_hi == 0, row 0 has padded q_pos=-1!)
    vm_loc = torch.tensor([[False, True, True, True], [True, True, True, True]], dtype=torch.bool)
    ol_l, nl_l = st.append_tokens(torch.randn(2, 1, 4, 64), torch.randn(2, 1, 4, 64), valid_mask=vm_loc)
    o_loc = f_ops.run_incremental_bridge_attn_v80(
        torch.randn(2, 2, 4, 64), st, ol_l, nl_l, layer_idx=0, n_layers=1, config=cfg, valid_mask=vm_loc,
    )
    assert o_loc.shape == (2, 2, 4, 64) and float(o_loc[0, :, 0].abs().max().item()) == 0.0

    # 3. Hetero B>1 vectorized K1+K2 Fast-path 2 (success, tri=None fallback, o_k2=None fallback, & n_val<=0 skip!)
    vm_hi = torch.ones(2, 48, dtype=torch.bool)
    vm_hi[0, :8] = False
    ol_h, nl_h = st.append_tokens(torch.randn(2, 1, 48, 64), torch.randn(2, 1, 48, 64), valid_mask=vm_hi)
    q_hi = torch.randn(2, 2, 48, 64)

    def _mk_mock_fr(q_sc: torch.Tensor) -> tuple[torch.Tensor, AdaptiveFrontierV80]:
        b, h, ql, _ = q_sc.shape
        z_i = torch.zeros(b, h, ql, 1, dtype=torch.int64)
        z_b = torch.zeros(b, h, ql, 1, dtype=torch.bool)
        z_f = torch.zeros(b, h, ql, 1, dtype=torch.float32)
        z3 = torch.zeros(b, h, ql, dtype=torch.float32)
        fr = AdaptiveFrontierV80(
            q_start=0, q_end=ql, open_pages=z_i, open_valid=z_b, closed_nodes=z_i, closed_valid=z_b,
            closed_lo=z_f, closed_width=z_f, closed_bar_x=z_f,
            alarm_mask=torch.zeros(b, h, ql, dtype=torch.bool),
            alarm_closed=torch.zeros(b, h, ql, dtype=torch.bool), z_low_log=z3, max_init_u=z3,
        )
        return torch.ones(b, ql, dtype=torch.int64), fr

    with monkeypatch.context() as mp:
        mp.setattr(f_ops, "can_use_triton_k2_v80", lambda *_a, **_kw: True)
        mp.setattr(f_ops, "triton_select_frontier_v80", lambda q_sc, *_a, **_kw: _mk_mock_fr(q_sc))
        mp.setattr(f_ops, "triton_k2_resident_attn_v80", lambda q_sc, *_a, **_kw: torch.ones_like(q_sc))
        o_vec = f_ops._run_heterogeneous_prefill_v80(
            q_hi, st, ol_h, nl_h, vm_hi, layer_idx=0, n_layers=1, config=cfg,
        )
        assert float(o_vec[0, :, 0].abs().max().item()) == 0.0 and float(o_vec[1, 0, 0, 0].item()) == 1.0
        # Also cover _run_prefill_chunk_v80 tri_pf != None and o_k2 != None!
        o_chk = f_ops._run_prefill_chunk_v80(
            q_hi[:, :, :4, :], st, st, q_start=48, q_end=52, cur_tlen=52,
            n_leaves_valid=st.host_row_leaves[1], layer_idx=0, n_layers=1, config=cfg,
        )
        assert float(o_chk[0, 0, 0, 0].item()) == 1.0
        # o_k2=None break fallback in hetero fast-path 2 + _run_prefill_chunk_v80 fallback
        mp.setattr(f_ops, "triton_k2_resident_attn_v80", lambda *_a, **_kw: None)
        o_fb1 = f_ops._run_heterogeneous_prefill_v80(
            q_hi, st, ol_h, nl_h, vm_hi, layer_idx=0, n_layers=1, config=cfg,
        )
        assert o_fb1.shape == q_hi.shape
        # tri=None break fallback + n_val <= 0 row skip (row 0 has ol==nl!)
        mp.setattr(f_ops, "triton_select_frontier_v80", lambda *_a, **_kw: None)
        vm_skip = torch.ones(2, 4, dtype=torch.bool)
        vm_skip[0] = False
        o_fb2 = f_ops._run_heterogeneous_prefill_v80(
            torch.randn(2, 2, 4, 64), st, [nl_h[0], nl_h[1] - 4], nl_h, vm_skip,
            layer_idx=0, n_layers=1, config=cfg,
        )
        assert float(o_fb2[0].abs().max().item()) == 0.0

    # 4. triton_resident_attn_ops.py: workspace cache branches + mocked K2 launch across BF16 dv=128 & NS defaults!
    _, fr_bf = _mk_mock_fr(torch.zeros(1, 2, 2, 128))
    st_bf = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=128, max_seq_len=64, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.bfloat16, acc_dtype=torch.float32, cross_dtype=torch.bfloat16,
    )
    st_bf.append_tokens(
        torch.randn(1, 1, 40, 128, dtype=torch.bfloat16), torch.randn(1, 1, 40, 128, dtype=torch.bfloat16)
    )

    class _NoopKernel:
        def __getitem__(self, _grid: Any) -> Any:
            return lambda *_a, **_kw: None

    fake_k2 = SimpleNamespace(
        _triton_k2_exact_partial_kernel=_NoopKernel(),
        _triton_k2_closed_partial_kernel=_NoopKernel(),
        _triton_k2_merge_partials_kernel=_NoopKernel(),
    )
    with monkeypatch.context() as mp:
        # Workspace cuda-capturing & stream_id & clear_k2_workspace_cache_v80 cuda branch
        ws_a = k2_ops._get_k2_workspace(dev, 1, 16, stream_id=7)
        ws_b = k2_ops._get_k2_workspace(dev, 1, 16, stream_id=7)
        assert ws_a is ws_b
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "synchronize", lambda _i=0: None)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        mp.setattr(k2_ops, "_allocate_k2_workspace", lambda _d, _n, _b: ws_a)
        assert k2_ops._get_k2_workspace(SimpleNamespace(type="cuda", index=0), 1, 16) is ws_a  # type: ignore[arg-type]
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=99))
        assert k2_ops._get_k2_workspace(SimpleNamespace(type="cuda", index=0), 1, 16) is ws_a  # type: ignore[arg-type]
        k2_ops.clear_k2_workspace_cache_v80(_clear_graphs=True)

        # triton_k2_resident_attn_v80: BF16 D=128 (block_dv=128), mod=None, and q_len=0 with/without return_lse!
        mp.setattr(k2_ops, "can_use_triton_k2_v80", lambda *_a, **_kw: True)
        mp.setattr(k2_ops, "_load_triton_k2_module_v80", lambda: None)
        assert k2_ops.triton_k2_resident_attn_v80(
            torch.zeros(1, 2, 2, 128, dtype=torch.bfloat16), st_bf,
            torch.tensor([[38, 39]]), torch.tensor([[1, 1]]), fr_bf,
        ) is None
        mp.setattr(k2_ops, "_load_triton_k2_module_v80", lambda: fake_k2)
        o_bf, l_bf = k2_ops.triton_k2_resident_attn_v80(
            torch.zeros(1, 2, 2, 128, dtype=torch.bfloat16), st_bf,
            torch.tensor([[38, 39]]), torch.tensor([[1, 1]]), fr_bf, return_lse=True,
        )
        assert o_bf.shape == (1, 2, 2, 128) and l_bf.shape == (1, 2, 2)
        o_e0, l_e0 = k2_ops.triton_k2_resident_attn_v80(
            torch.zeros(1, 2, 0, 128, dtype=torch.bfloat16), st_bf,
            torch.zeros(1, 0, dtype=torch.int64), torch.zeros(1, 0, dtype=torch.int64),
            AdaptiveFrontierV80(
                q_start=0, q_end=0,
                open_pages=torch.zeros(1, 2, 0, 0, dtype=torch.int64),
                open_valid=torch.zeros(1, 2, 0, 0, dtype=torch.bool),
                closed_nodes=torch.zeros(1, 2, 0, 0, dtype=torch.int64),
                closed_valid=torch.zeros(1, 2, 0, 0, dtype=torch.bool),
                closed_lo=torch.zeros(1, 2, 0, 0), closed_width=torch.zeros(1, 2, 0, 0),
                closed_bar_x=torch.zeros(1, 2, 0, 0),
                alarm_mask=torch.zeros(1, 2, 0, dtype=torch.bool),
                alarm_closed=torch.zeros(1, 2, 0, dtype=torch.bool),
                z_low_log=torch.zeros(1, 2, 0), max_init_u=torch.zeros(1, 2, 0),
            ),
            return_lse=True,
        )
        assert o_e0.shape == (1, 2, 0, 128) and l_e0.shape == (1, 2, 0)
