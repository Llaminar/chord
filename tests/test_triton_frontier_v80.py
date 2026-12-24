# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Differential parity, 0/0 sm_89 register-spill, PTX barrier, and 15/16 tree-gating tests for Triton kernels."""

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
from torch._subclasses.fake_tensor import FakeTensorMode

import chord_v80.dense_bridge_decode.triton_frontier_ops as tf_ops
import chord_v80.dense_bridge_decode.triton_frontier_src as tf_src
import chord_v80.dense_bridge_decode.triton_tree_ops as tt_ops
import chord_v80.dense_bridge_decode.triton_tree_src as tt_src
from chord_v80.dense_bridge_decode import (
    TRITON_DECODE_KERNEL_SRC,
    BridgeDecodeConfigV80,
    IncrementalLayerTreeStateV80,
    can_use_triton_frontier_v80,
    can_use_triton_tree_v80,
    frontier_workspace_dims_v80,
    run_incremental_bridge_attn_v80,
    triton_append_kv_step1_v80,
    triton_compute_leaf_range_v80,
    triton_merge_parent_range_v80,
    triton_select_frontier_v80,
)
from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_step1_batched_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import _load_triton_frontier_module_v80
from chord_v80.dense_bridge_decode.triton_tree_src import _load_triton_tree_module_v80


def _frontier_step3_src_lines() -> tuple[int, int, int, int, int]:
    lines = tf_src.TRITON_FRONTIER_KERNEL_SRC.splitlines()
    bars = [i + 1 for i, ln in enumerate(lines) if "tl.debug_barrier()" in ln]
    assert len(bars) == 2, f"Expected exactly 2 tl.debug_barrier() calls, found {bars}"
    ln_ld0 = next(i + 1 for i, ln in enumerate(lines) if "cn_v = tl.load(" in ln)
    ln_ld1 = next(i + 1 for i, ln in enumerate(lines) if "cst_v = tl.load(" in ln)
    ln_st0 = next(i + 1 for i, ln in enumerate(lines) if "tl.store(CN_OUT_ptr + cl_base + out_i," in ln)
    return bars[0], bars[1], ln_ld0, ln_ld1, ln_st0


def _assert_zero_sm89_spills(
    ptxas_path: str,
    ptx_text: str,
    label: str,
    *,
    arch: str = "sm_89",
    require_bar: bool = False,
    check_append_order: bool = False,
    check_frontier_bars: bool = False,
) -> None:
    if require_bar:
        assert "bar.sync" in ptx_text, f"{label}: missing CTA bar.sync in generated {arch} PTX!"
    if check_append_order:
        ev = [ln.strip() for ln in ptx_text.splitlines() if "bar.sync" in ln or "st.global" in ln]
        bar_idx = next((i for i, ln in enumerate(ev) if "bar.sync" in ln), -1)
        assert bar_idx >= 2 and bar_idx < len(ev) - 1, f"{label}: unexpected bar.sync order: {ev}"
        assert "st.global.b64" in ev[-1], f"{label}: expected final ROW_LENS st.global.b64 after bar.sync: {ev}"
    if check_frontier_bars:
        ln_b1, ln_b2, ln_ld0, ln_ld1, ln_st0 = _frontier_step3_src_lines()
        cur_src = -1
        events: list[tuple[int, str]] = []
        for raw in ptx_text.splitlines():
            s = raw.strip()
            if s.startswith(".loc\t") or s.startswith(".loc "):
                parts = s.split()
                if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                    cur_src = int(parts[2]) if int(parts[1]) == 1 else -1
            elif "bar.sync" in s:
                events.append((cur_src, "bar"))
            elif "ld.global" in s:
                events.append((cur_src, "ld"))
            elif "st.global" in s:
                events.append((cur_src, "st"))
        i_ld0 = next((i for i, (ln, k) in enumerate(events) if k == "ld" and ln == ln_ld0), -1)
        i_ld1 = max((i for i, (ln, k) in enumerate(events) if k == "ld" and ln == ln_ld1), default=-1)
        i_st0 = next((i for i, (ln, k) in enumerate(events) if k == "st" and ln == ln_st0 and i > i_ld1), -1)
        i_prev_st = max((i for i, (_, k) in enumerate(events[:i_ld0]) if k == "st"), default=-1)
        assert i_prev_st >= 0 and i_ld0 > i_prev_st and i_ld1 >= i_ld0 and i_st0 > i_ld1, (
            f"{label}: failed to locate Step 3 PTX reload/store anchors ({i_prev_st}, {i_ld0}, {i_ld1}, {i_st0})"
        )
        assert any(k == "bar" and ln == ln_b1 for ln, k in events[i_prev_st + 1 : i_ld0]), (
            f"{label}: missing explicit bar1 (.loc 1 {ln_b1}) between Step 2 stores and Step 3 reloads!"
        )
        i_b2 = next((i for i in range(i_ld1 + 1, i_st0) if events[i] == (ln_b2, "bar")), -1)
        i_first_sort_bar = next((i for i in range(i_ld1 + 1, i_st0) if events[i][1] == "bar"), -1)
        assert i_b2 >= 0 and i_b2 == i_first_sort_bar, (
            f"{label}: missing explicit bar2 (.loc 1 {ln_b2}) before first sort reduction / store!"
        )
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as tf:
        tf.write(ptx_text)
        p_path = tf.name
    try:
        res = subprocess.run(
            [ptxas_path, "-v", f"--gpu-name={arch}", p_path, "-o", "/dev/null"],
            capture_output=True,
            text=True,
            check=False,
        )
        out = res.stderr + "\n" + res.stdout
        assert res.returncode == 0, f"{label} ({arch}) ptxas failed: {out}"
        assert "0 bytes spill stores, 0 bytes spill loads" in out, f"{label} ({arch}) spilled: {out}"
    finally:
        os.unlink(p_path)


def test_sm89_zero_register_spills_and_ptx_barriers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline sm_89 ptxas -v & PTX barrier audit across ALL 5 tree kernels + D in (64,128) gated frontier variants."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_INTERPRET", "0")
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "1")
    assert hashlib.sha256(TRITON_DECODE_KERNEL_SRC.encode("utf-8")).hexdigest() == (
        "a2f2089d74bdaea6138681bd53f68ccc3ec25462a6a4fe6bb066c9ead3a8bd40"
    )
    ptxas = next(pathlib.Path(triton.__file__).parent.rglob("ptxas"), None)
    assert ptxas is not None
    tgt = GPUTarget("cuda", 89, 32)
    tiny = float(torch.finfo(torch.float32).tiny)

    t_mod = _load_triton_tree_module_v80()
    f_mod = _load_triton_frontier_module_v80()
    assert t_mod is not None and f_mod is not None
    assert _load_triton_tree_module_v80() is t_mod
    assert _load_triton_frontier_module_v80() is f_mod

    tree_specs: list[tuple[str, Any, dict[str, str], dict[str, Any], bool, int]] = [
        (
            "append_kv_step1",
            t_mod._triton_append_kv_step1_kernel,
            {
                "K_NEW_ptr": "*bf16", "V_NEW_ptr": "*bf16", "K_BUF_ptr": "*bf16", "V_BUF_ptr": "*bf16",
                "ROW_LENS_ptr": "*i64", "VM_ptr": "*i8", "H_kv": "i32", "Max_T": "i32",
            },
            {"HAS_VM": True, "D_HEAD": 128},
            True,
            4,
        ),
        (
            "tree_leaf_bf16_P16",
            t_mod._triton_tree_leaf_kernel,
            {
                "K_BUF_ptr": "*bf16", "V_BUF_ptr": "*bf16", "CNT_ptr": "*fp32", "KMIN_ptr": "*bf16",
                "KMAX_ptr": "*bf16", "KMEAN_ptr": "*fp32", "VSUM_ptr": "*fp32", "RAD_ptr": "*fp32",
                "CONST_ptr": "*i8", "row_base": "i32", "p0": "i32", "Sink_len": "i32", "Max_T": "i32",
                "H_kv": "i32", "N_nodes": "i32", "gamma_r": "fp32",
            },
            {"PAGE_SZ": 16, "D_HEAD": 128, "TINY_F32": tiny},
            False,
            8,
        ),
        (
            "tree_leaf_fp16_P32",
            t_mod._triton_tree_leaf_kernel,
            {
                "K_BUF_ptr": "*fp16", "V_BUF_ptr": "*fp16", "CNT_ptr": "*fp32", "KMIN_ptr": "*fp16",
                "KMAX_ptr": "*fp16", "KMEAN_ptr": "*fp32", "VSUM_ptr": "*fp32", "RAD_ptr": "*fp32",
                "CONST_ptr": "*i8", "row_base": "i32", "p0": "i32", "Sink_len": "i32", "Max_T": "i32",
                "H_kv": "i32", "N_nodes": "i32", "gamma_r": "fp32",
            },
            {"PAGE_SZ": 32, "D_HEAD": 128, "TINY_F32": tiny},
            False,
            8,
        ),
        (
            "tree_parent_meta",
            t_mod._triton_tree_parent_meta_kernel,
            {
                "CNT_ptr": "*fp32", "KMIN_ptr": "*bf16", "KMAX_ptr": "*bf16", "KMEAN_ptr": "*fp32",
                "VSUM_ptr": "*fp32", "RAD_ptr": "*fp32", "CONST_ptr": "*i8", "row_base": "i32",
                "c_off": "i32", "p_off": "i32", "par0": "i32", "H_kv": "i32", "N_nodes": "i32", "gamma_r": "fp32",
            },
            {"D_HEAD": 128, "TINY_F32": tiny},
            False,
            4,
        ),
        (
            "tree_cross_boundary",
            t_mod._triton_tree_cross_boundary_kernel,
            {
                "K_BUF_ptr": "*bf16", "V_BUF_ptr": "*bf16", "CNT_ptr": "*fp32", "KMIN_ptr": "*bf16",
                "KMAX_ptr": "*bf16", "KMEAN_ptr": "*fp32", "CCENT_HI_ptr": "*bf16", "row_base": "i32",
                "p_off": "i32", "par0": "i32", "cross_off": "i32", "Sink_len": "i32", "span_tok": "i32",
                "tok_lim": "i32", "Max_T": "i32", "H_kv": "i32", "N_nodes": "i32", "N_cross": "i32",
            },
            {"D_HEAD": 128, "TILE_D": 32, "BLOCK_T": 16},
            False,
            4,
        ),
        (
            "tree_cross_chan",
            t_mod._triton_tree_cross_chan_kernel,
            {
                "CNT_ptr": "*fp32", "KMIN_ptr": "*bf16", "KMAX_ptr": "*bf16", "KMEAN_ptr": "*fp32",
                "VSUM_ptr": "*fp32", "CCENT_HI_ptr": "*bf16", "row_base": "i32", "c_off": "i32",
                "p_off": "i32", "par0": "i32", "cross_off": "i32", "H_kv": "i32", "N_nodes": "i32", "N_cross": "i32",
            },
            {"D_HEAD": 128, "TILE_D": 32},
            False,
            4,
        ),
    ]
    tgt80 = GPUTarget("cuda", 80, 32)
    for name, fn, sig, consts, req_bar, nw in tree_specs:
        attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
        for arch_s, tgt_i in (("sm_89", tgt), ("sm_80", tgt80)):
            cc = triton.compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs), target=tgt_i, options={"num_warps": nw}
            )
            _assert_zero_sm89_spills(
                str(ptxas), cc.asm["ptx"], name, arch=arch_s, require_bar=req_bar,
                check_append_order=(name == "append_kv_step1"),
            )

    f_sig_base: dict[str, str] = {
        **dict.fromkeys(
            (
                "Q_SC_ptr", "CNT_ptr", "KMEAN_ptr", "RAD_ptr",
                "CLO_OUT_ptr", "CW_OUT_ptr", "CBX_OUT_ptr", "ZLOW_OUT_ptr", "MAXU_OUT_ptr",
            ),
            "*fp32",
        ),
        **dict.fromkeys(
            ("CONST_ptr", "SLOW_MASK_ptr", "SLOW_ACT_ptr", "CV_OUT_ptr", "OV_OUT_ptr", "ALARM_OUT_ptr",
             "ALARM_CL_OUT_ptr"),
            "*i8",
        ),
        **dict.fromkeys(
            (
                "NODE_START_ptr", "LCHILD_ptr", "RCHILD_ptr", "LEAF_PAGE_ptr", "LVL_OFF_ptr",
                "Q_POS_ptr", "ROW_LENS_ptr", "ROW_LEAVES_ptr", "PHI_OUT_ptr", "CN_OUT_ptr", "OP_OUT_ptr",
            ),
            "*i64",
        ),
        "HEAD_BOPEN_ptr": "*i32",
        "gamma_d_safe": "fp32", "wake_thresh_lo": "fp32", "width_thresh": "fp32",
        **dict.fromkeys(
            ("Q_len", "Max_T", "H_q", "H_kv", "G_rep", "N_nodes", "Sink_len", "Local_win", "Page_sz"), "i32"
        ),
    }
    # Test zero-FP64 1-warp register-resident K1 across D in {64,128,256}, bf16/fp16/fp32, CA in {False,True}!
    frontier_cases = [
        (64, "*bf16", 12, 0, 2, True),
        (64, "*bf16", 12, 32, 2, False),
        (64, "*fp16", 12, 64, 2, True),
        (128, "*fp32", 12, 0, 2, False),
        (128, "*bf16", 12, 8, 2, True),
        (128, "*bf16", 12, 32, 2, True),
        (256, "*bf16", 12, 8, 2, True),
        (128, "*bf16", 11, 1, 4, True),
    ]
    for d_h, k_dt, lt, b_op, bm, ca in frontier_cases:
        sig = dict(f_sig_base)
        sig["K_ptr"] = sig["KMIN_ptr"] = sig["KMAX_ptr"] = k_dt
        bc, fc, bf = frontier_workspace_dims_v80(lt, b_op, bm)
        attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
        consts = {
            "D_HEAD": d_h, "BLOCK_K": 8, "LVL_TOP": lt, "B_OPEN": b_op, "BEAM_W": bm,
            "BLOCK_C": bc, "F_CLOSED": fc, "BLOCK_F": bf,
            "COMPUTE_ALARM": ca, "GATE_BY_ALARM": ca, "HAS_WIDTH_THRESH": ca,
        }
        for arch_s, tgt_i in (("sm_89", tgt), ("sm_80", tgt80)):
            cc = triton.compile(
                ASTSource(fn=f_mod._triton_frontier_select_kernel, signature=sig, constexprs=consts, attrs=attrs),
                target=tgt_i,
                options={"num_warps": 1, "num_stages": 1, "enable_fp_fusion": False, "maxnreg": 168},
            )
            ptx_k1 = cc.asm["ptx"]
            assert ".f64" not in ptx_k1, f"K1 emitted .f64 on {arch_s} D={d_h}!"
            assert "st.shared" not in ptx_k1 and "ld.shared" not in ptx_k1 and "bar.sync" not in ptx_k1
            _assert_zero_sm89_spills(
                str(ptxas), ptx_k1, f"frontier_D{d_h}_{k_dt}_B{b_op}_bm{bm}_ca{int(ca)}", arch=arch_s,
            )


def test_triton_guards_launchers_and_dispatch_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process branch coverage for guards, loaders, strided slices, lvl_top validation, and cache/frontier hooks."""
    assert frontier_workspace_dims_v80(12, 0, 2) == (16, 12, 16)
    assert frontier_workspace_dims_v80(12, 32, 2) == (64, 42, 64)
    assert frontier_workspace_dims_v80(12, 64, 2) == (128, 42, 64)

    t_cpu = torch.zeros((1, 1, 1, 64), dtype=torch.float32)
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    assert not can_use_triton_tree_v80(t_cpu, acc_dtype=torch.float32, page_size=16, head_dim=64)
    assert not can_use_triton_tree_v80(t_cpu, acc_dtype=torch.float64, page_size=16, head_dim=64)
    assert not can_use_triton_tree_v80(t_cpu, acc_dtype=torch.float32, page_size=7, head_dim=64)
    assert not can_use_triton_tree_v80(t_cpu.double(), acc_dtype=torch.float32, page_size=16, head_dim=64)
    assert not can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float32, num_levels=4, b_open=2, beam_width=2)
    assert not can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float64, num_levels=4, b_open=2, beam_width=2)
    assert not can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float32, num_levels=0, b_open=2, beam_width=2)
    assert not can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float32, num_levels=4, b_open=128, beam_width=2)

    with FakeTensorMode():
        fk = torch.zeros((1, 1, 1, 64), dtype=torch.float32)
        assert not can_use_triton_tree_v80(fk, acc_dtype=torch.float32, page_size=16, head_dim=64)
        assert not can_use_triton_frontier_v80(fk, acc_dtype=torch.float32, num_levels=4, b_open=2, beam_width=2)

    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert can_use_triton_tree_v80(t_cpu, acc_dtype=torch.float32, page_size=16, head_dim=64)
    assert can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float32, num_levels=4, b_open=4, beam_width=2)
    assert can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float32, num_levels=16, b_open=64, beam_width=4)

    calls: list[str] = []

    class _FakeKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, grid: Any) -> Any:
            def _run(*args: Any, **kwargs: Any) -> None:
                calls.append(f"{self.tag}:{grid}")
                if self.tag == "frontier":
                    assert kwargs.get("num_warps") == 1 and kwargs.get("maxnreg") == 168
                    for idx in (17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
                        args[idx].zero_()
                del kwargs
            return _run

    fake_tree_mod = SimpleNamespace(
        _triton_append_kv_step1_kernel=_FakeKernel("append"),
        _triton_tree_leaf_kernel=_FakeKernel("leaf"),
        _triton_tree_parent_meta_kernel=_FakeKernel("parent"),
        _triton_tree_cross_boundary_kernel=_FakeKernel("cross_b"),
        _triton_tree_cross_chan_kernel=_FakeKernel("cross_c"),
    )
    fake_fr_mod = SimpleNamespace(_triton_frontier_select_kernel=_FakeKernel("frontier"))

    st0 = IncrementalLayerTreeStateV80(
        batch_size=2, num_kv_heads=2, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=0,
        device=torch.device("cpu"), kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st1 = IncrementalLayerTreeStateV80(
        batch_size=2, num_kv_heads=2, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=1,
        device=torch.device("cpu"), kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    with monkeypatch.context() as mp:
        mp.setattr(tt_ops, "_load_triton_tree_module_v80", lambda: None)
        mp.setattr(tf_ops, "_load_triton_frontier_module_v80", lambda: None)
        assert not triton_append_kv_step1_v80(st1, torch.zeros(2, 2, 1, 64), torch.zeros(2, 2, 1, 64))
        assert not triton_compute_leaf_range_v80(st1, slice(None), 0, 1)
        assert not triton_merge_parent_range_v80(st1, slice(None), 1, 0, 1, 2)
        assert triton_select_frontier_v80(
            torch.zeros(2, 4, 1, 64), st1, torch.zeros(2, 1, dtype=torch.int64),
            q_start=0, q_end=1, local_window=16, lvl_top=st1.num_levels, b_open=2,
        ) is None

        # Strided slices MUST return False (PyTorch fallback), never silently succeed!
        mp.setattr(tt_ops, "_load_triton_tree_module_v80", lambda: fake_tree_mod)
        mp.setattr(tf_ops, "_load_triton_frontier_module_v80", lambda: fake_fr_mod)
        assert triton_compute_leaf_range_v80(st0, slice(0, 2, 2), 0, 1) is False
        assert triton_merge_parent_range_v80(st0, slice(0, 2, 2), 1, 0, 1, 2) is False
        assert triton_compute_leaf_range_v80(st0, slice(None), 0, 0) is True
        assert triton_compute_leaf_range_v80(st0, slice(2, 2), 0, 1) is True
        assert triton_merge_parent_range_v80(st0, slice(None), 1, 0, 0, 0) is True
        assert triton_merge_parent_range_v80(st0, slice(2, 2), 1, 0, 1, 2) is True
        st0.append_tokens(torch.randn(2, 2, 72, 64), torch.randn(2, 2, 72, 64))
        st1.append_tokens(torch.randn(2, 2, 72, 64), torch.randn(2, 2, 72, 64))
        st1.append_tokens(torch.randn(2, 2, 1, 64), torch.randn(2, 2, 1, 64))
        st1.append_tokens(
            torch.randn(2, 2, 1, 64), torch.randn(2, 2, 1, 64), valid_mask=torch.tensor([[True], [False]])
        )
        assert any(c.startswith("append:") for c in calls)
        assert any(c.startswith("leaf:") for c in calls)
        assert any(c.startswith("parent:") for c in calls)
        assert any(c.startswith("cross_b:") for c in calls)
        assert any(c.startswith("cross_c:") for c in calls)

        q_step = torch.randn(2, 4, 1, 64)
        qp = (st1.row_lens_t - 1).unsqueeze(1)
        # Invalid head_dim, num_heads, lvl_top (incl. q_len==1 with q_start!=0), and q_end-q_start MUST fail closed!
        with pytest.raises(ValueError, match="head_dim"):
            triton_select_frontier_v80(
                torch.randn(2, 4, 1, 32), st1, qp, q_start=0, q_end=1, local_window=16, lvl_top=st1.num_levels, b_open=2
            )
        with pytest.raises(ValueError, match="num_heads"):
            triton_select_frontier_v80(
                torch.randn(2, 3, 1, 64), st1, qp, q_start=0, q_end=1, local_window=16, lvl_top=st1.num_levels, b_open=2
            )
        with pytest.raises(ValueError, match="lvl_top"):
            triton_select_frontier_v80(
                q_step, st1, qp, q_start=0, q_end=1, local_window=16, lvl_top=2, b_open=2
            )
        with pytest.raises(ValueError, match="lvl_top"):
            triton_select_frontier_v80(
                q_step, st1, qp, q_start=1, q_end=2, local_window=16, lvl_top=2, b_open=2
            )
        with pytest.raises(ValueError, match="q_end - q_start"):
            triton_select_frontier_v80(
                q_step, st1, qp, q_start=0, q_end=3, local_window=16, lvl_top=st1.num_levels, b_open=2
            )
        phi0, fr0 = select_decode_frontier_step1_batched_v80(q_step, st1, qp, local_window=16, b_open=0)
        assert phi0.shape == (2, 1) and fr0.open_pages.shape == (2, 4, 1, 0)
        phi2, fr2 = select_decode_frontier_step1_batched_v80(
            q_step, st1, qp, local_window=16, b_open=2, gate_by_alarm=True, width_escalate_thresh=0.5
        )
        assert phi2.shape == (2, 1) and fr2.open_pages.shape == (2, 4, 1, 2)
        cfg = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=160, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
            middle_b_open=2, anchor_b_open=2, prefill_q_chunk=64, use_cuda_graph=False,
            kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
        )
        o_pf = run_incremental_bridge_attn_v80(
            torch.randn(2, 4, 72, 64), st1, [0, 0], [72, 72], layer_idx=0, n_layers=1, config=cfg
        )
        assert o_pf.shape == (2, 4, 72, 64)

    # Verify JIT-first tl.sum mismatch fails closed (returns None instead of InterpreterError)!
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert tt_src._load_triton_tree_module_v80() is None
    assert tf_src._load_triton_frontier_module_v80() is None
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    assert triton_append_kv_step1_v80(st1, torch.zeros(2, 2, 1, 64), torch.zeros(2, 2, 1, 64)) is False
    assert triton_compute_leaf_range_v80(st1, slice(None), 0, 1) is False
    assert triton_merge_parent_range_v80(st1, slice(None), 1, 0, 1, 2) is False
    assert triton_select_frontier_v80(
        torch.zeros(2, 4, 1, 64), st1, torch.zeros(2, 1, dtype=torch.int64),
        q_start=0, q_end=1, local_window=16, lvl_top=st1.num_levels, b_open=2,
    ) is None
    with monkeypatch.context() as mp_ld:
        with tempfile.TemporaryDirectory() as tmp_d:
            mp_ld.setattr(tempfile, "gettempdir", lambda: tmp_d)
            mp_ld.setattr(tt_src, "_TRITON_TREE_MOD_CACHE", {})
            mp_ld.setattr(tf_src, "_TRITON_FRONTIER_MOD_CACHE", {})
            assert tt_src._load_triton_tree_module_v80() is not None
            assert tf_src._load_triton_frontier_module_v80() is not None
            # Second load with empty mem cache exercises warm on-disk file reuse (mod_path.exists() == True)!
            mp_ld.setattr(tt_src, "_TRITON_TREE_MOD_CACHE", {})
            mp_ld.setattr(tf_src, "_TRITON_FRONTIER_MOD_CACHE", {})
            assert tt_src._load_triton_tree_module_v80() is not None
            assert tf_src._load_triton_frontier_module_v80() is not None
            # Exercise rt_knobs is None branch using a stub triton module without .knobs!
            stub_tl = SimpleNamespace(constexpr=Any)
            stub_triton = SimpleNamespace(jit=lambda fn: fn, language=stub_tl)
            mp_ld.setitem(sys.modules, "triton", stub_triton)
            mp_ld.setitem(sys.modules, "triton.language", stub_tl)
            mp_ld.setattr(tt_src, "_TRITON_TREE_MOD_CACHE", {})
            mp_ld.setattr(tf_src, "_TRITON_FRONTIER_MOD_CACHE", {})
            assert tt_src._load_triton_tree_module_v80() is not None
            assert tf_src._load_triton_frontier_module_v80() is not None
        mp_ld.setattr(tt_src, "_TRITON_TREE_MOD_CACHE", {})
        mp_ld.setattr(tf_src, "_TRITON_FRONTIER_MOD_CACHE", {})
        mp_ld.setattr(tt_src.importlib.util, "spec_from_file_location", lambda *a, **k: None)
        assert tt_src._load_triton_tree_module_v80() is None
        assert tf_src._load_triton_frontier_module_v80() is None
        mp_ld.setitem(sys.modules, "triton", None)
        mp_ld.setenv("TRITON_INTERPRET", "1")
        assert not can_use_triton_tree_v80(t_cpu, acc_dtype=torch.float32, page_size=16, head_dim=64)
        assert not can_use_triton_frontier_v80(t_cpu, acc_dtype=torch.float32, num_levels=4, b_open=2, beam_width=2)
        assert tt_src._load_triton_tree_module_v80() is None
        assert tf_src._load_triton_frontier_module_v80() is None


def test_triton_interpret_parity_nan_alarm_wake_fp64_perm_and_rollback() -> None:
    """Strict -Werror GPU-first parity (native CUDA when available, else TRITON_INTERPRET=1): 0 flips, alarms, ties."""
    use_cuda = torch.cuda.is_available()
    script = r"""
import contextlib, os, torch
DEV_S = "cuda" if torch.cuda.is_available() else "cpu"
DEV = torch.device(DEV_S)
os.environ["TRITON_INTERPRET"] = "0" if DEV_S == "cuda" else "1"

import chord_v80.dense_bridge_decode.cache as c_mod
import chord_v80.dense_bridge_decode.frontier_ops as f_ops
import chord_v80.dense_bridge_decode.triton_decode_kernels as td_k
import chord_v80.dense_bridge_decode.triton_frontier_ops as tf_ops
import chord_v80.dense_bridge_decode.triton_tree_ops as tt_ops
from chord_v80.dense_bridge_decode import (
    BridgeDecodeConfigV80, IncrementalLayerTreeStateV80,
    run_incremental_bridge_attn_v80, triton_select_frontier_v80,
)
from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_step1_batched_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import _load_triton_frontier_module_v80
from chord_v80.dense_bridge_decode.triton_tree_src import _load_triton_tree_module_v80

@contextlib.contextmanager
def _pt_mode():
    if DEV_S == "cpu":
        os.environ["TRITON_INTERPRET"] = "0"
        try:
            yield
        finally:
            os.environ["TRITON_INTERPRET"] = "1"
    else:
        o_f, o_t = tf_ops.can_use_triton_frontier_v80, tt_ops.can_use_triton_tree_v80
        o_k2, o_dc = f_ops.can_use_triton_k2_v80, f_ops.can_use_triton_decode_v80
        o_tdk = td_k.can_use_triton_decode_v80
        tf_ops.can_use_triton_frontier_v80 = lambda *a, **kw: False
        tt_ops.can_use_triton_tree_v80 = lambda *a, **kw: False
        f_ops.can_use_triton_k2_v80 = lambda *a, **kw: False
        f_ops.can_use_triton_decode_v80 = lambda *a, **kw: False
        td_k.can_use_triton_decode_v80 = lambda *a, **kw: False
        try:
            yield
        finally:
            tf_ops.can_use_triton_frontier_v80 = o_f
            tt_ops.can_use_triton_tree_v80 = o_t
            f_ops.can_use_triton_k2_v80 = o_k2
            f_ops.can_use_triton_decode_v80 = o_dc
            td_k.can_use_triton_decode_v80 = o_tdk

torch.manual_seed(1842)
cfg = BridgeDecodeConfigV80(
    arm="A7", max_seq_len=320, sink_len=4, local_window=48, page_size=16, min_cross_level=1,
    middle_b_open=4, anchor_b_open=4, prefill_q_chunk=64, use_cuda_graph=False, use_resident_k2=True,
    kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
kw_s = dict(
    batch_size=2, num_kv_heads=2, head_dim=64, max_seq_len=320, sink_len=4, page_size=16,
    device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
k_in = torch.randn(2, 2, 100, 64).to(DEV)
v_in = torch.randn(2, 2, 100, 64).to(DEV)
q_pf = torch.randn(2, 4, 100, 64).to(DEV)
k_in[0, 0, 4:20, :] = 0.25

with _pt_mode():
    s_ref = IncrementalLayerTreeStateV80(min_cross_level=1, **kw_s)
    o_ref_pf = run_incremental_bridge_attn_v80(
        q_pf, s_ref, *s_ref.append_tokens(k_in, v_in), layer_idx=0, n_layers=1, config=cfg
    )
s_tri = IncrementalLayerTreeStateV80(min_cross_level=1, **kw_s)
o_tri_pf = run_incremental_bridge_attn_v80(
    q_pf, s_tri, *s_tri.append_tokens(k_in, v_in), layer_idx=0, n_layers=1, config=cfg
)
assert float((o_ref_pf - o_tri_pf).abs().max().item()) <= 2.0e-5

# 16 consecutive steps: strictly 1/16 tree update, full valid-closed count & 0 frontier flips!
upd_hits = [0]
orig_upd = s_tri._update_tree_rows
def _spy(*a, **kw):
    upd_hits[0] += 1
    return orig_upd(*a, **kw)
s_tri._update_tree_rows = _spy

for step_i in range(16):
    qs = torch.randn(2, 4, 1, 64).to(DEV)
    ks = torch.randn(2, 2, 1, 64).to(DEV)
    vs = torch.randn(2, 2, 1, 64).to(DEV)
    if step_i == 0:
        qs[0, 3, 0, :] = 0.0
    with _pt_mode():
        o_r1 = run_incremental_bridge_attn_v80(
            qs, s_ref, *s_ref.append_tokens(ks, vs), layer_idx=0, n_layers=1, config=cfg
        )
    o_t1 = run_incremental_bridge_attn_v80(
        qs, s_tri, *s_tri.append_tokens(ks, vs), layer_idx=0, n_layers=1, config=cfg
    )
    assert float((o_r1 - o_t1).abs().max().item()) <= 2.0e-5
    if step_i == 0:
        qp, qsc = (s_tri.row_lens_t - 1).unsqueeze(1), qs * (64.0 ** -0.5)
        for bo_t, ga_t, wt_t in ((0, False, None), (4, True, 0.5)):
            with _pt_mode():
                p_r, fr_r = select_decode_frontier_step1_batched_v80(
                    qsc, s_ref, qp, local_window=48, b_open=bo_t, gate_by_alarm=ga_t, width_escalate_thresh=wt_t
                )
            rt = triton_select_frontier_v80(
                qsc, s_tri, qp, q_start=0, q_end=1, local_window=48, lvl_top=s_tri.num_levels,
                b_open=bo_t, gate_by_alarm=ga_t, width_escalate_thresh=wt_t,
            )
            assert rt is not None and torch.equal(p_r, rt[0])
            assert torch.equal(fr_r.alarm_mask, rt[1].alarm_mask) and torch.equal(fr_r.alarm_closed, rt[1].alarm_closed)
            ov = fr_r.open_valid
            assert torch.equal(ov, rt[1].open_valid)
            if ov.any():
                assert torch.equal(fr_r.open_pages[ov], rt[1].open_pages[ov])
            assert torch.equal(fr_r.closed_valid.sum(dim=-1), rt[1].closed_valid.sum(dim=-1))
            f_min = min(int(fr_r.closed_nodes.size(-1)), int(rt[1].closed_nodes.size(-1)))
            assert int(fr_r.closed_valid[..., f_min:].sum().item()) == 0
            assert int(rt[1].closed_valid[..., f_min:].sum().item()) == 0
            cv = fr_r.closed_valid[..., :f_min]
            assert torch.equal(cv, rt[1].closed_valid[..., :f_min])
            assert torch.equal(fr_r.closed_nodes[..., :f_min][cv], rt[1].closed_nodes[..., :f_min][cv])
assert upd_hits[0] == 1

# Leaf-build NaN / ±Inf parity across BOTH PyTorch & Triton AND parent-merge +Inf (0 -Werror warnings, NaN radius!)
for bad_leaf_v in (float("nan"), float("inf"), float("-inf")):
    k_base = torch.zeros(1, 1, 72, 64, device=DEV)
    k_base[0, 0, 5, 0] = bad_leaf_v
    for use_pt in (True, False):
        ctx = _pt_mode() if use_pt else contextlib.nullcontext()
        with ctx:
            s_nl = IncrementalLayerTreeStateV80(
                batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16,
                min_cross_level=1, device=DEV, kv_dtype=torch.float32,
                acc_dtype=torch.float32, cross_dtype=torch.float32,
            )
            s_nl.append_tokens(k_base, torch.zeros(1, 1, 72, 64, device=DEV))
        assert bool(s_nl.is_exact_const[0, 0, 0].item()) is False
        assert bool(torch.isnan(s_nl.radius[0, 0, 0]).item())
        assert bool(torch.isnan(s_nl.k_mean[0, 0, 0, 0]).item())
        if bad_leaf_v != bad_leaf_v:
            assert bool(torch.isnan(s_nl.k_min[0, 0, 0, 0]).item())
s_inf = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=1,
    device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
s_inf.append_tokens(torch.zeros(1, 1, 72, 64, device=DEV), torch.zeros(1, 1, 72, 64, device=DEV))
s_inf.k_mean[0, 0, 0, 0] = float("inf")
s_inf.k_max[0, 0, 0, 0] = float("inf")
s_inf._merge_parent_range(slice(None), 1, 0, 1, 4)
assert bool(torch.isnan(s_inf.radius[0, 0, s_inf.level_offsets[1]]).item())

# Non-tautological alarm parity: strong sink gives clean (False, False) baseline -> exact PyTorch == Triton on ALL 7!
s_al = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=1,
    device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
k_al = torch.zeros(1, 1, 72, 64, device=DEV)
k_al[0, 0, 0, 0] = 20.0
s_al.append_tokens(k_al, torch.zeros(1, 1, 72, 64, device=DEV))
q_a = torch.zeros(1, 1, 1, 64, device=DEV)
q_a[0, 0, 0, 0] = 1.0
qp_a = torch.tensor([[71]], dtype=torch.int64, device=DEV)
with _pt_mode():
    _, fr_base = select_decode_frontier_step1_batched_v80(
        q_a, s_al, qp_a, local_window=16, b_open=2, gate_by_alarm=False
    )
rt_base = triton_select_frontier_v80(
    q_a, s_al, qp_a, q_start=0, q_end=1, local_window=16, lvl_top=s_al.num_levels, b_open=2, gate_by_alarm=False,
)
assert rt_base is not None
assert bool(fr_base.alarm_mask[0, 0, 0].item()) is False and bool(fr_base.alarm_closed[0, 0, 0].item()) is False
assert bool(rt_base[1].alarm_mask[0, 0, 0].item()) is False and bool(rt_base[1].alarm_closed[0, 0, 0].item()) is False

for tag, exp_pair, mut in (
    ("sink_nan", (True, False), lambda st: st.k_buf.__setitem__((0, 0, 0, 0), float("nan"))),
    ("loc_nan", (True, False), lambda st: st.k_buf.__setitem__((0, 0, 70, 0), float("nan"))),
    ("rem_nan", (True, False), lambda st: st.k_buf.__setitem__((0, 0, 52, 0), float("nan"))),
    ("kmin_nan", (True, True), lambda st: st.k_min.__setitem__((0, 0, st.level_offsets[1], 0), float("nan"))),
    ("rad_inf", (True, True), lambda st: st.radius.__setitem__((0, 0, st.level_offsets[1]), float("inf"))),
    ("desc_nan", (True, True), lambda st: st.k_min.__setitem__((0, 0, 0, 0), float("nan"))),
    ("leaf_rad_inf", (True, True), lambda st: st.radius.__setitem__((0, 0, 0), float("inf"))),
):
    st_t = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=1,
        device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st_t.k_buf.copy_(s_al.k_buf); st_t.v_buf.copy_(s_al.v_buf)
    st_t.counts.copy_(s_al.counts); st_t.k_min.copy_(s_al.k_min); st_t.k_max.copy_(s_al.k_max)
    st_t.k_mean.copy_(s_al.k_mean); st_t.v_sum.copy_(s_al.v_sum); st_t.radius.copy_(s_al.radius)
    st_t.is_exact_const.copy_(s_al.is_exact_const); st_t.row_lens_t.copy_(s_al.row_lens_t)
    st_t.row_leaves_t.copy_(s_al.row_leaves_t); st_t.host_row_lens = list(s_al.host_row_lens)
    st_t.host_row_leaves = list(s_al.host_row_leaves)
    mut(st_t)
    with _pt_mode():
        _, fr_ref_a = select_decode_frontier_step1_batched_v80(
            q_a, st_t, qp_a, local_window=16, b_open=2, gate_by_alarm=False,
        )
    rt_a = triton_select_frontier_v80(
        q_a, st_t, qp_a, q_start=0, q_end=1, local_window=16, lvl_top=st_t.num_levels, b_open=2, gate_by_alarm=False,
    )
    assert rt_a is not None
    got_t = (bool(rt_a[1].alarm_mask[0, 0, 0].item()), bool(rt_a[1].alarm_closed[0, 0, 0].item()))
    got_r = (bool(fr_ref_a.alarm_mask[0, 0, 0].item()), bool(fr_ref_a.alarm_closed[0, 0, 0].item()))
    assert got_t == exp_pair and got_r == exp_pair, f"{tag}: got_t={got_t}, got_r={got_r}, exp={exp_pair}"

# FP64 wake_thresh boundary parity: 37 zero-score tokens with tau_wake = 8 / 37!
s_wk = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=64, sink_len=4, page_size=16, min_cross_level=1,
    device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
s_wk.append_tokens(torch.zeros(1, 1, 37, 64, device=DEV), torch.zeros(1, 1, 37, 64, device=DEV))
q_wk, qp_wk = torch.zeros(1, 1, 1, 64, device=DEV), torch.tensor([[36]], dtype=torch.int64, device=DEV)
with _pt_mode():
    _, fr_wkr = select_decode_frontier_step1_batched_v80(
        q_wk, s_wk, qp_wk, local_window=16, b_open=1, tau_wake=8.0 / 37.0
    )
rt_wk = triton_select_frontier_v80(
    q_wk, s_wk, qp_wk, q_start=0, q_end=1, local_window=16, lvl_top=s_wk.num_levels, b_open=1, tau_wake=8.0 / 37.0,
)
assert rt_wk is not None and torch.equal(fr_wkr.alarm_mask, rt_wk[1].alarm_mask)

# Exact ([1,2],[1,9]) channel-order tie witness: BOTH PyTorch & Triton MUST tie & open page 0!
k_tie = torch.zeros(1, 1, 60, 64, device=DEV)
k_tie[0, 0, 4:36, 0] = 1.0
k_tie[0, 0, 4:20, [1, 2]] = 2.0 ** -24
k_tie[0, 0, 20:36, [1, 9]] = 2.0 ** -24
q_tie = torch.ones(1, 1, 1, 64, device=DEV)
s_tie = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=80, sink_len=4, page_size=16, min_cross_level=1,
    device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
s_tie.append_tokens(k_tie, torch.zeros(1, 1, 60, 64, device=DEV))
with _pt_mode():
    _, fr_tie_r = select_decode_frontier_step1_batched_v80(
        q_tie, s_tie, torch.tensor([[59]], dtype=torch.int64, device=DEV), local_window=16, b_open=1,
    )
rt_tie = triton_select_frontier_v80(
    q_tie, s_tie, torch.tensor([[59]], dtype=torch.int64, device=DEV), q_start=0, q_end=1,
    local_window=16, lvl_top=s_tie.num_levels, b_open=1,
)
assert rt_tie is not None and int(fr_tie_r.open_pages[0, 0, 0, 0].item()) == 0
assert int(rt_tie[1].open_pages[0, 0, 0, 0].item()) == 0

# Boundary AND non-boundary transactional rollback + clean retry (zero host/device desync!)
s_rb = IncrementalLayerTreeStateV80(min_cross_level=1, **kw_s)
s_rb.append_tokens(k_in[:, :, :19, :], v_in[:, :, :19, :])
orig_rb_upd = s_rb._update_tree_rows
def _fail(*a, **kw):
    raise RuntimeError("boom")
s_rb._update_tree_rows = _fail
try:
    s_rb.append_tokens(k_in[:, :, 19:20, :], v_in[:, :, 19:20, :])
    raise AssertionError("expected boom")
except RuntimeError as exc:
    assert "boom" in str(exc)
assert s_rb.host_row_lens == [19, 19] and s_rb.row_lens_t.tolist() == [19, 19]
s_rb._update_tree_rows = orig_rb_upd
s_rb.append_tokens(k_in[:, :, 19:20, :], v_in[:, :, 19:20, :])
assert s_rb.host_row_lens == [20, 20] and s_rb.row_lens_t.tolist() == [20, 20] and s_rb.host_row_leaves == [1, 1]

# Non-boundary fault injection mid-append (triton_append mutates row_lens_t then raises!)
orig_tri_app = c_mod.triton_append_kv_step1_v80
def _fail_nonb(st, k_kv, v_kv, valid_mask=None):
    st.row_lens_t[0].add_(1)
    raise RuntimeError("nonb_boom")
c_mod.triton_append_kv_step1_v80 = _fail_nonb
try:
    s_rb.append_tokens(k_in[:, :, 20:21, :], v_in[:, :, 20:21, :])
    raise AssertionError("expected nonb_boom")
except RuntimeError as exc:
    assert "nonb_boom" in str(exc)
finally:
    c_mod.triton_append_kv_step1_v80 = orig_tri_app
assert s_rb.host_row_lens == [20, 20] and s_rb.row_lens_t.tolist() == [20, 20] and s_rb.host_row_leaves == [1, 1]
s_rb.append_tokens(k_in[:, :, 20:21, :], v_in[:, :, 20:21, :])
assert s_rb.host_row_lens == [21, 21] and s_rb.row_lens_t.tolist() == [21, 21]

# All 48 isolated child corruptions ({L,R} x {k_min,k_max,k_mean,radius} x {NaN,+inf,-inf}) on identical zero pages!
for use_pt_m in (True, False):
    ctx = _pt_mode() if use_pt_m else contextlib.nullcontext()
    with ctx:
        for child_i in (0, 1):
            for fld in ("k_min", "k_max", "k_mean", "radius"):
                for bad_v in (float("nan"), float("inf"), float("-inf")):
                    st_c = IncrementalLayerTreeStateV80(
                        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16,
                        min_cross_level=1, device=DEV,
                        kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
                    )
                    st_c.append_tokens(torch.zeros(1, 1, 72, 64, device=DEV), torch.zeros(1, 1, 72, 64, device=DEV))
                    t_arr = getattr(st_c, fld)
                    if t_arr.ndim == 4:
                        t_arr[0, 0, child_i, 0] = bad_v
                    else:
                        t_arr[0, 0, child_i] = bad_v
                    st_c._merge_parent_range(slice(None), 1, 0, 1, 4)
                    p_id = st_c.level_offsets[1]
                    assert bool(st_c.is_exact_const[0, 0, p_id].item()) is False
                    assert bool(torch.isnan(st_c.radius[0, 0, p_id]).item())

# Zero-query (q == 0) with ±inf in radius, sink K, & local K: 0 -Werror warnings & alarm_mask == True!
q_z = torch.zeros(1, 1, 1, 64, device=DEV)
for tag_z, mut_z in (
    ("q0_rad_pinf", lambda st: st.radius.__setitem__((0, 0, st.level_offsets[1]), float("inf"))),
    ("q0_sink_ninf", lambda st: st.k_buf.__setitem__((0, 0, 0, 0), float("-inf"))),
    ("q0_loc_pinf", lambda st: st.k_buf.__setitem__((0, 0, 70, 0), float("inf"))),
):
    st_z = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=1,
        device=DEV, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st_z.append_tokens(torch.zeros(1, 1, 72, 64, device=DEV), torch.zeros(1, 1, 72, 64, device=DEV))
    mut_z(st_z)
    rt_z = triton_select_frontier_v80(
        q_z, st_z, torch.tensor([[71]], dtype=torch.int64, device=DEV), q_start=0, q_end=1,
        local_window=16, lvl_top=st_z.num_levels, b_open=2, gate_by_alarm=False,
    )
    assert rt_z is not None and bool(rt_z[1].alarm_mask[0, 0, 0].item()) is True, f"missed q0 alarm on {tag_z}"

if DEV_S == "cpu":
    # Interpreter-first 1 -> 0 -> 1 toggle stability (0 returns None cleanly; 1 still executes leaf + frontier!)
    os.environ["TRITON_INTERPRET"] = "0"
    assert _load_triton_tree_module_v80() is None
    assert _load_triton_frontier_module_v80() is None
    os.environ["TRITON_INTERPRET"] = "1"
    assert _load_triton_frontier_module_v80() is not None
    assert _load_triton_tree_module_v80() is not None
s_rb.append_tokens(k_in[:, :, 21:22, :], v_in[:, :, 21:22, :])
assert s_rb.host_row_lens == [22, 22] and s_rb.row_lens_t.tolist() == [22, 22]
print("FRONTIER_TREE_R4_OK")
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["TRITON_INTERPRET"] = "0" if use_cuda else "1"
    cmd = [sys.executable, "-B", "-Werror"]
    if use_cuda:
        cmd.extend(["-W", "ignore:AnnAssign:DeprecationWarning"])
    cmd.extend(["-c", script])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "FRONTIER_TREE_R4_OK" in proc.stdout

    # Cold JIT-first 0 -> 1 -> 0 -> 1 subprocess exercising BOTH leaf + frontier + triton JIT without InterpreterError!
    jit_first_script = r"""
import os, torch
os.environ["TRITON_INTERPRET"] = "0"
import triton
from chord_v80.dense_bridge_decode import IncrementalLayerTreeStateV80, triton_select_frontier_v80
from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_step1_batched_v80
from chord_v80.dense_bridge_decode.triton_tree_src import _load_triton_tree_module_v80
from chord_v80.dense_bridge_decode.triton_frontier_src import _load_triton_frontier_module_v80

assert _load_triton_tree_module_v80() is not None
assert _load_triton_frontier_module_v80() is not None
st = IncrementalLayerTreeStateV80(
    batch_size=1, num_kv_heads=1, head_dim=64, max_seq_len=160, sink_len=4, page_size=16, min_cross_level=1,
    device=torch.device("cpu"), kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
)
q = torch.randn(1, 1, 1, 64)
for mode in ("1", "0", "1"):
    os.environ["TRITON_INTERPRET"] = mode
    if mode == "1":
        assert _load_triton_tree_module_v80() is None
        assert _load_triton_frontier_module_v80() is None
    else:
        assert _load_triton_tree_module_v80() is not None
        assert _load_triton_frontier_module_v80() is not None
    st.append_tokens(torch.randn(1, 1, 20, 64), torch.randn(1, 1, 20, 64))
    qp = (st.row_lens_t - 1).unsqueeze(1)
    assert triton_select_frontier_v80(
        q, st, qp, q_start=0, q_end=1, local_window=16, lvl_top=st.num_levels, b_open=2
    ) is None
    p_hi, fr = select_decode_frontier_step1_batched_v80(q, st, qp, local_window=16, b_open=2)
    assert p_hi.shape == (1, 1) and fr.open_pages.shape == (1, 1, 1, 2)
assert triton.knobs.runtime.interpret is False
print("COLD_JIT_FIRST_TOGGLE_OK")
"""
    env0 = dict(os.environ)
    env0["OMP_NUM_THREADS"] = "1"
    env0["TRITON_INTERPRET"] = "0"
    proc0 = subprocess.run(
        [sys.executable, "-B", "-Werror", "-c", jit_first_script], env=env0, capture_output=True, text=True, check=False
    )
    assert proc0.returncode == 0, f"stdout={proc0.stdout}\nstderr={proc0.stderr}"
    assert "COLD_JIT_FIRST_TOGGLE_OK" in proc0.stdout
