# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fail-Closed Resident Kernel Self-Test Suite (K1, K2, Fused R, Batch-Invariant BI, MTP, Sampling)."""

from __future__ import annotations

import math
from typing import Any

import torch

from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80
from chord_v80.dense_bridge_decode.config import BridgeDecodeConfigV80
from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_ologt_v80
from chord_v80.dense_bridge_decode.frontier_ops import (
    _build_cover_for_state_v80,
    run_incremental_bridge_attn_v80,
)
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
    BUDGET_POLICY_OPTIMAL_V80,
    FrontierTelemetryV80,
    compute_optimal_head_budgets_v80,
    validate_budget_policy_v80,
)
from chord_v80.dense_bridge_decode.triton_batch_invariant_ops import (
    triton_bi_linear_v80,
    triton_bi_rmsnorm_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_kernels import (
    _bridge_decode_pytorch_fallback_v80,
    clear_decode_cuda_graph_cache_v80,
)
from chord_v80.dense_bridge_decode.triton_frontier_ops import triton_select_frontier_v80
from chord_v80.dense_bridge_decode.triton_mtp_ops import triton_mtp_sliced_logits_all_v80
from chord_v80.dense_bridge_decode.triton_resident_attn_ops import triton_k2_resident_attn_v80
from chord_v80.dense_bridge_decode.triton_rope_append_ops import (
    apply_rotary_half_fp32_v80,
    triton_fused_rope_append_kv_v80,
    triton_rollback_kv_tree_v80,
)
from chord_v80.dense_bridge_decode.triton_sampling_ops import (
    SamplingConfigV80,
    _pytorch_sample_next_token_v80,
    _pytorch_spec_verify_sample_v80,
    triton_sample_next_token_v80,
    triton_spec_verify_sample_v80,
)

__all__ = [
    "run_kernel_self_test_v80",
]


def _fail_if(cond: bool, msg: str) -> None:
    if cond:
        raise RuntimeError(f"Chord v8.0 fail-closed kernel self-test failed: {msg}")


def _require[T](val: T | None, msg: str) -> T:
    if val is None:
        raise RuntimeError(f"Chord v8.0 fail-closed kernel self-test failed: {msg}")
    return val


def _assert_close_finite(got: torch.Tensor, ref: torch.Tensor, tol: float, msg: str) -> None:
    """Fail-closed numerical check: rejects shape mismatch, NaN/Inf, or error > tol (P1-12)."""
    _fail_if(tuple(got.shape) != tuple(ref.shape), f"{msg}: shape {tuple(got.shape)} != {tuple(ref.shape)}")
    _fail_if(bool((~torch.isfinite(got)).any().item()), f"{msg}: nonfinite output")
    _fail_if(bool((~torch.isfinite(ref)).any().item()), f"{msg}: nonfinite reference")
    err = float((got.to(torch.float64) - ref.to(torch.float64)).abs().max().item())
    _fail_if(not (math.isfinite(err) and err <= float(tol)), f"{msg}: max_err={err} > {tol}")


def _check_k1_selftest(dev: torch.device) -> dict[str, Any]:
    # 1. Exact [1,2] vs [1,9] TwoSum tie witness (must open page 0!)
    d_h = 64
    k_tie = torch.zeros(1, 1, 60, d_h, device=dev, dtype=torch.float32)
    k_tie[0, 0, 4:36, 0] = 1.0
    k_tie[0, 0, 4:20, [1, 2]] = 2.0**-24
    k_tie[0, 0, 20:36, [1, 9]] = 2.0**-24
    q_tie = torch.ones(1, 1, 1, d_h, device=dev, dtype=torch.float32)
    st = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=d_h, max_seq_len=80, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st.append_tokens(k_tie, torch.zeros_like(k_tie))
    q_pos = torch.tensor([[59]], device=dev, dtype=torch.int64)
    _, fr_tie = _require(
        triton_select_frontier_v80(
            q_tie, st, q_pos, q_start=59, q_end=60, local_window=16, b_open=1, compute_alarm=True,
        ),
        "K1 returned None on tie witness",
    )
    _fail_if(
        (not bool(fr_tie.open_valid[0, 0, 0, 0].item())) or int(fr_tie.open_pages[0, 0, 0, 0].item()) != 0,
        "K1 failed [1,2] vs [1,9] TwoSum tie witness",
    )

    # 1b. Non-zero needle witness (must open page 1, killing constant-0 open-page mutations, P1-8!)
    k_nz = torch.zeros(1, 1, 60, d_h, device=dev, dtype=torch.float32)
    k_nz[0, 0, 20:36, 0] = 5.0
    st_nz = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=d_h, max_seq_len=80, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st_nz.append_tokens(k_nz, torch.zeros_like(k_nz))
    _, fr_nz = _require(
        triton_select_frontier_v80(
            q_tie, st_nz, q_pos, q_start=59, q_end=60, local_window=16, b_open=1, compute_alarm=True,
        ),
        "K1 returned None on non-zero needle witness",
    )
    _fail_if(
        (not bool(fr_nz.open_valid[0, 0, 0, 0].item())) or int(fr_nz.open_pages[0, 0, 0, 0].item()) != 1,
        "K1 failed non-zero page-1 needle witness",
    )

    # 2. #2040 §2.1 q_norm overflow box-only fallback (32 coords = 2^126, keys = +/-e_0 -> finite +/-2^126)
    k_ovf = torch.zeros(1, 1, 60, d_h, device=dev, dtype=torch.float32)
    k_ovf[0, 0, 4:20:2, 0] = 1.0
    k_ovf[0, 0, 5:20:2, 0] = -1.0
    st_o = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=d_h, max_seq_len=80, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st_o.append_tokens(k_ovf, torch.zeros_like(k_ovf))
    q_ovf = torch.zeros(1, 1, 1, d_h, device=dev, dtype=torch.float32)
    q_ovf[0, 0, 0, :32] = 2.0**126
    _, fr_ovf = _require(
        triton_select_frontier_v80(
            q_ovf, st_o, q_pos, q_start=59, q_end=60, local_window=16, b_open=0, compute_alarm=True,
        ),
        "K1 returned None on q_norm overflow witness",
    )
    v_mask = fr_ovf.closed_valid[0, 0, 0]
    lo_v = fr_ovf.closed_lo[0, 0, 0][v_mask]
    w_v = fr_ovf.closed_width[0, 0, 0][v_mask]
    hi_v = lo_v + w_v
    nonfin_box = bool((~torch.isfinite(lo_v)).any().item()) or bool((~torch.isfinite(w_v)).any().item())
    _fail_if(nonfin_box, "K1 overflow nonfinite")
    bad_box = float(lo_v.min().item()) > -(2.0**126) or float(hi_v.max().item()) < (2.0**126)
    _fail_if(bad_box, "K1 overflow box collapsed")

    return {"k1_tie_pass": True, "k1_qnorm_overflow_box_fallback_pass": True}


def _check_k2_selftest(dev: torch.device) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(2043)
    # 2. Rule 6 heterogeneous per-head budgets ([1, 4, 2, 0]) through K1 + K2 + zero-sync telemetry!
    b_sz, h_q, h_kv, q_len, t_len, d_h = 1, 4, 2, 3, 128, 64
    st = IncrementalLayerTreeStateV80(
        batch_size=b_sz, num_kv_heads=h_kv, head_dim=d_h, max_seq_len=160, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    k = torch.randn((b_sz, h_kv, t_len, d_h), generator=g, dtype=torch.float32).to(dev)
    v = torch.randn((b_sz, h_kv, t_len, d_h), generator=g, dtype=torch.float32).to(dev)
    st.append_tokens(k, v)
    q_raw = torch.randn((b_sz, h_q, q_len, d_h), generator=g, dtype=torch.float32).to(dev)
    q_sc = q_raw * (1.0 / math.sqrt(d_h))
    q_pos = torch.tensor([[t_len - 3, t_len - 2, t_len - 1]], device=dev, dtype=torch.int64)
    hb_het = torch.tensor([1, 4, 2, 0], device=dev, dtype=torch.int32)
    validate_budget_policy_v80(BUDGET_POLICY_OPTIMAL_V80, hb_het, num_heads=h_q, require_calibrated=True)
    p_hi, fr = _require(
        triton_select_frontier_v80(
            q_sc, st, q_pos, q_start=t_len - q_len, q_end=t_len, local_window=16,
            b_open=4, head_b_open=hb_het, compute_alarm=False,
        ),
        "K1 returned None during K2 self-test",
    )
    # Independent PyTorch frontier oracle + uniqueness/coverage verification (kills corrupted K1 open-page IDs, P1-8!)
    cov_ref = _build_cover_for_state_v80(
        st, q_start=t_len - q_len, q_end=t_len, local_window=16, n_leaves_valid=st.host_row_leaves[0], device=dev
    )
    p_hi_ref = cov_ref.p_hi_q.unsqueeze(0)
    fr_ref = select_decode_frontier_ologt_v80(q_sc, st, cov_ref, cur_tlen=t_len, b_open=4, head_b_open=hb_het)
    _fail_if(not torch.equal(p_hi, p_hi_ref), "K1 p_hi mismatch vs independent PyTorch frontier oracle")
    _fail_if(not torch.equal(fr.open_valid, fr_ref.open_valid), "K1 open_valid mismatch vs PyTorch oracle")
    op_k1 = torch.where(fr.open_valid, fr.open_pages, torch.full_like(fr.open_pages, -1))
    op_ref = torch.where(fr_ref.open_valid, fr_ref.open_pages, torch.full_like(fr_ref.open_pages, -1))
    _fail_if(not torch.equal(op_k1, op_ref), "K1 open_pages mismatch vs independent PyTorch frontier oracle")
    for hi in range(h_q):
        for qi in range(q_len):
            op_zip = zip(fr.open_pages[0, hi, qi].tolist(), fr.open_valid[0, hi, qi].tolist(), strict=True)
            op_list = [int(p) for p, v in op_zip if v]
            _fail_if(len(op_list) != len(set(op_list)), f"K1 duplicate open pages on head {hi}: {op_list}")
            cov = set(op_list)
            cl_zip = zip(fr.closed_nodes[0, hi, qi].tolist(), fr.closed_valid[0, hi, qi].tolist(), strict=True)
            for nid_i, cv_i in cl_zip:
                if cv_i:
                    st_p = int(st.node_start[nid_i].item())
                    sp_p = 1 << int(st.node_level[nid_i].item())
                    for pg_i in range(st_p, st_p + sp_p):
                        _fail_if(pg_i in cov, f"K1 overlapping open/closed page {pg_i}")
                        cov.add(pg_i)
            _fail_if(cov != set(range(int(p_hi[0, qi].item()))), f"K1 incomplete prefix coverage on head {hi}")
    opened_h = fr.open_valid[0, :, 0, :].sum(dim=-1).tolist()
    _fail_if(opened_h != [1, 4, 2, 0], f"Rule 6 heterogeneous head_b_open mismatch: {opened_h}")
    tel = FrontierTelemetryV80.create(num_layers=1, num_heads=h_q, device=dev)
    tel.record_frontier(0, fr)
    snap = tel.snapshot_cpu()
    _fail_if(snap["mean_opened_pages"][0] != [1.0, 4.0, 2.0, 0.0], f"Telemetry mismatch: {snap}")
    # Module #61 strict optimality witness: exact convex allocator strictly beats uniform!
    sens = torch.tensor([1.0, 64.0, 8.0, 27.0], dtype=torch.float64)
    b_opt = compute_optimal_head_budgets_v80(sens, total_budget=16, exponent_p=2.0, min_open=1, max_open=12)
    err_opt = float((sens / b_opt.to(torch.float64).pow(2.0)).sum().item())
    err_uni = float((sens / torch.full((4,), 4.0, dtype=torch.float64).pow(2.0)).sum().item())
    _fail_if(not (err_opt < err_uni), f"M61 allocator failed to beat uniform: {err_opt} >= {err_uni}")
    # Independent PyTorch reference oracle using independent fr_ref (kills BOTH K1 and K2 mutations, P1-8/P1-12!)
    ref = _bridge_decode_pytorch_fallback_v80(
        q_raw, st, q_pos, p_hi_ref, fr_ref.closed_nodes, fr_ref.closed_valid, fr_ref.closed_lo, fr_ref.closed_width,
        fr_ref.closed_bar_x, fr_ref.open_pages, fr_ref.open_valid, local_window=16, use_cross_moment=True,
    )
    outs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for ns in (1, 16, 32):
        r = _require(
            triton_k2_resident_attn_v80(q_sc, st, q_pos, p_hi, fr, n_shards=ns, return_lse=True),
            f"K2 returned None for N_SHARDS={ns}",
        )
        _fail_if(not isinstance(r, tuple), f"K2 did not return (o, lse) tuple for N_SHARDS={ns}")
        outs.append(r)  # type: ignore[arg-type]
    o1, lse1 = outs[0]
    _assert_close_finite(o1, ref["o_out"], 1.0e-4, "K2 output vs independent PyTorch oracle")
    _assert_close_finite(lse1, ref["lse_out"].to(torch.float32), 1.0e-4, "K2 LSE vs independent PyTorch oracle")
    for ns, (o_s, lse_s) in zip((16, 32), outs[1:], strict=True):
        _fail_if(not torch.equal(o1, o_s), f"K2 N_SHARDS={ns} diverged from N_SHARDS=1 (must be bit-identical!)")
        _fail_if(not torch.equal(lse1, lse_s), f"K2 LSE N_SHARDS={ns} diverged from N_SHARDS=1")

    # Rule 6 Layer 4: heterogeneous-budget eager vs CUDAGraph capture+replay parity & telemetry step count!
    clear_decode_cuda_graph_cache_v80()
    cfg_base = dict(
        arm="A7", max_seq_len=160, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        middle_b_open=4, anchor_b_open=4, gate_by_alarm=False, use_resident_k2=True,
        budget_policy=BUDGET_POLICY_OPTIMAL_V80, head_budgets=hb_het.unsqueeze(0), head_b_open_cap=4,
    )
    cfg_eager = BridgeDecodeConfigV80(use_cuda_graph=False, **cfg_base)  # type: ignore[arg-type]
    cfg_graph = BridgeDecodeConfigV80(use_cuda_graph=True, **cfg_base)  # type: ignore[arg-type]
    tel_g = FrontierTelemetryV80.create(num_layers=1, num_heads=h_q, device=dev)
    for step_i in range(2):
        q_s1 = q_raw[:, :, step_i : step_i + 1, :].contiguous()
        o_e = run_incremental_bridge_attn_v80(
            q_s1, st, [t_len - 1], [t_len], layer_idx=0, n_layers=1, config=cfg_eager,
        )
        o_g = run_incremental_bridge_attn_v80(
            q_s1, st, [t_len - 1], [t_len], layer_idx=0, n_layers=1, config=cfg_graph, telemetry=tel_g,
        )
        _assert_close_finite(o_g, o_e, 1.0e-5, f"Heterogeneous eager vs CUDAGraph step {step_i}")
    snap_g = tel_g.snapshot_cpu()
    _fail_if(snap_g["step_count"] != [2], f"CUDAGraph warmup double-counted telemetry: {snap_g['step_count']}")
    _fail_if(snap_g["mean_opened_pages"][0] != [1.0, 4.0, 2.0, 0.0], f"Graph telemetry opened mismatch: {snap_g}")
    clear_decode_cuda_graph_cache_v80()
    return {
        "k2_nshards_1_16_32_bit_identical": True,
        "k2_oracle_parity_pass": True,
        "rule6_heterogeneous_head_budgets_pass": True,
        "rule6_eager_vs_cudagraph_pass": True,
        "m61_strictly_beats_uniform_pass": True,
    }


def _check_fused_r_and_rollback(dev: torch.device) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(2044)
    b_sz, h_q, h_kv, t_new, d_h = 2, 4, 2, 24, 64
    q = torch.randn((b_sz, h_q, t_new, d_h), generator=g, dtype=torch.float32).to(dev)
    k = torch.randn((b_sz, h_kv, t_new, d_h), generator=g, dtype=torch.float32).to(dev)
    v = torch.randn((b_sz, h_kv, t_new, d_h), generator=g, dtype=torch.float32).to(dev)
    ang = torch.randn((b_sz, 1, t_new, d_h), generator=g, dtype=torch.float32).to(dev)
    cos, sin = ang.cos(), ang.sin()
    vm = torch.ones((b_sz, t_new), device=dev, dtype=torch.bool)
    vm[0, :4] = False

    st_r = IncrementalLayerTreeStateV80(
        batch_size=b_sz, num_kv_heads=h_kv, head_dim=d_h, max_seq_len=64, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    q_fused = _require(triton_fused_rope_append_kv_v80(q, k, v, cos, sin, st_r, valid_mask=vm), "Fused R returned None")
    q_ref = apply_rotary_half_fp32_v80(q, cos, sin, out_dtype=q.dtype)
    k_ref = apply_rotary_half_fp32_v80(k, cos, sin, out_dtype=st_r.kv_dtype)
    _assert_close_finite(q_fused, q_ref, 1.0e-5, "Fused R Q RoPE")
    _assert_close_finite(st_r.k_buf[0, :, :20], k_ref[0, :, 4:], 1.0e-5, "Fused R masked K")
    _assert_close_finite(st_r.v_buf[1, :, :24], v[1], 1.0e-6, "Fused R V")

    # Rollback test
    st_rb = IncrementalLayerTreeStateV80(
        batch_size=b_sz, num_kv_heads=h_kv, head_dim=d_h, max_seq_len=64, sink_len=4, page_size=16,
        min_cross_level=1, device=dev, kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
    )
    st_rb.append_tokens(k_ref, v)
    tgt = torch.tensor([18, 22], device=dev, dtype=torch.int64)
    ok_rb = triton_rollback_kv_tree_v80(st_rb, tgt, zero_kv=True, sync_host_lens=[18, 22])
    _fail_if(not ok_rb, "triton_rollback_kv_tree_v80 returned False")
    bad_rb = st_rb.row_lens_t.tolist() != [18, 22] or st_rb.row_leaves_t.tolist() != [0, 1]
    _fail_if(bad_rb, "Rollback lens/leaves mismatch")
    return {"fused_r_parity_pass": True, "rollback_ologt_pass": True}


def _check_bi_mtp_sampling(dev: torch.device) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(2045)
    x = torch.randn((4, 128), generator=g, dtype=torch.float32).to(dev)
    w_lin = torch.randn((64, 128), generator=g, dtype=torch.float32).to(dev)
    w_rms = torch.randn((128,), generator=g, dtype=torch.float32).to(dev)
    y_lin_4 = triton_bi_linear_v80(x, w_lin)
    y_lin_1 = triton_bi_linear_v80(x[:1], w_lin)
    _assert_close_finite(y_lin_4, torch.matmul(x, w_lin.t()), 1.0e-4, "BI Linear oracle")
    _fail_if(not torch.equal(y_lin_4[:1], y_lin_1), "BI Linear B=1 vs B=4 not bit-identical")
    y_rms_4 = triton_bi_rmsnorm_v80(x, w_rms)
    y_rms_1 = triton_bi_rmsnorm_v80(x[:1], w_rms)
    y_rms_ref = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1.0e-6) * w_rms
    _assert_close_finite(y_rms_4, y_rms_ref, 1.0e-4, "BI RMSNorm oracle")
    _fail_if(not torch.equal(y_rms_4[:1], y_rms_1), "BI RMSNorm B=1 vs B=4 not bit-identical")

    u_b = (torch.randn((128, 32), generator=g, dtype=torch.float32) * 0.125).to(dev)
    b_p = (torch.randn((4, 32, 128), generator=g, dtype=torch.float32) * 0.125).to(dev)
    w_lm = (torch.randn((256, 128), generator=g, dtype=torch.float32) * 0.125).to(dev)
    sup = torch.arange(0, 64, device=dev, dtype=torch.int64)
    hp_t, z_t = triton_mtp_sliced_logits_all_v80(x[:2], u_b, b_p, w_lm, sup, use_triton=True)
    # Independent raw-PyTorch MTP oracle (kills full-function zero substitution of triton_mtp_sliced_logits_all_v80!)
    x2 = x[:2]
    low_r = torch.einsum("bd,grd->bgr", x2.to(torch.float64), b_p.to(torch.float64))
    hp_r = (x2.to(torch.float64).unsqueeze(1) + torch.matmul(low_r, u_b.to(torch.float64).t())).to(torch.float32)
    z_r = torch.matmul(hp_r.to(torch.float64), w_lm.index_select(0, sup).to(torch.float64).t()).to(torch.float32)
    _assert_close_finite(hp_t, hp_r, 1.0e-4, "MTP hidden vs independent raw oracle")
    _assert_close_finite(z_t, z_r, 1.0e-3, "MTP sliced logits vs independent raw oracle")

    logits = torch.randn((2, 64), generator=g, dtype=torch.float32).to(dev)
    cfg = SamplingConfigV80(temperature=0.8, top_k=16, top_p=0.9, seed=1234, do_sample=True)
    s_res = triton_sample_next_token_v80(logits, cfg)
    s_ref = _pytorch_sample_next_token_v80(logits, cfg, torch.zeros((2,), device=dev, dtype=torch.int64), None, None)
    _fail_if(
        not torch.equal(s_res.tokens, s_ref.tokens),
        f"Sampling tokens {s_res.tokens.tolist()} != ref {s_ref.tokens.tolist()}",
    )
    p_l = torch.zeros((1, 2, 8), device=dev, dtype=torch.float32)
    q_l = torch.zeros((1, 1, 8), device=dev, dtype=torch.float32)
    draft = torch.zeros((1, 1), device=dev, dtype=torch.int64)
    v_res = triton_spec_verify_sample_v80(
        p_l, draft, q_l, temperature=1.0, seed=42, do_sample=True
    )
    v_ref = _pytorch_spec_verify_sample_v80(
        p_l, draft, q_l, None, torch.zeros((1,), device=dev, dtype=torch.int64),
        temperature=1.0, seed=42, eff_sample=True,
    )
    _fail_if(
        (not torch.equal(v_res.n_emitted, v_ref.n_emitted)) or (not torch.equal(v_res.out_tokens, v_ref.out_tokens)),
        f"Spec verify mismatch: {v_res.out_tokens.tolist()} != ref {v_ref.out_tokens.tolist()}",
    )
    return {
        "bi_exact_pass": True,
        "batch_invariance_ok": True,
        "mtp_sliced_pass": True,
        "sampling_and_verify_pass": True,
    }


@torch.no_grad()
def run_kernel_self_test_v80(device: torch.device | str | None = None) -> dict[str, Any]:
    """Fail-closed Phase 2A resident kernel verification suite (raises ``RuntimeError`` on any mismatch)."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(dev), "passed": False}
    report.update(_check_k1_selftest(dev))
    report.update(_check_k2_selftest(dev))
    report.update(_check_fused_r_and_rollback(dev))
    report.update(_check_bi_mtp_sampling(dev))
    report["passed"] = True
    return report
