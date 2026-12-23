# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive verification suite for Phase 2B <= 2-launch megakernels & rank-r projected moments."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.phase2b_megakernel import (
    L4_VRAM_BYTES_V80,
    Phase2BGraphRunnerV80,
    Phase2BLayerWeightsV80,
    Phase2BMegakernelConfigV80,
    Phase2BQwen2RunnerV80,
    ProjectedDyadicStateV80,
    build_orthonormal_value_basis_v80,
    compute_rope_cos_sin_half_v80,
    compute_rope_slow_jcut_v80,
    dequantize_kv_int8_v80,
    estimate_phase2b_memory_and_roofline_v80,
    eval_lean_m63_closed_cell_v80,
    eval_projected_closed_cell_v80,
    extract_qwen2_layer_weights_v80,
    format_nsys_ncu_audit_commands_v80,
    merge_projected_chan_v80,
    quantize_kv_int8_v80,
    run_phase2b_layer_pytorch_ref_v80,
    run_phase2b_layer_v80,
)


def _make_random_weights(
    d_model: int = 128, d_ff: int = 256, h_q: int = 4, h_kv: int = 2, head_dim: int = 32,
    *, with_bias: bool = True, device: torch.device | None = None, dtype: torch.dtype = torch.float32,
    seed: int = 13,
) -> Phase2BLayerWeightsV80:
    dev = torch.device("cpu") if device is None else device
    g = torch.Generator().manual_seed(seed)
    q_dim, kv_dim = h_q * head_dim, h_kv * head_dim
    sc = 0.05
    b_qkv = (
        (torch.randn((q_dim + 2 * kv_dim,), generator=g) * sc).to(device=dev, dtype=dtype)
        if with_bias
        else None
    )
    return Phase2BLayerWeightsV80(
        rms_attn_w=torch.ones((d_model,), dtype=dtype, device=dev),
        w_qkv=(torch.randn((q_dim + 2 * kv_dim, d_model), generator=g) * sc).to(device=dev, dtype=dtype),
        b_qkv=b_qkv,
        w_o=(torch.randn((d_model, q_dim), generator=g) * sc).to(device=dev, dtype=dtype),
        rms_mlp_w=torch.ones((d_model,), dtype=dtype, device=dev),
        w_gate=(torch.randn((d_ff, d_model), generator=g) * sc).to(device=dev, dtype=dtype),
        w_up=(torch.randn((d_ff, d_model), generator=g) * sc).to(device=dev, dtype=dtype),
        w_down=(torch.randn((d_model, d_ff), generator=g) * sc).to(device=dev, dtype=dtype),
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
    )


def test_phase2b_roofline_and_128k_l4_vram_residency() -> None:
    """Verify exact 4 KiB rank-8 moment compression (16x) and 128K INT8-KV L4 (< 24 GB) residency."""
    # BF16 KV at 128K on Qwen2.5-7B exceeds 24 GB L4 (confirming Astra's finding!), whereas INT8 KV fits cleanly!
    rep_bf16_128k = estimate_phase2b_memory_and_roofline_v80(
        config=Phase2BMegakernelConfigV80(max_seq_len=131072, kv_quant="bf16", rank_r=8, min_cross_level=4),
    )
    rep_int8_128k = estimate_phase2b_memory_and_roofline_v80(
        config=Phase2BMegakernelConfigV80(max_seq_len=131072, kv_quant="int8", rank_r=8, min_cross_level=4),
    )
    rep_bf16_32k = estimate_phase2b_memory_and_roofline_v80(
        config=Phase2BMegakernelConfigV80(max_seq_len=32768, kv_quant="bf16", rank_r=8, min_cross_level=4),
    )
    assert rep_bf16_32k.fits_24gb_l4
    assert not rep_bf16_128k.fits_24gb_l4
    assert rep_int8_128k.fits_24gb_l4 and rep_int8_128k.total_resident_bytes < L4_VRAM_BYTES_V80
    assert rep_bf16_128k.moment_compression_ratio > 15.5
    assert rep_bf16_32k.launches_per_layer == 2 and rep_bf16_32k.total_graph_nodes == 56
    assert rep_bf16_32k.predicted_decode_tok_s_b1 > 18.0


def test_projected_chan_merge_exact_and_residual_certificate_soundness() -> None:
    """Prove R_p == C_p @ U algebraically across all tree heights & ||y_proj - y_full||_2 <= E_g(q)."""
    g = torch.Generator().manual_seed(42)
    b, hkv, d, r, n_tok = 2, 2, 64, 8, 64
    u_dct = build_orthonormal_value_basis_v80(hkv, d, r, dtype=torch.float64)
    eye = torch.eye(r, dtype=torch.float64).unsqueeze(0).expand(hkv, r, r)
    assert torch.allclose(torch.matmul(u_dct.transpose(-1, -2), u_dct), eye, atol=1e-12)

    k = torch.randn((b, hkv, n_tok, d), generator=g, dtype=torch.float64)
    v = torch.randn((b, hkv, n_tok, d), generator=g, dtype=torch.float64)

    # Split [0..32) and [32..64), compute exact full C_L, C_R, C_P and projected Chan merge R_P
    kl, kr = k[:, :, :32, :], k[:, :, 32:, :]
    vl, vr = v[:, :, :32, :], v[:, :, 32:, :]
    kml, kmr, kmp = kl.mean(dim=2), kr.mean(dim=2), k.mean(dim=2)
    vsl, vsr = vl.sum(dim=2), vr.sum(dim=2)
    cl = torch.matmul((kl - kml.unsqueeze(2)).transpose(-1, -2), vl)
    cr = torch.matmul((kr - kmr.unsqueeze(2)).transpose(-1, -2), vr)
    cp = torch.matmul((k - kmp.unsqueeze(2)).transpose(-1, -2), v)

    rl = torch.matmul(cl, u_dct.unsqueeze(0))
    rr = torch.matmul(cr, u_dct.unsqueeze(0))
    rp_chan, _ = merge_projected_chan_v80(rl, rr, vsl, vsr, kml - kmp, kmr - kmp, u_dct)
    rp_exact = torch.matmul(cp, u_dct.unsqueeze(0))
    assert torch.allclose(rp_chan, rp_exact, atol=1e-11, rtol=1e-11)

    # Verify tree state matches exact C_p @ U across 3 levels (page_size=16, min_cross_level=0)
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=0, page_size=16, min_cross_level=0, rank_r=r,
        acc_dtype=torch.float64, proj_dtype=torch.float64,
    )
    st = ProjectedDyadicStateV80(
        batch_size=b, num_kv_heads=hkv, head_dim=d, config=cfg, kv_dtype=torch.float64, u_basis=u_dct
    )
    st.append_tokens(k, v)
    root_nid = st.level_offsets[2]  # covers all 64 tokens (4 leaves -> lvl 2)
    assert torch.allclose(st.r_proj_hi[:, :, root_nid, :, :], rp_exact, atol=1e-11, rtol=1e-11)

    # Soundness of computable residual certificate E_g(q) over 200 random queries!
    q_all = torch.randn((200, b, hkv, d), generator=g, dtype=torch.float64)
    kc_all = k - kmp.unsqueeze(2)
    rad = torch.sqrt((kc_all * kc_all).sum(dim=-1)).amax(dim=-1)
    kmin, kmax = k.amin(dim=2), k.amax(dim=2)
    vmean = v.mean(dim=2)
    rho_root = st.rho_perp[:, :, root_nid]
    s_tot = torch.full((b, hkv), 0.15, dtype=torch.float64)
    for qi in range(200):
        q = q_all[qi]
        lo = (q * torch.where(q >= 0, kmin, kmax)).sum(dim=-1)
        hi = (q * torch.where(q >= 0, kmax, kmin)).sum(dim=-1)
        w = (hi - lo).clamp_min(0.0)
        y_proj, err_cert, _ = eval_projected_closed_cell_v80(
            q, rp_exact, u_dct.unsqueeze(0).expand(b, -1, -1, -1), vmean, s_tot, w, rad, rho_root
        )
        y_full = vmean + s_tot.unsqueeze(-1) * torch.matmul(q.unsqueeze(-2), cp).squeeze(-2)
        true_err = torch.sqrt(((y_proj - y_full) ** 2).sum(dim=-1))
        assert bool((true_err <= err_cert.to(torch.float64) + 1e-12).all().item())

    # Exact zero error when V lies strictly inside span(U)!
    v_coeff = torch.randn((b, hkv, n_tok, r), generator=g, dtype=torch.float64)
    v_in_u = torch.matmul(v_coeff, u_dct.transpose(-1, -2).unsqueeze(0))
    st_exact = ProjectedDyadicStateV80(
        batch_size=b, num_kv_heads=hkv, head_dim=d, config=cfg, kv_dtype=torch.float64, u_basis=u_dct
    )
    st_exact.append_tokens(k, v_in_u)
    assert float(st_exact.rho_perp[:, :, root_nid].abs().max().item()) < 1e-12


def test_phase2b_int8_kv_roundtrip_and_layer_parity_exact_vs_sparse() -> None:
    """Verify INT8 KV quantization, exact T <= T_cross fast-path, --force-sparse, and Qwen2 weight packing."""
    g = torch.Generator().manual_seed(99)
    x_q = torch.randn((2, 4, 128, 64), generator=g)
    qi8, sc = quantize_kv_int8_v80(x_q)
    x_rec = dequantize_kv_int8_v80(qi8, sc)
    rel_err = (x_q - x_rec).abs().mean() / x_q.abs().mean()
    assert float(rel_err.item()) < 0.01

    w = _make_random_weights(d_model=64, d_ff=128, h_q=4, h_kv=2, head_dim=16, with_bias=True)
    # Test Qwen2 layer weight extraction helper
    q_dim, kv_dim = w.q_dim, w.kv_dim
    fake_dec = SimpleNamespace(
        input_layernorm=SimpleNamespace(weight=w.rms_attn_w),
        post_attention_layernorm=SimpleNamespace(weight=w.rms_mlp_w),
        self_attn=SimpleNamespace(
            q_proj=SimpleNamespace(weight=w.w_qkv[:q_dim], bias=w.b_qkv[:q_dim] if w.b_qkv is not None else None),
            k_proj=SimpleNamespace(
                weight=w.w_qkv[q_dim : q_dim + kv_dim],
                bias=w.b_qkv[q_dim : q_dim + kv_dim] if w.b_qkv is not None else None,
            ),
            v_proj=SimpleNamespace(
                weight=w.w_qkv[q_dim + kv_dim :],
                bias=w.b_qkv[q_dim + kv_dim :] if w.b_qkv is not None else None,
            ),
            o_proj=SimpleNamespace(weight=w.w_o),
        ),
        mlp=SimpleNamespace(
            gate_proj=SimpleNamespace(weight=w.w_gate),
            up_proj=SimpleNamespace(weight=w.w_up),
            down_proj=SimpleNamespace(weight=w.w_down),
        ),
    )
    w_ext = extract_qwen2_layer_weights_v80(fake_dec, num_q_heads=4, num_kv_heads=2, head_dim=16)
    assert torch.equal(w_ext.w_qkv, w.w_qkv) and w_ext.b_qkv is not None and w.b_qkv is not None
    assert torch.equal(w_ext.b_qkv, w.b_qkv)

    # Compare exact T <= T_cross vs --force-sparse on 96-token prompt + 4 decode steps
    cfg_ex = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        rank_r=8, t_cross=2048, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    cfg_sp = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        rank_r=8, t_cross=2048, force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st_ex = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_ex, kv_dtype=torch.float32)
    st_sp = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_sp, kv_dtype=torch.float32)
    x_pf = torch.randn((1, 80, 64), generator=g)
    cos_pf, sin_pf = compute_rope_cos_sin_half_v80(torch.arange(80), 16)
    y_ex = run_phase2b_layer_v80(x_pf, w, st_ex, cos_pf, sin_pf, cfg_ex)
    y_sp = run_phase2b_layer_v80(x_pf, w, st_sp, cos_pf, sin_pf, cfg_sp)
    assert torch.isfinite(y_ex).all() and torch.isfinite(y_sp).all()
    assert (y_ex - y_sp).abs().max().item() < 1e-2

    # Multi-layer graph runner (CPU fallback path + decode steps)
    runner = Phase2BGraphRunnerV80([w], [st_ex], cfg_ex)
    assert runner.launches_per_layer == 2 and runner.total_graph_nodes == 2
    x_d = torch.randn((1, 1, 64), generator=g)
    c_d, s_d = compute_rope_cos_sin_half_v80(torch.tensor([80]), 16)
    y_d = runner.step(x_d, c_d, s_d)
    assert y_d.shape == (1, 1, 64) and torch.isfinite(y_d).all() and st_ex.host_row_lens == [81]


def test_phase2b_fakecuda_4dtype_zero_traps_and_config_errors() -> None:
    """Verify 0 FakeTensorMode traps across BF16/FP16/FP32/FP64 and fail-closed config validation."""
    with pytest.raises(ValueError, match="kv_quant"):
        Phase2BMegakernelConfigV80(kv_quant="fp4").validate()
    with pytest.raises(ValueError, match="max_regs"):
        Phase2BMegakernelConfigV80(max_regs=16).validate()
    with pytest.raises(ValueError, match="rank_r"):
        Phase2BMegakernelConfigV80(rank_r=0).validate()

    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode():
            dev = torch.device("cuda")
            acc = torch.float64 if dt == torch.float64 else torch.float32
            cfg = Phase2BMegakernelConfigV80(
                max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
                rank_r=4, acc_dtype=acc, proj_dtype=acc, use_cuda_megakernel=True, use_cuda_graph=True,
            )
            st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=16, config=cfg, device=dev, kv_dtype=dt)
            w = Phase2BLayerWeightsV80(
                rms_attn_w=torch.ones((32,), device=dev, dtype=dt),
                w_qkv=torch.zeros((96, 32), device=dev, dtype=dt),
                b_qkv=None,
                w_o=torch.zeros((32, 32), device=dev, dtype=dt),
                rms_mlp_w=torch.ones((32,), device=dev, dtype=dt),
                w_gate=torch.zeros((64, 32), device=dev, dtype=dt),
                w_up=torch.zeros((64, 32), device=dev, dtype=dt),
                w_down=torch.zeros((32, 64), device=dev, dtype=dt),
                num_q_heads=2, num_kv_heads=2, head_dim=16,
            )
            x = torch.zeros((1, 4, 32), device=dev, dtype=dt)
            c, s = compute_rope_cos_sin_half_v80(torch.arange(4, device=dev), 16)
            y = run_phase2b_layer_v80(x, w, st, c, s, cfg)
            assert y.shape == (1, 4, 32) and y.dtype == dt and y.device.type == "cuda"

            # Also trace force_sparse=True (Lean #63 + top-down beam>=4) under FakeCUDA -> 0 traps!
            cfg_sp = Phase2BMegakernelConfigV80(
                max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
                b_open=2, beam_width=4, rank_r=4, force_sparse=True, acc_dtype=acc, proj_dtype=acc,
                use_cuda_megakernel=False, use_cuda_graph=False,
            )
            st_sp = ProjectedDyadicStateV80(
                batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_sp, device=dev, kv_dtype=dt
            )
            x_sp = torch.zeros((1, 68, 32), device=dev, dtype=dt)
            c_sp, s_sp = compute_rope_cos_sin_half_v80(torch.arange(68, device=dev), 16)
            hbo_fk = torch.tensor([0, 2], device=dev, dtype=torch.int32)
            y_sp = run_phase2b_layer_v80(x_sp, w, st_sp, c_sp, s_sp, cfg_sp, head_b_open=hbo_fk)
            assert y_sp.shape == (1, 68, 32) and y_sp.dtype == dt and y_sp.device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Physical CUDA GPU required for cooperative megakernel test")
def test_phase2b_cuda_cooperative_megakernel_and_cudagraph_parity() -> None:
    """Live CUDA: compile Launch A + Launch B (<=80 regs, 0 spills, 0 .f64), verify parity & CUDAGraph."""
    dev = torch.device("cuda")
    w = _make_random_weights(d_model=256, d_ff=512, h_q=4, h_kv=2, head_dim=64, device=dev, dtype=torch.bfloat16)
    cfg_cu = Phase2BMegakernelConfigV80(
        max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        rank_r=8, t_cross=2048, force_sparse=False, max_regs=80, use_cuda_megakernel=True, use_cuda_graph=True,
    )
    cfg_ref = Phase2BMegakernelConfigV80(
        max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        rank_r=8, t_cross=2048, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st_cu = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=2, head_dim=64, config=cfg_cu, device=dev, kv_dtype=torch.bfloat16
    )
    st_ref = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=2, head_dim=64, config=cfg_ref, device=dev, kv_dtype=torch.bfloat16
    )

    g = torch.Generator().manual_seed(7)
    x_pf = torch.randn((1, 16, 256), generator=g).to(device=dev, dtype=torch.bfloat16)
    c_pf, s_pf = compute_rope_cos_sin_half_v80(torch.arange(16, device=dev), 64)
    y_cu = run_phase2b_layer_v80(x_pf, w, st_cu, c_pf, s_pf, cfg_cu)
    y_ref = run_phase2b_layer_pytorch_ref_v80(x_pf, w, st_ref, c_pf, s_pf, cfg_ref)
    assert torch.allclose(y_cu.float(), y_ref.float(), atol=5e-2, rtol=5e-2)

    # Full-model CUDAGraph capture & replay (2 cooperative kernel nodes/layer!)
    runner = Phase2BGraphRunnerV80([w], [st_cu], cfg_cu)
    for step_i in range(4):
        xd = torch.randn((1, 1, 256), generator=g).to(device=dev, dtype=torch.bfloat16)
        cd, sd = compute_rope_cos_sin_half_v80(torch.tensor([16 + step_i], device=dev), 64)
        yd_cu = runner.step(xd, cd, sd)
        yd_ref = run_phase2b_layer_pytorch_ref_v80(xd, w, st_ref, cd, sd, cfg_ref)
        assert torch.allclose(yd_cu.float(), yd_ref.float(), atol=5e-2, rtol=5e-2)


def test_phase2b_qwen2_full_model_exact_parity() -> None:
    """Verify Phase2BQwen2RunnerV80 matches exact Qwen2 forward & greedy decode (zero-TF & full-TF!)."""
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

    syn_cfg = MiniQwen2ConfigV80(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_theta=1_000_000.0,
    )
    model = build_mini_qwen2_v80(syn_cfg, seed=123).eval()
    g = torch.Generator().manual_seed(123)
    prompt = torch.randint(0, 256, (1, 24), generator=g, dtype=torch.int64)
    p2b_cfg = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=8, t_cross=2048, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    runner = Phase2BQwen2RunnerV80(model, p2b_cfg, batch_size=1)
    rep = runner.roofline_report()
    assert rep["launches_per_layer"] == 2 and rep["total_graph_nodes"] == 4
    cmds = format_nsys_ncu_audit_commands_v80(context_len=2048, kv_quant="bf16")
    assert "nsys profile --cuda-graph-trace=node" in cmds["nsys_graph_nodes"]

    res = runner.generate_greedy(prompt, max_new_tokens=6, prefill_chunk_size=16)
    gen_p2b = res["generated_ids"]
    cur = prompt.clone()
    ref_toks: list[int] = []
    with torch.no_grad():
        for _ in range(6):
            logits = model(input_ids=cur).logits[:, -1, :]
            nxt = int(logits.argmax(dim=-1).item())
            ref_toks.append(nxt)
            cur = torch.cat((cur, torch.tensor([[nxt]], dtype=torch.int64)), dim=1)
    assert gen_p2b[0].tolist() == ref_toks, f"Phase 2B {gen_p2b[0].tolist()} != ref {ref_toks}"


def test_phase2b_lean_m63_closed_cell_radial_clip_and_beam4_opening() -> None:
    """Verify Lean #63 zero-slack m_cert, beta_u convex tilt, non-expansive radial clip, & beam>=4 needle recall."""
    from chord_v80.phase2b_megakernel.megakernel_ops import _sparse_projected_attn_ref_v80

    g = torch.Generator().manual_seed(63)
    d, r = 32, 8
    u = build_orthonormal_value_basis_v80(1, d, r, dtype=torch.float64)[0]  # [D, r]

    # 1. Zero slack on wide cells (w > 1.0) & exact 0.0625*w^2 narrow boost (w <= 1.0), plus radial clip Pi_{M_u}
    q = torch.randn((3, d), generator=g, dtype=torch.float64)
    r_proj = torch.randn((3, d, r), generator=g, dtype=torch.float64) * 50.0  # force large tilt to exercise Pi_{M_u}!
    v_mean = torch.randn((3, d), generator=g, dtype=torch.float64) * 0.2
    cnt_g = torch.tensor([64.0, 64.0, 64.0], dtype=torch.float64)
    lo_x = torch.tensor([-20.0, -500.0, -0.4], dtype=torch.float64)
    bar_x = torch.tensor([1.5, 2.0, 0.2], dtype=torch.float64)
    width = torch.tensor([40.0, 700.0, 0.8], dtype=torch.float64)
    radius = torch.tensor([1.0, 1.0, 0.5], dtype=torch.float64)
    rho_perp = torch.zeros((3,), dtype=torch.float64)  # exact in span(U) -> err_cert == 0 <= thresh
    m_u = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    u_exp = u.unsqueeze(0).expand(3, -1, -1)

    m_cert, o_cell, use_proj = eval_lean_m63_closed_cell_v80(
        q, r_proj, u_exp, v_mean, cnt_g, lo_x, bar_x, width, radius, rho_perp, m_u, proj_err_thresh=0.10
    )
    # Wide cells (indices 0, 1): strictly 0.0 slack! Narrow cell (index 2): exact 0.0625 * w^2 boost!
    assert torch.allclose(m_cert[:2], bar_x[:2], atol=1e-12)
    assert torch.allclose(m_cert[2], bar_x[2] + 0.0625 * (0.8**2), atol=1e-12)
    # Projected R_g remains ACTIVE even at w = 700 (no w <= 2.0 kill switch!)
    assert bool(use_proj.all().item())
    # Radial ball clip guarantees ||o_cell||_2 <= M_u AND is non-expansive to every convex target ||z||_2 <= M_u!
    o_norms = torch.sqrt((o_cell * o_cell).sum(dim=-1))
    assert bool((o_norms <= m_u + 1e-12).all().item())
    a_raw = (bar_x - lo_x).clamp_min(0.0)
    a_dual = (cnt_g - 1.0).clamp_min(0.0) * (width - a_raw).clamp_min(0.0)
    a_eff = torch.minimum(a_raw, a_dual)
    beta_64 = 1.0 / ((64.0 / 63.0) * a_eff).clamp_min(1.0)
    beta_63 = 1.0 / (2.0 * a_eff).clamp_min(1.0)
    assert torch.allclose(beta_64[:2] / beta_63[:2], torch.full((2,), 63.0 / 32.0, dtype=torch.float64), atol=1e-12)
    s_tot = beta_64 / cnt_g
    qr = torch.matmul(q.unsqueeze(-2), r_proj)
    o_unclipped = v_mean + s_tot.unsqueeze(-1) * torch.matmul(qr, u_exp.transpose(-1, -2)).squeeze(-2)
    for _ in range(10):
        z = torch.randn((3, d), generator=g, dtype=torch.float64)
        z = z / torch.sqrt((z * z).sum(dim=-1, keepdim=True)).clamp_min(1e-12) * 0.9
        d_clip = torch.sqrt(((o_cell - z) ** 2).sum(dim=-1))
        d_raw = torch.sqrt(((o_unclipped - z) ** 2).sum(dim=-1))
        assert bool((d_clip <= d_raw + 1e-12).all().item())

    # 2. Exact v_norm_max merge + beam>=4 needle opening in _sparse_projected_attn_ref_v80
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        b_open=2, beam_width=4, rank_r=4, force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg, kv_dtype=torch.float32)
    k = torch.randn((1, 1, 164, 16), generator=g, dtype=torch.float32) * 0.1
    v = torch.randn((1, 1, 164, 16), generator=g, dtype=torch.float32) * 0.1
    # Inject a strong needle at token 52 (page 3, deep in remote history!)
    needle_k = torch.zeros((16,), dtype=torch.float32)
    needle_k[0] = 12.0
    needle_v = torch.zeros((16,), dtype=torch.float32)
    needle_v[3] = 5.0
    k[0, 0, 52] = needle_k
    v[0, 0, 52] = needle_v
    st.append_tokens(k, v)
    # Verify exact v_norm_max merge at level 2 (tokens 4..68 -> includes token 52 with norm 5.0!)
    assert abs(float(st.v_norm_max[0, 0, st.level_offsets[2]].item()) - 5.0) < 1e-5

    q_needle = torch.zeros((1, 1, 1, 16), dtype=torch.float32)
    q_needle[0, 0, 0, 0] = 4.0  # scaled query aligning with needle_k -> dot = 48.0 >> distractors!
    out_sp = _sparse_projected_attn_ref_v80(q_needle, k, v, st, old_len=163, new_len=164, config=cfg, g_rep=1)
    assert abs(float(out_sp[0, 0, 0, 3].item()) - 5.0) < 1e-3, f"Beam>=4 missed needle! got {out_sp[0, 0, 0]}"

    # 3. Verify Phase2BGraphRunnerV80 pins _ping/_pong & in-place Rule 6 set_head_b_open (0 reallocation!)
    w_tiny = _make_random_weights(d_model=32, d_ff=64, h_q=2, h_kv=1, head_dim=16)
    gr = Phase2BGraphRunnerV80([w_tiny], [st], cfg, head_b_open=torch.tensor([0, 2], dtype=torch.int32))
    assert hasattr(gr, "_ping") and hasattr(gr, "_pong") and gr._ping is None and gr._pong is None
    ptr_before = int(gr.head_b_open_per_layer[0].data_ptr())
    gr.set_head_b_open(0, [3, 1])
    assert int(gr.head_b_open_per_layer[0].data_ptr()) == ptr_before
    assert gr.head_b_open_per_layer[0].tolist() == [3, 1]
    gr.set_all_head_b_open([[0, 4]])
    assert int(gr.head_b_open_per_layer[0].data_ptr()) == ptr_before
    assert gr.head_b_open_per_layer[0].tolist() == [0, 4]

    # 4. Heterogeneous Rule 6 per-head opening: head 0 (b_open=0) stays closed, head 1 (b_open=2) recalls needle!
    q_het = q_needle.expand(1, 2, 1, 16).contiguous()
    hbo_het = torch.tensor([0, 2], dtype=torch.int32)
    out_het = _sparse_projected_attn_ref_v80(
        q_het, k, v, st, old_len=163, new_len=164, config=cfg, g_rep=2, head_b_open=hbo_het
    )
    assert abs(float(out_het[0, 1, 0, 3].item()) - 5.0) < 1e-3, f"Head 1 (b_open=2) missed needle: {out_het[0, 1, 0]}"
    assert abs(float(out_het[0, 0, 0, 3].item())) < 1.0, "Head 0 (b_open=0) unexpectedly opened needle!"

    # 5. Exact #2474 B5 INT8 BF16-outward-rounding witness (D=64, scales 515/4096 vs 517/4096)
    cfg_b5 = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=0, local_window=16, page_size=16, min_cross_level=0,
        rank_r=8, kv_quant="int8", use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st_b5 = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=64, config=cfg_b5, kv_dtype=torch.bfloat16)
    k_b5 = torch.zeros((1, 1, 16, 64), dtype=torch.float32)
    v_b5 = torch.zeros((1, 1, 16, 64), dtype=torch.float32)
    s_lo, s_hi = 515.0 / 4096.0, 517.0 / 4096.0
    k_b5[0, 0, :8, :32] = 64.0 * s_lo
    k_b5[0, 0, :8, 63] = 127.0 * s_lo
    k_b5[0, 0, 8:, :32] = 64.0 * s_hi
    k_b5[0, 0, 8:, 63] = 127.0 * s_hi
    v_b5[0, 0, :8, 32] = -1.0
    v_b5[0, 0, 8:, 32] = 1.0
    st_b5.append_tokens(k_b5, v_b5)
    k_deq, v_deq = st_b5.read_kv_slice(0, 16, dtype=torch.float32)
    kmn_f = st_b5.k_min[0, 0, 0].to(torch.float32)
    kmx_f = st_b5.k_max[0, 0, 0].to(torch.float32)
    assert bool((kmn_f <= k_deq[0, 0].amin(dim=0)).all().item())
    assert bool((kmx_f >= k_deq[0, 0].amax(dim=0)).all().item())
    q_b5 = torch.zeros((64,), dtype=torch.float32)
    q_b5[:32] = 2.0
    sc_true = torch.matmul(k_deq[0, 0], q_b5)
    bar_x = float((q_b5 * st_b5.k_mean[0, 0, 0]).sum().item())
    lo_x = float((q_b5 * torch.where(q_b5 >= 0, kmn_f, kmx_f)).sum().item())
    hi_x = float((q_b5 * torch.where(q_b5 >= 0, kmx_f, kmn_f)).sum().item())
    assert lo_x <= float(sc_true.min().item()) + 1e-4 and hi_x >= float(sc_true.max().item()) - 1e-4
    assert (hi_x - lo_x) > 0.0
    beta_b5 = 1.0 / max(1.0, 2.0 * max(bar_x - lo_x, 0.0))
    w_implied = 1.0 + beta_b5 * (sc_true - bar_x)
    assert bool((w_implied >= 0.5 - 1e-5).all().item())

    # 5b. Higham FP32 dot-reduction margin closes #2485 B5-part-2 (±1143 + 3/65536 cancellation -> w_g > 0!)
    q_c = torch.zeros((1, 64), dtype=torch.float32)
    q_c[0, 0], q_c[0, 1], q_c[0, 2] = 1.0, -1.0, 1.0
    kmn_c = torch.zeros((1, 64), dtype=torch.float32)
    kmx_c = torch.zeros((1, 64), dtype=torch.float32)
    kmn_c[0, 0], kmn_c[0, 1], kmn_c[0, 2] = 1143.0, 1143.0, -3.0 / 65536.0
    kmx_c[0, 0], kmx_c[0, 1], kmx_c[0, 2] = 1143.0, 1143.0, 3.0 / 65536.0
    abs_c = (q_c.abs() * torch.maximum(kmn_c.abs(), kmx_c.abs())).sum(dim=-1)
    eps_c = (float(64 + 2) * 1.1920929e-7) * abs_c
    lo_c = (q_c * torch.where(q_c >= 0.0, kmn_c, kmx_c)).sum(dim=-1) - eps_c
    hi_c = (q_c * torch.where(q_c >= 0.0, kmx_c, kmn_c)).sum(dim=-1) + eps_c
    assert float((hi_c - lo_c).item()) > 1.0e-2, f"Higham margin failed to prevent FP32 cancellation: {hi_c - lo_c}"

    # 6. 128K INT8-KV L4 residency (< 21.5 GiB) + release_source_qkv=True exact greedy parity
    rep_128k = estimate_phase2b_memory_and_roofline_v80(
        config=Phase2BMegakernelConfigV80(max_seq_len=131072, kv_quant="int8", rank_r=8, min_cross_level=4),
    )
    assert rep_128k.total_resident_bytes < int(21.5 * (1024**3))
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

    m_rel = build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        ),
        seed=77,
    ).eval()
    p_rel = torch.randint(0, 128, (1, 16), generator=g, dtype=torch.int64)
    with torch.no_grad():
        ref_nxt = int(m_rel(input_ids=p_rel).logits[0, -1].argmax().item())
    r_rel = Phase2BQwen2RunnerV80(
        m_rel,
        Phase2BMegakernelConfigV80(
            max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
            rank_r=4, t_cross=2048, use_cuda_megakernel=False, use_cuda_graph=False,
        ),
        release_source_qkv=True,
    )
    assert m_rel.model.layers[0].self_attn.q_proj.weight.numel() == 0
    assert int(r_rel.generate_greedy(p_rel, max_new_tokens=1)["generated_ids"][0, 0].item()) == ref_nxt

    # 7. Lean #64 Rule 7 (0 -> 1M) & #2510 Model-Agnostic Universal Spectrum + protected64 survival witness!
    assert [compute_rope_slow_jcut_v80(128, 16, lv, rope_theta=1_000_000.0) for lv in (0, 6, 7, 8, 15, 16)] == [
        11, 31, 34, 37, 59, 63,
    ]
    assert compute_rope_slow_jcut_v80(128, 16, 16, rope_theta=10_000.0) == 0  # all planes spun -> cleanly disabled!

    # Construct 8 remote pages (4 level-1 pairs); pairs 0, 1, 2 have giant spun-band AABB outliers (+/-50 on j=0),
    # while pair 3 (page 6, tok 104) holds the true slow-band needle (j=15 -> dims 15, 31)!
    # With beam_width=2, b_open=2 -> k_sel=2 at lvl=1: pure full-AABB picks pairs 0 & 1 and PRUNES pair 3,
    # whereas Lean #64 k_low=1 protects pair 3 and recalls exact needle value 5.0!
    cfg_p64 = Phase2BMegakernelConfigV80(
        max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        b_open=2, beam_width=2, rank_r=4, rope_theta=100.0, force_sparse=True,
        use_cuda_megakernel=False, use_cuda_graph=False,
    )
    assert compute_rope_slow_jcut_v80(32, 16, 1, rope_theta=100.0) > 0
    st_p64 = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=32, config=cfg_p64, kv_dtype=torch.float32)
    k_p64 = torch.zeros((1, 1, 164, 32), dtype=torch.float32)
    v_p64 = torch.zeros((1, 1, 164, 32), dtype=torch.float32)
    # Spun-band distractors on pairs 0, 1, 2 (tokens 4..100): +/-50 on j=0 (dims 0 & 16), zero on slow band!
    for pg_i in range(6):
        t0 = 4 + pg_i * 16
        k_p64[0, 0, t0 : t0 + 8, 0] = 50.0
        k_p64[0, 0, t0 + 8 : t0 + 16, 0] = -50.0
        k_p64[0, 0, t0 : t0 + 8, 16] = -50.0
        k_p64[0, 0, t0 + 8 : t0 + 16, 16] = 50.0
    # True semantic needle on pair 3 (page 6, tok 104): slow plane j=15 (dims 15 & 31) with value 5.0!
    k_p64[0, 0, 104, 15] = 8.0
    k_p64[0, 0, 104, 31] = 8.0
    v_p64[0, 0, 104, 7] = 5.0
    st_p64.append_tokens(k_p64, v_p64)
    # Query aligns on BOTH spun j=0 (small weight 0.5 -> distractor AABB ub = 50 >> 16, true dot = 0 on cancel!)
    # AND slow j=15 (weight 2.0 -> needle dot = 32.0 >> distractor 25.0!)
    q_p64 = torch.zeros((1, 1, 1, 32), dtype=torch.float32)
    q_p64[0, 0, 0, 0], q_p64[0, 0, 0, 16] = 0.5, 0.5
    q_p64[0, 0, 0, 15], q_p64[0, 0, 0, 31] = 2.0, 2.0
    out_p64 = _sparse_projected_attn_ref_v80(
        q_p64, k_p64, v_p64, st_p64, old_len=163, new_len=164, config=cfg_p64, g_rep=1
    )
    v7 = float(out_p64[0, 0, 0, 7].item())
    assert abs(v7 - 5.0) < 1e-2, f"protected64 missed slow-band needle: {v7}"

    # 7b. #2510 Partial-RoPE (partial_rotary_factor=0.25, theta=1e4) non-rotary tail needle survival!
    cfg_prf = Phase2BMegakernelConfigV80(
        max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
        b_open=2, beam_width=2, rank_r=4, rope_theta=10_000.0, partial_rotary_factor=0.25,
        force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st_prf = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=32, config=cfg_prf, kv_dtype=torch.float32)
    assert bool(st_prf.level_slow_active_bool.all()) and bool(st_prf.level_slow_mask_bool[:, 8:].all())
    st_prf.append_tokens(k_p64, v_p64)
    out_prf = _sparse_projected_attn_ref_v80(
        q_p64, k_p64, v_p64, st_prf, old_len=163, new_len=164, config=cfg_prf, g_rep=1
    )
    assert abs(float(out_prf[0, 0, 0, 7].item()) - 5.0) < 1e-2

    # 7c. #2532 Direct HF rotary_emb delegation (preserves YaRN attention_scaling & custom inv_freq!)
    class _FakeYaRNRotaryV80(torch.nn.Module):
        def __init__(self, inv_freq: torch.Tensor, attn_scale: float) -> None:
            super().__init__()
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.attention_scaling = float(attn_scale)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.reshape(1, 1, -1)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos() * self.attention_scaling, emb.sin() * self.attention_scaling

    m_yarn = build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        ),
        seed=88,
    ).eval()
    m_yarn.model.rotary_emb = _FakeYaRNRotaryV80(torch.tensor([0.5, 0.1, 1.0e-3, 1.0e-6]), attn_scale=1.1386)
    r_yarn = Phase2BQwen2RunnerV80(
        m_yarn,
        Phase2BMegakernelConfigV80(
            max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
            rank_r=4, use_cuda_megakernel=False, use_cuda_graph=False,
        ),
    )
    c_y, s_y = r_yarn.compute_rope_half(torch.zeros((1, 2, 32)), torch.tensor([[0, 5]], dtype=torch.int64))
    exp_s = float(torch.sin(torch.tensor(2.5)).item()) * 1.1386
    assert abs(float(c_y[0, 0].item()) - 1.1386) < 1.0e-5 and abs(float(s_y[1, 0].item()) - exp_s) < 1.0e-5
    assert bool(r_yarn.states[0].level_slow_mask_bool[0, 3]) and not bool(r_yarn.states[0].level_slow_mask_bool[0, 0])

    # 7d. #2562 build_passkey_prompt_ids_v80 exact length & depth placement across 0.0..0.95 (fail-closed out-of-range)
    from types import SimpleNamespace

    from chord_v80.phase2b_megakernel.bench_l4 import build_passkey_prompt_ids_v80

    def _mock_tok(text: str, add_special_tokens: bool = True) -> SimpleNamespace:
        toks = [100 + (i % 50) for i, _ in enumerate(text.split())]
        if "748291" in text:
            toks = [999, 748, 291]
        return SimpleNamespace(input_ids=([1] + toks) if add_special_tokens else toks)

    prev_pos = -1
    for d_f in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
        p_ids, n_pos = build_passkey_prompt_ids_v80(_mock_tok, 1024, needle_depth=d_f)
        assert tuple(p_ids.shape) == (1, 1024)
        assert p_ids[0, n_pos : n_pos + 3].tolist() == [999, 748, 291]
        assert n_pos > prev_pos
        prev_pos = n_pos
    with pytest.raises(ValueError):
        build_passkey_prompt_ids_v80(_mock_tok, 1024, needle_depth=0.99)
