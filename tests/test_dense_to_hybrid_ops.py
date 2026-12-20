# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for anatomy, design_d, design_d_cal, and archive_split."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from chord_v80.dense_to_hybrid import (
    GroupRoutingSpecV80,
    _fixed_rank_direction_transform,
    adaptive_bounded_archive_attention_v80,
    calibrate_design_d_rank_p_group_v80,
    design_d_rank_p_attention_v80,
    gpu_attention_anatomy_probe_v80,
    intra_layer_group_split_attention_v80,
    make_default_design_d_params_v80,
    select_design_d_params_for_grid_v80,
    wy_fused_physical_delta_step_v80,
)


def test_anatomy_probe_all_branches() -> None:
    torch.manual_seed(23)
    dev = torch.device("cpu")
    q = torch.randn((2, 16, 4, 8), dtype=torch.float64, device=dev)
    k = torch.randn((2, 16, 2, 8), dtype=torch.float64, device=dev)
    docs = torch.cat([torch.zeros((2, 8), dtype=torch.int64), torch.ones((2, 8), dtype=torch.int64)], dim=1)
    ans = torch.zeros((2, 16), dtype=torch.bool)
    ans[:, 2] = True
    dist = torch.zeros((2, 16), dtype=torch.bool)
    dist[:, 3] = True
    ind = torch.zeros((2, 16), dtype=torch.bool)
    ind[:, 4] = True
    ind_c = torch.zeros((2, 16), dtype=torch.bool)
    ind_c[:, 5] = True
    qm = torch.ones((2, 16), dtype=torch.bool)

    rep = gpu_attention_anatomy_probe_v80(
        q,
        k,
        windows=(4, 8),
        sink_tokens=2,
        doc_ids=docs,
        answer_source_mask=ans,
        distractor_mask=dist,
        induction_mask=ind,
        induction_control_mask=ind_c,
        query_mask=qm,
        query_tile=6,
        key_tile=6,
    )
    assert torch.allclose(rep.local_mass + rep.sink_mass + rep.remote_mass, torch.ones_like(rep.local_mass))

    # Without induction_control_mask + t_len=1
    rep_no_ctrl = gpu_attention_anatomy_probe_v80(q[:, :1], k[:, :1], windows=(2,), sink_tokens=1)
    assert rep_no_ctrl.local_mass.shape == (2, 2, 1)

    with pytest.raises(ValueError, match="4D"):
        gpu_attention_anatomy_probe_v80(q[0], k)
    with pytest.raises(ValueError, match="Incompatible q/k"):
        gpu_attention_anatomy_probe_v80(q, k[:, :, :1, :4])
    with pytest.raises(ValueError, match="Device mismatch"):
        gpu_attention_anatomy_probe_v80(q, k.to("meta"))
    with pytest.raises(ValueError, match="windows must be nonempty"):
        gpu_attention_anatomy_probe_v80(q, k, windows=())
    with pytest.raises(ValueError, match="answer_source_mask"):
        gpu_attention_anatomy_probe_v80(q, k, answer_source_mask=torch.zeros((1, 16), dtype=torch.bool))
    with pytest.raises(ValueError, match="distractor_mask"):
        gpu_attention_anatomy_probe_v80(q, k, distractor_mask=torch.zeros((1, 16), dtype=torch.bool))
    with pytest.raises(ValueError, match="induction_mask"):
        gpu_attention_anatomy_probe_v80(q, k, induction_mask=torch.zeros((1, 16), dtype=torch.bool))
    with pytest.raises(ValueError, match="induction_control_mask"):
        gpu_attention_anatomy_probe_v80(q, k, induction_control_mask=torch.zeros((1, 16), dtype=torch.bool))
    with pytest.raises(ValueError, match="query_mask"):
        gpu_attention_anatomy_probe_v80(q, k, query_mask=torch.zeros((1, 16), dtype=torch.bool))


def test_design_d_transforms_wy_and_attention_all_branches() -> None:
    torch.manual_seed(29)
    dev = torch.device("cpu")

    # _fixed_rank_direction_transform: p=0, p=1 (d=1, even, odd), p=2 (d=1, even, odd), invalid p
    for d in (1, 4, 5):
        x = torch.randn((2, d), dtype=torch.float64)
        assert torch.equal(_fixed_rank_direction_transform(x, 0), x)
        r1 = _fixed_rank_direction_transform(x, 1)
        r2 = _fixed_rank_direction_transform(x, 2)
        assert torch.allclose(r1.norm(dim=-1), x.norm(dim=-1))
        assert torch.allclose(r2.norm(dim=-1), x.norm(dim=-1))
    with pytest.raises(ValueError, match="Unsupported rank transform"):
        _fixed_rank_direction_transform(torch.ones((1, 4)), 3)

    # wy_fused_physical_delta_step_v80: P=1, 2, 3 (FP32 & FP64) + invalid P=4
    for p_rank in (1, 2, 3):
        x_s = torch.randn((1, 2, 5, 4), dtype=torch.float64)
        ks = torch.randn((1, 2, p_rank, 4), dtype=torch.float64)
        ks = ks / ks.norm(dim=-1, keepdim=True)
        vs = torch.randn((1, 2, p_rank, 5), dtype=torch.float64)
        bs = torch.full((1, 2, p_rank), 0.4, dtype=torch.float64)
        s_wy = wy_fused_physical_delta_step_v80(x_s, ks, vs, bs)
        s_seq = x_s.clone()
        for pi in range(p_rank):
            kp, vp, bp = ks[..., pi, :], vs[..., pi, :], bs[..., pi : pi + 1]
            s_seq = s_seq + torch.einsum(
                "...m,...d->...md", bp * (vp - torch.einsum("...md,...d->...m", s_seq, kp)), kp
            )
        assert float((s_wy - s_seq).abs().amax().item()) < 1e-13
    with pytest.raises(ValueError, match="supports P in"):
        wy_fused_physical_delta_step_v80(
            torch.zeros((1, 5, 4)), torch.zeros((1, 4, 4)), torch.zeros((1, 4, 5)), torch.zeros((1, 4))
        )

    # design_d_rank_p_attention_v80: t_len=0, P=1/2/3, W=0+S=0, W=0+S>0, W>0+S=0, key_valid_mask, init states, errors
    q = torch.randn((1, 14, 4, 6), dtype=torch.float64, device=dev)
    k = torch.randn((1, 14, 2, 6), dtype=torch.float64, device=dev)
    v = torch.randn((1, 14, 2, 6), dtype=torch.float64, device=dev)
    docs = torch.cat([torch.zeros((1, 7), dtype=torch.int64), torch.ones((1, 7), dtype=torch.int64)], dim=1)
    km = torch.ones((1, 14), dtype=torch.bool)
    km[:, 0] = False

    p_def = make_default_design_d_params_v80(
        2, 2, window_size=4, sink_tokens=2, write_rank=1, device=dev, dtype=torch.float64
    )
    out0, st0 = design_d_rank_p_attention_v80(q[:, :0], k[:, :0], v[:, :0], p_def)
    assert out0.shape == (1, 0, 4, 6) and st0[0].shape == (1, 2, 7, 6)
    out0_init, _ = design_d_rank_p_attention_v80(
        q[:, :0], k[:, :0], v[:, :0], p_def, init_state_b=st0[0], init_state_u=st0[1], init_state_j=st0[2]
    )
    assert out0_init.shape == (1, 0, 4, 6)

    for p_rank in (1, 2, 3):
        p_cur = replace(p_def, write_rank=p_rank, gamma_extra=torch.full((2, 2), 0.2, dtype=torch.float64))
        out_p, st_p = design_d_rank_p_attention_v80(
            q,
            k,
            v,
            p_cur,
            doc_ids=docs,
            key_valid_mask=km,
            query_tile=5,
        )
        assert out_p.shape == q.shape and bool(torch.isfinite(out_p).all().item()) and st_p[0].shape == (1, 2, 7, 6)
    # B03: init_state continuation with W>0 or S>0 fails closed; W=0, S=0 succeeds!
    with pytest.raises(ValueError, match="window_size=0"):
        design_d_rank_p_attention_v80(q, k, v, p_def, init_state_b=st0[0], init_state_u=st0[1], init_state_j=st0[2])
    p_w0 = replace(p_def, window_size=0, sink_tokens=0)
    out_w0, _ = design_d_rank_p_attention_v80(
        q, k, v, p_w0, doc_ids=docs, key_valid_mask=km,
        init_state_b=st0[0], init_state_u=st0[1], init_state_j=st0[2],
        init_doc_id=torch.zeros((1,), dtype=torch.int64),
    )
    assert out_w0.shape == q.shape and bool(torch.isfinite(out_w0).all().item())

    # Branch coverage: W=0+S=0, W=0+S=2, W=3+S=0, t_len=1
    for w_sz, s_tok in ((0, 0), (0, 2), (3, 0)):
        p_ws = make_default_design_d_params_v80(2, 2, window_size=w_sz, sink_tokens=s_tok, write_rank=1, device=dev)
        o_ws, _ = design_d_rank_p_attention_v80(q.float(), k.float(), v.float(), p_ws)
        assert bool(torch.isfinite(o_ws).all().item())
    o_t1, _ = design_d_rank_p_attention_v80(q[:, :1], k[:, :1], v[:, :1], p_def)
    assert o_t1.shape == (1, 1, 4, 6)

    with pytest.raises(ValueError, match="4D"):
        design_d_rank_p_attention_v80(q[0], k, v, p_def)
    with pytest.raises(ValueError, match="Shape mismatch"):
        design_d_rank_p_attention_v80(q, k[:, :10], v, p_def)
    with pytest.raises(ValueError, match="Head geometry"):
        design_d_rank_p_attention_v80(q, k, v[:, :, :, :4], p_def)
    with pytest.raises(ValueError, match="key_valid_mask"):
        design_d_rank_p_attention_v80(q, k, v, p_def, key_valid_mask=torch.ones((1, 5), dtype=torch.bool))


def test_design_d_calibration_and_param_selector_all_branches() -> None:
    torch.manual_seed(31)
    dev = torch.device("cpu")
    q = torch.randn((1, 14, 4, 6), dtype=torch.float64, device=dev)
    k = torch.randn((1, 14, 2, 6), dtype=torch.float64, device=dev)
    v = torch.randn((1, 14, 2, 6), dtype=torch.float64, device=dev)
    docs = torch.cat([torch.zeros((1, 7), dtype=torch.int64), torch.ones((1, 7), dtype=torch.int64)], dim=1)
    km = torch.ones((1, 14), dtype=torch.bool)

    p0, l0 = calibrate_design_d_rank_p_group_v80(q[:, :0], k[:, :0], v[:, :0], window_size=4, sink_tokens=2)
    assert p0.window_size == 4 and float(l0.abs().amax().item()) == 0.0

    for p_rank in (1, 2, 3):
        p_c, loss_c = calibrate_design_d_rank_p_group_v80(
            q,
            k,
            v,
            window_size=3,
            sink_tokens=1,
            write_rank=p_rank,
            decay_grid=(0.0,),
            beta0_grid=(0.0, 0.2),
            gamma_extra_grid=(0.0, 0.2),
            doc_ids=docs,
            key_valid_mask=km,
            query_tile=5,
            key_tile=5,
        )
        assert p_c.write_rank == p_rank and bool(torch.isfinite(loss_c).all().item())

    # t_len=1 branch + error branches
    _, _ = calibrate_design_d_rank_p_group_v80(
        q[:, :1], k[:, :1], v[:, :1], window_size=1, sink_tokens=0, decay_grid=(0.0,), beta0_grid=(0.0,)
    )
    with pytest.raises(ValueError, match="4D"):
        calibrate_design_d_rank_p_group_v80(q[0], k, v)
    with pytest.raises(ValueError, match="Head geometry"):
        calibrate_design_d_rank_p_group_v80(q, k, v[:, :, :, :4])
    with pytest.raises(ValueError, match="nonempty"):
        calibrate_design_d_rank_p_group_v80(q, k, v, decay_grid=())
    with pytest.raises(ValueError, match="key_valid_mask"):
        calibrate_design_d_rank_p_group_v80(q, k, v, key_valid_mask=torch.ones((1, 5), dtype=torch.bool))

    # select_design_d_params_for_grid_v80
    assert select_design_d_params_for_grid_v80([], None) is None
    p_w32 = make_default_design_d_params_v80(1, 2, window_size=32, sink_tokens=4, write_rank=1, device=dev)
    p_bad = make_default_design_d_params_v80(1, 2, window_size=32, sink_tokens=2, write_rank=1, device=dev)
    grid = [
        [
            GroupRoutingSpecV80(op_mode="design_d", window_size=32, sink_tokens=4, write_rank=1),
            GroupRoutingSpecV80(op_mode="design_d", window_size=32, sink_tokens=4, write_rank=1),
            GroupRoutingSpecV80(op_mode="design_d", window_size=26, sink_tokens=4, write_rank=1),
            GroupRoutingSpecV80(op_mode="exact", window_size=32, sink_tokens=4),
        ]
    ]
    sel = select_design_d_params_for_grid_v80(grid, {32: [[p_w32, p_bad, None, None]]})
    assert sel is not None and sel[0][0] is p_w32 and sel[0][1] is None and sel[0][2] is None and sel[0][3] is None


def test_archive_and_intra_layer_split_all_branches() -> None:
    torch.manual_seed(37)
    dev = torch.device("cpu")
    q = torch.randn((1, 24, 4, 8), dtype=torch.float64, device=dev)
    k = torch.randn((1, 24, 2, 8), dtype=torch.float64, device=dev)
    v = torch.randn((1, 24, 2, 8), dtype=torch.float64, device=dev)
    docs = torch.cat([torch.zeros((1, 12), dtype=torch.int64), torch.ones((1, 12), dtype=torch.int64)], dim=1)
    km = torch.ones((1, 24), dtype=torch.bool)
    km[:, 0] = False

    assert adaptive_bounded_archive_attention_v80(q[:, :0], k[:, :0], v[:, :0]).shape == (1, 0, 4, 8)
    for cap, w_sz, s_tok in ((8, 4, 2), (4, 4, 0), (4, 0, 2), (4, 0, 0)):
        out = adaptive_bounded_archive_attention_v80(
            q, k, v, archive_capacity=cap, window_size=w_sz, sink_tokens=s_tok, doc_ids=docs, key_valid_mask=km
        )
        assert out.shape == q.shape and bool(torch.isfinite(out).all().item())

    with pytest.raises(ValueError, match="4D"):
        adaptive_bounded_archive_attention_v80(q[0], k, v)
    with pytest.raises(ValueError, match="Head geometry"):
        adaptive_bounded_archive_attention_v80(q, k, v[:, :, :, :4])
    with pytest.raises(ValueError, match="key_valid_mask"):
        adaptive_bounded_archive_attention_v80(q, k, v, key_valid_mask=torch.ones((1, 5), dtype=torch.bool))

    # intra_layer_group_split_attention_v80 across all 5 operator modes
    specs_a = [
        GroupRoutingSpecV80(op_mode="exact", window_size=8, sink_tokens=2, page_size=16, rotary_dim=8),
        GroupRoutingSpecV80(op_mode="static_dyadic", window_size=8, sink_tokens=2, page_size=16, rotary_dim=8),
    ]
    out_a = intra_layer_group_split_attention_v80(q, k, v, specs_a, doc_ids=docs, key_valid_mask=km, query_tile=8)
    assert out_a.shape == q.shape

    specs_b = [
        GroupRoutingSpecV80(
            op_mode="adaptive_full", window_size=8, sink_tokens=2, page_size=16, extra_page_budget=2, rotary_dim=8
        ),
        GroupRoutingSpecV80(
            op_mode="adaptive_bounded", window_size=8, sink_tokens=2, archive_capacity=12, rotary_dim=8
        ),
    ]
    out_b = intra_layer_group_split_attention_v80(q, k, v, specs_b, doc_ids=docs, query_tile=8)
    assert out_b.shape == q.shape

    p_dd = make_default_design_d_params_v80(
        1, 2, window_size=8, sink_tokens=2, write_rank=2, device=dev, dtype=torch.float64
    )
    specs_c = [
        GroupRoutingSpecV80(op_mode="design_d", window_size=8, sink_tokens=2, write_rank=2, rotary_dim=8),
        GroupRoutingSpecV80(op_mode="design_d", window_size=8, sink_tokens=2, write_rank=1, rotary_dim=8),
    ]
    out_c = intra_layer_group_split_attention_v80(
        q, k, v, specs_c, design_d_params_per_group=[p_dd, None], query_tile=8
    )
    assert out_c.shape == q.shape

    # t_len=1 + error branches
    out_t1 = intra_layer_group_split_attention_v80(q[:, :1], k[:, :1], v[:, :1], specs_c)
    assert out_t1.shape == (1, 1, 4, 8)
    with pytest.raises(ValueError, match="Expected 2 group_specs"):
        intra_layer_group_split_attention_v80(q, k, v, specs_c[:1])
    with pytest.raises(ValueError, match="B06"):
        intra_layer_group_split_attention_v80(q, k, v, specs_c, design_d_params_per_group=[None, p_dd])

    class _BadSpec:
        op_mode = "unknown_op"

    with pytest.raises(ValueError, match="Unknown op_mode"):
        intra_layer_group_split_attention_v80(q, k, v, [_BadSpec(), _BadSpec()])  # type: ignore[list-item]
