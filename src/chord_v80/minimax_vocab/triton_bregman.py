# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Triton FP64 Bregman + 6-script online-softmax + 60-cell + 4-term Knuth EFT megakernels.

Replaces the 6-iteration Python script loop (`for s_idx in range(6):`) and ~315 eager PyTorch
launches per vocab tile in ``bregman_eval.py`` with 2 resident Triton megakernels (1 launch per
pass per tile, graph-captured via ``torch.cuda.CUDAGraph`` on static tile shapes), cutting native
FP64 transcendentals by 6x and HBM traffic by ~10x while maintaining < 1e-16 MV49 parity.
"""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.triton_eigh import can_use_cuda_triton, replay_or_capture_cuda_graph

_HAS_TRITON = importlib.util.find_spec("triton") is not None
if _HAS_TRITON:
    import triton
    import triton.language as tl

_BREGMAN_P1_GRAPH_CACHE: dict[tuple[int, int, str], dict[str, Any]] = {}
_BREGMAN_P2_GRAPH_CACHE: dict[tuple[int, int, str], dict[str, Any]] = {}


def clear_bregman_graph_caches() -> None:
    """Release cached static CUDA graphs for resident Triton Bregman Pass 1 / Pass 2 tiles."""
    _BREGMAN_P1_GRAPH_CACHE.clear()
    _BREGMAN_P2_GRAPH_CACHE.clear()


@contextlib.contextmanager
def _triton_interpreter_scope() -> Iterator[None]:
    """Temporarily wrap ``triton.language`` JIT helpers for CPU ``InterpretedFunction`` execution."""
    from triton.runtime.interpreter import InterpretedFunction

    saved: dict[str, Any] = {}
    for name in dir(tl):
        obj = getattr(tl, name, None)
        if isinstance(obj, triton.runtime.JITFunction):
            saved[name] = obj
            setattr(tl, name, InterpretedFunction(obj.fn))
    try:
        yield
    finally:
        for name, obj in saved.items():
            setattr(tl, name, obj)


if _HAS_TRITON:

    @triton.jit
    def _triton_bregman_pass1_kernel(
        t_ptr,
        s_ptr,
        ids_ptr,
        sc_ptr,
        zt_max_ptr,
        zt_sum_ptr,
        zs_max_ptr,
        zs_sum_ptr,
        max_t_ptr,
        arg_t_ptr,
        max_s_ptr,
        arg_s_ptr,
        t_sc_max_ptr,
        t_sc_sum_ptr,
        s_sc_max_ptr,
        s_sc_sum_ptr,
        row_ok_ptr,
        stride_t,
        stride_s,
        v_tile,
        v_size,
        BLOCK_V: tl.constexpr,
    ):
        """1-launch resident Pass 1: global & 6-script online-softmax + deterministic argmax in registers.

        Computes ``tl.exp`` ONCE per element for its own single script ``sc in 0..5`` (6x fewer
        native FP64 transcendentals than looping over 6 scripts in eager PyTorch!).
        """
        row = tl.program_id(0)
        neg_inf = -1.0e308

        zt_m = tl.load(zt_max_ptr + row)
        zt_s = tl.load(zt_sum_ptr + row)
        zs_m = tl.load(zs_max_ptr + row)
        zs_s = tl.load(zs_sum_ptr + row)
        mt = tl.load(max_t_ptr + row)
        at = tl.load(arg_t_ptr + row)
        ms = tl.load(max_s_ptr + row)
        as_ = tl.load(arg_s_ptr + row)
        ok_r = tl.load(row_ok_ptr + row)

        t_row_base = t_ptr + row * stride_t
        s_row_base = s_ptr + row * stride_s
        sc_base = row * 6

        v0 = 0
        while v0 < v_tile:
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < v_tile
            gid = tl.load(ids_ptr + offs, mask=mask, other=0)
            sc = tl.load(sc_ptr + offs, mask=mask, other=0)
            t_raw = tl.load(t_row_base + offs, mask=mask, other=0.0)
            s_raw = tl.load(s_row_base + offs, mask=mask, other=0.0)

            t_fin = (t_raw == t_raw) & (tl.abs(t_raw) < 1.0e300)
            s_fin = (s_raw == s_raw) & (tl.abs(s_raw) < 1.0e300)
            id_ok = (gid >= 0) & (gid < v_size)
            blk_ok = tl.min(tl.where(mask, tl.where(t_fin & s_fin & id_ok, 1, 0), 1), axis=0)
            ok_r = ok_r & blk_ok

            t_val = tl.where(mask & t_fin, t_raw, 0.0)
            s_val = tl.where(mask & s_fin, s_raw, 0.0)
            gid_safe = tl.where(mask & id_ok, gid, v_size)

            # Global teacher online softmax + smallest-id argmax
            tm_b = tl.max(tl.where(mask, t_val, neg_inf), axis=0)
            nm_t = tl.maximum(zt_m, tm_b)
            os_t = tl.where(zt_m > -1.0e307, tl.exp(tl.minimum(zt_m - nm_t, 0.0)), 0.0)
            zt_s = zt_s * os_t + tl.sum(tl.where(mask, tl.exp(t_val - nm_t), 0.0), axis=0)
            zt_m = nm_t

            tm_gid = tl.min(tl.where(mask & (t_val == tm_b), gid_safe, v_size), axis=0)
            bt = (tm_b > mt) | ((tm_b == mt) & (tm_gid < at))
            mt = tl.where(bt, tm_b, mt)
            at = tl.where(bt, tm_gid, at)

            # Global student online softmax + smallest-id argmax
            sm_b = tl.max(tl.where(mask, s_val, neg_inf), axis=0)
            nm_s = tl.maximum(zs_m, sm_b)
            os_s = tl.where(zs_m > -1.0e307, tl.exp(tl.minimum(zs_m - nm_s, 0.0)), 0.0)
            zs_s = zs_s * os_s + tl.sum(tl.where(mask, tl.exp(s_val - nm_s), 0.0), axis=0)
            zs_m = nm_s

            sm_gid = tl.min(tl.where(mask & (s_val == sm_b), gid_safe, v_size), axis=0)
            bs = (sm_b > ms) | ((sm_b == ms) & (sm_gid < as_))
            ms = tl.where(bs, sm_b, ms)
            as_ = tl.where(bs, sm_gid, as_)

            # 6-script online-softmax: update per-script maxes first, then ONE exp per element!
            my_tm = tl.zeros((BLOCK_V,), dtype=tl.float64)
            my_sm = tl.zeros((BLOCK_V,), dtype=tl.float64)
            for s_i in tl.static_range(6):
                in_s = mask & (sc == s_i)
                t_old_m = tl.load(t_sc_max_ptr + sc_base + s_i)
                t_old_s = tl.load(t_sc_sum_ptr + sc_base + s_i)
                t_sm_b = tl.max(tl.where(in_s, t_val, neg_inf), axis=0)
                has_ts = t_sm_b > -1.0e307
                t_nm = tl.where(has_ts, tl.maximum(t_old_m, t_sm_b), t_old_m)
                t_os = tl.where((t_old_m > -1.0e307) & (t_nm > -1.0e307), tl.exp(tl.minimum(t_old_m - t_nm, 0.0)), 0.0)
                tl.store(t_sc_max_ptr + sc_base + s_i, t_nm)
                tl.store(t_sc_sum_ptr + sc_base + s_i, t_old_s * t_os)
                my_tm = tl.where(in_s, tl.where(t_nm > -1.0e307, t_nm, 0.0), my_tm)

                s_old_m = tl.load(s_sc_max_ptr + sc_base + s_i)
                s_old_s = tl.load(s_sc_sum_ptr + sc_base + s_i)
                s_sm_b = tl.max(tl.where(in_s, s_val, neg_inf), axis=0)
                has_ss = s_sm_b > -1.0e307
                s_nm = tl.where(has_ss, tl.maximum(s_old_m, s_sm_b), s_old_m)
                s_os = tl.where((s_old_m > -1.0e307) & (s_nm > -1.0e307), tl.exp(tl.minimum(s_old_m - s_nm, 0.0)), 0.0)
                tl.store(s_sc_max_ptr + sc_base + s_i, s_nm)
                tl.store(s_sc_sum_ptr + sc_base + s_i, s_old_s * s_os)
                my_sm = tl.where(in_s, tl.where(s_nm > -1.0e307, s_nm, 0.0), my_sm)

            exp_t_sc = tl.where(mask, tl.exp(tl.minimum(t_val - my_tm, 0.0)), 0.0)
            exp_s_sc = tl.where(mask, tl.exp(tl.minimum(s_val - my_sm, 0.0)), 0.0)
            for s_i in tl.static_range(6):
                in_s = mask & (sc == s_i)
                t_cur = tl.load(t_sc_sum_ptr + sc_base + s_i)
                tl.store(t_sc_sum_ptr + sc_base + s_i, t_cur + tl.sum(tl.where(in_s, exp_t_sc, 0.0), axis=0))
                s_cur = tl.load(s_sc_sum_ptr + sc_base + s_i)
                tl.store(s_sc_sum_ptr + sc_base + s_i, s_cur + tl.sum(tl.where(in_s, exp_s_sc, 0.0), axis=0))

            v0 = v0 + BLOCK_V

        tl.store(zt_max_ptr + row, zt_m)
        tl.store(zt_sum_ptr + row, zt_s)
        tl.store(zs_max_ptr + row, zs_m)
        tl.store(zs_sum_ptr + row, zs_s)
        tl.store(max_t_ptr + row, mt)
        tl.store(arg_t_ptr + row, at)
        tl.store(max_s_ptr + row, ms)
        tl.store(arg_s_ptr + row, as_)
        tl.store(row_ok_ptr + row, ok_r)

    @triton.jit
    def _triton_bregman_pass2_kernel(
        t_ptr,
        s_ptr,
        ids_ptr,
        sc_ptr,
        jg_ptr,
        hm_ptr,
        y_ptr,
        vf_ptr,
        zt_max_ptr,
        lse_t_ptr,
        zs_max_ptr,
        lse_s_ptr,
        t_sc_m_ptr,
        t_sc_lse_ptr,
        s_sc_m_ptr,
        s_sc_lse_ptr,
        p_sc_ptr,
        kl_row_ptr,
        nll_t_row_ptr,
        nll_s_row_ptr,
        dnll_row_ptr,
        hm_row_ptr,
        wkl_row_ptr,
        min_breg_row_ptr,
        joint_kl_row_ptr,
        joint_dnll_row_ptr,
        stride_t,
        stride_s,
        v_tile,
        v_size,
        BLOCK_V: tl.constexpr,
    ):
        """1-launch resident Pass 2: exact Bregman KL, 60-cell sums, within-script KL, and 4-term Knuth EFT."""
        row = tl.program_id(0)
        vf = tl.load(vf_ptr + row)
        y_row = tl.load(y_ptr + row)
        zt_m = tl.load(zt_max_ptr + row)
        lse_t = tl.load(lse_t_ptr + row)
        zs_m = tl.load(zs_max_ptr + row)
        lse_s = tl.load(lse_s_ptr + row)
        lse_diff = lse_s - lse_t

        kl_acc = tl.load(kl_row_ptr + row)
        nll_t_acc = tl.load(nll_t_row_ptr + row)
        nll_s_acc = tl.load(nll_s_row_ptr + row)
        dnll_acc = tl.load(dnll_row_ptr + row)
        hm_acc = tl.load(hm_row_ptr + row)
        wkl_acc = tl.load(wkl_row_ptr + row)
        min_b = tl.load(min_breg_row_ptr + row)

        t_row_base = t_ptr + row * stride_t
        s_row_base = s_ptr + row * stride_s
        sc_base = row * 6
        jg_base = row * 60

        v0 = 0
        while v0 < v_tile:
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < v_tile
            gid = tl.load(ids_ptr + offs, mask=mask, other=0)
            sc = tl.load(sc_ptr + offs, mask=mask, other=0)
            jg = tl.load(jg_ptr + offs, mask=mask, other=0)
            hm_v = tl.load(hm_ptr + offs, mask=mask, other=0.0)
            t_raw = tl.load(t_row_base + offs, mask=mask, other=0.0)
            s_raw = tl.load(s_row_base + offs, mask=mask, other=0.0)

            t_fin = (t_raw == t_raw) & (tl.abs(t_raw) < 1.0e300)
            s_fin = (s_raw == s_raw) & (tl.abs(s_raw) < 1.0e300)
            id_ok = (gid >= 0) & (gid < v_size)
            jg_safe = tl.maximum(tl.minimum(jg, 59), 0)
            t_val = tl.where(mask & t_fin, t_raw, 0.0)
            s_val = tl.where(mask & s_fin, s_raw, 0.0)

            lp = (t_val - zt_m) - lse_t
            lq = (s_val - zs_m) - lse_s
            p = tl.where(mask, tl.exp(lp), 0.0)
            q = tl.where(mask, tl.exp(lq), 0.0)

            x = lq - lp
            xc = tl.maximum(tl.minimum(x, 16.0), -16.0)
            expm1_mx = tl.where(
                tl.abs(xc) <= 1.0e-2,
                xc * xc * (
                    0.5 + xc * (
                        1.0 / 6.0 + xc * (
                            1.0 / 24.0 + xc * (
                                1.0 / 120.0 + xc * (
                                    1.0 / 720.0 + xc * (1.0 / 5040.0 + xc * (1.0 / 40320.0))
                                )
                            )
                        )
                    )
                ),
                (tl.exp(xc) - 1.0) - xc,
            )
            breg = tl.where(
                tl.abs(x) <= 16.0,
                p * expm1_mx,
                p * (lp - lq) - p + q,
            )
            breg_v = tl.where(mask, breg * vf, 0.0)
            min_b = tl.minimum(min_b, tl.min(breg_v, axis=0))
            kl_acc = kl_acc + tl.sum(breg_v, axis=0)
            hm_acc = hm_acc + tl.sum(tl.where(mask, p * hm_v * vf, 0.0), axis=0)
            tl.atomic_add(joint_kl_row_ptr + jg_base + jg_safe, breg_v, mask=mask)

            # Target-token NLL & exact 4-term Knuth TwoDiff/TwoSum compensated excess NLL in registers
            is_y = mask & id_ok & (gid == y_row) & ((tl.zeros((BLOCK_V,), dtype=tl.float64) + vf) > 0.5)
            nll_t_acc = nll_t_acc + tl.sum(tl.where(is_y, -lp, 0.0), axis=0)
            nll_s_acc = nll_s_acc + tl.sum(tl.where(is_y, -lq, 0.0), axis=0)

            # TwoDiff(t_val, s_val)
            e_hi = t_val - s_val
            e_bb = e_hi - t_val
            e_lo = (t_val - (e_hi - e_bb)) - (s_val + e_bb)
            # TwoDiff(zs_m, zt_m)
            m_hi = zs_m - zt_m
            m_bb = m_hi - zs_m
            m_lo = (zs_m - (m_hi - m_bb)) - (zt_m + m_bb)
            # TwoSum(e_hi, m_hi)
            s_hi = e_hi + m_hi
            s_bb = s_hi - e_hi
            s_lo = (e_hi - (s_hi - s_bb)) + (m_hi - s_bb)
            res_b = s_hi + ((s_lo + (e_lo + m_lo)) + lse_diff)
            # Fallback res_a via TwoDiff(t - zt_m) - TwoDiff(s - zs_m)
            dt_hi = t_val - zt_m
            dt_bb = dt_hi - t_val
            dt_lo = (t_val - (dt_hi - dt_bb)) - (zt_m + dt_bb)
            ds_hi = s_val - zs_m
            ds_bb = ds_hi - s_val
            ds_lo = (s_val - (ds_hi - ds_bb)) - (zs_m + ds_bb)
            a_hi = dt_hi - ds_hi
            a_bb = a_hi - dt_hi
            a_lo = (dt_hi - (a_hi - a_bb)) - (ds_hi + a_bb)
            res_a = a_hi + ((a_lo + (dt_lo - ds_lo)) + lse_diff)
            res_b_fin = (res_b == res_b) & (tl.abs(res_b) < 1.0e307)
            dnll_c = tl.where(res_b_fin, res_b, res_a)
            dnll_y = tl.where(is_y, dnll_c, 0.0)
            dnll_acc = dnll_acc + tl.sum(dnll_y, axis=0)
            tl.atomic_add(joint_dnll_row_ptr + jg_base + jg_safe, dnll_y, mask=is_y)

            # Within-script conditional Bregman KL: ONE exp per element using its own script sc!
            my_tm = tl.zeros((BLOCK_V,), dtype=tl.float64)
            my_tlse = tl.zeros((BLOCK_V,), dtype=tl.float64)
            my_sm = tl.zeros((BLOCK_V,), dtype=tl.float64)
            my_slse = tl.zeros((BLOCK_V,), dtype=tl.float64)
            my_psc = tl.zeros((BLOCK_V,), dtype=tl.float64)
            for s_i in tl.static_range(6):
                in_s = mask & (sc == s_i)
                my_tm = tl.where(in_s, tl.load(t_sc_m_ptr + sc_base + s_i), my_tm)
                my_tlse = tl.where(in_s, tl.load(t_sc_lse_ptr + sc_base + s_i), my_tlse)
                my_sm = tl.where(in_s, tl.load(s_sc_m_ptr + sc_base + s_i), my_sm)
                my_slse = tl.where(in_s, tl.load(s_sc_lse_ptr + sc_base + s_i), my_slse)
                my_psc = tl.where(in_s, tl.load(p_sc_ptr + sc_base + s_i), my_psc)

            lp_c = (t_val - my_tm) - my_tlse
            lq_c = (s_val - my_sm) - my_slse
            x_c = lq_c - lp_c
            q_cond = tl.where(mask, tl.exp(lq_c), 0.0)
            xcc = tl.maximum(tl.minimum(x_c, 16.0), -16.0)
            expm1_mxc = tl.where(
                tl.abs(xcc) <= 1.0e-2,
                xcc * xcc * (
                    0.5 + xcc * (
                        1.0 / 6.0 + xcc * (
                            1.0 / 24.0 + xcc * (
                                1.0 / 120.0 + xcc * (
                                    1.0 / 720.0 + xcc * (1.0 / 5040.0 + xcc * (1.0 / 40320.0))
                                )
                            )
                        )
                    )
                ),
                (tl.exp(xcc) - 1.0) - xcc,
            )
            breg_c = tl.where(
                tl.abs(x_c) <= 16.0,
                p * expm1_mxc,
                p * (lp_c - lq_c) - p + my_psc * q_cond,
            )
            breg_cv = tl.where(mask, breg_c * vf, 0.0)
            min_b = tl.minimum(min_b, tl.min(breg_cv, axis=0))
            wkl_acc = wkl_acc + tl.sum(breg_cv, axis=0)

            v0 = v0 + BLOCK_V

        tl.store(kl_row_ptr + row, kl_acc)
        tl.store(nll_t_row_ptr + row, nll_t_acc)
        tl.store(nll_s_row_ptr + row, nll_s_acc)
        tl.store(dnll_row_ptr + row, dnll_acc)
        tl.store(hm_row_ptr + row, hm_acc)
        tl.store(wkl_row_ptr + row, wkl_acc)
        tl.store(min_breg_row_ptr + row, min_b)


def _validate_bregman_tile_args(
    t_tile: Tensor,
    s_tile: Tensor,
    ids_tile: Tensor,
    sc_tile: Tensor,
    v_size: int,
    buf_map: dict[str, Tensor],
    exp_shapes: dict[str, tuple[int, ...]],
) -> tuple[int, int]:
    if t_tile.ndim != 2 or s_tile.shape != t_tile.shape:
        raise ValueError(f"Expected matching 2D t_tile/s_tile, got {tuple(t_tile.shape)} vs {tuple(s_tile.shape)}")
    m_c, v_tile = int(t_tile.shape[0]), int(t_tile.shape[1])
    dev = t_tile.device
    if t_tile.dtype != torch.float64 or s_tile.dtype != torch.float64 or s_tile.device != dev:
        raise ValueError("t_tile and s_tile must be float64 on the same device")
    if int(v_size) < 1 or ids_tile.shape != (v_tile,) or sc_tile.shape != (v_tile,):
        raise ValueError(f"Invalid ids/sc tile shape or v_size={v_size}")
    if ids_tile.device != dev or sc_tile.device != dev:
        raise ValueError("ids_tile and sc_tile must reside on t_tile.device")
    for k, shp in exp_shapes.items():
        b = buf_map[k]
        exp_dt = torch.int32 if k == "row_ok" else (torch.int64 if k in ("arg_t", "arg_s") else torch.float64)
        if tuple(b.shape) != shp or b.dtype != exp_dt or b.device != dev:
            raise ValueError(
                f"Buffer {k!r} expected ({shp}, {exp_dt}, {dev}), got ({tuple(b.shape)}, {b.dtype}, {b.device})"
            )
    return m_c, v_tile


@torch.no_grad()
def triton_bregman_pass1_tile_f64(
    t_tile: Tensor,
    s_tile: Tensor,
    ids_tile: Tensor,
    sc_tile: Tensor,
    state: dict[str, Tensor],
    *,
    v_size: int,
    use_cuda_graph: bool = True,
    use_interpreter: bool = False,
) -> None:
    """Update Pass-1 online-softmax & 6-script state in-place via 1-launch resident Triton kernel."""
    m_c, v_tile = _validate_bregman_tile_args(
        t_tile,
        s_tile,
        ids_tile,
        sc_tile,
        v_size,
        state,
        {
            "zt_max": (int(t_tile.shape[0]),), "zt_sum": (int(t_tile.shape[0]),),
            "zs_max": (int(t_tile.shape[0]),), "zs_sum": (int(t_tile.shape[0]),),
            "max_t": (int(t_tile.shape[0]),), "arg_t": (int(t_tile.shape[0]),),
            "max_s": (int(t_tile.shape[0]),), "arg_s": (int(t_tile.shape[0]),),
            "t_sc_max": (int(t_tile.shape[0]), 6), "t_sc_sum": (int(t_tile.shape[0]), 6),
            "s_sc_max": (int(t_tile.shape[0]), 6), "s_sc_sum": (int(t_tile.shape[0]), 6),
            "row_ok": (int(t_tile.shape[0]),),
        },
    )
    t_c, s_c = t_tile.contiguous(), s_tile.contiguous()
    ids_c, sc_c = ids_tile.contiguous(), sc_tile.contiguous()

    def _launch(*args: Tensor) -> tuple[Tensor, ...]:
        t_in, s_in = args[0], args[1]
        kw = {
            "stride_t": int(t_in.stride(0)),
            "stride_s": int(s_in.stride(0)),
            "v_tile": v_tile,
            "v_size": int(v_size),
            "BLOCK_V": 256,
        }
        if use_interpreter:
            from triton.runtime.interpreter import InterpretedFunction

            with _triton_interpreter_scope():
                InterpretedFunction(_triton_bregman_pass1_kernel.fn)[(m_c,)](*args, **kw)
        else:
            _triton_bregman_pass1_kernel[(m_c,)](*args, num_warps=1, **kw)
        return args[4:]

    st_keys = (
        "zt_max", "zt_sum", "zs_max", "zs_sum", "max_t", "arg_t", "max_s", "arg_s",
        "t_sc_max", "t_sc_sum", "s_sc_max", "s_sc_sum", "row_ok",
    )
    if use_cuda_graph and (not use_interpreter) and can_use_cuda_triton(t_c):
        outs = replay_or_capture_cuda_graph(
            _BREGMAN_P1_GRAPH_CACHE,
            (m_c, v_tile, int(v_size), str(t_c.device)),
            _launch,
            (t_c, s_c, ids_c, sc_c) + tuple(state[k] for k in st_keys),
        )
        for k, val in zip(st_keys, outs, strict=True):
            state[k].copy_(val)
    else:
        _launch(t_c, s_c, ids_c, sc_c, *(state[k] for k in st_keys))


@torch.no_grad()
def triton_bregman_pass2_tile_f64(
    t_tile: Tensor,
    s_tile: Tensor,
    ids_tile: Tensor,
    sc_tile: Tensor,
    jg_tile: Tensor,
    hm_tile: Tensor,
    y_safe: Tensor,
    v_f: Tensor,
    p1_stats: tuple[Tensor, ...],
    acc: dict[str, Tensor],
    *,
    v_size: int,
    use_cuda_graph: bool = True,
    use_interpreter: bool = False,
) -> None:
    """Update Pass-2 Bregman/60-cell/Knuth-EFT/within-script accumulators via 1-launch resident Triton kernel."""
    m_c, v_tile = _validate_bregman_tile_args(
        t_tile,
        s_tile,
        ids_tile,
        sc_tile,
        v_size,
        acc,
        {
            "kl_row": (int(t_tile.shape[0]),), "nll_t_row": (int(t_tile.shape[0]),),
            "nll_s_row": (int(t_tile.shape[0]),), "dnll_row": (int(t_tile.shape[0]),),
            "hm_row": (int(t_tile.shape[0]),), "wkl_row": (int(t_tile.shape[0]),),
            "min_breg_row": (int(t_tile.shape[0]),),
            "joint_kl_row": (int(t_tile.shape[0]), 60), "joint_dnll_row": (int(t_tile.shape[0]), 60),
        },
    )
    dev = t_tile.device
    if (
        jg_tile.shape != (v_tile,) or hm_tile.shape != (v_tile,)
        or y_safe.shape != (m_c,) or v_f.shape != (m_c,) or len(p1_stats) != 9
        or jg_tile.device != dev or hm_tile.device != dev or y_safe.device != dev or v_f.device != dev
        or v_f.dtype != torch.float64
    ):
        raise ValueError("Malformed Pass-2 tile/row/p1_stats shapes or dtypes")
    p1_exp = ((m_c,), (m_c,), (m_c,), (m_c,), (m_c, 6), (m_c, 6), (m_c, 6), (m_c, 6), (m_c, 6))
    for i_p, (st_t, shp_p) in enumerate(zip(p1_stats, p1_exp, strict=True)):
        if tuple(st_t.shape) != shp_p or st_t.dtype != torch.float64 or st_t.device != dev:
            raise ValueError(
                f"p1_stats[{i_p}] expected ({shp_p}, float64, {dev}), "
                f"got ({tuple(st_t.shape)}, {st_t.dtype}, {st_t.device})"
            )
    t_c, s_c = t_tile.contiguous(), s_tile.contiguous()
    ids_c, sc_c = ids_tile.contiguous(), sc_tile.contiguous()
    jg_c, hm_c = jg_tile.contiguous(), hm_tile.contiguous()
    y_c, vf_c = y_safe.contiguous(), v_f.contiguous()

    acc_keys = (
        "kl_row", "nll_t_row", "nll_s_row", "dnll_row", "hm_row", "wkl_row", "min_breg_row",
        "joint_kl_row", "joint_dnll_row",
    )

    def _launch(*args: Tensor) -> tuple[Tensor, ...]:
        t_in, s_in = args[0], args[1]
        kw = {
            "stride_t": int(t_in.stride(0)),
            "stride_s": int(s_in.stride(0)),
            "v_tile": v_tile,
            "v_size": int(v_size),
            "BLOCK_V": 256,
        }
        if use_interpreter:
            from triton.runtime.interpreter import InterpretedFunction

            with _triton_interpreter_scope():
                InterpretedFunction(_triton_bregman_pass2_kernel.fn)[(m_c,)](*args, **kw)
        else:
            _triton_bregman_pass2_kernel[(m_c,)](*args, **kw)
        return args[17:]

    p1_c = tuple(x.contiguous() for x in p1_stats)
    if use_cuda_graph and (not use_interpreter) and can_use_cuda_triton(t_c):
        outs = replay_or_capture_cuda_graph(
            _BREGMAN_P2_GRAPH_CACHE,
            (m_c, v_tile, int(v_size), str(t_c.device)),
            _launch,
            (t_c, s_c, ids_c, sc_c, jg_c, hm_c, y_c, vf_c) + p1_c + tuple(acc[k] for k in acc_keys),
        )
        for k, val in zip(acc_keys, outs, strict=True):
            acc[k].copy_(val)
    else:
        _launch(t_c, s_c, ids_c, sc_c, jg_c, hm_c, y_c, vf_c, *p1_c, *(acc[k] for k in acc_keys))
