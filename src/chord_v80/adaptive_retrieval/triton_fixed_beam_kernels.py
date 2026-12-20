# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""1-launch persistent/resident Triton megakernel for Fixed Dyadic K1/K9 & Beam-2 K9 baselines."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    _is_fake_mode_active,
)
from chord_v80.adaptive_retrieval.triton_adaptive_kernels import _get_layout_device_tensors, _next_pow2
from chord_v80.hub.json_strict import atomic_write_text

_MAX_FB_FRONTIER: int = 16

_TRITON_FIXED_BEAM_KERNEL_SRC = '''# Auto-materialized persistent Triton megakernel for chord_v80 fixed/beam baselines
import triton
import triton.language as tl


@triton.jit
def _triton_fixed_beam_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    seg_s_ptr,
    q_pos_ptr,
    fb_k_ptr,
    fb_v_ptr,
    fb_cnt_ptr,
    lc_ptr,
    rc_ptr,
    lvl_w_ptr,
    lvl_off_ptr,
    lvl_cap_ptr,
    out_ptr,
    best_ptr,
    splits_ptr,
    evals_ptr,
    sc_idx_ptr,
    sc_vis_ptr,
    sc_sc_ptr,
    sc_sel_ptr,
    sc_cidx_ptr,
    sc_cvis_ptr,
    bsz,
    h_q,
    h_kv,
    g_rep,
    q_len,
    t_kv,
    d_k,
    d_v,
    m_cap,
    k_tot,
    n_levels,
    s_tok,
    w_sz,
    p_sz,
    bw,
    inv_sqrt_d,
    BLOCK_D: tl.constexpr,
    MAX_F: tl.constexpr,
):
    """Persistent 1-launch megakernel for Fixed K1/K9 & Beam-2 K9 with exact R2-07 tie-breaking."""
    pid_bh = tl.program_id(0)
    pid_q = tl.program_id(1)
    n_q_ctas = tl.num_programs(1)
    cta_id = pid_bh * n_q_ctas + pid_q
    sc_base = cta_id * MAX_F

    b = pid_bh // h_q
    hq = pid_bh % h_q
    hkv = hq // g_rep
    kv_bh = b * h_kv + hkv
    n_proto = k_tot + 1

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < d_k
    dv_mask = d_offs < d_v

    for qi in range(pid_q, q_len, n_q_ctas):
        q_row_off = ((b * h_q + hq) * q_len + qi) * d_k
        q_vec = tl.load(q_ptr + q_row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        ss = tl.load(seg_s_ptr + b * q_len + qi)
        qpos = tl.load(q_pos_ptr + b * q_len + qi)
        m_len = tl.maximum(qpos - ss + 1, 1)
        h_sinks = tl.minimum(tl.maximum(m_len - w_sz, 0), s_tok)
        n_pages = tl.maximum(m_len - w_sz - s_tok, 0) // p_sz
        rem_base = ss + h_sinks
        rem_end = rem_base + n_pages * p_sz

        m_cur = tl.full((), -float("inf"), dtype=tl.float32)
        z_cur = tl.zeros((), dtype=tl.float32)
        o_cur = tl.zeros((BLOCK_D,), dtype=tl.float32)
        best_r = tl.full((), -float("inf"), dtype=tl.float32)
        q_splits = tl.zeros((), dtype=tl.int64)
        q_evals = tl.zeros((), dtype=tl.int64)

        # 1. Direct Sinks
        for si in range(0, h_sinks):
            kpos = tl.minimum(tl.maximum(ss + si, 0), t_kv - 1)
            kv = tl.load(k_ptr + (kv_bh * t_kv + kpos) * d_k + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            vv = tl.load(v_ptr + (kv_bh * t_kv + kpos) * d_v + d_offs, mask=dv_mask, other=0.0).to(tl.float32)
            raw = tl.sum(q_vec * kv, axis=0)
            best_r = tl.maximum(best_r, raw)
            lg = raw * inv_sqrt_d
            m_new = tl.maximum(m_cur, lg)
            m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
            a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
            a_blk = tl.exp(lg - m_safe)
            z_cur = a_cur * z_cur + a_blk
            o_cur = a_cur * o_cur + a_blk * vv
            m_cur = m_safe

        # 2. Local Window
        loc_cnt = qpos - rem_end + 1
        for li in range(0, loc_cnt):
            kpos = tl.minimum(tl.maximum(rem_end + li, 0), t_kv - 1)
            kv = tl.load(k_ptr + (kv_bh * t_kv + kpos) * d_k + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            vv = tl.load(v_ptr + (kv_bh * t_kv + kpos) * d_v + d_offs, mask=dv_mask, other=0.0).to(tl.float32)
            raw = tl.sum(q_vec * kv, axis=0)
            best_r = tl.maximum(best_r, raw)
            lg = raw * inv_sqrt_d
            m_new = tl.maximum(m_cur, lg)
            m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
            a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
            a_blk = tl.exp(lg - m_safe)
            z_cur = a_cur * z_cur + a_blk
            o_cur = a_cur * o_cur + a_blk * vv
            m_cur = m_safe

        # 3. Top-Down Fixed / Beam-bw Prototype Levels
        n_carry = tl.zeros((), dtype=tl.int32)
        for step_i in range(0, n_levels):
            lvl = n_levels - 1 - step_i
            w_l = tl.load(lvl_w_ptr + lvl)
            off_l = tl.load(lvl_off_ptr + lvl)
            cap_l = tl.load(lvl_cap_ptr + lvl)

            n_cur = n_pages
            for _sub in range(0, lvl):
                n_cur = tl.maximum(n_cur - 2, 0) // 2
            n_older = tl.maximum(n_cur - 2, 0) // 2
            k_keep = n_cur - 2 * n_older
            blk_base = rem_base + (2 * n_older) * w_l

            for ci in range(0, n_carry):
                tl.store(sc_idx_ptr + sc_base + ci, tl.load(sc_cidx_ptr + sc_base + ci))
                tl.store(sc_vis_ptr + sc_base + ci, tl.load(sc_cvis_ptr + sc_base + ci))

            for s3 in range(0, 3):
                vis_s = s3 < k_keep
                b_st = blk_base + s3 * w_l
                sl_s = tl.minimum(tl.maximum(off_l + b_st // w_l, off_l), off_l + tl.maximum(cap_l - 1, 0))
                sl_s = tl.where(vis_s, sl_s, off_l)
                fpos = n_carry + s3
                tl.store(sc_idx_ptr + sc_base + fpos, sl_s)
                tl.store(sc_vis_ptr + sc_base + fpos, tl.where(vis_s, 1, 0))

            n_f = n_carry + 3
            for s in range(0, n_f):
                tl.store(sc_sel_ptr + sc_base + s, 0)

            n_sel = tl.zeros((), dtype=tl.int32)
            if (lvl > 0) & (bw > 0):
                for ci in range(0, 2 * bw):
                    tl.store(sc_cidx_ptr + sc_base + ci, 0)
                    tl.store(sc_cvis_ptr + sc_base + ci, 0)
                for s in range(0, n_f):
                    fv = tl.load(sc_vis_ptr + sc_base + s) != 0
                    if fv:
                        q_evals = q_evals + 1
                        f_i = tl.load(sc_idx_ptr + sc_base + s)
                        rk_off = ((kv_bh * m_cap + f_i) * n_proto + k_tot) * d_k
                        rk_v = tl.load(fb_k_ptr + rk_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        tl.store(sc_sc_ptr + sc_base + s, tl.sum(q_vec * rk_v, axis=0))
                    else:
                        tl.store(sc_sc_ptr + sc_base + s, -float("inf"))

                # Exact V73 Beam-bw lowest-frontier-slot tie-breaking (R2-07) & [lc..., rc...] layout (B01)
                for _pick in range(0, bw):
                    best_s = tl.full((), -1, dtype=tl.int32)
                    best_sc = tl.full((), -float("inf"), dtype=tl.float32)
                    for s in range(0, n_f):
                        fv = tl.load(sc_vis_ptr + sc_base + s) != 0
                        already = tl.load(sc_sel_ptr + sc_base + s) != 0
                        sc_v = tl.load(sc_sc_ptr + sc_base + s)
                        sc_n = tl.where(sc_v == 0.0, 0.0, sc_v)
                        elig = fv & (~already)
                        better = elig & ((best_s < 0) | (sc_n > best_sc))
                        best_s = tl.where(better, s, best_s)
                        best_sc = tl.where(better, sc_n, best_sc)
                    if best_s >= 0:
                        tl.store(sc_sel_ptr + sc_base + best_s, 1)
                        sn_i = tl.load(sc_idx_ptr + sc_base + best_s)
                        lc_i = tl.load(lc_ptr + b * m_cap + sn_i)
                        rc_i = tl.load(rc_ptr + b * m_cap + sn_i)
                        tl.store(sc_cidx_ptr + sc_base + n_sel, lc_i)
                        tl.store(sc_cidx_ptr + sc_base + bw + n_sel, rc_i)
                        tl.store(sc_cvis_ptr + sc_base + n_sel, 1)
                        tl.store(sc_cvis_ptr + sc_base + bw + n_sel, 1)
                        q_splits = q_splits + 1
                        n_sel = n_sel + 1

            for s in range(0, n_f):
                fv = tl.load(sc_vis_ptr + sc_base + s) != 0
                sel = tl.load(sc_sel_ptr + sc_base + s) != 0
                if fv & (~sel):
                    f_i = tl.load(sc_idx_ptr + sc_base + s)
                    base_p = (kv_bh * m_cap + f_i) * n_proto
                    for pk in range(0, n_proto):
                        cnt_p = tl.load(fb_cnt_ptr + base_p + pk).to(tl.float32)
                        if cnt_p > 0.0:
                            gk_off = (base_p + pk) * d_k + d_offs
                            gv_off = (base_p + pk) * d_v + d_offs
                            gk = tl.load(fb_k_ptr + gk_off, mask=d_mask, other=0.0).to(tl.float32)
                            gv = tl.load(fb_v_ptr + gv_off, mask=dv_mask, other=0.0).to(tl.float32)
                            lg = tl.sum(q_vec * gk, axis=0) * inv_sqrt_d
                            m_new = tl.maximum(m_cur, lg)
                            m_safe = tl.where(tl.abs(m_new) != float("inf"), m_new, 0.0)
                            a_cur = tl.where(z_cur > 0.0, tl.exp(m_cur - m_safe), 0.0)
                            a_blk = cnt_p * tl.exp(lg - m_safe)
                            z_cur = a_cur * z_cur + a_blk
                            o_cur = a_cur * o_cur + a_blk * gv
                            m_cur = m_safe

            if (lvl > 0) & (bw > 0):
                n_carry = 2 * bw
            else:
                n_carry = tl.zeros((), dtype=tl.int32)

        o_fin = o_cur / tl.maximum(z_cur, 1e-38)
        out_off = ((b * q_len + qi) * h_q + hq) * d_v
        tl.store(out_ptr + out_off + d_offs, o_fin, mask=dv_mask)
        tl.store(best_ptr + (b * h_q + hq) * q_len + qi, best_r)
        tl.atomic_add(splits_ptr, q_splits)
        tl.atomic_add(evals_ptr, q_evals)
'''

_TRITON_FB_MOD_CACHE: dict[str, Any] = {}


def _load_triton_fixed_beam_module() -> Any | None:
    """Lazily materialize & compile the 1-launch persistent Triton Fixed/Beam megakernel."""
    if "mod" in _TRITON_FB_MOD_CACHE:
        return _TRITON_FB_MOD_CACHE["mod"]
    try:
        import triton  # noqa: F401
    except ImportError:
        _TRITON_FB_MOD_CACHE["mod"] = None
        return None
    digest = hashlib.sha256(_TRITON_FIXED_BEAM_KERNEL_SRC.encode("utf-8")).hexdigest()[:16]
    kpath = Path(tempfile.gettempdir()) / f"chord_v80_triton_fixed_beam_{digest}.py"
    if not kpath.is_file():
        atomic_write_text(kpath, _TRITON_FIXED_BEAM_KERNEL_SRC)
    spec = importlib.util.spec_from_file_location(f"_chord_triton_fb_{digest}", kpath)
    if spec is None or spec.loader is None:
        _TRITON_FB_MOD_CACHE["mod"] = None
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_FB_MOD_CACHE["mod"] = mod
    return mod


def can_use_triton_fixed_beam_cuda(
    q: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    key_valid_mask: Tensor | None,
) -> bool:
    """Return True iff the 1-launch persistent Triton fixed/beam megakernel is eligible on CUDA."""
    bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0
    if (
        q.device.type != "cuda"
        or _is_fake_mode_active()
        or not torch.cuda.is_available()
        or q.dtype == torch.float64
        or key_valid_mask is not None
        or cfg.routing_mode not in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9")
        or 2 * bw + 3 > _MAX_FB_FRONTIER
    ):
        return False
    return _load_triton_fixed_beam_module() is not None


def _validate_fb_triton_inputs(
    q: Tensor,
    k_bhtd: Tensor,
    v_bhtd: Tensor,
    seg_start: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    fb_node_k: Tensor,
    fb_node_v: Tensor,
    fb_node_cnt: Tensor,
    k_tot: int,
    lay: AdaptiveTreeLayoutV80,
) -> None:
    """Fail-closed launch-boundary validation preventing OOB Triton scratch/buffer writes (B02)."""
    if q.ndim != 4 or k_bhtd.ndim != 4 or v_bhtd.ndim != 4 or seg_start.ndim != 2 or q_pos.ndim != 2:
        raise ValueError("Invalid tensor rank for Triton fixed/beam megakernel")
    if not (q.is_floating_point() and k_bhtd.is_floating_point() and v_bhtd.is_floating_point()):
        raise ValueError("q, k_bhtd, v_bhtd must be floating-point tensors")
    if q.dtype == torch.float64:
        raise ValueError("Triton fixed/beam megakernel does not support float64")
    dev = q.device
    if any(t.device != dev for t in (k_bhtd, v_bhtd, seg_start, q_pos, fb_node_k, fb_node_v, fb_node_cnt)):
        raise ValueError("Device mismatch across Triton fixed/beam megakernel inputs")
    bsz, q_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, t_kv = int(k_bhtd.size(1)), int(k_bhtd.size(2))
    d_v = int(v_bhtd.size(3))
    bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0
    if (
        int(k_bhtd.size(0)) != bsz
        or int(k_bhtd.size(3)) != d_k
        or tuple(v_bhtd.shape[:3]) != (bsz, h_kv, t_kv)
        or tuple(seg_start.shape) != (bsz, q_len)
        or tuple(q_pos.shape) != (bsz, q_len)
        or h_kv <= 0
        or h_q <= 0
        or (h_q % h_kv) != 0
        or d_k <= 0
        or d_v <= 0
    ):
        raise ValueError("Shape or GQA mismatch in Triton fixed/beam megakernel inputs")
    if cfg.routing_mode not in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
        raise ValueError(f"Unsupported routing_mode {cfg.routing_mode!r} for Triton fixed/beam megakernel")
    if 2 * bw + 3 > _MAX_FB_FRONTIER:
        raise ValueError(f"Beam frontier 2*{bw}+3 exceeds _MAX_FB_FRONTIER={_MAX_FB_FRONTIER}")
    if (
        tuple(fb_node_k.shape) != (bsz, h_kv, lay.total_slots, k_tot + 1, d_k)
        or tuple(fb_node_v.shape) != (bsz, h_kv, lay.total_slots, k_tot + 1, d_v)
        or tuple(fb_node_cnt.shape) != (bsz, h_kv, lay.total_slots, k_tot + 1)
    ):
        raise ValueError("Fixed/beam tree buffer shape mismatch for Triton megakernel")


def _run_triton_fixed_beam_raw_v80(
    q: Tensor,
    k_bhtd: Tensor,
    v_bhtd: Tensor,
    seg_start: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    fb_node_k: Tensor,
    fb_node_v: Tensor,
    fb_node_cnt: Tensor,
    node_left: Tensor,
    node_right: Tensor,
    k_tot: int,
    lay: AdaptiveTreeLayoutV80,
    lvl_tensors: tuple[Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _validate_fb_triton_inputs(q, k_bhtd, v_bhtd, seg_start, q_pos, cfg, fb_node_k, fb_node_v, fb_node_cnt, k_tot, lay)
    mod = _load_triton_fixed_beam_module()
    if mod is None:
        raise RuntimeError("Triton fixed/beam megakernel module unavailable")
    bsz, q_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, t_kv = int(k_bhtd.size(1)), int(k_bhtd.size(2))
    d_v = int(v_bhtd.size(3))
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    g_rep = h_q // h_kv
    bw = cfg.beam_width if cfg.routing_mode == "beam_mean_k9" else 0

    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)
    k_c = k_bhtd.contiguous()
    v_c = v_bhtd.contiguous()
    ss_c = seg_start.contiguous().to(dtype=torch.int64)
    qp_c = q_pos.contiguous().to(dtype=torch.int64)
    lvl_w, lvl_off, lvl_cap, _ = lvl_tensors

    out_f32 = torch.empty((bsz, q_len, h_q, d_v), device=dev, dtype=work_dt)
    best_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    n_q_ctas = min(q_len, 256)
    tot_ctas = bsz * h_q * n_q_ctas
    sc_shape = (tot_ctas, _MAX_FB_FRONTIER)
    sc_idx = torch.empty(sc_shape, device=dev, dtype=torch.int64)
    sc_vis = torch.empty(sc_shape, device=dev, dtype=torch.int8)
    sc_sc = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_sel = torch.empty(sc_shape, device=dev, dtype=torch.int8)
    sc_cidx = torch.empty(sc_shape, device=dev, dtype=torch.int64)
    sc_cvis = torch.empty(sc_shape, device=dev, dtype=torch.int8)

    block_d = _next_pow2(max(d_k, d_v))
    grid = (bsz * h_q, n_q_ctas)
    mod._triton_fixed_beam_attn_kernel[grid](
        q_bhtd,
        k_c,
        v_c,
        ss_c,
        qp_c,
        fb_node_k.contiguous(),
        fb_node_v.contiguous(),
        fb_node_cnt.contiguous(),
        node_left.contiguous(),
        node_right.contiguous(),
        lvl_w,
        lvl_off,
        lvl_cap,
        out_f32,
        best_all,
        total_splits,
        total_evals,
        sc_idx,
        sc_vis,
        sc_sc,
        sc_sel,
        sc_cidx,
        sc_cvis,
        bsz,
        h_q,
        h_kv,
        g_rep,
        q_len,
        t_kv,
        d_k,
        d_v,
        lay.total_slots,
        k_tot,
        lay.n_levels,
        cfg.sink_tokens,
        cfg.window_size,
        cfg.page_size,
        bw,
        inv_sqrt_d,
        BLOCK_D=block_d,
        MAX_F=_MAX_FB_FRONTIER,
        num_warps=1,
    )
    return out_f32.to(dtype=orig_dt), best_all, total_splits, total_evals


def _build_fb_stats(
    best_all: Tensor,
    total_splits: Tensor,
    total_evals: Tensor,
    cfg: AdaptiveDyadicConfigV80,
) -> AdaptiveAttentionStatsV80:
    bsz, h_q, q_len = int(best_all.size(0)), int(best_all.size(1)), int(best_all.size(2))
    dev = best_all.device
    work_dt = best_all.dtype
    hist = torch.zeros((cfg.extra_page_budget + 1,), device=dev, dtype=torch.int64)
    hist[0] = bsz * h_q * q_len
    return AdaptiveAttentionStatsV80(
        argmax_certified=torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.bool),
        row_unresolved=torch.ones((bsz, h_q, q_len), device=dev, dtype=torch.bool),
        best_exact_raw=best_all,
        max_closed_u=torch.full_like(best_all, float("inf")),
        eta_ub=torch.ones((bsz, h_q, q_len), device=dev, dtype=work_dt),
        max_closed_spread=torch.full_like(best_all, float("inf")),
        tv_bound=torch.ones((bsz, h_q, q_len), device=dev, dtype=work_dt),
        kl_bound=torch.full_like(best_all, float("inf")),
        opened_pages=torch.zeros((bsz, h_q, q_len), device=dev, dtype=torch.int64),
        opened_histogram=hist,
        histogram_overflow=torch.zeros((), device=dev, dtype=torch.int64),
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )


def run_triton_fixed_beam_attn_v80(
    q: Tensor,
    k_bhtd: Tensor,
    v_bhtd: Tensor,
    seg_start: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    fb_node_k: Tensor,
    fb_node_v: Tensor,
    fb_node_cnt: Tensor,
    node_left: Tensor,
    node_right: Tensor,
    k_tot: int,
    lay: AdaptiveTreeLayoutV80,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Execute the 1-launch persistent/resident Triton Fixed/Beam megakernel on CUDA."""
    lvl_tensors = _get_layout_device_tensors(lay, q.device)
    out, best_all, total_splits, total_evals = _run_triton_fixed_beam_raw_v80(
        q,
        k_bhtd,
        v_bhtd,
        seg_start,
        q_pos,
        cfg,
        fb_node_k,
        fb_node_v,
        fb_node_cnt,
        node_left,
        node_right,
        k_tot,
        lay,
        lvl_tensors,
    )
    return out, _build_fb_stats(best_all, total_splits, total_evals, cfg)


def run_triton_fixed_beam_decode_step_v80(
    cache: Any,
    q_new: Tensor,
    ss_q: Tensor,
    q_pos: Tensor,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Execute 1-token Fixed/Beam decode via 1-launch Triton megakernel wrapped in ``CUDAGraph`` replay."""
    lvl_tensors = _get_layout_device_tensors(cache.layout, cache.device)
    fake = _is_fake_mode_active()
    key = (
        "fb_decode",
        cache.cfg.routing_mode,
        cache.bsz,
        cache.h_q,
        cache.h_kv,
        cache.d_k,
        cache.d_v,
        cache.max_seqlen,
        str(cache.dtype),
        cache.cfg.policy_hash(),
        0 if fake else int(cache.k_cache.data_ptr()),
        0 if fake else int(cache.v_cache.data_ptr()),
        0 if fake else int(cache.fb_node_k.data_ptr()),
    )
    out, best_all, total_splits, total_evals = cache.graph_cache.run(
        key,
        (q_new, ss_q, q_pos),
        lambda q_s, ss_s, qp_s: _run_triton_fixed_beam_raw_v80(
            q_s,
            cache.k_cache,
            cache.v_cache,
            ss_s,
            qp_s,
            cache.cfg,
            cache.fb_node_k,
            cache.fb_node_v,
            cache.fb_node_cnt,
            cache.node_left,
            cache.node_right,
            cache.fb_k_tot,
            cache.layout,
            lvl_tensors,
        ),
    )
    stats = _build_fb_stats(best_all, total_splits, total_evals, cache.cfg)
    cache.decode_hist.add_(stats.opened_histogram)
    return out, stats


__all__ = [
    "_TRITON_FIXED_BEAM_KERNEL_SRC",
    "can_use_triton_fixed_beam_cuda",
    "run_triton_fixed_beam_attn_v80",
    "run_triton_fixed_beam_decode_step_v80",
]
