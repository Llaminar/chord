# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Launcher, eligibility gate, layout cache & CUDA-Graph decode cache for Adaptive Envelope Attention."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    _is_fake_mode_active,
)
from chord_v80.adaptive_retrieval.numerics import (
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
)
from chord_v80.adaptive_retrieval.tree import AdaptiveEnvelopeTreeV80
from chord_v80.adaptive_retrieval.triton_adaptive_src import _load_triton_adaptive_module

_MAX_FRONTIER_SLOTS: int = 32
_LAYOUT_DEV_CACHE: OrderedDict[tuple[Any, ...], tuple[Tensor, Tensor, Tensor, Tensor]] = OrderedDict()


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _seq_to_i64_device(vals: tuple[int, ...], dev: torch.device) -> Tensor:
    """Build small 1-D int64 layout tensor purely on device with zero ``aten.lift_fresh`` (N01)."""
    return torch.cat([torch.full((1,), int(v), device=dev, dtype=torch.int64) for v in vals], dim=0)


def _get_layout_device_tensors(
    lay: AdaptiveTreeLayoutV80,
    dev: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return cached GPU layout tensors `(lvl_w, lvl_off, lvl_cap, lvl_q)` outside CUDA-Graph capture."""
    key = (str(dev), lay.level_widths, lay.level_offsets, lay.level_caps, lay.level_quotas)
    cached = _LAYOUT_DEV_CACHE.get(key)
    if cached is not None:
        _LAYOUT_DEV_CACHE.move_to_end(key)
        return cached
    w_t = _seq_to_i64_device(lay.level_widths or (1,), dev)
    off_t = _seq_to_i64_device(lay.level_offsets or (0,), dev)
    cap_t = _seq_to_i64_device(lay.level_caps or (1,), dev)
    q_t = _seq_to_i64_device(lay.level_quotas or (0,), dev)
    pair = (w_t, off_t, cap_t, q_t)
    if len(_LAYOUT_DEV_CACHE) >= 32:
        _LAYOUT_DEV_CACHE.popitem(last=False)
    _LAYOUT_DEV_CACHE[key] = pair
    return pair


def can_use_triton_adaptive_cuda(
    q: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    lay: AdaptiveTreeLayoutV80,
    *,
    key_valid_mask: Tensor | None,
) -> bool:
    """Return True iff the 1-launch persistent Triton adaptive megakernel is eligible on CUDA."""
    if (
        q.device.type != "cuda"
        or _is_fake_mode_active()
        or not torch.cuda.is_available()
        or q.dtype == torch.float64
        or key_valid_mask is not None
        or cfg.envelope_mode not in ("box_ball_pair", "box_ball")
        or cfg.rope_layout != "split_half"
    ):
        return False
    max_q_j = max(lay.level_quotas, default=0)
    if 2 * max_q_j + 3 > _MAX_FRONTIER_SLOTS:
        return False
    return _load_triton_adaptive_module() is not None


def _pack_stats_tensors(
    out_cast: Tensor,
    cert_b: Tensor,
    unres_b: Tensor,
    best_all: Tensor,
    mcu_all: Tensor,
    eta_all: Tensor,
    sp_all: Tensor,
    tv_all: Tensor,
    kl_all: Tensor,
    opens_all: Tensor,
    hist: Tensor,
    hist_ovf: Tensor,
    total_splits: Tensor,
    total_evals: Tensor,
) -> tuple[Tensor, ...]:
    return (
        out_cast,
        cert_b,
        unres_b,
        best_all,
        mcu_all,
        eta_all,
        sp_all,
        tv_all,
        kl_all,
        opens_all,
        hist,
        hist_ovf,
        total_splits,
        total_evals,
    )


def _unpack_stats_tensors(packed: tuple[Tensor, ...]) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    (
        out_cast,
        cert_b,
        unres_b,
        best_all,
        mcu_all,
        eta_all,
        sp_all,
        tv_all,
        kl_all,
        opens_all,
        hist,
        hist_ovf,
        total_splits,
        total_evals,
    ) = packed
    return out_cast, AdaptiveAttentionStatsV80(
        argmax_certified=cert_b,
        row_unresolved=unres_b,
        best_exact_raw=best_all,
        max_closed_u=mcu_all,
        eta_ub=eta_all,
        max_closed_spread=sp_all,
        tv_bound=tv_all,
        kl_bound=kl_all,
        opened_pages=opens_all,
        opened_histogram=hist,
        histogram_overflow=hist_ovf,
        total_splits=total_splits,
        total_envelope_evals=total_evals,
    )


def _validate_adaptive_triton_inputs(
    q: Tensor,
    k_bhtd: Tensor,
    v_bhtd: Tensor,
    seg_start: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    env_tree: AdaptiveEnvelopeTreeV80,
    lay: AdaptiveTreeLayoutV80,
) -> None:
    """Fail-closed launch-boundary validation preventing OOB Triton scratch/buffer writes (B02)."""
    if q.ndim != 4 or k_bhtd.ndim != 4 or v_bhtd.ndim != 4 or seg_start.ndim != 2 or q_pos.ndim != 2:
        raise ValueError("Invalid tensor rank for Triton adaptive megakernel")
    if not (q.is_floating_point() and k_bhtd.is_floating_point() and v_bhtd.is_floating_point()):
        raise ValueError("q, k_bhtd, v_bhtd must be floating-point tensors")
    if q.dtype == torch.float64:
        raise ValueError("Triton adaptive megakernel does not support float64")
    dev = q.device
    if any(t.device != dev for t in (k_bhtd, v_bhtd, seg_start, q_pos, env_tree.node_lo, env_tree.node_mean_v)):
        raise ValueError("Device mismatch across Triton adaptive megakernel inputs")
    bsz, q_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, t_kv = int(k_bhtd.size(1)), int(k_bhtd.size(2))
    d_v = int(v_bhtd.size(3))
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
        raise ValueError("Shape or GQA mismatch in Triton adaptive megakernel inputs")
    if cfg.envelope_mode not in ("box_ball_pair", "box_ball") or cfg.rope_layout != "split_half":
        raise ValueError("Unsupported envelope_mode or rope_layout for Triton adaptive megakernel")
    max_q_j = max(lay.level_quotas, default=0)
    if 2 * max_q_j + 3 > _MAX_FRONTIER_SLOTS:
        raise ValueError(f"Adaptive frontier 2*{max_q_j}+3 exceeds _MAX_FRONTIER_SLOTS={_MAX_FRONTIER_SLOTS}")
    if (
        tuple(env_tree.node_lo.shape) != (bsz, h_kv, lay.total_slots, d_k)
        or tuple(env_tree.node_mean_v.shape) != (bsz, h_kv, lay.total_slots, d_v)
    ):
        raise ValueError("Envelope tree buffer shape mismatch for Triton adaptive megakernel")


def _run_triton_adaptive_raw_tensors_v80(
    q: Tensor,
    k_bhtd: Tensor,
    v_bhtd: Tensor,
    seg_start: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    env_tree: AdaptiveEnvelopeTreeV80,
    lay: AdaptiveTreeLayoutV80,
    lvl_tensors: tuple[Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, ...]:
    _validate_adaptive_triton_inputs(q, k_bhtd, v_bhtd, seg_start, q_pos, cfg, env_tree, lay)
    mod = _load_triton_adaptive_module()
    if mod is None:
        raise RuntimeError("Triton adaptive megakernel module unavailable")
    bsz, q_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, t_kv = int(k_bhtd.size(1)), int(k_bhtd.size(2))
    d_v = int(v_bhtd.size(3))
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float32
    eps_w = float(torch.finfo(work_dt).eps)
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    c_dot, c_norm_mul, tiny_pad = _rounding_consts(work_dt, d_k)
    g_rep = h_q // h_kv
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (env_tree.node_pair_rho is not None) and (rot_eff >= 2)
    half_r = (rot_eff // 2) if use_pair else 1

    q_bhtd = q.transpose(1, 2).contiguous().to(dtype=work_dt)
    q_norm_ub = _safe_l2_norm_ub(q_bhtd, dim=-1).to(dtype=work_dt).contiguous()
    q_pnorm_ub = (
        _rotary_pair_norms_ub(q_bhtd, rot_eff, cfg.rope_layout).to(dtype=work_dt).contiguous()
        if use_pair
        else torch.zeros((bsz, h_q, q_len, 1), device=dev, dtype=work_dt)
    )
    k_c = k_bhtd.contiguous()
    v_c = v_bhtd.contiguous()
    ss_c = seg_start.contiguous().to(dtype=torch.int64)
    qp_c = q_pos.contiguous().to(dtype=torch.int64)
    lvl_w, lvl_off, lvl_cap, lvl_q = lvl_tensors

    out_f32 = torch.empty((bsz, q_len, h_q, d_v), device=dev, dtype=work_dt)
    cert_u8 = torch.empty((bsz, h_q, q_len), device=dev, dtype=torch.int8)
    unres_u8 = torch.empty((bsz, h_q, q_len), device=dev, dtype=torch.int8)
    best_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    mcu_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    eta_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    sp_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    tv_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    kl_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=work_dt)
    opens_all = torch.empty((bsz, h_q, q_len), device=dev, dtype=torch.int64)
    total_splits = torch.zeros((), device=dev, dtype=torch.int64)
    total_evals = torch.zeros((), device=dev, dtype=torch.int64)

    n_q_ctas = min(q_len, 256)
    tot_ctas = bsz * h_q * n_q_ctas
    sc_shape = (tot_ctas, _MAX_FRONTIER_SLOTS)
    sc_idx = torch.empty(sc_shape, device=dev, dtype=torch.int64)
    sc_vis = torch.empty(sc_shape, device=dev, dtype=torch.int8)
    sc_pl = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_pu = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_u = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_l = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_mdot = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_ns = torch.empty(sc_shape, device=dev, dtype=torch.int64)
    sc_cnt = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_fin = torch.empty(sc_shape, device=dev, dtype=torch.int8)
    sc_sel = torch.empty(sc_shape, device=dev, dtype=torch.int8)
    sc_cidx = torch.empty(sc_shape, device=dev, dtype=torch.int64)
    sc_cvis = torch.empty(sc_shape, device=dev, dtype=torch.int8)
    sc_cl = torch.empty(sc_shape, device=dev, dtype=work_dt)
    sc_cu = torch.empty(sc_shape, device=dev, dtype=work_dt)

    rho_t = (
        env_tree.node_pair_rho.contiguous()
        if (use_pair and env_tree.node_pair_rho is not None)
        else torch.zeros((bsz, h_kv, max(1, lay.total_slots), 1), device=dev, dtype=work_dt)
    )
    block_d = _next_pow2(max(d_k, d_v))
    block_r = _next_pow2(half_r)
    grid = (bsz * h_q, n_q_ctas)
    mod._triton_adaptive_envelope_attn_kernel[grid](
        q_bhtd,
        k_c,
        v_c,
        ss_c,
        qp_c,
        q_norm_ub,
        q_pnorm_ub,
        env_tree.node_lo.contiguous(),
        env_tree.node_hi.contiguous(),
        env_tree.node_mean_k.contiguous(),
        env_tree.node_mean_v.contiguous(),
        env_tree.node_rad.contiguous(),
        rho_t,
        env_tree.node_fin.to(dtype=torch.int8).contiguous(),
        env_tree.node_count.contiguous(),
        env_tree.node_start.contiguous(),
        env_tree.node_left_child.contiguous(),
        env_tree.node_right_child.contiguous(),
        lvl_w,
        lvl_off,
        lvl_cap,
        lvl_q,
        out_f32,
        cert_u8,
        unres_u8,
        best_all,
        mcu_all,
        eta_all,
        sp_all,
        tv_all,
        kl_all,
        opens_all,
        total_splits,
        total_evals,
        sc_idx,
        sc_vis,
        sc_pl,
        sc_pu,
        sc_u,
        sc_l,
        sc_mdot,
        sc_ns,
        sc_cnt,
        sc_fin,
        sc_sel,
        sc_cidx,
        sc_cvis,
        sc_cl,
        sc_cu,
        bsz,
        h_q,
        h_kv,
        g_rep,
        q_len,
        t_kv,
        d_k,
        d_v,
        lay.total_slots,
        half_r,
        lay.n_levels,
        cfg.sink_tokens,
        cfg.window_size,
        cfg.page_size,
        cfg.extra_page_budget,
        inv_sqrt_d,
        c_dot,
        c_norm_mul,
        tiny_pad,
        eps_w,
        use_safe_prune=cfg.use_safe_threshold_prune,
        compute_certs=cfg.compute_certificates,
        use_pair=use_pair,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        MAX_F=_MAX_FRONTIER_SLOTS,
        num_warps=1,
    )

    out_cast = out_f32.to(dtype=orig_dt)
    cert_b = cert_u8.to(dtype=torch.bool)
    unres_b = unres_u8.to(dtype=torch.bool)
    if orig_dt != work_dt and cfg.compute_certificates:
        cast_bad = ~torch.isfinite(out_cast).all(dim=-1).transpose(1, 2)
        cert_b = cert_b & (~cast_bad)
        unres_b = unres_b | cast_bad
        eta_all = torch.where(cast_bad, torch.ones_like(eta_all), eta_all)
        sp_all = torch.where(cast_bad, torch.full_like(sp_all, float("inf")), sp_all)
        tv_all = torch.where(cast_bad, torch.ones_like(tv_all), tv_all)
        kl_all = torch.where(cast_bad, torch.full_like(kl_all, float("inf")), kl_all)

    b_open = cfg.extra_page_budget
    hist = torch.zeros((b_open + 1,), device=dev, dtype=torch.int64)
    flat_op = opens_all.reshape(-1)
    ovf_mask = (flat_op < 0) | (flat_op > b_open)
    hist_ovf = ovf_mask.to(dtype=torch.int64).sum()
    hist.scatter_add_(0, flat_op.clamp(min=0, max=b_open), (~ovf_mask).to(dtype=torch.int64))
    return _pack_stats_tensors(
        out_cast,
        cert_b,
        unres_b,
        best_all,
        mcu_all,
        eta_all,
        sp_all,
        tv_all,
        kl_all,
        opens_all,
        hist,
        hist_ovf,
        total_splits,
        total_evals,
    )


def run_triton_adaptive_envelope_attn_v80(
    q: Tensor,
    k_bhtd: Tensor,
    v_bhtd: Tensor,
    seg_start: Tensor,
    q_pos: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    env_tree: AdaptiveEnvelopeTreeV80,
    lay: AdaptiveTreeLayoutV80,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Execute the 1-launch persistent/resident Triton Adaptive Envelope megakernel on CUDA."""
    lvl_tensors = _get_layout_device_tensors(lay, q.device)
    packed = _run_triton_adaptive_raw_tensors_v80(
        q, k_bhtd, v_bhtd, seg_start, q_pos, cfg, env_tree, lay, lvl_tensors
    )
    return _unpack_stats_tensors(packed)


class CUDAGraphDecodeCacheV80:
    """Bounded LRU ``torch.cuda.CUDAGraph`` capture & replay cache for 1-token adaptive decode (Rule 4)."""

    def __init__(self, device: torch.device, *, max_entries: int = 4) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.device = device
        self.max_entries = max_entries
        self._enabled = (
            device.type == "cuda" and (not _is_fake_mode_active()) and torch.cuda.is_available()
        )
        self._entries: OrderedDict[tuple[Any, ...], tuple[Any, tuple[Tensor, ...], tuple[Tensor, ...]]] = OrderedDict()
        self.captures: int = 0
        self.replays: int = 0

    def run(
        self,
        key: tuple[Any, ...],
        inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
    ) -> tuple[Tensor, ...]:
        if not self._enabled or torch.cuda.is_current_stream_capturing():
            return fn(*inputs)
        stream_id = int(torch.cuda.current_stream(self.device).cuda_stream)
        full_key = (key, stream_id)
        entry = self._entries.get(full_key)
        if entry is not None:
            self._entries.move_to_end(full_key)
            graph, static_in, static_out = entry
            for dst, src in zip(static_in, inputs, strict=True):
                dst.copy_(src)
            graph.replay()
            self.replays += 1
            return tuple(o.clone() for o in static_out)
        static_in = tuple(x.detach().clone() for x in inputs)
        _ = fn(*static_in)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn(*static_in)
        self.captures += 1
        while len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
        self._entries[full_key] = (graph, static_in, static_out)
        graph.replay()
        self.replays += 1
        return tuple(o.clone() for o in static_out)

    def clear(self) -> None:
        self._entries.clear()


def run_triton_adaptive_decode_step_v80(
    cache: Any,
    q_new: Tensor,
    ss_q: Tensor,
    q_pos: Tensor,
    env_tree: AdaptiveEnvelopeTreeV80,
) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
    """Execute 1-token adaptive decode via 1-launch Triton megakernel wrapped in ``CUDAGraph`` replay."""
    lvl_tensors = _get_layout_device_tensors(cache.layout, cache.device)
    fake = _is_fake_mode_active()
    key = (
        "adaptive_decode",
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
        0 if fake else int(env_tree.node_lo.data_ptr()),
    )
    packed = cache.graph_cache.run(
        key,
        (q_new, ss_q, q_pos),
        lambda q_s, ss_s, qp_s: _run_triton_adaptive_raw_tensors_v80(
            q_s, cache.k_cache, cache.v_cache, ss_s, qp_s, cache.cfg, env_tree, cache.layout, lvl_tensors
        ),
    )
    out, stats = _unpack_stats_tensors(packed)
    cache.decode_hist.add_(stats.opened_histogram)
    return out, stats


__all__ = [
    "CUDAGraphDecodeCacheV80",
    "_get_layout_device_tensors",
    "can_use_triton_adaptive_cuda",
    "run_triton_adaptive_decode_step_v80",
    "run_triton_adaptive_envelope_attn_v80",
]
