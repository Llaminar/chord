# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3 Exact 4-Way Dense->Chord Bridge Error Attribution (`#1396` North Star Spec).

Zero-conflation Stage 3 attribution with 7B-safe token+vocab chunked FP64 KL (`< 0.4 GiB` workspace at 7B!),
exact `B02` top-8 oracle gating, `B08` strictly causal budget-capped online gating, `B09` per-head operator
MSE, `B10` signed `DHI05` normalizer contrast, `B11` full routing coverage, and `B14` transactional hooks.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.attention_anatomy.counterfactuals import (
    _combine_fixed_chord_with_normalizer_v80,
    _smooth_complement_lse_gpu_v80,
    _topk_remote_peak_component_gpu_v80,
    causal_design_d_smooth_state_gpu_v80,
    compute_counterfactual_4way_output_gpu_v80,
)
from chord_v80.attention_anatomy.dual_role import (
    _causal_budget_capped_gate_v80,
    compute_online_query_gate_features_gpu_v80,
    fit_causal_online_query_gate_scores_gpu_v80,
)
from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    apply_rotary_half_v80,
    build_rope_cos_sin_v80,
    compute_topk_remote_mass_tiled_v80,
)
from chord_v80.attention_anatomy.triton_anatomy_kernels import attn_anatomy_4way_tiled_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.numerics.chunked_kl import exact_vocab_tiled_kl_and_ooc29_cert_v80
from chord_v80.ooc_streaming.triton_ooc_kernels import make_triton_kl_tile_hooks_v80

__all__ = [
    "compute_counterfactual_4way_output_gpu_v80",
    "compute_streamed_terminal_kl_v80",
    "compute_tiled_attention_tv_shift_gpu_v80",
    "run_stage3_bridge_error_attribution_v80",
]


@torch.no_grad()
def compute_streamed_terminal_kl_v80(
    h_teacher: Tensor,
    h_student: Tensor,
    lm_head: nn.Linear,
    *,
    chunk_v: int = 4096,
    token_chunk: int = 512,
    need_per_token: bool = False,
) -> dict[str, Tensor]:
    """7B-safe token-chunked + vocab-tiled FP64 terminal KL (`B14`/`B16`: `< 0.4 GiB` peak, fail-closed cert!)."""
    ht_all = h_teacher.reshape(-1, int(h_teacher.size(-1)))
    hs_all = h_student.reshape(-1, int(h_student.size(-1)))
    m_tot = int(ht_all.size(0))
    w_lm, b_lm = lm_head.weight, lm_head.bias
    v_tot = int(w_lm.size(0))
    c_v = max(1, min(int(chunk_v), v_tot - 1))
    t_blk = max(1, min(int(token_chunk), m_tot))
    dev = ht_all.device

    kl_sum, lb_sum, ub_sum = (torch.zeros((), dtype=torch.float64, device=dev) for _ in range(3))
    all_fin, all_sw = (torch.ones((), dtype=torch.bool, device=dev) for _ in range(2))
    kld_per_tok = torch.zeros((m_tot,), dtype=torch.float64, device=dev) if need_per_token else None
    p1_hook, p2_hook = make_triton_kl_tile_hooks_v80(dev)

    for t0 in range(0, m_tot, t_blk):
        t1 = min(m_tot, t0 + t_blk)
        m_b = t1 - t0
        ht, hs = ht_all[t0:t1], hs_all[t0:t1]

        def _tile_fn(v0: int, v1: int, _ht: Tensor = ht, _hs: Tensor = hs) -> tuple[Tensor, Tensor, Tensor | None]:
            wt = w_lm[v0:v1]
            bt = b_lm[v0:v1] if b_lm is not None else None
            return F.linear(_ht.to(wt.dtype), wt, bt), F.linear(_hs.to(wt.dtype), wt, bt), None

        cert = exact_vocab_tiled_kl_and_ooc29_cert_v80(
            _tile_fn, num_tokens=m_b, vocab_size=v_tot, chunk_v=c_v, device=dev,
            pass1_tile_fn=p1_hook, pass2_tile_fn=p2_hook,
        )
        kl_sum = kl_sum + cert["kl_ts"] * float(m_b)
        lb_sum = lb_sum + cert["kl_ts_lb"] * float(m_b)
        ub_sum = ub_sum + cert["kl_ts_ub"] * float(m_b)
        all_fin = all_fin & cert["all_finite"]
        all_sw = all_sw & cert["ts_sandwich_ok"]

        if need_per_token and kld_per_tok is not None:
            mz = torch.full((m_b,), -float("inf"), dtype=torch.float64, device=dev)
            ms = mz.clone()
            sz = torch.zeros((m_b,), dtype=torch.float64, device=dev)
            ss = torch.zeros((m_b,), dtype=torch.float64, device=dev)
            neg = torch.full((m_b,), -1e30, dtype=torch.float64, device=dev)
            for v0 in range(0, v_tot, c_v):
                v1 = min(v_tot, v0 + c_v)
                zt_r, zs_r, _ = _tile_fn(v0, v1)
                zt, zs = zt_r.to(torch.float64), zs_r.to(torch.float64)
                nmz, nms = torch.maximum(mz, zt.amax(dim=-1)), torch.maximum(ms, zs.amax(dim=-1))
                sz = sz * torch.exp(torch.where(torch.isfinite(mz), mz - nmz, neg)) + torch.exp(
                    zt - nmz.unsqueeze(-1)
                ).sum(dim=-1)
                ss = ss * torch.exp(torch.where(torch.isfinite(ms), ms - nms, neg)) + torch.exp(
                    zs - nms.unsqueeze(-1)
                ).sum(dim=-1)
                mz, ms = nmz, nms
            lse_z = mz + torch.log(sz.clamp_min(1e-300))
            lse_s = ms + torch.log(ss.clamp_min(1e-300))
            kld_b = torch.zeros((m_b,), dtype=torch.float64, device=dev)
            for v0 in range(0, v_tot, c_v):
                v1 = min(v_tot, v0 + c_v)
                zt_r, zs_r, _ = _tile_fn(v0, v1)
                lp_z = zt_r.to(torch.float64) - lse_z.unsqueeze(-1)
                lp_s = zs_r.to(torch.float64) - lse_s.unsqueeze(-1)
                kld_b += (torch.exp(lp_z) * (lp_z - lp_s)).sum(dim=-1)
            kld_per_tok[t0:t1] = kld_b.clamp_min(0.0)

    if not _is_fake_mode_active() and not (bool(all_fin.item()) and bool(all_sw.item())):
        raise RuntimeError("Streamed FP64 KL / OOC29 sandwich certificate failed (`B14` fail-closed)")

    out: dict[str, Tensor] = {
        "kl_mean": kl_sum / float(m_tot),
        "kl_ts_lb": lb_sum / float(m_tot),
        "kl_ts_ub": ub_sum / float(m_tot),
        "ts_sandwich_ok": all_sw,
        "all_finite": all_fin,
    }
    if kld_per_tok is not None:
        out["kld_per_token"] = kld_per_tok
    return out


@torch.no_grad()
def compute_tiled_attention_tv_shift_gpu_v80(
    q_ref: Tensor, k_ref: Tensor, q_pert: Tensor, k_pert: Tensor, *, q_block: int = 256, k_block: int = 256
) -> dict[str, Tensor]:
    """Exact causal downstream attention Total Variation `0.5 * sum |p_pert - p_ref|` (ZERO `[B,H,T,T]` at ANY `T`)."""
    b_sz, h_q, t_len, d_h = (int(q_ref.size(0)), int(q_ref.size(1)), int(q_ref.size(2)), int(q_ref.size(3)))
    g_rep = h_q // int(k_ref.size(1))
    dev = q_ref.device
    acc_dt = torch.float64 if q_ref.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))
    kr_e = k_ref.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k_ref
    kp_e = k_pert.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k_pert
    tv_tok = torch.zeros((b_sz, h_q, t_len), device=dev, dtype=acc_dt)
    neg_inf = -1.0e30
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1
    kb_step = min(int(k_block), max(1, t_len - 1)) if t_len > 1 else 1

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        qb = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        qr_b = q_ref[:, :, q0:q1, :].to(acc_dt)
        qp_b = q_pert[:, :, q0:q1, :].to(acc_dt)
        mr, mp = (torch.full((b_sz, h_q, qb), neg_inf, device=dev, dtype=acc_dt) for _ in range(2))
        lr, lp = (torch.zeros((b_sz, h_q, qb), device=dev, dtype=acc_dt) for _ in range(2))

        for k0 in range(0, q1, kb_step):
            k1 = min(q1, k0 + kb_step)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)
            causal = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
            sr = torch.matmul(qr_b, kr_e[:, :, k0:k1, :].to(acc_dt).transpose(-1, -2)) * scale_f
            sp = torch.matmul(qp_b, kp_e[:, :, k0:k1, :].to(acc_dt).transpose(-1, -2)) * scale_f
            sr_m = torch.where(causal, sr, torch.full_like(sr, neg_inf))
            sp_m = torch.where(causal, sp, torch.full_like(sp, neg_inf))
            nmr, nmp = torch.maximum(mr, sr_m.max(dim=-1).values), torch.maximum(mp, sp_m.max(dim=-1).values)
            er = torch.where(causal, torch.exp(sr_m - nmr.unsqueeze(-1)), torch.zeros_like(sr))
            ep = torch.where(causal, torch.exp(sp_m - nmp.unsqueeze(-1)), torch.zeros_like(sp))
            lr = lr * torch.exp(mr - nmr) + er.sum(dim=-1)
            lp = lp * torch.exp(mp - nmp) + ep.sum(dim=-1)
            mr, mp = nmr, nmp

        inv_lr, inv_lp = 1.0 / lr.clamp_min(1e-300), 1.0 / lp.clamp_min(1e-300)
        acc_tv = torch.zeros((b_sz, h_q, qb), device=dev, dtype=acc_dt)
        for k0 in range(0, q1, kb_step):
            k1 = min(q1, k0 + kb_step)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)
            causal = (k_pos[None, :] <= q_pos[:, None])[None, None, :, :]
            sr = torch.matmul(qr_b, kr_e[:, :, k0:k1, :].to(acc_dt).transpose(-1, -2)) * scale_f
            sp = torch.matmul(qp_b, kp_e[:, :, k0:k1, :].to(acc_dt).transpose(-1, -2)) * scale_f
            dr = torch.where(causal, sr - mr.unsqueeze(-1), torch.full_like(sr, neg_inf))
            dp_s = torch.where(causal, sp - mp.unsqueeze(-1), torch.full_like(sp, neg_inf))
            pr = torch.where(causal, torch.exp(dr.clamp_max(0.0)) * inv_lr.unsqueeze(-1), torch.zeros_like(sr))
            pp = torch.where(causal, torch.exp(dp_s.clamp_max(0.0)) * inv_lp.unsqueeze(-1), torch.zeros_like(sp))
            acc_tv += (pp - pr).abs().sum(dim=-1)
        tv_tok[:, :, q0:q1] = 0.5 * acc_tv

    return {"tv_per_head": tv_tok.mean(dim=(0, 2)), "tv_mean": tv_tok.mean()}


def _extract_last_hidden_v80(model: nn.Module, input_ids: Tensor) -> Tensor:
    """Extract pre-LM-head final hidden states `[B, T, D_model]` strictly WITHOUT materializing `[M, V]` (`B14`)."""
    base = getattr(model, "model", None)
    if base is None and hasattr(model, "get_decoder") and callable(model.get_decoder):
        base = model.get_decoder()
    if base is not None and callable(base):
        out = base(input_ids=input_ids, use_cache=False)
        h = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)
        if isinstance(h, Tensor):
            return h
    raise RuntimeError(
        "Model must expose a callable pre-LM-head backbone (`.model` or `.get_decoder()`) to avoid `[M, V]` alloc"
    )


def _forward_with_layer_counterfactuals_v80(
    model: nn.Module,
    input_ids: Tensor,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    layer_cf_specs: dict[int, Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]],
    *,
    capture_qkv_layers: Sequence[int] = (),
    mse_sink: dict[int, Tensor] | None = None,
) -> tuple[Tensor, dict[int, tuple[Tensor, Tensor, Tensor]]]:
    """Run model forward with dynamic counterfactual `o_proj` pre-hooks (transactional per-submodule `.training`!)."""
    b_sz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    # B14: snapshot EVERY submodule's training state BEFORE eval() or hook registration!
    saved_training = [(m, m.training) for m in model.modules()]
    capture_set = {int(i) for i in capture_qkv_layers}
    active_set = set(layer_cf_specs.keys()) | capture_set
    captured_qkv: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    layer_cache: dict[int, dict[str, Tensor]] = {idx: {} for idx in active_set}
    rope_cache: dict[tuple[int, float, torch.dtype], tuple[Tensor, Tensor]] = {}

    def _get_rope(d_h: int, theta: float, dt: torch.dtype) -> tuple[Tensor, Tensor]:
        rk = (d_h, theta, dt)
        if rk not in rope_cache:
            rope_cache[rk] = build_rope_cos_sin_v80(t_len, d_h, device=dev, dtype=dt, rope_theta=theta)
        return rope_cache[rk]

    try:
        model.eval()
        with ExitStack() as stack:
            for ref in layer_refs:
                li = ref.layer_idx
                if li not in active_set:
                    continue

                def _make_proj_hook(
                    layer_i: int, slot: str, n_heads: int, d_h: int, theta: float, norm_mod: nn.Module | None
                ) -> Callable[..., None]:
                    def _hook(_mod: nn.Module, _inp: Any, out: Tensor) -> None:
                        t4 = out.reshape(b_sz, t_len, n_heads, d_h)
                        if norm_mod is not None:
                            t4 = norm_mod(t4)
                        t4 = t4.transpose(1, 2)
                        if slot in ("q", "k"):
                            cos, sin = _get_rope(d_h, theta, t4.dtype)
                            t4 = apply_rotary_half_v80(t4, cos, sin)
                        layer_cache[layer_i][slot] = t4
                    return _hook

                hq_h = _make_proj_hook(li, "q", ref.num_q_heads, ref.head_dim, ref.rope_theta, ref.q_norm)
                hk_h = _make_proj_hook(li, "k", ref.num_kv_heads, ref.head_dim, ref.rope_theta, ref.k_norm)
                hv_h = _make_proj_hook(li, "v", ref.num_kv_heads, ref.head_dim, ref.rope_theta, None)
                stack.callback(ref.q_proj.register_forward_hook(hq_h).remove)
                stack.callback(ref.k_proj.register_forward_hook(hk_h).remove)
                stack.callback(ref.v_proj.register_forward_hook(hv_h).remove)

                def _make_o_pre_hook(layer_i: int, n_q: int, d_h: int) -> Callable[..., Any]:
                    def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                        c = layer_cache[layer_i]
                        q_t, k_t, v_t = c["q"], c["k"], c["v"]
                        if layer_i in capture_set:
                            captured_qkv[layer_i] = (q_t.detach(), k_t.detach(), v_t.detach())
                        c.clear()
                        if layer_i not in layer_cf_specs:
                            return None
                        o_dense, o_cf = layer_cf_specs[layer_i](q_t, k_t, v_t)
                        if mse_sink is not None:
                            mse_sink[layer_i] = (o_cf - o_dense).to(torch.float64).square().mean(dim=(0, 2, 3))
                        delta = (o_cf - o_dense).transpose(1, 2).reshape(b_sz, t_len, n_q * d_h).to(args[0].dtype)
                        return (args[0] + delta,) + args[1:]
                    return _pre

                o_pre = _make_o_pre_hook(li, ref.num_q_heads, ref.head_dim)
                stack.callback(ref.o_proj.register_forward_pre_hook(o_pre).remove)

            h_out = _extract_last_hidden_v80(model, input_ids)
    finally:
        for m, was_tr in saved_training:
            m.train(was_tr)
    return h_out, captured_qkv


def _forward_with_frozen_attn_outputs_v80(
    model: nn.Module,
    input_ids: Tensor,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    frozen_o_by_layer: dict[int, Tensor],
) -> Tensor:
    """Run forward replacing each attention block's `o_proj` input with frozen fixed-component output (`B10`)."""
    saved_training = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with ExitStack() as stack:
            for ref in layer_refs:
                li = ref.layer_idx
                if li not in frozen_o_by_layer:
                    continue
                fo = frozen_o_by_layer[li]

                def _make_fix(t_fix: Tensor) -> Callable[..., Any]:
                    def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        return (t_fix.to(device=args[0].device, dtype=args[0].dtype),) + args[1:]
                    return _pre

                stack.callback(ref.o_proj.register_forward_pre_hook(_make_fix(fo)).remove)
            h_out = _extract_last_hidden_v80(model, input_ids)
    finally:
        for m, was_tr in saved_training:
            m.train(was_tr)
    return h_out


@torch.no_grad()
def run_stage3_bridge_error_attribution_v80(
    model: nn.Module,
    input_ids: Tensor,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    lm_head: nn.Linear,
    *,
    sink_len: int = 4,
    local_window: int = 64,
    tau_peak: float = 0.01,
    ranks: Sequence[int] = (1, 2, 3),
    b_open_grid: Sequence[int] = (4, 8, 16, 32),
    wake_rates: Sequence[float] = (0.01, 0.05, 0.10, 0.20),
    max_pair_sites: int = 8,
    chunk_v: int = 4096,
    token_chunk: int = 512,
    monitor: Any | None = None,
) -> dict[str, Any]:
    """Run complete Stage 3 exact 4-way Dense->Chord bridge attribution (`E_op, E_role, E_logZ, E_comp`)."""
    h_dense, _ = _forward_with_layer_counterfactuals_v80(model, input_ids, layer_refs, {})

    def _mk_cf(mode: str, **kw: Any) -> Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]:
        return lambda q, k, v: compute_counterfactual_4way_output_gpu_v80(
            q, k, v, mode=mode, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, **kw
        )

    def _kl_of(
        specs: dict[int, Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]],
        *,
        mse_sink: dict[int, Tensor] | None = None,
    ) -> float:
        h_cf, _ = _forward_with_layer_counterfactuals_v80(model, input_ids, layer_refs, specs, mse_sink=mse_sink)
        kl_d = compute_streamed_terminal_kl_v80(h_dense, h_cf, lm_head, chunk_v=chunk_v, token_chunk=token_chunk)
        return 0.0 if _is_fake_mode_active() else float(kl_d["kl_mean"].item())

    def _kl_all(
        fn: Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]], *, mse_sink: dict[int, Tensor] | None = None
    ) -> float:
        return _kl_of({r.layer_idx: fn for r in layer_refs}, mse_sink=mse_sink)

    def _mse_to_dict(ms: dict[int, Tensor]) -> dict[str, list[float]]:
        return {
            str(k): ([0.0] * int(v.numel()) if _is_fake_mode_active() else [float(x) for x in v.cpu().tolist()])
            for k, v in sorted(ms.items())
        }

    # (a) E_op: Smooth Rank-P & Peak B_open under exact dense log Z + per-head MSE (`B09`)
    t_3a = time.perf_counter()
    e_op_smooth: dict[str, float] = {}
    mse_smooth: dict[str, dict[str, list[float]]] = {}
    for p in ranks:
        ms_s: dict[int, Tensor] = {}
        e_op_smooth[f"rank_{int(p)}"] = _kl_all(_mk_cf("smooth_dp_exact_z", rank_p=int(p)), mse_sink=ms_s)
        mse_smooth[f"rank_{int(p)}"] = _mse_to_dict(ms_s)

    e_op_peak: dict[str, float] = {}
    mse_peak: dict[str, dict[str, list[float]]] = {}
    for b in b_open_grid:
        ms_p: dict[int, Tensor] = {}
        e_op_peak[f"B_open_{int(b)}"] = _kl_all(_mk_cf("peak_budget_exact_z", b_open=int(b)), mse_sink=ms_p)
        mse_peak[f"B_open_{int(b)}"] = _mse_to_dict(ms_p)
    if monitor is not None:
        monitor.record_step("stage3a_e_op", time.perf_counter() - t_3a)

    # (b) E_role: Static vs Exact Top-8 Oracle (`B02`) vs Fitted Stage-2 Causal O(T) Online Gate (`B08`)
    t_3b = time.perf_counter()
    kl_static = _kl_all(_mk_cf("mask_peak_conditional", keep_peak_mask=None))

    def _oracle_fn(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        an = attn_anatomy_4way_tiled_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, use_cuda_graph=False
        )
        tk, _ = compute_topk_remote_mass_tiled_v80(
            q, k, an["lse_all"], sink_len=sink_len, local_window=local_window, ks=(8,)
        )
        fire = (tk[8] >= 0.20) & (an["h1_rem"] <= 2.0)
        return compute_counterfactual_4way_output_gpu_v80(
            q, k, v, mode="mask_peak_conditional", sink_len=sink_len, local_window=local_window,
            tau_peak=tau_peak, keep_peak_mask=fire,
        )

    kl_oracle = _kl_all(_oracle_fn)
    wake_pareto: dict[str, dict[str, Any]] = {}
    unsup_pareto: dict[str, dict[str, Any]] = {}
    for wr in wake_rates:
        rr_sup: list[Tensor] = []
        rr_uns: list[Tensor] = []

        def _mk_qg(
            _wr: float, _rr: list[Tensor], *, supervised: bool
        ) -> Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]:
            def _fn(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
                dp1 = causal_design_d_smooth_state_gpu_v80(
                    q, k, v, sink_len=sink_len, local_window=local_window, rank_p=1
                )
                of = compute_online_query_gate_features_gpu_v80(
                    q, k, sink_len=sink_len, local_window=local_window, dp_state_norm=dp1["dp_state_norm"]
                )
                if supervised:
                    an = attn_anatomy_4way_tiled_v80(
                        q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, use_cuda_graph=False
                    )
                    tk, _ = compute_topk_remote_mass_tiled_v80(
                        q, k, an["lse_all"], sink_len=sink_len, local_window=local_window, ks=(8,)
                    )
                    fire = (tk[8] >= 0.20) & (an["h1_rem"] <= 2.0)
                    gate_sc = fit_causal_online_query_gate_scores_gpu_v80(
                        q, of["lse_loc"], of["dp_state_norm"], of["root_ub"], fire
                    )
                else:
                    gate_sc = of["root_ub"] - of["lse_loc"]
                keep_m = _causal_budget_capped_gate_v80(gate_sc, _wr)
                _rr.append(keep_m.to(torch.float64).mean())
                return compute_counterfactual_4way_output_gpu_v80(
                    q, k, v, mode="mask_peak_conditional", sink_len=sink_len, local_window=local_window,
                    tau_peak=tau_peak, keep_peak_mask=keep_m,
                )
            return _fn

        kl_w = _kl_all(_mk_qg(float(wr), rr_sup, supervised=True))
        kl_u = _kl_all(_mk_qg(float(wr), rr_uns, supervised=False))
        def _mean_rate(rr_t: list[Tensor]) -> float:
            return 0.0 if (_is_fake_mode_active() or not rr_t) else float(torch.stack(rr_t).mean().item())

        w_key = f"wake_{int(round(100.0 * wr))}pct"
        wake_pareto[w_key] = {
            "kl": kl_w, "supervision_mode": "causal_online_historical_labels",
            "realized_wake_rate": _mean_rate(rr_sup),
        }
        unsup_pareto[w_key] = {
            "kl": kl_u, "supervision_mode": "standalone_unsupervised_zero_oracle_labels",
            "realized_wake_rate": _mean_rate(rr_uns),
        }
    if monitor is not None:
        monitor.record_step("stage3b_e_role", time.perf_counter() - t_3b)

    # (c) E_logZ: Strictly FROZEN dense-capture components on ONE unified exact top-8 partition (`B10`)!
    t_3c = time.perf_counter()
    b_sz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    frozen_modes: dict[str, dict[int, Tensor]] = {m: {} for m in ("anchor", "z_dense", "z0", "dhi05_z2")}
    c_step = 4
    for c0 in range(0, len(layer_refs), c_step):
        c_refs = layer_refs[c0 : c0 + c_step]
        _, qkv_ref = _forward_with_layer_counterfactuals_v80(
            model, input_ids, c_refs, {}, capture_qkv_layers=[r.layer_idx for r in c_refs]
        )
        for ref in c_refs:
            q_r, k_r, v_r = qkv_ref.pop(ref.layer_idx)
            an_r = attn_anatomy_4way_tiled_v80(
                q_r, k_r, v_r, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, use_cuda_graph=False
            )
            o_d_r = an_r["o_sink"] + an_r["o_loc"] + an_r["o_peak"] + an_r["o_smooth"]
            m_pk_r, o_pk_r, ti_r = _topk_remote_peak_component_gpu_v80(
                q_r, k_r, v_r, an_r["lse_all"], sink_len=sink_len, local_window=local_window, peak_k=8
            )
            lse_sm_r = _smooth_complement_lse_gpu_v80(
                q_r, k_r, sink_len=sink_len, local_window=local_window, exclude_idx_k=ti_r
            )
            dp_r = causal_design_d_smooth_state_gpu_v80(
                q_r, k_r, v_r, sink_len=sink_len, local_window=local_window, rank_p=2, query_peak_indices=ti_r,
            )
            m_sm_r = torch.where(
                dp_r["has_rem"],
                torch.exp((lse_sm_r.to(torch.float64) - an_r["lse_all"].to(torch.float64)).clamp(-80.0, 0.0)).to(
                    an_r["o_sink"].dtype
                ),
                torch.zeros_like(m_pk_r),
            )
            o_dt = ref.o_proj.weight.dtype
            d_flat = ref.num_q_heads * ref.head_dim
            frozen_modes["anchor"][ref.layer_idx] = o_d_r.transpose(1, 2).reshape(b_sz, t_len, d_flat).to(o_dt)
            for nm in ("z_dense", "z0", "dhi05_z2"):
                o_nm = _combine_fixed_chord_with_normalizer_v80(
                    an_r, dp_r, normalizer_mode=nm,
                    m_peak_override=m_pk_r, o_peak_override=o_pk_r, m_smooth_override=m_sm_r,
                )
                frozen_modes[nm][ref.layer_idx] = o_nm.transpose(1, 2).reshape(b_sz, t_len, d_flat).to(o_dt)
            del q_r, k_r, v_r, an_r, dp_r

    def _kl_frozen(mode_key: str) -> float:
        h_f = _forward_with_frozen_attn_outputs_v80(model, input_ids, layer_refs, frozen_modes[mode_key])
        kl_d = compute_streamed_terminal_kl_v80(h_dense, h_f, lm_head, chunk_v=chunk_v, token_chunk=token_chunk)
        return 0.0 if _is_fake_mode_active() else float(kl_d["kl_mean"].item())

    kl_z_anchor = _kl_frozen("anchor")
    kl_z_dense, kl_z0, kl_z2 = _kl_frozen("z_dense"), _kl_frozen("z0"), _kl_frozen("dhi05_z2")
    frozen_modes.clear()
    e_logz_0 = kl_z0 - kl_z_dense
    e_logz_2 = kl_z2 - kl_z_dense
    dhi05_recovered: float | None = (
        (e_logz_0 - e_logz_2) / e_logz_0 if abs(e_logz_0) > 1e-12 else None
    )
    if monitor is not None:
        monitor.record_step("stage3c_e_logz", time.perf_counter() - t_3c)

    # (d) E_comp: Single-layer sum vs all-layer Gamma_comp + FULL routing shifts (`B11`) + C(K,2) matrix
    t_3d = time.perf_counter()
    phi_fn = _mk_cf("smooth_dp_exact_z", rank_p=2)
    single_kls = {r.layer_idx: _kl_of({r.layer_idx: phi_fn}) for r in layer_refs}
    sum_single = sum(single_kls.values())
    # B15 FIX: Never eagerly evaluate `_kl_all(phi_fn)` when `"rank_2"` is already computed in Stage 3a!
    all_layer_kl = e_op_smooth["rank_2"] if "rank_2" in e_op_smooth else _kl_all(phi_fn)
    gamma_comp = all_layer_kl / max(sum_single, 1e-12)

    ranked_sites = sorted(single_kls.keys(), key=lambda li: single_kls[li], reverse=True)
    top_sites = sorted(ranked_sites[: min(max_pair_sites, len(layer_refs))])
    pair_matrix = {
        f"{s1}_{s2}": _kl_of({s1: phi_fn, s2: phi_fn}) - single_kls[s1] - single_kls[s2]
        for i_idx, s1 in enumerate(top_sites)
        for s2 in top_sites[i_idx + 1 :]
    }

    # B11: Inspect ALL top_sites (up to 8) and ALL downstream layers l2 > s1 (zero truncation/subsampling!)
    routing_shifts: list[dict[str, Any]] = []
    all_targets = sorted({r.layer_idx for r in layer_refs if top_sites and r.layer_idx > top_sites[0]})
    if all_targets:
        _, ref_qkv = _forward_with_layer_counterfactuals_v80(
            model, input_ids, layer_refs, {}, capture_qkv_layers=all_targets
        )
        for s1 in top_sites:
            ds = [l2 for l2 in all_targets if l2 > s1]
            if not ds:
                continue
            _, pert_qkv = _forward_with_layer_counterfactuals_v80(
                model, input_ids, layer_refs, {s1: phi_fn}, capture_qkv_layers=ds
            )
            for l2 in ds:
                qr, kr, vr = ref_qkv[l2]
                qp, kp, vp = pert_qkv[l2]

                def _rel_l2(a: Tensor, b: Tensor) -> Tensor:
                    return (a - b).to(torch.float64).square().sum().sqrt() / (
                        b.to(torch.float64).square().sum().sqrt().clamp_min(1e-12)
                    )

                dq_r, dk_r, dv_r = _rel_l2(qp, qr), _rel_l2(kp, kr), _rel_l2(vp, vr)
                tv_res = compute_tiled_attention_tv_shift_gpu_v80(qr, kr, qp, kp)
                routing_shifts.append({
                    "source_layer": int(s1), "target_layer": int(l2),
                    "rel_dq": 0.0 if _is_fake_mode_active() else float(dq_r.item()),
                    "rel_dk": 0.0 if _is_fake_mode_active() else float(dk_r.item()),
                    "rel_dv": 0.0 if _is_fake_mode_active() else float(dv_r.item()),
                    "downstream_attn_tv_mean": 0.0 if _is_fake_mode_active() else float(tv_res["tv_mean"].item()),
                })
            del pert_qkv
        del ref_qkv
    if monitor is not None:
        monitor.record_step("stage3d_e_comp", time.perf_counter() - t_3d)

    return {
        "E_op_smooth": e_op_smooth, "E_op_smooth_per_head_mse": mse_smooth,
        "E_op_peak": e_op_peak, "E_op_peak_per_head_mse": mse_peak,
        "E_role": {
            "kl_static": kl_static, "kl_oracle_gated": kl_oracle, "e_role_gap": kl_static - kl_oracle,
            "query_gated_wake_pareto": wake_pareto, "unsupervised_query_gate_wake_pareto": unsup_pareto,
        },
        "E_logZ": {
            "kl_z_dense_exact_anchor": kl_z_anchor, "kl_z_dense": kl_z_dense, "kl_z0": kl_z0,
            "kl_dhi05_z2": kl_z2, "e_logz_0": e_logz_0, "e_logz_2": e_logz_2,
            "dhi05_fraction_recovered": dhi05_recovered,
        },
        "E_comp": {
            "single_layer_kls": {str(k): v for k, v in single_kls.items()},
            "sum_single_layer_kl": sum_single, "all_layer_simultaneous_kl": all_layer_kl,
            "gamma_comp": gamma_comp, "top_sites": top_sites,
            "pair_superadditivity_matrix": pair_matrix, "downstream_routing_shifts": routing_shifts,
        },
    }
