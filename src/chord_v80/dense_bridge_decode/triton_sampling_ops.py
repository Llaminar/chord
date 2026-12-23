# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Multi-CTA pure-FP32 Triton sampling & speculative-verify launchers + Q30 int64 reference (0 .f64).

Deterministic pure-FP32 ``exp((x - mx) / T)`` with associative Q30 ``int64`` masses (``2^-30``
resolution), Radix-256 multi-CTA nucleus pivot, and Philox-4x32-10 RNG. Exact batch invariance
and order-invariant reductions with zero ``.f64`` instructions and zero Kulisch superaccumulators.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_bridge_decode.triton_sampling_ref import (
    _apply_minp_topp_q30_v80,
    _cdf_sample_q30_2d_v80,
    _check_float_meta,
    _check_int_meta,
    _check_philox_counters_v80,
    _check_real_num,
    _check_strict_int,
    _clear_sample_ws_cache_v80,
    _exact_small_topk_ordered_v80,
    _fmt_val_v80,
    _get_sample_ws_v80,
    _mulhilo_i64_v80,
    _normalize_step_idx_v80,
    _resolve_neg,
    _row_stats_and_probs_f32_v80,
    _safe_exp_scaled_f32_pt_v80,
    _safe_scaled_diff_f32_pt_v80,
    _validate_out_buffers_v80,
    _w_to_q30_pt_v80,
    _write_sampling_outputs_v80,
)
from chord_v80.dense_bridge_decode.triton_sampling_src import (
    _load_triton_sampling_module_v80,
    can_use_triton_sampling_v80,
)

__all__ = [
    "SamplingConfigV80", "SamplingResultV80", "SpecVerifyResultV80",
    "clear_sampling_workspace_cache_v80",
    "philox4x32_10_u32_v80", "philox_uniform_v80", "sample_from_hidden_v80",
    "spec_verify_analytical_emitted_law_v80", "triton_sample_next_token_v80", "triton_spec_verify_sample_v80",
]

_MASK32 = 0xFFFFFFFF
_INV23, _INV24 = 1.0 / float(1 << 23), 1.0 / float(1 << 24)
_INV53, _INV52 = 1.0 / float(1 << 53), 1.0 / float(1 << 52)
_DOM_LIMIT, _ROW_LIMIT = 1 << 30, 1 << 32
_DOM_MASK, _DOM_ACC, _DOM_RES, _DOM_BON = 0x3FFFFFFF, 0x40000000, 0x80000000, 0xC0000000


def clear_sampling_workspace_cache_v80() -> None:
    """Release cached stream-isolated multi-CTA sampling workspace buffers."""
    _clear_sample_ws_cache_v80()


@dataclass(frozen=True)
class SamplingConfigV80:
    """Validated stochastic / greedy sampling configuration (``temperature == 0`` selects greedy)."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    seed: int = 0
    do_sample: bool = False

    def __post_init__(self) -> None:
        if _check_real_num(self.temperature, "temperature") < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {_fmt_val_v80(self.temperature)}")
        _check_strict_int(self.top_k, "top_k", min_val=0, max_lt=_DOM_LIMIT)
        if not (0.0 < _check_real_num(self.top_p, "top_p") <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {_fmt_val_v80(self.top_p)}")
        if not (0.0 <= _check_real_num(self.min_p, "min_p") <= 1.0):
            raise ValueError(f"min_p must be in [0.0, 1.0], got {_fmt_val_v80(self.min_p)}")
        _check_strict_int(self.seed, "seed")
        if not isinstance(self.do_sample, bool):
            raise ValueError(f"do_sample must be a strict bool, got {_fmt_val_v80(self.do_sample)}")

    @property
    def effective_do_sample(self) -> bool:
        return bool(self.do_sample and float(self.temperature) > 0.0)

    def seed_words(self) -> tuple[int, int]:
        return (s := int(self.seed) & 0xFFFFFFFFFFFFFFFF) & _MASK32, (s >> 32) & _MASK32


@dataclass(frozen=True)
class SamplingResultV80:
    tokens: Tensor
    has_nonfin: Tensor
    backend: str


@dataclass(frozen=True)
class SpecVerifyResultV80:
    out_tokens: Tensor
    n_emitted: Tensor
    n_accepted: Tensor
    has_nonfin: Tensor
    backend: str


@torch.no_grad()
def philox4x32_10_u32_v80(
    c0: Tensor, c1: Tensor, c2: Tensor, c3: Tensor, *, seed: int = 0
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact Salmon et al. (2011) Philox-4x32-10 in pure PyTorch ``int64`` (bit-identical to Triton)."""
    s = _check_strict_int(seed, "seed") & 0xFFFFFFFFFFFFFFFF
    c0_t, c1_t, c2_t, c3_t = _check_philox_counters_v80(("c0", c0), ("c1", c1), ("c2", c2), ("c3", c3))
    k0, k1 = s & _MASK32, (s >> 32) & _MASK32
    x0, x1, x2, x3 = (t.to(torch.int64) & _MASK32 for t in torch.broadcast_tensors(c0_t, c1_t, c2_t, c3_t))
    for _ in range(10):
        hi0, lo0 = _mulhilo_i64_v80(x0, 0xD251, 0x1F53)
        hi1, lo1 = _mulhilo_i64_v80(x2, 0xCD9E, 0x8D57)
        x0, x1, x2, x3 = (hi1 ^ x1 ^ k0) & _MASK32, lo1, (hi0 ^ x3 ^ k1) & _MASK32, lo0
        k0, k1 = (k0 + 0x9E3779B9) & _MASK32, (k1 + 0xBB67AE85) & _MASK32
    return x0, x1, x2, x3


@torch.no_grad()
def philox_uniform_v80(
    step_idx: Tensor, row_idx: Tensor, sub_idx: Tensor, *, seed: int = 0, open_unit: bool = False
) -> Tensor:
    """Stateless FP64 Philox-4x32-10 uniform in ``[0, 1)`` (or strictly ``[2^-53, 1-2^-53]`` when ``open_unit``)."""
    s_int = _check_strict_int(seed, "seed")
    if not isinstance(open_unit, bool):
        raise ValueError(f"open_unit must be a strict bool, got {_fmt_val_v80(open_unit)}")
    st_t, rw_t, sb_t = _check_philox_counters_v80(("step_idx", step_idx), ("row_idx", row_idx), ("sub_idx", sub_idx))
    st, rw, sb = torch.broadcast_tensors(st_t.to(torch.int64), rw_t.to(torch.int64), sb_t.to(torch.int64))
    o0, o1, _, _ = philox4x32_10_u32_v80(st & _MASK32, (st >> 32) & _MASK32, rw & _MASK32, sb & _MASK32, seed=s_int)
    if open_unit:
        return (((o0 >> 6) * 67108864 + (o1 >> 6)).to(torch.float64) + 0.5) * _INV52
    return ((o0 >> 5) * 67108864 + (o1 >> 6)).to(torch.float64) * _INV53


def _philox_o0_pt_v80(step_t: Tensor, rows: Tensor, sub: Tensor, *, seed: int) -> Tensor:
    st, rw, sb = torch.broadcast_tensors(step_t.to(torch.int64), rows.to(torch.int64), sub.to(torch.int64))
    o0, _, _, _ = philox4x32_10_u32_v80(st & _MASK32, (st >> 32) & _MASK32, rw & _MASK32, sb & _MASK32, seed=seed)
    return o0


def _philox_u24_q_pt_v80(step_t: Tensor, rows: Tensor, sub: Tensor, *, seed: int) -> Tensor:
    return _philox_o0_pt_v80(step_t, rows, sub, seed=seed) >> 8


def _philox_u01_f32_pt_v80(
    step_t: Tensor, rows: Tensor, sub: Tensor, *, seed: int, open_unit: bool = False
) -> Tensor:
    o0 = _philox_o0_pt_v80(step_t, rows, sub, seed=seed)
    if open_unit:
        return ((o0 >> 9).to(torch.float32) + 0.5) * _INV23
    return (o0 >> 8).to(torch.float32) * _INV24


@torch.no_grad()
def _pytorch_sample_next_token_v80(
    logits: Tensor, config: SamplingConfigV80, step_t: Tensor,
    out_tokens: Tensor | None, out_nonfin: Tensor | None,
) -> SamplingResultV80:
    b_sz, v_sz, dev = int(logits.size(0)), int(logits.size(1)), logits.device
    bad_orig = (torch.isnan(logits) | torch.isposinf(logits)).any(dim=-1)
    x = logits.to(torch.float32)
    fin_m = torch.isfinite(logits) & torch.isfinite(x)
    has_fin = fin_m.any(dim=-1)
    has_nf = bad_orig | (~has_fin)
    x_s = torch.where(fin_m, x, torch.full_like(x, -math.inf))
    tok_z = torch.zeros((b_sz,), device=dev, dtype=torch.int64)
    if not config.effective_do_sample:
        tok = torch.where(has_fin, torch.argmax(x_s, dim=-1), tok_z)
        return SamplingResultV80(*_write_sampling_outputs_v80(tok, has_nf, out_tokens, out_nonfin), "pytorch_ref")
    t_f32, rows = float(config.temperature), torch.arange(b_sz, device=dev, dtype=torch.int64)
    if config.top_k == 0 and config.top_p >= 1.0 and config.min_p <= 0.0:
        v_ar = (torch.arange(v_sz, device=dev, dtype=torch.int64) & _DOM_MASK).unsqueeze(0)
        u_v = _philox_u01_f32_pt_v80(step_t[:, None], rows[:, None], v_ar, seed=config.seed, open_unit=True)
        g_v, z_f32 = -torch.log(-torch.log(u_v)), torch.zeros((b_sz,), device=dev, dtype=torch.float32)
        mx = torch.where(has_fin, x_s.amax(dim=-1), z_f32)
        sd = _safe_scaled_diff_f32_pt_v80(fin_m, x, mx.unsqueeze(1), t_f32) + g_v
        tok = torch.where(has_fin, torch.argmax(torch.where(fin_m, sd, torch.full_like(g_v, -math.inf)), dim=-1), tok_z)
        return SamplingResultV80(*_write_sampling_outputs_v80(tok, has_nf, out_tokens, out_nonfin), "pytorch_ref")
    u_q = _philox_u24_q_pt_v80(step_t, rows, torch.zeros_like(rows), seed=config.seed)
    mp, tp = float(config.min_p), float(config.top_p)
    if 0 < config.top_k <= 128:
        vals, idxs = _exact_small_topk_ordered_v80(x_s, fin_m, min(int(config.top_k), v_sz))
        nuc_wq, _ = _apply_minp_topp_q30_v80(vals, torch.isfinite(vals), has_fin, mp, tp, t_f32)
        idx_a, perm_a = torch.sort(idxs, dim=-1, descending=False, stable=True)
        w_a = torch.gather(nuc_wq, 1, perm_a)
        tok = torch.gather(idx_a, 1, _cdf_sample_q30_2d_v80(w_a, u_q).unsqueeze(1)).squeeze(1)
    else:
        vals, idxs = torch.sort(x_s, dim=-1, descending=True, stable=True)
        fin_ord, ranks_v = torch.isfinite(vals), torch.arange(v_sz, device=dev, dtype=torch.int64).unsqueeze(0)
        in_tk = fin_ord if (config.top_k == 0 or config.top_k >= v_sz) else (fin_ord & (ranks_v < int(config.top_k)))
        nuc_wq, _ = _apply_minp_topp_q30_v80(vals, in_tk, has_fin, mp, tp, t_f32)
        w_asc = torch.zeros((b_sz, v_sz), device=dev, dtype=torch.int64).scatter_(1, idxs, nuc_wq)
        tok = _cdf_sample_q30_2d_v80(w_asc, u_q)
    tok_c = torch.where(has_fin, tok, tok_z)
    return SamplingResultV80(*_write_sampling_outputs_v80(tok_c, has_nf, out_tokens, out_nonfin), "pytorch_ref")


@torch.no_grad()
def triton_sample_next_token_v80(
    logits: Tensor, config: SamplingConfigV80, *,
    step_idx: Tensor | int | None = None, out_tokens: Tensor | None = None, out_nonfin: Tensor | None = None,
) -> SamplingResultV80:
    """Multi-CTA pure-FP32 Triton sampler with Q30 int64 Radix-256 pivot & PyTorch fallback (0 .f64)."""
    if not isinstance(config, SamplingConfigV80):
        raise ValueError(f"config must be SamplingConfigV80, got {_fmt_val_v80(config)}")
    _check_float_meta(logits, "logits")
    if logits.ndim != 2 or int(logits.size(0)) < 1 or int(logits.size(1)) < 1:
        raise ValueError(f"logits must have 2D shape [B>=1, V>=1], got {tuple(logits.shape)}")
    b_sz, v_sz, dev = int(logits.size(0)), int(logits.size(1)), logits.device
    if b_sz >= _ROW_LIMIT or v_sz >= _DOM_LIMIT:
        raise ValueError(f"Dimensions exceed Philox domain limits (B={b_sz} < 2^32, V={v_sz} < 2^30)")
    _validate_out_buffers_v80(logits, step_idx, out_tokens, out_nonfin)
    step_t = _normalize_step_idx_v80(step_idx, b_sz, dev)
    logits = _resolve_neg(logits)
    if can_use_triton_sampling_v80(logits) and (mod := _load_triton_sampling_module_v80()) is not None:
        logits_c, nf_i8 = logits.contiguous(), torch.empty((b_sz,), device=dev, dtype=torch.int8)
        ok_out = out_tokens is not None and out_tokens.is_contiguous()
        tok_buf = out_tokens if ok_out else torch.empty((b_sz,), device=dev, dtype=torch.int64)
        s_lo, s_hi = config.seed_words()
        n_splits = 64 if v_sz >= 4096 else (8 if v_sz >= 512 else 1)
        block_v = 256 if v_sz >= 256 else 64
        nw = 4 if block_v == 256 else 1
        ws = _get_sample_ws_v80(dev, b_sz, n_splits)
        is_greedy = not config.effective_do_sample
        mod._triton_sample_stats_split_kernel[(b_sz, n_splits)](
            logits_c, ws.s_max, ws.s_arg, ws.s_nfin, ws.s_hfin, ws.s_hbad, ws.s_mino, ws.s_maxo,
            v_sz, N_SPLITS=n_splits, BLOCK_V=block_v, num_warps=nw, maxnreg=128, enable_fp_fusion=False,
        )
        mod._triton_sample_stats_reduce_kernel[(b_sz,)](
            ws.s_max, ws.s_arg, ws.s_nfin, ws.s_hfin, ws.s_hbad, ws.s_mino, ws.s_maxo,
            ws.r_max, ws.r_arg, ws.r_nfin, ws.r_hfin, ws.r_hbad, ws.r_mino, ws.r_maxo,
            tok_buf, nf_i8, v_sz, N_SPLITS=n_splits, WRITE_GREEDY=is_greedy,
            num_warps=1, maxnreg=128, enable_fp_fusion=False,
        )
        if is_greedy:
            backend = "triton_topkp"
        elif config.top_k == 0 and config.top_p >= 1.0 and config.min_p <= 0.0:
            t_f32 = float(config.temperature)
            mod._triton_sample_gumbel_split_kernel[(b_sz, n_splits)](
                logits_c, step_t, ws.r_max, ws.r_hfin, ws.s_max, ws.s_arg, ws.s_hfin,
                s_lo, s_hi, t_f32, v_sz, N_SPLITS=n_splits, BLOCK_V=block_v,
                num_warps=nw, maxnreg=128, enable_fp_fusion=False,
            )
            mod._triton_sample_gumbel_reduce_kernel[(b_sz,)](
                ws.s_max, ws.s_arg, ws.s_hfin, ws.r_hfin, ws.r_hbad, tok_buf, nf_i8,
                v_sz, N_SPLITS=n_splits, num_warps=1, maxnreg=128, enable_fp_fusion=False,
            )
            backend = "triton_gumbel"
        else:
            t_f32, mp_f32 = float(config.temperature), float(config.min_p)
            is_bf16 = logits_c.dtype == torch.bfloat16
            shifts = (24, 16) if is_bf16 else (24, 16, 8, 0)
            has_tk = int(config.top_k) > 0
            if has_tk:
                for ri, sh in enumerate(shifts):
                    is_f, is_l = (ri == 0), (ri == len(shifts) - 1)
                    mod._triton_radix_topk_split_kernel[(b_sz, n_splits)](
                        logits_c, ws.r_hfin, ws.r_nfin, ws.prefix, ws.bin_buf, int(config.top_k), v_sz,
                        SHIFT=sh, IS_FIRST=is_f, N_SPLITS=n_splits, BLOCK_V=block_v,
                        num_warps=nw, maxnreg=128, enable_fp_fusion=False,
                    )
                    mod._triton_radix_topk_reduce_kernel[(b_sz,)](
                        ws.r_hfin, ws.r_nfin, ws.r_mino, ws.prefix, ws.gt_acc, ws.bin_buf, ws.tau_k, ws.eq_k,
                        int(config.top_k), v_sz, IS_FIRST=is_f, IS_LAST=is_l, IS_BF16=is_bf16,
                        num_warps=1, maxnreg=128, enable_fp_fusion=False,
                    )
            if float(config.top_p) < 1.0:
                tp_q = max(1, min(1 << 24, int(round(float(config.top_p) * float(1 << 24)))))
                for ri, sh in enumerate(shifts):
                    is_f, is_l = (ri == 0), (ri == len(shifts) - 1)
                    mod._triton_radix_topp_split_kernel[(b_sz, n_splits)](
                        logits_c, ws.r_max, ws.r_hfin, ws.r_maxo, ws.tau_k, ws.prefix, ws.bin_buf,
                        t_f32, mp_f32, v_sz, HAS_TOPK=has_tk, SHIFT=sh, IS_FIRST=is_f,
                        N_SPLITS=n_splits, BLOCK_V=block_v, num_warps=nw, maxnreg=128, enable_fp_fusion=False,
                    )
                    mod._triton_radix_topp_reduce_kernel[(b_sz,)](
                        ws.r_max, ws.r_hfin, ws.r_maxo, ws.tau_k, ws.eq_k, ws.prefix, ws.gt_acc, ws.tgt_q,
                        ws.bin_buf, ws.tau_p, ws.eq_p, t_f32, mp_f32, tp_q,
                        HAS_TOPK=has_tk, SHIFT=sh, IS_FIRST=is_f, IS_LAST=is_l, IS_BF16=is_bf16,
                        num_warps=1, maxnreg=128, enable_fp_fusion=False,
                    )
                tau_p_buf, eq_p_buf = ws.tau_p, ws.eq_p
            elif has_tk:
                tau_p_buf, eq_p_buf = ws.tau_k, ws.eq_k
            else:
                ws.tau_p.fill_(-1)
                ws.eq_p.zero_()
                tau_p_buf, eq_p_buf = ws.tau_p, ws.eq_p
            mod._triton_cdf_split_kernel[(b_sz, n_splits)](
                logits_c, ws.r_max, ws.r_hfin, ws.r_maxo, tau_p_buf, ws.s_nfin, ws.s_arg,
                t_f32, mp_f32, v_sz, N_SPLITS=n_splits, BLOCK_V=block_v,
                num_warps=nw, maxnreg=128, enable_fp_fusion=False,
            )
            mod._triton_cdf_pick_kernel[(b_sz,)](
                logits_c, step_t, ws.r_max, ws.r_hfin, ws.r_hbad, ws.r_maxo,
                tau_p_buf, eq_p_buf, ws.s_nfin, ws.s_arg, tok_buf, nf_i8,
                s_lo, s_hi, t_f32, mp_f32, v_sz, N_SPLITS=n_splits, BLOCK_V=block_v,
                num_warps=nw, maxnreg=128, enable_fp_fusion=False,
            )
            backend = "triton_topkp" if (0 < int(config.top_k) <= 128) else "triton_pivot"
        return SamplingResultV80(*_write_sampling_outputs_v80(tok_buf, nf_i8 != 0, out_tokens, out_nonfin), backend)
    return _pytorch_sample_next_token_v80(logits, config, step_t, out_tokens, out_nonfin)


@torch.no_grad()
def _pytorch_spec_verify_sample_v80(
    target_logits: Tensor, draft_tokens: Tensor, draft_logits: Tensor, sup_sorted: Tensor | None, step_t: Tensor, *,
    temperature: float, seed: int, eff_sample: bool,
) -> SpecVerifyResultV80:
    b_sz, gp1, v_sz = (int(target_logits.size(s)) for s in range(3))
    gamma, dev, t_f32 = gp1 - 1, target_logits.device, float(temperature)
    t_eff, rows = t_f32 if eff_sample else max(t_f32, 1.0), torch.arange(b_sz, device=dev, dtype=torch.int64)
    out_tok = torch.full((b_sz, gp1), -1, device=dev, dtype=torch.int64)
    n_acc = torch.zeros((b_sz,), device=dev, dtype=torch.int64)
    n_emit, rejected = n_acc.clone(), torch.zeros((b_sz,), device=dev, dtype=torch.bool)
    has_bad, sup_bad = rejected.clone(), rejected.clone()
    if sup_sorted is not None:
        oob = ((sup_sorted < 0) | (sup_sorted >= v_sz)).any(dim=-1)
        dup = (sup_sorted[:, 1:] <= sup_sorted[:, :-1]).any(dim=-1) if int(sup_sorted.size(1)) > 1 else sup_bad
        sup_bad, has_bad = oob | dup, has_bad | oob | dup
    for k in range(gamma):
        active, d_tok = ~rejected, draft_tokens[:, k]
        px_all, p_mx, p_z, p_k, p_arg, p_fin, p_bad = _row_stats_and_probs_f32_v80(target_logits[:, k, :], t_eff)
        has_bad = has_bad | (active & (p_bad | (~p_fin)))
        if not eff_sample:
            acc = active & p_fin & (~sup_bad) & (d_tok == p_arg)
            emit_tok = torch.where(acc, d_tok, torch.where(p_fin, p_arg, torch.zeros_like(p_arg)))
        else:
            qx_all, q_mx, q_z, q_raw_p, _, q_fin_r, q_bad = _row_stats_and_probs_f32_v80(draft_logits[:, k, :], t_eff)
            has_bad, q_fin = has_bad | (active & (q_bad | (~q_fin_r))), q_fin_r & (~sup_bad)
            dt_ok, dt_safe = (d_tok >= 0) & (d_tok < v_sz), d_tok.clamp(0, v_sz - 1).unsqueeze(1)
            p_raw = torch.gather(px_all, 1, dt_safe).squeeze(1)
            p_ok = p_fin & dt_ok & torch.isfinite(p_raw)
            if sup_sorted is not None:
                in_v = (sup_sorted >= 0) & (sup_sorted < v_sz) & (~sup_bad).unsqueeze(1) & q_fin.unsqueeze(1)
                sup_safe = torch.where(in_v, sup_sorted, torch.zeros_like(sup_sorted))
                q_full = torch.zeros((b_sz, v_sz), device=dev, dtype=torch.float32).scatter_(
                    1, sup_safe, torch.where(in_v, q_raw_p, torch.zeros_like(q_raw_p))
                )
                q_lf = torch.full((b_sz, v_sz), -math.inf, device=dev, dtype=torch.float32).scatter_(
                    1, sup_safe, torch.where(in_v, qx_all, torch.full_like(qx_all, -math.inf))
                )
                q_raw = torch.gather(q_lf, 1, dt_safe).squeeze(1)
            else:
                q_full = torch.where(q_fin.unsqueeze(1), q_raw_p, torch.zeros_like(q_raw_p))
                q_raw = torch.gather(qx_all, 1, dt_safe).squeeze(1)
            q_ok = q_fin & dt_ok & torch.isfinite(q_raw)
            p_rep = _safe_exp_scaled_f32_pt_v80(p_ok, p_raw, p_mx, t_eff) / p_z
            q_rep = _safe_exp_scaled_f32_pt_v80(q_ok, q_raw, q_mx, t_eff) / q_z
            u_acc = _philox_u01_f32_pt_v80(step_t, rows, torch.full_like(rows, _DOM_ACC | k), seed=seed)
            acc = active & p_fin & (p_rep > 0.0) & (q_rep > 0.0) & ((p_rep >= q_rep) | (u_acc * q_rep < p_rep))
            res_raw = (p_k - q_full).clamp_min(0.0)
            r_max = res_raw.amax(dim=-1, keepdim=True)
            use_res = r_max > 0.0
            r_den = torch.where(use_res, r_max, torch.ones_like(r_max))
            res_q = _w_to_q30_pt_v80(res_raw / r_den)
            pp_q = _w_to_q30_pt_v80(p_k * p_z.unsqueeze(1))
            eff_q = torch.where(use_res, res_q, pp_q)
            u_res_q = _philox_u24_q_pt_v80(step_t, rows, torch.full_like(rows, _DOM_RES | k), seed=seed)
            rep_t = torch.where(p_fin, _cdf_sample_q30_2d_v80(eff_q, u_res_q), torch.zeros_like(d_tok))
            emit_tok = torch.where(acc, d_tok, rep_t)
        out_tok[:, k] = torch.where(active, emit_tok, out_tok[:, k])
        n_acc, n_emit = n_acc + acc.to(torch.int64), torch.where(active, torch.full_like(n_emit, k + 1), n_emit)
        rejected = rejected | (active & (~acc))
    bon_act = ~rejected
    px_b, mx_b, _, _, p_barg, p_bfin, p_bbad = _row_stats_and_probs_f32_v80(target_logits[:, gamma, :], t_eff)
    has_bad = has_bad | (bon_act & (p_bbad | (~p_bfin)))
    if not eff_sample:
        bon_tok = torch.where(p_bfin, p_barg, torch.zeros_like(p_barg))
    else:
        u_bon_q = _philox_u24_q_pt_v80(step_t, rows, torch.full_like(rows, _DOM_BON | gamma), seed=seed)
        fin_b = torch.isfinite(px_b)
        w_bq = _w_to_q30_pt_v80(_safe_exp_scaled_f32_pt_v80(fin_b, px_b, mx_b.unsqueeze(1), t_eff))
        bon_tok = torch.where(p_bfin, _cdf_sample_q30_2d_v80(w_bq, u_bon_q), torch.zeros_like(p_barg))
    out_tok[:, gamma] = torch.where(bon_act, bon_tok, out_tok[:, gamma])
    n_emit = torch.where(bon_act, torch.full_like(n_emit, gp1), n_emit)
    return SpecVerifyResultV80(out_tok, n_emit, n_acc, has_bad, "pytorch_ref")


@torch.no_grad()
def triton_spec_verify_sample_v80(
    target_logits: Tensor, draft_tokens: Tensor, draft_logits: Tensor, *,
    temperature: float = 1.0, seed: int = 0, step_idx: Tensor | int | None = None,
    support_indices: Tensor | None = None, do_sample: bool = True,
) -> SpecVerifyResultV80:
    """Lossless batched pure-FP32 + Q30 speculative verification (Lean #51 ``stateExact``; 0 .f64)."""
    _check_float_meta(target_logits, "target_logits")
    if (
        target_logits.ndim != 3
        or int(target_logits.size(0)) < 1
        or int(target_logits.size(1)) < 2
        or int(target_logits.size(2)) < 1
    ):
        raise ValueError(f"target_logits must have shape [B>=1, gamma+1>=2, V>=1], got {tuple(target_logits.shape)}")
    b_sz, gp1, v_sz = (int(target_logits.size(s)) for s in range(3))
    gamma, dev = gp1 - 1, target_logits.device
    if b_sz >= _ROW_LIMIT or v_sz >= _DOM_LIMIT or gamma >= _DOM_LIMIT:
        raise ValueError(f"Dimensions exceed Philox limits (B={b_sz}<2^32, V={v_sz}<2^30, gamma={gamma}<2^30)")
    _check_float_meta(draft_logits, "draft_logits", dev)
    _check_int_meta(draft_tokens, "draft_tokens", dev)
    if draft_tokens.shape != (b_sz, gamma):
        raise ValueError(f"draft_tokens must have shape ({b_sz}, {gamma}), got {tuple(draft_tokens.shape)}")
    if draft_logits.ndim != 3 or draft_logits.shape[:2] != (b_sz, gamma) or int(draft_logits.size(2)) < 1:
        raise ValueError(f"draft_logits must have shape ({b_sz}, {gamma}, V_draft>=1), got {tuple(draft_logits.shape)}")
    if (v_draft := int(draft_logits.size(2))) >= _DOM_LIMIT:
        raise ValueError(f"draft_logits V_draft={v_draft} exceeds Philox/bsearch limit 2^30")
    if support_indices is not None:
        _check_int_meta(support_indices, "support_indices", dev)
        if support_indices.shape not in ((v_draft,), (b_sz, v_draft)):
            raise ValueError(f"support_indices must have shape ({v_draft},) or ({b_sz}, {v_draft})")
    elif v_draft != v_sz:
        raise ValueError(f"draft_logits V_draft={v_draft} != target V={v_sz} requires support_indices")
    if (t_val := _check_real_num(temperature, "temperature")) < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {_fmt_val_v80(temperature)}")
    s_int = _check_strict_int(seed, "seed")
    if not isinstance(do_sample, bool):
        raise ValueError(f"do_sample must be a strict bool, got {_fmt_val_v80(do_sample)}")
    step_t = _normalize_step_idx_v80(step_idx, b_sz, dev)
    eff_sample = bool(do_sample and t_val > 0.0)
    target_logits, dt_i64 = _resolve_neg(target_logits), _resolve_neg(draft_tokens).to(torch.int64)
    d_logits_ord, sup_sorted = _resolve_neg(draft_logits).contiguous(), None
    if support_indices is not None:
        sup = _resolve_neg(support_indices).to(torch.int64)
        sup_e = sup.unsqueeze(0).expand(b_sz, v_draft).contiguous() if sup.ndim == 1 else sup
        sup_sorted, perm = torch.sort(sup_e, dim=-1, stable=True)
        d_logits_ord = torch.gather(d_logits_ord, 2, perm.unsqueeze(1).expand(b_sz, gamma, v_draft)).contiguous()
    if can_use_triton_sampling_v80(target_logits) and d_logits_ord.dtype == target_logits.dtype:
        if (mod := _load_triton_sampling_module_v80()) is not None:
            t_c, dt_c, is_sl = target_logits.contiguous(), dt_i64.contiguous(), sup_sorted is not None
            sup_c = sup_sorted.contiguous() if is_sl else torch.empty((1,), device=dev, dtype=torch.int64)
            out_tok = torch.empty((b_sz, gp1), device=dev, dtype=torch.int64)
            n_emit = torch.empty((b_sz,), device=dev, dtype=torch.int64)
            n_acc, nf_i8 = n_emit.clone(), torch.empty((b_sz,), device=dev, dtype=torch.int8)
            s_val, t_f = s_int & 0xFFFFFFFFFFFFFFFF, float(t_val if eff_sample else 1.0)
            bs = max(1, int(v_draft).bit_length()) if is_sl else 1
            bv = 256 if v_sz >= 256 else 64
            mod._triton_spec_verify_sample_kernel[(b_sz,)](
                t_c, dt_c, d_logits_ord, sup_c, step_t, out_tok, n_emit, n_acc, nf_i8,
                s_val & _MASK32, (s_val >> 32) & _MASK32, t_f, v_sz, v_draft, gamma,
                DO_SAMPLE=eff_sample, IS_SLICED=is_sl, BSEARCH_STEPS=bs,
                BLOCK_V=bv, num_warps=4 if bv == 256 else 1, maxnreg=128, enable_fp_fusion=False,
            )
            return SpecVerifyResultV80(out_tok, n_emit, n_acc, nf_i8 != 0, "triton_spec_verify")
    return _pytorch_spec_verify_sample_v80(
        target_logits, dt_i64, d_logits_ord, sup_sorted, step_t,
        temperature=t_val, seed=s_int, eff_sample=eff_sample,
    )


@torch.no_grad()
def spec_verify_analytical_emitted_law_v80(
    target_logits_row: Tensor, draft_logits_row: Tensor, *,
    temperature: float = 1.0, support_indices: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Host-validated FP64 analytical emitted law of represented probabilities ``(p, q)``."""
    _check_float_meta(target_logits_row, "target_logits_row")
    _check_float_meta(draft_logits_row, "draft_logits_row", target_logits_row.device)
    t_sz, d_sz = int(target_logits_row.numel()), int(draft_logits_row.numel())
    if target_logits_row.ndim != 1 or draft_logits_row.ndim != 1 or t_sz < 1 or d_sz < 1:
        raise ValueError("target_logits_row and draft_logits_row must be non-empty 1D tensors")
    if (t_f32 := _check_real_num(temperature, "temperature")) <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {_fmt_val_v80(temperature)}")
    sup: Tensor | None = None
    if support_indices is not None:
        _check_int_meta(support_indices, "support_indices", target_logits_row.device)
        if support_indices.ndim != 1 or int(support_indices.size(0)) != d_sz:
            raise ValueError("support_indices must be 1D matching draft_logits_row length")
        sup = _resolve_neg(support_indices).to(torch.int64)
    elif d_sz != t_sz:
        raise ValueError("draft_logits_row length must match target_logits_row without support_indices")
    t_row, d_row = _resolve_neg(target_logits_row), _resolve_neg(draft_logits_row)
    _, _, _, p_t, _, p_fin, p_bad = _row_stats_and_probs_f32_v80(t_row.unsqueeze(0), t_f32)
    _, _, _, q_s, _, q_fin, q_bad = _row_stats_and_probs_f32_v80(d_row.unsqueeze(0), t_f32)
    if bool((p_bad | (~p_fin)).item()) or bool((q_bad | (~q_fin)).item()):
        raise ValueError("target_logits_row and draft_logits_row must contain finite logits without NaN/+inf")
    p = p_t[0].to(torch.float64)
    if sup is not None:
        sup_s, perm = torch.sort(sup)
        dup = bool((sup_s[1:] <= sup_s[:-1]).any().item()) if int(sup_s.size(0)) > 1 else False
        if bool(((sup_s < 0) | (sup_s >= t_sz)).any().item()) or dup:
            raise ValueError("support_indices must contain unique in-range token IDs in [0, V)")
        q = torch.zeros_like(p).scatter_(0, sup_s, q_s[0].to(torch.float64).index_select(0, perm))
    else:
        q = q_s[0].to(torch.float64)
    accepted = torch.minimum(p, q)
    rej_mass = (q - p).clamp_min(0.0).sum()
    res = (p - q).clamp_min(0.0)
    z_r = res.sum()
    res_dist = torch.where(z_r > 0.0, res / torch.where(z_r > 0.0, z_r, torch.ones_like(z_r)), p)
    return accepted + rej_mass * res_dist, p


@torch.no_grad()
def sample_from_hidden_v80(
    hidden_last: Tensor, lm_head: nn.Module, config: SamplingConfigV80, *, step_idx: Tensor | int | None = None
) -> SamplingResultV80:
    """Validate inputs before projecting ``hidden_last`` (``[B, D]`` or ``[B, 1, D]``) through ``lm_head``."""
    if not isinstance(config, SamplingConfigV80):
        raise ValueError(f"config must be SamplingConfigV80, got {_fmt_val_v80(config)}")
    if not callable(lm_head):
        raise ValueError(f"lm_head must be callable, got {_fmt_val_v80(lm_head)}")
    _check_float_meta(hidden_last, "hidden_last")
    if hidden_last.ndim == 2 or (hidden_last.ndim == 3 and int(hidden_last.size(1)) == 1):
        b_sz, d_sz = int(hidden_last.size(0)), int(hidden_last.size(-1))
        if b_sz < 1 or b_sz >= _ROW_LIMIT or d_sz < 1:
            raise ValueError(f"hidden_last has invalid dimensions {tuple(hidden_last.shape)}")
        step_t = _normalize_step_idx_v80(step_idx, b_sz, hidden_last.device)
        h2 = hidden_last[:, 0, :] if hidden_last.ndim == 3 else hidden_last
        return triton_sample_next_token_v80(lm_head(h2), config, step_idx=step_t)
    raise ValueError(f"hidden_last must have shape [B, D] or [B, 1, D], got {tuple(hidden_last.shape)}")
