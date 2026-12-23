# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Vault-sealed post-freeze sequence evaluator with exact marginalization & zero-[M, V] tiled scoring."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.ledgers import CommonVocabMappingV80
from chord_v80.blackbox_recreation.numerics import (
    _abs_prob_diff_f64_v80,
    _bregman_kl_term_f64_v80,
    _dd_add_f64_v80,
    _kl_subnormal_uf_f64_v80,
    _refine_dom_step_logp_f64_v80,
    _two_diff_f64_v80,
    extract_bool_v80,
    extract_float_v80,
)
from chord_v80.blackbox_recreation.tiled_vocab import (
    _eval_student_tiled_v80,
    effective_vocab_tile_v80,
)


def _logsumexp_1d_f64(x: Tensor) -> Tensor:
    """Shift-centered FP64 logsumexp along dim 0 preserving exact -inf when all entries are -inf."""
    m = x.amax(dim=0)
    fin = torch.isfinite(m)
    safe_m = torch.where(fin, m, torch.zeros_like(m))
    e = torch.where(torch.isfinite(x), torch.exp((x - safe_m.unsqueeze(0)).clamp_max(0.0)), torch.zeros_like(x))
    s = e.sum(dim=0)
    return torch.where(fin & (s > 0.0), safe_m + torch.log(s.clamp_min(1.0e-320)), torch.full_like(m, -float("inf")))


__all__ = [
    "HeldOutEvaluatorV80",
]


def _tail_logsumexp_f64(lp_full: Tensor, v_sh: int) -> Tensor:
    """Exact shift-centered FP64 log-prob of OTHER bucket ``lp_full[..., v_sh:]`` (never allocates ``[..., v_sh]``)."""
    if int(lp_full.shape[-1]) > v_sh:
        tail = lp_full[..., v_sh:]
        t_max = tail.amax(dim=-1, keepdim=True)
        t_fin = torch.isfinite(t_max)
        safe_tm = torch.where(t_fin, t_max, torch.zeros_like(t_max))
        s_exp = torch.where(
            torch.isfinite(tail), torch.exp((tail - safe_tm).clamp_max(0.0)), torch.zeros_like(tail)
        ).sum(dim=-1, keepdim=True)
        return torch.where(
            t_fin & (s_exp > 0.0),
            safe_tm + torch.log(s_exp.clamp_min(1.0e-320)),
            torch.full_like(t_max, -float("inf")),
        ).squeeze(-1)
    return torch.full(lp_full.shape[:-1], -float("inf"), device=lp_full.device, dtype=torch.float64)


def _exact_log_softmax_split_f64_v80(z64: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Double-Double shift-centered FP64 ``(zc_hi, zc_lo, log_z_shifted)`` preserving logit precision."""
    rm, am = z64.max(dim=-1, keepdim=True)
    zc_hi, zc_lo = _two_diff_f64_v80(z64, rm)
    is_am = torch.zeros_like(z64, dtype=torch.bool).scatter_(-1, am, True)
    s_nm = torch.where(is_am, torch.zeros_like(zc_hi), torch.exp(zc_hi.clamp_max(0.0))).sum(dim=-1, keepdim=True)
    return zc_hi, zc_lo, torch.log1p(s_nm.clamp_min(0.0))


def _dd_lse_1d_f64(xh: Tensor, xl: Tensor) -> tuple[Tensor, Tensor]:
    """Shift-centered Double-Double logsumexp along dim 0 preserving exact -inf & 106-bit offsets."""
    mh = xh.amax(dim=0)
    fin = torch.isfinite(mh)
    safe_mh = torch.where(fin, mh, torch.zeros_like(mh))
    ml_raw = torch.where(xh == mh.unsqueeze(0), xl, torch.full_like(xl, -float("inf"))).amax(dim=0)
    safe_ml = torch.where(fin & torch.isfinite(ml_raw), ml_raw, torch.zeros_like(ml_raw))
    dh, dl = _dd_add_f64_v80(xh, xl, -safe_mh.unsqueeze(0), -safe_ml.unsqueeze(0))
    lse_r = _logsumexp_1d_f64(dh + dl)
    rh, rl = _dd_add_f64_v80(safe_mh, safe_ml, lse_r, torch.zeros_like(lse_r))
    ok = fin & torch.isfinite(lse_r)
    return torch.where(ok, rh, torch.full_like(mh, -float("inf"))), torch.where(ok, rl, torch.zeros_like(mh))


def _dd_tail_logp_f64(
    zc_h: Tensor, zc_l: Tensor, lzs_nd: Tensor, v_sh: int, lp_tl: Tensor, p_sh: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Double-Double OTHER ``(hi, lo, lzs)`` keeping normalizer separate to prevent 106-bit loss."""
    z0 = torch.zeros_like(lp_tl)
    if int(zc_h.shape[-1]) <= v_sh:
        return lp_tl, z0, z0
    th, tl = zc_h[..., v_sh:], zc_l[..., v_sh:]
    tm_h = th.amax(dim=-1, keepdim=True)
    t_fin = torch.isfinite(tm_h)
    safe_h = torch.where(t_fin, tm_h, torch.zeros_like(tm_h))
    tm_l = torch.where(th == tm_h, tl, torch.full_like(tl, -float("inf"))).amax(dim=-1)
    safe_l = torch.where(t_fin.squeeze(-1) & torch.isfinite(tm_l), tm_l, torch.zeros_like(tm_l))
    dh, dl = _dd_add_f64_v80(th, tl, -safe_h, -safe_l.unsqueeze(-1))
    s_exp = torch.where(torch.isfinite(th), torch.exp((dh + dl).clamp_max(0.0)), 0.0).sum(dim=-1)
    ok_t = t_fin.squeeze(-1) & (s_exp > 0.0)
    shift_t = torch.where(ok_t, torch.log(s_exp.clamp_min(1.0e-320)), torch.zeros_like(s_exp))
    rh, rl = _dd_add_f64_v80(safe_h.squeeze(-1), safe_l, shift_t, torch.zeros_like(shift_t))
    use_dd = ok_t & (~(torch.isfinite(lp_tl) & (p_sh < 0.5) & (lp_tl > -0.7)))
    return torch.where(use_dd, rh, lp_tl), torch.where(use_dd, rl, z0), torch.where(use_dd, lzs_nd, z0)


def _dd_post_step_f64(
    lw_hi: Tensor, lw_lo: Tensor, lw_abs: Tensor, zh: Tensor, zl: Tensor, lzs_v: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Shift-centered Double-Double posterior log-weight update with cancellation bound."""
    zm_h = zh.amax()
    if bool(torch.isfinite(zm_h).item()):
        zm_l = torch.where(zh == zm_h, zl, torch.full_like(zl, -float("inf"))).amax()
        zch, zcl = _dd_add_f64_v80(zh, zl, -zm_h, -zm_l)
    else:
        zch, zcl = zh, zl
    nh, nl = _dd_add_f64_v80(lw_hi, lw_lo, zch, zcl)
    nh, nl = _dd_add_f64_v80(nh.reshape(-1), nl.reshape(-1), -lzs_v, torch.zeros_like(lzs_v))
    return nh, nl, lw_abs.reshape(-1) + zch.reshape(-1).abs() + lzs_v.abs()


def _dd_post_renorm_f64(nh: Tensor, nl: Tensor, n_abs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Renormalize Double-Double posterior weights & verify 106-bit precision on active branches."""
    hm = nh.amax()
    lm = torch.where(nh == hm, nl, torch.full_like(nl, -float("inf"))).amax()
    wh, wl = _dd_add_f64_v80(nh, nl, -hm, -lm)
    lzw = _logsumexp_1d_f64(wh + wl)
    lw_hi, lw_lo = _dd_add_f64_v80(wh, wl, -lzw, torch.zeros_like(lzw))
    lw_abs = n_abs + hm.abs() + lzw.abs()
    eps2 = float(torch.finfo(torch.float64).eps) ** 2
    ok = ((~torch.isfinite(lw_hi)) | (lw_hi < -60.0) | (8.0 * eps2 * lw_abs <= 1.0e-9)).all()
    return lw_hi, lw_lo, lw_abs, ok


def _dd_mc_tv_f64(s_dd: tuple[Tensor, Tensor, Tensor], t_dd: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    """Double-Double sequence log-likelihood ratio & MC-TV with separate normalizer & 106-bit guard."""
    s_hi, s_lo, s_lzs = s_dd
    t_hi, t_lo, t_lzs = t_dd
    bsz, ans_len, dev = int(s_hi.shape[0]), int(s_hi.shape[1]), s_hi.device
    sum_hi = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    sum_lo = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    max_abs = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    for s_i in range(ans_len):
        sh, sl, sz = s_hi[:, s_i], s_lo[:, s_i], s_lzs[:, s_i]
        th, tl, tz = t_hi[:, s_i], t_lo[:, s_i], t_lzs[:, s_i]
        same_z = (sh == th) & (sl == tl)
        dh, dl = _dd_add_f64_v80(sh, sl, -th, -tl)
        dh, dl = torch.where(same_z, 0.0, dh), torch.where(same_z, 0.0, dl)
        dlzs = torch.where(sz == tz, 0.0, tz - sz)
        dh, dl = _dd_add_f64_v80(dh, dl, dlzs, torch.zeros_like(dlzs))
        sum_hi, sum_lo = _dd_add_f64_v80(sum_hi, sum_lo, dh, dl)
        both_fin = torch.isfinite(sh) & torch.isfinite(th)
        step_mx = torch.where(same_z | (~both_fin), 0.0, torch.maximum(sh.abs(), th.abs()))
        max_abs = torch.maximum(max_abs, step_mx)
    diff = sum_hi + sum_lo
    eps2 = float(torch.finfo(torch.float64).eps) ** 2
    diff_ok = (
        (~torch.isfinite(diff)) | (diff.abs() > 60.0) | (16.0 * float(ans_len + 1) * eps2 * max_abs <= 1.0e-9)
    ).all()
    mc_tv = torch.where(
        torch.isnan(diff), torch.ones_like(diff), (-torch.expm1(diff.clamp(min=-700.0, max=700.0))).clamp(0.0, 1.0)
    )
    return mc_tv, diff_ok


def _make_eval_vault() -> tuple[
    Callable[[Callable[[Tensor], Tensor], CommonVocabMappingV80, int], int],
    Callable[[int, Tensor], tuple[Tensor, Tensor, Tensor]],
    Callable[[int], tuple[CommonVocabMappingV80, int]],
    Callable[[int], None],
]:
    """Private closure sealing evaluator teacher callables & metadata (single-handle object exposure)."""
    table: dict[int, tuple[Callable[[Tensor], Tensor], CommonVocabMappingV80, int]] = {}
    counter = [0]

    def register(fn: Callable[[Tensor], Tensor], vm: CommonVocabMappingV80, max_branches: int) -> int:
        if not callable(fn):
            raise ValueError("teacher_logits_fn must be callable")
        counter[0] += 1
        hid = counter[0]
        table[hid] = (fn, vm, int(max_branches))
        return hid

    def get_meta(hid: int) -> tuple[CommonVocabMappingV80, int]:
        _, vm, max_b = table[hid]
        return vm, max_b

    def unregister(hid: int) -> None:
        table.pop(hid, None)

    @torch.no_grad()
    def step_logp(hid: int, seqs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        fn, vm, _ = table[hid]
        logits = fn(seqs)
        exp_sh = (int(seqs.shape[0]), int(seqs.shape[1]), vm.teacher_vocab_size)
        if logits.ndim != 3 or tuple(int(d) for d in logits.shape) != exp_sh:
            raise ValueError(
                f"Teacher logits must have shape {exp_sh} (V_T={vm.teacher_vocab_size}), got {tuple(logits.shape)}"
            )
        if not is_fake(logits) and not bool(torch.isfinite(logits).all().item()):
            raise ValueError("Evaluator received non-finite teacher logits")
        return _exact_log_softmax_split_f64_v80(logits.detach().to(torch.float64))

    return register, step_logp, get_meta, unregister


_EVAL_VAULT_REGISTER, _EVAL_VAULT_STEP_LOGP, _EVAL_VAULT_META, _EVAL_VAULT_UNREGISTER = _make_eval_vault()


class HeldOutEvaluatorV80:
    """Vault-sealed post-freeze evaluator computing exact marginalized common-event sequence divergences.

    Stores ONLY an opaque integer vault handle (ZERO teacher callables or raw teacher logit exposure),
    marginalizes latent private-token histories across ``OTHER`` prefixes via exact forward filtering,
    supports zero-``[M, V_S]`` vocab-tiled student scoring across ALL ``(V_S, V_sh)`` configurations
    (including ``V_sh == V_S - 1`` and ``V_sh == V_S``), matches dense lowest-index argmax tie-breaking,
    and preserves exact ``+inf`` on structural support mismatch.
    """

    def __init__(
        self,
        teacher_logits_fn: Callable[[Tensor], Tensor],
        vocab_map: CommonVocabMappingV80,
        *,
        max_exact_branches: int = 2048,
    ) -> None:
        if isinstance(max_exact_branches, bool) or not isinstance(max_exact_branches, int) or max_exact_branches < 1:
            raise ValueError(f"max_exact_branches must be int >= 1, got {max_exact_branches!r}")
        self._vault_handle: int = _EVAL_VAULT_REGISTER(teacher_logits_fn, vocab_map, int(max_exact_branches))
        weakref.finalize(self, _EVAL_VAULT_UNREGISTER, self._vault_handle)

    @staticmethod
    def _normalize_to_common_suffix(sequences: Tensor, prompt_len: int, v_sh: int, v_max: int) -> Tensor:
        """Normalize generated suffix onto common-event alphabet ``{0..V_sh-1, OTHER=V_sh}``."""
        if sequences.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"sequences must be int32/int64, got {sequences.dtype}")
        seq64 = sequences.to(torch.int64)
        if not is_fake(seq64):
            p_lo, p_hi = int(seq64[:, :prompt_len].amin().item()), int(seq64[:, :prompt_len].amax().item())
            if p_lo < 0 or p_hi >= v_sh:
                raise ValueError(f"Prompt tokens must lie in shared vocab [0, {v_sh}), got [{p_lo}, {p_hi}]")
            g_lo, g_hi = int(seq64[:, prompt_len:].amin().item()), int(seq64[:, prompt_len:].amax().item())
            if g_lo < 0 or g_hi >= max(v_max, v_sh + 1):
                raise ValueError(f"Generated tokens out of range [0, {max(v_max, v_sh + 1)}), got [{g_lo}, {g_hi}]")
        gen = seq64[:, prompt_len:]
        gen_c = torch.where(gen < v_sh, gen, torch.full_like(gen, v_sh))
        return torch.cat([seq64[:, :prompt_len], gen_c], dim=1)

    @torch.no_grad()
    def _marginalize_tiled_law(
        self,
        split_logp_fn: Callable[[Tensor], tuple[Tensor, Tensor, Tensor]],
        common_seqs: Tensor,
        *,
        prompt_len: int,
        v_model: int,
        tile_step: int,
    ) -> tuple[list[tuple[int, int, Tensor, Tensor]], Tensor, Tensor, bool, tuple[Tensor, Tensor, Tensor], Tensor]:
        """Exact forward-algorithm marginalization stored in tiles of width ``<= tile_step`` (zero ``[*, V_sh]``)."""
        vm, max_branches = _EVAL_VAULT_META(self._vault_handle)
        v_sh = vm.shared_vocab_size
        bsz, t_len = int(common_seqs.shape[0]), int(common_seqs.shape[1])
        ans_len, dev = t_len - prompt_len, common_seqs.device
        tgt = common_seqs[:, prompt_len:t_len]
        safe_tgt = tgt.clamp_max(v_sh - 1)
        spans = [(st, min(v_sh, st + tile_step)) for st in range(0, v_sh, tile_step)]
        cond_prefix = common_seqs[:, prompt_len : t_len - 1]
        has_cond_other = False if (ans_len <= 1 or is_fake(cond_prefix)) else bool((cond_prefix >= v_sh).any().item())
        if not has_cond_other:
            inp = common_seqs.clone()
            inp[:, -1] = torch.where(inp[:, -1] < v_sh, inp[:, -1], torch.zeros_like(inp[:, -1]))
            zc_hi, zc_lo, lzs_all = split_logp_fn(inp)
            zc_h_sl = zc_hi[:, prompt_len - 1 : t_len - 1, :]
            zc_l_sl = zc_lo[:, prompt_len - 1 : t_len - 1, :]
            lzs_sl = lzs_all[:, prompt_len - 1 : t_len - 1, :]
            lp_all = zc_h_sl - lzs_sl
            lp_tl = _tail_logsumexp_f64(lp_all, v_sh)
            tiles = [
                (
                    st,
                    en,
                    lp_all[..., st:en],
                    torch.where(torch.isfinite(lp_all[..., st:en]), torch.exp(lp_all[..., st:en].clamp_max(0.0)), 0.0),
                )
                for st, en in spans
            ]
            p_sh = torch.zeros_like(lp_tl)
            for _, _, _, pt_i in tiles:
                p_sh = p_sh + pt_i.sum(dim=-1)
            lp_tl = torch.where(
                torch.isfinite(lp_tl) & (p_sh < 0.5) & (lp_tl > -0.7), torch.log1p(-p_sh.clamp(0.0, 0.5)), lp_tl
            )
            p_tl = torch.where(torch.isfinite(lp_tl), torch.exp(lp_tl.clamp_max(0.0)), 0.0)
            lzs_2d = lzs_sl.squeeze(-1)
            gt_h = zc_h_sl.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
            gt_l = zc_l_sl.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
            tl_hi, tl_lo, tl_lz = _dd_tail_logp_f64(zc_h_sl, zc_l_sl, lzs_2d, v_sh, lp_tl, p_sh)
            tok_hi = torch.where(tgt < v_sh, gt_h, tl_hi)
            tok_lo = torch.where(tgt < v_sh, gt_l, tl_lo)
            tok_lz = torch.where(tgt < v_sh, lzs_2d, tl_lz)
            return tiles, lp_tl, p_tl, True, (tok_hi, tok_lo, tok_lz), torch.isfinite(zc_h_sl).all()

        out_tiles = [
            torch.full((bsz, ans_len, en - st), -float("inf"), device=dev, dtype=torch.float64) for st, en in spans
        ]
        out_tl = torch.full((bsz, ans_len), -float("inf"), device=dev, dtype=torch.float64)
        tok_hi = torch.full((bsz, ans_len), -float("inf"), device=dev, dtype=torch.float64)
        tok_lo = torch.zeros((bsz, ans_len), device=dev, dtype=torch.float64)
        tok_lz = torch.zeros((bsz, ans_len), device=dev, dtype=torch.float64)
        dd_ok = torch.ones((), device=dev, dtype=torch.bool)
        eps2 = float(torch.finfo(torch.float64).eps) ** 2
        n_priv = max(0, v_model - v_sh)
        priv_ids = torch.arange(v_sh, v_sh + n_priv, device=dev, dtype=torch.int64)
        exact_all = True

        for b_idx in range(bsz):
            seq_b = common_seqs[b_idx]
            if not bool((seq_b[prompt_len : t_len - 1] >= v_sh).any().item()):
                inp_b = seq_b.clone().unsqueeze(0)
                inp_b[:, -1] = torch.where(inp_b[:, -1] < v_sh, inp_b[:, -1], torch.zeros_like(inp_b[:, -1]))
                zch_b, zcl_b, lzs_b = split_logp_fn(inp_b)
                zch_sl = zch_b[0, prompt_len - 1 : t_len - 1, :]
                zcl_sl = zcl_b[0, prompt_len - 1 : t_len - 1, :]
                lzs_sl = lzs_b[0, prompt_len - 1 : t_len - 1, :]
                dd_ok = dd_ok & torch.isfinite(zch_sl).all()
                lp_b = zch_sl - lzs_sl
                p_sh_b = torch.zeros((ans_len,), device=dev, dtype=torch.float64)
                for t_i, (st, en) in enumerate(spans):
                    sl_b = lp_b[:, st:en]
                    out_tiles[t_i][b_idx] = sl_b
                    p_sh_b = p_sh_b + torch.where(torch.isfinite(sl_b), torch.exp(sl_b.clamp_max(0.0)), 0.0).sum(dim=-1)
                lp_tl_b = _tail_logsumexp_f64(lp_b, v_sh)
                out_tl[b_idx] = torch.where(
                    torch.isfinite(lp_tl_b) & (p_sh_b < 0.5) & (lp_tl_b > -0.7),
                    torch.log1p(-p_sh_b.clamp(0.0, 0.5)),
                    lp_tl_b,
                )
                lzs_1d_b = lzs_sl.squeeze(-1)
                gt_h_b = zch_sl.gather(-1, safe_tgt[b_idx].unsqueeze(-1)).squeeze(-1)
                gt_l_b = zcl_sl.gather(-1, safe_tgt[b_idx].unsqueeze(-1)).squeeze(-1)
                tl_h_b, tl_l_b, tl_z_b = _dd_tail_logp_f64(zch_sl, zcl_sl, lzs_1d_b, v_sh, out_tl[b_idx], p_sh_b)
                tok_hi[b_idx] = torch.where(tgt[b_idx] < v_sh, gt_h_b, tl_h_b)
                tok_lo[b_idx] = torch.where(tgt[b_idx] < v_sh, gt_l_b, tl_l_b)
                tok_lz[b_idx] = torch.where(tgt[b_idx] < v_sh, lzs_1d_b, tl_z_b)
                continue
            hist = seq_b[:prompt_len].unsqueeze(0)
            lw_hi = torch.zeros((1,), device=dev, dtype=torch.float64)
            lw_lo = torch.zeros((1,), device=dev, dtype=torch.float64)
            lw_abs = torch.zeros((1,), device=dev, dtype=torch.float64)
            for s_i in range(ans_len):
                zch_all, zcl_all, lzs_all = split_logp_fn(hist)
                zch_st, zcl_st, lzs_st = zch_all[:, -1, :], zcl_all[:, -1, :], lzs_all[:, -1, :]
                dd_ok = dd_ok & torch.isfinite(zch_st).all()
                lp_step = zch_st - lzs_st
                l_tl = _tail_logsumexp_f64(lp_step, v_sh)
                lw_eff = lw_hi + lw_lo
                step_tiles = [_logsumexp_1d_f64(lw_eff.unsqueeze(-1) + lp_step[:, st:en]) for st, en in spans]
                step_tl = _logsumexp_1d_f64(lw_eff + l_tl)
                step_tiles, step_tl = _refine_dom_step_logp_f64_v80(step_tiles, step_tl)
                for t_i, st_lp in enumerate(step_tiles):
                    out_tiles[t_i][b_idx, s_i] = st_lp
                out_tl[b_idx, s_i] = step_tl
                tgt_id = int(tgt[b_idx, s_i].item())
                lzs_1d = lzs_st.squeeze(-1)
                if tgt_id < v_sh or not bool((step_tl > -0.7).item()):
                    if tgt_id < v_sh:
                        zh_g, zl_g, lz_g = zch_st[:, tgt_id], zcl_st[:, tgt_id], lzs_1d
                    else:
                        zh_g, zl_g, lz_g = _dd_tail_logp_f64(zch_st, zcl_st, lzs_1d, v_sh, l_tl, torch.ones_like(l_tl))
                    if bool((lz_g == lz_g[0]).all().item()):
                        th_s, tl_s = _dd_lse_1d_f64(*_dd_add_f64_v80(lw_hi, lw_lo, zh_g, zl_g))
                        tok_hi[b_idx, s_i], tok_lo[b_idx, s_i], tok_lz[b_idx, s_i] = th_s, tl_s, lz_g[0]
                    else:
                        dd_ok = dd_ok & ((lz_g == 0.0) | (8.0 * eps2 * zh_g.abs() <= 1.0e-9)).all()
                        bh, bl = _dd_add_f64_v80(zh_g, zl_g, -lz_g, torch.zeros_like(lz_g))
                        tok_hi[b_idx, s_i], tok_lo[b_idx, s_i] = _dd_lse_1d_f64(*_dd_add_f64_v80(lw_hi, lw_lo, bh, bl))
                else:
                    tok_hi[b_idx, s_i] = step_tl
                if s_i == ans_len - 1:
                    break
                obs_c = int(seq_b[prompt_len + s_i].item())
                if obs_c < v_sh:
                    nh, nl, n_abs = _dd_post_step_f64(lw_hi, lw_lo, lw_abs, zch_st[:, obs_c], zcl_st[:, obs_c], lzs_1d)
                    hist = torch.cat(
                        [hist, torch.full((int(hist.shape[0]), 1), obs_c, device=dev, dtype=torch.int64)], dim=1
                    )
                else:
                    if n_priv == 0:
                        break
                    k_cur = int(hist.shape[0])
                    zh_p, zl_p = zch_st[:, v_sh:], zcl_st[:, v_sh:]
                    nh, nl, n_abs = _dd_post_step_f64(
                        lw_hi.unsqueeze(-1).expand_as(zh_p),
                        lw_lo.unsqueeze(-1).expand_as(zh_p),
                        lw_abs.unsqueeze(-1).expand_as(zh_p),
                        zh_p,
                        zl_p,
                        lzs_1d.repeat_interleave(n_priv),
                    )
                    hist = torch.cat(
                        [hist.repeat_interleave(n_priv, dim=0), priv_ids.repeat(k_cur).unsqueeze(1)], dim=1
                    )
                if not bool(torch.isfinite(nh).any().item()):
                    dd_ok = torch.zeros((), device=dev, dtype=torch.bool)
                    break
                if int(nh.shape[0]) > max_branches:
                    exact_all = False
                    _, top_idx = torch.topk(nh + nl, k=max_branches, dim=0)
                    nh, nl, n_abs = (
                        nh.index_select(0, top_idx),
                        nl.index_select(0, top_idx),
                        n_abs.index_select(0, top_idx),
                    )
                    hist = hist.index_select(0, top_idx)
                lw_hi, lw_lo, lw_abs, step_ok = _dd_post_renorm_f64(nh, nl, n_abs)
                dd_ok = dd_ok & step_ok

        p_tl = torch.where(torch.isfinite(out_tl), torch.exp(out_tl.clamp_max(0.0)), 0.0)
        tiles = [
            (st, en, lt, torch.where(torch.isfinite(lt), torch.exp(lt.clamp_max(0.0)), 0.0))
            for (st, en), lt in zip(spans, out_tiles, strict=True)
        ]
        return tiles, out_tl, p_tl, exact_all, (tok_hi, tok_lo, tok_lz), dd_ok

    @torch.no_grad()
    def _eval_on_trajectories(
        self,
        student_logits_fn: Callable[[Tensor], Tensor] | None,
        sequences: Tensor,
        *,
        prompt_len: int,
        student_tiled_head: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if sequences.ndim != 2 or int(sequences.shape[0]) == 0:
            raise ValueError(f"sequences must be non-empty 2D [B, T], got {tuple(sequences.shape)}")
        t_len = int(sequences.shape[1])
        if isinstance(prompt_len, bool) or not isinstance(prompt_len, int) or prompt_len < 1 or prompt_len >= t_len:
            raise ValueError(f"prompt_len must satisfy 1 <= prompt_len < T={t_len}, got {prompt_len!r}")

        vm, max_branches = _EVAL_VAULT_META(self._vault_handle)
        v_sh, v_t, v_s = vm.shared_vocab_size, vm.teacher_vocab_size, vm.student_vocab_size
        common_seqs = self._normalize_to_common_suffix(sequences, prompt_len, v_sh, max(v_t, v_s))
        tgt = common_seqs[:, prompt_len:t_len]

        def _teacher_logp(seqs_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            return _EVAL_VAULT_STEP_LOGP(self._vault_handle, seqs_in)

        if student_tiled_head is not None:
            step = effective_vocab_tile_v80(v_s, int(student_tiled_head.get("tile_v", 16)))
            t_tiles, t_lp_tl, t_p_tl, t_exact, t_tok_dd, t_dd_ok = self._marginalize_tiled_law(
                _teacher_logp, common_seqs, prompt_len=prompt_len, v_model=v_t, tile_step=step
            )
            return _eval_student_tiled_v80(
                student_tiled_head,
                common_seqs,
                prompt_len=prompt_len,
                v_sh=v_sh,
                v_s=v_s,
                step=step,
                max_branches=max_branches,
                t_tiles=t_tiles,
                t_lp_tl=t_lp_tl,
                t_p_tl=t_p_tl,
                t_exact=t_exact,
                tgt=tgt,
                t_tok_dd=t_tok_dd,
                t_dd_ok=t_dd_ok,
                dd_ops={
                    "lse_1d": _dd_lse_1d_f64,
                    "lse_f64": _logsumexp_1d_f64,
                    "post_step": _dd_post_step_f64,
                    "post_renorm": _dd_post_renorm_f64,
                    "mc_tv": _dd_mc_tv_f64,
                },
            )

        if student_logits_fn is None:
            raise ValueError("Provide either student_logits_fn or student_tiled_head")

        def _student_logp(seqs_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            s_raw = student_logits_fn(seqs_in)
            exp_s = (int(seqs_in.shape[0]), int(seqs_in.shape[1]), v_s)
            if s_raw.ndim != 3 or tuple(int(d) for d in s_raw.shape) != exp_s:
                raise ValueError(f"Student logits must have shape {exp_s} (V_S={v_s}), got {tuple(s_raw.shape)}")
            if not is_fake(s_raw) and not bool(torch.isfinite(s_raw).all().item()):
                raise ValueError("Evaluator received non-finite student logits")
            return _exact_log_softmax_split_f64_v80(s_raw.detach().to(torch.float64))

        t_tiles, t_lp_tl, t_p_tl, t_exact, t_tok_dd, t_dd_ok = self._marginalize_tiled_law(
            _teacher_logp, common_seqs, prompt_len=prompt_len, v_model=v_t, tile_step=v_sh
        )
        s_tiles, s_lp_tl, s_p_tl, s_exact, s_tok_dd, s_dd_ok = self._marginalize_tiled_law(
            _student_logp, common_seqs, prompt_len=prompt_len, v_model=v_s, tile_step=v_sh
        )
        t_lp_sh, t_p_sh = t_tiles[0][2], t_tiles[0][3]
        s_lp_sh, s_p_sh = s_tiles[0][2], s_tiles[0][3]
        fwd_step = _bregman_kl_term_f64_v80(t_p_sh, t_lp_sh, s_p_sh, s_lp_sh).sum(-1) + _bregman_kl_term_f64_v80(
            t_p_tl, t_lp_tl, s_p_tl, s_lp_tl
        )
        rev_step = _bregman_kl_term_f64_v80(s_p_sh, s_lp_sh, t_p_sh, t_lp_sh).sum(-1) + _bregman_kl_term_f64_v80(
            s_p_tl, s_lp_tl, t_p_tl, t_lp_tl
        )
        tv_step = 0.5 * (
            _abs_prob_diff_f64_v80(t_p_sh, t_lp_sh, s_p_sh, s_lp_sh).sum(-1)
            + _abs_prob_diff_f64_v80(t_p_tl, t_lp_tl, s_p_tl, s_lp_tl)
        )
        mc_tv, diff_ok = _dd_mc_tv_f64(s_tok_dd, t_tok_dd)
        sh_max_p, sh_argm = s_p_sh.max(dim=-1)
        best_id = torch.where(s_p_tl > sh_max_p, torch.full_like(sh_argm, v_sh), sh_argm)
        kl_uf_t = (
            _kl_subnormal_uf_f64_v80(t_lp_sh, s_lp_sh).any()
            | _kl_subnormal_uf_f64_v80(s_lp_sh, t_lp_sh).any()
            | _kl_subnormal_uf_f64_v80(t_lp_tl, s_lp_tl).any()
            | _kl_subnormal_uf_f64_v80(s_lp_tl, t_lp_tl).any()
        )
        dist_ok = (~kl_uf_t) & t_dd_ok & s_dd_ok & diff_ok
        return {
            "fwd_seq": fwd_step.sum(dim=-1),
            "fwd_step": fwd_step.mean(dim=-1),
            "rev_seq": rev_step.sum(dim=-1),
            "rev_step": rev_step.mean(dim=-1),
            "tv_step": tv_step.mean(dim=-1),
            "mc_seq_tv": mc_tv,
            "per_seq_token_agreement": (best_id == tgt).to(torch.float64).mean(dim=-1),
            "fwd_support_mismatch": (~torch.isfinite(fwd_step)).any(),
            "rev_support_mismatch": (~torch.isfinite(rev_step)).any(),
            "distribution_valid": dist_ok,
            "exact_marginalized": t_exact and s_exact and extract_bool_v80(dist_ok, fake_default=True),
        }

    @torch.no_grad()
    def evaluate_sequence_divergence(
        self,
        student_logits_fn: Callable[[Tensor], Tensor] | None,
        teacher_sequences: Tensor,
        *,
        prompt_len: int,
        student_sequences: Tensor | None = None,
        student_tiled_head: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate forward KL & MC sequence TV on ``teacher_sequences`` and reverse KL on ``student_sequences``."""
        t_res = self._eval_on_trajectories(
            student_logits_fn, teacher_sequences, prompt_len=prompt_len, student_tiled_head=student_tiled_head
        )
        if student_sequences is not None:
            s_res = self._eval_on_trajectories(
                student_logits_fn, student_sequences, prompt_len=prompt_len, student_tiled_head=student_tiled_head
            )
            rev_on_stu = True
        else:
            s_res = t_res
            rev_on_stu = False

        b_cnt = max(1, int(teacher_sequences.shape[0]))
        tv_std = extract_float_v80(t_res["mc_seq_tv"].std(unbiased=False), fake_default=0.02) if b_cnt > 1 else 0.0
        fwd_mm = extract_bool_v80(t_res["fwd_support_mismatch"], fake_default=False)
        rev_mm = extract_bool_v80(s_res["rev_support_mismatch"], fake_default=False)
        dist_ok = extract_bool_v80(t_res["distribution_valid"], fake_default=True) and extract_bool_v80(
            s_res["distribution_valid"], fake_default=True
        )
        return {
            "per_seq_kl_forward": t_res["fwd_seq"],
            "per_seq_kl_reverse": s_res["rev_seq"],
            "per_seq_mc_tv": t_res["mc_seq_tv"],
            "per_seq_token_agreement": t_res["per_seq_token_agreement"],
            "mean_step_kl_forward": extract_float_v80(t_res["fwd_step"].mean(), fake_default=0.05),
            "mean_seq_kl_forward": extract_float_v80(t_res["fwd_seq"].mean(), fake_default=0.2),
            "mean_step_kl_reverse": extract_float_v80(s_res["rev_step"].mean(), fake_default=0.05),
            "mean_seq_kl_reverse": extract_float_v80(s_res["rev_seq"].mean(), fake_default=0.2),
            "mean_step_tv": extract_float_v80(t_res["tv_step"].mean(), fake_default=0.1),
            "mc_seq_tv": extract_float_v80(t_res["mc_seq_tv"].mean(), fake_default=0.15),
            "mc_seq_tv_stderr": tv_std / (float(b_cnt) ** 0.5),
            "reverse_kl_on_student_prefixes": rev_on_stu,
            "forward_support_mismatch": fwd_mm,
            "reverse_support_mismatch": rev_mm,
            "support_mismatch": fwd_mm or rev_mm,
            "distribution_valid": dist_ok,
            "exact_marginalized": bool(t_res["exact_marginalized"] and s_res["exact_marginalized"] and dist_ok),
        }
