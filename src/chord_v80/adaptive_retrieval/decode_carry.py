# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device batched carry-chain closure for incremental dyadic decode caches."""

from __future__ import annotations

from typing import Any

import torch

from chord_v80.adaptive_retrieval.fixed_beam_tree import _select_v73_k_prom_exact
from chord_v80.adaptive_retrieval.numerics import (
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
)


def close_carry_chain_batched_v80(cache: Any, t_idx: int) -> None:
    """Pure-device batched carry-chain closure supporting arbitrary per-batch `run_start` (`B09`, `B10`)."""
    cfg = cache.cfg
    lay = cache.layout
    if lay.n_levels == 0:
        return
    dev = cache.device
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens
    w_sz = cfg.window_size
    single_zero = bool(getattr(cache, "is_single_doc_zero", False))
    n_done_s = 0
    if single_zero:
        rem_s = (t_idx + 1) - w_sz - s_tok
        if rem_s < p_sz or (rem_s % p_sz) != 0:
            return
        n_done_s = rem_s // p_sz
    _, c_norm_mul, tiny_pad = _rounding_consts(cache.work_dt, cache.d_k)

    # Active run length per batch row: `m_b = t_idx - run_start[b] + 1`
    m_b = (t_idx + 1) - cache.run_start  # [B]
    rem_b = m_b - w_sz - s_tok
    do_leaf = (rem_b >= p_sz) & ((rem_b % p_sz) == 0)  # [B] bool
    n_done = (rem_b // p_sz).clamp_min(1)  # [B] 1-based page count
    a0 = (cache.run_start + s_tok + (n_done - 1) * p_sz).clamp(min=0, max=max(0, t_idx + 1 - p_sz))  # [B]
    slot0 = (lay.level_offsets[0] + (a0 // p_sz)).clamp(
        min=lay.level_offsets[0], max=lay.level_offsets[0] + max(0, lay.level_caps[0] - 1)
    )

    # Gather P raw tokens for each batch row's candidate leaf `[B, H_kv, P, D]`
    p_ar = torch.arange(p_sz, device=dev, dtype=torch.int64).view(1, p_sz)
    tok_pos = (a0.unsqueeze(-1) + p_ar).clamp(max=max(0, cache.max_seqlen - 1))  # [B, P]
    t_flat = tok_pos.view(cache.bsz, 1, p_sz, 1)
    k_pg = cache.k_cache.gather(2, t_flat.expand(cache.bsz, cache.h_kv, p_sz, cache.d_k))
    v_pg = cache.v_cache.gather(2, t_flat.expand(cache.bsz, cache.h_kv, p_sz, cache.d_v))

    assert (
        cache.node_start is not None
        and cache.node_valid is not None
        and cache.node_left is not None
        and cache.node_right is not None
    )
    s0_b1 = slot0.unsqueeze(1)  # [B, 1]
    s0_bhd = slot0.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_k)
    s0_bhdv = slot0.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_v)
    s0_bh1 = slot0.view(cache.bsz, 1, 1).expand(cache.bsz, cache.h_kv, 1)
    dl_b1 = do_leaf.unsqueeze(1)
    dl_bh1 = do_leaf.view(cache.bsz, 1, 1)
    dl_bhd = do_leaf.view(cache.bsz, 1, 1, 1)

    if cfg.routing_mode == "adaptive_envelope":
        assert cache.node_lo is not None and cache.node_hi is not None and cache.node_mean_k is not None
        assert (
            cache.node_mean_v is not None
            and cache.node_rad is not None
            and cache.node_fin is not None
            and cache.node_count is not None
        )
        if not cache.has_key_mask:
            fin0 = torch.isfinite(k_pg).all(dim=-1).all(dim=-1)  # [B, H_kv]
            k_safe = torch.where(torch.isfinite(k_pg), k_pg, torch.zeros_like(k_pg))
            kw = k_safe.to(dtype=cache.work_dt)
            vw = v_pg.to(dtype=cache.work_dt)
            cnt0 = torch.full((cache.bsz, 1), float(p_sz), device=dev, dtype=cache.work_dt)
            mk0 = kw.mean(dim=2)
            mv0 = vw.mean(dim=2)
            rad0 = _safe_l2_norm_ub(kw - mk0.unsqueeze(2), dim=-1).amax(dim=2).to(dtype=cache.work_dt)
            rad0 = torch.where(fin0, rad0, torch.full_like(rad0, float("inf")))
            lo0 = k_safe.amin(dim=2)
            hi0 = k_safe.amax(dim=2)
            rho0_raw = (
                _rotary_pair_norms_ub(kw, cache.rot_eff, cfg.rope_layout).amax(dim=2).to(dtype=cache.work_dt)
                if cache.use_pair
                else None
            )
        else:
            kv_pg = cache.key_valid_cache.gather(1, tok_pos).unsqueeze(1)  # [B, 1, P]
            kv_d = kv_pg.unsqueeze(-1)
            cnt0 = kv_pg.squeeze(1).to(dtype=cache.work_dt).sum(dim=-1, keepdim=True)  # [B, 1]
            has_v = (cnt0 > 0.0).unsqueeze(-1)  # [B, 1, 1]
            fin0 = ((~kv_d) | torch.isfinite(k_pg)).all(dim=-1).all(dim=-1)
            k_safe = torch.where(kv_d & torch.isfinite(k_pg), k_pg, torch.zeros_like(k_pg))
            kw = k_safe.to(dtype=cache.work_dt)
            vw = torch.where(kv_d, v_pg.to(dtype=cache.work_dt), torch.zeros_like(v_pg, dtype=cache.work_dt))
            cnt0_safe = cnt0.unsqueeze(-1).clamp_min(1.0)
            mk0 = kw.sum(dim=2) / cnt0_safe
            mv0 = vw.sum(dim=2) / cnt0_safe
            diff0 = torch.where(kv_d, kw - mk0.unsqueeze(2), torch.zeros_like(kw))
            rad0 = _safe_l2_norm_ub(diff0, dim=-1).amax(dim=2).to(dtype=cache.work_dt)
            rad0 = torch.where(fin0, rad0, torch.full_like(rad0, float("inf")))
            lo0 = torch.where(
                has_v,
                torch.where(kv_d, k_safe, torch.full_like(k_safe, float("inf"))).amin(dim=2),
                torch.zeros((cache.bsz, cache.h_kv, cache.d_k), device=dev, dtype=cache.dtype),
            )
            hi0 = torch.where(
                has_v,
                torch.where(kv_d, k_safe, torch.full_like(k_safe, float("-inf"))).amax(dim=2),
                torch.zeros((cache.bsz, cache.h_kv, cache.d_k), device=dev, dtype=cache.dtype),
            )
            if cache.use_pair:
                pr0 = _rotary_pair_norms_ub(kw, cache.rot_eff, cfg.rope_layout).to(dtype=cache.work_dt)
                rho0_raw = torch.where(kv_d, pr0, torch.zeros_like(pr0)).amax(dim=2)
            else:
                rho0_raw = None

        cache.node_lo.scatter_(2, s0_bhd, torch.where(dl_bhd, lo0.unsqueeze(2), cache.node_lo.gather(2, s0_bhd)))
        cache.node_hi.scatter_(2, s0_bhd, torch.where(dl_bhd, hi0.unsqueeze(2), cache.node_hi.gather(2, s0_bhd)))
        cache.node_mean_k.scatter_(
            2, s0_bhd, torch.where(dl_bhd, mk0.unsqueeze(2), cache.node_mean_k.gather(2, s0_bhd))
        )
        cache.node_mean_v.scatter_(
            2, s0_bhdv, torch.where(dl_bhd, mv0.unsqueeze(2), cache.node_mean_v.gather(2, s0_bhdv))
        )
        cache.node_rad.scatter_(2, s0_bh1, torch.where(dl_bh1, rad0.unsqueeze(2), cache.node_rad.gather(2, s0_bh1)))
        cache.node_fin.scatter_(2, s0_bh1, torch.where(dl_bh1, fin0.unsqueeze(2), cache.node_fin.gather(2, s0_bh1)))
        cache.node_count.scatter_(1, s0_b1, torch.where(dl_b1, cnt0, cache.node_count.gather(1, s0_b1)))
        if cache.use_pair and cache.node_pair_rho is not None and rho0_raw is not None:
            half_r = cache.rot_eff // 2
            s0_bhr = slot0.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, half_r)
            rho0 = torch.where(fin0.unsqueeze(-1), rho0_raw, torch.full_like(rho0_raw, float("inf")))
            cache.node_pair_rho.scatter_(
                2, s0_bhr, torch.where(dl_bhd, rho0.unsqueeze(2), cache.node_pair_rho.gather(2, s0_bhr))
            )
    else:
        assert cache.fb_node_k is not None and cache.fb_node_v is not None and cache.fb_node_cnt is not None
        assert cache.fb_node_pidx is not None and cache.fb_node_pdist is not None
        kw = k_pg.to(dtype=cache.work_dt)
        vw = v_pg.to(dtype=cache.work_dt)
        if cache.has_key_mask:
            kv_leaf = cache.key_valid_cache.gather(1, tok_pos).unsqueeze(1).expand(cache.bsz, cache.h_kv, p_sz)
            kv_b = kv_leaf.unsqueeze(-1)
            kw = torch.where(kv_b, kw, torch.zeros_like(kw))
            vw = torch.where(kv_b, vw, torch.zeros_like(vw))
            k_sum = kw.sum(dim=2)
            v_sum = vw.sum(dim=2)
            n_val0 = kv_leaf.to(dtype=cache.work_dt).sum(dim=-1)
            k_mu = torch.where(
                (n_val0 > 0.0).unsqueeze(-1), k_sum / n_val0.clamp_min(1.0).unsqueeze(-1), torch.zeros_like(k_sum)
            )
            dist0 = torch.where(
                kv_leaf,
                _safe_l2_norm_ub(kw - k_mu.unsqueeze(2), dim=-1).to(dtype=cache.work_dt),
                torch.full((cache.bsz, cache.h_kv, p_sz), float("-inf"), device=dev, dtype=cache.work_dt),
            )
            cpos0 = tok_pos.unsqueeze(1).expand(cache.bsz, cache.h_kv, p_sz)
            ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                kw, vw, cpos0, dist0, k_sum, v_sum, n_val0, cache.fb_k_tot, cache.fb_dir_bank, cand_valid=kv_leaf
            )
        else:
            k_sum = kw.sum(dim=2)
            v_sum = vw.sum(dim=2)
            dist0 = _safe_l2_norm_ub(kw - (k_sum / float(p_sz)).unsqueeze(2), dim=-1).to(dtype=cache.work_dt)
            cpos0 = tok_pos.unsqueeze(1).expand(cache.bsz, cache.h_kv, p_sz)
            ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                kw, vw, cpos0, dist0, k_sum, v_sum, p_sz, cache.fb_k_tot, cache.fb_dir_bank
            )
        k1 = cache.fb_k_tot + 1
        s0_kd = slot0.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_k)
        s0_vd = slot0.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_v)
        s0_c = slot0.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1)
        s0_p = slot0.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.fb_k_tot)
        dl_5 = do_leaf.view(cache.bsz, 1, 1, 1, 1)
        cache.fb_node_k.scatter_(2, s0_kd, torch.where(dl_5, ok0.unsqueeze(2), cache.fb_node_k.gather(2, s0_kd)))
        cache.fb_node_v.scatter_(2, s0_vd, torch.where(dl_5, ov0.unsqueeze(2), cache.fb_node_v.gather(2, s0_vd)))
        cache.fb_node_cnt.scatter_(2, s0_c, torch.where(dl_bhd, oc0.unsqueeze(2), cache.fb_node_cnt.gather(2, s0_c)))
        cache.fb_node_pidx.scatter_(2, s0_p, torch.where(dl_bhd, pp0.unsqueeze(2), cache.fb_node_pidx.gather(2, s0_p)))
        cache.fb_node_pdist.scatter_(
            2, s0_p, torch.where(dl_bhd, pd0.unsqueeze(2), cache.fb_node_pdist.gather(2, s0_p))
        )

    cache.node_start.scatter_(1, s0_b1, torch.where(dl_b1, a0.unsqueeze(1), cache.node_start.gather(1, s0_b1)))
    cache.node_valid.scatter_(1, s0_b1, torch.where(dl_b1, torch.ones_like(dl_b1), cache.node_valid.gather(1, s0_b1)))
    cache._total_closures_t = cache._total_closures_t + do_leaf.to(dtype=torch.int64).sum()

    # Carry chain for levels `lvl = 1 .. n_levels - 1` (pure-device masked scatter, 0 host sync!)
    for lvl in range(1, lay.n_levels):
        w = lay.level_widths[lvl]
        w_half = lay.level_widths[lvl - 1]
        cap_l = lay.level_caps[lvl]
        cap_p = lay.level_caps[lvl - 1]
        if cap_l == 0 or cap_p == 0:
            continue
        off_l = lay.level_offsets[lvl]
        off_p = lay.level_offsets[lvl - 1]
        mask_pow = (1 << lvl) - 1
        if single_zero and (n_done_s & mask_pow) != 0:
            break
        do_par = do_leaf & ((n_done & mask_pow) == 0)  # [B] bool
        blk_idx = ((n_done >> lvl) - 1).clamp_min(0)
        a_p = (cache.run_start + s_tok + blk_idx * w).clamp(min=0, max=max(0, cache.max_seqlen - w))
        p_slot = (off_l + (a_p // w)).clamp(min=off_l, max=off_l + cap_l - 1)
        l_slot = (off_p + (a_p // w_half)).clamp(min=off_p, max=off_p + cap_p - 1)
        r_slot = (off_p + ((a_p + w_half) // w_half)).clamp(min=off_p, max=off_p + cap_p - 1)

        ps_b1 = p_slot.unsqueeze(1)
        dp_b1 = do_par.unsqueeze(1)
        dp_bh1 = do_par.view(cache.bsz, 1, 1)
        dp_bhd = do_par.view(cache.bsz, 1, 1, 1)

        if cfg.routing_mode == "adaptive_envelope":
            assert cache.node_lo is not None and cache.node_hi is not None and cache.node_mean_k is not None
            assert (
                cache.node_mean_v is not None
                and cache.node_rad is not None
                and cache.node_fin is not None
                and cache.node_count is not None
            )
            ps_d = p_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_k)
            ls_d = l_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_k)
            rs_d = r_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_k)
            ps_dv = p_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_v)
            ls_dv = l_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_v)
            rs_dv = r_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.d_v)
            ps_1 = p_slot.view(cache.bsz, 1, 1).expand(cache.bsz, cache.h_kv, 1)
            ls_1 = l_slot.view(cache.bsz, 1, 1).expand(cache.bsz, cache.h_kv, 1)
            rs_1 = r_slot.view(cache.bsz, 1, 1).expand(cache.bsz, cache.h_kv, 1)

            cnt_l = cache.node_count.gather(1, l_slot.unsqueeze(1))  # [B, 1]
            cnt_r = cache.node_count.gather(1, r_slot.unsqueeze(1))  # [B, 1]
            cnt_p = cnt_l + cnt_r
            has_l = (cnt_l > 0.0).unsqueeze(1)  # [B, 1, 1]
            has_r = (cnt_r > 0.0).unsqueeze(1)
            cnt_p_safe = cnt_p.view(cache.bsz, 1, 1, 1).clamp_min(1.0)
            wl = cnt_l.view(cache.bsz, 1, 1, 1) / cnt_p_safe
            wr = cnt_r.view(cache.bsz, 1, 1, 1) / cnt_p_safe

            mk_l = cache.node_mean_k.gather(2, ls_d)
            mk_r = cache.node_mean_k.gather(2, rs_d)
            mk_p = wl * mk_l + wr * mk_r
            mv_p = wl * cache.node_mean_v.gather(2, ls_dv) + wr * cache.node_mean_v.gather(2, rs_dv)
            sh_l = _safe_l2_norm_ub(mk_l - mk_p, dim=-1).to(dtype=cache.work_dt)
            sh_r = _safe_l2_norm_ub(mk_r - mk_p, dim=-1).to(dtype=cache.work_dt)
            fin_p = ((~has_l) | cache.node_fin.gather(2, ls_1)) & ((~has_r) | cache.node_fin.gather(2, rs_1))
            cand_rl = torch.where(
                has_l, (cache.node_rad.gather(2, ls_1) + sh_l) * c_norm_mul + tiny_pad, torch.zeros_like(sh_l)
            )
            cand_rr = torch.where(
                has_r, (cache.node_rad.gather(2, rs_1) + sh_r) * c_norm_mul + tiny_pad, torch.zeros_like(sh_r)
            )
            rad_p = torch.maximum(cand_rl, cand_rr)
            rad_p = torch.where(fin_p, rad_p, torch.full_like(rad_p, float("inf")))
            lo_l, lo_r = cache.node_lo.gather(2, ls_d), cache.node_lo.gather(2, rs_d)
            hi_l, hi_r = cache.node_hi.gather(2, ls_d), cache.node_hi.gather(2, rs_d)
            hl_d, hr_d = has_l.unsqueeze(-1), has_r.unsqueeze(-1)
            lo_p = torch.where(hl_d & hr_d, torch.minimum(lo_l, lo_r), torch.where(hl_d, lo_l, lo_r))
            hi_p = torch.where(hl_d & hr_d, torch.maximum(hi_l, hi_r), torch.where(hl_d, hi_l, hi_r))

            cache.node_lo.scatter_(2, ps_d, torch.where(dp_bhd, lo_p, cache.node_lo.gather(2, ps_d)))
            cache.node_hi.scatter_(2, ps_d, torch.where(dp_bhd, hi_p, cache.node_hi.gather(2, ps_d)))
            cache.node_mean_k.scatter_(2, ps_d, torch.where(dp_bhd, mk_p, cache.node_mean_k.gather(2, ps_d)))
            cache.node_mean_v.scatter_(2, ps_dv, torch.where(dp_bhd, mv_p, cache.node_mean_v.gather(2, ps_dv)))
            cache.node_rad.scatter_(2, ps_1, torch.where(dp_bh1, rad_p, cache.node_rad.gather(2, ps_1)))
            cache.node_fin.scatter_(2, ps_1, torch.where(dp_bh1, fin_p, cache.node_fin.gather(2, ps_1)))
            cache.node_count.scatter_(1, ps_b1, torch.where(dp_b1, cnt_p, cache.node_count.gather(1, ps_b1)))
            if cache.use_pair and cache.node_pair_rho is not None:
                half_r = cache.rot_eff // 2
                ps_r = p_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, half_r)
                ls_r = l_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, half_r)
                rs_r = r_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, half_r)
                rl_p = torch.where(
                    hl_d,
                    cache.node_pair_rho.gather(2, ls_r),
                    torch.zeros((cache.bsz, cache.h_kv, 1, half_r), device=dev, dtype=cache.work_dt),
                )
                rr_p = torch.where(
                    hr_d,
                    cache.node_pair_rho.gather(2, rs_r),
                    torch.zeros((cache.bsz, cache.h_kv, 1, half_r), device=dev, dtype=cache.work_dt),
                )
                rho_p = torch.maximum(rl_p, rr_p)
                rho_p = torch.where(fin_p.unsqueeze(-1), rho_p, torch.full_like(rho_p, float("inf")))
                cache.node_pair_rho.scatter_(2, ps_r, torch.where(dp_bhd, rho_p, cache.node_pair_rho.gather(2, ps_r)))
        else:
            assert cache.fb_node_k is not None and cache.fb_node_v is not None and cache.fb_node_cnt is not None
            assert cache.fb_node_pidx is not None and cache.fb_node_pdist is not None
            k1 = cache.fb_k_tot + 1
            ps_kd = p_slot.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_k)
            ls_kd = l_slot.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_k)
            rs_kd = r_slot.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_k)
            ps_vd = p_slot.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_v)
            ls_vd = l_slot.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_v)
            rs_vd = r_slot.view(cache.bsz, 1, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1, cache.d_v)
            ps_c = p_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1)
            ls_c = l_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1)
            rs_c = r_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, k1)
            ps_p = p_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.fb_k_tot)
            ls_p = l_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.fb_k_tot)
            rs_p = r_slot.view(cache.bsz, 1, 1, 1).expand(cache.bsz, cache.h_kv, 1, cache.fb_k_tot)
            kl_g = cache.fb_node_k.gather(2, ls_kd).squeeze(2)
            kr_g = cache.fb_node_k.gather(2, rs_kd).squeeze(2)
            vl_g = cache.fb_node_v.gather(2, ls_vd).squeeze(2)
            vr_g = cache.fb_node_v.gather(2, rs_vd).squeeze(2)
            cl_g = cache.fb_node_cnt.gather(2, ls_c).squeeze(2)
            cr_g = cache.fb_node_cnt.gather(2, rs_c).squeeze(2)
            tot_k = (kl_g * cl_g.unsqueeze(-1)).sum(dim=2) + (kr_g * cr_g.unsqueeze(-1)).sum(dim=2)
            tot_v = (vl_g * cl_g.unsqueeze(-1)).sum(dim=2) + (vr_g * cr_g.unsqueeze(-1)).sum(dim=2)
            cand_k = torch.cat((kl_g[:, :, : cache.fb_k_tot, :], kr_g[:, :, : cache.fb_k_tot, :]), dim=2)
            cand_v = torch.cat((vl_g[:, :, : cache.fb_k_tot, :], vr_g[:, :, : cache.fb_k_tot, :]), dim=2)
            cand_p = torch.cat(
                (cache.fb_node_pidx.gather(2, ls_p).squeeze(2), cache.fb_node_pidx.gather(2, rs_p).squeeze(2)), dim=2
            )
            cand_d = torch.cat(
                (cache.fb_node_pdist.gather(2, ls_p).squeeze(2), cache.fb_node_pdist.gather(2, rs_p).squeeze(2)), dim=2
            )
            if cache.has_key_mask:
                cand_val_p = torch.cat((cl_g[:, :, : cache.fb_k_tot] > 0.0, cr_g[:, :, : cache.fb_k_tot] > 0.0), dim=2)
                tot_n_p = cl_g.sum(dim=2) + cr_g.sum(dim=2)
                ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                    cand_k,
                    cand_v,
                    cand_p,
                    cand_d,
                    tot_k,
                    tot_v,
                    tot_n_p,
                    cache.fb_k_tot,
                    cache.fb_dir_bank,
                    cand_valid=cand_val_p,
                )
            else:
                ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                    cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, w, cache.fb_k_tot, cache.fb_dir_bank
                )
            dp_5 = do_par.view(cache.bsz, 1, 1, 1, 1)
            cache.fb_node_k.scatter_(2, ps_kd, torch.where(dp_5, ok_p.unsqueeze(2), cache.fb_node_k.gather(2, ps_kd)))
            cache.fb_node_v.scatter_(2, ps_vd, torch.where(dp_5, ov_p.unsqueeze(2), cache.fb_node_v.gather(2, ps_vd)))
            cache.fb_node_cnt.scatter_(
                2, ps_c, torch.where(dp_bhd, oc_p.unsqueeze(2), cache.fb_node_cnt.gather(2, ps_c))
            )
            cache.fb_node_pidx.scatter_(
                2, ps_p, torch.where(dp_bhd, pp_p.unsqueeze(2), cache.fb_node_pidx.gather(2, ps_p))
            )
            cache.fb_node_pdist.scatter_(
                2, ps_p, torch.where(dp_bhd, pd_p.unsqueeze(2), cache.fb_node_pdist.gather(2, ps_p))
            )

        cache.node_start.scatter_(1, ps_b1, torch.where(dp_b1, a_p.unsqueeze(1), cache.node_start.gather(1, ps_b1)))
        cache.node_valid.scatter_(
            1, ps_b1, torch.where(dp_b1, torch.ones_like(dp_b1), cache.node_valid.gather(1, ps_b1))
        )
        cache.node_left.scatter_(1, ps_b1, torch.where(dp_b1, l_slot.unsqueeze(1), cache.node_left.gather(1, ps_b1)))
        cache.node_right.scatter_(1, ps_b1, torch.where(dp_b1, r_slot.unsqueeze(1), cache.node_right.gather(1, ps_b1)))
        cache._total_closures_t = cache._total_closures_t + do_par.to(dtype=torch.int64).sum()
