# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact v7.3 K1 / K9 / Beam-2 K9 bottom-up summary tree builder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    compute_adaptive_tree_layout_v80,
)
from chord_v80.adaptive_retrieval.numerics import (
    _build_default_dir_bank_device,
    _safe_l2_norm_ub,
    _validate_layout_coverage_v80,
)


def _select_v73_k_prom_exact(
    cand_k: Tensor,  # [..., M_c, D]
    cand_v: Tensor,  # [..., M_c, D_v]
    cand_pos: Tensor,  # [..., M_c] int64 (absolute token positions for tie-breaking!)
    cand_dist: Tensor,  # [..., M_c] work_dt (leaf-centered outlier score)
    total_k_sum: Tensor,  # [..., D]
    total_v_sum: Tensor,  # [..., D_v]
    total_n: int | Tensor,
    k_tot: int,
    dir_bank: Tensor | None,  # [H_kv, K_dir, D]
    cand_valid: Tensor | None = None,  # [..., M_c] bool (`R3-04` masked-token exclusion!)
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact V73 deduplicated-channel-winner + earliest-position promotion policy with valid-count propagation (`B24`,
    `R3-04`, `#666` pure).

    Matches `subquadratic_grouped_paged_v73.py` 1-for-1 when unmasked, and excludes masked tokens
    from promotion candidates & residual multiplicities when `cand_valid` is provided (`R3-04`):
      1. Each channel (outlier + `K_dir` directions) picks its global maximum across ALL VALID
         candidates, breaking ties strictly by lowest `cand_pos` (NOT slot order!).
      2. Deduplicates channel winners cleanly on device.
      3. Orders by `(cand_valid desc, is_winner desc, cand_pos asc)` and fills up to `k_tot`.
      4. Assigns `cnt=1` to valid promoted slots, `cnt=0` to empty slots, and `res_n = max(0, total_n_valid - n_prom)`.
    """
    dev = cand_k.device
    work_dt = cand_k.dtype
    m_c = int(cand_k.size(-2))
    d_k = int(cand_k.size(-1))
    d_v = int(cand_v.size(-1))
    lead = cand_pos.shape[:-1]
    big_pos = (1 << 62) - 1
    neg_inf = torch.full_like(cand_dist, float("-inf"))
    slot_ar = torch.arange(m_c, device=dev, dtype=torch.int64).view((1,) * len(lead) + (m_c,))
    c_val = torch.ones((*lead, m_c), device=dev, dtype=torch.bool) if cand_valid is None else cand_valid

    scores_ch: list[Tensor] = [cand_dist]
    if dir_bank is not None and int(dir_bank.size(1)) > 0:
        # cand_k is [B, H_kv, ..., M_c, D]; broadcast dir_bank [1, H_kv, ..., K_dir, D]
        if cand_k.ndim == 5:
            dir_sc = torch.einsum("bhcmd,hkd->bhcmk", cand_k, dir_bank)
        else:
            dir_sc = torch.einsum("bhmd,hkd->bhmk", cand_k, dir_bank)
        for ci in range(int(dir_bank.size(1))):
            scores_ch.append(dir_sc[..., ci])

    # Step 1: Independent global channel winners across VALID candidates with lowest `cand_pos` tie-break!
    winner_mask = torch.zeros((*lead, m_c), device=dev, dtype=torch.bool)
    for sc in scores_ch:
        sc_ok = c_val & torch.isfinite(sc)
        sc_fin = torch.where(sc_ok, sc, neg_inf)
        mx = sc_fin.amax(dim=-1, keepdim=True)
        is_mx = sc_ok & (sc_fin == mx)
        # Lowest `cand_pos` among ties
        min_pos = torch.where(is_mx, cand_pos, torch.full_like(cand_pos, big_pos)).amin(dim=-1, keepdim=True)
        is_win = is_mx & (cand_pos == min_pos)
        # Safety slot tie-break if duplicate cand_pos ever occurred
        win_slot = torch.where(is_win, slot_ar, m_c).amin(dim=-1, keepdim=True)
        has_win = is_win.any(dim=-1, keepdim=True)
        winner_mask = winner_mask | (has_win & (slot_ar == win_slot))

    # Step 2: Order all candidates by `(cand_valid desc, is_winner desc, cand_pos asc)` via two stable sorts!
    ord_pos = torch.argsort(cand_pos, dim=-1, descending=False, stable=True)
    rank_key = c_val.to(dtype=torch.int64) * 2 + (c_val & winner_mask).to(dtype=torch.int64)
    rank_sorted = rank_key.gather(-1, ord_pos)
    ord_rank = torch.argsort(rank_sorted, dim=-1, descending=True, stable=True)
    perm = ord_pos.gather(-1, ord_rank)
    sel = perm[..., :k_tot]  # [..., k_tot]

    sel_d = sel.unsqueeze(-1).expand(*lead, k_tot, d_k)
    sel_dv = sel.unsqueeze(-1).expand(*lead, k_tot, d_v)
    sel_val = c_val.gather(-1, sel)  # [..., k_tot] bool
    sel_cnt = sel_val.to(dtype=work_dt)
    pk = torch.where(
        sel_val.unsqueeze(-1), cand_k.gather(-2, sel_d), torch.zeros((*lead, k_tot, d_k), device=dev, dtype=work_dt)
    )
    pv = torch.where(
        sel_val.unsqueeze(-1), cand_v.gather(-2, sel_dv), torch.zeros((*lead, k_tot, d_v), device=dev, dtype=work_dt)
    )
    pp = cand_pos.gather(-1, sel)
    pd = torch.where(
        sel_val, cand_dist.gather(-1, sel), torch.full((*lead, k_tot), float("-inf"), device=dev, dtype=work_dt)
    )

    if isinstance(total_n, Tensor):
        tot_n_t = total_n.to(device=dev, dtype=work_dt)
        n_prom = sel_cnt.sum(dim=-1)
        res_n_t = (tot_n_t - n_prom).clamp_min(0.0)
        res_has = (res_n_t > 0.0).unsqueeze(-1)
        res_safe = res_n_t.clamp_min(1.0).unsqueeze(-1)
        rk = torch.where(res_has, (total_k_sum - pk.sum(dim=-2)) / res_safe, torch.zeros_like(total_k_sum))
        rv = torch.where(res_has, (total_v_sum - pv.sum(dim=-2)) / res_safe, torch.zeros_like(total_v_sum))
        out_cnt = torch.cat((sel_cnt, res_n_t.unsqueeze(-1)), dim=-1)
    else:
        res_n = max(1, total_n - k_tot)
        rk = (total_k_sum - pk.sum(dim=-2)) / float(res_n)
        rv = (total_v_sum - pv.sum(dim=-2)) / float(res_n)
        out_cnt = torch.ones((*lead, k_tot + 1), device=dev, dtype=work_dt)
        out_cnt[..., k_tot] = float(res_n)
    out_k = torch.cat((pk, rk.unsqueeze(-2)), dim=-2)
    out_v = torch.cat((pv, rv.unsqueeze(-2)), dim=-2)
    return out_k, out_v, out_cnt, pp, pd


@dataclass
class FixedBeamTreeV80:
    """True `O(T)` KV-head K-promoted + residual binary tree for `fixed_dyadic_k1`/`k9`/`beam_mean_k9`."""

    layout: AdaptiveTreeLayoutV80
    cfg: AdaptiveDyadicConfigV80
    k_tot: int
    dir_bank: Tensor | None
    node_k: Tensor
    node_v: Tensor
    node_cnt: Tensor
    node_pidx: Tensor
    node_pdist: Tensor
    node_start: Tensor
    node_valid: Tensor
    node_left: Tensor
    node_right: Tensor


def _build_fixed_beam_tree_v80(
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    layout: AdaptiveTreeLayoutV80 | None = None,
    *,
    dir_bank: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
) -> FixedBeamTreeV80:
    """True `O(T)` bottom-up builder for fixed/beam baselines (`B11`, `B24`, `R2-07`, `#666` pure).

    When `dir_bank` is None, uses `_build_default_dir_bank_device` (deterministic canonical cosine bank;
    for exact V73 K9/Beam-2 parity against `subquadratic_grouped_paged_v73`, pass the shared `dir_bank`).
    """
    bsz, t_len, h_kv, d_k = int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3))
    d_v = int(v.size(3))
    dev = k.device
    work_dt = torch.float64 if k.dtype == torch.float64 else torch.float32
    is_k9 = cfg.routing_mode in ("fixed_dyadic_k9", "beam_mean_k9")
    k_dir = (cfg.num_dir_inv + cfg.num_dir_full) if is_k9 else 0
    k_tot = 1 + k_dir
    if layout is not None:
        _validate_layout_coverage_v80(layout, t_len, cfg)
        lay = layout
    else:
        lay = compute_adaptive_tree_layout_v80(t_len, cfg)
    m_cap = lay.total_slots
    if k_dir > 0:
        if dir_bank is not None:
            if tuple(dir_bank.shape) != (h_kv, k_dir, d_k) or dir_bank.device != dev:
                raise ValueError(
                    f"dir_bank must have shape ({h_kv}, {k_dir}, {d_k}) on {dev}, got {tuple(dir_bank.shape)}"
                )
            dir_bank_use: Tensor | None = dir_bank.to(dtype=work_dt)
        else:
            dir_bank_use = _build_default_dir_bank_device(h_kv, d_k, cfg, dev, work_dt)
    else:
        dir_bank_use = None

    node_k = torch.zeros((bsz, h_kv, m_cap, k_tot + 1, d_k), device=dev, dtype=work_dt)
    node_v = torch.zeros((bsz, h_kv, m_cap, k_tot + 1, d_v), device=dev, dtype=work_dt)
    node_cnt = torch.ones((bsz, h_kv, m_cap, k_tot + 1), device=dev, dtype=work_dt)
    node_pidx = torch.zeros((bsz, h_kv, m_cap, k_tot), device=dev, dtype=torch.int64)
    node_pdist = torch.zeros((bsz, h_kv, m_cap, k_tot), device=dev, dtype=work_dt)
    node_start = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
    node_valid = torch.zeros((bsz, m_cap), device=dev, dtype=torch.bool)
    node_left = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
    node_right = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)

    if lay.n_levels == 0 or m_cap == 0 or t_len == 0:
        return FixedBeamTreeV80(
            lay,
            cfg,
            k_tot,
            dir_bank_use,
            node_k,
            node_v,
            node_cnt,
            node_pidx,
            node_pdist,
            node_start,
            node_valid,
            node_left,
            node_right,
        )

    k_bhtd = k.transpose(1, 2).contiguous().to(dtype=work_dt)
    v_bhtd = v.transpose(1, 2).contiguous().to(dtype=work_dt)
    if key_valid_mask is not None:
        kv_b = key_valid_mask.view(bsz, 1, t_len, 1)
        k_bhtd = torch.where(kv_b, k_bhtd, torch.zeros_like(k_bhtd))
        v_bhtd = torch.where(kv_b, v_bhtd, torch.zeros_like(v_bhtd))
    p_sz = cfg.page_size
    s_tok = cfg.sink_tokens

    # Level 0: single O(T) scan
    cap0 = min(lay.level_caps[0], t_len // p_sz)
    if cap0 > 0:
        t_trim = cap0 * p_sz
        pos0 = torch.arange(t_trim, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, t_trim)
        rel0 = pos0 - (seg_start[:, :t_trim] + s_tok)
        ls_trim = ((rel0 >= 0) & ((rel0 % p_sz) == 0) & ((pos0 + p_sz) <= seg_end[:, :t_trim])).view(bsz, cap0, p_sz)
        pos_trim = pos0.view(bsz, cap0, p_sz)
        has_leaf = ls_trim.any(dim=-1)
        leaf_start_safe = (
            torch.where(ls_trim, pos_trim, torch.full_like(pos_trim, t_len))
            .amin(dim=-1)
            .clamp(min=0, max=max(0, t_len - p_sz))
        )
        p_ar = torch.arange(p_sz, device=dev, dtype=torch.int64).view(1, 1, p_sz)
        tok_idx = (leaf_start_safe.unsqueeze(-1) + p_ar).clamp(max=max(0, t_len - 1))
        tok_flat = tok_idx.reshape(bsz, 1, cap0 * p_sz, 1)
        k_leaf = k_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_k)).view(bsz, h_kv, cap0, p_sz, d_k)
        v_leaf = v_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_v)).view(bsz, h_kv, cap0, p_sz, d_v)
        k_sum = k_leaf.sum(dim=3)
        v_sum = v_leaf.sum(dim=3)
        cpos0 = tok_idx.unsqueeze(1).expand(bsz, h_kv, cap0, p_sz)
        if key_valid_mask is None:
            k_mu = k_sum / float(p_sz)
            dist0 = _safe_l2_norm_ub(k_leaf - k_mu.unsqueeze(3), dim=-1).to(dtype=work_dt)
            ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                k_leaf, v_leaf, cpos0, dist0, k_sum, v_sum, p_sz, k_tot, dir_bank_use
            )
        else:
            kv_leaf = (
                key_valid_mask.gather(1, tok_idx.reshape(bsz, cap0 * p_sz))
                .view(bsz, 1, cap0, p_sz)
                .expand(bsz, h_kv, cap0, p_sz)
            )
            n_val0 = kv_leaf.to(dtype=work_dt).sum(dim=-1)  # [B, H_kv, cap0]
            k_mu = torch.where(
                (n_val0 > 0.0).unsqueeze(-1), k_sum / n_val0.clamp_min(1.0).unsqueeze(-1), torch.zeros_like(k_sum)
            )
            dist0 = torch.where(
                kv_leaf,
                _safe_l2_norm_ub(k_leaf - k_mu.unsqueeze(3), dim=-1).to(dtype=work_dt),
                torch.full((bsz, h_kv, cap0, p_sz), float("-inf"), device=dev, dtype=work_dt),
            )
            ok0, ov0, oc0, pp0, pd0 = _select_v73_k_prom_exact(
                k_leaf, v_leaf, cpos0, dist0, k_sum, v_sum, n_val0, k_tot, dir_bank_use, cand_valid=kv_leaf
            )
        off0 = lay.level_offsets[0]
        sl0 = slice(off0, off0 + cap0)
        node_k[:, :, sl0] = ok0
        node_v[:, :, sl0] = ov0
        node_cnt[:, :, sl0] = oc0
        node_pidx[:, :, sl0] = pp0
        node_pdist[:, :, sl0] = pd0
        node_start[:, sl0] = leaf_start_safe
        node_valid[:, sl0] = has_leaf

    # Levels >= 1: true O(T / (P * 2^lvl)) merge strictly from level `lvl - 1` (`B11`)
    for lvl in range(1, lay.n_levels):
        w = lay.level_widths[lvl]
        w_half = lay.level_widths[lvl - 1]
        cap = min(lay.level_caps[lvl], t_len // w)
        if cap == 0:
            continue
        off = lay.level_offsets[lvl]
        off_prev = lay.level_offsets[lvl - 1]
        cap_prev = lay.level_caps[lvl - 1]
        max_prev = off_prev + max(0, cap_prev - 1)
        s_ar = torch.arange(cap, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, cap)
        c0 = (off_prev + 2 * s_ar).clamp(max=max_prev)
        c1 = (off_prev + 2 * s_ar + 1).clamp(max=max_prev)
        st0 = node_start.gather(1, c0)
        st1 = node_start.gather(1, c1)
        ss0 = seg_start.gather(1, st0.clamp(max=t_len - 1))
        se0 = seg_end.gather(1, st0.clamp(max=t_len - 1))
        ss1 = seg_start.gather(1, st1.clamp(max=t_len - 1))
        se1 = seg_end.gather(1, st1.clamp(max=t_len - 1))
        ok0 = node_valid.gather(1, c0) & (((st0 - (ss0 + s_tok)) % w) == 0) & ((st0 + w) <= se0)
        ok1 = node_valid.gather(1, c1) & (((st1 - (ss1 + s_tok)) % w) == 0) & ((st1 + w) <= se1)
        l_slot = torch.where(ok0, c0, c1)
        blk_start_safe = torch.where(ok0, st0, st1)
        r_slot = (l_slot + 1).clamp(max=max_prev)
        par_valid = (
            (ok0 | ok1)
            & node_valid.gather(1, l_slot)
            & node_valid.gather(1, r_slot)
            & (node_start.gather(1, l_slot) == blk_start_safe)
            & (node_start.gather(1, r_slot) == (blk_start_safe + w_half))
        )
        l_kd = l_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_k)
        r_kd = r_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_k)
        l_vd = l_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_v)
        r_vd = r_slot.view(bsz, 1, cap, 1, 1).expand(bsz, h_kv, cap, k_tot + 1, d_v)
        l_c = l_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot + 1)
        r_c = r_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot + 1)
        l_p = l_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot)
        r_p = r_slot.view(bsz, 1, cap, 1).expand(bsz, h_kv, cap, k_tot)

        kl_g = node_k.gather(2, l_kd)
        kr_g = node_k.gather(2, r_kd)
        vl_g = node_v.gather(2, l_vd)
        vr_g = node_v.gather(2, r_vd)
        cl_g = node_cnt.gather(2, l_c)
        cr_g = node_cnt.gather(2, r_c)
        tot_k = (kl_g * cl_g.unsqueeze(-1)).sum(dim=3) + (kr_g * cr_g.unsqueeze(-1)).sum(dim=3)
        tot_v = (vl_g * cl_g.unsqueeze(-1)).sum(dim=3) + (vr_g * cr_g.unsqueeze(-1)).sum(dim=3)
        cand_k = torch.cat((kl_g[:, :, :, :k_tot, :], kr_g[:, :, :, :k_tot, :]), dim=3)
        cand_v = torch.cat((vl_g[:, :, :, :k_tot, :], vr_g[:, :, :, :k_tot, :]), dim=3)
        cand_p = torch.cat((node_pidx.gather(2, l_p), node_pidx.gather(2, r_p)), dim=3)
        cand_d = torch.cat((node_pdist.gather(2, l_p), node_pdist.gather(2, r_p)), dim=3)
        if key_valid_mask is None:
            ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, w, k_tot, dir_bank_use
            )
        else:
            cand_val_p = torch.cat((cl_g[:, :, :, :k_tot] > 0.0, cr_g[:, :, :, :k_tot] > 0.0), dim=3)
            tot_n_p = cl_g.sum(dim=3) + cr_g.sum(dim=3)
            ok_p, ov_p, oc_p, pp_p, pd_p = _select_v73_k_prom_exact(
                cand_k, cand_v, cand_p, cand_d, tot_k, tot_v, tot_n_p, k_tot, dir_bank_use, cand_valid=cand_val_p
            )
        sl = slice(off, off + cap)
        node_k[:, :, sl] = ok_p
        node_v[:, :, sl] = ov_p
        node_cnt[:, :, sl] = oc_p
        node_pidx[:, :, sl] = pp_p
        node_pdist[:, :, sl] = pd_p
        node_start[:, sl] = blk_start_safe
        node_valid[:, sl] = par_valid
        node_left[:, sl] = l_slot
        node_right[:, sl] = r_slot

    return FixedBeamTreeV80(
        lay,
        cfg,
        k_tot,
        dir_bank_use,
        node_k,
        node_v,
        node_cnt,
        node_pidx,
        node_pdist,
        node_start,
        node_valid,
        node_left,
        node_right,
    )
