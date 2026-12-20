# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""True O(T) bottom-up KV-head exact-envelope dyadic tree builder and validator."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    compute_adaptive_tree_layout_v80,
)
from chord_v80.adaptive_retrieval.numerics import (
    _lookup_doc_run_provenance,
    _no_autocast_ctx,
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
    _tensor_matches_sig,
    _tensor_sig,
    _validate_layout_coverage_v80,
)


@dataclass
class AdaptiveEnvelopeTreeV80:
    """True `O(T)` KV-head exact-envelope binary dyadic tree with strict compatibility binding (`B08`, `R2-01`)."""

    layout: AdaptiveTreeLayoutV80
    cfg: AdaptiveDyadicConfigV80
    node_lo: Tensor
    node_hi: Tensor
    node_mean_k: Tensor
    node_mean_v: Tensor
    node_rad: Tensor
    node_pair_rho: Tensor | None
    node_fin: Tensor
    node_count: Tensor
    node_start: Tensor
    node_valid: Tensor
    node_left_child: Tensor
    node_right_child: Tensor
    # Provenance & compatibility binding (`B08`, `R2-01`, `R2-06`, `R2-08`)
    built_seqlen: int
    built_bsz: int
    built_h_kv: int
    built_d_k: int
    built_d_v: int
    built_dtype: torch.dtype
    built_device: torch.device
    k_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str]
    k_ref: weakref.ref[Tensor]
    v_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str]
    v_ref: weakref.ref[Tensor]
    doc_prov: tuple[Any, ...]
    seg_is_inference: bool
    key_valid_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str] | None
    key_valid_ref: weakref.ref[Tensor] | None
    policy_hash_str: str


def _validate_external_tree_v80(
    tree: AdaptiveEnvelopeTreeV80,
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    *,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    trust_internal_tree: bool = False,
) -> None:
    """Strict fail-closed, ZERO-host-sync compatibility validation for external `tree` (`B08`, `R2-01`, `R3-01`,
    `R3-02`, `R3-07`, `R4-01`, `R4-02`).
    """
    bsz, t_len, h_kv, d_k = int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3))
    d_v = int(v.size(3))
    if tree.policy_hash_str != cfg.policy_hash():
        raise ValueError(
            f"Incompatible external tree policy_hash ({tree.policy_hash_str[:12]} != {cfg.policy_hash()[:12]})"
        )
    _validate_layout_coverage_v80(tree.layout, t_len, cfg)
    m_cap = tree.layout.total_slots
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (rot_eff >= 2)
    if (
        tuple(tree.node_lo.shape) != (bsz, h_kv, m_cap, d_k)
        or tuple(tree.node_hi.shape) != (bsz, h_kv, m_cap, d_k)
        or tuple(tree.node_mean_k.shape) != (bsz, h_kv, m_cap, d_k)
        or tuple(tree.node_mean_v.shape) != (bsz, h_kv, m_cap, d_v)
        or tuple(tree.node_rad.shape) != (bsz, h_kv, m_cap)
        or tuple(tree.node_fin.shape) != (bsz, h_kv, m_cap)
        or tuple(tree.node_count.shape) != (bsz, m_cap)
        or tuple(tree.node_start.shape) != (bsz, m_cap)
        or tuple(tree.node_valid.shape) != (bsz, m_cap)
        or tuple(tree.node_left_child.shape) != (bsz, m_cap)
        or tuple(tree.node_right_child.shape) != (bsz, m_cap)
    ):
        raise ValueError(f"External tree storage shapes do not match layout.total_slots={m_cap} (`R3-01`, `R4-01`)")
    if use_pair:
        exp_pair_shape = (bsz, h_kv, m_cap, rot_eff // 2)
        if tree.node_pair_rho is None or tuple(tree.node_pair_rho.shape) != exp_pair_shape:
            got_ps = None if tree.node_pair_rho is None else tuple(tree.node_pair_rho.shape)
            raise ValueError(f"External tree node_pair_rho shape {got_ps} != expected {exp_pair_shape} (`R4-01`)")
    elif tree.node_pair_rho is not None:
        exp_pair_shape = (bsz, h_kv, m_cap, rot_eff // 2)
        if tuple(tree.node_pair_rho.shape) != exp_pair_shape:
            raise ValueError(
                f"External tree node_pair_rho shape {tuple(tree.node_pair_rho.shape)} != expected {exp_pair_shape} "
                "(`R4-01`)"
            )
    if (tree.built_bsz, tree.built_seqlen, tree.built_h_kv, tree.built_d_k, tree.built_d_v) != (
        bsz,
        t_len,
        h_kv,
        d_k,
        d_v,
    ):
        raise ValueError(
            f"Incompatible external tree shape ({tree.built_bsz},{tree.built_seqlen},{tree.built_h_kv},"
            f"{tree.built_d_k},{tree.built_d_v}) != ({bsz},{t_len},{h_kv},{d_k},{d_v})"
        )
    if tree.built_dtype != k.dtype or tree.built_device != k.device:
        raise ValueError(
            f"Incompatible external tree dtype/device ({tree.built_dtype}/{tree.built_device}) != "
            f"({k.dtype}/{k.device})"
        )
    if trust_internal_tree:
        return

    # Public external-tree reuse: reject unversioned torch.inference_mode() tensors fail-closed (`R3-02`, `R4-02`)!
    if (
        k.is_inference()
        or v.is_inference()
        or tree.k_sig[5]
        or tree.v_sig[5]
        or tree.seg_is_inference
        or seg_start.is_inference()
        or seg_end.is_inference()
    ):
        raise ValueError(
            "Cannot safely validate freshness of caller-supplied external tree over torch.inference_mode() tensors "
            "(inference tensors lack _version tracking; omit `tree=` or build outside inference_mode) (`R3-02`, "
            "`R4-02`)"
        )
    if not _tensor_matches_sig(k, tree.k_sig, tree.k_ref):
        raise ValueError(
            "External tree stale/mismatched against K tensor (data_ptr, stride, storage_offset, or _version changed!)"
        )
    if not _tensor_matches_sig(v, tree.v_sig, tree.v_ref):
        raise ValueError(
            "External tree stale/mismatched against V tensor (data_ptr, stride, storage_offset, or _version changed!)"
        )

    # Host-sync-free document segmentation verification via provenance signatures (`R3-07`: ZERO `torch.equal`!)
    if doc_ids is None:
        if tree.doc_prov[0] != "single_doc" or tree.doc_prov[1] != bsz or tree.doc_prov[2] != t_len:
            raise ValueError(
                "External tree document segmentation (doc_ids) does not match single-document call (`R3-07`)!"
            )
    else:
        if doc_ids.is_inference():
            raise ValueError("Cannot safely validate external tree with inference_mode doc_ids (`R3-02`, `R3-07`)!")
        if (
            tree.doc_prov[0] != "doc_ids"
            or tree.doc_prov[3] is None
            or tree.doc_prov[3][5]
            or not _tensor_matches_sig(doc_ids, tree.doc_prov[3], tree.doc_prov[4])
        ):
            raise ValueError("External tree document segmentation (doc_ids) does not match current call (`R3-07`)!")

    # Host-sync-free key_valid_mask verification (`R3-07`: ZERO `torch.equal`!)
    if (tree.key_valid_sig is None) != (key_valid_mask is None):
        raise ValueError("External tree key_valid_mask presence does not match current call!")
    if key_valid_mask is not None and tree.key_valid_sig is not None:
        if key_valid_mask.is_inference() or tree.key_valid_sig[5]:
            raise ValueError(
                "Cannot safely validate external tree with inference_mode key_valid_mask (`R3-02`, `R3-07`)!"
            )
        if not _tensor_matches_sig(key_valid_mask, tree.key_valid_sig, tree.key_valid_ref):
            raise ValueError("External tree key_valid_mask does not match current call (`R3-07`)!")


def build_adaptive_envelope_tree_v80(
    k: Tensor,
    v: Tensor,
    seg_start: Tensor,
    seg_end: Tensor,
    cfg: AdaptiveDyadicConfigV80,
    layout: AdaptiveTreeLayoutV80 | None = None,
    *,
    key_valid_mask: Tensor | None = None,
) -> AdaptiveEnvelopeTreeV80:
    """True `O(T)` bottom-up KV-head exact-envelope binary dyadic tree builder (`B11`, `R2-01`, `R2-02`, `R2-06`).

    Level 0 scans `T` once (`cap0 = min(layout.level_caps[0], T // P)`).
    Every parent level `lvl >= 1` inspects ONLY level `lvl - 1`'s `2 * cap_lvl` child slots (ZERO
    full-sequence scans at levels `>= 1` -> strict geometric sum `<= 2*(T//P)` = `O(T)` total work!).
    """
    bsz, t_len, h_kv, d_k = int(k.size(0)), int(k.size(1)), int(k.size(2)), int(k.size(3))
    d_v = int(v.size(3))
    dev = k.device
    orig_dt = k.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    _, c_norm_mul, tiny_pad = _rounding_consts(work_dt, d_k)
    if layout is not None:
        _validate_layout_coverage_v80(layout, t_len, cfg)
        lay = layout
    else:
        lay = compute_adaptive_tree_layout_v80(t_len, cfg)
    m_cap = lay.total_slots
    rot_eff = min(cfg.rotary_dim, d_k)
    use_pair = (cfg.envelope_mode == "box_ball_pair") and (rot_eff >= 2)
    if use_pair and rot_eff % 2 != 0:
        raise ValueError(f"Effective rotary_dim={rot_eff} must be even for box_ball_pair")
    if key_valid_mask is not None:
        if (
            tuple(key_valid_mask.shape) != (bsz, t_len)
            or key_valid_mask.dtype != torch.bool
            or key_valid_mask.device != dev
        ):
            raise ValueError(f"key_valid_mask must be bool tensor ({bsz}, {t_len}) on {dev}")

    with _no_autocast_ctx(dev):
        node_lo = torch.zeros((bsz, h_kv, m_cap, d_k), device=dev, dtype=orig_dt)
        node_hi = torch.zeros((bsz, h_kv, m_cap, d_k), device=dev, dtype=orig_dt)
        node_mean_k = torch.zeros((bsz, h_kv, m_cap, d_k), device=dev, dtype=work_dt)
        node_mean_v = torch.zeros((bsz, h_kv, m_cap, d_v), device=dev, dtype=work_dt)
        node_rad = torch.zeros((bsz, h_kv, m_cap), device=dev, dtype=work_dt)
        node_pair_rho = torch.zeros((bsz, h_kv, m_cap, rot_eff // 2), device=dev, dtype=work_dt) if use_pair else None
        node_fin = torch.ones((bsz, h_kv, m_cap), device=dev, dtype=torch.bool)
        node_count = torch.zeros((bsz, m_cap), device=dev, dtype=work_dt)
        node_start = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
        node_valid = torch.zeros((bsz, m_cap), device=dev, dtype=torch.bool)
        node_left = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)
        node_right = torch.zeros((bsz, m_cap), device=dev, dtype=torch.int64)

        k_sig = _tensor_sig(k)
        v_sig = _tensor_sig(v)
        k_ref = weakref.ref(k)
        v_ref = weakref.ref(v)
        kv_sig = None if key_valid_mask is None else _tensor_sig(key_valid_mask)
        kv_ref = None if key_valid_mask is None else weakref.ref(key_valid_mask)

        seg_is_inf = bool(seg_start.is_inference() or seg_end.is_inference())
        prov_raw = None if seg_is_inf else _lookup_doc_run_provenance(seg_start)
        if seg_is_inf:
            doc_prov: tuple[Any, ...] = ("inference_segs", bsz, t_len, None, None)
        elif (
            prov_raw is not None
            and prov_raw[0] == "single_doc"
            and prov_raw[1] == bsz
            and prov_raw[2] == t_len
            and _tensor_sig(seg_start) == prov_raw[3]
            and _tensor_matches_sig(seg_end, prov_raw[5], prov_raw[4])
        ):
            doc_prov = ("single_doc", bsz, t_len, None, None)
        elif (
            prov_raw is not None
            and prov_raw[0] == "doc_ids"
            and _tensor_sig(seg_start) == prov_raw[3]
            and _tensor_matches_sig(seg_end, prov_raw[5], prov_raw[4])
        ):
            doc_prov = ("doc_ids", bsz, t_len, prov_raw[1], prov_raw[2])
        else:
            doc_prov = ("custom_segs", bsz, t_len, _tensor_sig(seg_start), _tensor_sig(seg_end))

        if lay.n_levels == 0 or m_cap == 0 or t_len == 0:
            return AdaptiveEnvelopeTreeV80(
                layout=lay,
                cfg=cfg,
                node_lo=node_lo,
                node_hi=node_hi,
                node_mean_k=node_mean_k,
                node_mean_v=node_mean_v,
                node_rad=node_rad,
                node_pair_rho=node_pair_rho,
                node_fin=node_fin,
                node_count=node_count,
                node_start=node_start,
                node_valid=node_valid,
                node_left_child=node_left,
                node_right_child=node_right,
                built_seqlen=t_len,
                built_bsz=bsz,
                built_h_kv=h_kv,
                built_d_k=d_k,
                built_d_v=d_v,
                built_dtype=orig_dt,
                built_device=dev,
                k_sig=k_sig,
                k_ref=k_ref,
                v_sig=v_sig,
                v_ref=v_ref,
                doc_prov=doc_prov,
                seg_is_inference=seg_is_inf,
                key_valid_sig=kv_sig,
                key_valid_ref=kv_ref,
                policy_hash_str=cfg.policy_hash(),
            )

        k_bhtd = k.transpose(1, 2).contiguous()
        v_bhtd = v.transpose(1, 2).contiguous()
        p_sz = cfg.page_size
        s_tok = cfg.sink_tokens

        # LEVEL 0 ONLY: single O(T) scan over tokens to populate leaf pages
        cap0 = min(lay.level_caps[0], t_len // p_sz)
        if cap0 > 0:
            t_trim = cap0 * p_sz
            pos0 = torch.arange(t_trim, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, t_trim)
            rel0 = pos0 - (seg_start[:, :t_trim] + s_tok)
            is_leaf_start = (rel0 >= 0) & ((rel0 % p_sz) == 0) & ((pos0 + p_sz) <= seg_end[:, :t_trim])

            ls_trim = is_leaf_start.view(bsz, cap0, p_sz)
            pos_trim = pos0.view(bsz, cap0, p_sz)
            has_leaf = ls_trim.any(dim=-1)
            leaf_start_idx = torch.where(ls_trim, pos_trim, torch.full_like(pos_trim, t_len)).amin(dim=-1)
            leaf_start_safe = leaf_start_idx.clamp(min=0, max=max(0, t_len - p_sz))

            p_ar = torch.arange(p_sz, device=dev, dtype=torch.int64).view(1, 1, p_sz)
            tok_idx = (leaf_start_safe.unsqueeze(-1) + p_ar).clamp(max=max(0, t_len - 1))
            tok_flat = tok_idx.reshape(bsz, 1, cap0 * p_sz, 1)

            k_leaf = k_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_k)).view(bsz, h_kv, cap0, p_sz, d_k)
            v_leaf = v_bhtd.gather(2, tok_flat.expand(bsz, h_kv, cap0 * p_sz, d_v)).view(bsz, h_kv, cap0, p_sz, d_v)

            if key_valid_mask is None:
                k_leaf_fin = torch.isfinite(k_leaf).all(dim=-1).all(dim=-1)
                k_leaf_safe = torch.where(torch.isfinite(k_leaf), k_leaf, torch.zeros_like(k_leaf))
                v_leaf_w = v_leaf.to(dtype=work_dt)
                k_leaf_w = k_leaf_safe.to(dtype=work_dt)
                cnt0 = torch.where(
                    has_leaf,
                    torch.full((bsz, cap0), float(p_sz), device=dev, dtype=work_dt),
                    torch.zeros((bsz, cap0), device=dev, dtype=work_dt),
                )
                lo0 = k_leaf_safe.amin(dim=3)
                hi0 = k_leaf_safe.amax(dim=3)
                mk0 = k_leaf_w.mean(dim=3)
                mv0 = v_leaf_w.mean(dim=3)
                diff0 = k_leaf_w - mk0.unsqueeze(3)
                rad0 = _safe_l2_norm_ub(diff0, dim=-1).amax(dim=3).to(dtype=work_dt)
                rad0 = torch.where(k_leaf_fin, rad0, torch.full_like(rad0, float("inf")))
                rho0_raw = (
                    _rotary_pair_norms_ub(k_leaf_w, rot_eff, cfg.rope_layout).amax(dim=3).to(dtype=work_dt)
                    if use_pair
                    else None
                )
            else:
                kv_leaf = key_valid_mask.gather(1, tok_idx.reshape(bsz, cap0 * p_sz)).view(bsz, 1, cap0, p_sz)
                kv_d = kv_leaf.unsqueeze(-1)
                cnt0 = torch.where(
                    has_leaf,
                    kv_leaf.squeeze(1).to(dtype=work_dt).sum(dim=-1),
                    torch.zeros((bsz, cap0), device=dev, dtype=work_dt),
                )
                has_any_v = (cnt0 > 0.0).unsqueeze(1).unsqueeze(-1)
                k_leaf_fin = ((~kv_d) | torch.isfinite(k_leaf)).all(dim=-1).all(dim=-1)
                k_leaf_safe = torch.where(kv_d & torch.isfinite(k_leaf), k_leaf, torch.zeros_like(k_leaf))
                v_leaf_w = torch.where(kv_d, v_leaf.to(dtype=work_dt), torch.zeros_like(v_leaf, dtype=work_dt))
                k_leaf_w = k_leaf_safe.to(dtype=work_dt)
                pos_inf_k = torch.full_like(k_leaf_safe, float("inf"))
                neg_inf_k = torch.full_like(k_leaf_safe, float("-inf"))
                lo0 = torch.where(
                    has_any_v,
                    torch.where(kv_d, k_leaf_safe, pos_inf_k).amin(dim=3),
                    torch.zeros((bsz, h_kv, cap0, d_k), device=dev, dtype=orig_dt),
                )
                hi0 = torch.where(
                    has_any_v,
                    torch.where(kv_d, k_leaf_safe, neg_inf_k).amax(dim=3),
                    torch.zeros((bsz, h_kv, cap0, d_k), device=dev, dtype=orig_dt),
                )
                cnt0_safe = cnt0.unsqueeze(1).unsqueeze(-1).clamp_min(1.0)
                mk0 = k_leaf_w.sum(dim=3) / cnt0_safe
                mv0 = v_leaf_w.sum(dim=3) / cnt0_safe
                diff0 = torch.where(kv_d, k_leaf_w - mk0.unsqueeze(3), torch.zeros_like(k_leaf_w))
                rad0 = _safe_l2_norm_ub(diff0, dim=-1).amax(dim=3).to(dtype=work_dt)
                rad0 = torch.where(k_leaf_fin, rad0, torch.full_like(rad0, float("inf")))
                if use_pair:
                    pr0 = _rotary_pair_norms_ub(k_leaf_w, rot_eff, cfg.rope_layout).to(dtype=work_dt)
                    rho0_raw = torch.where(kv_d, pr0, torch.zeros_like(pr0)).amax(dim=3)
                else:
                    rho0_raw = None

            off0 = lay.level_offsets[0]
            sl0 = slice(off0, off0 + cap0)
            node_lo[:, :, sl0, :] = lo0
            node_hi[:, :, sl0, :] = hi0
            node_mean_k[:, :, sl0, :] = mk0
            node_mean_v[:, :, sl0, :] = mv0
            node_rad[:, :, sl0] = rad0
            node_fin[:, :, sl0] = k_leaf_fin
            node_count[:, sl0] = cnt0
            node_start[:, sl0] = leaf_start_safe
            node_valid[:, sl0] = has_leaf
            if use_pair and node_pair_rho is not None and rho0_raw is not None:
                rho0 = torch.where(k_leaf_fin.unsqueeze(-1), rho0_raw, torch.full_like(rho0_raw, float("inf")))
                node_pair_rho[:, :, sl0, :] = rho0

        # LEVELS >= 1: TRUE O(T / (P * 2^lvl)) bottom-up merge strictly from level `lvl - 1` nodes (`B11`)!
        for lvl in range(1, lay.n_levels):
            w = lay.level_widths[lvl]
            w_half = lay.level_widths[lvl - 1]
            cap = min(lay.level_caps[lvl], t_len // w)
            if cap == 0:
                continue
            off = lay.level_offsets[lvl]
            off_prev = lay.level_offsets[lvl - 1]
            cap_prev = lay.level_caps[lvl - 1]
            max_prev_slot = off_prev + max(0, cap_prev - 1)

            s_ar = torch.arange(cap, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, cap)
            c0 = (off_prev + 2 * s_ar).clamp(max=max_prev_slot)
            c1 = (off_prev + 2 * s_ar + 1).clamp(max=max_prev_slot)

            st0 = node_start.gather(1, c0)
            st1 = node_start.gather(1, c1)
            ss0 = seg_start.gather(1, st0.clamp(max=t_len - 1))
            se0 = seg_end.gather(1, st0.clamp(max=t_len - 1))
            ss1 = seg_start.gather(1, st1.clamp(max=t_len - 1))
            se1 = seg_end.gather(1, st1.clamp(max=t_len - 1))

            ok0 = node_valid.gather(1, c0) & (((st0 - (ss0 + s_tok)) % w) == 0) & ((st0 + w) <= se0)
            ok1 = node_valid.gather(1, c1) & (((st1 - (ss1 + s_tok)) % w) == 0) & ((st1 + w) <= se1)
            has_blk = ok0 | ok1
            l_slot = torch.where(ok0, c0, c1)
            blk_start_safe = torch.where(ok0, st0, st1)
            r_slot = (l_slot + 1).clamp(max=max_prev_slot)

            lv = node_valid.gather(1, l_slot) & (node_start.gather(1, l_slot) == blk_start_safe)
            rv = node_valid.gather(1, r_slot) & (node_start.gather(1, r_slot) == (blk_start_safe + w_half))
            par_valid = has_blk & lv & rv

            l_idx_d = l_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_k)
            r_idx_d = r_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_k)
            l_idx_dv = l_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_v)
            r_idx_dv = r_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, d_v)
            l_idx_1 = l_slot.unsqueeze(1).expand(bsz, h_kv, cap)
            r_idx_1 = r_slot.unsqueeze(1).expand(bsz, h_kv, cap)

            lo_l = node_lo.gather(2, l_idx_d)
            lo_r = node_lo.gather(2, r_idx_d)
            hi_l = node_hi.gather(2, l_idx_d)
            hi_r = node_hi.gather(2, r_idx_d)
            mk_l = node_mean_k.gather(2, l_idx_d)
            mk_r = node_mean_k.gather(2, r_idx_d)
            mv_l = node_mean_v.gather(2, l_idx_dv)
            mv_r = node_mean_v.gather(2, r_idx_dv)
            rad_l = node_rad.gather(2, l_idx_1)
            rad_r = node_rad.gather(2, r_idx_1)
            cnt_l = node_count.gather(1, l_slot)
            cnt_r = node_count.gather(1, r_slot)
            cnt_p = torch.where(par_valid, cnt_l + cnt_r, torch.zeros_like(cnt_l))
            has_l = (cnt_l > 0.0).unsqueeze(1)
            has_r = (cnt_r > 0.0).unsqueeze(1)
            fin_p = ((~has_l) | node_fin.gather(2, l_idx_1)) & ((~has_r) | node_fin.gather(2, r_idx_1))

            cnt_p_safe = (cnt_l + cnt_r).unsqueeze(1).unsqueeze(-1).clamp_min(1.0)
            wl = cnt_l.unsqueeze(1).unsqueeze(-1) / cnt_p_safe
            wr = cnt_r.unsqueeze(1).unsqueeze(-1) / cnt_p_safe
            mk_p = wl * mk_l + wr * mk_r
            mv_p = wl * mv_l + wr * mv_r
            shift_l = _safe_l2_norm_ub(mk_l - mk_p, dim=-1).to(dtype=work_dt)
            shift_r = _safe_l2_norm_ub(mk_r - mk_p, dim=-1).to(dtype=work_dt)
            cand_rl = torch.where(has_l, (rad_l + shift_l) * c_norm_mul + tiny_pad, torch.zeros_like(rad_l))
            cand_rr = torch.where(has_r, (rad_r + shift_r) * c_norm_mul + tiny_pad, torch.zeros_like(rad_r))
            rad_p = torch.maximum(cand_rl, cand_rr)
            rad_p = torch.where(fin_p, rad_p, torch.full_like(rad_p, float("inf")))

            has_l_d = has_l.unsqueeze(-1)
            has_r_d = has_r.unsqueeze(-1)
            lo_p = torch.where(has_l_d & has_r_d, torch.minimum(lo_l, lo_r), torch.where(has_l_d, lo_l, lo_r))
            hi_p = torch.where(has_l_d & has_r_d, torch.maximum(hi_l, hi_r), torch.where(has_l_d, hi_l, hi_r))

            sl = slice(off, off + cap)
            node_lo[:, :, sl, :] = lo_p
            node_hi[:, :, sl, :] = hi_p
            node_mean_k[:, :, sl, :] = mk_p
            node_mean_v[:, :, sl, :] = mv_p
            node_rad[:, :, sl] = rad_p
            node_fin[:, :, sl] = fin_p
            node_count[:, sl] = cnt_p
            node_start[:, sl] = blk_start_safe
            node_valid[:, sl] = par_valid
            node_left[:, sl] = l_slot
            node_right[:, sl] = r_slot

            if use_pair and node_pair_rho is not None:
                half_r = rot_eff // 2
                l_idx_r = l_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, half_r)
                r_idx_r = r_slot.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, half_r)
                rl_p = torch.where(
                    has_l_d,
                    node_pair_rho.gather(2, l_idx_r),
                    torch.zeros((bsz, h_kv, cap, half_r), device=dev, dtype=work_dt),
                )
                rr_p = torch.where(
                    has_r_d,
                    node_pair_rho.gather(2, r_idx_r),
                    torch.zeros((bsz, h_kv, cap, half_r), device=dev, dtype=work_dt),
                )
                rho_p = torch.maximum(rl_p, rr_p)
                rho_p = torch.where(fin_p.unsqueeze(-1), rho_p, torch.full_like(rho_p, float("inf")))
                node_pair_rho[:, :, sl, :] = rho_p

        return AdaptiveEnvelopeTreeV80(
            layout=lay,
            cfg=cfg,
            node_lo=node_lo,
            node_hi=node_hi,
            node_mean_k=node_mean_k,
            node_mean_v=node_mean_v,
            node_rad=node_rad,
            node_pair_rho=node_pair_rho,
            node_fin=node_fin,
            node_count=node_count,
            node_start=node_start,
            node_valid=node_valid,
            node_left_child=node_left,
            node_right_child=node_right,
            built_seqlen=t_len,
            built_bsz=bsz,
            built_h_kv=h_kv,
            built_d_k=d_k,
            built_d_v=d_v,
            built_dtype=orig_dt,
            built_device=dev,
            k_sig=k_sig,
            k_ref=k_ref,
            v_sig=v_sig,
            v_ref=v_ref,
            doc_prov=doc_prov,
            seg_is_inference=seg_is_inf,
            key_valid_sig=kv_sig,
            key_valid_ref=kv_ref,
            policy_hash_str=cfg.policy_hash(),
        )
