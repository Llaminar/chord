# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Static ``O(log T)`` level-thresholded Incremental Dyadic Bridge Cache (``<= 3.5 GiB`` at 32K on 7B)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    _safe_l2_norm_v80,
    compact_tree_slots_v80,
    higham_gamma_v80,
)
from chord_v80.dense_bridge_decode.config import (
    BridgeDecodeConfigV80,
    build_rope_slow_masks_v80,
    compact_dyadic_layout_v80,
    resolve_default_cross_dtype_v80,
    validate_dtype_hierarchy_v80,
)
from chord_v80.dense_bridge_decode.triton_rope_append_ops import (
    triton_append_kv_masked_v80,
    triton_rollback_kv_tree_v80,
)
from chord_v80.dense_bridge_decode.triton_tree_ops import (
    triton_append_kv_step1_v80,
    triton_compute_leaf_range_v80,
    triton_merge_parent_range_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = ["IncrementalDyadicBridgeCacheV80", "IncrementalLayerTreeStateV80"]


class IncrementalLayerTreeStateV80:
    """Preallocated per-layer static KV + level-thresholded dyadic tree (stores ``C_g`` ONLY for ``lvl >= L_c``)."""

    def __init__(
        self, *, batch_size: int, num_kv_heads: int, head_dim: int, max_seq_len: int,
        sink_len: int, page_size: int, min_cross_level: int, device: torch.device,
        kv_dtype: torch.dtype, acc_dtype: torch.dtype, cross_dtype: torch.dtype,
        rope_theta: float = 1_000_000.0, rope_inv_freq: Tensor | tuple[float, ...] | None = None,
        partial_rotary_factor: float = 1.0, rope_interleaved: bool = False,
    ) -> None:
        self.batch_size, self.num_kv_heads = int(batch_size), int(num_kv_heads)
        self.head_dim, self.max_seq_len = int(head_dim), int(max_seq_len)
        self.sink_len, self.page_size, self.min_cross_level = int(sink_len), int(page_size), int(min_cross_level)
        self.rope_theta, self._m67_epoch = float(rope_theta), 0
        self._rope_spec = (rope_inv_freq, float(partial_rotary_factor), bool(rope_interleaved))
        if self.batch_size < 1 or self.num_kv_heads < 1 or self.head_dim < 1 or self.max_seq_len < 1:
            raise ValueError("batch_size, num_kv_heads, head_dim, and max_seq_len must all be >= 1")
        if self.page_size < 1 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a positive power of 2, got {self.page_size}")
        validate_dtype_hierarchy_v80(kv_dtype, acc_dtype)
        self.device, self.kv_dtype, self.acc_dtype, self.cross_dtype = device, kv_dtype, acc_dtype, cross_dtype
        self.gamma_r = higham_gamma_v80(self.head_dim, self.acc_dtype)
        n_leaves_cap, level_sizes, level_offsets, n_nodes = compact_dyadic_layout_v80(
            self.max_seq_len, self.sink_len, self.page_size
        )
        self.n_leaves_pow2, self.level_sizes, self.num_levels = n_leaves_cap, level_sizes, len(level_sizes)
        self.level_offsets, self.n_nodes = level_offsets, n_nodes
        self.cross_start_offset = (
            self.level_offsets[self.min_cross_level] if self.min_cross_level < self.num_levels else self.n_nodes
        )
        self.n_cross_nodes = max(0, self.n_nodes - self.cross_start_offset)
        b, hkv, d = self.batch_size, self.num_kv_heads, self.head_dim
        self.k_buf = torch.zeros((b, hkv, self.max_seq_len, d), device=device, dtype=kv_dtype)
        self.v_buf = torch.zeros((b, hkv, self.max_seq_len, d), device=device, dtype=kv_dtype)
        self.counts = torch.zeros((b, hkv, self.n_nodes), device=device, dtype=acc_dtype)
        self.k_min = torch.zeros((b, hkv, self.n_nodes, d), device=device, dtype=kv_dtype)
        self.k_max = torch.zeros((b, hkv, self.n_nodes, d), device=device, dtype=kv_dtype)
        self.k_mean = torch.zeros((b, hkv, self.n_nodes, d), device=device, dtype=acc_dtype)
        self.v_sum = torch.zeros((b, hkv, self.n_nodes, d), device=device, dtype=acc_dtype)
        self.radius = torch.zeros((b, hkv, self.n_nodes), device=device, dtype=acc_dtype)
        self.is_exact_const = torch.ones((b, hkv, self.n_nodes), device=device, dtype=torch.bool)
        self.c_cent_hi = torch.zeros((b, hkv, self.n_cross_nodes, d, d), device=device, dtype=cross_dtype)
        lvl_l, st_l, left_l, right_l, leaf_l = [], [], [], [], []
        for lvl in range(self.num_levels):
            cnt = self.level_sizes[lvl]
            ar = torch.arange(cnt, device=device, dtype=torch.int64)
            lvl_l.append(torch.full((cnt,), lvl, device=device, dtype=torch.int64))
            st_l.append(ar << lvl)
            if lvl == 0:
                neg = torch.full((cnt,), -1, device=device, dtype=torch.int64)
                left_l.append(neg)
                right_l.append(neg.clone())
                leaf_l.append(ar)
            else:
                c_off = self.level_offsets[lvl - 1]
                left_l.append(c_off + 2 * ar)
                right_l.append(c_off + 2 * ar + 1)
                leaf_l.append(torch.full((cnt,), -1, device=device, dtype=torch.int64))
        self.node_level, self.node_start = torch.cat(lvl_l, dim=0), torch.cat(st_l, dim=0)
        self.left_child, self.right_child, self.leaf_page = (
            torch.cat(left_l, dim=0), torch.cat(right_l, dim=0), torch.cat(leaf_l, dim=0),
        )
        lvl_sizes_t = torch.cat([torch.full((1,), sz, device=device, dtype=torch.int64) for sz in self.level_sizes])
        self.level_offsets_t = torch.cumsum(lvl_sizes_t, dim=0) - lvl_sizes_t
        self.level_slow_mask_bool, self.level_slow_active_bool = build_rope_slow_masks_v80(
            self.head_dim, self.page_size, self.num_levels, device=device, rope_theta=self.rope_theta,
            rope_inv_freq=rope_inv_freq, partial_rotary_factor=partial_rotary_factor, rope_interleaved=rope_interleaved,
        )
        self.level_slow_mask_i8 = self.level_slow_mask_bool.to(torch.int8).contiguous()
        self.level_slow_active_i8 = self.level_slow_active_bool.to(torch.int8).contiguous()
        self.host_row_lens, self.host_row_leaves = [0] * b, [0] * b
        self.row_lens_t = torch.zeros((b,), device=device, dtype=torch.int64)
        self.row_leaves_t = torch.zeros((b,), device=device, dtype=torch.int64)
        self.dummy_cross_buf = torch.zeros((1,), device=device, dtype=self.cross_dtype)

    def nbytes(self) -> int:
        """Exact GPU byte footprint of all persistent state & topology buffers in this layer."""
        tensors = (
            self.k_buf, self.v_buf, self.counts, self.k_min, self.k_max,
            self.k_mean, self.v_sum, self.radius, self.is_exact_const, self.c_cent_hi,
            self.node_level, self.node_start, self.left_child, self.right_child,
            self.leaf_page, self.level_offsets_t, self.level_slow_mask_bool, self.level_slow_active_bool,
            self.level_slow_mask_i8, self.level_slow_active_i8, self.row_lens_t, self.row_leaves_t,
            self.dummy_cross_buf,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)

    def reset(self) -> None:
        """Zero logical lengths & tree counters without reallocating static buffers."""
        for buf in (self.counts, self.k_min, self.k_max, self.k_mean, self.v_sum, self.radius):
            buf.zero_()
        self.is_exact_const.fill_(True)
        if self.n_cross_nodes > 0:
            self.c_cent_hi.zero_()
        self.host_row_lens, self.host_row_leaves = [0] * self.batch_size, [0] * self.batch_size
        self.row_lens_t.zero_()
        self.row_leaves_t.zero_()
        self._m67_epoch += 1

    def _compute_leaf_range(self, row_slice: slice, p0: int, p1: int) -> None:
        """Compute exact leaf metadata (and ``c_cent_hi`` if ``min_cross_level == 0``) for pages ``[p0, p1)``."""
        n_p = p1 - p0
        if n_p <= 0:
            return
        if triton_compute_leaf_range_v80(self, row_slice, p0, p1):
            return
        t0 = self.sink_len + p0 * self.page_size
        t1 = self.sink_len + p1 * self.page_size
        k_sub = self.k_buf[row_slice, :, t0:t1, :]
        v_sub = self.v_buf[row_slice, :, t0:t1, :]
        b_s = int(k_sub.size(0))
        hkv, d, p_sz = self.num_kv_heads, self.head_dim, self.page_size
        k_kv_l = k_sub.reshape(b_s, hkv, n_p, p_sz, d)
        kmin_kv = k_kv_l.amin(dim=3)
        kmax_kv = k_kv_l.amax(dim=3)
        k_l = k_kv_l.to(self.acc_dtype)
        v_l = v_sub.to(self.acc_dtype).reshape(b_s, hkv, n_p, p_sz, d)

        kmin_l = kmin_kv.to(self.acc_dtype)
        fin_c = torch.isfinite(k_kv_l).all(dim=3)
        leaf_nonfin = ~fin_c.all(dim=-1)
        const_c_l = (kmin_kv == kmax_kv) & fin_c
        const_l = const_c_l.all(dim=-1)
        vs_l = v_l.sum(dim=3)
        km_raw = torch.where(fin_c, (k_l / float(p_sz)).sum(dim=3), torch.full_like(kmin_l, float("nan")))
        km_l = torch.where(const_c_l, kmin_l, km_raw)
        kc_l = torch.where(const_c_l.unsqueeze(3), torch.zeros_like(k_l), k_l - km_l.unsqueeze(3))
        r_raw = _safe_l2_norm_v80(kc_l, dim=-1).amax(dim=-1)
        k_nrm_max = _safe_l2_norm_v80(k_l, dim=-1).amax(dim=-1)
        km_nrm = _safe_l2_norm_v80(km_l, dim=-1)
        r_err_l = (self.gamma_r * r_raw) + (self.gamma_r * k_nrm_max) + (self.gamma_r * km_nrm)
        r_fin = torch.where(const_l, torch.zeros_like(r_raw), r_raw + r_err_l)
        r_l = torch.where(leaf_nonfin, torch.full_like(r_raw, float("nan")), r_fin)

        self.counts[row_slice, :, p0:p1].fill_(float(p_sz))
        self.k_min[row_slice, :, p0:p1, :] = kmin_kv
        self.k_max[row_slice, :, p0:p1, :] = kmax_kv
        self.k_mean[row_slice, :, p0:p1, :] = km_l
        self.v_sum[row_slice, :, p0:p1, :] = vs_l
        self.radius[row_slice, :, p0:p1] = r_l
        self.is_exact_const[row_slice, :, p0:p1] = const_l

        if self.min_cross_level == 0:
            cc_l = torch.matmul(kc_l.transpose(-1, -2), v_l)
            cc_l = torch.where(const_c_l.unsqueeze(-1), torch.zeros_like(cc_l), cc_l)
            self.c_cent_hi[row_slice, :, p0:p1, :, :] = cc_l.to(self.cross_dtype)

    def _merge_parent_range(self, row_slice: slice, lvl: int, par0: int, par1: int, n_valid_leaves: int) -> None:
        """Exact Chan merge for parent indices ``[par0, par1)`` at ``lvl >= 1`` (with ``C_g`` at ``lvl >= L_c``)."""
        n_par = par1 - par0
        if n_par <= 0:
            return
        if triton_merge_parent_range_v80(self, row_slice, lvl, par0, par1, n_valid_leaves):
            return
        dev = self.device
        c_off = self.level_offsets[lvl - 1]
        p_off = self.level_offsets[lvl]
        idx_l = c_off + 2 * torch.arange(par0, par1, device=dev, dtype=torch.int64)
        idx_r = idx_l + 1

        nl = self.counts[row_slice].index_select(2, idx_l)
        nr = self.counts[row_slice].index_select(2, idx_r)
        np_ = nl + nr
        has_l, has_r = nl > 0.0, nr > 0.0
        has_both = has_l & has_r
        np_safe = np_.clamp_min(1.0)

        vsl, vsr = self.v_sum[row_slice].index_select(2, idx_l), self.v_sum[row_slice].index_select(2, idx_r)
        kml, kmr = self.k_mean[row_slice].index_select(2, idx_l), self.k_mean[row_slice].index_select(2, idx_r)
        kminl_kv = self.k_min[row_slice].index_select(2, idx_l)
        kminr_kv = self.k_min[row_slice].index_select(2, idx_r)
        kmaxl_kv = self.k_max[row_slice].index_select(2, idx_l)
        kmaxr_kv = self.k_max[row_slice].index_select(2, idx_r)
        rl, rr = self.radius[row_slice].index_select(2, idx_l), self.radius[row_slice].index_select(2, idx_r)
        cl_c = self.is_exact_const[row_slice].index_select(2, idx_l)
        cr_c = self.is_exact_const[row_slice].index_select(2, idx_r)

        vsp = vsl + vsr
        hb_d, hl_d = has_both.unsqueeze(-1), has_l.unsqueeze(-1)
        kminp_kv = torch.where(hb_d, torch.minimum(kminl_kv, kminr_kv), torch.where(hl_d, kminl_kv, kminr_kv))
        kmaxp_kv = torch.where(hb_d, torch.maximum(kmaxl_kv, kmaxr_kv), torch.where(hl_d, kmaxl_kv, kmaxr_kv))
        kminp = kminp_kv.to(self.acc_dtype)
        l_bad = has_l & (~(
            torch.isfinite(kminl_kv).all(dim=-1) & torch.isfinite(kmaxl_kv).all(dim=-1)
            & torch.isfinite(kml).all(dim=-1) & torch.isfinite(rl)
        ))
        r_bad = has_r & (~(
            torch.isfinite(kminr_kv).all(dim=-1) & torch.isfinite(kmaxr_kv).all(dim=-1)
            & torch.isfinite(kmr).all(dim=-1) & torch.isfinite(rr)
        ))
        any_child_nonfin = l_bad | r_bad
        eq_kv = (kminp_kv == kmaxp_kv) & torch.isfinite(kminp_kv) & torch.isfinite(kmaxp_kv)
        const_c_p = eq_kv & ((np_ > 0.0) & (~any_child_nonfin)).unsqueeze(-1)
        const_p = torch.where(has_both, cl_c & cr_c & eq_kv.all(dim=-1), torch.where(has_l, cl_c, cr_c)) & (
            ~any_child_nonfin
        )
        wl, wr = (nl / np_safe).unsqueeze(-1), (nr / np_safe).unsqueeze(-1)
        kmp = torch.where(
            const_c_p, kminp, torch.where((np_ > 0.0).unsqueeze(-1), wl * kml + wr * kmr, torch.zeros_like(kml))
        )
        dl, dr = torch.where(const_c_p, torch.zeros_like(kml), kml - kmp), torch.where(
            const_c_p, torch.zeros_like(kmr), kmr - kmp
        )
        rl_m = torch.where(has_l, rl + _safe_l2_norm_v80(dl, dim=-1), torch.zeros_like(rl))
        rr_m = torch.where(has_r, rr + _safe_l2_norm_v80(dr, dim=-1), torch.zeros_like(rr))
        rp_raw = torch.maximum(rl_m, rr_m)
        rp_err = (
            (self.gamma_r * rp_raw)
            + (self.gamma_r * _safe_l2_norm_v80(kml, dim=-1))
            + (self.gamma_r * _safe_l2_norm_v80(kmr, dim=-1))
            + (self.gamma_r * _safe_l2_norm_v80(kmp, dim=-1))
        )
        rp_fin = torch.where(const_p, torch.zeros_like(rp_raw), rp_raw + rp_err)
        rp = torch.where(any_child_nonfin, torch.full_like(rp_raw, float("nan")), rp_fin)

        dst0, dst1 = p_off + par0, p_off + par1
        self.counts[row_slice, :, dst0:dst1] = np_
        self.k_min[row_slice, :, dst0:dst1, :] = kminp_kv
        self.k_max[row_slice, :, dst0:dst1, :] = kmaxp_kv
        self.k_mean[row_slice, :, dst0:dst1, :] = kmp
        self.v_sum[row_slice, :, dst0:dst1, :] = vsp
        self.radius[row_slice, :, dst0:dst1] = rp
        self.is_exact_const[row_slice, :, dst0:dst1] = const_p

        if lvl == self.min_cross_level:
            # Exact raw (K, V) materialization at boundary level L_c (zero storage for lvl < L_c!)
            span_tok = self.page_size << lvl
            b_s = int(np_.size(0))
            hkv, d = self.num_kv_heads, self.head_dim
            tok_lim = self.sink_len + n_valid_leaves * self.page_size
            t0 = self.sink_len + par0 * span_tok
            t1_full = self.sink_len + par1 * span_tok
            t1_act = min(t1_full, tok_lim)
            n_act_tok = max(0, t1_act - t0)
            k_raw = torch.zeros((b_s, hkv, n_par * span_tok, d), device=dev, dtype=self.acc_dtype)
            v_raw = torch.zeros((b_s, hkv, n_par * span_tok, d), device=dev, dtype=self.acc_dtype)
            m_tok = torch.zeros((n_par * span_tok,), device=dev, dtype=torch.bool)
            if n_act_tok > 0:
                k_raw[:, :, :n_act_tok, :] = self.k_buf[row_slice, :, t0:t1_act, :].to(self.acc_dtype)
                v_raw[:, :, :n_act_tok, :] = self.v_buf[row_slice, :, t0:t1_act, :].to(self.acc_dtype)
                m_tok[:n_act_tok].fill_(True)
            k_blk = k_raw.reshape(b_s, hkv, n_par, span_tok, d)
            v_blk = v_raw.reshape(b_s, hkv, n_par, span_tok, d)
            m_blk = m_tok.reshape(1, 1, n_par, span_tok, 1)
            kc_blk = torch.where(m_blk & (~const_c_p.unsqueeze(3)), k_blk - kmp.unsqueeze(3), torch.zeros_like(k_blk))
            ccp = torch.matmul(kc_blk.transpose(-1, -2), v_blk)
            ccp = torch.where(const_c_p.unsqueeze(-1), torch.zeros_like(ccp), ccp)
            c0 = dst0 - self.cross_start_offset
            self.c_cent_hi[row_slice, :, c0 : c0 + n_par, :, :] = ccp.to(self.cross_dtype)
        elif lvl > self.min_cross_level:
            ci_l = idx_l - self.cross_start_offset
            ci_r = idx_r - self.cross_start_offset
            ccl = self.c_cent_hi[row_slice].index_select(2, ci_l).to(self.acc_dtype)
            ccr = self.c_cent_hi[row_slice].index_select(2, ci_r).to(self.acc_dtype)
            ccp_raw = ccl + ccr + dl.unsqueeze(-1) * vsl.unsqueeze(-2) + dr.unsqueeze(-1) * vsr.unsqueeze(-2)
            ccp = torch.where(const_c_p.unsqueeze(-1), torch.zeros_like(ccp_raw), ccp_raw)
            c0 = dst0 - self.cross_start_offset
            self.c_cent_hi[row_slice, :, c0 : c0 + n_par, :, :] = ccp.to(self.cross_dtype)

    def _update_tree_rows(self, row_slice: slice, old_leaves: int, new_leaves: int) -> None:
        """Incrementally write newly complete leaves ``[old_leaves, new_leaves)`` & complete ancestors."""
        if new_leaves <= old_leaves:
            return
        self._compute_leaf_range(row_slice, old_leaves, new_leaves)
        for lvl in range(1, self.num_levels):
            par0 = old_leaves >> lvl
            par1 = new_leaves >> lvl
            if par1 > par0:
                self._merge_parent_range(row_slice, lvl, par0, par1, new_leaves)

    @torch.no_grad()
    def append_tokens(
        self, k_new: Tensor, v_new: Tensor, *, valid_mask: Tensor | None = None,
        host_valid_counts: list[int] | None = None, verify_host_counts: bool = True,
        prewritten_kv: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Append ``T_new`` tokens (prefill or 1-step decode) & transactionally update dyadic tree."""
        b_sz, hkv, t_new, d_h = (int(k_new.size(i)) for i in range(4))
        if b_sz != self.batch_size or hkv != self.num_kv_heads or d_h != self.head_dim:
            exp = (self.batch_size, self.num_kv_heads, self.head_dim)
            raise ValueError(f"KV shape mismatch: got {(b_sz, hkv, d_h)}, expected {exp}")
        if tuple(v_new.shape) != tuple(k_new.shape):
            raise ValueError(f"V shape {tuple(v_new.shape)} != K shape {tuple(k_new.shape)}")
        old_lens = list(self.host_row_lens)
        if t_new == 0:
            return old_lens, list(old_lens)

        k_kv = k_new if (k_new.device == self.device and k_new.dtype == self.kv_dtype) else k_new.to(
            device=self.device, dtype=self.kv_dtype
        )
        v_kv = v_new if (v_new.device == self.device and v_new.dtype == self.kv_dtype) else v_new.to(
            device=self.device, dtype=self.kv_dtype
        )

        vm: Tensor | None = None
        if valid_mask is None:
            new_lens = [ol + t_new for ol in old_lens]
        else:
            vm = valid_mask.to(device=self.device, dtype=torch.bool)
            if vm.ndim != 2 or int(vm.size(0)) != b_sz or int(vm.size(1)) != t_new:
                raise ValueError(f"valid_mask shape {tuple(vm.shape)} != {(b_sz, t_new)}")
            if host_valid_counts is not None:
                v_cnts = [int(c) for c in host_valid_counts]
                if len(v_cnts) != b_sz or any(c < 0 or c > t_new for c in v_cnts):
                    raise ValueError(f"Invalid host_valid_counts={v_cnts} for B={b_sz}, T_new={t_new}")
                if verify_host_counts and (not _is_fake_mode_active()):
                    actual = [int(c) for c in vm.to(torch.int64).sum(dim=1).detach().to("cpu").tolist()]
                    if v_cnts != actual:
                        raise ValueError(f"host_valid_counts={v_cnts} != valid_mask counts={actual}")
            elif _is_fake_mode_active():
                v_cnts = [t_new] * b_sz
            else:
                v_cnts = [int(c) for c in vm.to(torch.int64).sum(dim=1).detach().to("cpu").tolist()]
            new_lens = [ol + vc for ol, vc in zip(old_lens, v_cnts, strict=True)]
        if max(new_lens) > self.max_seq_len:
            raise ValueError(f"Sequence length {max(new_lens)} exceeds cache max_seq_len={self.max_seq_len}")

        old_leaves_all = list(self.host_row_leaves)
        new_leaves_all = [max(0, nl - self.sink_len) // self.page_size for nl in new_lens]
        crosses_leaf = any(nl > ol for ol, nl in zip(old_leaves_all, new_leaves_all, strict=True))
        pre_snap = self.snapshot_metadata() if crosses_leaf else None

        row_lens_updated = False
        try:
            if prewritten_kv:
                pass
            elif t_new == 1 and triton_append_kv_step1_v80(self, k_kv, v_kv, valid_mask=vm):
                row_lens_updated = True
            elif t_new > 1 and triton_append_kv_masked_v80(self, k_kv, v_kv, valid_mask=vm):
                pass
            elif vm is None:
                if len(set(old_lens)) == 1:
                    p0 = old_lens[0]
                    self.k_buf[:, :, p0 : p0 + t_new, :] = k_kv
                    self.v_buf[:, :, p0 : p0 + t_new, :] = v_kv
                else:
                    for b in range(b_sz):
                        p0 = old_lens[b]
                        self.k_buf[b, :, p0 : p0 + t_new, :] = k_kv[b]
                        self.v_buf[b, :, p0 : p0 + t_new, :] = v_kv[b]
            else:
                rel_pos = vm.to(torch.int64).cumsum(dim=1) - 1
                for b in range(b_sz):
                    o_b, n_b = old_lens[b], new_lens[b]
                    n_val = n_b - o_b
                    if n_val <= 0:
                        continue
                    pos_b = torch.where(vm[b], rel_pos[b], torch.full_like(rel_pos[b], n_val)).clamp(0, n_val)
                    idx_b = pos_b.view(1, 1, t_new, 1).expand(1, hkv, t_new, d_h)
                    k_row = torch.zeros((1, hkv, n_val + 1, d_h), device=self.device, dtype=self.kv_dtype)
                    v_row = torch.zeros((1, hkv, n_val + 1, d_h), device=self.device, dtype=self.kv_dtype)
                    k_row.scatter_(2, idx_b, k_kv[b : b + 1])
                    v_row.scatter_(2, idx_b, v_kv[b : b + 1])
                    self.k_buf[b : b + 1, :, o_b:n_b, :].copy_(k_row[:, :, :n_val, :])
                    self.v_buf[b : b + 1, :, o_b:n_b, :].copy_(v_row[:, :, :n_val, :])

            # Transactional tree + metadata commit: rollback restores row_lens_t/row_leaves_t & zeroes partial nodes!
            if crosses_leaf:
                if len(set(old_leaves_all)) == 1 and len(set(new_leaves_all)) == 1:
                    self._update_tree_rows(slice(None), old_leaves_all[0], new_leaves_all[0])
                else:
                    for b in range(b_sz):
                        self._update_tree_rows(slice(b, b + 1), old_leaves_all[b], new_leaves_all[b])

            if not row_lens_updated:
                if len(set(new_lens)) == 1 and len(set(old_lens)) == 1:
                    self.row_lens_t.add_(new_lens[0] - old_lens[0])
                else:
                    for b in range(b_sz):
                        delta_b = new_lens[b] - old_lens[b]
                        if delta_b != 0:
                            self.row_lens_t[b : b + 1].add_(delta_b)
                row_lens_updated = True
            if crosses_leaf:
                if len(set(new_leaves_all)) == 1 and len(set(old_leaves_all)) == 1:
                    self.row_leaves_t.add_(new_leaves_all[0] - old_leaves_all[0])
                else:
                    for b in range(b_sz):
                        delta_lv = new_leaves_all[b] - old_leaves_all[b]
                        if delta_lv != 0:
                            self.row_leaves_t[b : b + 1].add_(delta_lv)
            self.host_row_lens = new_lens
            self.host_row_leaves = new_leaves_all
        except Exception:
            if pre_snap is not None:
                self.restore_metadata(pre_snap, touched_leaves=new_leaves_all)
            else:
                for b_i, ol_i in enumerate(old_lens):
                    self.row_lens_t[b_i].fill_(int(ol_i))
                self.host_row_lens = list(old_lens)
                self.host_row_leaves = list(old_leaves_all)
            raise
        return old_lens, new_lens

    @torch.no_grad()
    def rollback_tokens(
        self, target_lens: Tensor, *, zero_kv: bool = False, sync_host_lens: list[int] | None = None
    ) -> bool:
        """Crop rollback: ``O(1)`` logical crop (``zero_kv=False``) or ``O(Delta_T)`` scrub (``zero_kv=True``)."""
        if triton_rollback_kv_tree_v80(self, target_lens, zero_kv=zero_kv, sync_host_lens=sync_host_lens):
            return True
        z_t = torch.zeros_like(self.row_lens_t)
        tgt = torch.minimum(torch.maximum(target_lens.to(device=self.device, dtype=torch.int64), z_t), self.row_lens_t)
        new_lv = torch.minimum((tgt - self.sink_len).clamp_min(0) // self.page_size, self.row_leaves_t)
        if zero_kv and (not _is_fake_mode_active()):
            cur_l = [int(v) for v in self.row_lens_t.detach().to("cpu").tolist()]
            tgt_l = [int(v) for v in tgt.detach().to("cpu").tolist()]
            cur_lv = [int(v) for v in self.row_leaves_t.detach().to("cpu").tolist()]
            new_lv_l = [int(v) for v in new_lv.detach().to("cpu").tolist()]
            for b in range(self.batch_size):
                if cur_l[b] > tgt_l[b]:
                    self.k_buf[b, :, tgt_l[b] : cur_l[b], :].zero_()
                    self.v_buf[b, :, tgt_l[b] : cur_l[b], :].zero_()
                for lvl in range(self.num_levels):
                    ps, pe = new_lv_l[b] >> lvl, cur_lv[b] >> lvl
                    if pe > ps:
                        off = self.level_offsets[lvl]
                        self._zero_node_slice(b, off + ps, off + pe)
        self.row_lens_t.copy_(tgt)
        self.row_leaves_t.copy_(new_lv)
        if sync_host_lens is not None:
            cl = [max(0, min(int(t), ol)) for t, ol in zip(sync_host_lens, self.host_row_lens, strict=True)]
            self.host_row_lens = cl
            self.host_row_leaves = [max(0, c - self.sink_len) // self.page_size for c in cl]
        elif not _is_fake_mode_active():
            self.host_row_lens = [int(v) for v in self.row_lens_t.detach().to("cpu").tolist()]
            self.host_row_leaves = [int(v) for v in self.row_leaves_t.detach().to("cpu").tolist()]
        return True

    def as_dyadic_tree_view(self, row_idx: int | None = None) -> DyadicMomentTreeV80:
        """Build a zero-copy ``DyadicMomentTreeV80`` metadata view (for exact ``dense_bridge`` frontier reuse)."""
        sl: Any = slice(None) if row_idx is None else slice(int(row_idx), int(row_idx) + 1)
        t_len = max(self.host_row_lens) if row_idx is None else self.host_row_lens[int(row_idx)]
        n_lv = max(self.host_row_leaves) if row_idx is None else self.host_row_leaves[int(row_idx)]
        empty_cc = self.c_cent_hi[sl, :, :0, :, :]
        return DyadicMomentTreeV80(
            page_size=self.page_size, sink_len=self.sink_len, t_len=t_len, n_leaves_valid=n_lv,
            n_leaves_pow2=self.n_leaves_pow2, num_levels=self.num_levels, level_offsets=self.level_offsets,
            n_nodes=self.n_nodes, compact_slots=compact_tree_slots_v80(n_lv), counts=self.counts[sl],
            k_sum=self.k_mean[sl, :, :0, :], v_sum=self.v_sum[sl], c_cent=empty_cc,
            k_min=self.k_min[sl].to(self.acc_dtype), k_max=self.k_max[sl].to(self.acc_dtype),
            k_mean=self.k_mean[sl], radius=self.radius[sl], is_exact_const=self.is_exact_const[sl],
            node_level=self.node_level, node_start=self.node_start, level_offsets_t=self.level_offsets_t,
            left_child=self.left_child, right_child=self.right_child, leaf_page=self.leaf_page,
        )

    def _zero_node_slice(self, row_idx: int, n0: int, n1: int) -> None:
        if n1 <= n0:
            return
        for buf in (self.counts, self.k_min, self.k_max, self.k_mean, self.v_sum, self.radius):
            buf[row_idx, :, n0:n1].zero_()
        self.is_exact_const[row_idx, :, n0:n1].fill_(True)
        if self.n_cross_nodes > 0:
            c0, c1 = max(0, n0 - self.cross_start_offset), max(0, min(self.n_cross_nodes, n1 - self.cross_start_offset))
            if c1 > c0:
                self.c_cent_hi[row_idx, :, c0:c1, :, :].zero_()

    def snapshot_metadata(self) -> dict[str, Any]:
        """O(1) lightweight snapshot (complete dyadic nodes are immutable once written; zero node clones!)."""
        return {
            "host_row_lens": list(self.host_row_lens), "host_row_leaves": list(self.host_row_leaves),
            "row_lens_t": self.row_lens_t.clone(), "row_leaves_t": self.row_leaves_t.clone(),
        }

    def restore_metadata(self, snap: dict[str, Any], *, touched_leaves: list[int] | None = None) -> None:
        """Restore logical lengths & zero newly written complete nodes since ``snapshot_metadata``."""
        old_leaves: list[int] = list(snap["host_row_leaves"])
        cur_leaves: list[int] = (
            [max(a, b) for a, b in zip(self.host_row_leaves, touched_leaves, strict=True)]
            if touched_leaves is not None else list(self.host_row_leaves)
        )
        for b in range(self.batch_size):
            o_lv, c_lv = old_leaves[b], cur_leaves[b]
            if c_lv > o_lv:
                for lvl in range(self.num_levels):
                    p_start, p_end = o_lv >> lvl, c_lv >> lvl
                    if p_end > p_start:
                        off = self.level_offsets[lvl]
                        self._zero_node_slice(b, off + p_start, off + p_end)
        self.host_row_lens, self.host_row_leaves = list(snap["host_row_lens"]), old_leaves
        self.row_lens_t.copy_(snap["row_lens_t"])
        self.row_leaves_t.copy_(snap["row_leaves_t"])
        self._m67_epoch += 1


class IncrementalDyadicBridgeCacheV80:
    """Multi-layer static ``O(log T)`` Minimax Dyadic Bridge cache compatible with HF ``past_key_values``."""

    def __init__(
        self, *, n_layers: int, batch_size: int, num_kv_heads: int, head_dim: int,
        config: BridgeDecodeConfigV80, device: torch.device, kv_dtype: torch.dtype,
        rope_theta: float | None = None, rope_inv_freq: Tensor | tuple[float, ...] | None = None,
        partial_rotary_factor: float | None = None,
    ) -> None:
        config.validate()
        self.n_layers, self.batch_size = int(n_layers), int(batch_size)
        self.num_kv_heads, self.head_dim = int(num_kv_heads), int(head_dim)
        self.config, self.device = config, device
        self.kv_dtype = config.kv_dtype if config.kv_dtype is not None else kv_dtype
        self.acc_dtype = (
            config.acc_dtype if config.acc_dtype is not None
            else (torch.float64 if self.kv_dtype == torch.float64 else torch.float32)
        )
        self.cross_dtype = resolve_default_cross_dtype_v80(self.kv_dtype, config.cross_dtype)
        eff_theta = float(config.rope_theta if config.rope_theta is not None else (rope_theta or 1_000_000.0))
        eff_prf = float(
            config.partial_rotary_factor if config.partial_rotary_factor is not None
            else (partial_rotary_factor if partial_rotary_factor is not None else 1.0)
        )
        self.layers: list[IncrementalLayerTreeStateV80] = [
            IncrementalLayerTreeStateV80(
                batch_size=self.batch_size, num_kv_heads=self.num_kv_heads, head_dim=self.head_dim,
                max_seq_len=config.max_seq_len, sink_len=config.sink_len, page_size=config.page_size,
                min_cross_level=config.min_cross_level, device=device, kv_dtype=self.kv_dtype,
                acc_dtype=self.acc_dtype, cross_dtype=self.cross_dtype, rope_theta=eff_theta,
                rope_inv_freq=rope_inv_freq, partial_rotary_factor=eff_prf, rope_interleaved=config.rope_interleaved,
            )
            for _ in range(self.n_layers)
        ]
        self.active_valid_mask: Tensor | None = None
        self.active_host_valid_counts: list[int] | None = None
        self.active_verify_host_counts, self.telemetry = True, None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """HF ``Cache``-compatible pure-Python sequence length (ZERO GPU->CPU sync!)."""
        lens = self.layers[int(layer_idx)].host_row_lens
        return max(lens) if lens else 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, q_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + int(q_length), 0

    def get_max_cache_shape(self) -> int:
        return self.config.max_seq_len

    def nbytes(self) -> int:
        return sum(lay.nbytes() for lay in self.layers)

    def reset(self) -> None:
        """Reset all layers without freeing preallocated static storage."""
        for lay in self.layers:
            lay.reset()
        self.active_valid_mask, self.active_host_valid_counts = None, None
        if self.telemetry is not None:
            self.telemetry.reset()

    def snapshot(self) -> list[dict[str, Any]]:
        """Snapshot all layers for prefix-shared choice scoring."""
        return [lay.snapshot_metadata() for lay in self.layers]

    def restore(self, snaps: list[dict[str, Any]]) -> None:
        """Restore all layers from ``snapshot()``."""
        if len(snaps) != self.n_layers:
            raise ValueError(f"Snapshot layer count {len(snaps)} != {self.n_layers}")
        for lay, sn in zip(self.layers, snaps, strict=True):
            lay.restore_metadata(sn)
