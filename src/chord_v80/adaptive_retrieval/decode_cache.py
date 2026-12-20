# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""True O(log T + B_open) incremental decode cache for all 5 retrieval arms."""

from __future__ import annotations

import math
import weakref

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    _MAX_SAFE_INT_CFG,
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    _is_fake_mode_active,
    _validate_int_strict,
    compute_adaptive_tree_layout_v80,
)
from chord_v80.adaptive_retrieval.decode_carry import close_carry_chain_batched_v80
from chord_v80.adaptive_retrieval.decode_step import decode_step_body_v80
from chord_v80.adaptive_retrieval.fixed_beam_tree import FixedBeamTreeV80, _build_fixed_beam_tree_v80
from chord_v80.adaptive_retrieval.numerics import (
    _build_default_dir_bank_device,
    _no_autocast_ctx,
    _rounding_consts,
    _tensor_sig,
    _validate_qkv_shapes,
    compute_doc_runs_device_v80,
)
from chord_v80.adaptive_retrieval.prefill import adaptive_dyadic_attention_v80
from chord_v80.adaptive_retrieval.tree import (
    AdaptiveEnvelopeTreeV80,
    build_adaptive_envelope_tree_v80,
)
from chord_v80.adaptive_retrieval.triton_adaptive_kernels import CUDAGraphDecodeCacheV80


class AdaptiveDyadicDecodeCacheV80:
    """Preallocated GPU incremental decode cache supporting ALL 5 arms & multi-document resets (`B09`, `B10`, `B25`).

    - Allocates ONLY the buffers required by `cfg.routing_mode` (zero wasted envelope buffers in
      dense/fixed/beam arms!).
    - Transactional pre-mutation validation (invalid calls NEVER mutate `cur_len` or buffers!).
    - Supports multi-document packed runs via `doc_ids` in `prefill_init` and `doc_id` in `decode_step`.
    - True `O(log T)` incremental carry-chain decode for `adaptive_envelope`, `fixed_dyadic_k1`,
      `fixed_dyadic_k9`, and `beam_mean_k9` (ZERO prefix rebuilds!).
    """

    def __init__(
        self,
        bsz: int,
        max_seqlen: int,
        h_q: int,
        h_kv: int,
        d_k: int,
        d_v: int,
        cfg: AdaptiveDyadicConfigV80,
        *,
        device: torch.device,
        dtype: torch.dtype,
        dir_bank: Tensor | None = None,
    ) -> None:
        self.bsz = _validate_int_strict(bsz, "bsz", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.max_seqlen = _validate_int_strict(max_seqlen, "max_seqlen", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.h_q = _validate_int_strict(h_q, "h_q", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.h_kv = _validate_int_strict(h_kv, "h_kv", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        if self.h_q % self.h_kv != 0:
            raise ValueError(f"h_q ({h_q}) must be divisible by h_kv ({h_kv})")
        self.d_k = _validate_int_strict(d_k, "d_k", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        self.d_v = _validate_int_strict(d_v, "d_v", min_val=1, max_val=_MAX_SAFE_INT_CFG)
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be floating-point, got {dtype}")
        if cfg.envelope_mode == "box_ball_pair" and cfg.rotary_dim > 0 and (min(cfg.rotary_dim, d_k) % 2 != 0):
            raise ValueError(f"Effective rotary_dim must be even, got min({cfg.rotary_dim}, {d_k})")

        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.work_dt = torch.float64 if dtype == torch.float64 else torch.float32
        self.layout = compute_adaptive_tree_layout_v80(max_seqlen, cfg)
        self.cur_len: int = 0
        self._total_closures_t = torch.zeros((), device=device, dtype=torch.int64)
        self.rot_eff = min(cfg.rotary_dim, d_k)
        self.use_pair = (
            (cfg.routing_mode == "adaptive_envelope") and (cfg.envelope_mode == "box_ball_pair") and (self.rot_eff >= 2)
        )

        # Raw KV storage [B, H_kv, max_seq, D] (allocated for all arms)
        self.k_cache = torch.zeros((bsz, h_kv, max_seqlen, d_k), device=device, dtype=dtype)
        self.v_cache = torch.zeros((bsz, h_kv, max_seqlen, d_v), device=device, dtype=dtype)
        self.key_valid_cache = torch.ones((bsz, max_seqlen), device=device, dtype=torch.bool)
        self.has_key_mask: bool = False
        # Per-batch contiguous run state (`B09`: supports multi-document transitions!)
        self.doc_id_cache = torch.zeros((bsz, max_seqlen), device=device, dtype=torch.int64)
        self.run_start = torch.zeros((bsz,), device=device, dtype=torch.int64)
        self.has_doc_state: bool = False
        self.is_single_doc_zero: bool = True
        self.decode_hist = torch.zeros((cfg.extra_page_budget + 1,), device=device, dtype=torch.int64)
        self.graph_cache = CUDAGraphDecodeCacheV80(device)

        m_cap = self.layout.total_slots
        self.node_start = (
            torch.zeros((bsz, m_cap), device=device, dtype=torch.int64) if cfg.routing_mode != "dense_exact" else None
        )
        self.node_valid = (
            torch.zeros((bsz, m_cap), device=device, dtype=torch.bool) if cfg.routing_mode != "dense_exact" else None
        )
        self.node_left = (
            torch.zeros((bsz, m_cap), device=device, dtype=torch.int64) if cfg.routing_mode != "dense_exact" else None
        )
        self.node_right = (
            torch.zeros((bsz, m_cap), device=device, dtype=torch.int64) if cfg.routing_mode != "dense_exact" else None
        )

        # Arm-specific arena allocation (`B25`: zero wasted envelope storage in nonadaptive arms!)
        self.node_lo: Tensor | None = None
        self.node_hi: Tensor | None = None
        self.node_mean_k: Tensor | None = None
        self.node_mean_v: Tensor | None = None
        self.node_rad: Tensor | None = None
        self.node_pair_rho: Tensor | None = None
        self.node_fin: Tensor | None = None
        self.node_count: Tensor | None = None

        self.fb_k_tot: int = 0
        self.fb_dir_bank: Tensor | None = None
        self.fb_node_k: Tensor | None = None
        self.fb_node_v: Tensor | None = None
        self.fb_node_cnt: Tensor | None = None
        self.fb_node_pidx: Tensor | None = None
        self.fb_node_pdist: Tensor | None = None

        if cfg.routing_mode == "adaptive_envelope":
            self.node_lo = torch.zeros((bsz, h_kv, m_cap, d_k), device=device, dtype=dtype)
            self.node_hi = torch.zeros((bsz, h_kv, m_cap, d_k), device=device, dtype=dtype)
            self.node_mean_k = torch.zeros((bsz, h_kv, m_cap, d_k), device=device, dtype=self.work_dt)
            self.node_mean_v = torch.zeros((bsz, h_kv, m_cap, d_v), device=device, dtype=self.work_dt)
            self.node_rad = torch.zeros((bsz, h_kv, m_cap), device=device, dtype=self.work_dt)
            self.node_pair_rho = (
                torch.zeros((bsz, h_kv, m_cap, self.rot_eff // 2), device=device, dtype=self.work_dt)
                if self.use_pair
                else None
            )
            self.node_fin = torch.ones((bsz, h_kv, m_cap), device=device, dtype=torch.bool)
            self.node_count = torch.zeros((bsz, m_cap), device=device, dtype=self.work_dt)
        elif cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            is_k9 = cfg.routing_mode in ("fixed_dyadic_k9", "beam_mean_k9")
            k_dir = (cfg.num_dir_inv + cfg.num_dir_full) if is_k9 else 0
            self.fb_k_tot = 1 + k_dir
            if k_dir > 0:
                if dir_bank is not None:
                    if tuple(dir_bank.shape) != (h_kv, k_dir, d_k) or dir_bank.device != device:
                        raise ValueError(f"dir_bank must have shape ({h_kv}, {k_dir}, {d_k}) on {device}")
                    self.fb_dir_bank = dir_bank.to(dtype=self.work_dt)
                else:
                    self.fb_dir_bank = _build_default_dir_bank_device(h_kv, d_k, cfg, device, self.work_dt)
            self.fb_node_k = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot + 1, d_k), device=device, dtype=self.work_dt)
            self.fb_node_v = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot + 1, d_v), device=device, dtype=self.work_dt)
            self.fb_node_cnt = torch.ones((bsz, h_kv, m_cap, self.fb_k_tot + 1), device=device, dtype=self.work_dt)
            self.fb_node_pidx = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot), device=device, dtype=torch.int64)
            self.fb_node_pdist = torch.zeros((bsz, h_kv, m_cap, self.fb_k_tot), device=device, dtype=self.work_dt)

    @property
    def total_closures(self) -> int:
        """Total leaf + parent carry-chain closures executed during decode (`R2-08`, zero sync inside decode!)."""
        return 0 if _is_fake_mode_active() else int(self._total_closures_t.item())

    def _reset_metrics_and_valid(self) -> None:
        self.cur_len = 0
        self._total_closures_t.zero_()
        self.has_doc_state = False
        self.is_single_doc_zero = True
        self.has_key_mask = False
        self.key_valid_cache.fill_(True)
        self.decode_hist.zero_()
        self.graph_cache.clear()
        self.run_start.zero_()
        if self.node_valid is not None:
            self.node_valid.zero_()
        if self.node_count is not None:
            self.node_count.zero_()

    def _as_adaptive_tree(self, seg_s: Tensor, seg_e: Tensor, k_ref: Tensor, v_ref: Tensor) -> AdaptiveEnvelopeTreeV80:
        assert self.node_lo is not None and self.node_hi is not None and self.node_mean_k is not None
        assert (
            self.node_mean_v is not None
            and self.node_rad is not None
            and self.node_fin is not None
            and self.node_count is not None
        )
        assert (
            self.node_start is not None
            and self.node_valid is not None
            and self.node_left is not None
            and self.node_right is not None
        )
        return AdaptiveEnvelopeTreeV80(
            layout=self.layout,
            cfg=self.cfg,
            node_lo=self.node_lo,
            node_hi=self.node_hi,
            node_mean_k=self.node_mean_k,
            node_mean_v=self.node_mean_v,
            node_rad=self.node_rad,
            node_pair_rho=self.node_pair_rho,
            node_fin=self.node_fin,
            node_count=self.node_count,
            node_start=self.node_start,
            node_valid=self.node_valid,
            node_left_child=self.node_left,
            node_right_child=self.node_right,
            built_seqlen=int(k_ref.size(1)),
            built_bsz=self.bsz,
            built_h_kv=self.h_kv,
            built_d_k=self.d_k,
            built_d_v=self.d_v,
            built_dtype=self.dtype,
            built_device=self.device,
            k_sig=_tensor_sig(k_ref),
            k_ref=weakref.ref(k_ref),
            v_sig=_tensor_sig(v_ref),
            v_ref=weakref.ref(v_ref),
            doc_prov=("internal_decode", self.bsz, int(k_ref.size(1)), None, None),
            seg_is_inference=bool(seg_s.is_inference() or seg_e.is_inference()),
            key_valid_sig=None,
            key_valid_ref=None,
            policy_hash_str=self.cfg.policy_hash(),
        )

    def _validate_step_tensors(self, q: Tensor, k: Tensor, v: Tensor, expected_t: int | None) -> int:
        b, t, hq, hkv, dk, dv = _validate_qkv_shapes(q, k, v, None, self.cfg)
        if (b, hq, hkv, dk, dv) != (self.bsz, self.h_q, self.h_kv, self.d_k, self.d_v):
            raise ValueError(
                f"Cache tensor shape mismatch: expected ({self.bsz}, T, {self.h_q}/{self.h_kv}, "
                f"{self.d_k}/{self.d_v}), "
                f"got ({b}, {t}, {hq}/{hkv}, {dk}/{dv})"
            )
        if q.device != self.device or q.dtype != self.dtype or k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError(f"Cache device/dtype mismatch: expected {self.device}/{self.dtype}")
        if expected_t is not None and t != expected_t:
            raise ValueError(f"Expected sequence length {expected_t}, got {t}")
        return t

    def prefill_init(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        doc_ids: Tensor | None = None,
        key_valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
        """Transactionally validate, compute & commit cache state from prefill `[B, T_p, H, D]` (`B09`, `R2-05`,
        `R2-06`, `R2-08`).
        """
        t_p = self._validate_step_tensors(q, k, v, expected_t=None)
        if t_p > self.max_seqlen:
            raise ValueError(f"Prefill length {t_p} exceeds max_seqlen {self.max_seqlen}")
        if doc_ids is not None:
            _validate_qkv_shapes(q, k, v, doc_ids, self.cfg)
        if key_valid_mask is not None:
            if (
                tuple(key_valid_mask.shape) != (self.bsz, t_p)
                or key_valid_mask.dtype != torch.bool
                or key_valid_mask.device != self.device
            ):
                raise ValueError(f"key_valid_mask must be bool tensor ({self.bsz}, {t_p}) on {self.device}")

        # Compute segments, trees, and prefill outputs FIRST before mutating ANY persistent cache state (`R2-08`)!
        seg_s, seg_e = compute_doc_runs_device_v80(self.bsz, t_p, self.device, doc_ids)
        built: AdaptiveEnvelopeTreeV80 | None = None
        fb: FixedBeamTreeV80 | None = None
        if self.cfg.routing_mode == "adaptive_envelope":
            built = build_adaptive_envelope_tree_v80(
                k, v, seg_s, seg_e, self.cfg, self.layout, key_valid_mask=key_valid_mask
            )
            out, stats = adaptive_dyadic_attention_v80(
                q,
                k,
                v,
                self.cfg,
                doc_ids=doc_ids,
                tree=built,
                key_valid_mask=key_valid_mask,
                _internal_segs=(seg_s, seg_e),
                _trust_internal_tree=True,
            )
        elif self.cfg.routing_mode in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            fb = _build_fixed_beam_tree_v80(
                k,
                v,
                seg_s,
                seg_e,
                self.cfg,
                self.layout,
                dir_bank=self.fb_dir_bank,
                key_valid_mask=key_valid_mask,
            )
            # Reuse `fb` directly — strictly ONE tree build per prefill (`R2-08`)!
            out, stats = adaptive_dyadic_attention_v80(
                q,
                k,
                v,
                self.cfg,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                dir_bank=self.fb_dir_bank,
                _internal_segs=(seg_s, seg_e),
                _internal_fb_tree=fb,
            )
        else:
            out, stats = adaptive_dyadic_attention_v80(
                q,
                k,
                v,
                self.cfg,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                _internal_segs=(seg_s, seg_e),
            )

        # Atomic commit AFTER all validations, tree builds, and attention computations succeeded!
        self._reset_metrics_and_valid()
        if t_p > 0:
            self.k_cache[:, :, :t_p, :] = k.transpose(1, 2)
            self.v_cache[:, :, :t_p, :] = v.transpose(1, 2)
            if key_valid_mask is not None:
                self.key_valid_cache[:, :t_p] = key_valid_mask
                self.has_key_mask = True
            if doc_ids is not None:
                self.doc_id_cache[:, :t_p] = doc_ids.to(dtype=torch.int64)
                self.is_single_doc_zero = False
            else:
                self.doc_id_cache[:, :t_p].zero_()
                self.is_single_doc_zero = True
            self.run_start.copy_(seg_s[:, t_p - 1])
            self.has_doc_state = True
        self.cur_len = t_p

        if built is not None:
            assert self.node_lo is not None and self.node_hi is not None and self.node_mean_k is not None
            assert (
                self.node_mean_v is not None
                and self.node_rad is not None
                and self.node_fin is not None
                and self.node_count is not None
            )
            assert (
                self.node_start is not None
                and self.node_valid is not None
                and self.node_left is not None
                and self.node_right is not None
            )
            self.node_lo.copy_(built.node_lo)
            self.node_hi.copy_(built.node_hi)
            self.node_mean_k.copy_(built.node_mean_k)
            self.node_mean_v.copy_(built.node_mean_v)
            self.node_rad.copy_(built.node_rad)
            if self.use_pair and self.node_pair_rho is not None and built.node_pair_rho is not None:
                self.node_pair_rho.copy_(built.node_pair_rho)
            self.node_fin.copy_(built.node_fin)
            self.node_count.copy_(built.node_count)
            self.node_start.copy_(built.node_start)
            self.node_valid.copy_(built.node_valid)
            self.node_left.copy_(built.node_left_child)
            self.node_right.copy_(built.node_right_child)
        elif fb is not None:
            assert self.fb_node_k is not None and self.fb_node_v is not None and self.fb_node_cnt is not None
            assert self.fb_node_pidx is not None and self.fb_node_pdist is not None
            assert (
                self.node_start is not None
                and self.node_valid is not None
                and self.node_left is not None
                and self.node_right is not None
            )
            self.fb_node_k.copy_(fb.node_k)
            self.fb_node_v.copy_(fb.node_v)
            self.fb_node_cnt.copy_(fb.node_cnt)
            self.fb_node_pidx.copy_(fb.node_pidx)
            self.fb_node_pdist.copy_(fb.node_pdist)
            self.node_start.copy_(fb.node_start)
            self.node_valid.copy_(fb.node_valid)
            self.node_left.copy_(fb.node_left)
            self.node_right.copy_(fb.node_right)

        return out, stats

    def _close_carry_chain_batched(self, t_idx: int) -> None:
        close_carry_chain_batched_v80(self, t_idx)

    def decode_step(
        self,
        q_new: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        *,
        doc_id: Tensor | int | None = None,
        key_valid: Tensor | bool | None = None,
    ) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
        """Transactionally append 1 token `[B, 1, H, D]` and run true incremental decode across ALL 5 arms (`B09`,
        `B10`, `R2-02`, `R2-06`).
        """
        # Transactional pre-mutation validation (`B09`)!
        self._validate_step_tensors(q_new, k_new, v_new, expected_t=1)
        if self.cur_len >= self.max_seqlen:
            raise ValueError(f"Decode cache full at cur_len={self.cur_len} == max_seqlen={self.max_seqlen}")
        doc_t: Tensor | None = None
        if doc_id is not None:
            if isinstance(doc_id, int) and not isinstance(doc_id, bool):
                doc_t = torch.full((self.bsz,), doc_id, device=self.device, dtype=torch.int64)
            elif isinstance(doc_id, Tensor):
                if doc_id.shape not in ((self.bsz,), (self.bsz, 1)) or doc_id.device != self.device:
                    raise ValueError(f"doc_id tensor must have shape ({self.bsz},) or ({self.bsz}, 1) on {self.device}")
                if doc_id.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
                    raise ValueError(f"doc_id tensor must be integer (not bool/float), got {doc_id.dtype}")
                doc_t = doc_id.reshape(self.bsz).to(dtype=torch.int64)
            else:
                raise ValueError(f"doc_id must be int or integer Tensor, got {type(doc_id).__name__}")
        kv_t: Tensor | None = None
        if key_valid is not None:
            if isinstance(key_valid, bool):
                kv_t = torch.full((self.bsz,), key_valid, device=self.device, dtype=torch.bool)
            elif isinstance(key_valid, Tensor):
                if (
                    key_valid.shape not in ((self.bsz,), (self.bsz, 1))
                    or key_valid.device != self.device
                    or key_valid.dtype != torch.bool
                ):
                    raise ValueError(f"key_valid tensor must be bool ({self.bsz},) or ({self.bsz}, 1) on {self.device}")
                kv_t = key_valid.reshape(self.bsz)
            else:
                raise ValueError(f"key_valid must be bool or bool Tensor, got {type(key_valid).__name__}")

        t_idx = self.cur_len
        self.k_cache[:, :, t_idx : t_idx + 1, :] = k_new.transpose(1, 2)
        self.v_cache[:, :, t_idx : t_idx + 1, :] = v_new.transpose(1, 2)
        if kv_t is not None:
            self.key_valid_cache[:, t_idx] = kv_t
            self.has_key_mask = True
        else:
            self.key_valid_cache[:, t_idx] = True
        if doc_t is not None:
            self.is_single_doc_zero = False
            self.doc_id_cache[:, t_idx] = doc_t
            if self.has_doc_state:
                prev_doc = self.doc_id_cache[:, t_idx - 1]
                changed = doc_t != prev_doc
                self.run_start.copy_(torch.where(changed, torch.full_like(self.run_start, t_idx), self.run_start))
            else:
                self.run_start.fill_(t_idx)
        else:
            if self.has_doc_state:
                self.doc_id_cache[:, t_idx] = self.doc_id_cache[:, t_idx - 1]
            else:
                self.doc_id_cache[:, t_idx].zero_()
                self.run_start.fill_(t_idx)
        self.has_doc_state = True
        self.cur_len = t_idx + 1
        m_total = self.cur_len

        cfg = self.cfg
        dev = self.device
        work_dt = self.work_dt
        eps_w = float(torch.finfo(work_dt).eps)
        g_rep = self.h_q // self.h_kv
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_k))
        c_dot, _, tiny_pad = _rounding_consts(work_dt, self.d_k)

        with _no_autocast_ctx(dev):
            return self._decode_step_body(
                q_new, k_new, v_new, t_idx, m_total, cfg, dev, work_dt, eps_w, g_rep, inv_sqrt_d, c_dot, tiny_pad
            )

    def _decode_step_body(
        self,
        q_new: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        t_idx: int,
        m_total: int,
        cfg: AdaptiveDyadicConfigV80,
        dev: torch.device,
        work_dt: torch.dtype,
        eps_w: float,
        g_rep: int,
        inv_sqrt_d: float,
        c_dot: float,
        tiny_pad: float,
    ) -> tuple[Tensor, AdaptiveAttentionStatsV80]:
        return decode_step_body_v80(
            self,
            q_new,
            k_new,
            v_new,
            t_idx,
            m_total,
            cfg,
            dev,
            work_dt,
            eps_w,
            g_rep,
            inv_sqrt_d,
            c_dot,
            tiny_pad,
        )
