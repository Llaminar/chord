# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Non-invasive HuggingFace self-attention wrapper and transactional model patcher."""

from __future__ import annotations

import math
import weakref
from dataclasses import replace as _dc_replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.adaptive_retrieval.baselines import _dense_causal_attention_tiled_v80
from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
)
from chord_v80.adaptive_retrieval.decode_cache import AdaptiveDyadicDecodeCacheV80
from chord_v80.adaptive_retrieval.hf_utils import (
    _extract_key_valid_mask_from_attn_mask,
    _get_hf_cache_seq_len,
    _infer_attn_head_geometry,
    _invalidate_stats_for_prefix_mismatch,
)
from chord_v80.adaptive_retrieval.numerics import _rounding_consts
from chord_v80.adaptive_retrieval.prefill import adaptive_dyadic_attention_v80
from chord_v80.adaptive_retrieval.scoring import _exact_dot_and_lb, _online_softmax_merge


class AdaptiveDyadicHFAttentionWrapperV80(nn.Module):
    """Non-invasive HF self-attention wrapper for Qwen2.5 & Qwen3.5 LM/VLM full-attention layers (`B17`–`B20`, `B25`,
    `R3-05`, `R3-06`, `R4-04`, `R4-05`).
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        cfg: AdaptiveDyadicConfigV80,
        max_seqlen: int,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.max_seqlen = max_seqlen
        self._cache: AdaptiveDyadicDecodeCacheV80 | None = None
        self._hf_caches: weakref.WeakKeyDictionary[Any, AdaptiveDyadicDecodeCacheV80] = weakref.WeakKeyDictionary()
        self.last_stats: AdaptiveAttentionStatsV80 | None = None
        self.prefill_stats: list[AdaptiveAttentionStatsV80] = []
        self.decode_stats: list[AdaptiveAttentionStatsV80] = []
        self.backend_actual: str = "adaptive_v80" if cfg.routing_mode == "adaptive_envelope" else cfg.routing_mode

    def reset_cache(self) -> None:
        self._cache = None
        self._hf_caches.clear()
        self.last_stats = None
        self.prefill_stats.clear()
        self.decode_stats.clear()

    def _resolve_hf_cache_state(
        self, q_len: int, bsz: int, hf_cache: Any
    ) -> tuple[bool, AdaptiveDyadicDecodeCacheV80 | None]:
        """Resolve per-HF-cache private KV state with fail-closed lifecycle enforcement (`R3-06`, `R4-05`).

        - Absent `hf_cache is None`: ALWAYS starts a fresh independent prefill (never inherits stale state!).
        - Multiple interleaved `DynamicCache` instances: each owns its own private KV cache in `_hf_caches`.
        - Unowned non-empty `hf_cache` (`hf_len > 0` without a private entry), chunked `q_len > 1` onto
          non-empty cache, or mismatched `hf_len`/`bsz`: fails closed with `ValueError`.
        """
        if hf_cache is None:
            return True, None
        existing = self._hf_caches.get(hf_cache)
        hf_len = _get_hf_cache_seq_len(hf_cache, self.layer_idx)
        if q_len > 1:
            if hf_len is not None and hf_len > 0:
                raise ValueError(
                    f"Unsupported multi-token continuation (q_len={q_len}) onto non-empty HF cache "
                    f"(seq_len={hf_len}) at layer {self.layer_idx} (`R4-05`)."
                )
            return True, None
        # q_len == 1
        if existing is not None:
            if hf_len is not None and hf_len == 0:
                return True, None
            if existing.bsz != bsz or (hf_len is not None and hf_len != existing.cur_len):
                raise ValueError(
                    f"HF cache state mismatch at layer {self.layer_idx}: hf_len={hf_len}, "
                    f"private_len={existing.cur_len}, bsz={bsz}/{existing.bsz} (`R4-05`)."
                )
            return False, existing
        if hf_len is not None and hf_len > 0:
            raise ValueError(
                f"Cannot resume unowned non-empty HF cache (seq_len={hf_len}) at layer {self.layer_idx} "
                "without matching private KV state (`R4-05`)."
            )
        return True, None

    def _bind_private_cache(self, hf_cache: Any, priv_cache: AdaptiveDyadicDecodeCacheV80) -> None:
        self._cache = priv_cache
        if hf_cache is not None:
            self._hf_caches[hf_cache] = priv_cache

    def _apply_rotary_pos_emb(self, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        rot_dim = int(cos.size(-1))
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

        def _rot_half(x: Tensor) -> Tensor:
            h = x.size(-1) // 2
            return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

        c = cos.unsqueeze(1) if cos.ndim == 3 else cos
        s = sin.unsqueeze(1) if sin.ndim == 3 else sin
        q_rot = (q_rot * c) + (_rot_half(q_rot) * s)
        k_rot = (k_rot * c) + (_rot_half(k_rot) * s)
        return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)

    def _sync_hf_cache_length(
        self, past_key_values: Any, q_len: int, bsz: int, dev: torch.device, dtype: torch.dtype
    ) -> None:
        """Keep HF `DynamicCache`/`Cache` length synchronized purely on-device (`B19`, `R2-05`: ZERO `lift_fresh`!)."""
        if past_key_values is None:
            return
        target_len = self._cache.cur_len if self._cache is not None else q_len
        if target_len <= 0:
            return
        # Transformers >=5.x DynamicCache (`layers` list of DynamicLayer): bypass `torch.tensor([])`
        # lazy_initialization!
        if hasattr(past_key_values, "layers"):
            try:
                rep_cls = getattr(past_key_values, "layer_class_to_replicate", None)
                if rep_cls is not None:
                    while len(past_key_values.layers) <= self.layer_idx:
                        past_key_values.layers.append(rep_cls())
                if self.layer_idx < len(past_key_values.layers):
                    lyr = past_key_values.layers[self.layer_idx]
                    cur_hf = int(lyr.get_seq_length()) if hasattr(lyr, "get_seq_length") else 0
                    if cur_hf < target_len:
                        stub = torch.empty((bsz, 1, target_len, 1), device=dev, dtype=dtype)
                        lyr.device = dev
                        lyr.keys = stub
                        lyr.values = stub
                        lyr.is_initialized = True
                    return
            except Exception:
                pass
        # Transformers 4.x DynamicCache (`key_cache` / `value_cache` lists)
        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            try:
                kc = past_key_values.key_cache
                vc = past_key_values.value_cache
                while len(kc) <= self.layer_idx:
                    empty_stub = torch.empty((bsz, 1, 0, 1), device=dev, dtype=dtype)
                    kc.append(empty_stub)
                    vc.append(empty_stub)
                if int(kc[self.layer_idx].size(-2)) < target_len:
                    stub = torch.empty((bsz, 1, target_len, 1), device=dev, dtype=dtype)
                    kc[self.layer_idx] = stub
                    vc[self.layer_idx] = stub
                return
            except Exception:
                pass
        if hasattr(past_key_values, "update") and hasattr(past_key_values, "get_seq_length"):
            try:
                cur_hf = int(past_key_values.get_seq_length(self.layer_idx))
                if cur_hf < target_len:
                    stub = torch.empty((bsz, 1, target_len - cur_hf, 1), device=dev, dtype=dtype)
                    past_key_values.update(stub, stub, self.layer_idx)
            except Exception:
                pass

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        cache: Any = None,
        cache_position: Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        orig = self.orig_attn
        bsz, q_len, _ = hidden_states.shape
        num_heads, num_kv_heads, head_dim = _infer_attn_head_geometry(orig)

        q_raw = orig.q_proj(hidden_states)
        gate: Tensor | None = None
        if int(q_raw.size(-1)) == 2 * num_heads * head_dim:
            q_raw, gate = q_raw.view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)
            gate = gate.reshape(bsz, q_len, num_heads * head_dim)
            q = q_raw
        else:
            q = q_raw.view(bsz, q_len, num_heads, head_dim)
        k = orig.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
        v = orig.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)

        if hasattr(orig, "q_norm") and orig.q_norm is not None:
            q = orig.q_norm(q)
        if hasattr(orig, "k_norm") and orig.k_norm is not None:
            k = orig.k_norm(k)

        q_bhtd = q.transpose(1, 2)
        k_bhtd = k.transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q_bhtd, k_bhtd = self._apply_rotary_pos_emb(q_bhtd, k_bhtd, cos, sin)

        q_in = q_bhtd.transpose(1, 2).contiguous()
        k_in = k_bhtd.transpose(1, 2).contiguous()
        v_in = v.contiguous()

        hf_cache = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
        use_cache = bool(kwargs.get("use_cache", hf_cache is not None))
        expected_scale = 1.0 / math.sqrt(float(head_dim))
        orig_scale = float(getattr(orig, "scaling", expected_scale))
        if abs(orig_scale - expected_scale) > 1e-5:
            raise ValueError(
                f"Layer {self.layer_idx}: unsupported custom attention scaling {orig_scale} != 1/sqrt({head_dim})"
            )

        if self.cfg.routing_mode == "dense_exact" and hidden_states.is_cuda:
            # Honest CUDA fused SDPA / FA2 dense baseline with strict capacity check (`B19`), finiteness + empty-row
            # checks (`B05`, `R2-06`), immutable-prefix mask enforcement (`R4-04`), per-HF-cache ownership (`R4-05`),
            # compact 2D mask support (`R3-05`, `R3-08`), and ZERO quadratic math fallback (`R2-05`)!
            import warnings as _warnings

            from torch.nn.attention import SDPBackend, sdpa_kernel

            is_prefill_step = True
            prefix_changed_b: Tensor | None = None
            active_cache: AdaptiveDyadicDecodeCacheV80 | None = None
            if use_cache:
                start_fresh, existing_cache = self._resolve_hf_cache_state(q_len, bsz, hf_cache)
                is_prefill_step = start_fresh
                if start_fresh:
                    if q_len > self.max_seqlen:
                        raise ValueError(f"Dense CUDA prefill length {q_len} exceeds max_seqlen={self.max_seqlen}")
                    kv_pre = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)
                    alloc_cap = min(self.max_seqlen, q_len + 2048)
                    active_cache = AdaptiveDyadicDecodeCacheV80(
                        bsz,
                        alloc_cap,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        head_dim,
                        self.cfg,
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )
                    active_cache.k_cache[:, :, :q_len, :] = k_bhtd
                    active_cache.v_cache[:, :, :q_len, :] = v_in.transpose(1, 2)
                    if kv_pre is not None:
                        active_cache.key_valid_cache[:, :q_len] = kv_pre
                        active_cache.has_key_mask = True
                    active_cache.cur_len = q_len
                    self._bind_private_cache(hf_cache, active_cache)
                else:
                    assert existing_cache is not None
                    active_cache = existing_cache
                    self._cache = active_cache
                    if active_cache.cur_len >= active_cache.max_seqlen:
                        raise ValueError(
                            f"Dense CUDA decode cache full at cur_len={active_cache.cur_len} == "
                            f"max_seqlen={active_cache.max_seqlen}"
                        )
                    t_idx = active_cache.cur_len
                    kv_all = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, t_idx + 1)
                    if kv_all is not None:
                        # Immutable-prefix mask contract (`R4-04`): NEVER overwrite historical prefix `[:t_idx]`;
                        # track prefix mismatch purely on-device (0 CUDA host syncs!) and invalidate certs!
                        if t_idx > 0:
                            stored_pfx = (
                                active_cache.key_valid_cache[:, :t_idx]
                                if active_cache.has_key_mask
                                else torch.ones((bsz, t_idx), device=hidden_states.device, dtype=torch.bool)
                            )
                            prefix_changed_b = (kv_all[:, :t_idx] != stored_pfx).any(dim=-1)
                        active_cache.key_valid_cache[:, t_idx] = kv_all[:, t_idx]
                        active_cache.has_key_mask = True
                    else:
                        active_cache.key_valid_cache[:, t_idx] = True
                    active_cache.k_cache[:, :, t_idx : t_idx + 1, :] = k_bhtd
                    active_cache.v_cache[:, :, t_idx : t_idx + 1, :] = v_in.transpose(1, 2)
                    active_cache.cur_len = t_idx + 1
                kv_len_cur = active_cache.cur_len
                k_sdpa = active_cache.k_cache[:, :, :kv_len_cur, :]
                v_sdpa = active_cache.v_cache[:, :, :kv_len_cur, :]
                kv_mask_eff = active_cache.key_valid_cache[:, :kv_len_cur] if active_cache.has_key_mask else None
                self._sync_hf_cache_length(hf_cache, q_len, bsz, hidden_states.device, hidden_states.dtype)
            else:
                kv_len_cur = q_len
                k_sdpa = k_bhtd
                v_sdpa = v_in.transpose(1, 2)
                kv_mask_eff = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)

            use_gqa = num_heads != num_kv_heads
            has_2d_mask = kv_mask_eff is not None
            is_c = q_len > 1

            fused_ok = False
            sdpa_out: Tensor | None = None
            if not has_2d_mask:
                try:
                    with _warnings.catch_warnings():
                        _warnings.simplefilter("ignore")
                        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                            try:
                                sdpa_out = F.scaled_dot_product_attention(
                                    q_bhtd, k_sdpa, v_sdpa, attn_mask=None, is_causal=is_c, enable_gqa=use_gqa
                                )
                                self.backend_actual = "sdpa_fused_native_gqa"
                                fused_ok = True
                            except TypeError:
                                rep = num_heads // num_kv_heads
                                sdpa_out = F.scaled_dot_product_attention(
                                    q_bhtd,
                                    k_sdpa.repeat_interleave(rep, dim=1),
                                    v_sdpa.repeat_interleave(rep, dim=1),
                                    attn_mask=None,
                                    is_causal=is_c,
                                )
                                self.backend_actual = "sdpa_fused_repeat_kv"
                                fused_ok = True
                except RuntimeError:
                    fused_ok = False

            if fused_ok and sdpa_out is not None:
                attn_out = sdpa_out.transpose(1, 2).contiguous()
                row_ok = (
                    torch.isfinite(q_bhtd).all(dim=-1)
                    & torch.isfinite(sdpa_out).all(dim=-1)
                    & torch.isfinite(k_sdpa)
                    .all(dim=-1)
                    .all(dim=-1, keepdim=True)
                    .repeat_interleave(num_heads // num_kv_heads, dim=1)
                    & torch.isfinite(v_sdpa)
                    .all(dim=-1)
                    .all(dim=-1, keepdim=True)
                    .repeat_interleave(num_heads // num_kv_heads, dim=1)
                )
                zeros_f = torch.zeros((bsz, num_heads, q_len), device=hidden_states.device, dtype=torch.float32)
                zeros_i = torch.zeros((bsz, num_heads, q_len), device=hidden_states.device, dtype=torch.int64)
                hist = torch.zeros((self.cfg.extra_page_budget + 1,), device=hidden_states.device, dtype=torch.int64)
                hist[0] = bsz * num_heads * q_len
                cert = row_ok if self.cfg.compute_certificates else torch.zeros_like(row_ok)
                unres = ~cert
                st = AdaptiveAttentionStatsV80(
                    argmax_certified=cert,
                    row_unresolved=unres,
                    best_exact_raw=torch.full_like(zeros_f, float("nan")),
                    max_closed_u=torch.full_like(
                        zeros_f, float("-inf") if self.cfg.compute_certificates else float("inf")
                    ),
                    eta_ub=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
                    max_closed_spread=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
                    tv_bound=torch.where(unres, torch.ones_like(zeros_f), zeros_f),
                    kl_bound=torch.where(unres, torch.full_like(zeros_f, float("inf")), zeros_f),
                    opened_pages=zeros_i,
                    opened_histogram=hist,
                    histogram_overflow=torch.zeros((), device=hidden_states.device, dtype=torch.int64),
                    total_splits=torch.zeros((), device=hidden_states.device, dtype=torch.int64),
                    total_envelope_evals=torch.zeros((), device=hidden_states.device, dtype=torch.int64),
                )
            else:
                # Non-quadratic chunked tiled fallback (NEVER falls back to O(T^2) math SDPA at 128K `R2-05`!)
                self.backend_actual = "sdpa_tiled_fallback"
                tiled_q_chk = min(512, max(64, q_len // 4)) if q_len >= 256 else min(64, max(1, q_len))
                tiled_cfg = _dc_replace(self.cfg, query_chunk_size=tiled_q_chk)
                if q_len == 1 and use_cache and not is_prefill_step and active_cache is not None:
                    # Pure-device tiled single-token decode (O(T) memory, O(T) work, respects 2D mask & empty rows!)
                    dev_c = hidden_states.device
                    work_dt_c = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
                    g_rep_c = num_heads // num_kv_heads
                    inv_d_c = 1.0 / math.sqrt(float(head_dim))
                    c_dot_c, _, tiny_c = _rounding_consts(work_dt_c, head_dim)
                    q_s = q_bhtd.to(dtype=work_dt_c).view(bsz, num_kv_heads, g_rep_c, 1, head_dim)
                    m_c = torch.full((bsz, num_kv_heads, g_rep_c, 1, 1), float("-inf"), device=dev_c, dtype=work_dt_c)
                    z_c = torch.zeros((bsz, num_kv_heads, g_rep_c, 1, 1), device=dev_c, dtype=work_dt_c)
                    o_c = torch.zeros((bsz, num_kv_heads, g_rep_c, 1, head_dim), device=dev_c, dtype=work_dt_c)
                    br_c = torch.full((bsz, num_kv_heads, g_rep_c, 1), float("-inf"), device=dev_c, dtype=work_dt_c)
                    r_bad = ~torch.isfinite(q_s).all(dim=-1)
                    k_step = 4096
                    for k0 in range(0, kv_len_cur, k_step):
                        k1 = min(kv_len_cur, k0 + k_step)
                        kc_blk = (
                            k_sdpa[:, :, k0:k1, :]
                            .to(dtype=work_dt_c)
                            .unsqueeze(2)
                            .unsqueeze(3)
                            .expand(-1, -1, g_rep_c, 1, -1, -1)
                        )
                        vc_blk = (
                            v_sdpa[:, :, k0:k1, :]
                            .to(dtype=work_dt_c)
                            .unsqueeze(2)
                            .unsqueeze(3)
                            .expand(-1, -1, g_rep_c, 1, -1, -1)
                        )
                        if kv_mask_eff is not None:
                            v_blk = (
                                kv_mask_eff[:, k0:k1]
                                .view(bsz, 1, 1, 1, k1 - k0)
                                .expand(bsz, num_kv_heads, g_rep_c, 1, k1 - k0)
                            )
                        else:
                            v_blk = torch.ones((bsz, num_kv_heads, g_rep_c, 1, k1 - k0), device=dev_c, dtype=torch.bool)
                        raw_b, raw_lb_b, kb = _exact_dot_and_lb(q_s, kc_blk, v_blk, c_dot_c, tiny_c)
                        vb = (v_blk & (~torch.isfinite(vc_blk).all(dim=-1))).any(dim=-1)
                        r_bad = r_bad | kb | vb
                        br_c = torch.maximum(br_c, raw_lb_b.amax(dim=-1))
                        m_c, z_c, o_c = _online_softmax_merge(m_c, z_c, o_c, raw_b * inv_d_c, vc_blk, v_blk)
                    ow = o_c / z_c.clamp_min(1e-38)
                    oc = ow.to(dtype=hidden_states.dtype)
                    r_bad = (
                        r_bad
                        | (~torch.isfinite(z_c.squeeze(-1)))
                        | (z_c.squeeze(-1) <= 0.0)
                        | (~torch.isfinite(ow).all(dim=-1))
                        | (~torch.isfinite(oc).all(dim=-1))
                    )
                    attn_out = oc.reshape(bsz, num_heads, 1, head_dim).transpose(1, 2).contiguous()
                    r_bad_h = r_bad.reshape(bsz, num_heads, 1)
                    br_h = torch.where(
                        r_bad_h,
                        torch.full_like(br_c.reshape(bsz, num_heads, 1), float("nan")),
                        br_c.reshape(bsz, num_heads, 1),
                    )
                    zf = torch.zeros((bsz, num_heads, 1), device=dev_c, dtype=work_dt_c)
                    zi = torch.zeros((bsz, num_heads, 1), device=dev_c, dtype=torch.int64)
                    hist = torch.zeros((self.cfg.extra_page_budget + 1,), device=dev_c, dtype=torch.int64)
                    hist[0] = bsz * num_heads
                    cert = (
                        (~r_bad_h) & torch.isfinite(br_h)
                        if self.cfg.compute_certificates
                        else torch.zeros_like(r_bad_h)
                    )
                    unres = ~cert
                    st = AdaptiveAttentionStatsV80(
                        argmax_certified=cert,
                        row_unresolved=unres,
                        best_exact_raw=br_h,
                        max_closed_u=torch.full_like(
                            br_h, float("-inf") if self.cfg.compute_certificates else float("inf")
                        ),
                        eta_ub=torch.where(unres, torch.ones_like(zf), zf),
                        max_closed_spread=torch.where(unres, torch.full_like(zf, float("inf")), zf),
                        tv_bound=torch.where(unres, torch.ones_like(zf), zf),
                        kl_bound=torch.where(unres, torch.full_like(zf, float("inf")), zf),
                        opened_pages=zi,
                        opened_histogram=hist,
                        histogram_overflow=torch.zeros((), device=dev_c, dtype=torch.int64),
                        total_splits=torch.zeros((), device=dev_c, dtype=torch.int64),
                        total_envelope_evals=torch.zeros((), device=dev_c, dtype=torch.int64),
                    )
                else:
                    seg_s_c = torch.zeros((bsz, q_len), device=hidden_states.device, dtype=torch.int64)
                    attn_out, st = _dense_causal_attention_tiled_v80(
                        q_in, k_in, v_in, seg_s_c, tiled_cfg, key_valid_mask=kv_mask_eff
                    )
            if prefix_changed_b is not None:
                st = _invalidate_stats_for_prefix_mismatch(st, prefix_changed_b)
            if is_prefill_step or not use_cache:
                self.prefill_stats.append(st)
            else:
                self.decode_stats.append(st)
        elif use_cache:
            start_fresh, existing_cache = self._resolve_hf_cache_state(q_len, bsz, hf_cache)
            if start_fresh:
                if q_len > self.max_seqlen:
                    raise ValueError(f"Prefill length {q_len} exceeds max_seqlen {self.max_seqlen}")
                kv_mask = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)
                alloc_cap = min(self.max_seqlen, q_len + 2048)
                new_cache = AdaptiveDyadicDecodeCacheV80(
                    bsz,
                    alloc_cap,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    head_dim,
                    self.cfg,
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                attn_out, st = new_cache.prefill_init(q_in, k_in, v_in, key_valid_mask=kv_mask)
                self._bind_private_cache(hf_cache, new_cache)
                self.prefill_stats.append(st)
            else:
                assert existing_cache is not None
                self._cache = existing_cache
                t_idx = existing_cache.cur_len
                kv_all = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, t_idx + 1)
                prefix_changed_b = None
                if kv_all is not None and t_idx > 0:
                    stored_pfx = (
                        existing_cache.key_valid_cache[:, :t_idx]
                        if existing_cache.has_key_mask
                        else torch.ones((bsz, t_idx), device=hidden_states.device, dtype=torch.bool)
                    )
                    prefix_changed_b = (kv_all[:, :t_idx] != stored_pfx).any(dim=-1)
                    if not hidden_states.is_cuda and bool(prefix_changed_b.any().item()):
                        raise ValueError(
                            f"Historical key_valid_mask prefix mutated during cached decode at step {t_idx} "
                            "(immutable-prefix mask contract `R4-04`)."
                        )
                kv_new = kv_all[:, -1] if kv_all is not None else None
                attn_out, st = existing_cache.decode_step(q_in, k_in, v_in, key_valid=kv_new)
                if prefix_changed_b is not None:
                    st = _invalidate_stats_for_prefix_mismatch(st, prefix_changed_b)
                self.decode_stats.append(st)
            self._sync_hf_cache_length(hf_cache, q_len, bsz, hidden_states.device, hidden_states.dtype)
        else:
            kv_mask = _extract_key_valid_mask_from_attn_mask(attention_mask, bsz, q_len)
            attn_out, st = adaptive_dyadic_attention_v80(q_in, k_in, v_in, self.cfg, key_valid_mask=kv_mask)
            self.prefill_stats.append(st)

        self.last_stats = st
        out_flat = attn_out.reshape(bsz, q_len, num_heads * head_dim)
        if gate is not None:
            out_flat = out_flat * torch.sigmoid(gate)
        proj = orig.o_proj(out_flat)
        return proj, None
