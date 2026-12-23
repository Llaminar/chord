# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lossless GPU-native Resident N-Gram Conditional Memory for Step 1 Qwen2.5-7B Chord MoE."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.transpile_recipe.mtp_fisher_trainer import pure_cholesky_solve_f64

__all__ = [
    "NGRAM_HASH_PRIMES_A_V80",
    "NGRAM_HASH_PRIMES_B_V80",
    "NGRAM_HASH_PRIMES_C_V80",
    "NGramResidualAttachmentV80",
    "ResidentNGramConfigV80",
    "ResidentNGramMemoryV80",
    "compute_ngram_bucket_indices_from_triples_v80",
    "compute_ngram_bucket_indices_v80",
    "extract_output_cache_v80",
    "fit_lossless_ngram_residual_v80",
    "kv_cache_seq_len_v80",
]

# Deterministic signed-int64-safe odd prime multipliers (<= 2^30 so 3-token linear hash never overflows int64)
NGRAM_HASH_PRIMES_A_V80: tuple[int, ...] = (
    1_000_003, 1_000_033, 1_000_037, 1_000_039, 1_000_081, 1_000_099, 1_000_117, 1_000_121,
)
NGRAM_HASH_PRIMES_B_V80: tuple[int, ...] = (
    15_485_863, 15_485_867, 15_485_917, 15_485_927, 15_485_933, 15_485_941, 15_485_959, 15_485_989,
)
NGRAM_HASH_PRIMES_C_V80: tuple[int, ...] = (
    32_452_843, 32_452_867, 32_452_897, 32_452_909, 32_452_921, 32_452_933, 32_452_951, 32_452_963,
)
_MOD_MASK_I64: int = (1 << 61) - 1


@dataclass(frozen=True)
class ResidentNGramConfigV80:
    """Configuration for GPU-resident multi-head deterministic N-gram conditional memory."""

    d_model: int
    num_heads: int = 4
    num_buckets: int = 262_144
    embed_dim: int = 128
    max_alpha: float = 0.25
    seed: int = 20260861

    def validate(self) -> None:
        if self.d_model < 1 or self.num_heads < 1 or self.num_buckets < 1 or self.embed_dim < 1:
            raise ValueError(
                f"Invalid N-gram dims: d_model={self.d_model}, num_heads={self.num_heads}, "
                f"num_buckets={self.num_buckets}, embed_dim={self.embed_dim}"
            )
        if self.num_heads > len(NGRAM_HASH_PRIMES_A_V80):
            raise ValueError(f"num_heads ({self.num_heads}) exceeds prime table ({len(NGRAM_HASH_PRIMES_A_V80)})")
        if not (0.0 <= float(self.max_alpha) <= 1.0):
            raise ValueError(f"max_alpha must lie in [0, 1], got {self.max_alpha}")


@torch.no_grad()
def compute_ngram_bucket_indices_from_triples_v80(
    tok_cur: Tensor,
    tok_lag1: Tensor,
    tok_lag2: Tensor,
    *,
    num_heads: int,
    num_buckets: int,
) -> Tensor:
    """Pure-device zero-sync hash of explicit causal triples ``(tok_lag2, tok_lag1, tok_cur)`` -> ``int64[B, T, H]``."""
    dev = tok_cur.device
    t0 = (tok_cur.to(device=dev, dtype=torch.int64) & _MOD_MASK_I64).unsqueeze(-1)
    t1 = (tok_lag1.to(device=dev, dtype=torch.int64) & _MOD_MASK_I64).unsqueeze(-1)
    t2 = (tok_lag2.to(device=dev, dtype=torch.int64) & _MOD_MASK_I64).unsqueeze(-1)
    pa = torch.cat(
        [torch.full((1,), p, device=dev, dtype=torch.int64) for p in NGRAM_HASH_PRIMES_A_V80[:num_heads]], dim=0
    ).view(1, 1, num_heads)
    pb = torch.cat(
        [torch.full((1,), p, device=dev, dtype=torch.int64) for p in NGRAM_HASH_PRIMES_B_V80[:num_heads]], dim=0
    ).view(1, 1, num_heads)
    pc = torch.cat(
        [torch.full((1,), p, device=dev, dtype=torch.int64) for p in NGRAM_HASH_PRIMES_C_V80[:num_heads]], dim=0
    ).view(1, 1, num_heads)
    h_mix = ((t0 * pa) & _MOD_MASK_I64) + ((t1 * pb) & _MOD_MASK_I64) + ((t2 * pc) & _MOD_MASK_I64)
    h_mix = (h_mix ^ (h_mix >> 17)) & _MOD_MASK_I64
    return torch.remainder(h_mix, int(num_buckets))


@torch.no_grad()
def compute_ngram_bucket_indices_v80(
    input_ids: Tensor,
    *,
    num_heads: int,
    num_buckets: int,
    prev_tokens: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Pure-device, zero-sync, mask-aware causal trigram+bigram multi-head hash -> ``int64[B, T, H_ng]``.

    When ``valid_mask`` (``bool[B, T]``) is supplied, padded tokens NEVER enter the rolling lag-1/lag-2
    history so left-padded and right-padded sequences match unpadded hashes bit-for-bit!
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D [B, T], got shape {tuple(input_ids.shape)}")
    dev = input_ids.device
    b_sz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    tok = input_ids.to(device=dev, dtype=torch.int64) & _MOD_MASK_I64
    if prev_tokens is not None:
        if tuple(prev_tokens.shape) != (b_sz, 2):
            raise ValueError(f"prev_tokens must have shape ({b_sz}, 2), got {tuple(prev_tokens.shape)}")
        pad = prev_tokens.to(device=dev, dtype=torch.int64) & _MOD_MASK_I64
    else:
        pad = torch.zeros((b_sz, 2), device=dev, dtype=torch.int64)

    if valid_mask is None:
        ext = torch.cat((pad, tok), dim=1)
        return compute_ngram_bucket_indices_from_triples_v80(
            ext[:, 2 : 2 + t_len],
            ext[:, 1 : 1 + t_len],
            ext[:, 0:t_len],
            num_heads=num_heads,
            num_buckets=num_buckets,
        )

    vm = valid_mask.to(device=dev, dtype=torch.bool)
    if tuple(vm.shape) != (b_sz, t_len):
        raise ValueError(f"valid_mask must have shape ({b_sz}, {t_len}), got {tuple(vm.shape)}")
    # Vectorized masked compaction: pad positions write 0 into scratch slot 0; valid tokens pack contiguously at 2..
    ranks = vm.to(torch.int64).cumsum(dim=1)  # [B, T], 1..n_valid
    packed = torch.zeros((b_sz, t_len + 3), device=dev, dtype=torch.int64)
    packed[:, 1:3] = pad
    dst_idx = torch.where(vm, ranks + 2, torch.zeros_like(ranks))
    dst_val = torch.where(vm, tok, torch.zeros_like(tok))
    packed.scatter_(1, dst_idx, dst_val)
    idx0 = torch.where(vm, ranks + 2, torch.zeros_like(ranks))
    idx1 = torch.where(vm, ranks + 1, torch.zeros_like(ranks))
    idx2 = torch.where(vm, ranks, torch.zeros_like(ranks))
    return compute_ngram_bucket_indices_from_triples_v80(
        packed.gather(1, idx0),
        packed.gather(1, idx1),
        packed.gather(1, idx2),
        num_heads=num_heads,
        num_buckets=num_buckets,
    )


class ResidentNGramMemoryV80(nn.Module):
    """GPU-resident lossless N-gram conditional memory with exact zero-init residual gate.

    Initializes Rademacher tables directly on ``device`` (zero host staging copy for 134M-element 7B tables!)
    and holds ``proj_out == 0`` & ``gate_alpha == 0`` until a validated closed-form ridge fit improves held-out MSE.
    """

    def __init__(
        self,
        config: ResidentNGramConfigV80,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        dev = torch.device(device)
        h_ng, n_b, d_e, d_m = config.num_heads, config.num_buckets, config.embed_dim, config.d_model
        self.num_heads = h_ng
        self.num_buckets = n_b
        self.embed_dim = d_e
        self.d_model = d_m
        self.feat_dim = h_ng * d_e

        scale = 1.0 / (float(self.feat_dim) ** 0.5)
        with torch.no_grad():
            if _is_fake_mode_active():
                tab = torch.full((h_ng, n_b, d_e), scale, device=dev, dtype=dtype)
            else:
                # Direct on-device deterministic Rademacher table initialization (zero 134M CPU staging!)
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(config.seed))
                raw = torch.randint(0, 2, (h_ng, n_b, d_e), generator=gen, device=dev, dtype=torch.int8)
                tab = (raw.to(dtype) * 2.0 - 1.0).mul_(scale)
        self.tables = nn.Parameter(tab, requires_grad=False)
        self.proj_out = nn.Parameter(torch.zeros((d_m, self.feat_dim), device=dev, dtype=dtype), requires_grad=False)
        self.gate_alpha = nn.Parameter(torch.zeros((), device=dev, dtype=dtype), requires_grad=False)
        self._last_fit_rel_gain: float = 0.0

    def parameter_count(self) -> int:
        return int(self.tables.numel() + self.proj_out.numel() + self.gate_alpha.numel())

    def resident_bytes(self) -> int:
        return int(
            self.tables.numel() * self.tables.element_size()
            + self.proj_out.numel() * self.proj_out.element_size()
            + self.gate_alpha.numel() * self.gate_alpha.element_size()
        )

    def lookup_features_from_indices(
        self,
        bucket_idx: Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Gather multi-head features from precomputed ``bucket_idx [B, T, H_ng]``."""
        dev = self.tables.device
        out_dt = self.tables.dtype if dtype is None else dtype
        idx = bucket_idx.to(device=dev, dtype=torch.int64)
        b_sz, t_len = int(idx.size(0)), int(idx.size(1))
        head_offsets = (
            torch.arange(self.num_heads, device=dev, dtype=torch.int64) * int(self.num_buckets)
        ).view(1, 1, self.num_heads)
        flat_idx = (idx + head_offsets).reshape(-1)
        flat_tab = self.tables.reshape(self.num_heads * self.num_buckets, self.embed_dim)
        return flat_tab.index_select(0, flat_idx).reshape(b_sz, t_len, self.feat_dim).to(dtype=out_dt)

    def lookup_features(
        self,
        input_ids: Tensor,
        *,
        prev_tokens: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Pure-device zero-sync multi-head N-gram lookup -> ``[B, T, H_ng * embed_dim]``."""
        dev = self.tables.device
        idx = compute_ngram_bucket_indices_v80(
            input_ids.to(device=dev),
            num_heads=self.num_heads,
            num_buckets=self.num_buckets,
            prev_tokens=prev_tokens.to(device=dev) if prev_tokens is not None else None,
            valid_mask=valid_mask.to(device=dev) if valid_mask is not None else None,
        )
        return self.lookup_features_from_indices(idx, dtype=dtype)

    def forward_from_indices(
        self,
        bucket_idx: Tensor,
        *,
        valid_mask: Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Compute gated residual delta from explicit causal ``bucket_idx`` (zeroed on pad positions)."""
        dt = self.proj_out.dtype if out_dtype is None else out_dtype
        acc_dt = torch.float32 if dt in (torch.bfloat16, torch.float16) else dt
        feats = self.lookup_features_from_indices(bucket_idx, dtype=acc_dt)
        delta = (feats @ self.proj_out.to(dtype=acc_dt).transpose(0, 1)) * self.gate_alpha.to(dtype=acc_dt)
        if valid_mask is not None:
            vm = valid_mask.to(device=delta.device, dtype=torch.bool).unsqueeze(-1)
            delta = torch.where(vm, delta, torch.zeros_like(delta))
        return delta.to(dtype=dt)

    def forward(
        self,
        input_ids: Tensor,
        *,
        prev_tokens: Tensor | None = None,
        valid_mask: Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Compute gated conditional N-gram residual delta ``alpha * (W_out @ phi_ngram(ids))``."""
        dev = self.tables.device
        idx = compute_ngram_bucket_indices_v80(
            input_ids.to(device=dev),
            num_heads=self.num_heads,
            num_buckets=self.num_buckets,
            prev_tokens=prev_tokens.to(device=dev) if prev_tokens is not None else None,
            valid_mask=valid_mask.to(device=dev) if valid_mask is not None else None,
        )
        return self.forward_from_indices(idx, valid_mask=valid_mask, out_dtype=out_dtype)


@torch.no_grad()
def fit_lossless_ngram_residual_v80(
    ngram_mod: ResidentNGramMemoryV80,
    input_ids: Tensor,
    residual_target: Tensor,
    *,
    attention_mask: Tensor | None = None,
    ridge_lambda: float = 1.0e-2,
    val_fraction: float = 0.25,
) -> dict[str, Any]:
    """Zero-backprop closed-form ridge fit for N-gram residual memory with strict lossless & mask gate."""
    if input_ids.ndim != 2 or residual_target.ndim != 3:
        raise ValueError(
            f"Expected input_ids [B, T] and residual_target [B, T, d], got "
            f"{tuple(input_ids.shape)} & {tuple(residual_target.shape)}"
        )
    b_sz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    if int(residual_target.size(0)) != b_sz or int(residual_target.size(1)) != t_len:
        raise ValueError("Batch/seq mismatch between input_ids and residual_target")
    if int(residual_target.size(2)) != ngram_mod.d_model:
        raise ValueError(f"residual_target d={int(residual_target.size(2))} != d_model={ngram_mod.d_model}")
    lam = float(ridge_lambda)
    if lam <= 0.0:
        raise ValueError(f"ridge_lambda must be > 0, got {lam}")

    dev = ngram_mod.tables.device
    dt = ngram_mod.proj_out.dtype
    vm = attention_mask.to(device=dev, dtype=torch.bool) if attention_mask is not None else None
    feats_3d = ngram_mod.lookup_features(input_ids.to(device=dev), valid_mask=vm, dtype=torch.float64)
    y_3d = residual_target.to(device=dev, dtype=torch.float64)
    feats = feats_3d.reshape(-1, ngram_mod.feat_dim)
    y_all = y_3d.reshape(-1, ngram_mod.d_model)
    m_tot = int(feats.size(0))
    if vm is not None:
        w_all = vm.reshape(-1, 1).to(torch.float64)
        # Keep valid tokens ordered before pad tokens using static-shape stable argsort (0 aten.nonzero.default!)
        perm = torch.argsort(vm.reshape(-1).to(torch.int64), descending=True, stable=True)
        feats = feats.index_select(0, perm)
        y_all = y_all.index_select(0, perm)
        w_all = w_all.index_select(0, perm)
    else:
        w_all = torch.ones((m_tot, 1), device=dev, dtype=torch.float64)

    n_valid = m_tot if (vm is None or _is_fake_mode_active()) else int(w_all.sum().item())
    if n_valid < 4:
        ngram_mod.proj_out.zero_()
        ngram_mod.gate_alpha.zero_()
        ngram_mod._last_fit_rel_gain = 0.0
        return {
            "fitted": False,
            "lossless_gate_accepted": False,
            "alpha_used": 0.0,
            "val_mse_before": 0.0,
            "val_mse_after": 0.0,
            "val_rel_reduction": 0.0,
        }

    # Static-shape train/val split strictly inside the compacted valid prefix (zero pad contamination & 0 nonzero!)
    n_val = max(1, min(n_valid // 2, int(round(float(val_fraction) * n_valid))))
    n_tr = n_valid - n_val
    f_tr, y_tr, w_tr = feats[:n_tr], y_all[:n_tr], w_all[:n_tr]
    f_va, y_va, w_va = feats[n_tr:n_valid], y_all[n_tr:n_valid], w_all[n_tr:n_valid]

    f_dim = ngram_mod.feat_dim
    tr_den = w_tr.sum().clamp_min(1.0)
    va_den = w_va.sum().clamp_min(1.0)
    f_tr_w = f_tr * w_tr
    y_tr_w = y_tr * w_tr
    gram = (f_tr_w.transpose(0, 1) @ f_tr_w) / tr_den + lam * torch.eye(f_dim, device=dev, dtype=torch.float64)
    rhs = (f_tr_w.transpose(0, 1) @ y_tr_w) / tr_den
    w_t, ok_chol = pure_cholesky_solve_f64(0.5 * (gram + gram.transpose(0, 1)), rhs)
    w_cand = w_t.transpose(0, 1).contiguous()

    pred_va = (f_va @ w_cand.transpose(0, 1)) * w_va
    y_va_w = y_va * w_va
    y_va_sq = y_va_w.square().sum()
    pred_sq = pred_va.square().sum()
    cross = (y_va_w * pred_va).sum()
    alpha_opt = (cross / pred_sq.clamp_min(1.0e-30)).clamp(0.0, float(ngram_mod.config.max_alpha))
    mse_before = y_va_sq / (va_den * float(ngram_mod.d_model))
    mse_after = (y_va_w - alpha_opt * pred_va).square().sum() / (va_den * float(ngram_mod.d_model))

    if _is_fake_mode_active():
        ngram_mod.proj_out.copy_(w_cand.to(dtype=dt))
        ngram_mod.gate_alpha.copy_(alpha_opt.to(dtype=dt))
        return {
            "fitted": True,
            "lossless_gate_accepted": True,
            "alpha_used": 0.0,
            "val_mse_before": 0.0,
            "val_mse_after": 0.0,
            "val_rel_reduction": 0.0,
        }

    ok_all = ok_chol & torch.isfinite(w_cand).all()
    vals = torch.stack((alpha_opt, mse_before, mse_after, ok_all.to(torch.float64))).to("cpu").tolist()
    a_v, b_v, af_v, fin_v = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
    accepted = bool((fin_v > 0.5) and (a_v > 0.0) and (b_v > 0.0) and (af_v < b_v))
    if accepted:
        ngram_mod.proj_out.copy_(w_cand.to(dtype=dt))
        ngram_mod.gate_alpha.fill_(a_v)
        rel_red = (b_v - af_v) / max(b_v, 1.0e-30)
    else:
        ngram_mod.proj_out.zero_()
        ngram_mod.gate_alpha.zero_()
        a_v = 0.0
        af_v = b_v
        rel_red = 0.0
    ngram_mod._last_fit_rel_gain = float(rel_red)
    return {
        "fitted": True,
        "lossless_gate_accepted": accepted,
        "alpha_used": float(a_v),
        "val_mse_before": float(b_v),
        "val_mse_after": float(af_v),
        "val_rel_reduction": float(rel_red),
    }


def _attach_ngram_state_v80(pkv: Any, state: tuple[Tensor, Tensor, int]) -> None:
    """Store N-gram cache state and wrap HF ``DynamicCache`` batch ops once without cycles (R3-P1-2)."""
    if pkv is None or not hasattr(pkv, "__dict__"):
        return
    pkv._chord_ngram_state = state
    if getattr(pkv, "_chord_ngram_wrapped", False):
        return
    pkv._chord_ngram_wrapped = True
    try:
        pkv_ref = weakref.ref(pkv)
    except TypeError:
        return
    cls = type(pkv)
    for name in ("reorder_cache", "batch_select_indices"):
        cls_fn = getattr(cls, name, None)
        if callable(cls_fn):

            def _make_idx_wrap(fn: Any, ref: Any) -> Any:
                def _wrapped(idx: Tensor, *a: Any, **kw: Any) -> Any:
                    obj = ref()
                    res = fn(obj, idx, *a, **kw)
                    st = getattr(obj, "_chord_ngram_state", None)
                    if st is not None:
                        p, rl, sq = st
                        i_dev = idx.to(device=p.device, dtype=torch.int64)
                        obj._chord_ngram_state = (p.index_select(0, i_dev), rl.index_select(0, i_dev), sq)
                    return res

                return _wrapped

            setattr(pkv, name, _make_idx_wrap(cls_fn, pkv_ref))
    cls_rep = getattr(cls, "batch_repeat_interleave", None)
    if callable(cls_rep):

        def _wrapped_rep(repeats: int, *a: Any, **kw: Any) -> Any:
            obj = pkv_ref()
            res = cls_rep(obj, repeats, *a, **kw)
            st = getattr(obj, "_chord_ngram_state", None)
            if st is not None:
                p, rl, sq = st
                obj._chord_ngram_state = (p.repeat_interleave(repeats, dim=0), rl.repeat_interleave(repeats, dim=0), sq)
            return res

        pkv.batch_repeat_interleave = _wrapped_rep


def kv_cache_seq_len_v80(pkv: Any) -> int:
    if hasattr(pkv, "get_seq_length"):
        return int(pkv.get_seq_length())
    if isinstance(pkv, (tuple, list)) and len(pkv) > 0 and isinstance(pkv[0], (tuple, list)) and len(pkv[0]) > 0:
        return int(pkv[0][0].shape[2])
    return 0


def extract_output_cache_v80(output: Any) -> Any:
    if hasattr(output, "past_key_values") and output.past_key_values is not None:
        return output.past_key_values
    if hasattr(output, "cache") and output.cache is not None:
        return output.cache
    return None


class NGramResidualAttachmentV80:
    """Cache-bound, mask-aware, rollback-safe N-gram residual hook on ``text_backbone`` & ``final_norm``."""

    def __init__(self, text_backbone: nn.Module, final_norm: nn.Module, ngram_mod: ResidentNGramMemoryV80) -> None:
        self.text_backbone = text_backbone
        self.final_norm = final_norm
        self.ngram_mod = ngram_mod
        self._pending: tuple[Tensor, Tensor | None] | None = None
        self._pending_cache_state: tuple[Tensor, Tensor, int] | None = None
        self._h_bb_pre: Any | None = None
        self._h_bb_post: Any | None = None
        self._h_norm: Any | None = None
        self._installed = False
        self._install()

    def _compute_step_buckets(
        self,
        ids: Tensor,
        attn_mask: Any,
        pkv: Any,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor, int]]:
        dev = ids.device
        b_sz, t_len = int(ids.size(0)), int(ids.size(1))
        cur_vm: Tensor | None = None
        if isinstance(attn_mask, Tensor) and attn_mask.ndim == 2:
            cur_vm = attn_mask[:, -t_len:].to(device=dev, dtype=torch.bool)

        tok = ids.to(device=dev, dtype=torch.int64)
        vm = cur_vm if cur_vm is not None else torch.ones((b_sz, t_len), device=dev, dtype=torch.bool)
        max_past = 0 if pkv is None else kv_cache_seq_len_v80(pkv)
        is_bridge = (
            pkv is not None
            and hasattr(pkv, "layers")
            and len(pkv.layers) > 0
            and hasattr(pkv.layers[0], "row_lens_t")
        )
        saved = None if pkv is None else getattr(pkv, "_chord_ngram_state", None)

        if is_bridge:
            row_lens = pkv.layers[0].row_lens_t.to(device=dev, dtype=torch.int64)
        elif max_past == 0:
            row_lens = torch.zeros((b_sz,), device=dev, dtype=torch.int64)
        elif isinstance(attn_mask, Tensor) and attn_mask.ndim == 2 and int(attn_mask.size(1)) > t_len:
            row_lens = attn_mask[:, :-t_len].to(device=dev, dtype=torch.int64).sum(dim=1)
        elif saved is not None and int(saved[1].size(0)) == b_sz:
            s_rl, s_seq = saved[1].to(device=dev, dtype=torch.int64), int(saved[2])
            row_lens = s_rl if max_past == s_seq else torch.minimum(s_rl, torch.full_like(s_rl, max_past))
        else:
            row_lens = torch.full((b_sz,), max_past, device=dev, dtype=torch.int64)

        need_cap = max_past + t_len + 3
        if pkv is None or max_past == 0 or saved is None or int(saved[0].size(0)) != b_sz:
            packed = torch.zeros((b_sz, max(64, need_cap)), device=dev, dtype=torch.int64)
        else:
            prev_p = saved[0].to(device=dev)
            cap = max(need_cap, int(prev_p.size(1)) * (2 if int(prev_p.size(1)) < need_cap else 1))
            packed = torch.zeros((b_sz, cap), device=dev, dtype=torch.int64)
            p_len = int(prev_p.size(1))
            pos_g = torch.arange(p_len, device=dev, dtype=torch.int64).unsqueeze(0)
            keep_m = pos_g < (row_lens.unsqueeze(1) + 3)
            packed[:, :p_len] = torch.where(keep_m, prev_p, torch.zeros_like(prev_p))

        local_rank = vm.to(torch.int64).cumsum(dim=1)
        g_rank = row_lens.unsqueeze(1) + local_rank
        slot_idx = torch.where(vm, g_rank + 2, torch.zeros_like(g_rank))
        slot_val = torch.where(vm, tok, torch.zeros_like(tok))
        packed.scatter_(1, slot_idx, slot_val)

        i0 = torch.where(vm, g_rank + 2, torch.zeros_like(g_rank))
        i1 = torch.where(vm, g_rank + 1, torch.zeros_like(g_rank))
        i2 = torch.where(vm, g_rank, torch.zeros_like(g_rank))
        b_idx = compute_ngram_bucket_indices_from_triples_v80(
            packed.gather(1, i0),
            packed.gather(1, i1),
            packed.gather(1, i2),
            num_heads=self.ngram_mod.num_heads,
            num_buckets=self.ngram_mod.num_buckets,
        )
        new_state = (packed, row_lens + local_rank[:, -1], max_past + t_len)
        _attach_ngram_state_v80(pkv, new_state)
        return b_idx, cur_vm, new_state

    def _install(self) -> None:
        def _pre_backbone(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            ids = kwargs.get("input_ids")
            if ids is None and args and isinstance(args[0], Tensor):
                ids = args[0]
            pkv = kwargs.get("past_key_values")
            if pkv is None:
                pkv = kwargs.get("cache")
            if not isinstance(ids, Tensor) or ids.ndim != 2:
                self._pending = None
                self._pending_cache_state = None
                inp_e = kwargs.get("inputs_embeds")
                if pkv is not None and isinstance(inp_e, Tensor) and inp_e.ndim == 3:
                    b_e, t_e = int(inp_e.size(0)), int(inp_e.size(1))
                    z_ids = torch.zeros((b_e, t_e), device=inp_e.device, dtype=torch.int64)
                    self._compute_step_buckets(z_ids, kwargs.get("attention_mask"), pkv)
                return
            b_idx, cur_vm, new_state = self._compute_step_buckets(ids, kwargs.get("attention_mask"), pkv)
            self._pending = (b_idx, cur_vm)
            self._pending_cache_state = new_state if pkv is None else None

        def _post_backbone(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            st = self._pending_cache_state
            self._pending_cache_state = None
            if st is not None:
                _attach_ngram_state_v80(extract_output_cache_v80(output), st)

        def _post_norm(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if self._pending is None:
                return output
            b_idx, cur_vm = self._pending
            self._pending = None
            delta = self.ngram_mod.forward_from_indices(b_idx, valid_mask=cur_vm, out_dtype=output.dtype)
            return output + delta.to(device=output.device, dtype=output.dtype)

        self._h_bb_pre = self.text_backbone.register_forward_pre_hook(_pre_backbone, with_kwargs=True)
        self._h_bb_post = self.text_backbone.register_forward_hook(_post_backbone)
        self._h_norm = self.final_norm.register_forward_hook(_post_norm)
        self._installed = True

    def reset_history(self) -> None:
        self._pending = None
        self._pending_cache_state = None

    def remove(self) -> None:
        if not self._installed:
            return
        self._h_bb_pre.remove()
        self._h_bb_post.remove()
        self._h_norm.remove()
        self._h_bb_pre = None
        self._h_bb_post = None
        self._h_norm = None
        self._pending = None
        self._pending_cache_state = None
        self._installed = False
