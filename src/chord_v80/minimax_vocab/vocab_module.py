# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device stratified multi-subspace vocabulary module (M1 / M2 / M3 / Candidate A)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
import torch.nn as nn

from chord_v80.minimax_vocab.config import _INT_DTYPES, _check_int, _effective_vocab_chunk
from chord_v80.minimax_vocab.ledger import StratifiedVocabPlanV80


class _StratifiedEmbedWrapperV80(nn.Module):
    """Drop-in ``nn.Embedding``-compatible tied input wrapper for 4-arm vocab-swap isolation."""

    def __init__(self, vocab: StratifiedMultiSubspaceVocabV80) -> None:
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.vocab.forward_embed(input_ids)


class _StratifiedLmHeadWrapperV80(nn.Module):
    """Drop-in ``lm_head`` wrapper exposing chunked ``< V`` readout (forbids dense ``[M, V]`` forward)."""

    def __init__(self, vocab: StratifiedMultiSubspaceVocabV80, *, vocab_chunk_size: int = 4096) -> None:
        super().__init__()
        self.vocab = vocab
        self.vocab_chunk_size = _check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)

    def iter_output_logit_tiles(
        self,
        h_flat: torch.Tensor,
        *,
        vocab_chunk_size: int | None = None,
        compute_dtype: torch.dtype = torch.float64,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        vc = self.vocab_chunk_size if vocab_chunk_size is None else vocab_chunk_size
        yield from self.vocab.iter_output_logit_tiles(h_flat, vocab_chunk_size=vc, compute_dtype=compute_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            "Dense [M, V] forward on _StratifiedLmHeadWrapperV80 is forbidden under #666; "
            "use iter_output_logit_tiles(..., vocab_chunk_size < V) instead."
        )


class StratifiedMultiSubspaceVocabV80(nn.Module):
    """Deployed, zero-padding multi-cluster stratified vocabulary supporting both M1 (tied)
    and M2 (semi-untied per-cluster output residual) + optional tail-only output bias."""

    def __init__(
        self,
        plan: StratifiedVocabPlanV80,
        head_global_ids: Sequence[torch.Tensor],
        tail_global_ids: Sequence[torch.Tensor],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        plan.validate()
        self.plan = plan
        self.vocab_size = plan.vocab_size
        self.hidden_size = plan.hidden_size
        self.n_clusters = len(plan.cluster_sizes)
        self.deploy_dtype = dtype
        dev = torch.device(device)

        if len(head_global_ids) != self.n_clusters or len(tail_global_ids) != self.n_clusters:
            raise ValueError("head_global_ids and tail_global_ids must match number of clusters")

        c_id = torch.full((self.vocab_size,), -1, device=dev, dtype=torch.int64)
        is_h = torch.zeros((self.vocab_size,), device=dev, dtype=torch.bool)
        loc_r = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        seen_cnt = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        ids_in_range = torch.ones((), device=dev, dtype=torch.bool)

        self.head_weights = nn.ParameterList()
        self.tail_u = nn.ParameterList()
        self.tail_b = nn.ParameterList()
        self.res_a = nn.ParameterList()
        self.res_d = nn.ParameterList()
        self.tail_bias = nn.ParameterList()
        self.tail_scale = nn.ParameterList()
        if plan.shared_tail_basis:
            self.shared_tail_b: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.hidden_size, plan.shared_basis_rank), device=dev, dtype=dtype),
                requires_grad=False,
            )
        else:
            self.shared_tail_b = None
        if plan.input_mean:
            self.input_mean_vec: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.hidden_size,), device=dev, dtype=dtype),
                requires_grad=False,
            )
        else:
            self.input_mean_vec = None

        for c in range(self.n_clusters):
            if head_global_ids[c].dtype not in _INT_DTYPES or tail_global_ids[c].dtype not in _INT_DTYPES:
                raise ValueError(
                    f"Cluster {c} routing IDs must have integer dtypes, got "
                    f"head={head_global_ids[c].dtype}, tail={tail_global_ids[c].dtype}"
                )
            h_ids = head_global_ids[c].to(device=dev, dtype=torch.int64).reshape(-1)
            t_ids = tail_global_ids[c].to(device=dev, dtype=torch.int64).reshape(-1)
            h_c = plan.head_sizes[c]
            t_c = plan.tail_sizes[c]
            r_c = plan.tied_ranks[c]
            u_c = plan.residual_ranks[c]
            if int(h_ids.numel()) != h_c or int(t_ids.numel()) != t_c:
                raise ValueError(
                    f"Cluster {c} ID lengths ({int(h_ids.numel())}, {int(t_ids.numel())}) "
                    f"do not match plan ({h_c}, {t_c})"
                )
            h_ok = (
                (h_ids >= 0).all() & (h_ids < self.vocab_size).all()
                if h_c > 0
                else torch.ones((), device=dev, dtype=torch.bool)
            )
            t_ok = (
                (t_ids >= 0).all() & (t_ids < self.vocab_size).all()
                if t_c > 0
                else torch.ones((), device=dev, dtype=torch.bool)
            )
            ids_in_range = ids_in_range & h_ok & t_ok
            h_safe = h_ids.clamp(0, self.vocab_size - 1) if h_c > 0 else h_ids
            t_safe = t_ids.clamp(0, self.vocab_size - 1) if t_c > 0 else t_ids
            self.register_buffer(f"head_ids_{c}", h_safe)
            self.register_buffer(f"tail_ids_{c}", t_safe)

            if h_c > 0:
                c_id.scatter_(0, h_safe, torch.full((h_c,), c, device=dev, dtype=torch.int64))
                is_h.scatter_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.bool))
                loc_r.scatter_(0, h_safe, torch.arange(h_c, device=dev, dtype=torch.int64))
                seen_cnt.scatter_add_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.int64))
            if t_c > 0:
                c_id.scatter_(0, t_safe, torch.full((t_c,), c, device=dev, dtype=torch.int64))
                is_h.scatter_(0, t_safe, torch.zeros((t_c,), device=dev, dtype=torch.bool))
                loc_r.scatter_(0, t_safe, torch.arange(t_c, device=dev, dtype=torch.int64))
                seen_cnt.scatter_add_(0, t_safe, torch.ones((t_c,), device=dev, dtype=torch.int64))

            self.head_weights.append(
                nn.Parameter(torch.zeros((h_c, self.hidden_size), device=dev, dtype=dtype), requires_grad=False)
            )
            self.tail_u.append(
                nn.Parameter(torch.zeros((t_c, r_c), device=dev, dtype=dtype), requires_grad=False)
            )
            b_cols = 0 if plan.shared_tail_basis else r_c
            self.tail_b.append(
                nn.Parameter(torch.zeros((self.hidden_size, b_cols), device=dev, dtype=dtype), requires_grad=False)
            )
            self.res_a.append(
                nn.Parameter(torch.zeros((t_c, u_c), device=dev, dtype=dtype), requires_grad=False)
            )
            self.res_d.append(
                nn.Parameter(torch.zeros((self.hidden_size, u_c), device=dev, dtype=dtype), requires_grad=False)
            )
            tb_len = t_c if (plan.tail_bias and t_c > 0) else 0
            self.tail_bias.append(
                nn.Parameter(torch.zeros((tb_len,), device=dev, dtype=dtype), requires_grad=False)
            )
            ts_len = t_c if (plan.tail_scale and t_c > 0) else 0
            self.tail_scale.append(
                nn.Parameter(torch.ones((ts_len,), device=dev, dtype=dtype), requires_grad=False)
            )

        self.register_buffer("cluster_id", c_id)
        self.register_buffer("is_head", is_h)
        self.register_buffer("local_row", loc_r)
        self.register_buffer("routing_bijective_ok", ids_in_range & (seen_cnt == 1).all())
        self.register_buffer("last_embed_ids_valid", torch.ones((), device=dev, dtype=torch.bool))

    def _cluster_basis(self, c: int) -> torch.Tensor:
        r_c = self.plan.tied_ranks[c]
        if self.shared_tail_b is not None:
            return self.shared_tail_b[:, :r_c]
        return self.tail_b[c]

    @torch.no_grad()
    def verify_live_routing_bijective_device(self) -> torch.Tensor:
        """Pure-device dynamic re-verification of FULL forward<->inverse routing consistency."""
        dev = self.cluster_id.device
        seen = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        exp_cid = torch.full((self.vocab_size,), -1, device=dev, dtype=torch.int64)
        exp_is_h = torch.zeros((self.vocab_size,), device=dev, dtype=torch.bool)
        exp_loc = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        ok = self.routing_bijective_ok.to(device=dev, dtype=torch.bool)
        for c in range(self.n_clusters):
            h_ids = self.get_head_ids(c)
            t_ids = self.get_tail_ids(c)
            h_c = self.plan.head_sizes[c]
            t_c = self.plan.tail_sizes[c]
            if int(h_ids.numel()) != h_c or int(t_ids.numel()) != t_c:
                return torch.zeros((), device=dev, dtype=torch.bool)
            if h_c > 0:
                ok = ok & ((h_ids >= 0) & (h_ids < self.vocab_size)).all()
                h_safe = h_ids.clamp(0, self.vocab_size - 1)
                seen.scatter_add_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.int64))
                exp_cid.scatter_(0, h_safe, torch.full((h_c,), c, device=dev, dtype=torch.int64))
                exp_is_h.scatter_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.bool))
                exp_loc.scatter_(0, h_safe, torch.arange(h_c, device=dev, dtype=torch.int64))
            if t_c > 0:
                ok = ok & ((t_ids >= 0) & (t_ids < self.vocab_size)).all()
                t_safe = t_ids.clamp(0, self.vocab_size - 1)
                seen.scatter_add_(0, t_safe, torch.ones((t_c,), device=dev, dtype=torch.int64))
                exp_cid.scatter_(0, t_safe, torch.full((t_c,), c, device=dev, dtype=torch.int64))
                exp_is_h.scatter_(0, t_safe, torch.zeros((t_c,), device=dev, dtype=torch.bool))
                exp_loc.scatter_(0, t_safe, torch.arange(t_c, device=dev, dtype=torch.int64))
        return (
            ok
            & (seen == 1).all()
            & (self.cluster_id == exp_cid).all()
            & (self.is_head == exp_is_h).all()
            & (self.local_row == exp_loc).all()
        )

    @torch.no_grad()
    def verify_deployed_parameters_finite_device(self, row_tile_size: int = 4096) -> torch.Tensor:
        """Pure-device full deployment safety check: live routing + parameter finiteness + tiled reconstructions."""
        ok = self.verify_live_routing_bijective_device()
        if self.shared_tail_b is not None:
            ok = ok & torch.isfinite(self.shared_tail_b).all()
        if self.input_mean_vec is not None:
            ok = ok & torch.isfinite(self.input_mean_vec).all()
        tile = max(1, int(row_tile_size))
        for c in range(self.n_clusters):
            ok = (
                ok
                & torch.isfinite(self.head_weights[c]).all()
                & torch.isfinite(self.tail_u[c]).all()
                & torch.isfinite(self.tail_b[c]).all()
                & torch.isfinite(self.res_a[c]).all()
                & torch.isfinite(self.res_d[c]).all()
                & torch.isfinite(self.tail_bias[c]).all()
                & torch.isfinite(self.tail_scale[c]).all()
            )
            h_c = self.plan.head_sizes[c]
            if h_c > 0 and self.input_mean_vec is not None:
                for lo in range(0, h_c, tile):
                    hi = min(lo + tile, h_c)
                    rec_h = self.head_weights[c][lo:hi] + self.input_mean_vec.unsqueeze(0)
                    ok = ok & torch.isfinite(rec_h).all()
            t_c = self.plan.tail_sizes[c]
            r_c = self.plan.tied_ranks[c]
            if t_c > 0 and r_c > 0:
                b_c = self._cluster_basis(c)
                bt = b_c.transpose(0, 1)
                for lo in range(0, t_c, tile):
                    hi = min(lo + tile, t_c)
                    rec = self.tail_u[c][lo:hi] @ bt
                    if self.input_mean_vec is not None:
                        rec = rec + self.input_mean_vec.unsqueeze(0)
                    ok = ok & torch.isfinite(rec).all()
        return ok

    def get_head_ids(self, cluster_idx: int) -> torch.Tensor:
        return getattr(self, f"head_ids_{cluster_idx}")

    def get_tail_ids(self, cluster_idx: int) -> torch.Tensor:
        return getattr(self, f"tail_ids_{cluster_idx}")

    def parameter_count(self) -> int:
        """Exact deployed parameter count matching ``plan.vocab_params`` bit-for-bit."""
        return sum(int(p.numel()) for p in self.parameters())

    def as_input_embedding_wrapper(self) -> _StratifiedEmbedWrapperV80:
        return _StratifiedEmbedWrapperV80(self)

    def as_lm_head_wrapper(self, *, vocab_chunk_size: int = 4096) -> _StratifiedLmHeadWrapperV80:
        return _StratifiedLmHeadWrapperV80(self, vocab_chunk_size=vocab_chunk_size)

    @torch.no_grad()
    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Pure-device tied input embedding lookup ``E_in`` (zero boolean indexing, zero ``nonzero``)."""
        if input_ids.dtype not in _INT_DTYPES:
            raise ValueError(f"input_ids must have integer dtype, got {input_ids.dtype}")
        orig_shape = tuple(int(s) for s in input_ids.shape)
        dev = self.cluster_id.device
        flat = input_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        ids_in_bounds = (
            ((flat >= 0) & (flat < self.vocab_size)).all()
            if int(flat.numel()) > 0
            else torch.ones((), device=dev, dtype=torch.bool)
        )
        self.last_embed_ids_valid.copy_(ids_in_bounds)
        if type(flat) is torch.Tensor and flat.device.type == "cpu" and int(flat.numel()) > 0:
            if not bool(ids_in_bounds.item()):
                raise IndexError(f"forward_embed input_ids out of range [0, {self.vocab_size - 1}]")
        safe_flat = flat.clamp(0, self.vocab_size - 1)
        cl = self.cluster_id.index_select(0, safe_flat)
        is_h = self.is_head.index_select(0, safe_flat)
        loc = self.local_row.index_select(0, safe_flat)

        out = torch.zeros((int(flat.numel()), self.hidden_size), device=dev, dtype=self.deploy_dtype)
        for c in range(self.n_clusters):
            h_c = self.plan.head_sizes[c]
            t_c = self.plan.tail_sizes[c]
            r_c = self.plan.tied_ranks[c]
            if h_c > 0:
                mh = ((cl == c) & is_h).unsqueeze(-1)
                lh = loc.clamp(0, h_c - 1)
                out = torch.where(mh, self.head_weights[c].index_select(0, lh), out)
            if t_c > 0 and r_c > 0:
                mt = ((cl == c) & (~is_h)).unsqueeze(-1)
                lt = loc.clamp(0, t_c - 1)
                u_sel = self.tail_u[c].index_select(0, lt)
                e_tail = u_sel @ self._cluster_basis(c).transpose(0, 1)
                out = torch.where(mt, e_tail, out)
        if self.input_mean_vec is not None:
            out = out + self.input_mean_vec.unsqueeze(0)
        return out.reshape(orig_shape + (self.hidden_size,))

    @torch.no_grad()
    def iter_output_logit_tiles(
        self,
        h_flat: torch.Tensor,
        *,
        vocab_chunk_size: int = 4096,
        compute_dtype: torch.dtype = torch.float64,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield ``(global_ids [tile], logits [M, tile])`` across ALL clusters strictly with ``tile < vocab_size``."""
        if h_flat.ndim != 2 or int(h_flat.shape[1]) != self.hidden_size:
            raise ValueError(f"h_flat must have shape [M, {self.hidden_size}], got {tuple(h_flat.shape)}")
        eff_c = _effective_vocab_chunk(vocab_chunk_size, self.vocab_size)
        h_dep = h_flat.to(device=self.cluster_id.device, dtype=self.deploy_dtype)
        h_cmp = h_dep.to(dtype=compute_dtype)

        for c in range(self.n_clusters):
            h_c = self.plan.head_sizes[c]
            t_c = self.plan.tail_sizes[c]
            r_c = self.plan.tied_ranks[c]
            u_c = self.plan.residual_ranks[c]
            h_ids = self.get_head_ids(c)
            t_ids = self.get_tail_ids(c)

            if h_c > 0:
                w_h = self.head_weights[c]
                for lo in range(0, h_c, eff_c):
                    hi = min(lo + eff_c, h_c)
                    z_h = h_cmp @ w_h[lo:hi].to(dtype=compute_dtype).transpose(0, 1)
                    yield h_ids[lo:hi], z_h

            if t_c > 0:
                b_c = self._cluster_basis(c)
                h_proj_t = (h_cmp @ b_c.to(dtype=compute_dtype)) if r_c > 0 else None
                h_proj_r = (h_cmp @ self.res_d[c].to(dtype=compute_dtype)) if u_c > 0 else None
                tb_c = self.tail_bias[c] if (self.plan.tail_bias and int(self.tail_bias[c].numel()) == t_c) else None
                ts_c = (
                    self.tail_scale[c]
                    if (self.plan.tail_scale and int(self.tail_scale[c].numel()) == t_c)
                    else None
                )
                for lo in range(0, t_c, eff_c):
                    hi = min(lo + eff_c, t_c)
                    if h_proj_t is not None:
                        z_t = h_proj_t @ self.tail_u[c][lo:hi].to(dtype=compute_dtype).transpose(0, 1)
                    else:
                        z_t = torch.zeros((int(h_cmp.shape[0]), hi - lo), device=h_cmp.device, dtype=compute_dtype)
                    if h_proj_r is not None:
                        z_t = z_t + h_proj_r @ self.res_a[c][lo:hi].to(dtype=compute_dtype).transpose(0, 1)
                    if ts_c is not None:
                        z_t = z_t * ts_c[lo:hi].to(dtype=compute_dtype).unsqueeze(0)
                    if tb_c is not None:
                        z_t = z_t + tb_c[lo:hi].to(dtype=compute_dtype).unsqueeze(0)
                    yield t_ids[lo:hi], z_t


@torch.no_grad()
def _iter_dense_or_stratified_tiles(
    head: StratifiedMultiSubspaceVocabV80 | torch.Tensor,
    h_flat: torch.Tensor,
    *,
    vocab_size: int,
    vocab_chunk_size: int,
    bias: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.float64,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(global_ids [tile], logits [M, tile])`` in strictly ``< vocab_size`` tiles."""
    eff_v = _effective_vocab_chunk(vocab_chunk_size, vocab_size)
    if isinstance(head, StratifiedMultiSubspaceVocabV80):
        yield from head.iter_output_logit_tiles(h_flat, vocab_chunk_size=eff_v, compute_dtype=compute_dtype)
        return
    dev = head.device
    h_cmp = h_flat.to(device=dev, dtype=compute_dtype)
    for lo in range(0, vocab_size, eff_v):
        hi = min(lo + eff_v, vocab_size)
        ids = torch.arange(lo, hi, device=dev, dtype=torch.int64)
        z = h_cmp @ head[lo:hi].to(dtype=compute_dtype).transpose(0, 1)
        if bias is not None:
            z = z + bias[lo:hi].to(device=dev, dtype=compute_dtype).unsqueeze(0)
        yield ids, z
