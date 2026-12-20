# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Bounded-memory GPU compiler & latency benchmark for `E ≈ U V^T + S` (`VAS03`/`VAS09`–`VAS10`).

Fixes Round 1 Astra `B02`, `B11`, and `N03`:
- Checks ``jacobi_eigh_f64`` convergence flag ``ok`` (fail-closed on non-convergence).
- Enforces signed ``int32`` ``row_ptr`` bound ``k_nnz < 2**31``.
- Computes top-``k`` sparse support from **deployed quantized** ``U_q @ V_q^T`` residual AND exact
  deployed squared-error gain ``w_i * (err_before^2 - err_after^2)`` (zeroing non-improving BF16 entries!),
  then independently measures true deployed ``embed_lookup`` Frobenius residual (zero circularity!).
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.vocab_allocation.ledgers import (
    _check_int,
    lrs_csr_valid_v80,
    lrs_hybrid_valid_v80,
)
from chord_v80.vocab_allocation.lrs_vocab import (
    _VALID_LRS_MODES,
    LowRankSparseVocabV80,
    _storage_dtype_bytes,
)

_MAX_SIGNED_INT32_NNZ = (1 << 31) - 1


@torch.no_grad()
def _measure_deployed_weighted_frob_v80(
    mod: LowRankSparseVocabV80,
    weight: Tensor,
    w_f64: Tensor,
    *,
    row_tile: int,
) -> Tensor:
    """Independently measure ``sum_i w_i ||E_i - mod.embed_lookup(i)||_2^2`` on device (zero circularity)."""
    v_sz = int(weight.size(0))
    dev = weight.device
    acc = torch.zeros((), device=dev, dtype=torch.float64)
    for r0 in range(0, v_sz, row_tile):
        r1 = min(v_sz, r0 + row_tile)
        ids = torch.arange(r0, r1, device=dev, dtype=torch.int64)
        e_hat = mod.embed_lookup(ids, use_cuda_graph=False).to(torch.float64)
        diff = weight[r0:r1].to(torch.float64) - e_hat
        acc = acc + (w_f64[r0:r1].unsqueeze(1) * (diff * diff)).sum()
    return acc


@torch.no_grad()
def compile_lrs_vocab_gpu_v80(
    weight: Tensor,              # [V, D]
    row_weights: Tensor,         # [V] >= 0 behavioral importance weights w_i
    *,
    mode: str = "csr",
    rank: int = 384,
    k_nnz: int = 0,
    head_exact: int = 0,
    bias: Tensor | None = None,
    row_tile: int = 8192,
    storage_dtype: torch.dtype | None = None,
) -> tuple[LowRankSparseVocabV80, dict[str, Any]]:
    """Bounded-memory GPU compiler for ``E ≈ U V^T + S`` with independent deployed ``VAS03`` certificate."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [V, D], got {tuple(weight.shape)}")
    v_sz, d_h = int(weight.size(0)), int(weight.size(1))
    if row_weights.ndim != 1 or int(row_weights.size(0)) != v_sz:
        raise ValueError(f"row_weights must have shape {(v_sz,)}, got {tuple(row_weights.shape)}")
    if mode not in _VALID_LRS_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_LRS_MODES)}, got {mode!r}")

    dev = weight.device
    st_dt = weight.dtype if storage_dtype is None else storage_dtype
    vb = _storage_dtype_bytes(st_dt)
    cb = 2 if d_h <= 65536 else 4
    col_dt = torch.uint16 if cb == 2 else torch.int32
    tile = _check_int(row_tile, "row_tile", min_val=1)
    acc_dt = torch.float64 if st_dt == torch.float64 else torch.float32

    w_f64 = row_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    if mode == "exact":
        mod = LowRankSparseVocabV80(
            mode="exact", vocab_size=v_sz, hidden_size=d_h, rank=d_h, k_nnz=0,
            exact_weight=weight.to(dtype=st_dt), bias=bias,
        )
        ex_err = _measure_deployed_weighted_frob_v80(mod, weight, w_f64, row_tile=tile)
        ex_f = 0.0 if _is_fake_mode_active() else float(ex_err.item())
        return mod, {
            "mode": "exact",
            "deployed_bytes": mod.deployed_bytes_exact(),
            "weighted_frob_before_sparse": ex_f,
            "weighted_frob_after_sparse": ex_f,
            "sparse_frob_reduction": 0.0,
            "vas03_identity_err": 0.0,
            "vas03_monotone_ok": True,
        }

    r_d = _check_int(rank, "rank", min_val=0, max_val=d_h)
    k_n = _check_int(k_nnz, "k_nnz", min_val=0, max_val=_MAX_SIGNED_INT32_NNZ)
    h_ex = 0 if mode == "csr" else _check_int(head_exact, "head_exact", min_val=0, max_val=v_sz)
    valid = (
        lrs_csr_valid_v80(v_sz, d_h, r_d, k_n, val_bytes=vb, col_idx_bytes=cb, row_ptr_bytes=4)
        if mode == "csr"
        else lrs_hybrid_valid_v80(v_sz, d_h, h_ex, r_d, k_n, val_bytes=vb, col_idx_bytes=cb, row_ptr_bytes=4)
    )
    if not valid:
        raise ValueError(f"Invalid VAS03 layout: mode={mode}, V={v_sz}, D={d_h}, H_ex={h_ex}, r={r_d}, k={k_n}")

    inv_perm: Tensor | None = None
    head_weight: Tensor | None = None

    if mode == "hybrid":
        order = torch.argsort(w_f64, descending=True, stable=True)
        inv_perm = torch.argsort(order).to(torch.int32).contiguous()
        head_ids = order[:h_ex]
        tail_ids = order[h_ex:]
        head_weight = weight.index_select(0, head_ids).to(dtype=st_dt).contiguous()
        tail_size = v_sz - h_ex
    else:
        tail_ids = torch.arange(v_sz, device=dev, dtype=torch.int64)
        tail_size = v_sz

    # Pass 1: Bounded-memory row-tiled weighted Gram G = sum_i w_i e_i e_i^T in FP64
    gram = torch.zeros((d_h, d_h), device=dev, dtype=torch.float64)
    for t0 in range(0, tail_size, tile):
        t1 = min(tail_size, t0 + tile)
        ids_blk = tail_ids[t0:t1]
        e_blk = weight.index_select(0, ids_blk).to(torch.float64)
        sw_blk = torch.sqrt(w_f64.index_select(0, ids_blk)).unsqueeze(1)
        ew_blk = e_blk * sw_blk
        gram = gram + torch.matmul(ew_blk.t(), ew_blk)

    gram = 0.5 * (gram + gram.t())
    if r_d > 0:
        _, eigvecs, eigh_ok, _, _ = jacobi_eigh_f64(gram)
        if not _is_fake_mode_active() and not bool(eigh_ok.item()):
            raise RuntimeError("jacobi_eigh_f64 failed convergence/orthogonality check on LRS weighted Gram")
        v_f64 = eigvecs[:, :r_d].contiguous()
    else:
        v_f64 = torch.empty((d_h, 0), device=dev, dtype=torch.float64)
    vt_q = v_f64.t().to(dtype=st_dt).contiguous()

    # Pass 2a: Quantized U_q projection + base k_nnz=0 deployed module (guarantees exact before/after
    # arithmetic parity across cuBLAS and Triton tl.dot BF16 reduction orders, #1391!)
    u_out = torch.empty((tail_size, r_d), device=dev, dtype=st_dt)
    if r_d > 0:
        for t0 in range(0, tail_size, tile):
            t1 = min(tail_size, t0 + tile)
            e_blk = weight.index_select(0, tail_ids[t0:t1]).to(torch.float64)
            u_out[t0:t1] = torch.matmul(e_blk, v_f64).to(dtype=st_dt)

    empty_rp = torch.zeros((tail_size + 1,), device=dev, dtype=torch.int32)
    empty_ci = torch.empty((0,), device=dev, dtype=col_dt)
    empty_va = torch.empty((0,), device=dev, dtype=st_dt)
    mod_base = LowRankSparseVocabV80(
        mode=mode,
        vocab_size=v_sz,
        hidden_size=d_h,
        rank=r_d,
        k_nnz=0,
        head_exact=h_ex,
        u_mat=u_out,
        vt_mat=vt_q,
        row_ptr=empty_rp,
        col_idx=empty_ci,
        vals=empty_va,
        head_weight=head_weight,
        inv_perm=inv_perm,
        bias=bias,
        max_row_nnz=0,
    )
    measured_before = _measure_deployed_weighted_frob_v80(mod_base, weight, w_f64, row_tile=tile)

    # Pass 2b: Streaming top-k_nnz selection scored directly against deployed base_q (zero BF16 TC drift!)
    top_gains = torch.empty((0,), device=dev, dtype=torch.float64)
    top_lin = torch.empty((0,), device=dev, dtype=torch.int64)
    top_vals = torch.empty((0,), device=dev, dtype=st_dt)

    if k_n > 0:
        for t0 in range(0, tail_size, tile):
            t1 = min(tail_size, t0 + tile)
            ids_blk = tail_ids[t0:t1]
            e_blk = weight.index_select(0, ids_blk).to(torch.float64)
            w_blk = w_f64.index_select(0, ids_blk)
            t_range = torch.arange(t0, t1, device=dev, dtype=torch.int64)
            base_q_t = mod_base._embed_tail_rows(t_range, use_cuda_graph=False)
            base_acc = base_q_t.to(acc_dt)
            err_before = (e_blk - base_q_t.to(torch.float64)).square()
            cand_s = (e_blk - base_acc.to(torch.float64)).to(dtype=st_dt)
            recon_q = (base_acc + cand_s.to(acc_dt)).to(dtype=st_dt).to(torch.float64)
            err_after = (e_blk - recon_q).square()
            gain_blk = (w_blk.unsqueeze(1) * (err_before - err_after)).reshape(-1)
            safe_s = torch.where(gain_blk > 0.0, cand_s.reshape(-1), torch.zeros_like(cand_s.reshape(-1)))
            pos_gain = gain_blk.clamp_min(0.0)
            k_loc = min(k_n, int(pos_gain.numel()))
            loc_g, loc_idx = torch.topk(pos_gain, k=k_loc, largest=True, sorted=False)
            loc_vals = safe_s.index_select(0, loc_idx)
            loc_lin = loc_idx + (t0 * d_h)
            if int(top_gains.numel()) == 0:
                top_gains, top_lin, top_vals = loc_g, loc_lin, loc_vals
            else:
                cat_g = torch.cat([top_gains, loc_g], dim=0)
                cat_lin = torch.cat([top_lin, loc_lin], dim=0)
                cat_vals = torch.cat([top_vals, loc_vals], dim=0)
                k_keep = min(k_n, int(cat_g.numel()))
                top_gains, keep_idx = torch.topk(cat_g, k=k_keep, largest=True, sorted=False)
                top_lin = cat_lin.index_select(0, keep_idx)
                top_vals = cat_vals.index_select(0, keep_idx)

    # Build CSR row_ptr/col_idx/vals via pure-GPU argsort + searchsorted (ZERO bincount/nonzero!)
    if k_n > 0:
        sort_pos = torch.argsort(top_lin, descending=False, stable=True)
        lin_sorted = top_lin.index_select(0, sort_pos)
        vals_out = top_vals.index_select(0, sort_pos).contiguous()
        gains_sorted = top_gains.index_select(0, sort_pos)
        rows_sorted = torch.div(lin_sorted, d_h, rounding_mode="floor")
        cols_sorted = torch.remainder(lin_sorted, d_h)
        row_bounds = torch.arange(tail_size + 1, device=dev, dtype=torch.int64)
        row_ptr = torch.searchsorted(rows_sorted, row_bounds, side="left").to(torch.int32).contiguous()
        col_idx = cols_sorted.to(dtype=col_dt).contiguous()
        sparse_red = gains_sorted.sum()
        max_rnnz = (
            min(k_n, d_h)
            if _is_fake_mode_active()
            else int((row_ptr[1:] - row_ptr[:-1]).max().item()) if tail_size > 0 else 0
        )
        mod = LowRankSparseVocabV80(
            mode=mode,
            vocab_size=v_sz,
            hidden_size=d_h,
            rank=r_d,
            k_nnz=k_n,
            head_exact=h_ex,
            u_mat=u_out,
            vt_mat=vt_q,
            row_ptr=row_ptr,
            col_idx=col_idx,
            vals=vals_out,
            head_weight=head_weight,
            inv_perm=inv_perm,
            bias=bias,
            max_row_nnz=max_rnnz,
        )
        measured_after = _measure_deployed_weighted_frob_v80(mod, weight, w_f64, row_tile=tile)
    else:
        mod = mod_base
        sparse_red = torch.zeros((), device=dev, dtype=torch.float64)
        max_rnnz = 0
        measured_after = measured_before

    if _is_fake_mode_active():
        fb_f, fa_f, sr_f = 0.0, 0.0, 0.0
    else:
        fb_f = float(measured_before.item())
        fa_f = float(measured_after.item())
        sr_f = float(sparse_red.item())
    id_err = abs((fb_f - sr_f) - fa_f) if (math.isfinite(fb_f) and math.isfinite(fa_f)) else float("inf")
    cert = {
        "mode": mode,
        "vocab_size": v_sz,
        "hidden_size": d_h,
        "head_exact": h_ex,
        "rank": r_d,
        "k_nnz": k_n,
        "max_row_nnz": max_rnnz,
        "deployed_bytes": mod.deployed_bytes_exact(),
        "weighted_frob_before_sparse": fb_f,
        "weighted_frob_after_sparse": fa_f,
        "sparse_frob_reduction": sr_f,
        "vas03_identity_err": id_err,
        "vas03_monotone_ok": fa_f <= fb_f + 1e-12,
    }
    return mod, cert


@torch.no_grad()
def benchmark_lrs_latency_gpu_v80(
    lrs_mod: LowRankSparseVocabV80,
    dense_weight: Tensor,
    *,
    batch_tokens: int = 256,
    lmhead_tile: int = 16384,
    warmup: int = 3,
    iters: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure real GPU embedding lookup + LM-head projection latency vs dense ``[V, D]`` reference."""
    n_tok = _check_int(batch_tokens, "batch_tokens", min_val=1)
    v_tile = min(max(1, lrs_mod.vocab_size - 1), _check_int(lmhead_tile, "lmhead_tile", min_val=1))
    n_warm = _check_int(warmup, "warmup", min_val=1)
    n_it = _check_int(iters, "iters", min_val=1)
    dev = dense_weight.device
    dt = dense_weight.dtype

    # Generate inputs directly on device (zero CPU factory when on CUDA/FakeTensor!)
    if _is_fake_mode_active():
        ids = torch.arange(n_tok, device=dev, dtype=torch.int64).remainder(lrs_mod.vocab_size)
        h_in = torch.ones((n_tok, lrs_mod.hidden_size), device=dev, dtype=dt)
    else:
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        ids = torch.randint(0, lrs_mod.vocab_size, (n_tok,), generator=gen, device=dev, dtype=torch.int64)
        h_in = torch.randn((n_tok, lrs_mod.hidden_size), generator=gen, device=dev, dtype=torch.float32).to(dtype=dt)

    def _time_fn(fn: Any) -> float:
        for _ in range(n_warm):
            _ = fn()
        if dev.type == "cuda" and not _is_fake_mode_active():
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_it):
                _ = fn()
            ev1.record()
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1)) / float(n_it)
        t0 = time.perf_counter()
        for _ in range(n_it):
            _ = fn()
        return ((time.perf_counter() - t0) * 1000.0) / float(n_it)

    dense_embed_ms = _time_fn(lambda: dense_weight.index_select(0, ids))
    lrs_embed_ms = _time_fn(lambda: lrs_mod.embed_lookup(ids))
    perm_cache = (
        lrs_mod.compute_perm_from_inv_perm() if (lrs_mod.mode == "hybrid" and lrs_mod.bias is not None) else None
    )

    def _dense_lm() -> Tensor:
        acc = torch.zeros((n_tok,), device=dev, dtype=torch.float32)
        for v0 in range(0, lrs_mod.vocab_size, v_tile):
            v1 = min(lrs_mod.vocab_size, v0 + v_tile)
            acc = acc + torch.matmul(h_in, dense_weight[v0:v1].t()).to(torch.float32).sum(dim=-1)
        return acc

    def _lrs_lm() -> Tensor:
        z_p = lrs_mod.precompute_z_proj(h_in)
        h_t = lrs_mod.precompute_h_t(h_in)
        acc = torch.zeros((n_tok,), device=dev, dtype=torch.float32)
        for v0 in range(0, lrs_mod.vocab_size, v_tile):
            v1 = min(lrs_mod.vocab_size, v0 + v_tile)
            acc = acc + lrs_mod.lm_head_logits_permuted_tile(
                h_in, v0, v1, z_proj_cache=z_p, h_t_cache=h_t, perm_cache=perm_cache
            ).to(torch.float32).sum(dim=-1)
        return acc

    dense_lm_ms = _time_fn(_dense_lm)
    lrs_lm_ms = _time_fn(_lrs_lm)
    return {
        "mode": lrs_mod.mode,
        "device": str(dev),
        "dtype": str(dt),
        "batch_tokens": n_tok,
        "dense_embed_ms": dense_embed_ms,
        "lrs_embed_ms": lrs_embed_ms,
        "embed_overhead_ratio": lrs_embed_ms / max(dense_embed_ms, 1e-9),
        "dense_lmhead_ms": dense_lm_ms,
        "lrs_lmhead_ms": lrs_lm_ms,
        "lmhead_speedup_vs_dense": dense_lm_ms / max(lrs_lm_ms, 1e-9),
        "deployed_bytes": lrs_mod.deployed_bytes_exact(),
        "dense_bytes": _storage_dtype_bytes(dt) * lrs_mod.vocab_size * lrs_mod.hidden_size,
    }
