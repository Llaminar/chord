# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Reversible vocab, FFN & mixer option builders with factorized scoring & row-gather embed hooks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub_compiler.triton_fisher_src import is_fake_mode_active_v80
from chord_v80.numerics.jacobi import jacobi_eigh_f64, jacobi_svd_f64


@dataclass(frozen=True)
class VocabOptionV80:
    """Vocabulary compression candidate with factorized tile scoring & zero-[V,D] row-gather embed hook."""

    name: str
    head_size: int
    tail_rank: int
    fisher_weighted: bool
    w_eff_tile_fn: Callable[[int, int], Tensor]
    score_tile_fn: Callable[[Tensor, int, int], Tensor]
    gather_rows_fn: Callable[[Tensor, torch.dtype], Tensor]
    storage_bytes: int
    params: int
    solver_converged: bool = True
    deploy_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class BackboneOptionV80:
    """FFN or mixer compression candidate with reversible in-place weight patch & solver flag."""

    name: str
    family: str  # "ffn" or "mixer"
    patch_specs: tuple[tuple[nn.Module, str, Tensor], ...]
    storage_bytes: int
    params_saved: int
    solver_converged: bool = True


@contextmanager
def apply_weight_patches_v80(
    patch_specs: Sequence[tuple[nn.Module, str, Tensor]],
) -> Iterator[None]:
    """Reversibly apply weight replacements to ``nn.Module`` attributes with guaranteed restoration."""
    backups: list[tuple[nn.Module, str, Tensor]] = []
    try:
        for mod, attr, new_w in patch_specs:
            orig = getattr(mod, attr)
            backups.append((mod, attr, orig.detach().clone()))
            with torch.no_grad():
                orig.copy_(new_w.to(device=orig.device, dtype=orig.dtype))
        yield
    finally:
        with torch.no_grad():
            for mod, attr, orig_clone in reversed(backups):
                getattr(mod, attr).copy_(orig_clone)


@contextmanager
def apply_compressed_embed_hook_v80(
    embed_mod: nn.Module | None,
    vocab_opt: VocabOptionV80 | None,
) -> Iterator[None]:
    """Reversibly replace ``embed_tokens`` outputs via O(B*T*D) row gather (ZERO ``[V, D]`` VRAM copy, B28)."""
    if embed_mod is None or vocab_opt is None:
        yield
        return
    target_dtype = vocab_opt.deploy_dtype or embed_mod.weight.dtype

    def _hook(_mod: nn.Module, args: tuple[Any, ...], _out: Tensor) -> Tensor:
        return vocab_opt.gather_rows_fn(args[0], target_dtype)

    handle = embed_mod.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def build_vocab_compression_option_v80(
    lm_head_w: Tensor,
    *,
    name: str,
    head_size: int,
    tail_rank: int,
    cal_hidden: Tensor | None = None,
    fisher_weighted: bool = False,
    bytes_per_param: int = 2,
    head_indices: Tensor | None = None,
    deploy_dtype: torch.dtype | None = None,
    strict_solver: bool = True,
) -> VocabOptionV80:
    """Build exact-head + SVD/Fisher-weighted low-rank tail vocab candidate (ZERO ``[M, V]`` allocs)."""
    v_size, d_m = int(lm_head_w.shape[0]), int(lm_head_w.shape[1])
    dev = lm_head_w.device
    out_dt = lm_head_w.dtype if deploy_dtype is None else deploy_dtype
    h_sz = max(0, min(v_size, int(head_size)))
    r_eff = max(0, min(d_m, v_size - h_sz, int(tail_rank)))

    if head_indices is None:
        w_score = torch.empty((v_size,), dtype=torch.float64, device=dev)
        step = min(4096, v_size)
        if cal_hidden is not None:
            h_cov = cal_hidden.to(device=dev, dtype=torch.float64)
            gram_h = (h_cov.t() @ h_cov) / float(max(1, int(h_cov.shape[0])))
            for v0 in range(0, v_size, step):
                v1 = min(v_size, v0 + step)
                wb = lm_head_w[v0:v1].to(torch.float64)
                w_score[v0:v1] = ((wb @ gram_h) * wb).sum(dim=-1)
        else:
            # B28: tiled row-norm scoring (ZERO full [V, D] FP64 copy!)
            for v0 in range(0, v_size, step):
                v1 = min(v_size, v0 + step)
                w_score[v0:v1] = lm_head_w[v0:v1].to(torch.float64).square().sum(dim=-1)
        order = torch.argsort(w_score, descending=True)
    else:
        order = head_indices.to(device=dev, dtype=torch.long)

    is_head = torch.zeros((v_size,), dtype=torch.bool, device=dev)
    if h_sz > 0:
        is_head[order[:h_sz]] = True
    tail_idx = order[h_sz:]

    solver_ok = True
    n_tail_cur = int(tail_idx.shape[0])
    tail_u = torch.empty((n_tail_cur, r_eff), dtype=out_dt, device=dev)
    tail_v = torch.empty((r_eff, d_m), dtype=out_dt, device=dev)
    if n_tail_cur > 0 and r_eff > 0:
        # B28: stream [D, D] tail Gram W_tail^T W_tail in 4096-row tiles (ZERO full [V, D] FP64 copy!)
        step = min(4096, n_tail_cur)
        gram_w = torch.zeros((d_m, d_m), dtype=torch.float64, device=dev)
        for b0 in range(0, n_tail_cur, step):
            b1 = min(n_tail_cur, b0 + step)
            wb = lm_head_w[tail_idx[b0:b1]].to(torch.float64)
            gram_w = gram_w + wb.t() @ wb
        gram_w = 0.5 * (gram_w + gram_w.t())
        if fisher_weighted and cal_hidden is not None:
            h64 = cal_hidden.to(device=dev, dtype=torch.float64)
            gram_h = (h64.t() @ h64) / float(max(1, int(h64.shape[0])))
            tr_scale = gram_h.diagonal().mean().clamp_min(1e-8)
            gram_reg = gram_h + (1e-4 * tr_scale) * torch.eye(d_m, dtype=torch.float64, device=dev)
            u_g, s_g, _, ok_g = jacobi_svd_f64(gram_reg, rank=d_m)
            s_sqrt = torch.sqrt(s_g.clamp_min(1e-12))
            s_inv_sqrt = 1.0 / s_sqrt
            gram_pre = (u_g.t() @ gram_w @ u_g) * (s_sqrt[:, None] * s_sqrt[None, :])
            gram_pre = 0.5 * (gram_pre + gram_pre.t())
            _, evecs, ok_e, _, _ = jacobi_eigh_f64(gram_pre)
            v_r = evecs[:, :r_eff]
            ok_all = ok_g & ok_e
            proj_u = u_g @ (s_sqrt[:, None] * v_r)
            tail_v = ((v_r.t() * s_inv_sqrt.unsqueeze(0)) @ u_g.t()).to(dtype=out_dt)
        else:
            _, evecs, ok_all, _, _ = jacobi_eigh_f64(gram_w)
            v_r = evecs[:, :r_eff]
            proj_u = v_r
            tail_v = v_r.t().contiguous().to(dtype=out_dt)
        for b0 in range(0, n_tail_cur, step):
            b1 = min(n_tail_cur, b0 + step)
            wb = lm_head_w[tail_idx[b0:b1]].to(torch.float64)
            tail_u[b0:b1] = (wb @ proj_u).to(dtype=out_dt)
        if not is_fake_mode_active_v80():
            solver_ok = bool(ok_all.item())
            if strict_solver and not solver_ok:
                raise RuntimeError(f"jacobi_eigh_f64/svd failed to converge for vocab option {name!r} (B25)")

    tail_pos = torch.full((v_size,), -1, dtype=torch.long, device=dev)
    if int(tail_idx.shape[0]) > 0:
        tail_pos[tail_idx] = torch.arange(int(tail_idx.shape[0]), dtype=torch.long, device=dev)

    head_pos = torch.full((v_size,), -1, dtype=torch.long, device=dev)
    if h_sz > 0:
        head_pos[order[:h_sz]] = torch.arange(h_sz, dtype=torch.long, device=dev)
        head_rows = lm_head_w[order[:h_sz]].detach().to(device=dev, dtype=out_dt).clone()
    else:
        head_rows = torch.empty((0, d_m), dtype=out_dt, device=dev)

    def _tile_w(v0: int, v1: int) -> Tensor:
        h_mask = is_head[v0:v1]
        out = torch.zeros((v1 - v0, d_m), dtype=torch.float64, device=dev)
        if h_sz > 0:
            hp = head_pos[v0:v1].clamp_min(0)
            out = torch.where(h_mask.unsqueeze(-1), head_rows[hp].to(torch.float64), out)
        if int(tail_idx.shape[0]) > 0 and r_eff > 0:
            tp = tail_pos[v0:v1].clamp_min(0)
            approx = (tail_u[tp].to(torch.float64) @ tail_v.to(torch.float64)).to(dtype=out_dt).to(torch.float64)
            out = torch.where(h_mask.unsqueeze(-1), out, approx)
        return out

    def _score_tile(h_2d: Tensor, v0: int, v1: int) -> Tensor:
        """Tile-only logit readout in EXACT deployed ``out_dt`` precision matching ``_gather_rows`` (B20/N03)."""
        if v0 < 0 or v1 > v_size or not (1 <= v1 - v0 < v_size):
            raise ValueError(f"score_tile_fn requires 1 <= v1 - v0 < V ({v_size}), got [{v0}, {v1}) (N03)")
        h64 = h_2d.to(device=dev, dtype=torch.float64)
        return h64 @ _tile_w(v0, v1).t()

    def _gather_rows(token_ids: Tensor, target_dt: torch.dtype) -> Tensor:
        """O(B*T*D) row gather in deployed precision (ZERO full ``[V, D]`` VRAM copy, B20/B28)."""
        ids = token_ids.to(device=dev, dtype=torch.long)
        flat = ids.reshape(-1)
        h_mask = is_head[flat]
        res = torch.zeros((int(flat.shape[0]), d_m), dtype=target_dt, device=dev)
        if h_sz > 0:
            hp = head_pos[flat].clamp_min(0)
            res = torch.where(h_mask.unsqueeze(-1), head_rows[hp].to(dtype=target_dt), res)
        if int(tail_idx.shape[0]) > 0 and r_eff > 0:
            tp = tail_pos[flat].clamp_min(0)
            approx = (tail_u[tp].to(torch.float64) @ tail_v.to(torch.float64)).to(dtype=target_dt)
            res = torch.where(h_mask.unsqueeze(-1), res, approx)
        return res.view(*ids.shape, d_m)

    n_tail = v_size - h_sz
    params = h_sz * d_m + (n_tail * r_eff + r_eff * d_m if r_eff > 0 else 0)
    return VocabOptionV80(
        name=name,
        head_size=h_sz,
        tail_rank=r_eff,
        fisher_weighted=fisher_weighted,
        w_eff_tile_fn=_tile_w,
        score_tile_fn=_score_tile,
        gather_rows_fn=_gather_rows,
        storage_bytes=params * int(bytes_per_param),
        params=params,
        solver_converged=solver_ok,
        deploy_dtype=out_dt,
    )


@torch.no_grad()
def build_ffn_band_pruning_option_v80(
    layers: Sequence[nn.Module],
    *,
    name: str,
    keep_frac_by_layer: Sequence[float] | None = None,
    keep_count_by_layer: Sequence[int] | None = None,
    bytes_per_param: int = 2,
    layer_act_energy: Sequence[Tensor | None] | None = None,
) -> BackboneOptionV80:
    """Build SwiGLU FFN channel-pruning candidate (supports exact integer ``keep_count_by_layer``, B19)."""
    if (keep_frac_by_layer is None) == (keep_count_by_layer is None):
        raise ValueError("Provide exactly one of keep_frac_by_layer or keep_count_by_layer")
    if keep_frac_by_layer is not None and len(layers) != len(keep_frac_by_layer):
        raise ValueError("layers and keep_frac_by_layer must have identical length")
    if keep_count_by_layer is not None and len(layers) != len(keep_count_by_layer):
        raise ValueError("layers and keep_count_by_layer must have identical length")

    patches: list[tuple[nn.Module, str, Tensor]] = []
    total_bytes = 0
    params_saved = 0

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "down_proj"):
            continue
        down_mod = mlp.down_proj
        w_down = down_mod.weight.detach()
        d_out, d_inter = int(w_down.shape[0]), int(w_down.shape[1])
        if keep_count_by_layer is not None:
            keep_k = max(1, min(d_inter, int(keep_count_by_layer[idx])))
        elif keep_frac_by_layer is not None:
            keep_k = max(1, min(d_inter, int(float(keep_frac_by_layer[idx]) * d_inter)))
        else:
            raise ValueError("Provide exactly one of keep_frac_by_layer or keep_count_by_layer")
        col_norm2 = w_down.to(torch.float64).square().sum(dim=0)
        if layer_act_energy is not None and layer_act_energy[idx] is not None:
            act_e = layer_act_energy[idx].to(device=w_down.device, dtype=torch.float64)
            score = col_norm2 * act_e.clamp_min(1e-12)
        else:
            score = col_norm2
        keep_idx = torch.topk(score, k=keep_k, largest=True).indices
        mask = torch.zeros((d_inter,), dtype=w_down.dtype, device=w_down.device)
        mask[keep_idx] = 1.0
        patches.append((down_mod, "weight", w_down * mask.unsqueeze(0)))
        n_projs = 3 if hasattr(mlp, "gate_proj") else 2
        total_bytes += n_projs * d_out * keep_k * int(bytes_per_param)
        params_saved += n_projs * d_out * (d_inter - keep_k)

    return BackboneOptionV80(
        name=name, family="ffn", patch_specs=tuple(patches),
        storage_bytes=total_bytes, params_saved=params_saved, solver_converged=True,
    )


@torch.no_grad()
def build_mixer_lowrank_option_v80(
    layers: Sequence[nn.Module],
    *,
    name: str,
    rank_frac_by_layer: Sequence[float],
    bytes_per_param: int = 2,
    strict_solver: bool = True,
) -> BackboneOptionV80:
    """Build strictly storage-saving mixer low-rank candidate (caps ``r*(m+n) < m*n``, B24/B25)."""
    if len(layers) != len(rank_frac_by_layer):
        raise ValueError("layers and rank_frac_by_layer must have identical length")
    patches: list[tuple[nn.Module, str, Tensor]] = []
    total_bytes = 0
    params_saved = 0
    all_ok = True

    for layer, rfrac in zip(layers, rank_frac_by_layer, strict=True):
        mixer = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
        if mixer is None:
            continue
        proj = getattr(mixer, "o_proj", None) or getattr(mixer, "out_proj", None)
        if proj is None or not hasattr(proj, "weight"):
            continue
        w_orig = proj.weight.detach()
        m_r, n_c = int(w_orig.shape[0]), int(w_orig.shape[1])
        dense_p = m_r * n_c
        max_saving_r = max(1, (dense_p - 1) // max(1, m_r + n_c))
        if float(rfrac) >= 1.0:
            w_approx = w_orig.clone()
            eff_params = dense_p
        else:
            r_keep = max(1, min(max_saving_r, int(round(float(rfrac) * max_saving_r))))
            u_s, s_s, v_s, ok_s = jacobi_svd_f64(w_orig, rank=r_keep)
            if not is_fake_mode_active_v80() and not bool(ok_s.item()):
                all_ok = False
                if strict_solver:
                    raise RuntimeError(f"jacobi_svd_f64 failed on mixer layer for {name!r} (B25)")
            w_approx = ((u_s * s_s.unsqueeze(0)) @ v_s.t()).to(dtype=w_orig.dtype)
            eff_params = r_keep * (m_r + n_c)
        patches.append((proj, "weight", w_approx))
        total_bytes += eff_params * int(bytes_per_param)
        params_saved += dense_p - eff_params

    return BackboneOptionV80(
        name=name, family="mixer", patch_specs=tuple(patches),
        storage_bytes=total_bytes, params_saved=params_saved, solver_converged=all_ok,
    )


__all__ = [
    "BackboneOptionV80",
    "VocabOptionV80",
    "apply_compressed_embed_hook_v80",
    "apply_weight_patches_v80",
    "build_ffn_band_pruning_option_v80",
    "build_mixer_lowrank_option_v80",
    "build_vocab_compression_option_v80",
]
