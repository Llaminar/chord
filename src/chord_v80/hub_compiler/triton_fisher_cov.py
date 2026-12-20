# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streamed 2-pass shift-invariant FP64 Fisher covariance & masterHub KL engine (Triton + Ozaki FP64).

Hardened against B07 (per-component Bregman overflow fallback), B08 (strict positive weight mass &
EX07 radius floor 1/1024), B09 (CUDA Graph retained workspace ``s_w``, stream-keyed byte-bounded cache,
nested-capture guard, transactional input validation), B10 (strict tile shape/device & power-of-2
``block_v``), and B11 (all-output finiteness & large-radius JSON safety).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub_compiler.triton_fisher_src import (
    can_use_triton_fisher_cov,
    is_fake_mode_active_v80,
    load_triton_fisher_module_v80,
)
from chord_v80.numerics.chunked_kl import h_cap_ooc29_f64, phi_ooc29_f64
from chord_v80.numerics.knuth_bregman import expm1_minus_x_f64

_CUDA_GRAPH_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_MAX_GRAPH_CACHE_BYTES = 256 * 1024 * 1024
_EX07_RADIUS_FLOOR = 1.0 / 1024.0


def _validate_int(value: int, name: str, *, min_val: int, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_val or (max_val is not None and value > max_val):
        bound = f"[{min_val}, {max_val}]" if max_val is not None else f">= {min_val}"
        raise ValueError(f"{name} must satisfy {bound}, got {value}")
    return value


def _validate_power_of_two(value: int, name: str) -> int:
    v = _validate_int(value, name, min_val=16, max_val=2048)
    if (v & (v - 1)) != 0:
        raise ValueError(f"{name} must be a power of 2 in [16, 2048], got {v}")
    return v


def _canonical_device(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None:
        idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


def _device_matches(actual: torch.device, expected: torch.device) -> bool:
    c_act, c_exp = _canonical_device(actual), _canonical_device(expected)
    return c_act.type == c_exp.type and c_act.index == c_exp.index


def _validate_tile_contract(
    zt_r: Tensor,
    a_r: Tensor,
    zj_r: Tensor | None,
    *,
    m_tok: int,
    k_comp: int,
    c_len: int,
    device: torch.device,
) -> None:
    if tuple(zt_r.shape) != (m_tok, c_len):
        raise ValueError(f"logit_tile_fn zt_tile shape mismatch: expected {(m_tok, c_len)}, got {tuple(zt_r.shape)}")
    if tuple(a_r.shape) != (m_tok, k_comp, c_len):
        raise ValueError(
            f"logit_tile_fn a_tiles shape mismatch: expected {(m_tok, k_comp, c_len)}, got {tuple(a_r.shape)}"
        )
    if zj_r is not None and tuple(zj_r.shape) != (m_tok, c_len):
        raise ValueError(
            f"logit_tile_fn z_joint_tile shape mismatch: expected {(m_tok, c_len)}, got {tuple(zj_r.shape)}"
        )
    if not _device_matches(zt_r.device, device) or not _device_matches(a_r.device, device):
        raise ValueError(f"logit_tile_fn device mismatch: expected {device}, got {zt_r.device}/{a_r.device}")
    if zj_r is not None and not _device_matches(zj_r.device, device):
        raise ValueError(f"logit_tile_fn z_joint_tile device mismatch: expected {device}, got {zj_r.device}")


def _run_pass1_tile(
    zt: Tensor,
    up: Tensor,
    ap: Tensor,
    *,
    use_triton: bool,
    block_v: int = 256,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Execute Pass 1 reductions on one vocab tile ``[M, C_v]`` and ``[M, K, C_v]``."""
    m_tok, k_comp, c_v = int(ap.shape[0]), int(ap.shape[1]), int(ap.shape[2])
    dev = zt.device
    if use_triton:
        mod = load_triton_fisher_module_v80()
        if mod is not None:
            zt_c, up_c, ap_c = zt.contiguous(), up.contiguous(), ap.contiguous()
            mz_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            ms_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            sez_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            ses_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            sez_u_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            umin_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            umax_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            mod._triton_fisher_joint_pass1_kernel[(m_tok,)](
                zt_c, up_c, mz_b, ms_b, sez_b, ses_b, sez_u_b, umin_b, umax_b, c_v,
                zt_c.stride(0), zt_c.stride(1), up_c.stride(0), up_c.stride(1), BLOCK_V=block_v,
            )
            msk_b = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
            sesk_b = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
            sez_ak_b = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
            mod._triton_fisher_comp_pass1_kernel[(m_tok, k_comp)](
                zt_c, ap_c, mz_b, msk_b, sesk_b, sez_ak_b, c_v,
                zt_c.stride(0), zt_c.stride(1), ap_c.stride(0), ap_c.stride(1), ap_c.stride(2),
                msk_b.stride(0), msk_b.stride(1), BLOCK_V=block_v,
            )
            return mz_b, ms_b, sez_b, ses_b, sez_u_b, umin_b, umax_b, msk_b, sesk_b, sez_ak_b

    zs = zt + up
    mz_b, ms_b = zt.amax(dim=-1), zs.amax(dim=-1)
    ez = torch.exp(zt - mz_b.unsqueeze(-1))
    es = torch.exp(zs - ms_b.unsqueeze(-1))
    sez_b, ses_b = ez.sum(dim=-1), es.sum(dim=-1)
    sez_u_b = (ez * up).sum(dim=-1)
    umin_b, umax_b = up.amin(dim=-1), up.amax(dim=-1)

    zsk = zt.unsqueeze(1) + ap
    msk_b = zsk.amax(dim=-1)
    sesk_b = torch.exp(zsk - msk_b.unsqueeze(-1)).sum(dim=-1)
    sez_ak_b = (ez.unsqueeze(1) * ap).sum(dim=-1)
    return mz_b, ms_b, sez_b, ses_b, sez_u_b, umin_b, umax_b, msk_b, sesk_b, sez_ak_b


def _launch_pass2_triton(
    mod: Any,
    s_zt: Tensor,
    s_up: Tensor,
    s_rp: Tensor,
    s_ap: Tensor,
    s_lse: Tensor,
    s_muu: Tensor,
    s_mur: Tensor,
    s_mua: Tensor,
    s_vu: Tensor,
    s_vr: Tensor,
    s_bu: Tensor,
    s_bk: Tensor,
    s_mdck: Tensor,
    s_w: Tensor,
    s_cov: Tensor,
    *,
    block_v: int,
) -> None:
    m_tok, k_comp, c_v = int(s_ap.shape[0]), int(s_ap.shape[1]), int(s_ap.shape[2])
    mod._triton_fisher_joint_pass2_kernel[(m_tok,)](
        s_zt, s_up, s_rp, s_lse, s_muu, s_mur, s_vu, s_vr, s_bu, c_v,
        s_zt.stride(0), s_zt.stride(1), s_up.stride(0), s_up.stride(1), s_rp.stride(0), s_rp.stride(1),
        BLOCK_V=block_v,
    )
    mod._triton_fisher_weight_emit_pass2_kernel[(m_tok, k_comp)](
        s_zt, s_ap, s_lse, s_mua, s_w, s_bk, s_mdck, c_v,
        s_zt.stride(0), s_zt.stride(1), s_ap.stride(0), s_ap.stride(1), s_ap.stride(2),
        s_mua.stride(0), s_mua.stride(1), s_w.stride(0), s_w.stride(1), s_w.stride(2),
        BLOCK_V=block_v,
    )
    torch.bmm(s_w, s_w.transpose(1, 2), out=s_cov)


def _current_stream_id_and_capturing(dev: torch.device) -> tuple[int, bool]:
    stream_id = int(getattr(torch.cuda.current_stream(dev), "cuda_stream", 0))
    capturing = (
        bool(torch.cuda.is_current_stream_capturing())
        if hasattr(torch.cuda, "is_current_stream_capturing")
        else False
    )
    return stream_id, capturing


def _evict_graph_cache_to_fit(needed_bytes: int) -> None:
    cur_bytes = sum(int(e["nbytes"]) for e in _CUDA_GRAPH_CACHE.values())
    while _CUDA_GRAPH_CACHE and (cur_bytes + needed_bytes > _MAX_GRAPH_CACHE_BYTES):
        _, old = _CUDA_GRAPH_CACHE.popitem(last=False)
        cur_bytes -= int(old["nbytes"])


def _run_pass2_tile(
    zt: Tensor,
    up: Tensor,
    rp: Tensor,
    ap: Tensor,
    lse_t: Tensor,
    mu_u: Tensor,
    mu_res: Tensor,
    mu_a: Tensor,
    *,
    use_triton: bool,
    use_cuda_graph: bool,
    block_v: int = 256,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Execute Pass 2 centered variance, Bregman sums, max ``dc_k``, and Ozaki FP64 ``W @ W^T`` Gram."""
    m_tok, k_comp, c_v = int(ap.shape[0]), int(ap.shape[1]), int(ap.shape[2])
    dev = zt.device
    if use_triton:
        mod = load_triton_fisher_module_v80()
        if mod is not None:
            can_graph = (
                use_cuda_graph
                and dev.type == "cuda"
                and torch.cuda.is_available()
                and not is_fake_mode_active_v80()
                and os.environ.get("TRITON_INTERPRET", "0") != "1"
            )
            if can_graph:
                stream_id, capturing = _current_stream_id_and_capturing(dev)
                if not capturing:
                    gkey = (int(dev.index or 0), stream_id, m_tok, k_comp, c_v, block_v)
                    entry = _CUDA_GRAPH_CACHE.get(gkey)
                    inputs = (zt, up, rp, ap, lse_t, mu_u, mu_res, mu_a)
                    expected_shapes = (
                        (m_tok, c_v), (m_tok, c_v), (m_tok, c_v), (m_tok, k_comp, c_v),
                        (m_tok,), (m_tok,), (m_tok,), (m_tok, k_comp),
                    )
                    for tens, shp in zip(inputs, expected_shapes, strict=True):
                        if tuple(tens.shape) != shp or tens.dtype != torch.float64:
                            raise ValueError(f"Pass 2 graph input contract violation: expected {shp}/float64")
                    est_bytes = (
                        3 * m_tok * c_v + 2 * m_tok * k_comp * c_v
                        + 6 * m_tok + 3 * m_tok * k_comp + m_tok * k_comp * k_comp
                    ) * 8
                    if entry is None and est_bytes > _MAX_GRAPH_CACHE_BYTES:
                        entry = None
                        can_graph = False
                if not capturing and can_graph:
                    if entry is None:
                        s_zt = torch.empty((m_tok, c_v), dtype=torch.float64, device=dev)
                        s_up = torch.empty((m_tok, c_v), dtype=torch.float64, device=dev)
                        s_rp = torch.empty((m_tok, c_v), dtype=torch.float64, device=dev)
                        s_ap = torch.empty((m_tok, k_comp, c_v), dtype=torch.float64, device=dev)
                        s_lse = torch.empty((m_tok,), dtype=torch.float64, device=dev)
                        s_muu = torch.empty((m_tok,), dtype=torch.float64, device=dev)
                        s_mur = torch.empty((m_tok,), dtype=torch.float64, device=dev)
                        s_mua = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
                        s_vu = torch.empty((m_tok,), dtype=torch.float64, device=dev)
                        s_vr = torch.empty((m_tok,), dtype=torch.float64, device=dev)
                        s_bu = torch.empty((m_tok,), dtype=torch.float64, device=dev)
                        s_bk = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
                        s_mdck = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
                        s_w = torch.empty((m_tok, k_comp, c_v), dtype=torch.float64, device=dev)
                        s_cov = torch.empty((m_tok, k_comp, k_comp), dtype=torch.float64, device=dev)
                        all_bufs = (
                            s_zt, s_up, s_rp, s_ap, s_lse, s_muu, s_mur, s_mua,
                            s_vu, s_vr, s_bu, s_bk, s_mdck, s_w, s_cov,
                        )
                        nbytes = sum(t.numel() * t.element_size() for t in all_bufs)
                        _evict_graph_cache_to_fit(nbytes)
                        for dst, src in zip(all_bufs[:8], inputs, strict=True):
                            dst.copy_(src)
                        _launch_pass2_triton(
                            mod, s_zt, s_up, s_rp, s_ap, s_lse, s_muu, s_mur, s_mua,
                            s_vu, s_vr, s_bu, s_bk, s_mdck, s_w, s_cov, block_v=block_v,
                        )
                        torch.cuda.synchronize(dev)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            _launch_pass2_triton(
                                mod, s_zt, s_up, s_rp, s_ap, s_lse, s_muu, s_mur, s_mua,
                                s_vu, s_vr, s_bu, s_bk, s_mdck, s_w, s_cov, block_v=block_v,
                            )
                        entry = {
                            "graph": g,
                            "in": all_bufs[:8],
                            "out": (s_vu, s_vr, s_bu, s_bk, s_mdck, s_cov),
                            "work": (s_w,),  # B09: retain captured workspace for graph lifetime!
                            "nbytes": nbytes,
                        }
                        _CUDA_GRAPH_CACHE[gkey] = entry
                    else:
                        _CUDA_GRAPH_CACHE.move_to_end(gkey)
                    for dst, src in zip(entry["in"], inputs, strict=True):
                        dst.copy_(src)
                    entry["graph"].replay()
                    s_vu, s_vr, s_bu, s_bk, s_mdck, s_cov = entry["out"]
                    return s_vu.clone(), s_vr.clone(), s_bu.clone(), s_bk.clone(), s_mdck.clone(), s_cov.clone()

            vu_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            vr_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            bu_b = torch.empty((m_tok,), dtype=torch.float64, device=dev)
            bk_b = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
            mdck_b = torch.empty((m_tok, k_comp), dtype=torch.float64, device=dev)
            w_tile = torch.empty((m_tok, k_comp, c_v), dtype=torch.float64, device=dev)
            cov_b = torch.empty((m_tok, k_comp, k_comp), dtype=torch.float64, device=dev)
            _launch_pass2_triton(
                mod, zt.contiguous(), up.contiguous(), rp.contiguous(), ap.contiguous(),
                lse_t.contiguous(), mu_u.contiguous(), mu_res.contiguous(), mu_a.contiguous(),
                vu_b, vr_b, bu_b, bk_b, mdck_b, w_tile, cov_b, block_v=block_v,
            )
            return vu_b, vr_b, bu_b, bk_b, mdck_b, cov_b

    pz = torch.exp(zt - lse_t.unsqueeze(-1))
    du = up - mu_u.unsqueeze(-1)
    dr = rp - mu_res.unsqueeze(-1)
    vu_b = (pz * du.square()).sum(dim=-1)
    vr_b = (pz * dr.square()).sum(dim=-1)
    bu_b = (pz * expm1_minus_x_f64(du)).sum(dim=-1)

    da = ap - mu_a.unsqueeze(-1)
    mdck_b = da.amax(dim=-1)
    w_tile = torch.sqrt(pz.clamp_min(0.0)).unsqueeze(1) * da
    cov_b = torch.bmm(w_tile, w_tile.transpose(1, 2))
    bk_b = (pz.unsqueeze(1) * expm1_minus_x_f64(da)).sum(dim=-1)
    return vu_b, vr_b, bu_b, bk_b, mdck_b, cov_b


def clear_triton_fisher_cov_graph_cache_v80() -> None:
    """Release cached CUDA Graph instances and retained workspaces for Fisher Pass 2."""
    _CUDA_GRAPH_CACHE.clear()


@torch.no_grad()
def streamed_fisher_covariance_and_masterhub_cert_v80(
    logit_tile_fn: Callable[[int, int], tuple[Tensor, Tensor, Tensor | None]],
    *,
    num_tokens: int,
    num_components: int,
    vocab_size: int,
    chunk_v: int,
    device: torch.device,
    token_weights: Tensor | None = None,
    use_triton: bool = True,
    use_cuda_graph: bool = True,
    block_v: int = 256,
) -> dict[str, Tensor]:
    """2-pass shift-invariant FP64 Fisher covariance & exact ``masterHub`` KL certificate (ZERO ``[M, V]``)."""
    m_tok = _validate_int(num_tokens, "num_tokens", min_val=1)
    k_comp = _validate_int(num_components, "num_components", min_val=1)
    v_tot = _validate_int(vocab_size, "vocab_size", min_val=2)
    c_v = _validate_int(chunk_v, "chunk_v", min_val=1, max_val=v_tot - 1)
    b_v = _validate_power_of_two(block_v, "block_v")

    if token_weights is None:
        w_tok = torch.full((m_tok,), 1.0 / float(m_tok), dtype=torch.float64, device=device)
        weights_valid = torch.ones((), dtype=torch.bool, device=device)
    else:
        if token_weights.ndim != 1 or int(token_weights.shape[0]) != m_tok:
            raise ValueError(f"token_weights must have shape ({m_tok},), got {tuple(token_weights.shape)}")
        w_raw = token_weights.to(device=device, dtype=torch.float64)
        w_max = w_raw.max()
        w_scaled = torch.where(w_max > 0.0, w_raw / w_max.clamp_min(1e-300), torch.zeros_like(w_raw))
        w_sum = w_scaled.sum()
        weights_valid = (
            torch.isfinite(w_raw).all() & (w_raw >= 0.0).all()
            & torch.isfinite(w_max) & (w_max > 0.0) & torch.isfinite(w_sum) & (w_sum > 0.0)
        )
        if not is_fake_mode_active_v80() and not bool(weights_valid.item()):
            raise ValueError("token_weights must be finite, non-negative, and have strictly positive total mass (B08)")
        w_tok = w_scaled / w_sum.clamp_min(1e-300)

    triton_active = bool(use_triton and can_use_triton_fisher_cov(device))

    anchor_a = torch.zeros((m_tok, k_comp), dtype=torch.float64, device=device)
    anchor_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    mz = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    ms = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    sez = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    ses = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    sez_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    u_min = torch.full((m_tok,), float("inf"), dtype=torch.float64, device=device)
    u_max = torch.full((m_tok,), -float("inf"), dtype=torch.float64, device=device)
    msk = torch.full((m_tok, k_comp), -float("inf"), dtype=torch.float64, device=device)
    sesk = torch.zeros((m_tok, k_comp), dtype=torch.float64, device=device)
    sez_ak = torch.zeros((m_tok, k_comp), dtype=torch.float64, device=device)
    all_finite = weights_valid.clone()

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, a_r, zj_r = logit_tile_fn(v0, v1)
        _validate_tile_contract(zt_r, a_r, zj_r, m_tok=m_tok, k_comp=k_comp, c_len=v1 - v0, device=device)
        zt = zt_r.to(device=device, dtype=torch.float64)
        at = a_r.to(device=device, dtype=torch.float64)
        u_raw = at.sum(dim=1) if zj_r is None else (zj_r.to(device=device, dtype=torch.float64) - zt)
        all_finite = all_finite & torch.isfinite(zt).all() & torch.isfinite(at).all() & torch.isfinite(u_raw).all()
        if v0 == 0:
            anchor_a = at[:, :, 0].clone()
            anchor_u = u_raw[:, 0].clone()
        ap = at - anchor_a.unsqueeze(-1)
        up = u_raw - anchor_u.unsqueeze(-1)

        mz_b, ms_b, sez_b, ses_b, sez_u_b, umin_b, umax_b, msk_b, sesk_b, sez_ak_b = _run_pass1_tile(
            zt, up, ap, use_triton=triton_active, block_v=b_v
        )
        mz_new = torch.maximum(mz, mz_b)
        sc_old_z = torch.where(sez > 0.0, torch.exp(mz - mz_new), torch.zeros_like(mz_new))
        sc_blk_z = torch.where(sez_b > 0.0, torch.exp(mz_b - mz_new), torch.zeros_like(mz_new))
        sez = sez * sc_old_z + sez_b * sc_blk_z
        sez_u = sez_u * sc_old_z + sez_u_b * sc_blk_z
        sez_ak = sez_ak * sc_old_z.unsqueeze(-1) + sez_ak_b * sc_blk_z.unsqueeze(-1)
        mz = mz_new

        ms_new = torch.maximum(ms, ms_b)
        sc_old_s = torch.where(ses > 0.0, torch.exp(ms - ms_new), torch.zeros_like(ms_new))
        sc_blk_s = torch.where(ses_b > 0.0, torch.exp(ms_b - ms_new), torch.zeros_like(ms_new))
        ses = ses * sc_old_s + ses_b * sc_blk_s
        ms = ms_new

        msk_new = torch.maximum(msk, msk_b)
        sc_old_sk = torch.where(sesk > 0.0, torch.exp(msk - msk_new), torch.zeros_like(msk_new))
        sc_blk_sk = torch.where(sesk_b > 0.0, torch.exp(msk_b - msk_new), torch.zeros_like(msk_new))
        sesk = sesk * sc_old_sk + sesk_b * sc_blk_sk
        msk = msk_new

        u_min = torch.minimum(u_min, umin_b)
        u_max = torch.maximum(u_max, umax_b)

    sez_safe = sez.clamp_min(1e-300)
    lse_t = mz + torch.log(sez_safe)
    lse_s = ms + torch.log(ses.clamp_min(1e-300))
    lse_sk = msk + torch.log(sesk.clamp_min(1e-300))
    mu_u = sez_u / sez_safe
    mu_a = sez_ak / sez_safe.unsqueeze(-1)
    mu_res = mu_u - mu_a.sum(dim=-1)
    # B08 / EX07: strictly positive radius floor max(1/1024, u_max - u_min)
    raw_diam = (u_max - u_min).clamp_min(0.0)
    diam_r = torch.maximum(raw_diam, torch.full_like(raw_diam, _EX07_RADIUS_FLOOR))

    var_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    var_res = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    breg_u = torch.zeros((m_tok,), dtype=torch.float64, device=device)
    breg_k = torch.zeros((m_tok, k_comp), dtype=torch.float64, device=device)
    max_dc_k = torch.full((m_tok, k_comp), -float("inf"), dtype=torch.float64, device=device)
    cov_tok = torch.zeros((m_tok, k_comp, k_comp), dtype=torch.float64, device=device)

    for v0 in range(0, v_tot, c_v):
        v1 = min(v_tot, v0 + c_v)
        zt_r, a_r, zj_r = logit_tile_fn(v0, v1)
        _validate_tile_contract(zt_r, a_r, zj_r, m_tok=m_tok, k_comp=k_comp, c_len=v1 - v0, device=device)
        zt = zt_r.to(device=device, dtype=torch.float64)
        at = a_r.to(device=device, dtype=torch.float64)
        u_raw = at.sum(dim=1) if zj_r is None else (zj_r.to(device=device, dtype=torch.float64) - zt)
        all_finite = all_finite & torch.isfinite(zt).all() & torch.isfinite(at).all() & torch.isfinite(u_raw).all()
        ap = at - anchor_a.unsqueeze(-1)
        up = u_raw - anchor_u.unsqueeze(-1)
        rp = up - ap.sum(dim=1)

        vu_b, vr_b, bu_b, bk_b, mdck_b, cov_b = _run_pass2_tile(
            zt, up, rp, ap, lse_t, mu_u, mu_res, mu_a,
            use_triton=triton_active, use_cuda_graph=use_cuda_graph, block_v=b_v,
        )
        var_u = var_u + vu_b
        var_res = var_res + vr_b
        breg_u = breg_u + bu_b
        breg_k = breg_k + bk_b
        max_dc_k = torch.maximum(max_dc_k, mdck_b)
        cov_tok = cov_tok + cov_b

    var_u = var_u.clamp_min(0.0)
    var_res = var_res.clamp_min(0.0)
    cov_tok = 0.5 * (cov_tok + cov_tok.transpose(1, 2))
    rho_res = torch.sqrt(var_res)

    kl_breg_u = torch.log1p(breg_u.clamp_min(0.0))
    kl_lse_u = ((lse_s - lse_t) - mu_u).clamp_min(0.0)
    kl_joint_tok = torch.where(torch.isfinite(kl_breg_u) & (raw_diam < 400.0), kl_breg_u, kl_lse_u)

    # B07: switch to exact kl_lse_k whenever per-component max_dc_k >= 400.0 (avoids +500 clamp error!)
    kl_breg_k = torch.log1p(breg_k.clamp_min(0.0))
    kl_lse_k = ((lse_sk - lse_t.unsqueeze(-1)) - mu_a).clamp_min(0.0)
    kl_comp_tok = torch.where(torch.isfinite(kl_breg_k) & (max_dc_k < 400.0), kl_breg_k, kl_lse_k)

    phi_neg = phi_ooc29_f64(-diam_r)
    phi_pos = phi_ooc29_f64(diam_r)
    h_cap = h_cap_ooc29_f64(diam_r)

    gram_sum_tok = cov_tok.sum(dim=(-2, -1)).clamp_min(0.0)
    lower_tok = phi_neg * var_u
    upper_phi_tok = phi_pos * var_u
    upper_hcap_tok = h_cap
    # B11: h_cap(R) is ALWAYS finite even when phi(R) overflows FP64 at R > 500
    upper_min_per_tok = torch.where(
        torch.isfinite(upper_phi_tok), torch.minimum(upper_phi_tok, upper_hcap_tok), upper_hcap_tok
    )
    upper_gram_tok = phi_pos * (torch.sqrt(gram_sum_tok) + rho_res).square()

    kl_joint_w = (w_tok * kl_joint_tok).sum()
    kl_comp_w = (w_tok.unsqueeze(-1) * kl_comp_tok).sum(dim=0)
    cov_w = (w_tok[:, None, None] * cov_tok).sum(dim=0)
    var_comp_w = torch.diagonal(cov_w, dim1=0, dim2=1).clamp_min(0.0)
    sum_var_w = var_comp_w.sum()
    sum_cov_w = cov_w.sum()
    offdiag_mask = ~torch.eye(k_comp, dtype=torch.bool, device=device)
    offdiag_cov_w = torch.where(offdiag_mask, cov_w, torch.zeros_like(cov_w)).sum()
    offdiag_abs_cov_w = torch.where(offdiag_mask, cov_w.abs(), torch.zeros_like(cov_w)).sum()
    cancellation_ratio = offdiag_cov_w.abs() / offdiag_abs_cov_w.clamp_min(1e-30)

    lower_w = (w_tok * lower_tok).sum()
    upper_phi_w = (w_tok * upper_phi_tok).sum()
    upper_hcap_w = (w_tok * upper_hcap_tok).sum()
    upper_min_w = (w_tok * upper_min_per_tok).sum()
    upper_gram_w = (w_tok * upper_gram_tok).sum()
    upper_phi_finite = torch.isfinite(upper_phi_w)
    upper_gram_finite = torch.isfinite(upper_gram_w)
    upper_master_w = torch.where(upper_gram_finite, torch.minimum(upper_min_w, upper_gram_w), upper_min_w)

    outputs_finite = (
        all_finite
        & torch.isfinite(kl_joint_w)
        & torch.isfinite(kl_comp_w).all()
        & torch.isfinite(cov_w).all()
        & torch.isfinite(sum_var_w)
        & torch.isfinite(sum_cov_w)
        & torch.isfinite(offdiag_cov_w)
        & torch.isfinite(offdiag_abs_cov_w)
        & torch.isfinite(lower_w)
        & torch.isfinite(upper_master_w)
    )
    tol = 1e-11
    sandwich_holds = (
        outputs_finite
        & (lower_w <= kl_joint_w + tol)
        & (kl_joint_w <= upper_master_w + tol)
    )

    return {
        "cov_tok": cov_tok,
        "cov_weighted": cov_w,
        "var_comp_weighted": var_comp_w,
        "var_u_tok": var_u,
        "var_res_tok": var_res,
        "rho_res_tok": rho_res,
        "diam_r_tok": diam_r,
        "kl_joint_tok": kl_joint_tok,
        "kl_comp_tok": kl_comp_tok,
        "kl_joint_weighted": kl_joint_w,
        "kl_comp_weighted": kl_comp_w,
        "masterhub_lower_weighted": lower_w,
        "masterhub_upper_phi_weighted": torch.where(upper_phi_finite, upper_phi_w, upper_hcap_w),
        "masterhub_upper_hcap_weighted": upper_hcap_w,
        "masterhub_upper_gram_weighted": torch.where(upper_gram_finite, upper_gram_w, upper_master_w),
        "masterhub_upper_min_weighted": upper_master_w,
        "upper_phi_finite": upper_phi_finite,
        "upper_gram_finite": upper_gram_finite,
        "sum_var_weighted": sum_var_w,
        "sum_cov_weighted": sum_cov_w,
        "offdiag_cov_weighted": offdiag_cov_w,
        "offdiag_abs_cov_weighted": offdiag_abs_cov_w,
        "cancellation_ratio": cancellation_ratio,
        "all_finite": outputs_finite,
        "sandwich_holds": sandwich_holds,
    }


__all__ = [
    "can_use_triton_fisher_cov",
    "clear_triton_fisher_cov_graph_cache_v80",
    "streamed_fisher_covariance_and_masterhub_cert_v80",
]
