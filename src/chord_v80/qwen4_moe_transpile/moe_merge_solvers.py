# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Per-slot CV ridge, stratified spherical Lloyd clustering, Sinkhorn neuron alignment & shared absorption."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

__all__ = (
    "absorb_shared_down_residual_v80",
    "batched_pcg_spd_solve_f64_v80",
    "batched_pcg_spd_solve_v80",
    "batched_slot_ridge_f64_v80",
    "batched_spd_solve_f64_v80",
    "cluster_spherical_lloyd_v80",
    "dequantize_w8_per_row_v80",
    "merge_logical_experts_coactivation_v80",
    "quantize_w8_per_row_v80",
    "sinkhorn_neuron_align_avg_v80",
)


@torch.no_grad()
def quantize_w8_per_row_v80(weight: Tensor, *, row_chunk_size: int = 16_384) -> tuple[Tensor, Tensor]:
    """Symmetric signed-INT8 quantization with one BF16 scale per output row (row-chunked for bounded memory)."""
    if weight.ndim < 2 or weight.numel() == 0:
        raise ValueError("weight must be non-empty tensor with ndim >= 2")
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")
    orig_shape, in_dim = weight.shape, int(weight.shape[-1])
    flat = weight.reshape(-1, in_dim)
    n_rows = int(flat.shape[0])
    codes = torch.empty(flat.shape, device=weight.device, dtype=torch.int8)
    scales = torch.empty((n_rows,), device=weight.device, dtype=torch.bfloat16)
    for r0 in range(0, n_rows, row_chunk_size):
        r1 = min(n_rows, r0 + row_chunk_size)
        w32 = flat[r0:r1].to(torch.float32)
        s_bf16 = (w32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1.0e-12).to(torch.bfloat16)
        codes[r0:r1] = torch.round(w32 / s_bf16.to(torch.float32)).clamp(-127.0, 127.0).to(torch.int8)
        scales[r0:r1] = s_bf16.squeeze(-1)
    return codes.reshape(orig_shape), scales.reshape(orig_shape[:-1])


def dequantize_w8_per_row_v80(codes: Tensor, scales_bf16: Tensor, *, dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Dequantize per-row signed INT8 codes + BF16 scales back to execution dtype."""
    if codes.dtype != torch.int8 or codes.ndim < 2 or scales_bf16.shape != codes.shape[:-1]:
        raise ValueError("Expected int8 codes [..., out, in] and matching scales [..., out]")
    return (codes.to(torch.float32) * scales_bf16.to(device=codes.device, dtype=torch.float32).unsqueeze(-1)).to(dtype)


def batched_spd_solve_f64_v80(a_spd: Tensor, rhs: Tensor) -> Tensor:
    """Pure-PyTorch batched Cholesky SPD solver in FP64: ``a_spd [B, N, N], rhs [B, N, K] -> [B, N, K]``."""
    bsz, n, dev = int(a_spd.shape[0]), int(a_spd.shape[1]), a_spd.device
    a_sym = 0.5 * (a_spd + a_spd.transpose(-1, -2))
    l_mat = torch.zeros((bsz, n, n), device=dev, dtype=torch.float64)
    for j in range(n):
        prev = (l_mat[:, j, :j] * l_mat[:, j, :j]).sum(dim=-1) if j > 0 else 0.0
        ljj = torch.sqrt((a_sym[:, j, j] - prev).clamp_min(1.0e-30))
        l_mat[:, j, j] = ljj
        if j + 1 < n:
            corr = torch.bmm(l_mat[:, j + 1 :, :j], l_mat[:, j, :j].unsqueeze(-1)).squeeze(-1) if j > 0 else 0.0
            l_mat[:, j + 1 :, j] = (a_sym[:, j + 1 :, j] - corr) / ljj.unsqueeze(-1)
    y_vec = rhs.clone()
    for j in range(n):
        sub = torch.bmm(l_mat[:, j : j + 1, :j], y_vec[:, :j, :]).squeeze(1) if j > 0 else 0.0
        y_vec[:, j, :] = (y_vec[:, j, :] - sub) / l_mat[:, j, j].unsqueeze(-1)
    x_vec = y_vec.clone()
    for j in range(n - 1, -1, -1):
        sub = torch.bmm(l_mat[:, j + 1 :, j].unsqueeze(1), x_vec[:, j + 1 :, :]).squeeze(1) if j + 1 < n else 0.0
        x_vec[:, j, :] = (x_vec[:, j, :] - sub) / l_mat[:, j, j].unsqueeze(-1)
    return x_vec


def batched_pcg_spd_solve_v80(
    a_spd: Tensor,
    rhs: Tensor,
    *,
    steps: int = 24,
    dtype: torch.dtype = torch.float64,
    x_init: Tensor | None = None,
) -> Tensor:
    """Pure-PyTorch batched Jacobi-Preconditioned CG (FP32 CV / FP64 refit; O(1) depth, 0 ``torch.linalg``)."""
    eps = 1.0e-12 if dtype == torch.float32 else 1.0e-30
    a_t, rhs_t = a_spd.to(dtype), rhs.to(dtype)
    a_sym = 0.5 * (a_t + a_t.transpose(-1, -2))
    inv_d = 1.0 / a_sym.diagonal(dim1=-2, dim2=-1).clamp_min(eps).unsqueeze(-1)
    if x_init is not None:
        x_cg = x_init.to(dtype).clone()
        r_vec = rhs_t - torch.bmm(a_sym, x_cg)
    else:
        x_cg = torch.zeros_like(rhs_t, dtype=dtype)
        r_vec = rhs_t.clone()
    z_vec = inv_d * r_vec
    p_vec = z_vec.clone()
    rz = (r_vec * z_vec).sum(dim=1, keepdim=True)
    for _ in range(steps):
        ap = torch.bmm(a_sym, p_vec)
        denom = (p_vec * ap).sum(dim=1, keepdim=True)
        alpha = torch.where(denom > eps, rz / denom.clamp_min(eps), 0.0)
        x_cg = x_cg + alpha * p_vec
        r_vec = r_vec - alpha * ap
        z_vec = inv_d * r_vec
        rz_new = (r_vec * z_vec).sum(dim=1, keepdim=True)
        beta = torch.where(rz > eps, rz_new / rz.clamp_min(eps), 0.0)
        p_vec = z_vec + beta * p_vec
        rz = rz_new
    return x_cg


def batched_pcg_spd_solve_f64_v80(a_spd: Tensor, rhs: Tensor, *, steps: int = 24) -> Tensor:
    """Pure-PyTorch batched Jacobi-Preconditioned CG in FP64 (O(1) kernel depth, 0 ``torch.linalg``, FakeCUDA pure)."""
    return batched_pcg_spd_solve_v80(a_spd, rhs, steps=steps, dtype=torch.float64)


@torch.no_grad()
def _precompute_slot_gram_f32_v80(phi_c: Tensor, y_c: Tensor, d0_c: Tensor) -> tuple[bool, Tensor, Tensor, Tensor]:
    """Precompute FP32 primal/dual Gram & RHS once per candidate for warm-started CV ridge sweeps."""
    n_tok, f_dim, dev = int(phi_c.shape[1]), int(phi_c.shape[2]), phi_c.device
    resid = y_c - torch.bmm(phi_c, d0_c)
    if n_tok <= f_dim:
        return (
            True,
            torch.bmm(phi_c, phi_c.transpose(1, 2)),
            resid,
            torch.eye(n_tok, device=dev, dtype=torch.float32).unsqueeze(0),
        )
    return (
        False,
        torch.bmm(phi_c.transpose(1, 2), phi_c),
        torch.bmm(phi_c.transpose(1, 2), resid),
        torch.eye(f_dim, device=dev, dtype=torch.float32).unsqueeze(0),
    )


@torch.no_grad()
def _step_slot_ridge_f32_v80(
    phi_c: Tensor,
    d0_c: Tensor,
    is_dual: bool,
    gram_base: Tensor,
    rhs_base: Tensor,
    eye_f32: Tensor,
    lam_c: Tensor,
    x_init: Tensor | None,
    *,
    steps: int = 16,
) -> tuple[Tensor, Tensor]:
    """One warm-started FP32 CV ridge step reusing precomputed Gram & RHS (0 redundant matmuls)."""
    lam_v = lam_c.to(device=phi_c.device, dtype=torch.float32).clamp_min(1.0e-5).view(-1, 1, 1)
    sol = batched_pcg_spd_solve_v80(
        gram_base + lam_v * eye_f32, rhs_base, steps=steps, dtype=torch.float32, x_init=x_init
    )
    delta = torch.bmm(phi_c.transpose(1, 2), sol) if is_dual else sol
    return d0_c + delta, sol


@torch.no_grad()
def batched_slot_ridge_f64_v80(phi_c: Tensor, y_c: Tensor, d0_c: Tensor, lam_c: Tensor) -> Tensor:
    """Batched per-slot ridge ``[C, N, f], [C, N, d], [C, f, d], [C] -> [C, f, d]`` (pure-tensor FP64)."""
    n_tok, f_dim, dev = int(phi_c.shape[1]), int(phi_c.shape[2]), phi_c.device
    x64, y64, d0 = phi_c.to(torch.float64), y_c.to(torch.float64), d0_c.to(torch.float64)
    lam_v = lam_c.to(device=dev, dtype=torch.float64).clamp_min(1.0e-12).view(-1, 1, 1)
    resid = y64 - torch.bmm(x64, d0)
    if n_tok <= f_dim:
        eye = torch.eye(n_tok, device=dev, dtype=torch.float64).unsqueeze(0)
        sol = batched_pcg_spd_solve_f64_v80(torch.bmm(x64, x64.transpose(1, 2)) + lam_v * eye, resid)
        return d0 + torch.bmm(x64.transpose(1, 2), sol)
    eye = torch.eye(f_dim, device=dev, dtype=torch.float64).unsqueeze(0)
    gram = torch.bmm(x64.transpose(1, 2), x64) + lam_v * eye
    return d0 + batched_pcg_spd_solve_f64_v80(gram, torch.bmm(x64.transpose(1, 2), resid))


@torch.no_grad()
def cluster_spherical_lloyd_v80(
    gate_up_proj: Tensor, down_proj: Tensor, x32: Tensor, mass: Tensor, num_physical: int
) -> tuple[Tensor, Tensor]:
    """Stratified 64-token functional sketch + farthest seeding + 8-step spherical Lloyd (100% FakeCUDA pure)."""
    e_log, n_tok, d_model, dev = int(gate_up_proj.shape[0]), int(x32.shape[0]), int(x32.shape[1]), x32.device
    n_sk = min(n_tok, 64)
    sk_idx = torch.linspace(0, n_tok - 1, n_sk, device=dev).to(torch.int64)
    x_sk = x32.index_select(0, sk_idx)
    out_sk = torch.empty((e_log, n_sk * d_model), device=dev, dtype=torch.float32)
    for e0 in range(0, e_log, 16):
        e1 = min(e_log, e0 + 16)
        gu_c, dn_c = gate_up_proj[e0:e1].to(dev, torch.float32), down_proj[e0:e1].to(dev, torch.float32)
        g_sk, u_sk = torch.einsum("sd,efd->esf", x_sk, gu_c).chunk(2, dim=-1)
        out_sk[e0:e1] = torch.einsum("esf,edf->esd", F.silu(g_sk) * u_sk, dn_c).reshape(e1 - e0, -1)
    out_n = F.normalize(out_sk, p=2.0, dim=-1, eps=1.0e-8)
    idx_e, first_rep = torch.arange(e_log, device=dev, dtype=torch.int64), mass.argmax(dim=0, keepdim=True)
    rep_list, chosen, sim_mat = [first_rep], idx_e == first_rep, out_n @ out_n.transpose(0, 1)
    max_sim = sim_mat.index_select(1, first_rep).squeeze(1)
    for _ in range(1, num_physical):
        nxt = torch.where(chosen, -1.0, (1.0 - max_sim).clamp_min(0.0) * (mass + 1.0e-6)).argmax(dim=0, keepdim=True)
        rep_list.append(nxt)
        chosen = chosen | (idx_e == nxt)
        max_sim = torch.maximum(max_sim, sim_mat.index_select(1, nxt).squeeze(1))
    rep_t = torch.cat(rep_list, dim=0)
    cents = out_n.index_select(0, rep_t).clone()
    w_e = mass + 1.0e-6
    for _ in range(8):
        amap = (out_n @ cents.transpose(0, 1)).argmax(dim=-1)
        amap.scatter_(0, rep_t, torch.arange(num_physical, device=dev, dtype=torch.int64))
        c_sum = torch.zeros_like(cents)
        c_sum.index_add_(0, amap, out_n * w_e.unsqueeze(-1))
        cents = F.normalize(c_sum, p=2.0, dim=-1, eps=1.0e-8)
    sim_c = out_n @ cents.transpose(0, 1)
    amap = sim_c.argmax(dim=-1)
    amap.scatter_(0, rep_t, torch.arange(num_physical, device=dev, dtype=torch.int64))
    c_grid = torch.arange(num_physical, device=dev, dtype=torch.int64).unsqueeze(0)
    med_t = torch.where(amap.unsqueeze(1) == c_grid, sim_c, -2.0).argmax(dim=0)
    return amap, med_t


@torch.no_grad()
def sinkhorn_neuron_align_avg_v80(
    gate_up_proj: Tensor, down_proj: Tensor, alias_map: Tensor, rep_t: Tensor, mass: Tensor
) -> tuple[Tensor, Tensor]:
    """Pure-tensor 3-step log-Sinkhorn neuron-aligned cluster average (chunked over 8 experts, low peak VRAM)."""
    e_log, two_f, d_m = int(gate_up_proj.shape[0]), int(gate_up_proj.shape[1]), int(gate_up_proj.shape[2])
    f_dim, n_phys, dev = two_f // 2, int(rep_t.shape[0]), gate_up_proj.device
    gu_acc = torch.zeros((n_phys, two_f, d_m), device=dev, dtype=torch.float32)
    dn_acc = torch.zeros((n_phys, d_m, f_dim), device=dev, dtype=torch.float32)
    w_acc, w_e = torch.zeros((n_phys,), device=dev, dtype=torch.float32), mass + 1.0e-6
    for e0 in range(0, e_log, 8):
        e1 = min(e_log, e0 + 8)
        b_cnt, c_ids = e1 - e0, alias_map[e0:e1]
        r_ids = rep_t.index_select(0, c_ids)
        gu_e, dn_e = gate_up_proj[e0:e1].to(dev, torch.float32), down_proj[e0:e1].to(dev, torch.float32)
        gu_r = gate_up_proj.index_select(0, r_ids).to(dev, torch.float32)
        dn_r = down_proj.index_select(0, r_ids).to(dev, torch.float32)
        g_e, u_e = gu_e.chunk(2, dim=1)
        g_r, u_r = gu_r.chunk(2, dim=1)
        n_r = torch.sqrt(g_r.square().sum(-1) + u_r.square().sum(-1) + dn_r.square().sum(-2) + 1.0e-12)
        n_e = torch.sqrt(g_e.square().sum(-1) + u_e.square().sum(-1) + dn_e.square().sum(-2) + 1.0e-12)
        sim = (
            torch.bmm(g_r, g_e.transpose(1, 2))
            + torch.bmm(u_r, u_e.transpose(1, 2))
            + torch.bmm(dn_r.transpose(1, 2), dn_e)
        ) / (n_r.unsqueeze(-1) * n_e.unsqueeze(-2))
        lp = sim * 20.0
        for _ in range(3):
            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
            lp = lp - torch.logsumexp(lp, dim=-2, keepdim=True)
        perm = lp.argmax(dim=-1)
        p_d = perm.unsqueeze(-1).expand(b_cnt, f_dim, d_m)
        wb = w_e[e0:e1]
        gu_acc.index_add_(0, c_ids, torch.cat([g_e.gather(1, p_d), u_e.gather(1, p_d)], dim=1) * wb.view(b_cnt, 1, 1))
        dn_acc.index_add_(0, c_ids, dn_e.gather(2, perm.unsqueeze(1).expand(b_cnt, d_m, f_dim)) * wb.view(b_cnt, 1, 1))
        w_acc.index_add_(0, c_ids, wb)
        del gu_e, dn_e, gu_r, dn_r, g_e, u_e, g_r, u_r, sim, lp, perm, p_d
    inv_w = (1.0 / w_acc.clamp_min(1.0e-12)).view(n_phys, 1, 1)
    gu_out = (gu_acc * inv_w).to(gate_up_proj.dtype)
    del gu_acc
    dn_out = (dn_acc * inv_w).to(down_proj.dtype)
    del dn_acc
    return gu_out, dn_out


@torch.no_grad()
def _resolve_sqrt_token_weights_v80(token_weights: Tensor | None, n_tok: int, dev: torch.device) -> Tensor | None:
    """Validate and mean-normalize optional 1D token weights ``[N]`` -> ``sqrt(w_norm)`` (FakeCUDA-pure)."""
    if token_weights is None:
        return None
    w = token_weights.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    if int(w.shape[0]) != n_tok:
        raise ValueError(f"token_weights length {int(w.shape[0])} != n_tok {n_tok}")
    w_pos = w.clamp_min(1.0e-6)
    return torch.sqrt(w_pos / w_pos.mean().clamp_min(1.0e-12))


@torch.no_grad()
def absorb_shared_down_residual_v80(
    calib_x: Tensor,
    residual_target: Tensor,
    shared_gate_weight: Tensor,
    shared_gate_up_weight: Tensor,
    shared_down_weight: Tensor,
    *,
    token_weights: Tensor | None = None,
) -> dict[str, Any]:
    """Fail-closed closed-form shared_down residual absorption (CV-gated, 0 extra params/FLOPs, FakeCUDA pure)."""
    if calib_x.ndim != 2 or residual_target.shape != calib_x.shape:
        raise ValueError("calib_x and residual_target must be matching 2D [N, d]")
    n_tok, dev = int(calib_x.shape[0]), calib_x.device
    sw = _resolve_sqrt_token_weights_v80(token_weights, n_tok, dev)
    x32, r32 = calib_x.to(torch.float32), residual_target.to(device=dev, dtype=torch.float32)
    sg, su = F.linear(x32, shared_gate_up_weight.to(dev, torch.float32)).chunk(2, dim=-1)
    phi_sh = torch.sigmoid(F.linear(x32, shared_gate_weight.to(dev, torch.float32))) * (F.silu(sg) * su)
    if sw is not None:
        phi_sh = phi_sh * sw.unsqueeze(-1)
        r32 = r32 * sw.unsqueeze(-1)
    f_sh, d_m = int(phi_sh.shape[1]), int(calib_x.shape[1])
    z0_f32 = torch.zeros((1, f_sh, d_m), device=dev, dtype=torch.float32)
    z0_f64 = torch.zeros((f_sh, d_m), device=dev, dtype=torch.float64)
    n_tr, has_val = ((n_tok * 3) // 4, True) if n_tok >= 8 else (n_tok, False)
    base_val = r32[n_tr:].square().sum() if has_val else r32.square().sum()
    best_val = base_val
    best_lam_all = torch.zeros((), device=dev, dtype=torch.float64)
    tr_s, tr_all = phi_sh[:n_tr].square().sum().to(torch.float64), phi_sh.square().sum().to(torch.float64)
    d_tr_den, d_all_den = float(max(1, min(n_tr, f_sh))), float(max(1, min(n_tok, f_sh)))
    phi_tr_b, r_tr_b = phi_sh[:n_tr].unsqueeze(0), r32[:n_tr].unsqueeze(0)
    is_dual, g_tr, rhs_tr, eye_tr = _precompute_slot_gram_f32_v80(phi_tr_b, r_tr_b, z0_f32)
    sol_ws: Tensor | None = None
    for mult in (16.0, 4.0, 1.0, 0.25):
        lam_s = (tr_s * (mult / d_tr_den)).clamp_min(1.0e-5)
        d_tr_b, sol_ws = _step_slot_ridge_f32_v80(
            phi_tr_b, z0_f32, is_dual, g_tr, rhs_tr, eye_tr, lam_s.unsqueeze(0), sol_ws
        )
        d_tr = d_tr_b.squeeze(0)
        v_err = (phi_sh[n_tr:] @ d_tr - r32[n_tr:]).square().sum() if has_val else (phi_sh @ d_tr - r32).square().sum()
        lam_all = (tr_all * (mult / d_all_den)).clamp_min(1.0e-5) if has_val else lam_s
        imp = v_err < best_val
        best_val = torch.where(imp, v_err, best_val)
        best_lam_all = torch.where(imp, lam_all, best_lam_all)
    accepted_t = best_val < base_val
    d_refit = batched_slot_ridge_f64_v80(
        phi_sh.unsqueeze(0), r32.unsqueeze(0), z0_f64.unsqueeze(0), best_lam_all.clamp_min(1.0e-5).unsqueeze(0)
    ).squeeze(0)
    best_delta = torch.where(accepted_t, d_refit, z0_f64)
    new_w = (shared_down_weight.to(dev, torch.float64) + best_delta.transpose(0, 1)).to(shared_down_weight.dtype)
    is_f = is_fake(best_val)
    return {
        "shared_down_weight": new_w,
        "accepted": accepted_t if is_f else bool(accepted_t.item()),
        "val_err_before": base_val if is_f else float(base_val.item()),
        "val_err_after": best_val if is_f else float(best_val.item()),
    }


@torch.no_grad()
def merge_logical_experts_coactivation_v80(
    gate_up_proj: Tensor,
    down_proj: Tensor,
    calib_x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    *,
    num_physical: int,
    ridge_lambda: float = 1.0e-2,
    quantize_w8: bool = True,
    token_weights: Tensor | None = None,
) -> dict[str, Any]:
    """Coactivation-aware functional expert merging (spherical Lloyd + Sinkhorn align + per-slot CV ridge)."""
    if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
        raise ValueError("Expected gate_up_proj [E_log, 2*f, d] and down_proj [E_log, d, f]")
    e_log, two_f, d_model = int(gate_up_proj.shape[0]), int(gate_up_proj.shape[1]), int(gate_up_proj.shape[2])
    f_dim = two_f // 2
    if two_f != 2 * f_dim or down_proj.shape != (e_log, d_model, f_dim):
        raise ValueError("Incompatible expert gate_up_proj / down_proj dimensions")
    if not (0 < num_physical <= e_log):
        raise ValueError(f"num_physical ({num_physical}) must lie in [1, {e_log}]")
    n_tok = int(calib_x.shape[0])
    if calib_x.shape != (n_tok, d_model) or topk_ids.shape[0] != n_tok or topk_weights.shape != topk_ids.shape:
        raise ValueError("Incompatible calib_x / topk_ids / topk_weights shapes")
    if ridge_lambda <= 0.0 or not math.isfinite(float(ridge_lambda)):
        raise ValueError("ridge_lambda must be finite > 0")
    dev, x32 = calib_x.device, calib_x.to(torch.float32)
    sw = _resolve_sqrt_token_weights_v80(token_weights, n_tok, dev)
    ids, w_tok = topk_ids.to(device=dev, dtype=torch.int64), topk_weights.to(device=dev, dtype=torch.float32)

    mass = torch.zeros((e_log,), device=dev, dtype=torch.float32)
    w_mass = w_tok * sw.square().unsqueeze(-1) if sw is not None else w_tok
    mass.scatter_add_(0, ids.reshape(-1), w_mass.reshape(-1))
    alias_map, rep_t = cluster_spherical_lloyd_v80(gate_up_proj, down_proj, x32, mass, num_physical)
    gu_aln, dn_aln = sinkhorn_neuron_align_avg_v80(gate_up_proj, down_proj, alias_map, rep_t, mass)

    k_top = int(ids.shape[1])
    w_out_all = torch.empty((n_tok, k_top, d_model), device=dev, dtype=torch.float32)
    for t0 in range(0, n_tok, 16):
        t1 = min(n_tok, t0 + 16)
        xc1 = x32[t0:t1].unsqueeze(1)
        for k_i in range(k_top):
            e_i = ids[t0:t1, k_i]
            gu_i = gate_up_proj.index_select(0, e_i).to(dev, torch.float32)
            dn_i = down_proj.index_select(0, e_i).to(dev, torch.float32)
            gi, ui = torch.bmm(xc1, gu_i.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            out_i = torch.bmm((F.silu(gi) * ui).unsqueeze(1), dn_i.transpose(1, 2)).squeeze(1)
            w_out_all[t0:t1, k_i] = w_tok[t0:t1, k_i : k_i + 1] * out_i
    y_teacher = w_out_all.sum(dim=1)
    phys_ids = alias_map.index_select(0, ids.reshape(-1)).reshape(n_tok, k_top)
    beta = torch.zeros((n_tok, num_physical), device=dev, dtype=torch.float32)
    beta.scatter_add_(1, phys_ids, w_tok)

    n_tr, has_val = ((n_tok * 3) // 4, True) if n_tok >= 8 else (n_tok, False)
    y_student = torch.zeros((n_tok, d_model), device=dev, dtype=torch.float32)
    mults = (20.0, 4.0, 1.0, 0.25)
    lam_val = float(ridge_lambda)
    # Fast FP32 warm-started CV grid search -> deferred single exact Ozaki FP64 refit per winning slot!
    for c0 in range(0, num_physical, 8):
        c1 = min(num_physical, c0 + 8)
        ch = c1 - c0
        slot_ids = torch.arange(c0, c1, device=dev, dtype=torch.int64).view(ch, 1, 1)
        y_slot = ((phys_ids.unsqueeze(0) == slot_ids).to(torch.float32).unsqueeze(-1) * w_out_all.unsqueeze(0)).sum(
            dim=2
        )
        if sw is not None:
            y_slot = y_slot * sw.view(1, n_tok, 1)
        b_sl = beta[:, c0:c1].transpose(0, 1).unsqueeze(-1)
        if sw is not None:
            b_sl = b_sl * sw.view(1, n_tok, 1)
        gu_m_sl = gate_up_proj.index_select(0, rep_t[c0:c1]).detach()
        dn_m_sl = down_proj.index_select(0, rep_t[c0:c1]).detach()
        gu_a_sl, dn_a_sl = gu_aln[c0:c1].clone(), dn_aln[c0:c1].clone()
        best_err = torch.full((ch,), float("inf"), device=dev, dtype=torch.float32)
        best_gu = gu_m_sl.clone()
        best_d0 = torch.zeros((ch, f_dim, d_model), device=dev, dtype=torch.float32)
        best_phi = torch.zeros((ch, n_tok, f_dim), device=dev, dtype=torch.float32)
        best_lam_all = torch.zeros((ch,), device=dev, dtype=torch.float64)
        zero_lam = torch.zeros((ch,), device=dev, dtype=torch.float64)
        for g_cand, d_cand in ((gu_m_sl, dn_m_sl), (gu_a_sl, dn_a_sl)):
            if quantize_w8:
                gq_c, gs_c = quantize_w8_per_row_v80(g_cand)
                g_eff = dequantize_w8_per_row_v80(gq_c, gs_c, dtype=torch.float32)
            else:
                g_eff = g_cand.to(torch.float32)
            ga, ua = torch.einsum("nd,cfd->cnf", x32, g_eff).chunk(2, dim=-1)
            phi_c = (F.silu(ga) * ua) * b_sl
            d0_raw = d_cand.to(torch.float32).transpose(1, 2)
            yp_tr = torch.bmm(phi_c[:, :n_tr, :], d0_raw)
            alpha = (yp_tr * y_slot[:, :n_tr, :]).sum(dim=(1, 2)) / yp_tr.square().sum(dim=(1, 2)).clamp_min(1.0e-12)
            d0_s = d0_raw * alpha.clamp(0.0, 2.0).view(ch, 1, 1)
            tr_tr = phi_c[:, :n_tr, :].square().sum(dim=(1, 2)).to(torch.float64)
            tr_all = phi_c.square().sum(dim=(1, 2)).to(torch.float64)
            d_tr_den, d_all_den = float(max(1, min(n_tr, f_dim))), float(max(1, min(n_tok, f_dim)))
            base_lam_c = torch.full((ch,), lam_val, device=dev, dtype=torch.float64)
            phi_tr, y_tr = phi_c[:, :n_tr, :], y_slot[:, :n_tr, :]
            is_dual, g_tr, rhs_tr, eye_tr = _precompute_slot_gram_f32_v80(phi_tr, y_tr, d0_s)
            cand_lams: list[tuple[Tensor | None, Tensor | None]] = (
                [(None, None)] + [(tr_tr * (m / d_tr_den), tr_all * (m / d_all_den)) for m in mults]
                if has_val
                else [(base_lam_c, base_lam_c)]
            )
            sol_ws: Tensor | None = None
            for l_tr, l_all in cand_lams:
                if l_tr is None:
                    d_fit_tr = d0_s
                else:
                    d_fit_tr, sol_ws = _step_slot_ridge_f32_v80(
                        phi_tr, d0_s, is_dual, g_tr, rhs_tr, eye_tr, l_tr, sol_ws
                    )
                if has_val:
                    ev = (torch.bmm(phi_c[:, n_tr:, :], d_fit_tr) - y_slot[:, n_tr:, :]).square().sum(dim=(1, 2))
                else:
                    ev = (torch.bmm(phi_c, d_fit_tr) - y_slot).square().sum(dim=(1, 2))
                cand_lam_fin = zero_lam if l_all is None else l_all.clamp_min(1.0e-5)
                imp = ev < best_err
                imp3 = imp.view(ch, 1, 1)
                best_err = torch.where(imp, ev, best_err)
                best_gu = torch.where(imp3, g_cand, best_gu)
                best_d0 = torch.where(imp3, d0_s, best_d0)
                best_phi = torch.where(imp3, phi_c, best_phi)
                best_lam_all = torch.where(imp, cand_lam_fin, best_lam_all)
                del d_fit_tr, ev, imp, imp3
            del phi_c, g_tr, rhs_tr, eye_tr, sol_ws
        # Single exact Ozaki FP64 refit on the CV-winning (candidate, lambda) per slot.
        d_refit = batched_slot_ridge_f64_v80(best_phi, y_slot, best_d0, best_lam_all.clamp_min(1.0e-5))
        best_dn = (
            torch.where((best_lam_all > 0.0).view(ch, 1, 1), d_refit, best_d0.to(torch.float64))
            .transpose(1, 2)
            .to(dn_m_sl.dtype)
        )
        del best_d0, best_phi, best_lam_all, d_refit
        gu_aln[c0:c1], dn_aln[c0:c1] = best_gu, best_dn
        if quantize_w8:
            gq_b, gs_b = quantize_w8_per_row_v80(best_gu)
            dq_b, ds_b = quantize_w8_per_row_v80(best_dn)
            ge_b = dequantize_w8_per_row_v80(gq_b, gs_b, dtype=torch.float32)
            de_b = dequantize_w8_per_row_v80(dq_b, ds_b, dtype=torch.float32)
        else:
            ge_b, de_b = best_gu.to(torch.float32), best_dn.to(torch.float32)
        ga_b, ua_b = torch.einsum("nd,cfd->ncf", x32, ge_b).chunk(2, dim=-1)
        y_student = y_student + torch.einsum("ncf,cdf->nd", (F.silu(ga_b) * ua_b) * beta[:, c0:c1].unsqueeze(-1), de_b)
        del gu_m_sl, dn_m_sl, gu_a_sl, dn_a_sl, best_gu, best_dn, y_slot, ge_b, de_b, ga_b, ua_b
    phys_gu, phys_dn_comp = gu_aln, dn_aln
    del w_out_all
    gu_q, gu_s = quantize_w8_per_row_v80(phys_gu) if quantize_w8 else (None, None)
    dn_q, dn_s = quantize_w8_per_row_v80(phys_dn_comp) if quantize_w8 else (None, None)
    rel_l2_t = (y_student - y_teacher).square().sum().sqrt() / y_teacher.square().sum().sqrt().clamp_min(1.0e-12)
    val_rel_t = (
        (y_student[n_tr:] - y_teacher[n_tr:]).square().sum().sqrt()
        / y_teacher[n_tr:].square().sum().sqrt().clamp_min(1.0e-12)
        if has_val
        else rel_l2_t
    )
    max_act_t, is_f = (beta > 0.0).sum(dim=-1).amax(), is_fake(rel_l2_t)
    alias_out = alias_map.to(torch.uint8 if num_physical <= 256 else torch.int32)
    return {
        "alias_map": alias_out,
        "representative_ids": rep_t,
        "physical_gate_up": phys_gu,
        "physical_down": phys_dn_comp,
        "gate_up_w8": gu_q,
        "gate_up_scales": gu_s,
        "down_w8": dn_q,
        "down_scales": dn_s,
        "rel_routed_l2_error": rel_l2_t if is_f else float(rel_l2_t.item()),
        "val_rel_routed_l2_error": val_rel_t if is_f else float(val_rel_t.item()),
        "max_physical_active": max_act_t if is_f else int(max_act_t.item()),
    }
