# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Logical-256 router-preserving MoE merging, coactivation certs, pure-PyTorch ridge & Lagrange dual."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.moe_merge_solvers import (
    absorb_shared_down_residual_v80,
    batched_spd_solve_f64_v80,
    dequantize_w8_per_row_v80,
    merge_logical_experts_coactivation_v80,
    quantize_w8_per_row_v80,
)

__all__ = [
    "Logical256AliasedMoEV80",
    "MixedW8RoutedMoELayerV80",
    "absorb_shared_down_residual_v80",
    "certify_coactivation_variance_v80",
    "certify_router_margin_stability_v80",
    "closed_form_down_proj_ridge_v80",
    "dequantize_w8_per_row_v80",
    "merge_logical_experts_coactivation_v80",
    "merge_moe_layer_coactivation_v80",
    "quantize_w8_per_row_v80",
    "solve_lagrange_dual_allocation_v80",
    "solve_lagrange_dual_slot_allocation_v80",
]


def _pure_torch_spd_solve_f64_v80(a_spd: Tensor, rhs: Tensor) -> Tensor:
    """Pure-PyTorch Cholesky SPD solver in FP64 (GPU-native, zero external linear-algebra ops)."""
    return batched_spd_solve_f64_v80(a_spd.unsqueeze(0), rhs.unsqueeze(0)).squeeze(0)


@torch.no_grad()
def certify_coactivation_variance_v80(
    topk_ids: Tensor,
    topk_weights: Tensor,
    alias_map: Tensor,
    logical_outputs: Tensor,
    physical_outputs: Tensor,
    *,
    num_physical: int,
) -> dict[str, Any]:
    """Verify Lean #60 ``coactivationVariance`` & ``coactivationBound`` on a token batch."""
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_ids and topk_weights must be matching 2D [N, K]")
    n_tok, k_top, d_model = int(topk_ids.shape[0]), int(topk_ids.shape[1]), int(logical_outputs.shape[-1])
    if logical_outputs.shape != (n_tok, k_top, d_model) or physical_outputs.shape != (n_tok, num_physical, d_model):
        raise ValueError("Incompatible logical_outputs [N, K, d] or physical_outputs [N, E, d]")
    dev = topk_ids.device
    phys_ids = alias_map.to(device=dev, dtype=torch.int64).index_select(0, topk_ids.reshape(-1)).reshape(n_tok, k_top)
    w64, y64 = topk_weights.to(device=dev, dtype=torch.float64), logical_outputs.to(device=dev, dtype=torch.float64)
    yhat64 = physical_outputs.to(device=dev, dtype=torch.float64)
    beta = torch.zeros((n_tok, num_physical), device=dev, dtype=torch.float64)
    beta.scatter_add_(1, phys_ids, w64)
    num_mu = torch.zeros((n_tok, num_physical, d_model), device=dev, dtype=torch.float64)
    num_mu.scatter_add_(1, phys_ids.unsqueeze(-1).expand(n_tok, k_top, d_model), w64.unsqueeze(-1) * y64)
    mu = torch.where((beta > 0.0).unsqueeze(-1), num_mu / beta.clamp_min(1.0e-300).unsqueeze(-1), 0.0)
    g_idx = phys_ids.unsqueeze(-1).expand(n_tok, k_top, d_model)
    yhat_r, mu_r = yhat64.gather(1, g_idx), mu.gather(1, g_idx)
    lhs_total = (w64 * (y64 - yhat_r).square().sum(dim=-1)).sum(dim=-1)
    agg_err = (beta * (mu - yhat64).square().sum(dim=-1)).sum(dim=-1)
    within_var = (w64 * (y64 - mu_r).square().sum(dim=-1)).sum(dim=-1)
    routed_diff_sq = (beta.unsqueeze(-1) * (mu - yhat64)).sum(dim=1).square().sum(dim=-1)
    return {
        "decomposition_max_gap": float((lhs_total - (agg_err + within_var)).abs().amax().item()),
        "jensen_min_margin": float((agg_err - routed_diff_sq).amin().item()),
        "mean_total_distortion": float(lhs_total.mean().item()),
        "mean_within_cluster_variance": float(within_var.mean().item()),
        "mean_routed_error_sq": float(routed_diff_sq.mean().item()),
        "max_physical_active": int((beta > 0.0).sum(dim=-1).amax().item()),
        "mass_conservation_gap": float((beta.sum(dim=-1) - w64.sum(dim=-1)).abs().amax().item()),
    }


@torch.no_grad()
def certify_router_margin_stability_v80(
    teacher_logits: Tensor, student_logits: Tensor, *, top_k: int = 8
) -> dict[str, Any]:
    """Verify Lean #60 ``routerMarginStable``: 8th-vs-9th teacher margin > 2 * ||s' - s||_inf preserves support."""
    if teacher_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher_logits and student_logits must be matching 2D [N, E_logical]")
    if int(teacher_logits.shape[1]) <= top_k or top_k <= 0:
        raise ValueError("E_logical must exceed top_k > 0")
    t64, s64 = teacher_logits.to(torch.float64), student_logits.to(torch.float64)
    t_top = torch.topk(t64, k=top_k + 1, dim=-1, largest=True, sorted=True)
    margin, delta = t_top.values[:, top_k - 1] - t_top.values[:, top_k], (s64 - t64).abs().amax(dim=-1)
    certified = margin > 2.0 * delta
    t_set = torch.sort(t_top.indices[:, :top_k], dim=-1).values
    s_set = torch.sort(torch.topk(s64, k=top_k, dim=-1, largest=True, sorted=False).indices, dim=-1).values
    exact_match = (t_set == s_set).all(dim=-1)
    return {
        "certified_fraction": float(certified.to(torch.float64).mean().item()),
        "exact_support_match_fraction": float(exact_match.to(torch.float64).mean().item()),
        "certified_implies_match": bool((~certified | exact_match).all().item()),
        "min_margin": float(margin.amin().item()),
        "max_delta": float(delta.amax().item()),
    }


@torch.no_grad()
def closed_form_down_proj_ridge_v80(
    features: Tensor,
    target_out: Tensor,
    baseline_down: Tensor,
    *,
    ridge_lambda: float = 1.0e-3,
    token_weights: Tensor | None = None,
) -> Tensor:
    """Closed-form joint down-proj ridge ``D* = D_0 + X_w^T (X_w X_w^T + lam I)^-1 (Y_w - X_w D_0)`` (pure PyTorch)."""
    if features.ndim != 2 or target_out.ndim != 2 or baseline_down.ndim != 2:
        raise ValueError("features [N, F], target_out [N, d], baseline_down [F, d] must be 2D")
    n_tok, n_feat, d_model = int(features.shape[0]), int(features.shape[1]), int(target_out.shape[1])
    if int(target_out.shape[0]) != n_tok or baseline_down.shape != (n_feat, d_model):
        raise ValueError("Incompatible shapes for closed_form_down_proj_ridge_v80")
    if ridge_lambda <= 0.0 or not math.isfinite(float(ridge_lambda)):
        raise ValueError("ridge_lambda must be finite > 0")
    dev, lam = features.device, float(ridge_lambda)
    x64, y64 = features.to(torch.float64), target_out.to(device=dev, dtype=torch.float64)
    if token_weights is not None:
        sw = torch.sqrt(token_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)).unsqueeze(-1)
        x64, y64 = x64 * sw, y64 * sw
    if n_tok <= n_feat:
        resid = y64.clone()
        for f0 in range(0, n_feat, 4096):
            f1 = min(n_feat, f0 + 4096)
            resid = resid - x64[:, f0:f1] @ baseline_down[f0:f1].to(device=dev, dtype=torch.float64)
        gram = x64 @ x64.transpose(0, 1) + lam * torch.eye(n_tok, device=dev, dtype=torch.float64)
        dual_sol = _pure_torch_spd_solve_f64_v80(gram, resid)
        out = torch.empty_like(baseline_down, device=dev)
        for f0 in range(0, n_feat, 4096):
            f1 = min(n_feat, f0 + 4096)
            d0_c = baseline_down[f0:f1].to(device=dev, dtype=torch.float64)
            out[f0:f1] = (d0_c + x64[:, f0:f1].transpose(0, 1) @ dual_sol).to(baseline_down.dtype)
        return out
    d0 = baseline_down.to(device=dev, dtype=torch.float64)
    resid = y64 - x64 @ d0
    gram = x64.transpose(0, 1) @ x64 + lam * torch.eye(n_feat, device=dev, dtype=torch.float64)
    return (d0 + _pure_torch_spd_solve_f64_v80(gram, x64.transpose(0, 1) @ resid)).to(baseline_down.dtype)


def solve_lagrange_dual_slot_allocation_v80(
    layer_losses: list[dict[int, float]],
    *,
    total_slot_budget: int,
    min_slots_per_layer: int = 8,
    exact_budget: bool = True,
) -> dict[str, Any]:
    """Exact non-uniform slot allocation DP + Lean #60 ``dual`` Lagrange optimality certificate."""
    n_layers = len(layer_losses)
    if n_layers == 0 or total_slot_budget < n_layers * min_slots_per_layer:
        raise ValueError("Invalid layer_losses or infeasible total_slot_budget")
    choices: list[list[tuple[int, float]]] = []
    for idx, curve in enumerate(layer_losses):
        valid = sorted((int(e), float(v)) for e, v in curve.items() if int(e) >= min_slots_per_layer)
        if not valid:
            raise ValueError(f"Layer {idx} has no feasible slot choices >= {min_slots_per_layer}")
        choices.append(valid)
    dp: dict[int, float] = {0: 0.0}
    back: list[dict[int, tuple[int, int]]] = []
    for layer_opts in choices:
        nxt: dict[int, float] = {}
        bt: dict[int, tuple[int, int]] = {}
        for prev_b, prev_l in dp.items():
            for e_cnt, l_val in layer_opts:
                nb = prev_b + e_cnt
                if nb <= total_slot_budget and (nb not in nxt or prev_l + l_val < nxt[nb]):
                    nxt[nb], bt[nb] = prev_l + l_val, (prev_b, e_cnt)
        if not nxt:
            raise ValueError("No feasible allocation exists within total_slot_budget")
        dp = nxt
        back.append(bt)
    if exact_budget:
        if total_slot_budget not in dp:
            raise ValueError(f"No exact-budget allocation hits total_slot_budget={total_slot_budget}")
        best_b = total_slot_budget
    else:
        best_b = min(dp, key=lambda b: (dp[b], b))
    total_loss, alloc, cur_b = dp[best_b], [0] * n_layers, best_b
    for i in range(n_layers - 1, -1, -1):
        cur_b, alloc[i] = back[i][cur_b]
    p_lo = -float("inf") if exact_budget else 0.0
    p_hi = 0.0 if (not exact_budget and best_b < total_slot_budget) else float("inf")
    for i, layer_opts in enumerate(choices):
        xi, li = alloc[i], layer_losses[i][alloc[i]]
        for ej, lj in layer_opts:
            if ej > xi:
                p_lo = max(p_lo, (li - lj) / float(ej - xi))
            elif ej < xi:
                p_hi = min(p_hi, (lj - li) / float(xi - ej))
    dual_certified = p_lo <= p_hi + 1.0e-12
    if dual_certified and math.isfinite(p_lo) and math.isfinite(p_hi):
        dual_price = 0.5 * (p_lo + p_hi)
    elif math.isfinite(p_lo):
        dual_price = max(0.0, p_lo) if not exact_budget else p_lo
    else:
        dual_price = min(0.0, p_hi) if math.isfinite(p_hi) else 0.0
    used = sum(alloc)
    d_iv = [p_lo if math.isfinite(p_lo) else None, p_hi if math.isfinite(p_hi) else None]
    return {
        "slot_allocation": alloc,
        "used_slots": used,
        "exact_budget_met": used == total_slot_budget,
        "total_loss": total_loss,
        "dual_price": dual_price,
        "dual_interval": d_iv,
        "dual_certified": dual_certified,
    }


class _W8AliasedRoutedBankFnV80(torch.autograd.Function):
    """Memory-bounded frozen-W8 routed bank autograd: saves ONLY `[N, d]`/`[N, K]` (<< 1 MB/layer vs 3.23 GB!)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x2d: Tensor,
        top_w_dt: Tensor,
        phys_ids: Tensor,
        gate_up_w8: Tensor,
        gate_up_scales: Tensor,
        down_w8: Tensor,
        down_scales: Tensor,
        chunk_size: int,
    ) -> Tensor:
        ctx.chunk_size = int(chunk_size)
        ctx.frozen_bank = (gate_up_w8, gate_up_scales, down_w8, down_scales)
        ctx.save_for_backward(x2d, top_w_dt, phys_ids)
        gu_w = dequantize_w8_per_row_v80(gate_up_w8, gate_up_scales, dtype=x2d.dtype)
        dn_w = dequantize_w8_per_row_v80(down_w8, down_scales, dtype=x2d.dtype)
        n_tok, d_model, top_k = int(x2d.shape[0]), int(x2d.shape[1]), int(phys_ids.shape[1])
        out = torch.empty((n_tok, d_model), device=x2d.device, dtype=x2d.dtype)
        for s in range(0, n_tok, ctx.chunk_size):
            e = min(n_tok, s + ctx.chunk_size)
            xc1, pc, wc = x2d[s:e].unsqueeze(1), phys_ids[s:e], top_w_dt[s:e]
            rc = torch.zeros((e - s, d_model), device=x2d.device, dtype=x2d.dtype)
            for k_i in range(top_k):
                p_i = pc[:, k_i]
                gi, ui = torch.bmm(xc1, gu_w.index_select(0, p_i).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                out_i = torch.bmm((F.silu(gi) * ui).unsqueeze(1), dn_w.index_select(0, p_i).transpose(1, 2)).squeeze(1)
                rc = rc + wc[:, k_i : k_i + 1] * out_i
            out[s:e] = rc
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        x2d, top_w_dt, phys_ids = ctx.saved_tensors
        gate_up_w8, gate_up_scales, down_w8, down_scales = ctx.frozen_bank
        dt = x2d.dtype
        gu_w = dequantize_w8_per_row_v80(gate_up_w8, gate_up_scales, dtype=dt)
        dn_w = dequantize_w8_per_row_v80(down_w8, down_scales, dtype=dt)
        n_tok, top_k = int(x2d.shape[0]), int(phys_ids.shape[1])
        grad_x, grad_w, go = torch.zeros_like(x2d), torch.zeros_like(top_w_dt), grad_out.to(dt)
        for s in range(0, n_tok, ctx.chunk_size):
            e = min(n_tok, s + ctx.chunk_size)
            xc1, pc, wc, goc = x2d[s:e].unsqueeze(1), phys_ids[s:e], top_w_dt[s:e], go[s:e]
            gx_c = torch.zeros_like(x2d[s:e])
            for k_i in range(top_k):
                p_i = pc[:, k_i]
                gu_i, dn_i = gu_w.index_select(0, p_i), dn_w.index_select(0, p_i)
                gi, ui = torch.bmm(xc1, gu_i.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                g_acc = gi.to(torch.float64 if dt == torch.float64 else torch.float32)
                sig_a = torch.sigmoid(g_acc)
                silu_g = (g_acc * sig_a).to(dt)
                out_i = torch.bmm((silu_g * ui).unsqueeze(1), dn_i.transpose(1, 2)).squeeze(1)
                grad_w[s:e, k_i] = (goc * out_i).sum(dim=-1)
                g_phi = torch.bmm((goc * wc[:, k_i : k_i + 1]).unsqueeze(1), dn_i).squeeze(1)
                dsilu = (sig_a * (1.0 + g_acc * (1.0 - sig_a))).to(dt)
                g_gu = torch.cat([g_phi * ui * dsilu, g_phi * silu_g], dim=-1)
                gx_c = gx_c + torch.bmm(g_gu.unsqueeze(1), gu_i).squeeze(1)
            grad_x[s:e] = gx_c
        return grad_x, grad_w, None, None, None, None, None, None


class Logical256AliasedMoEV80(nn.Module):
    """Exact Qwen4 Option C MoE layer: untouched BF16 256-way router + aliased W8 physical bank + shared expert."""

    def __init__(
        self,
        d_model: int,
        num_logical: int,
        num_physical: int,
        intermediate_size: int,
        *,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        token_chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if num_logical < top_k or num_physical <= 0 or num_physical > num_logical or top_k <= 0:
            raise ValueError("Invalid MoE expert counts or top_k")
        self.d_model, self.num_logical, self.num_physical = d_model, num_logical, num_physical
        self.f_dim, self.top_k, self.norm_topk_prob = intermediate_size, top_k, norm_topk_prob
        self.token_chunk_size = max(1, int(token_chunk_size))
        self.router = nn.Linear(d_model, num_logical, bias=False, dtype=dtype)
        self.shared_gate = nn.Linear(d_model, 1, bias=False, dtype=dtype)
        self.shared_gate_up = nn.Linear(d_model, 2 * intermediate_size, bias=False, dtype=dtype)
        self.shared_down = nn.Linear(intermediate_size, d_model, bias=False, dtype=dtype)
        alias_dt = torch.uint8 if num_physical <= 256 else torch.int32
        bufs = (
            ("alias_map", (torch.arange(num_logical, dtype=torch.int64) % num_physical).to(alias_dt)),
            ("gate_up_w8", torch.zeros((num_physical, 2 * intermediate_size, d_model), dtype=torch.int8)),
            ("gate_up_scales", torch.ones((num_physical, 2 * intermediate_size), dtype=torch.bfloat16)),
            ("down_w8", torch.zeros((num_physical, d_model, intermediate_size), dtype=torch.int8)),
            ("down_scales", torch.ones((num_physical, d_model), dtype=torch.bfloat16)),
        )
        for nm, t_buf in bufs:
            self.register_buffer(nm, t_buf, persistent=True)

    @torch.no_grad()
    def load_merged_experts(
        self, alias_map: Tensor, gate_up_w8: Tensor, gate_up_scales: Tensor, down_w8: Tensor, down_scales: Tensor
    ) -> None:
        for dst, src in (
            (self.alias_map, alias_map),
            (self.gate_up_w8, gate_up_w8),
            (self.gate_up_scales, gate_up_scales),
            (self.down_w8, down_w8),
            (self.down_scales, down_scales),
        ):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    def forward(self, x: Tensor, *, token_chunk_size: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Execute logical-256 routing + chunked top-k gathered physical bank + shared expert (FakeCUDA pure)."""
        if x.ndim != 3 or int(x.shape[2]) != self.d_model or x.numel() == 0:
            raise ValueError(f"Expected non-empty x [B, T, {self.d_model}], got {tuple(x.shape)}")
        chunk = self.token_chunk_size if token_chunk_size is None else int(token_chunk_size)
        if chunk <= 0:
            raise ValueError("token_chunk_size must be positive")
        bsz, seq_len, _ = x.shape
        n_tok, x2d = bsz * seq_len, x.reshape(bsz * seq_len, self.d_model)
        top_w, top_ids = torch.topk(
            F.softmax(self.router(x2d).to(torch.float32), dim=-1), k=self.top_k, dim=-1, sorted=True
        )
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        top_w_dt = top_w.to(x.dtype)
        phys_ids = self.alias_map.to(torch.int64).index_select(0, top_ids.reshape(-1)).reshape(n_tok, self.top_k)
        beta = torch.zeros((n_tok, self.num_physical), device=x.device, dtype=x.dtype)
        beta.scatter_add_(1, phys_ids, top_w_dt)
        routed = _W8AliasedRoutedBankFnV80.apply(
            x2d, top_w_dt, phys_ids, self.gate_up_w8, self.gate_up_scales, self.down_w8, self.down_scales, chunk
        )
        s_chunks: list[Tensor] = []
        for s in range(0, n_tok, 1024):
            xc = x2d[s : min(n_tok, s + 1024)]
            sg, su = self.shared_gate_up(xc).chunk(2, dim=-1)
            s_gate = torch.sigmoid(self.shared_gate(xc).to(torch.float32)).to(x.dtype)
            s_chunks.append(s_gate * self.shared_down(F.silu(sg) * su))
        shared_all = s_chunks[0] if len(s_chunks) == 1 else torch.cat(s_chunks, dim=0)
        out = (routed + shared_all).reshape(bsz, seq_len, self.d_model)
        return out, top_ids.reshape(bsz, seq_len, self.top_k), beta.reshape(bsz, seq_len, self.num_physical)


MixedW8RoutedMoELayerV80 = Logical256AliasedMoEV80
solve_lagrange_dual_allocation_v80 = solve_lagrange_dual_slot_allocation_v80


@torch.no_grad()
def merge_moe_layer_coactivation_v80(
    gate_up_proj: Tensor,
    down_proj: Tensor,
    calib_x: Tensor,
    *,
    num_physical: int,
    router_weight: Tensor | None = None,
    topk_ids: Tensor | None = None,
    topk_weights: Tensor | None = None,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    shared_gate_weight: Tensor | None = None,
    shared_gate_up_weight: Tensor | None = None,
    shared_down_weight: Tensor | None = None,
    ridge_lambda: float = 1.0e-2,
    absorb_shared_residual: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """High-level MoE layer merger returning a router-preserving ``MixedW8RoutedMoELayerV80`` + Lean #60 certs."""
    if router_weight is None:
        raise ValueError("router_weight is required to construct MixedW8RoutedMoELayerV80")
    e_log, two_f, d_model = int(gate_up_proj.shape[0]), int(gate_up_proj.shape[1]), int(gate_up_proj.shape[2])
    f_dim, dev = two_f // 2, calib_x.device
    teacher_logits = calib_x.to(torch.float32) @ router_weight.to(device=dev, dtype=torch.float32).transpose(0, 1)
    if topk_ids is None or topk_weights is None:
        topk_weights, topk_ids = torch.topk(F.softmax(teacher_logits, dim=-1), k=top_k, dim=-1, sorted=True)
        if norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    else:
        top_k = int(topk_ids.shape[1])
    rep = merge_logical_experts_coactivation_v80(
        gate_up_proj,
        down_proj,
        calib_x,
        topk_ids,
        topk_weights,
        num_physical=num_physical,
        ridge_lambda=ridge_lambda,
        quantize_w8=True,
    )
    layer = MixedW8RoutedMoELayerV80(
        d_model, e_log, num_physical, f_dim, top_k=top_k, norm_topk_prob=norm_topk_prob, dtype=dtype
    ).to(device=dev)
    layer.load_merged_experts(
        *(rep[k] for k in ("alias_map", "gate_up_w8", "gate_up_scales", "down_w8", "down_scales"))
    )
    for nm, src_w in (
        ("router", router_weight),
        ("shared_gate", shared_gate_weight),
        ("shared_gate_up", shared_gate_up_weight),
        ("shared_down", shared_down_weight),
    ):
        if src_w is not None:
            getattr(layer, nm).weight.copy_(src_w.to(device=dev, dtype=dtype))
    x32, log_outs = calib_x.to(torch.float32), []
    for ki in range(top_k):
        ei = topk_ids[:, ki].to(torch.int64)
        gu_i = gate_up_proj.index_select(0, ei).to(dev, torch.float32)
        dn_i = down_proj.index_select(0, ei).to(dev, torch.float32)
        gi, ui = torch.bmm(x32.unsqueeze(1), gu_i.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        log_outs.append(torch.bmm((F.silu(gi) * ui).unsqueeze(1), dn_i.transpose(1, 2)).squeeze(1))
    gu_p = dequantize_w8_per_row_v80(layer.gate_up_w8, layer.gate_up_scales, dtype=torch.float32)
    dn_p = dequantize_w8_per_row_v80(layer.down_w8, layer.down_scales, dtype=torch.float32)
    gp_all, up_all = torch.einsum("nd,cfd->ncf", x32, gu_p).chunk(2, dim=-1)
    physical_outputs = torch.einsum("ncf,cdf->ncd", F.silu(gp_all) * up_all, dn_p)
    shared_abs: dict[str, Any] | None = None
    if (
        absorb_shared_residual
        and shared_gate_weight is not None
        and shared_gate_up_weight is not None
        and shared_down_weight is not None
    ):
        w_t32 = topk_weights.to(dev, torch.float32)
        y_t = (w_t32.unsqueeze(-1) * torch.stack(log_outs, dim=1)).sum(dim=1)
        pids = layer.alias_map.to(torch.int64).index_select(0, topk_ids.reshape(-1)).reshape(x32.shape[0], top_k)
        y_s = (w_t32.unsqueeze(-1) * physical_outputs.gather(1, pids.unsqueeze(-1).expand(-1, -1, d_model))).sum(dim=1)
        shared_abs = absorb_shared_down_residual_v80(
            calib_x, y_t - y_s, shared_gate_weight, shared_gate_up_weight, layer.shared_down.weight
        )
        layer.shared_down.weight.copy_(shared_abs["shared_down_weight"].to(device=dev, dtype=dtype))
    coact_cert = certify_coactivation_variance_v80(
        topk_ids,
        topk_weights,
        layer.alias_map,
        torch.stack(log_outs, dim=1),
        physical_outputs,
        num_physical=num_physical,
    )
    margin_cert = certify_router_margin_stability_v80(
        teacher_logits, layer.router(calib_x.to(dtype=dtype)).to(torch.float32), top_k=top_k
    )
    return {
        "layer": layer,
        "alias_map": layer.alias_map,
        "merge_report": rep,
        "coactivation_cert": coact_cert,
        "router_margin_cert": margin_cert,
        "shared_absorption": shared_abs,
    }
