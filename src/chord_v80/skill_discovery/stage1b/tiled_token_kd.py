# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Width-agnostic zero-[N,V] recomputing tiled token KL/RevKL/JSD & token-vs-byte chain decomposition."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.triton_byte_gkd import NUM_BYTE_BUCKETS_V80


def _tile_bounds(n_rows: int, v_size: int, row_tile: int, vocab_tile: int) -> tuple[int, int]:
    r_ch = max(1, min(int(row_tile), max(1, n_rows)))
    v_ch = max(1, min(int(vocab_tile), max(1, v_size - 1) if v_size > 1 else 1))
    return r_ch, v_ch


def _tile_logits_f64(h_r: Tensor, w_v: Tensor, b_v: Tensor | None) -> Tensor:
    # BF16/native Tensor Core GEMM followed by exact FP64 reduction
    z = torch.matmul(h_r.to(dtype=w_v.dtype), w_v.transpose(0, 1)).to(torch.float64)
    if b_v is not None:
        z = z + b_v.to(torch.float64).unsqueeze(0)
    return z


@torch.no_grad()
def _stream_lse_pair_f64(
    h_s: Tensor,
    h_t: Tensor,
    w_s: Tensor,
    w_t: Tensor,
    b_s: Tensor | None,
    b_t: Tensor | None,
    r_ch: int,
    v_ch: int,
) -> tuple[Tensor, Tensor]:
    n_rows, v_size = int(h_s.shape[0]), int(w_s.shape[0])
    dev = h_s.device
    lse_s = torch.empty((n_rows,), dtype=torch.float64, device=dev)
    lse_t = torch.empty((n_rows,), dtype=torch.float64, device=dev)
    for r0 in range(0, n_rows, r_ch):
        r1 = min(n_rows, r0 + r_ch)
        hs_r, ht_r = h_s[r0:r1], h_t[r0:r1]
        ms = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
        es = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        mt = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
        et = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            zs = _tile_logits_f64(hs_r, w_s[v0:v1], None if b_s is None else b_s[v0:v1])
            zt = _tile_logits_f64(ht_r, w_t[v0:v1], None if b_t is None else b_t[v0:v1])
            nms = torch.maximum(ms, zs.amax(dim=-1))
            es = es * torch.exp(ms - nms) + torch.exp(zs - nms.unsqueeze(-1)).sum(dim=-1)
            ms = nms
            nmt = torch.maximum(mt, zt.amax(dim=-1))
            et = et * torch.exp(mt - nmt) + torch.exp(zt - nmt.unsqueeze(-1)).sum(dim=-1)
            mt = nmt
        lse_s[r0:r1] = ms + torch.log(es.clamp_min(1e-300))
        lse_t[r0:r1] = mt + torch.log(et.clamp_min(1e-300))
    return lse_s, lse_t


class _RecomputingTiledTokenKDFn(torch.autograd.Function):
    """Exact width-agnostic tiled Forward-KL / Reverse-KL / JSD with recomputing backward (zero [N,V])."""

    @staticmethod
    def forward(
        ctx: Any,
        h_student: Tensor,
        h_teacher: Tensor,
        w_student: Tensor,
        w_teacher: Tensor,
        b_student: Tensor | None,
        b_teacher: Tensor | None,
        row_mask: Tensor,
        objective: str,
        beta: float,
        normalize_jsd: bool,
        row_tile_size: int,
        vocab_tile_size: int,
    ) -> Tensor:
        n_rows, v_size = int(h_student.shape[0]), int(w_student.shape[0])
        dev = h_student.device
        r_ch, v_ch = _tile_bounds(n_rows, v_size, row_tile_size, vocab_tile_size)
        hs_d, ht_d = h_student.detach(), h_teacher.detach()
        ws_d, wt_d = w_student.detach(), w_teacher.detach()
        bs_d = None if b_student is None else b_student.detach()
        bt_d = None if b_teacher is None else b_teacher.detach()
        m64 = row_mask.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)

        lse_s, lse_t = _stream_lse_pair_f64(hs_d, ht_d, ws_d, wt_d, bs_d, bt_d, r_ch, v_ch)
        row_div = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        row_aux = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        log_b = math.log(max(1e-30, float(beta)))
        log_1mb = math.log(max(1e-30, 1.0 - float(beta)))
        inv_1mb = (1.0 / max(1e-12, 1.0 - float(beta))) if normalize_jsd else 1.0

        for r0 in range(0, n_rows, r_ch):
            r1 = min(n_rows, r0 + r_ch)
            hs_r, ht_r = hs_d[r0:r1], ht_d[r0:r1]
            ls_r, lt_r = lse_s[r0:r1].unsqueeze(-1), lse_t[r0:r1].unsqueeze(-1)
            acc = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
            aux = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
            for v0 in range(0, v_size, v_ch):
                v1 = min(v_size, v0 + v_ch)
                zs = _tile_logits_f64(hs_r, ws_d[v0:v1], None if bs_d is None else bs_d[v0:v1])
                zt = _tile_logits_f64(ht_r, wt_d[v0:v1], None if bt_d is None else bt_d[v0:v1])
                log_q = zs - ls_r
                log_p = zt - lt_r
                if objective == "fwd_kl":
                    acc = acc + (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1)
                elif objective == "rev_kl":
                    acc = acc + (torch.exp(log_q) * (log_q - log_p)).sum(dim=-1)
                else:
                    log_m = torch.logaddexp(log_p + log_b, log_q + log_1mb)
                    d_pm = (torch.exp(log_p) * (log_p - log_m)).sum(dim=-1)
                    d_qm = (torch.exp(log_q) * (log_q - log_m)).sum(dim=-1)
                    acc = acc + (float(beta) * d_pm + (1.0 - float(beta)) * d_qm) * inv_1mb
                    aux = aux + d_qm
            row_div[r0:r1] = acc.clamp_min(0.0)
            row_aux[r0:r1] = acc if objective == "rev_kl" else aux

        m_sum = m64.sum()
        denom = torch.where(m_sum > 0.0, m_sum, torch.ones_like(m_sum))
        loss = torch.where(m_sum > 0.0, (row_div * m64).sum() / denom, torch.zeros_like(m_sum))
        ctx.save_for_backward(hs_d, ht_d, ws_d, wt_d, m64, lse_s, lse_t, row_aux, denom)
        ctx.bs_d = bs_d
        ctx.bt_d = bt_d
        ctx.objective = str(objective)
        ctx.beta = float(beta)
        ctx.normalize_jsd = bool(normalize_jsd)
        ctx.r_ch = int(r_ch)
        ctx.v_ch = int(v_ch)
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        hs_d, ht_d, ws_d, wt_d, m64, lse_s, lse_t, row_aux, denom = ctx.saved_tensors
        bs_d, bt_d = ctx.bs_d, ctx.bt_d
        objective, beta, norm_jsd = ctx.objective, ctx.beta, ctx.normalize_jsd
        r_ch, v_ch = int(ctx.r_ch), int(ctx.v_ch)
        n_rows, v_size = int(hs_d.shape[0]), int(ws_d.shape[0])
        needs_h = bool(ctx.needs_input_grad[0])
        needs_w = bool(ctx.needs_input_grad[2])
        needs_b = (bs_d is not None) and bool(ctx.needs_input_grad[4])
        grad_h = torch.zeros(hs_d.shape, dtype=torch.float64, device=hs_d.device) if needs_h else None
        grad_w = torch.zeros(ws_d.shape, dtype=torch.float64, device=ws_d.device) if needs_w else None
        grad_b = (
            torch.zeros(bs_d.shape, dtype=torch.float64, device=bs_d.device) if (needs_b and bs_d is not None) else None
        )
        log_b = math.log(max(1e-30, beta))
        log_1mb = math.log(max(1e-30, 1.0 - beta))
        jsd_coeff = 1.0 if norm_jsd else (1.0 - beta)

        if needs_h or needs_w or needs_b:
            for r0 in range(0, n_rows, r_ch):
                r1 = min(n_rows, r0 + r_ch)
                hs_r, ht_r = hs_d[r0:r1], ht_d[r0:r1]
                hs_r64 = hs_r.to(torch.float64) if needs_w else None
                ls_r, lt_r = lse_s[r0:r1].unsqueeze(-1), lse_t[r0:r1].unsqueeze(-1)
                aux_r = row_aux[r0:r1].unsqueeze(-1)
                scale = (grad_out.to(torch.float64) * m64[r0:r1] / denom).unsqueeze(-1)
                gh_r = (
                    torch.zeros((r1 - r0, int(hs_d.shape[1])), dtype=torch.float64, device=hs_d.device)
                    if needs_h
                    else None
                )
                for v0 in range(0, v_size, v_ch):
                    v1 = min(v_size, v0 + v_ch)
                    ws_v = ws_d[v0:v1]
                    zs = _tile_logits_f64(hs_r, ws_v, None if bs_d is None else bs_d[v0:v1])
                    zt = _tile_logits_f64(ht_r, wt_d[v0:v1], None if bt_d is None else bt_d[v0:v1])
                    log_q = zs - ls_r
                    log_p = zt - lt_r
                    q_v = torch.exp(log_q)
                    if objective == "fwd_kl":
                        dz = (q_v - torch.exp(log_p)) * scale
                    elif objective == "rev_kl":
                        dz = q_v * (log_q - log_p - aux_r) * scale
                    else:
                        log_m = torch.logaddexp(log_p + log_b, log_q + log_1mb)
                        dz = (jsd_coeff * q_v * (log_q - log_m - aux_r)) * scale
                    if gh_r is not None:
                        gh_r = gh_r + torch.matmul(dz, ws_v.to(torch.float64))
                    if grad_w is not None and hs_r64 is not None:
                        grad_w[v0:v1] = grad_w[v0:v1] + torch.matmul(dz.transpose(0, 1), hs_r64)
                    if grad_b is not None:
                        grad_b[v0:v1] = grad_b[v0:v1] + dz.sum(dim=0)
                if grad_h is not None and gh_r is not None:
                    grad_h[r0:r1] = gh_r

        out_gh = None if grad_h is None else grad_h.to(dtype=hs_d.dtype)
        out_gw = None if grad_w is None else grad_w.to(dtype=ws_d.dtype)
        out_gb = None if (grad_b is None or bs_d is None) else grad_b.to(dtype=bs_d.dtype)
        return (out_gh, None, out_gw, None, out_gb) + (None,) * 7


def tiled_token_kd_loss_v80(
    h_student: Tensor,
    h_teacher: Tensor,
    w_student: Tensor,
    w_teacher: Tensor,
    *,
    b_student: Tensor | None = None,
    b_teacher: Tensor | None = None,
    row_mask: Tensor | None = None,
    objective: str = "rev_kl",
    beta: float = 0.9,
    normalize_jsd: bool = True,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
) -> Tensor:
    """Zero-[N,V] recomputing exact full-vocab token KD loss supporting ``d_teacher != d_student``."""
    if h_student.ndim != 2 or h_teacher.ndim != 2:
        raise ValueError("h_student and h_teacher must be 2D [M, D]")
    if int(h_student.shape[0]) != int(h_teacher.shape[0]):
        raise ValueError(f"Row count mismatch: {h_student.shape[0]} != {h_teacher.shape[0]}")
    if int(w_student.shape[0]) != int(w_teacher.shape[0]):
        raise ValueError(f"Vocabulary mismatch: {w_student.shape[0]} != {w_teacher.shape[0]}")
    if objective not in ("fwd_kl", "rev_kl", "jsd"):
        raise ValueError(f"Unsupported token KD objective: {objective!r}")
    if objective == "jsd" and not (0.0 < float(beta) < 1.0):
        raise ValueError(f"JSD beta must satisfy 0 < beta < 1, got {beta}")
    msk = (
        torch.ones((int(h_student.shape[0]),), dtype=torch.float64, device=h_student.device)
        if row_mask is None
        else row_mask
    )
    return _RecomputingTiledTokenKDFn.apply(
        h_student, h_teacher, w_student, w_teacher, b_student, b_teacher,
        msk, objective, float(beta), bool(normalize_jsd), int(row_tile_size), int(vocab_tile_size),
    )


@torch.no_grad()
def compute_token_vs_byte_chain_decomp_v80(
    h_student: Tensor,
    h_teacher: Tensor,
    w_student: Tensor,
    w_teacher: Tensor,
    bucket_map: Tensor,
    *,
    b_student: Tensor | None = None,
    b_teacher: Tensor | None = None,
    row_mask: Tensor | None = None,
    syntax_class_ids: Tensor | None = None,
    direction: str = "rev_kl",
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
) -> dict[str, Any]:
    """Exact chain-rule decomposition ``D_KL(q||p) = D_KL(Q||P) + sum_k Q_k D_KL(q_|k || p_|k)`` (Astra §8.1)."""
    if direction not in ("rev_kl", "fwd_kl"):
        raise ValueError(f"Unsupported direction: {direction!r}")
    n_rows, v_size = int(h_student.shape[0]), int(w_student.shape[0])
    dev = h_student.device
    r_ch, v_ch = _tile_bounds(n_rows, v_size, row_tile_size, vocab_tile_size)
    bkt = bucket_map.to(device=dev, dtype=torch.int64).clamp(0, NUM_BYTE_BUCKETS_V80 - 1)
    m64 = (
        torch.ones((n_rows,), dtype=torch.float64, device=dev)
        if row_mask is None
        else row_mask.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    )
    lse_s, lse_t = _stream_lse_pair_f64(h_student, h_teacher, w_student, w_teacher, b_student, b_teacher, r_ch, v_ch)

    full_row = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
    q_bkt = torch.zeros((n_rows, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
    p_bkt = torch.zeros((n_rows, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=dev)
    for r0 in range(0, n_rows, r_ch):
        r1 = min(n_rows, r0 + r_ch)
        hs_r, ht_r = h_student[r0:r1], h_teacher[r0:r1]
        ls_r, lt_r = lse_s[r0:r1].unsqueeze(-1), lse_t[r0:r1].unsqueeze(-1)
        acc = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            zs = _tile_logits_f64(hs_r, w_student[v0:v1], None if b_student is None else b_student[v0:v1])
            zt = _tile_logits_f64(ht_r, w_teacher[v0:v1], None if b_teacher is None else b_teacher[v0:v1])
            lq, lp = zs - ls_r, zt - lt_r
            qv, pv = torch.exp(lq), torch.exp(lp)
            idx = bkt[v0:v1].unsqueeze(0).expand(r1 - r0, -1)
            q_bkt[r0:r1].scatter_add_(1, idx, qv)
            p_bkt[r0:r1].scatter_add_(1, idx, pv)
            acc = acc + ((qv * (lq - lp)) if direction == "rev_kl" else (pv * (lp - lq))).sum(dim=-1)
        full_row[r0:r1] = acc.clamp_min(0.0)

    # Exact coarse bucket KL and within-bucket conditional KL
    log_qb = torch.log(q_bkt.clamp_min(1e-300))
    log_pb = torch.log(p_bkt.clamp_min(1e-300))
    if direction == "rev_kl":
        coarse_row = torch.where(q_bkt > 0.0, q_bkt * (log_qb - log_pb), torch.zeros_like(q_bkt)).sum(dim=-1)
    else:
        coarse_row = torch.where(p_bkt > 0.0, p_bkt * (log_pb - log_qb), torch.zeros_like(p_bkt)).sum(dim=-1)
    coarse_row = coarse_row.clamp_min(0.0)

    # Compute conditional within-bucket KL directly by streaming to verify exact chain identity!
    within_row = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
    for r0 in range(0, n_rows, r_ch):
        r1 = min(n_rows, r0 + r_ch)
        hs_r, ht_r = h_student[r0:r1], h_teacher[r0:r1]
        ls_r, lt_r = lse_s[r0:r1].unsqueeze(-1), lse_t[r0:r1].unsqueeze(-1)
        lqb_r, lpb_r = log_qb[r0:r1], log_pb[r0:r1]
        acc_w = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            zs = _tile_logits_f64(hs_r, w_student[v0:v1], None if b_student is None else b_student[v0:v1])
            zt = _tile_logits_f64(ht_r, w_teacher[v0:v1], None if b_teacher is None else b_teacher[v0:v1])
            lq, lp = zs - ls_r, zt - lt_r
            idx = bkt[v0:v1].unsqueeze(0).expand(r1 - r0, -1)
            lq_cond = lq - lqb_r.gather(1, idx)
            lp_cond = lp - lpb_r.gather(1, idx)
            if direction == "rev_kl":
                acc_w = acc_w + (torch.exp(lq) * (lq_cond - lp_cond)).sum(dim=-1)
            else:
                acc_w = acc_w + (torch.exp(lp) * (lp_cond - lq_cond)).sum(dim=-1)
        within_row[r0:r1] = acc_w.clamp_min(0.0)

    id_err = (full_row - (coarse_row + within_row)).abs() * (m64 > 0.0).to(torch.float64)
    m_sum = m64.sum()
    denom = torch.where(m_sum > 0.0, m_sum, torch.ones_like(m_sum))
    full_mean = torch.where(m_sum > 0.0, (full_row * m64).sum() / denom, torch.zeros_like(m_sum))
    coarse_mean = torch.where(m_sum > 0.0, (coarse_row * m64).sum() / denom, torch.zeros_like(m_sum))
    within_mean = torch.where(m_sum > 0.0, (within_row * m64).sum() / denom, torch.zeros_like(m_sum))
    safe_f = torch.where(full_mean > 0.0, full_mean, torch.ones_like(full_mean))
    f_hidden = torch.where(full_mean > 0.0, (within_mean / safe_f).clamp(0.0, 1.0), torch.zeros_like(full_mean))

    per_class: dict[int, dict[str, Tensor]] = {}
    if syntax_class_ids is not None:
        cid = syntax_class_ids.to(device=dev, dtype=torch.int64)
        for cls_idx in range(5):
            cm = m64 * (cid == cls_idx).to(torch.float64)
            cs = cm.sum()
            cd = torch.where(cs > 0.0, cs, torch.ones_like(cs))
            cf = torch.where(cs > 0.0, (full_row * cm).sum() / cd, torch.zeros_like(cs))
            cw = torch.where(cs > 0.0, (within_row * cm).sum() / cd, torch.zeros_like(cs))
            csf = torch.where(cf > 0.0, cf, torch.ones_like(cf))
            per_class[cls_idx] = {
                "weight_sum": cs,
                "full_kl": cf,
                "within_kl": cw,
                "hidden_tail_frac": torch.where(cf > 0.0, (cw / csf).clamp(0.0, 1.0), torch.zeros_like(cf)),
            }

    err_max = id_err.amax() if n_rows > 0 else torch.zeros((), dtype=torch.float64, device=dev)
    err_ok = (err_max <= 1e-12) if n_rows > 0 else torch.ones((), dtype=torch.bool, device=dev)
    return {
        "direction": direction,
        "full_kl_mean": full_mean,
        "coarse_kl_mean": coarse_mean,
        "within_tail_kl_mean": within_mean,
        "hidden_tail_frac": f_hidden,
        "chain_identity_err_max": err_max,
        "per_class": per_class,
        "ok": torch.isfinite(full_mean) & torch.isfinite(within_mean) & err_ok,
    }
