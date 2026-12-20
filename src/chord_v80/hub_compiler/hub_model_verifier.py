# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Neural ``HubModel`` stages with exact analytic Fréchet Jacobians, forward-only mode & layer-slice verifier.

Fixes B12 (exact ``DeltaStageV80`` state-update differential & ``ReadKVStageV80`` self-key Jacobian),
B25 (propagates ``jacobi_svd_f64`` convergence flags), B26 (device-native RNG), B27/B28 (forward-only
path skipping unused ``[B, T, D, D]`` Jacobians), and N03 (strict ``v1 - v0 < vocab_size`` tile contract).
For exact Lean Module #47 ``EX01``–``EX12`` algebraic semantics, see ``lean_hub_model.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub_compiler.lean_hub_model import verify_lean_ex12_cancellation_witnesses_v80
from chord_v80.hub_compiler.triton_fisher_cov import streamed_fisher_covariance_and_masterhub_cert_v80
from chord_v80.hub_compiler.triton_fisher_src import is_fake_mode_active_v80
from chord_v80.numerics.jacobi import jacobi_svd_f64


@dataclass(frozen=True)
class DeltaStageV80:
    """Rank-``p`` Householder / DeltaProduct recurrent stage ``delta(p, heads, dk, dv)``."""

    p_rank: int
    n_heads: int
    d_k: int
    d_v: int
    w_q: Tensor  # [H*dk, D]
    w_k: Tensor  # [p*H*dk, D]
    w_v: Tensor  # [p*H*dv, D]
    w_o: Tensor  # [D, H*dv]
    decay_logit: Tensor  # [H]
    beta_logit: Tensor  # [p, H]
    residual_scale: float = 0.25

    def forward_only(self, x: Tensor) -> Tensor:
        """Forward-only recurrence (ZERO ``[B, T, D, D]`` Jacobian allocations, B27/B28)."""
        y, _ = self.forward_with_jacobian(x, compute_jacobian=False)
        return y

    def forward_with_jacobian(self, x: Tensor, *, compute_jacobian: bool = True) -> tuple[Tensor, Tensor | None]:
        """Compute ``y [B, T, D]`` and exact analytic Fréchet Jacobian ``dy_t/dx_t`` (B12)."""
        x64 = x.to(torch.float64)
        bsz, seq_len, d_m = x64.shape
        h, dk, dv, p = self.n_heads, self.d_k, self.d_v, self.p_rank
        dev = x64.device

        wq = self.w_q.to(device=dev, dtype=torch.float64)
        wk = self.w_k.to(device=dev, dtype=torch.float64)
        wv = self.w_v.to(device=dev, dtype=torch.float64)
        wo = self.w_o.to(device=dev, dtype=torch.float64)
        g = torch.sigmoid(self.decay_logit.to(device=dev, dtype=torch.float64)).view(1, h, 1, 1)
        betas = 1.5 * torch.sigmoid(self.beta_logit.to(device=dev, dtype=torch.float64))

        q_all = (x64 @ wq.t()).view(bsz, seq_len, h, dk)
        k_all = (x64 @ wk.t()).view(bsz, seq_len, p, h, dk)
        v_all = (x64 @ wv.t()).view(bsz, seq_len, p, h, dv)

        state = torch.zeros((bsz, h, dv, dk), dtype=torch.float64, device=dev)
        outs: list[Tensor] = []
        jacs: list[Tensor] = []
        eye_d = torch.eye(d_m, dtype=torch.float64, device=dev).view(1, d_m, d_m)
        scale = float(self.residual_scale)

        if compute_jacobian:
            wq_h = wq.view(h, dk, d_m)
            wk_ph = wk.view(p, h, dk, d_m)
            wv_ph = wv.view(p, h, dv, d_m)
            wo_h = wo.view(d_m, h, dv)

        for t in range(seq_len):
            state = g * state
            d_state = (
                torch.zeros((bsz, h, dv, dk, d_m), dtype=torch.float64, device=dev)
                if compute_jacobian
                else None
            )
            for r in range(p):
                kr = k_all[:, t, r]  # [B, H, dk]
                kr_len = kr.norm(dim=-1, keepdim=True)
                inv_len = 1.0 / kr_len.clamp_min(1e-6)
                kr_norm = kr * inv_len
                vr = v_all[:, t, r]  # [B, H, dv]
                br = betas[r].view(1, h, 1, 1)
                sk = torch.einsum("bhvk,bhk->bhv", state, kr_norm)
                delta_v = vr - sk
                if compute_jacobian and d_state is not None:
                    # Exact d(kr_norm)/dx_t = (1/||kr||)*(I - kr_norm kr_norm^T) W_{k,r} when ||kr|| > 1e-6
                    active_n = (kr_len > 1e-6).to(torch.float64).unsqueeze(-1)
                    wk_r = wk_ph[r].unsqueeze(0)  # [1, H, dk, D]
                    proj_k = torch.einsum("bhk,bhkd->bhd", kr_norm, wk_r)
                    dk_dx = inv_len.unsqueeze(-1) * (
                        wk_r - active_n * torch.einsum("bhk,bhd->bhkd", kr_norm, proj_k)
                    )
                    # d(delta_v)/dx_t = W_{v,r} - (d_state @ kr_norm) - (state @ dk_dx)
                    ds_k = torch.einsum("bhvkd,bhk->bhvd", d_state, kr_norm)
                    s_dk = torch.einsum("bhvk,bhkd->bhvd", state, dk_dx)
                    ddv = wv_ph[r].unsqueeze(0) - ds_k - s_dk
                    br5 = betas[r].view(1, h, 1, 1, 1)
                    d_state = d_state + br5 * (
                        torch.einsum("bhvd,bhk->bhvkd", ddv, kr_norm)
                        + torch.einsum("bhv,bhkd->bhvkd", delta_v, dk_dx)
                    )
                state = state + br * torch.einsum("bhv,bhk->bhvk", delta_v, kr_norm)
            qt = q_all[:, t]
            yt_h = torch.einsum("bhvk,bhk->bhv", state, qt).reshape(bsz, h * dv)
            yt = x64[:, t] + scale * (yt_h @ wo.t())
            outs.append(yt)

            if compute_jacobian and d_state is not None:
                # Exact dy_t/dx_t = I + scale * W_o @ (S_t W_q + dS_t[x_t] q_t)
                sq_term = torch.einsum("bhvk,hkd->bhvd", state, wq_h)
                dsq_term = torch.einsum("bhvkd,bhk->bhvd", d_state, qt)
                j_t = eye_d + scale * torch.einsum("ohv,bhvd->bod", wo_h, sq_term + dsq_term)
                jacs.append(j_t)

        return torch.stack(outs, dim=1), (torch.stack(jacs, dim=1) if compute_jacobian else None)


@dataclass(frozen=True)
class ReadKVStageV80:
    """Causal attention stage supporting exact ``full`` and grouped-paged ``dyadic`` retrieval."""

    path: str  # "full" or "dyadic"
    w_q: Tensor  # [D, D]
    w_k: Tensor  # [D, D]
    w_v: Tensor  # [D, D]
    w_o: Tensor  # [D, D]
    local_window: int = 8
    sink_tokens: int = 2
    page_size: int = 4
    residual_scale: float = 0.25

    def forward_only(self, x: Tensor) -> Tensor:
        """Forward-only causal attention (ZERO ``[B, T, D, D]`` Jacobian allocations, B27/B28)."""
        y, _ = self.forward_with_jacobian(x, compute_jacobian=False)
        return y

    def forward_with_jacobian(self, x: Tensor, *, compute_jacobian: bool = True) -> tuple[Tensor, Tensor | None]:
        """Compute ``y [B, T, D]`` and exact analytic Fréchet Jacobian ``dy_t/dx_t`` incl. self-key (B12)."""
        x64 = x.to(torch.float64)
        bsz, seq_len, d_m = x64.shape
        dev = x64.device
        wq = self.w_q.to(device=dev, dtype=torch.float64)
        wk = self.w_k.to(device=dev, dtype=torch.float64)
        wv = self.w_v.to(device=dev, dtype=torch.float64)
        wo = self.w_o.to(device=dev, dtype=torch.float64)
        inv_sqrt_d = 1.0 / math.sqrt(float(d_m))
        scale = float(self.residual_scale)

        q = x64 @ wq.t()
        k = x64 @ wk.t()
        v = x64 @ wv.t()

        outs: list[Tensor] = []
        jacs: list[Tensor] = []
        eye_d = torch.eye(d_m, dtype=torch.float64, device=dev).view(1, d_m, d_m)

        for t in range(seq_len):
            qt = q[:, t]
            if self.path == "full" or t < (self.local_window + self.sink_tokens + self.page_size):
                k_eff = k[:, : t + 1]
                v_eff = v[:, : t + 1]
                counts = torch.ones((t + 1,), dtype=torch.float64, device=dev)
            else:
                local_start = max(self.sink_tokens, t + 1 - self.local_window)
                k_parts = [k[:, : self.sink_tokens]]
                v_parts = [v[:, : self.sink_tokens]]
                c_parts = [torch.ones((self.sink_tokens,), dtype=torch.float64, device=dev)]
                rem_len = local_start - self.sink_tokens
                pos = self.sink_tokens
                width = max(2, int(self.page_size))
                while pos < local_start:
                    end = min(local_start, pos + width)
                    k_parts.append(k[:, pos:end].mean(dim=1, keepdim=True))
                    v_parts.append(v[:, pos:end].mean(dim=1, keepdim=True))
                    c_parts.append(torch.full((1,), float(end - pos), dtype=torch.float64, device=dev))
                    pos = end
                    if rem_len > 2 * width:
                        width = min(width * 2, local_start - pos) if pos < local_start else width
                k_parts.append(k[:, local_start : t + 1])
                v_parts.append(v[:, local_start : t + 1])
                c_parts.append(torch.ones((t + 1 - local_start,), dtype=torch.float64, device=dev))
                k_eff = torch.cat(k_parts, dim=1)
                v_eff = torch.cat(v_parts, dim=1)
                counts = torch.cat(c_parts, dim=0)

            logits = torch.einsum("bd,bld->bl", qt, k_eff) * inv_sqrt_d + torch.log(counts).unsqueeze(0)
            attn = torch.softmax(logits, dim=-1)
            ctx = torch.einsum("bl,bld->bd", attn, v_eff)
            yt = x64[:, t] + scale * (ctx @ wo.t())
            outs.append(yt)

            if compute_jacobian:
                mu_k = torch.einsum("bl,bld->bd", attn, k_eff)
                dk_c = k_eff - mu_k.unsqueeze(1)
                dv_c = v_eff - ctx.unsqueeze(1)
                dctx_dq = inv_sqrt_d * torch.einsum("bl,blv,blk->bvk", attn, dv_c, dk_c)
                p_self = attn[:, -1].view(bsz, 1, 1)
                # B12: include exact self-key term (p_self / sqrt(d)) * (v_t - ctx) (q_t^T W_k)
                dv_self = v_eff[:, -1] - ctx  # [B, D]
                qt_wk = qt @ wk  # [B, D]
                self_key_term = inv_sqrt_d * p_self * torch.einsum("bv,bd->bvd", dv_self, qt_wk)
                j_t = eye_d + scale * (
                    torch.einsum("ov,bvk,kd->bod", wo, dctx_dq, wq)
                    + torch.einsum("ov,bvd->bod", wo, self_key_term)
                    + p_self * (wo @ wv).unsqueeze(0)
                )
                jacs.append(j_t)

        return torch.stack(outs, dim=1), (torch.stack(jacs, dim=1) if compute_jacobian else None)


@dataclass(frozen=True)
class FeatureStageV80:
    """SwiGLU (``square=False``) or Clamped-ReLU² (``square=True``) residual feature stage."""

    w_up: Tensor  # [W, D]
    w_down: Tensor  # [D, W]
    w_gate: Tensor | None = None  # [W, D]
    square: bool = False
    clamp_val: float = 16.0
    residual_scale: float = 0.25

    def forward_only(self, x: Tensor) -> Tensor:
        y, _ = self.forward_with_jacobian(x, compute_jacobian=False)
        return y

    def forward_with_jacobian(self, x: Tensor, *, compute_jacobian: bool = True) -> tuple[Tensor, Tensor | None]:
        """Compute ``y [B, T, D]`` and exact analytic Fréchet Jacobian ``J [B, T, D, D]`` in FP64."""
        x64 = x.to(torch.float64)
        d_m = int(x64.shape[-1])
        dev = x64.device
        wu = self.w_up.to(device=dev, dtype=torch.float64)
        wd = self.w_down.to(device=dev, dtype=torch.float64)
        scale = float(self.residual_scale)
        u = x64 @ wu.t()

        if self.square:
            c_lim = float(self.clamp_val)
            clamped = u.clamp(min=0.0, max=c_lim)
            y = x64 + scale * (clamped.square() @ wd.t())
            if not compute_jacobian:
                return y, None
            eye_d = torch.eye(d_m, dtype=torch.float64, device=dev).view(1, 1, d_m, d_m)
            dact_du = 2.0 * clamped * ((u > 0.0) & (u < c_lim)).to(torch.float64)
            return y, eye_d + scale * torch.einsum("dw,btw,wk->btdk", wd, dact_du, wu)

        wg = wu if self.w_gate is None else self.w_gate.to(device=dev, dtype=torch.float64)
        g = x64 @ wg.t()
        sig_g = torch.sigmoid(g)
        silu_g = g * sig_g
        y = x64 + scale * ((silu_g * u) @ wd.t())
        if not compute_jacobian:
            return y, None
        eye_d = torch.eye(d_m, dtype=torch.float64, device=dev).view(1, 1, d_m, d_m)
        dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
        j_g = torch.einsum("dw,btw,wk->btdk", wd, dsilu_g * u, wg)
        j_u = torch.einsum("dw,btw,wk->btdk", wd, silu_g, wu)
        return y, eye_d + scale * (j_g + j_u)


@dataclass(frozen=True)
class VocabHeadV80:
    """Exact dense or tiered (exact head + low-rank tail) vocabulary readout."""

    w_out: Tensor
    bias: Tensor | None = None
    tied: bool = False
    head_size: int | None = None
    tail_u: Tensor | None = None
    tail_v: Tensor | None = None

    @property
    def vocab_size(self) -> int:
        if self.tail_u is not None:
            return int(self.w_out.shape[0]) + int(self.tail_u.shape[0])
        return int(self.w_out.shape[0])

    def tile_logits(self, hidden: Tensor, v0: int, v1: int) -> Tensor:
        """Compute exact FP64 logits ``[M, v1 - v0]`` enforcing strict ``1 <= v1 - v0 < V`` (N03)."""
        v_tot = self.vocab_size
        if v0 < 0 or v1 <= v0 or v1 > v_tot or (v1 - v0) >= v_tot:
            raise ValueError(f"VocabHeadV80.tile_logits requires 1 <= v1 - v0 < V={v_tot}, got [{v0}, {v1})")
        h64 = hidden.to(torch.float64)
        dev = h64.device
        if self.tail_u is None or self.tail_v is None:
            z = h64 @ self.w_out[v0:v1].to(device=dev, dtype=torch.float64).t()
        else:
            h_sz = int(self.w_out.shape[0])
            parts: list[Tensor] = []
            if v0 < h_sz:
                end_h = min(v1, h_sz)
                parts.append(h64 @ self.w_out[v0:end_h].to(device=dev, dtype=torch.float64).t())
            if v1 > h_sz:
                t0 = max(0, v0 - h_sz)
                t1 = v1 - h_sz
                hv = h64 @ self.tail_v.to(device=dev, dtype=torch.float64).t()
                parts.append(hv @ self.tail_u[t0:t1].to(device=dev, dtype=torch.float64).t())
            z = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if self.bias is not None:
            z = z + self.bias[v0:v1].to(device=dev, dtype=torch.float64).unsqueeze(0)
        return z


HubStageV80 = DeltaStageV80 | ReadKVStageV80 | FeatureStageV80


@dataclass(frozen=True)
class HubModelV80:
    """Neural ``HubModel`` stage composition + tiered readout."""

    stages: tuple[HubStageV80, ...]
    vocab_head: VocabHeadV80


def build_synthetic_hub_model_pair_v80(
    *,
    d_model: int = 16,
    vocab_size: int = 128,
    n_heads: int = 2,
    head_dim: int = 8,
    ffn_width: int = 32,
    seed: int = 2026,
    device: torch.device | str = "cpu",
    student_delta_rank: int = 1,
    student_kv_path: str = "dyadic",
    student_ffn_keep: int = 24,
    student_vocab_head: int = 32,
    student_vocab_rank: int = 8,
) -> tuple[HubModelV80, HubModelV80]:
    """Build deterministic device-native Teacher & Student pair (zero CPU-to-GPU transfers, B26)."""
    dev = torch.device(device)
    gen = None if is_fake_mode_active_v80() else torch.Generator(device=dev).manual_seed(seed)

    def _randn(*shape: int, std: float = 0.2) -> Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float64, device=dev) * std

    p_t = 3
    wq_d = _randn(n_heads * head_dim, d_model)
    wk_d = _randn(p_t * n_heads * head_dim, d_model)
    wv_d = _randn(p_t * n_heads * head_dim, d_model)
    wo_d = _randn(d_model, n_heads * head_dim)
    decay_d = torch.full((n_heads,), 1.5, dtype=torch.float64, device=dev)
    beta_d = torch.zeros((p_t, n_heads), dtype=torch.float64, device=dev)
    t_delta = DeltaStageV80(p_t, n_heads, head_dim, head_dim, wq_d, wk_d, wv_d, wo_d, decay_d, beta_d)

    p_s = max(1, min(p_t, int(student_delta_rank)))
    s_delta = DeltaStageV80(
        p_s, n_heads, head_dim, head_dim, wq_d,
        wk_d[: p_s * n_heads * head_dim], wv_d[: p_s * n_heads * head_dim], wo_d, decay_d, beta_d[:p_s],
    )

    wq_a = _randn(d_model, d_model)
    wk_a = _randn(d_model, d_model)
    wv_a = _randn(d_model, d_model)
    wo_a = _randn(d_model, d_model)
    t_kv = ReadKVStageV80("full", wq_a, wk_a, wv_a, wo_a)
    s_kv = ReadKVStageV80(student_kv_path, wq_a, wk_a, wv_a, wo_a)

    wu_f, wg_f, wd_f = _randn(ffn_width, d_model), _randn(ffn_width, d_model), _randn(d_model, ffn_width)
    t_ff = FeatureStageV80(wu_f, wd_f, wg_f, square=False)
    keep = max(1, min(ffn_width, int(student_ffn_keep)))
    s_ff = FeatureStageV80(wu_f[:keep], wd_f[:, :keep], wg_f[:keep], square=False)

    w_voc = _randn(vocab_size, d_model, std=0.35)
    b_voc = _randn(vocab_size, std=0.05)
    t_head = VocabHeadV80(w_voc, b_voc, tied=False)

    h_keep = max(1, min(vocab_size - 1, int(student_vocab_head)))
    r_tail = max(1, min(d_model, vocab_size - h_keep, int(student_vocab_rank)))
    u_svd, s_svd, v_svd, svd_ok = jacobi_svd_f64(w_voc[h_keep:], rank=r_tail)
    if not is_fake_mode_active_v80() and not bool(svd_ok.item()):
        raise RuntimeError("jacobi_svd_f64 failed to converge in build_synthetic_hub_model_pair_v80 (B25)")
    tail_u = u_svd * s_svd.unsqueeze(0)
    tail_v = v_svd.transpose(0, 1).contiguous()
    s_head = VocabHeadV80(w_voc[:h_keep], b_voc, tied=False, head_size=h_keep, tail_u=tail_u, tail_v=tail_v)

    return HubModelV80((t_delta, t_kv, t_ff), t_head), HubModelV80((s_delta, s_kv, s_ff), s_head)


@torch.no_grad()
def verify_hub_model_masterhub_v80(
    teacher: HubModelV80,
    student: HubModelV80,
    x_in: Tensor,
    *,
    chunk_v: int = 32,
    use_triton: bool = True,
    shift_test_const: float = 1e6,
) -> dict[str, Any]:
    """Execute Neural ``HubModelV80``, derive exact ``(J, P, d, r, a)``, verify ``masterHub`` & Lean ``EX12``."""
    if len(teacher.stages) != len(student.stages):
        raise ValueError("teacher and student must have identical stage count")
    n_stages = len(teacher.stages)
    x0 = x_in.to(torch.float64)
    bsz, seq_len, d_m = x0.shape
    m_tok = bsz * seq_len
    dev = x0.device
    v_size = teacher.vocab_head.vocab_size
    c_v = min(max(1, int(chunk_v)), v_size - 1)

    h_t: list[Tensor] = [x0]
    h_s: list[Tensor] = [x0]
    jacs: list[Tensor] = []
    d_loc: list[Tensor] = []
    r_rem: list[Tensor] = []

    for idx in range(n_stages):
        yt, jt = teacher.stages[idx].forward_with_jacobian(h_t[-1], compute_jacobian=True)
        if jt is None:
            raise RuntimeError("Missing stage Jacobian in verify_hub_model_masterhub_v80")
        ys_on_t = student.stages[idx].forward_only(h_t[-1])
        ys = student.stages[idx].forward_only(h_s[-1])
        e_prev = h_s[-1] - h_t[-1]
        dj = ys_on_t - yt
        j_e = torch.einsum("btij,btj->bti", jt, e_prev)
        rj = (ys - ys_on_t) - j_e
        h_t.append(yt)
        h_s.append(ys)
        jacs.append(jt.reshape(m_tok, d_m, d_m))
        d_loc.append(dj.reshape(m_tok, d_m))
        r_rem.append(rj.reshape(m_tok, d_m))

    eye_m = torch.eye(d_m, dtype=torch.float64, device=dev).unsqueeze(0).expand(m_tok, d_m, d_m).clone()
    p_ops: list[Tensor] = [eye_m] * (n_stages + 1)
    for idx in range(n_stages - 1, -1, -1):
        p_ops[idx] = torch.bmm(p_ops[idx + 1], jacs[idx])

    e0 = (h_s[0] - h_t[0]).reshape(m_tok, d_m)
    e_final = (h_s[n_stages] - h_t[n_stages]).reshape(m_tok, d_m)
    ht_final = h_t[n_stages].reshape(m_tok, d_m)
    hs_final = h_s[n_stages].reshape(m_tok, d_m)

    src_hidden: list[Tensor] = [torch.bmm(p_ops[0], e0.unsqueeze(-1)).squeeze(-1)]
    for idx in range(n_stages):
        src_hidden.append(torch.bmm(p_ops[idx + 1], (d_loc[idx] + r_rem[idx]).unsqueeze(-1)).squeeze(-1))
    unroll_err = float((e_final - torch.stack(src_hidden, dim=0).sum(dim=0)).abs().max().item())

    def _tile_fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor]:
        zt = teacher.vocab_head.tile_logits(ht_final, v0, v1)
        zs = student.vocab_head.tile_logits(hs_final, v0, v1)
        b_tile = teacher.vocab_head.tile_logits(torch.zeros_like(ht_final), v0, v1)
        a_list = [teacher.vocab_head.tile_logits(sh, v0, v1) - b_tile for sh in src_hidden]
        return zt, torch.stack(a_list, dim=1), zs

    cert = streamed_fisher_covariance_and_masterhub_cert_v80(
        _tile_fn, num_tokens=m_tok, num_components=n_stages + 1, vocab_size=v_size,
        chunk_v=c_v, device=dev, use_triton=use_triton, use_cuda_graph=False,
    )

    c_shift = float(shift_test_const)
    cert_shift = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (
            (res := _tile_fn(v0, v1))[0],
            res[1] + c_shift,
            res[2] + c_shift,
        ),
        num_tokens=m_tok, num_components=n_stages + 1, vocab_size=v_size,
        chunk_v=c_v, device=dev, use_triton=use_triton, use_cuda_graph=False,
    )
    shift_kl_diff = float((cert["kl_joint_weighted"] - cert_shift["kl_joint_weighted"]).abs().item())
    shift_cov_diff = float((cert["cov_weighted"] - cert_shift["cov_weighted"]).abs().max().item())

    # B15: Run Lean Module #47 exact weight-level EX12 + partialCancellation + propagatedGramCancellation witnesses!
    ex12_res = verify_lean_ex12_cancellation_witnesses_v80(device=dev)

    return {
        "n_stages": n_stages,
        "num_tokens": m_tok,
        "vocab_size": v_size,
        "terminal_unroll_max_abs_err": unroll_err,
        "kl_joint": float(cert["kl_joint_weighted"].item()),
        "kl_components": [float(v) for v in cert["kl_comp_weighted"].tolist()],
        "masterhub_lower": float(cert["masterhub_lower_weighted"].item()),
        "masterhub_upper_phi": float(cert["masterhub_upper_phi_weighted"].item()),
        "masterhub_upper_hcap": float(cert["masterhub_upper_hcap_weighted"].item()),
        "masterhub_upper_gram": float(cert["masterhub_upper_gram_weighted"].item()),
        "masterhub_upper_min": float(cert["masterhub_upper_min_weighted"].item()),
        "sandwich_holds": bool(cert["sandwich_holds"].item()) and bool(ex12_res["all_lean_witnesses_passed"]),
        "sum_var": float(cert["sum_var_weighted"].item()),
        "sum_cov": float(cert["sum_cov_weighted"].item()),
        "offdiag_cov": float(cert["offdiag_cov_weighted"].item()),
        "cancellation_ratio": float(cert["cancellation_ratio"].item()),
        "cov_matrix": [[float(x) for x in row] for row in cert["cov_weighted"].tolist()],
        "two_hop_zero_shift_kl_diff": shift_kl_diff,
        "two_hop_zero_shift_cov_diff": shift_cov_diff,
        "lean_ex12_witnesses": ex12_res,
    }


@torch.no_grad()
def verify_real_layer_slice_masterhub_v80(
    teacher_hidden_seq: Sequence[Tensor],
    student_hidden_seq: Sequence[Tensor],
    student_on_teacher_seq: Sequence[Tensor],
    lm_head_t: Tensor,
    lm_head_s: Tensor | None = None,
    *,
    final_norm_fn: Any = None,
    token_mask: Tensor | None = None,
    chunk_v: int = 4096,
    use_triton: bool = True,
) -> dict[str, Any]:
    """Verify exact ``masterHub`` KL sandwich on raw residual-stream layer slice with true ``S_j(h_T[j])``."""
    n_stages = len(teacher_hidden_seq) - 1
    if n_stages < 1 or len(student_hidden_seq) != n_stages + 1 or len(student_on_teacher_seq) != n_stages:
        raise ValueError("Inconsistent hidden trajectory lengths for real layer-slice verification")
    dev = teacher_hidden_seq[0].device
    d_m = int(teacher_hidden_seq[0].shape[-1])
    v_size = int(lm_head_t.shape[0])
    c_v = min(max(1, int(chunk_v)), v_size - 1)
    head_s = lm_head_t if lm_head_s is None else lm_head_s

    def _flat(t: Tensor) -> Tensor:
        f = t.reshape(-1, d_m)
        if token_mask is not None:
            m = token_mask.reshape(-1).to(device=f.device, dtype=torch.bool)
            return f[m].to(torch.float64)
        return f.to(torch.float64)

    ht_raw = [_flat(t) for t in teacher_hidden_seq]
    hs_raw = [_flat(t) for t in student_hidden_seq]
    st_raw = [_flat(t) for t in student_on_teacher_seq]
    m_tok = int(ht_raw[0].shape[0])

    # B14: Compute raw residual-stream defects d_j = S_j(h_T[j]) - h_T[j+1] and remainders r_j independently
    src_h: list[Tensor] = [hs_raw[0] - ht_raw[0]]
    local_defect_norms: list[float] = []
    remainder_norms: list[float] = []
    for j in range(n_stages):
        dj = st_raw[j] - ht_raw[j + 1]
        rj = (hs_raw[j + 1] - st_raw[j]) - (hs_raw[j] - ht_raw[j])
        local_defect_norms.append(float(dj.norm().item()))
        remainder_norms.append(float(rj.norm().item()))
        src_h.append(dj + rj)

    raw_unroll_err = float(((hs_raw[-1] - ht_raw[-1]) - torch.stack(src_h, dim=0).sum(dim=0)).abs().max().item())

    # Apply terminal final_norm ONLY at readout (and compute exact terminal norm residual if present)
    if final_norm_fn is not None:
        ht_out = _flat(final_norm_fn(teacher_hidden_seq[-1]))
        hs_out = _flat(final_norm_fn(student_hidden_seq[-1]))
    else:
        ht_out = ht_raw[-1]
        hs_out = hs_raw[-1]

    def _tile_fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor]:
        wt = lm_head_t[v0:v1].to(device=dev, dtype=torch.float64)
        ws = head_s[v0:v1].to(device=dev, dtype=torch.float64)
        zt = ht_out @ wt.t()
        zs = hs_out @ ws.t()
        a_list = [sh @ wt.t() for sh in src_h]
        return zt, torch.stack(a_list, dim=1), zs

    cert = streamed_fisher_covariance_and_masterhub_cert_v80(
        _tile_fn, num_tokens=m_tok, num_components=n_stages + 1, vocab_size=v_size,
        chunk_v=c_v, device=dev, use_triton=use_triton, use_cuda_graph=False,
    )
    return {
        "n_stages": n_stages,
        "num_tokens": m_tok,
        "vocab_size": v_size,
        "terminal_unroll_max_abs_err": raw_unroll_err,
        "local_defect_l2_norms": local_defect_norms,
        "remainder_l2_norms": remainder_norms,
        "kl_joint": float(cert["kl_joint_weighted"].item()),
        "masterhub_lower": float(cert["masterhub_lower_weighted"].item()),
        "masterhub_upper_min": float(cert["masterhub_upper_min_weighted"].item()),
        "masterhub_upper_gram": float(cert["masterhub_upper_gram_weighted"].item()),
        "sandwich_holds": bool(cert["sandwich_holds"].item()),
        "sum_var": float(cert["sum_var_weighted"].item()),
        "sum_cov": float(cert["sum_cov_weighted"].item()),
        "offdiag_cov": float(cert["offdiag_cov_weighted"].item()),
        "cancellation_ratio": float(cert["cancellation_ratio"].item()),
    }


__all__ = [
    "DeltaStageV80",
    "FeatureStageV80",
    "HubModelV80",
    "HubStageV80",
    "ReadKVStageV80",
    "VocabHeadV80",
    "build_synthetic_hub_model_pair_v80",
    "verify_hub_model_masterhub_v80",
    "verify_real_layer_slice_masterhub_v80",
]
