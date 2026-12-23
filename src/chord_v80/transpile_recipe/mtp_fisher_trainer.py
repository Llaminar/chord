# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 2 — Zero-Backprop GPU Fisher-Optimal Shared-Basis MTP Head Trainer (Module #51 Pillar 1)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.citations import lean_theorem
from chord_v80.hub.json_strict import validate_int
from chord_v80.numerics.jacobi import top_k_eigh_f64
from chord_v80.transpile_recipe.mtp_numerics import (
    compute_active_fisher_factor_v80,
    kl_ridge_curvature_v80,
    kl_ridge_obj_and_grad_v80,
    pure_cholesky_solve_f64,
    select_active_vocab_support_v80,
    solve_mtp_fisher_ridge_v80,
    stream_active_vocab_support_v80,
    tail_factor_v80,
)
from chord_v80.transpile_recipe.spec_and_ledger import (
    mtp_param_accounting_ok_v80,
    resolve_default_mtp_dims_v80,
)

__all__ = [
    "MTP_CHECKPOINT_SCHEMA_V80",
    "MTPConfigV80",
    "MTPFitReportV80",
    "SharedBasisMTPHeadV80",
    "compute_active_fisher_factor_v80",
    "fit_shared_basis_mtp_zero_backprop_v80",
    "kl_ridge_obj_and_grad_v80",
    "load_mtp_head_v80",
    "pure_cholesky_solve_f64",
    "save_mtp_head_v80",
    "select_active_vocab_support_v80",
    "solve_mtp_fisher_ridge_v80",
    "stream_active_vocab_support_v80",
    "tail_factor_v80",
]

MTP_CHECKPOINT_SCHEMA_V80 = "chord.v8_0.shared_basis_mtp.v1"


@dataclass(frozen=True)
class MTPConfigV80:
    """Configuration for zero-backprop Fisher-optimal shared-basis MTP head fitting."""

    gamma: int = 4
    rank_r: int | None = None
    feat_dim_n: int | None = None
    active_vocab_m: int = 128
    vocab_chunk_size: int = 4096
    ridge_lambda: float = 1e-2
    damped_steps: int = 5
    damped_lr: float = 1.0
    micro_batch_size: int = 32
    krylov_steps: int = 3

    def __post_init__(self) -> None:
        validate_int(self.gamma, "gamma", min_val=1)
        if self.rank_r is not None:
            validate_int(self.rank_r, "rank_r", min_val=1)
        if self.feat_dim_n is not None:
            validate_int(self.feat_dim_n, "feat_dim_n", min_val=1)
        validate_int(self.active_vocab_m, "active_vocab_m", min_val=1)
        validate_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        validate_int(self.damped_steps, "damped_steps", min_val=0)
        validate_int(self.micro_batch_size, "micro_batch_size", min_val=1)
        validate_int(self.krylov_steps, "krylov_steps", min_val=1)
        for name, val in (("ridge_lambda", self.ridge_lambda), ("damped_lr", self.damped_lr)):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite > 0, got {val!r}")


class SharedBasisMTPHeadV80(nn.Module):
    """Module #51 shared-basis multi-token prediction head: ``h_pred = h + U (B_k feat(h))``."""

    def __init__(
        self,
        d_model: int,
        rank_r: int,
        feat_dim_n: int,
        gamma: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        validate_int(d_model, "d_model", min_val=1)
        validate_int(rank_r, "rank_r", min_val=1)
        validate_int(feat_dim_n, "feat_dim_n", min_val=1)
        validate_int(gamma, "gamma", min_val=1)
        if rank_r > d_model:
            raise ValueError(f"rank_r ({rank_r}) must be <= d_model ({d_model})")
        if feat_dim_n > d_model:
            raise ValueError(f"feat_dim_n ({feat_dim_n}) must be <= d_model ({d_model})")
        self.d_model = int(d_model)
        self.rank_r = int(rank_r)
        self.feat_dim_n = int(feat_dim_n)
        self.gamma = int(gamma)
        dev = torch.device(device)
        self.register_buffer("basis_u", torch.zeros((self.d_model, self.rank_r), device=dev, dtype=dtype))
        self.register_buffer(
            "projectors_b",
            torch.zeros((self.gamma, self.rank_r, self.feat_dim_n), device=dev, dtype=dtype),
        )

    def extract_features(self, h: Tensor) -> Tensor:
        """Extract deterministic ``n``-dim MTP feature slice ``h[..., :n]`` (zero extra parameters)."""
        return h[..., : self.feat_dim_n]

    @lean_theorem("Chord.V80.PromptSubcircuitAndMTP.predictFactor")
    @torch.no_grad()
    def predict_hidden(self, h: Tensor, horizon_idx: int) -> Tensor:
        """Exact Module #51 ``predictHidden``: ``h + U (B_k feat(h))``."""
        if not (0 <= horizon_idx < self.gamma):
            raise ValueError(f"horizon_idx must be in [0, {self.gamma}), got {horizon_idx}")
        feat = self.extract_features(h).to(dtype=self.projectors_b.dtype)
        low = feat @ self.projectors_b[horizon_idx].transpose(0, 1)
        delta = low @ self.basis_u.transpose(0, 1)
        return h + delta.to(dtype=h.dtype)

    @lean_theorem("Chord.V80.PromptSubcircuitAndMTP.mtpPredictIdentity")
    @torch.no_grad()
    def predict_logits(
        self,
        h: Tensor,
        horizon_idx: int,
        lm_weight: Tensor,
        lm_bias: Tensor | None = None,
        support_indices: Tensor | None = None,
    ) -> Tensor:
        """Exact Module #51 ``predictLogits`` into frozen LM head ``(W, b)`` (full or sliced support)."""
        h_pred = self.predict_hidden(h, horizon_idx)
        if support_indices is not None:
            w_sub = lm_weight.index_select(0, support_indices).to(dtype=h_pred.dtype)
            out = h_pred @ w_sub.transpose(0, 1)
            if lm_bias is not None:
                out = out + lm_bias.index_select(0, support_indices).to(dtype=h_pred.dtype)
            return out
        out = h_pred @ lm_weight.to(dtype=h_pred.dtype).transpose(0, 1)
        if lm_bias is not None:
            out = out + lm_bias.to(dtype=h_pred.dtype)
        return out

    def bf16_param_bytes(self) -> int:
        return 2 * (self.d_model * self.rank_r + self.gamma * self.rank_r * self.feat_dim_n)

    def accounting_ok(self) -> tuple[bool, int, int]:
        return mtp_param_accounting_ok_v80(self.d_model, self.rank_r, self.gamma, self.feat_dim_n)


@torch.no_grad()
def _extract_lm_head_and_hidden_v80(
    model: nn.Module,
    input_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Run forward pass on ``model`` to obtain last hidden states ``[B, T, d]`` and frozen LM head ``(W, b)``."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError("Model must expose .lm_head.weight for zero-backprop MTP fitting")
    inner = getattr(model, "model", None)
    if inner is not None and callable(inner):
        out = inner(input_ids=input_ids, use_cache=False)
        h = getattr(out, "last_hidden_state", out[0] if isinstance(out, tuple) else out)
    else:
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        hs = getattr(out, "hidden_states", None)
        if hs is None:
            raise ValueError("Model must expose .model(...) or output_hidden_states=True")
        h = hs[-1]
    lm_w = lm_head.weight.detach()
    lm_b = lm_head.bias.detach() if getattr(lm_head, "bias", None) is not None else None
    return h.detach(), lm_w, lm_b


@dataclass(frozen=True)
class MTPFitReportV80:
    """Certified report from zero-backprop Fisher-optimal shared-basis MTP fitting (FP64 & post-cast stored)."""

    gamma: int
    d_model: int
    rank_r: int
    feat_dim_n: int
    active_vocab_m: int
    ridge_lambda: float
    mtp_bf16_bytes: int
    mtp_cap_bytes: int
    mtp_budget_ok: bool
    basis_orth_err_linf: float
    stored_basis_orth_err_linf: float
    horizon_init_obj: tuple[float, ...]
    horizon_final_obj: tuple[float, ...]
    stored_horizon_final_obj: tuple[float, ...]
    horizon_grad_norm: tuple[float, ...]
    stored_horizon_grad_norm: tuple[float, ...]
    horizon_mean_tail_factor: tuple[float, ...]
    all_horizons_monotone: bool
    zero_backprop_certified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "d_model": self.d_model,
            "rank_r": self.rank_r,
            "feat_dim_n": self.feat_dim_n,
            "active_vocab_m": self.active_vocab_m,
            "ridge_lambda": self.ridge_lambda,
            "mtp_bf16_bytes": self.mtp_bf16_bytes,
            "mtp_cap_bytes": self.mtp_cap_bytes,
            "mtp_budget_ok": self.mtp_budget_ok,
            "basis_orth_err_linf": self.basis_orth_err_linf,
            "stored_basis_orth_err_linf": self.stored_basis_orth_err_linf,
            "horizon_init_obj": list(self.horizon_init_obj),
            "horizon_final_obj": list(self.horizon_final_obj),
            "stored_horizon_final_obj": list(self.stored_horizon_final_obj),
            "horizon_grad_norm": list(self.horizon_grad_norm),
            "stored_horizon_grad_norm": list(self.stored_horizon_grad_norm),
            "horizon_mean_tail_factor": list(self.horizon_mean_tail_factor),
            "all_horizons_monotone": self.all_horizons_monotone,
            "zero_backprop_certified": self.zero_backprop_certified,
        }


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.mtpMultiFit")
@torch.no_grad()
def fit_shared_basis_mtp_zero_backprop_v80(
    hidden_states: Tensor,
    lm_weight: Tensor,
    lm_bias: Tensor | None = None,
    *,
    config: MTPConfigV80 | None = None,
    output_dtype: torch.dtype | None = None,
) -> tuple[SharedBasisMTPHeadV80, MTPFitReportV80]:
    """Fit ``SharedBasisMTPHeadV80`` strictly on GPU with ZERO backprop, ZERO ``torch.linalg.*``, ZERO ``[M, V]``.

    Pipeline:
    1. Finite check + streamed vocab-chunk active-support selection (`stream_active_vocab_support_v80`).
    2. Shared orthonormal basis ``U : [d, r]`` via fail-closed ``top_k_eigh_f64``.
    3. Per-horizon exact Lean Fisher ridge (`solve_mtp_fisher_ridge_v80`, `mtpCompressedFit`/`mtpMultiFit`).
    4. When ``damped_steps > 0``, exact Lean ``dampedDecrease`` (`min(1, G/C)`) + Newton polish on ``klRidgeObj``.
    5. Post-cast stored-parameter re-evaluation + single batched telemetry extraction (zero loop ``.item()``!).
    """
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must be 3D [B, T, d], got {tuple(hidden_states.shape)}")
    if lm_weight.ndim != 2:
        raise ValueError(f"lm_weight must be 2D [V, d], got {tuple(lm_weight.shape)}")
    cfg = MTPConfigV80() if config is None else config
    b_sz, t_len, d_model = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
    v_size = int(lm_weight.shape[0])
    if b_sz < 1:
        raise ValueError("hidden_states batch size B must be >= 1")
    if int(lm_weight.shape[1]) != d_model:
        raise ValueError(f"lm_weight dim {lm_weight.shape[1]} != hidden dim {d_model}")
    if t_len <= cfg.gamma:
        raise ValueError(f"Calibration sequence length T={t_len} must be > gamma={cfg.gamma}")

    dev = hidden_states.device
    out_dt = hidden_states.dtype if output_dtype is None else output_dtype
    if not out_dt.is_floating_point:
        raise ValueError(f"output_dtype must be a floating-point dtype, got {out_dt}")
    rank_r, feat_n = resolve_default_mtp_dims_v80(d_model, cfg.rank_r, cfg.feat_dim_n)
    m_act = min(v_size, cfg.active_vocab_m)
    w64 = lm_weight.detach().to(device=dev, dtype=torch.float64)
    b_lm64 = lm_bias.detach().to(device=dev, dtype=torch.float64) if lm_bias is not None else None
    h_flat = hidden_states.detach().reshape(b_sz * t_len, d_model).to(torch.float64)

    fin_ok = torch.isfinite(h_flat).all() & torch.isfinite(w64).all()
    if b_lm64 is not None:
        fin_ok = fin_ok & torch.isfinite(b_lm64).all()
    if (not _is_fake_mode_active()) and (not bool(fin_ok.item())):
        raise ValueError("Non-finite values detected in hidden_states or lm_head parameters")

    # Step 1: Streamed vocab-chunk Fisher Gram F_h (ZERO [M, V] allocation even at V=151,936!)
    n_all = int(h_flat.shape[0])
    f_gram = torch.zeros((d_model, d_model), device=dev, dtype=torch.float64)
    mb = cfg.micro_batch_size
    for s0 in range(0, n_all, mb):
        s1 = min(n_all, s0 + mb)
        idx_c, p_act_c, _, _, _ = stream_active_vocab_support_v80(
            h_flat[s0:s1], w64, b_lm64, m_act, vocab_chunk_size=cfg.vocab_chunk_size
        )
        w_act_c = w64.index_select(0, idx_c.reshape(-1)).reshape(s1 - s0, m_act, d_model)
        b_fac = compute_active_fisher_factor_v80(p_act_c, w_act_c)
        f_gram = f_gram + torch.einsum("cmd,cme->de", b_fac, b_fac)
    f_gram = 0.5 * (f_gram + f_gram.transpose(0, 1)) / float(max(1, n_all))
    f_gram = f_gram + 1e-9 * torch.eye(d_model, device=dev, dtype=torch.float64)

    # Step 2: Shared orthonormal basis U : [d, r] via fail-closed pure-device eigensolver
    _, u64, eigh_ok, _, _ = top_k_eigh_f64(
        f_gram, rank_r, krylov_steps=cfg.krylov_steps, use_cuda_graph=(not _is_fake_mode_active())
    )
    if (not _is_fake_mode_active()) and (not bool(eigh_ok.item())):
        raise RuntimeError("Shared-basis top_k_eigh_f64 failed convergence or orthogonality certification")
    u64 = u64.to(torch.float64)
    eye_r = torch.eye(rank_r, device=dev, dtype=torch.float64)
    orth_err_t = (u64.transpose(0, 1) @ u64 - eye_r).abs().amax()

    head = SharedBasisMTPHeadV80(d_model, rank_r, feat_n, cfg.gamma, device=dev, dtype=out_dt)
    head.basis_u.copy_(u64.to(dtype=out_dt))
    u_stored64 = head.basis_u.to(torch.float64)
    stored_orth_err_t = (u_stored64.transpose(0, 1) @ u_stored64 - eye_r).abs().amax()

    # Step 3 & 4: Per-horizon Lean Fisher ridge + exact dampedDecrease (zero .item() inside loop!)
    p_dim = rank_r * feat_n
    init_objs_t = torch.zeros((cfg.gamma,), device=dev, dtype=torch.float64)
    final_objs_t = torch.zeros((cfg.gamma,), device=dev, dtype=torch.float64)
    stored_objs_t = torch.zeros((cfg.gamma,), device=dev, dtype=torch.float64)
    grad_norms_t = torch.zeros((cfg.gamma,), device=dev, dtype=torch.float64)
    stored_gnorms_t = torch.zeros((cfg.gamma,), device=dev, dtype=torch.float64)
    tail_facs_t = torch.zeros((cfg.gamma,), device=dev, dtype=torch.float64)
    monotone_t = torch.ones((cfg.gamma,), device=dev, dtype=torch.bool)
    ridge_ok_t = torch.ones((cfg.gamma,), device=dev, dtype=torch.bool)
    one_s = torch.ones((), device=dev, dtype=torch.float64)

    for k in range(cfg.gamma):
        shift = k + 1
        h_base_k = hidden_states[:, :-shift, :].detach().reshape(-1, d_model).to(torch.float64)
        h_tgt_k = hidden_states[:, shift:, :].detach().reshape(-1, d_model).to(torch.float64)
        x_k = h_base_k[:, :feat_n]
        n_k = int(h_base_k.shape[0])

        idx_parts: list[Tensor] = []
        p_parts: list[Tensor] = []
        tf_sum = torch.zeros((), device=dev, dtype=torch.float64)
        for s0 in range(0, n_k, mb):
            s1 = min(n_k, s0 + mb)
            idx_c, p_c, _, tf_c, _ = stream_active_vocab_support_v80(
                h_tgt_k[s0:s1], w64, b_lm64, m_act, vocab_chunk_size=cfg.vocab_chunk_size
            )
            idx_parts.append(idx_c)
            p_parts.append(p_c)
            tf_sum = tf_sum + tf_c.sum()
        idx_all = torch.cat(idx_parts, dim=0)
        p_all = torch.cat(p_parts, dim=0)
        mean_tf_t = tf_sum / float(max(1, n_k))

        def _eval_full(
            b_cur: Tensor,
            u_eval: Tensor,
            *,
            need_hess: bool,
            _n_k: int = n_k,
            _idx: Tensor = idx_all,
            _h_base: Tensor = h_base_k,
            _x_k: Tensor = x_k,
            _p_all: Tensor = p_all,
        ) -> tuple[Tensor, Tensor, Tensor | None]:
            obj_acc = torch.zeros((), device=dev, dtype=torch.float64)
            grad_acc = torch.zeros((rank_r, feat_n), device=dev, dtype=torch.float64)
            hess_acc = torch.zeros((p_dim, p_dim), device=dev, dtype=torch.float64) if need_hess else None
            for c0 in range(0, _n_k, mb):
                c1 = min(_n_k, c0 + mb)
                w_c = float(c1 - c0) / float(max(1, _n_k))
                idx_c = _idx[c0:c1]
                w_act_c = w64.index_select(0, idx_c.reshape(-1)).reshape(c1 - c0, m_act, d_model)
                b_act_c = (
                    b_lm64.index_select(0, idx_c.reshape(-1)).reshape(c1 - c0, m_act) if b_lm64 is not None else None
                )
                o_c, g_c, h_c = kl_ridge_obj_and_grad_v80(
                    b_cur, u_eval, _h_base[c0:c1], _x_k[c0:c1], _p_all[c0:c1], w_act_c, b_act_c,
                    ridge_lambda=cfg.ridge_lambda, compute_hessian=need_hess,
                )
                obj_acc = obj_acc + w_c * o_c
                grad_acc = grad_acc + w_c * g_c
                if hess_acc is not None and h_c is not None:
                    hess_acc = hess_acc + w_c * h_c
            return obj_acc, grad_acc, hess_acc

        def _eval_curv(
            dir_m: Tensor,
            _n_k: int = n_k,
            _idx: Tensor = idx_all,
            _x_k: Tensor = x_k,
        ) -> Tensor:
            c_acc = torch.zeros((), device=dev, dtype=torch.float64)
            for c0 in range(0, _n_k, mb):
                c1 = min(_n_k, c0 + mb)
                w_c = float(c1 - c0) / float(max(1, _n_k))
                idx_c = _idx[c0:c1]
                w_act_c = w64.index_select(0, idx_c.reshape(-1)).reshape(c1 - c0, m_act, d_model)
                c_acc = c_acc + w_c * kl_ridge_curvature_v80(dir_m, u64, _x_k[c0:c1], w_act_c)
            return float(cfg.ridge_lambda) * (dir_m * dir_m).sum() + c_acc

        # Exact closed-form Lean Fisher ridge solve (mtpCompressedFit / mtpMultiFit)
        b_zero = torch.zeros((rank_r, feat_n), device=dev, dtype=torch.float64)
        obj_0, _, _ = _eval_full(b_zero, u64, need_hess=False)
        b_ridge, ridge_ok = solve_mtp_fisher_ridge_v80(
            u64, h_base_k, h_tgt_k, x_k, idx_all, p_all, w64, ridge_lambda=cfg.ridge_lambda, micro_batch_size=mb
        )
        b_ridge_safe = torch.where(ridge_ok, b_ridge, b_zero)
        mono_k = torch.ones((), device=dev, dtype=torch.bool)

        if cfg.damped_steps == 0:
            b_cur = b_ridge_safe
            obj_cur, _, _ = _eval_full(b_cur, u64, need_hess=False)
        else:
            obj_ridge, _, _ = _eval_full(b_ridge_safe, u64, need_hess=False)
            take_r = ridge_ok & (obj_ridge <= obj_0)
            b_cur = torch.where(take_r, b_ridge_safe, b_zero)
            obj_cur = torch.where(take_r, obj_ridge, obj_0)

            for _ in range(cfg.damped_steps):
                obj_step, grad_step, hess_step = _eval_full(b_cur, u64, need_hess=True)
                h_use = hess_step if hess_step is not None else torch.eye(p_dim, device=dev, dtype=torch.float64)
                newton_step, ok_s = pure_cholesky_solve_f64(h_use, grad_step.reshape(p_dim, 1))
                cand_dir = torch.where(ok_s, -newton_step.reshape(rank_r, feat_n), -grad_step)
                g_val = -(grad_step * cand_dir).sum()
                use_sd = g_val <= 0.0
                dir_m = torch.where(use_sd, -grad_step, cand_dir)
                g_pos = torch.where(use_sd, (grad_step * grad_step).sum(), g_val)

                # Lean dampedDecrease guaranteed step t_cert = min(1, G / C) with NO artificial positive-C clamp!
                c_val = _eval_curv(dir_m)
                c_safe = torch.where(c_val > 0.0, c_val, one_s)
                t_cert = torch.where(c_val > 0.0, torch.minimum(one_s, g_pos / c_safe), one_s)
                best_b = b_cur + t_cert * dir_m
                best_o, best_g, _ = _eval_full(best_b, u64, need_hess=False)
                best_gsq = (best_g * best_g).sum()
                cur_gsq = (grad_step * grad_step).sum()
                keep_cur = best_o > obj_step
                best_b = torch.where(keep_cur, b_cur, best_b)
                best_o = torch.where(keep_cur, obj_step, best_o)
                best_gsq = torch.where(keep_cur, cur_gsq, best_gsq)

                # Break FP64 ULP objective ties by smaller gradient norm so Newton reaches ~1e-16 stationarity
                for frac in (0.125, 0.25, 0.5, 1.0):
                    b_try = b_cur + (float(cfg.damped_lr) * frac) * dir_m
                    o_try, g_try, _ = _eval_full(b_try, u64, need_hess=False)
                    g_try_sq = (g_try * g_try).sum()
                    tie_tol = 1e-14 * best_o.abs().clamp_min(1.0)
                    take_try = (o_try < best_o) | ((o_try <= best_o + tie_tol) & (g_try_sq < best_gsq))
                    best_b = torch.where(take_try, b_try, best_b)
                    best_o = torch.where(take_try, o_try, best_o)
                    best_gsq = torch.where(take_try, g_try_sq, best_gsq)

                # Also check certified steepest-descent step if Newton direction was poorly scaled
                c_sd = _eval_curv(-grad_step)
                c_sd_safe = torch.where(c_sd > 0.0, c_sd, one_s)
                t_sd = torch.where(c_sd > 0.0, torch.minimum(one_s, cur_gsq / c_sd_safe), one_s)
                b_sd = b_cur - t_sd * grad_step
                o_sd, g_sd_t, _ = _eval_full(b_sd, u64, need_hess=False)
                take_sd = o_sd < best_o
                best_b = torch.where(take_sd, b_sd, best_b)
                best_o = torch.where(take_sd, o_sd, best_o)
                best_gsq = torch.where(take_sd, (g_sd_t * g_sd_t).sum(), best_gsq)

                mono_k = mono_k & (best_o <= obj_cur + 1e-11)
                b_cur = best_b
                obj_cur = best_o

        final_obj_t, final_grad_t, _ = _eval_full(b_cur, u64, need_hess=False)
        grad_norm_t = torch.sqrt((final_grad_t * final_grad_t).sum())
        head.projectors_b[k].copy_(b_cur.to(dtype=out_dt))

        # Re-evaluate post-cast stored parameters honestly!
        b_stored64 = head.projectors_b[k].to(torch.float64)
        st_obj_t, st_grad_t, _ = _eval_full(b_stored64, u_stored64, need_hess=False)
        st_gnorm_t = torch.sqrt((st_grad_t * st_grad_t).sum())
        mono_k = mono_k & (final_obj_t <= obj_0 + 1e-10)

        init_objs_t[k : k + 1].copy_(obj_0.view(1))
        final_objs_t[k : k + 1].copy_(final_obj_t.view(1))
        stored_objs_t[k : k + 1].copy_(st_obj_t.view(1))
        grad_norms_t[k : k + 1].copy_(grad_norm_t.view(1))
        stored_gnorms_t[k : k + 1].copy_(st_gnorm_t.view(1))
        tail_facs_t[k : k + 1].copy_(mean_tf_t.view(1))
        monotone_t[k : k + 1].copy_(mono_k.view(1))
        ridge_ok_t[k : k + 1].copy_(ridge_ok.view(1))

    stored_params_fin_t = torch.isfinite(head.basis_u).all() & torch.isfinite(head.projectors_b).all()
    budget_ok, bf16_bytes, cap_bytes = head.accounting_ok()
    if _is_fake_mode_active():
        zeros = tuple(0.0 for _ in range(cfg.gamma))
        report = MTPFitReportV80(
            gamma=cfg.gamma, d_model=d_model, rank_r=rank_r, feat_dim_n=feat_n, active_vocab_m=m_act,
            ridge_lambda=float(cfg.ridge_lambda), mtp_bf16_bytes=bf16_bytes, mtp_cap_bytes=cap_bytes,
            mtp_budget_ok=budget_ok, basis_orth_err_linf=0.0, stored_basis_orth_err_linf=0.0,
            horizon_init_obj=zeros, horizon_final_obj=zeros, stored_horizon_final_obj=zeros,
            horizon_grad_norm=zeros, stored_horizon_grad_norm=zeros, horizon_mean_tail_factor=zeros,
            all_horizons_monotone=True, zero_backprop_certified=True,
        )
    else:
        # Single batched GPU->CPU telemetry transfer (ZERO per-horizon .item() host syncs!)
        packed = torch.cat(
            (orth_err_t.view(1), stored_orth_err_t.view(1), stored_params_fin_t.to(torch.float64).view(1),
             init_objs_t, final_objs_t, stored_objs_t, grad_norms_t, stored_gnorms_t, tail_facs_t,
             monotone_t.to(torch.float64), ridge_ok_t.to(torch.float64)),
            dim=0,
        ).to("cpu").tolist()
        g = cfg.gamma
        orth_val, st_orth_val, st_fin = float(packed[0]), float(packed[1]), bool(packed[2] >= 0.5)
        init_objs = tuple(float(x) for x in packed[3 : 3 + g])
        final_objs = tuple(float(x) for x in packed[3 + g : 3 + 2 * g])
        st_objs = tuple(float(x) for x in packed[3 + 2 * g : 3 + 3 * g])
        gnorms = tuple(float(x) for x in packed[3 + 3 * g : 3 + 4 * g])
        st_gnorms = tuple(float(x) for x in packed[3 + 4 * g : 3 + 5 * g])
        tfacs = tuple(float(x) for x in packed[3 + 5 * g : 3 + 6 * g])
        monos = [bool(x >= 0.5) for x in packed[3 + 6 * g : 3 + 7 * g]]
        ridge_oks = [bool(x >= 0.5) for x in packed[3 + 7 * g : 3 + 8 * g]]
        if cfg.damped_steps == 0 and not all(ridge_oks):
            raise RuntimeError(f"Closed-form Fisher ridge solve failed on horizon(s): {ridge_oks}")
        all_nums = (orth_val, st_orth_val, *init_objs, *final_objs, *st_objs, *gnorms, *st_gnorms, *tfacs)
        if (not st_fin) or any(not math.isfinite(x) for x in all_nums):
            raise RuntimeError("Fitted MTP stored parameters or metrics became non-finite after output_dtype cast")
        report = MTPFitReportV80(
            gamma=g, d_model=d_model, rank_r=rank_r, feat_dim_n=feat_n, active_vocab_m=m_act,
            ridge_lambda=float(cfg.ridge_lambda), mtp_bf16_bytes=bf16_bytes, mtp_cap_bytes=cap_bytes,
            mtp_budget_ok=budget_ok, basis_orth_err_linf=orth_val, stored_basis_orth_err_linf=st_orth_val,
            horizon_init_obj=init_objs, horizon_final_obj=final_objs, stored_horizon_final_obj=st_objs,
            horizon_grad_norm=gnorms, stored_horizon_grad_norm=st_gnorms, horizon_mean_tail_factor=tfacs,
            all_horizons_monotone=all(monos), zero_backprop_certified=True,
        )
    return head, report


def save_mtp_head_v80(head: SharedBasisMTPHeadV80, path: str | Path) -> dict[str, Any]:
    """Serialize ``SharedBasisMTPHeadV80`` compactly with strict schema metadata and SHA-256 digest."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": MTP_CHECKPOINT_SCHEMA_V80,
        "d_model": head.d_model,
        "rank_r": head.rank_r,
        "feat_dim_n": head.feat_dim_n,
        "gamma": head.gamma,
        "dtype": str(head.basis_u.dtype),
        "basis_u": head.basis_u.detach().to(device="cpu"),
        "projectors_b": head.projectors_b.detach().to(device="cpu"),
    }
    torch.save(payload, out_path)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "sha256": digest,
        "file_bytes": out_path.stat().st_size,
        "bf16_param_bytes": head.bf16_param_bytes(),
    }


@torch.no_grad()
def load_mtp_head_v80(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    expected_sha256: str | None = None,
) -> SharedBasisMTPHeadV80:
    """Load and strictly validate a serialized ``SharedBasisMTPHeadV80`` (shape, dtype, finiteness, no-grad)."""
    in_path = Path(path)
    if expected_sha256 is not None:
        actual = hashlib.sha256(in_path.read_bytes()).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"MTP checkpoint SHA-256 mismatch: {actual} != {expected_sha256}")
    payload = torch.load(in_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"MTP checkpoint payload must be a dict, got {type(payload).__name__}")
    if payload.get("schema_version") != MTP_CHECKPOINT_SCHEMA_V80:
        raise ValueError(f"Unsupported MTP checkpoint schema: {payload.get('schema_version')!r}")
    d_model = validate_int(payload.get("d_model"), "d_model", min_val=1)
    rank_r = validate_int(payload.get("rank_r"), "rank_r", min_val=1, max_val=d_model)
    feat_n = validate_int(payload.get("feat_dim_n"), "feat_dim_n", min_val=1, max_val=d_model)
    gamma = validate_int(payload.get("gamma"), "gamma", min_val=1)
    basis_u = payload.get("basis_u")
    proj_b = payload.get("projectors_b")
    if not isinstance(basis_u, Tensor) or not isinstance(proj_b, Tensor):
        raise ValueError("MTP checkpoint basis_u and projectors_b must be Tensors")
    if not basis_u.is_floating_point() or not proj_b.is_floating_point():
        raise ValueError(f"MTP checkpoint tensors must be floating-point, got {basis_u.dtype} and {proj_b.dtype}")
    if tuple(basis_u.shape) != (d_model, rank_r):
        raise ValueError(f"basis_u shape {tuple(basis_u.shape)} != expected {(d_model, rank_r)}")
    if tuple(proj_b.shape) != (gamma, rank_r, feat_n):
        raise ValueError(f"projectors_b shape {tuple(proj_b.shape)} != expected {(gamma, rank_r, feat_n)}")
    if basis_u.dtype != proj_b.dtype or str(basis_u.dtype) != str(payload.get("dtype")):
        raise ValueError(
            f"MTP checkpoint dtype mismatch: basis_u={basis_u.dtype}, proj_b={proj_b.dtype}, "
            f"meta={payload.get('dtype')!r}"
        )
    bu_det = basis_u.detach()
    pb_det = proj_b.detach()
    if not (bool(torch.isfinite(bu_det).all().item()) and bool(torch.isfinite(pb_det).all().item())):
        raise ValueError("MTP checkpoint contains non-finite values")
    head = SharedBasisMTPHeadV80(d_model, rank_r, feat_n, gamma, device=device, dtype=bu_det.dtype)
    head.basis_u.copy_(bu_det.to(device=device))
    head.projectors_b.copy_(pb_det.to(device=device))
    return head
