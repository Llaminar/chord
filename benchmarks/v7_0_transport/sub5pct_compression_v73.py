# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Sub-5% Relative Perplexity @ -20% Total Parameters Zero-Backprop Compression Suite.

Implements the exact mathematical & GPU-native specification derived in Astra's v7.3 first-principles
monograph (`astra_v73_sub5pct_ppl_20pct_compression.md`) cleanly composing our cleared Chord v7.3
libraries (ZERO edits to `vocab_compression_v73.py`, `atg_transport_v70.py`, `eval_suite_v73.py`,
or any other cleared sibling):

  1. **Exact 3-Family Parameter Ledgers & Certified Bellman DP (`0.8B` Candidates `A/B/C` & `4B`
     Candidates `4A/4B`):** Includes exact native depthwise-conv1d recovery (`+1,437,696` exact-real
     params on `0.8B`, `+2,555,904` on `4B` vs expanded `SegConjConv4SiLU`) and verified
     `vocab_compression_v73.solve_joint_compression_dp_v73` / `verify_joint_bellman_certificate_v73`
     allocation across Family A (4-tier vocab + boosters), Family B (FFN width groups), and
     Family C (shared-input concatenated Delta/Attention mixer stacks).
  2. **Streamed `64K–256K`-Token Vocabulary Calibration + Conjugate Dirichlet Shrinkage (Booster I):**
     Bounded `(tok_tile, vocab_tile)` FP64 online-softmax statistics (`H_out`, `p_out_sum`,
     `p_out_sq_sum`, `input_counts`, zero-count sparsity telemetry) with ZERO `[N, V]` allocations
     and exact posterior mean `(n_v + tau * pi_v) / (N + tau)` + variance-adaptive shrinkage.
  3. **4-Tier Nested Zipfian Tied Vocabulary (`MultiTierTiedVocabV73`) + Boosters II–VI:**
     - **Booster II:** Exact streamed per-row KL restoration score
       `B_v = (1/N) sum_i [p_iv a_iv - log(1 + q_iv expm1(a_iv))]` (overflow-safe log-stabilized).
     - **Booster III:** Closed-form tail-only marginal logit bias
       `b_v = log(P_v / Q_v) - log(P_H / Q_H)` (`0` on exact head `H`) with certified fitted KL drop
       `K(q') <= K(q) - D_KL(P_agg || Q_agg)` and independent held-out validation rollback.
     - **Booster IV:** Vectorized parallel bounded-bisection solver for the separable zero-backprop
       MM majorizer over joint `(b_v, s_v)` (moment matching `E_q[z e^{t z}] / E_q[e^{t z}] = E_p[z]`).
     - **Booster V:** Exact weighted softmax gauge centering (`E_tilde = E - 1 mu^T`, `+mu` on input)
       with verified Pythagorean energy drop `S ||mu||_H^2`.
     - **Booster VI:** Semi-tied rank-`r_delta` output residual `E_out = E_0 + U_res B_res^T`
       (leaving input `embed()` bit-unchanged).
     - Exposes BOTH `iter_lm_head_chunks` (zero `[M, V]` OOM) AND `as_eval_suite_head()` (direct
       chunked `eval_suite_v73` compatibility).
  4. **Family C Shared-Input Concatenated Mixer Factorization (`SharedInputLowRankProjectionV73`):**
     Activation-whitened (and optional block-diagonal output-metric `G`-weighted) FP64 SVD for
     stacked Delta inputs `W_Delta = [W_qkv; W_z]` and stacked Attention inputs
     `W_A = [W_Q; W_K; W_V]` preserving ALL head counts, state dims, QK-norm, and RoPE untouched.
  5. **8-Way `(input, output, core) in {0, 1}^3` Factorial Diagnostic (`run_8way_factorial_diagnostic_v73`):**
     Cleanly decomposes main effects, 2-way/3-way interactions, `D/K = delta_nll / kl`, and the
     calibration-to-heldout generalization gap via cleared `eval_suite_v73`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_V70_DIR = _THIS_FILE.parent
_REPO_ROOT = _THIS_FILE.parents[2]

if __package__:
    from . import eval_suite_v73 as eval73  # noqa: E402
    from . import vocab_compression_v73 as vc73  # noqa: E402
else:
    for _p in (str(_REPO_ROOT), str(_V70_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import eval_suite_v73 as eval73  # noqa: E402
    import vocab_compression_v73 as vc73  # noqa: E402


# ============================================================================
# SECTION 1: Validation Helpers, Native Conv & Exact 3-Family Parameter Ledgers
# ============================================================================


def _validate_int(val: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {val!r}")
    return int(val)


def _validate_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f!r}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f!r}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name} must be <= {max_val}, got {f!r}")
    return f


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    stack = contextlib.ExitStack()
    stack.enter_context(torch.autocast(device_type="cpu", enabled=False))
    if torch.cuda.is_available():
        stack.enter_context(torch.autocast(device_type="cuda", enabled=False))
    return stack


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {dev!r}, but CUDA is unavailable on this host")
    return dev


def _seed_everything(seed: int) -> None:
    s = _validate_int(seed, "seed", min_val=0)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _clamp_nonneg_finite_kl(val: float) -> float:
    """Clamp tiny negative FP64 roundoff to `0.0` WITHOUT masking `NaN` or `Inf` (`B4`)."""
    if not math.isfinite(val):
        return float("nan")
    return 0.0 if val < 0.0 else float(val)


def _effective_vocab_chunk(vocab_chunk_size: int, vocab_size: int) -> int:
    """Validate `vocab_chunk_size >= 1` and enforce `< vocab_size` whenever `vocab_size > 1` (`B11`)."""
    v_chk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    if vocab_size > 1:
        return min(v_chk, vocab_size - 1)
    return 1


def _balance_factor_columns_f64(
    left: torch.Tensor,
    right: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale matched columns of `(left [M, r], right [N, r])` so `left @ right.T` is algebraically
    identical while minimizing `max(||left[:, j]||_inf, ||right[:, j]||_inf)` for FP16/BF16 safety (`B7`)."""
    if left.numel() == 0 or right.numel() == 0:
        return left, right
    l_max = left.abs().amax(dim=0)  # [r]
    r_max = right.abs().amax(dim=0)  # [r]
    both_nz = (l_max > 0.0) & (r_max > 0.0) & torch.isfinite(l_max) & torch.isfinite(r_max)
    safe_l = torch.where(both_nz, l_max, torch.ones_like(l_max))
    safe_r = torch.where(both_nz, r_max, torch.ones_like(r_max))
    scale = torch.where(both_nz, torch.sqrt(safe_l / safe_r), torch.ones_like(l_max))
    return left / scale.unsqueeze(0), right * scale.unsqueeze(0)


def _diag_psd_sqrt_and_pinv_sqrt_f64(
    diag_vec: torch.Tensor,
    *,
    ridge: float = 0.0,
    min_rel_eig: float = 1.0e-12,
    name: str = "diag_metric",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Unified FP64 scale-aware PSD square root and Moore-Penrose pseudoinverse square root for 1D
    diagonal metrics — matches `_spd_sqrt_and_inv_sqrt_f64(torch.diag(diag_vec))` bit-for-bit (`B7`/`N9`)."""
    if diag_vec.ndim != 1:
        raise ValueError(f"{name} must be 1D tensor, got {tuple(diag_vec.shape)}")
    with _no_autocast_ctx():
        g64 = diag_vec.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(g64).all().item()):
            raise ValueError(f"{name} contains non-finite entries")
        d = int(g64.size(0))
        r_val = _validate_float(ridge, "ridge", min_val=0.0)
        if d == 0:
            emp = torch.empty((0,), device=g64.device, dtype=torch.float64)
            return emp, emp, {"ridge": r_val, "min_eig_raw": 0.0, "max_eig": 0.0, "effective_rank": 0.0, "cond": 1.0}
        ev_max_raw = float(g64.amax().item())
        ev_min_raw = float(g64.amin().item())
        if (ev_max_raw > 0.0 and ev_min_raw < -1.0e-7 * ev_max_raw) or (ev_max_raw <= 0.0 and ev_min_raw < -1.0e-15):
            raise ValueError(f"{name} is not positive semidefinite (min_eig={ev_min_raw:.3e}, max_eig={ev_max_raw:.3e})")
        g_reg = g64.clamp(min=0.0) + r_val
        ev_max = float(g_reg.amax().item())
        if ev_max <= 0.0:
            z = torch.zeros_like(g_reg)
            return z, z, {"ridge": r_val, "min_eig_raw": ev_min_raw, "max_eig": 0.0, "effective_rank": 0.0, "cond": 1.0}
        tol = max(min_rel_eig * ev_max, 1.0e-30)
        active = g_reg > tol
        safe_g = torch.where(active, g_reg, torch.ones_like(g_reg))
        g_sqrt = torch.where(active, torch.sqrt(safe_g), torch.zeros_like(g_reg))
        g_pinv = torch.where(active, 1.0 / torch.sqrt(safe_g), torch.zeros_like(g_reg))
        eff_rank = int(active.sum().item())
        min_act = float(g_reg[active].amin().item()) if eff_rank > 0 else 0.0
        cond = (ev_max / min_act) if min_act > 0.0 else 1.0
        return g_sqrt, g_pinv, {
            "ridge": r_val,
            "min_eig_raw": ev_min_raw,
            "min_eig_active": min_act,
            "max_eig": ev_max,
            "effective_rank": float(eff_rank),
            "cond": cond,
        }


def _spd_sqrt_and_inv_sqrt_f64(
    mat: torch.Tensor,
    *,
    ridge: float = 0.0,
    min_rel_eig: float = 1.0e-12,
    name: str = "metric",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute exact symmetric FP64 `(M_reg^{1/2}, M_reg^{+1/2})` via `eigh` with scale-aware
    nullspace stabilization (`B7`) and strict rejection of negative-definite inputs (`N9`)."""
    if mat.ndim != 2 or int(mat.size(0)) != int(mat.size(1)):
        raise ValueError(f"{name} must be square 2D tensor, got {tuple(mat.shape)}")
    with _no_autocast_ctx():
        m64 = mat.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(m64).all().item()):
            raise ValueError(f"{name} contains non-finite entries")
        m_sym = 0.5 * (m64 + m64.transpose(0, 1))
        d = int(m_sym.size(0))
        r_val = _validate_float(ridge, "ridge", min_val=0.0)
        if d == 0:
            emp = torch.empty((0, 0), device=m_sym.device, dtype=torch.float64)
            return emp, emp, {"ridge": r_val, "min_eig_raw": 0.0, "max_eig": 0.0, "effective_rank": 0.0, "cond": 1.0}
        # Validate PSD BEFORE adding ridge so negative-definite `-I` is ALWAYS rejected (`N9`)!
        evals_raw, evecs = torch.linalg.eigh(m_sym)
        ev_max_raw = float(evals_raw.amax().item())
        ev_min_raw = float(evals_raw.amin().item())
        if (ev_max_raw > 0.0 and ev_min_raw < -1.0e-7 * ev_max_raw) or (ev_max_raw <= 0.0 and ev_min_raw < -1.0e-15):
            raise ValueError(f"{name} is not positive semidefinite (min_eig={ev_min_raw:.3e}, max_eig={ev_max_raw:.3e})")
        # Shift eigenvalues cleanly by ridge (exact since evecs of M + r*I == evecs of M!)
        evals = evals_raw.clamp(min=0.0) + r_val
        ev_max = float(evals.amax().item())
        if ev_max <= 0.0:
            z = torch.zeros((d, d), device=m_sym.device, dtype=torch.float64)
            return z, z, {"ridge": r_val, "min_eig_raw": ev_min_raw, "max_eig": 0.0, "effective_rank": 0.0, "cond": 1.0}
        tol = max(min_rel_eig * ev_max, 1.0e-30)
        active = evals > tol
        safe_ev = torch.where(active, evals, torch.ones_like(evals))
        sqrt_ev = torch.where(active, torch.sqrt(safe_ev), torch.zeros_like(evals))
        inv_sqrt_ev = torch.where(active, 1.0 / torch.sqrt(safe_ev), torch.zeros_like(evals))
        m_sqrt = (evecs * sqrt_ev.unsqueeze(0)) @ evecs.transpose(0, 1)
        m_inv = (evecs * inv_sqrt_ev.unsqueeze(0)) @ evecs.transpose(0, 1)
        m_sqrt = 0.5 * (m_sqrt + m_sqrt.transpose(0, 1))
        m_inv = 0.5 * (m_inv + m_inv.transpose(0, 1))
        eff_rank = int(active.sum().item())
        min_act = float(evals[active].amin().item()) if eff_rank > 0 else 0.0
        cond = (ev_max / min_act) if min_act > 0.0 else 1.0
        return m_sqrt, m_inv, {
            "ridge": r_val,
            "min_eig_raw": ev_min_raw,
            "min_eig_active": min_act,
            "max_eig": ev_max,
            "effective_rank": float(eff_rank),
            "cond": cond,
        }


class NativeDepthwiseConv1dV73(nn.Module):
    """Exact-real native teacher causal depthwise Conv1d + exact `F.silu` (`kernel_size` params/ch).

    Replaces the 17-parameter `SegConjConv4SiLU` polynomial expansion on zero-backprop paths,
    recovering `(17 - 4) = 13` parameters per Delta conv channel with exact-real operator identity:
      - `Qwen3.5-0.8B` (`18` Delta layers × `6,144` channels): **`+1,437,696` exact-real params**
      - `Qwen3.5-4B`   (`24` Delta layers × `8,192` channels): **`+2,555,904` exact-real params**
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 4,
        *,
        bias: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.channels = _validate_int(channels, "channels", min_val=1)
        self.kernel_size = _validate_int(kernel_size, "kernel_size", min_val=1)
        factory_kw: dict[str, Any] = {}
        if device is not None:
            factory_kw["device"] = device
        if dtype is not None:
            factory_kw["dtype"] = dtype
        self.weight = nn.Parameter(torch.zeros((self.channels, 1, self.kernel_size), **factory_kw))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros((self.channels,), **factory_kw))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, *, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Causal depthwise conv1d + exact `F.silu` on `[B, T, C]` with optional packed `doc_ids`."""
        if x.ndim != 3 or int(x.size(2)) != self.channels:
            raise ValueError(f"Expected x [B, T, {self.channels}], got {tuple(x.shape)}")
        bsz, t_len, ch = x.shape
        if bsz == 0 or t_len == 0:
            return x.clone()
        k = self.kernel_size
        x_bct = x.transpose(1, 2)  # [B, C, T]
        if doc_ids is None or k == 1:
            x_pad = F.pad(x_bct, (k - 1, 0))
            y_bct = F.conv1d(x_pad, self.weight, bias=self.bias, groups=ch)
            return F.silu(y_bct.transpose(1, 2))
        if doc_ids.is_floating_point() or doc_ids.is_complex() or doc_ids.dtype == torch.bool:
            raise TypeError(f"doc_ids must have an integer dtype, got {doc_ids.dtype}")
        if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, t_len):
            raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != ({bsz}, {t_len})")
        # B1: Convert raw doc_ids into monotonically non-decreasing contiguous segment IDs
        # (matching `chord_v70_macroblock._compute_doc_segment_ids`) so reused IDs like [-1, 3, -1]
        # or [0, 1, 0] NEVER reconnect across intervening segments!
        doc_l = doc_ids.to(device=x.device, dtype=torch.long)
        changes = torch.zeros((bsz, t_len), device=x.device, dtype=torch.long)
        if t_len > 1:
            changes[:, 1:] = (doc_l[:, 1:] != doc_l[:, :-1]).to(dtype=torch.long)
        seg_id = changes.cumsum(dim=1)
        x_pad = F.pad(x_bct, (k - 1, 0))
        seg_pad = F.pad(seg_id, (k - 1, 0), value=-1)
        pos_idx = torch.arange(t_len, device=x.device, dtype=torch.long).unsqueeze(0)  # [1, T]
        acc_dt = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        w_ck = self.weight[:, 0, :].to(dtype=acc_dt)  # [C, k]
        acc = torch.zeros(x_bct.shape, device=x.device, dtype=acc_dt)
        for tap in range(k):
            # tap=0 is lag=(k-1), ..., tap=k-1 is lag=0 (current token)
            lag = k - 1 - tap
            x_shift = x_pad[:, :, tap : tap + t_len]
            s_shift = seg_pad[:, tap : tap + t_len]
            in_bounds = pos_idx >= lag
            same = (in_bounds & (s_shift == seg_id)).unsqueeze(1)
            x_masked = torch.where(same, x_shift, torch.zeros_like(x_shift)).to(dtype=acc_dt)
            acc = acc + x_masked * w_ck[:, tap].view(1, ch, 1)
        if self.bias is not None:
            acc = acc + self.bias.to(dtype=acc_dt).view(1, ch, 1)
        return F.silu(acc.to(dtype=x.dtype).transpose(1, 2))

    @torch.no_grad()
    def load_from_silu_conv1d(
        self,
        weight_conv1d: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        activate_third_branch: bool = False,
    ) -> None:
        """B1: Transactional ATG transplant hook matching `SegConjConv4SiLU.load_from_silu_conv1d`
        (`atg_transport_v70.py:12623`), preserving exact-real native Conv1d + SiLU weights."""
        del activate_third_branch
        if weight_conv1d.ndim != 3 or tuple(weight_conv1d.shape) != (self.channels, 1, self.kernel_size):
            raise ValueError(
                f"Expected weight_conv1d [{self.channels}, 1, {self.kernel_size}], got {tuple(weight_conv1d.shape)}"
            )
        if not bool(torch.isfinite(weight_conv1d).all().item()):
            raise ValueError("weight_conv1d contains non-finite values")
        w_cast = weight_conv1d.detach().to(device=self.weight.device, dtype=self.weight.dtype).clone()
        if not bool(torch.isfinite(w_cast).all().item()):
            raise ValueError(f"weight_conv1d became non-finite after cast to {self.weight.dtype}")
        b_cast: torch.Tensor | None = None
        if bias is not None:
            if self.bias is None:
                raise ValueError("bias provided but NativeDepthwiseConv1dV73 was initialized with bias=False")
            if bias.ndim != 1 or tuple(bias.shape) != (self.channels,):
                raise ValueError(f"Expected bias [{self.channels}], got {tuple(bias.shape)}")
            if not bool(torch.isfinite(bias).all().item()):
                raise ValueError("bias contains non-finite values")
            b_cast = bias.detach().to(device=self.bias.device, dtype=self.bias.dtype).clone()
            if not bool(torch.isfinite(b_cast).all().item()):
                raise ValueError(f"bias became non-finite after cast to {self.bias.dtype}")
        self.weight.copy_(w_cast)
        if self.bias is not None:
            if b_cast is not None:
                self.bias.copy_(b_cast)
            else:
                self.bias.zero_()

    @staticmethod
    def seg_conj_conv_recovery_params(num_delta_layers: int, conv_channels: int, *, expanded_params_per_ch: int = 17, native_params_per_ch: int = 4) -> int:
        n_l = _validate_int(num_delta_layers, "num_delta_layers", min_val=0)
        ch = _validate_int(conv_channels, "conv_channels", min_val=1)
        return n_l * ch * (int(expanded_params_per_ch) - int(native_params_per_ch))


@dataclass(frozen=True)
class Sub5CandidateSpecV73:
    """Exact integer parameter specification for a 3-family sub-5% zero-backprop candidate."""

    name: str
    model_scale: str
    teacher_params: int
    target_max_params: int
    vocab_size: int
    d_model: int
    v_head: int
    tier_sizes: tuple[int, ...]
    tier_ranks: tuple[int, ...]
    use_tail_bias: bool
    use_tail_scale: bool
    use_input_mean: bool
    semitied_residual_rank: int
    num_delta_layers: int
    delta_conv_channels: int
    delta_stack_shape: tuple[int, int]  # (m_delta, n_in)
    num_delta_stacks_factored: int
    delta_stack_rank: int
    num_attn_layers: int
    attn_stack_shape: tuple[int, int]  # (m_attn, n_in)
    num_attn_stacks_factored: int
    attn_stack_rank: int
    ffn_group_width: int
    num_ffn_groups_removed: int
    num_total_layers: int
    teacher_ffn_width: int
    native_conv_enabled: bool = True

    def vocab_params(self) -> int:
        v_tail = sum(self.tier_sizes)
        if self.v_head + v_tail != self.vocab_size:
            raise ValueError(f"v_head({self.v_head}) + sum(tier_sizes)({v_tail}) != vocab_size({self.vocab_size})")
        if len(self.tier_sizes) != len(self.tier_ranks):
            raise ValueError("len(tier_sizes) != len(tier_ranks)")
        r_max = max(self.tier_ranks) if self.tier_ranks else 0
        p = self.v_head * self.d_model + (self.d_model * r_max if v_tail > 0 else 0)
        for n_k, r_k in zip(self.tier_sizes, self.tier_ranks):
            p += n_k * r_k
        if self.use_tail_bias:
            p += v_tail
        if self.use_tail_scale:
            p += v_tail
        if self.use_input_mean:
            p += self.d_model
        if self.semitied_residual_rank > 0:
            p += self.semitied_residual_rank * (v_tail + self.d_model)
        return int(p)

    def vocab_removed_params(self) -> int:
        return self.vocab_size * self.d_model - self.vocab_params()

    def delta_mixer_removed_params(self) -> int:
        if self.num_delta_stacks_factored == 0:
            return 0
        m, n = self.delta_stack_shape
        per_layer = m * n - self.delta_stack_rank * (m + n)
        return self.num_delta_stacks_factored * per_layer

    def attn_mixer_removed_params(self) -> int:
        if self.num_attn_stacks_factored == 0:
            return 0
        m, n = self.attn_stack_shape
        per_layer = m * n - self.attn_stack_rank * (m + n)
        return self.num_attn_stacks_factored * per_layer

    def ffn_group_params(self) -> int:
        return 3 * self.d_model * self.ffn_group_width

    def ffn_removed_params(self) -> int:
        return self.num_ffn_groups_removed * self.ffn_group_params()

    def seg_conj_conv_extra_params(self) -> int:
        if self.native_conv_enabled:
            return 0
        return NativeDepthwiseConv1dV73.seg_conj_conv_recovery_params(self.num_delta_layers, self.delta_conv_channels)

    def total_removed_params(self) -> int:
        return (
            self.vocab_removed_params()
            + self.delta_mixer_removed_params()
            + self.attn_mixer_removed_params()
            + self.ffn_removed_params()
            - self.seg_conj_conv_extra_params()
        )

    def student_params(self) -> int:
        return self.teacher_params - self.total_removed_params()

    def mean_ffn_width(self) -> float:
        total_w = self.num_total_layers * self.teacher_ffn_width - self.num_ffn_groups_removed * self.ffn_group_width
        return float(total_w) / float(self.num_total_layers)

    def to_ledger_dict(self) -> dict[str, Any]:
        p_s = self.student_params()
        return {
            "name": self.name,
            "model_scale": self.model_scale,
            "teacher_params": self.teacher_params,
            "target_max_params": self.target_max_params,
            "student_params": p_s,
            "meets_20pct_budget": (p_s <= self.target_max_params),
            "param_reduction_pct": round(100.0 * (1.0 - float(p_s) / float(self.teacher_params)), 4),
            "vocab_params": self.vocab_params(),
            "vocab_removed_params": self.vocab_removed_params(),
            "delta_mixer_removed_params": self.delta_mixer_removed_params(),
            "attn_mixer_removed_params": self.attn_mixer_removed_params(),
            "ffn_removed_params": self.ffn_removed_params(),
            "seg_conj_conv_recovered_params": NativeDepthwiseConv1dV73.seg_conj_conv_recovery_params(
                self.num_delta_layers, self.delta_conv_channels
            ),
            "native_conv_enabled": self.native_conv_enabled,
            "mean_ffn_width": round(self.mean_ffn_width(), 2),
        }


def get_monograph_reference_candidates_v73() -> dict[str, Sub5CandidateSpecV73]:
    """Exact Astra Monograph (§3.1 & §3.2) candidate architectures for `Qwen3.5-0.8B` & `Qwen3.5-4B`."""
    tier_sizes_248k = (26_944, 40_416, 67_360, 80_832)  # sum = 215,552; + 32,768 = 248,320!
    common_0p8b: dict[str, Any] = dict(
        model_scale="Qwen3.5-0.8B",
        teacher_params=752_393_024,
        target_max_params=601_914_419,
        vocab_size=248_320,
        d_model=1024,
        v_head=32_768,
        tier_sizes=tier_sizes_248k,
        tier_ranks=(640, 448, 352, 288),
        use_tail_bias=True,
        use_tail_scale=True,
        use_input_mean=True,
        num_delta_layers=18,
        delta_conv_channels=6144,
        delta_stack_shape=(8192, 1024),
        num_attn_layers=6,
        attn_stack_shape=(5120, 1024),
        ffn_group_width=128,
        num_total_layers=24,
        teacher_ffn_width=3584,
        native_conv_enabled=True,
    )
    common_4b: dict[str, Any] = dict(
        model_scale="Qwen3.5-4B",
        teacher_params=4_205_751_296,
        target_max_params=3_364_601_036,
        vocab_size=248_320,
        d_model=2560,
        v_head=32_768,
        tier_sizes=tier_sizes_248k,
        tier_ranks=(1600, 1120, 880, 720),
        use_tail_bias=True,
        use_tail_scale=True,
        use_input_mean=True,
        semitied_residual_rank=0,
        num_delta_layers=24,
        delta_conv_channels=8192,
        delta_stack_shape=(12288, 2560),
        num_attn_layers=8,
        attn_stack_shape=(10240, 2560),
        ffn_group_width=128,
        num_total_layers=32,
        teacher_ffn_width=9216,
        native_conv_enabled=True,
    )
    return {
        "0p8b_candidate_a": Sub5CandidateSpecV73(
            name="0p8b_candidate_a",
            semitied_residual_rank=0,
            num_delta_stacks_factored=0,
            delta_stack_rank=832,
            num_attn_stacks_factored=0,
            attn_stack_rank=800,
            num_ffn_groups_removed=34,
            **common_0p8b,
        ),
        "0p8b_candidate_b": Sub5CandidateSpecV73(
            name="0p8b_candidate_b",
            semitied_residual_rank=0,
            num_delta_stacks_factored=6,
            delta_stack_rank=832,
            num_attn_stacks_factored=2,
            attn_stack_rank=800,
            num_ffn_groups_removed=21,
            **common_0p8b,
        ),
        "0p8b_candidate_c": Sub5CandidateSpecV73(
            name="0p8b_candidate_c",
            semitied_residual_rank=4,
            num_delta_stacks_factored=6,
            delta_stack_rank=832,
            num_attn_stacks_factored=2,
            attn_stack_rank=800,
            num_ffn_groups_removed=24,
            **common_0p8b,
        ),
        "4b_candidate_4a": Sub5CandidateSpecV73(
            name="4b_candidate_4a",
            num_delta_stacks_factored=0,
            delta_stack_rank=1920,
            num_attn_stacks_factored=0,
            attn_stack_rank=1856,
            num_ffn_groups_removed=509,
            **common_4b,
        ),
        "4b_candidate_4b": Sub5CandidateSpecV73(
            name="4b_candidate_4b",
            num_delta_stacks_factored=24,
            delta_stack_rank=1920,
            num_attn_stacks_factored=8,
            attn_stack_rank=1856,
            num_ffn_groups_removed=417,
            **common_4b,
        ),
    }


def solve_three_family_budget_dp_v73(
    components: Sequence[vc73.ComponentSpecV73],
    budget_params: int,
    *,
    quantum: int | None = None,
    max_bins: int = 65536,
    device: torch.device | str | None = None,
) -> tuple[vc73.JointDPResultV73, bool]:
    """Solve & certify the exact 3-family (Vocab + FFN + Shared-Input Mixer) Bellman DP via cleared
    `vocab_compression_v73.solve_joint_compression_dp_v73` and `verify_joint_bellman_certificate_v73`."""
    mb = _validate_int(max_bins, "max_bins", min_val=1)
    dp_res = vc73.solve_joint_compression_dp_v73(
        components,
        int(budget_params),
        quantum=quantum,
        max_bins=mb,
        device=device,
    )
    cert_ok = vc73.verify_joint_bellman_certificate_v73(components, dp_res)
    if not cert_ok:
        raise RuntimeError("3-family Bellman DP certificate failed verification")
    return dp_res, cert_ok


# ============================================================================
# SECTION 2: Streamed 64K-256K Vocab Statistics & Conjugate Dirichlet Shrinkage
#            (Booster I)
# ============================================================================


class StreamedVocabStatsV73:
    """Zero-`[N, V]` device-resident streaming collector for large (`64K–256K` tokens) vocabulary
    calibration statistics (`H_out`, `p_out_sum`, `p_out_sq_sum`, `input_counts`) with zero
    inner-loop host syncs, zero `nonzero`, and zero bool-mask `index`."""

    def __init__(self, vocab_size: int, d_model: int, *, device: torch.device) -> None:
        self.vocab_size = _validate_int(vocab_size, "vocab_size", min_val=1)
        self.d_model = _validate_int(d_model, "d_model", min_val=1)
        self.device = device
        self.h_out_gram = torch.zeros((self.d_model, self.d_model), device=device, dtype=torch.float64)
        self.h_sum = torch.zeros((self.d_model,), device=device, dtype=torch.float64)
        self.p_out_sum = torch.zeros((self.vocab_size,), device=device, dtype=torch.float64)
        self.p_out_sq_sum = torch.zeros((self.vocab_size,), device=device, dtype=torch.float64)
        self.input_counts = torch.zeros((self.vocab_size,), device=device, dtype=torch.long)
        self.n_tokens_out = torch.zeros((), device=device, dtype=torch.long)
        self.n_tokens_in = torch.zeros((), device=device, dtype=torch.long)
        self.has_nonfinite = torch.zeros((), device=device, dtype=torch.bool)

    @torch.no_grad()
    def update(
        self,
        h_teacher: torch.Tensor,
        w_teacher: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        bias_teacher: torch.Tensor | None = None,
        tok_chunk_size: int = 256,
        vocab_chunk_size: int = 16384,
        logit_compute_dtype: torch.dtype = torch.float64,
    ) -> None:
        """Accumulate exact FP64 online-softmax teacher marginals, second moments, hidden Gram, and
        input token counts in bounded `(tok_chunk_size, vocab_chunk_size)` tiles (0 `[N, V]` allocs).

        B2: Projects teacher logits in `logit_compute_dtype` (default FP64, configurable FP32/FP64)
        to prevent pre-FP64 FP16 overflow, centers common `bias_teacher` offsets, and tracks nonfinite
        active logits/inputs on-device with zero inner-loop host syncs (rejected in `finalize()`)."""
        t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
        v_chk = _effective_vocab_chunk(vocab_chunk_size, self.vocab_size)
        if logit_compute_dtype not in (torch.float32, torch.float64):
            raise ValueError(f"logit_compute_dtype must be float32 or float64, got {logit_compute_dtype}")
        if h_teacher.ndim < 2 or int(h_teacher.size(-1)) != self.d_model:
            raise ValueError(f"Expected h_teacher[..., {self.d_model}], got {tuple(h_teacher.shape)}")
        if w_teacher.ndim != 2 or tuple(w_teacher.shape) != (self.vocab_size, self.d_model):
            raise ValueError(f"Expected w_teacher ({self.vocab_size}, {self.d_model}), got {tuple(w_teacher.shape)}")
        if bias_teacher is not None and (bias_teacher.ndim != 1 or int(bias_teacher.size(0)) != self.vocab_size):
            raise ValueError(f"Expected bias_teacher ({self.vocab_size},), got {tuple(bias_teacher.shape)}")

        dev = self.device
        ht_2d = h_teacher.detach().to(device=dev).reshape(-1, self.d_model)
        wt = w_teacher.detach().to(device=dev)
        bt64: torch.Tensor | None = None
        if bias_teacher is not None:
            bt_raw = bias_teacher.detach().to(device=dev, dtype=torch.float64)
            self.has_nonfinite = self.has_nonfinite | (~torch.isfinite(bt_raw).all())
            # Shift-invariant centering prevents loss of logit diffs under huge common bias offsets (e.g. 1e16)!
            bt_ref = bt_raw.amax()
            bt64 = bt_raw - bt_ref
        n_tot = int(ht_2d.size(0))

        if valid_mask is not None:
            vm_1d = valid_mask.detach().to(device=dev).reshape(-1).ne(0)
            if int(vm_1d.size(0)) != n_tot:
                raise ValueError(f"valid_mask numel={int(vm_1d.size(0))} != n_tot={n_tot}")
        else:
            vm_1d = torch.ones((n_tot,), device=dev, dtype=torch.bool)

        if input_ids is not None:
            ids_1d = input_ids.detach().to(device=dev, dtype=torch.long).reshape(-1)
            in_ok = (ids_1d >= 0) & (ids_1d < self.vocab_size)
            if int(ids_1d.size(0)) == n_tot:
                in_ok = in_ok & vm_1d
            safe_ids = torch.where(in_ok, ids_1d, torch.zeros_like(ids_1d))
            ones_in = in_ok.to(dtype=torch.long)
            self.input_counts.scatter_add_(0, safe_ids, ones_in)
            self.n_tokens_in = self.n_tokens_in + ones_in.sum()

        if n_tot == 0:
            return

        with _no_autocast_ctx():
            for t0 in range(0, n_tot, t_chk):
                t1 = min(n_tot, t0 + t_chk)
                m_c = t1 - t0
                vc = vm_1d[t0:t1]
                vc_f64 = vc.to(dtype=torch.float64)
                hc_raw = ht_2d[t0:t1]
                # Track non-finite active hidden rows without leaking masked-out NaNs!
                self.has_nonfinite = self.has_nonfinite | (vc & (~torch.isfinite(hc_raw).all(dim=-1))).any()
                hc_safe = torch.where(vc.unsqueeze(-1), hc_raw, torch.zeros_like(hc_raw))
                hc64 = hc_safe.to(dtype=torch.float64)
                self.h_out_gram = self.h_out_gram + hc64.transpose(0, 1) @ hc64
                self.h_sum = self.h_sum + hc64.sum(dim=0)
                self.n_tokens_out = self.n_tokens_out + vc.to(dtype=torch.long).sum()

                # Pass 1: Exact running max & sum_exp in FP64 using safe `logit_compute_dtype` GEMM
                max_z = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
                sum_e = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                hc_proj = hc_safe.to(dtype=logit_compute_dtype)
                for v0 in range(0, self.vocab_size, v_chk):
                    v1 = min(self.vocab_size, v0 + v_chk)
                    zc = F.linear(hc_proj, wt[v0:v1].to(dtype=logit_compute_dtype)).to(dtype=torch.float64)
                    if bt64 is not None:
                        zc = zc + bt64[v0:v1].unsqueeze(0)
                    self.has_nonfinite = self.has_nonfinite | (vc & (~torch.isfinite(zc).all(dim=-1))).any()
                    mc = zc.amax(dim=-1)
                    nm = torch.maximum(max_z, mc)
                    prev_sc = torch.where(torch.isfinite(max_z), torch.exp((max_z - nm).clamp(max=0.0)), torch.zeros_like(max_z))
                    sum_e = sum_e * prev_sc + torch.exp((zc - nm.unsqueeze(-1)).clamp(max=0.0)).sum(dim=-1)
                    max_z = nm
                log_z = torch.log(sum_e.clamp(min=1.0e-300))

                # Pass 2: Accumulate exact p_out_sum and p_out_sq_sum on active rows
                vc_col = vc_f64.unsqueeze(-1)
                for v0 in range(0, self.vocab_size, v_chk):
                    v1 = min(self.vocab_size, v0 + v_chk)
                    zc = F.linear(hc_proj, wt[v0:v1].to(dtype=logit_compute_dtype)).to(dtype=torch.float64)
                    if bt64 is not None:
                        zc = zc + bt64[v0:v1].unsqueeze(0)
                    pc = torch.exp(((zc - max_z.unsqueeze(-1)) - log_z.unsqueeze(-1)).clamp(max=0.0)) * vc_col
                    self.p_out_sum[v0:v1] = self.p_out_sum[v0:v1] + pc.sum(dim=0)
                    self.p_out_sq_sum[v0:v1] = self.p_out_sq_sum[v0:v1] + (pc * pc).sum(dim=0)

    def finalize(self) -> dict[str, Any]:
        """Return exact normalized FP64 statistics and sparsity diagnostics."""
        if bool(self.has_nonfinite.item()):
            raise ValueError("StreamedVocabStatsV73 encountered non-finite active hidden states, weights, biases, or logits")
        n_out = int(self.n_tokens_out.item())
        n_in = int(self.n_tokens_in.item())
        if n_out <= 0:
            raise RuntimeError("StreamedVocabStatsV73.finalize() called with 0 valid output tokens")
        inv_out = 1.0 / float(n_out)
        h_out = self.h_out_gram * inv_out
        h_out = 0.5 * (h_out + h_out.transpose(0, 1))
        h_mean = self.h_sum * inv_out
        p_out = self.p_out_sum * inv_out
        p_out = p_out / p_out.sum().clamp(min=1.0e-300)
        # Empirical variance of sample mean: Var(p_bar_v) = sum_i (p_i(v) - p_bar_v)^2 / (N * (N - 1))
        if n_out > 1:
            ss_centered = (self.p_out_sq_sum - float(n_out) * (p_out * p_out)).clamp(min=0.0)
            var_p_out_mean = ss_centered / float(n_out * (n_out - 1))
        else:
            var_p_out_mean = torch.zeros_like(p_out)

        if n_in > 0:
            p_in_emp = self.input_counts.to(dtype=torch.float64) / float(n_in)
            zero_in_cnt = int((self.input_counts == 0).sum().item())
            zero_in_frac = float(zero_in_cnt) / float(self.vocab_size)
        else:
            p_in_emp = torch.full((self.vocab_size,), 1.0 / float(self.vocab_size), device=self.device, dtype=torch.float64)
            zero_in_cnt = self.vocab_size
            zero_in_frac = 1.0

        return {
            "h_out": h_out,
            "h_mean": h_mean,
            "p_out": p_out,
            "p_out_sum": self.p_out_sum.clone(),
            "var_p_out_mean": var_p_out_mean,
            "input_counts": self.input_counts.clone(),
            "p_in_emp": p_in_emp,
            "n_tokens_out": n_out,
            "n_tokens_in": n_in,
            "zero_input_token_count": zero_in_cnt,
            "zero_input_token_fraction": zero_in_frac,
        }


def build_multidomain_prior_v73(
    vocab_size: int,
    domain_priors: Sequence[tuple[float, torch.Tensor]] | None = None,
    *,
    background_eps: float = 1.0e-4,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build strictly positive normalized multi-domain prior `pi = (1 - eps) sum_d w_d pi^(d) + eps / V`."""
    v_sz = _validate_int(vocab_size, "vocab_size", min_val=1)
    bg = _validate_float(background_eps, "background_eps", min_val=0.0, max_val=1.0)
    dev = device if device is not None else (domain_priors[0][1].device if domain_priors else torch.device("cpu"))
    unif = torch.full((v_sz,), 1.0 / float(v_sz), device=dev, dtype=torch.float64)
    if not domain_priors:
        return unif
    acc = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    w_sum = 0.0
    for idx, (w_d, pi_d) in enumerate(domain_priors):
        wf = _validate_float(w_d, f"domain_priors[{idx}].weight", min_val=0.0)
        if pi_d.ndim != 1 or int(pi_d.size(0)) != v_sz:
            raise ValueError(f"domain_priors[{idx}] shape {tuple(pi_d.shape)} != ({v_sz},)")
        p64 = pi_d.detach().to(device=dev, dtype=torch.float64)
        if not bool(torch.isfinite(p64).all().item()) or bool((p64 < 0.0).any().item()):
            raise ValueError(f"domain_priors[{idx}] must be finite non-negative")
        s_p = float(p64.sum().item())
        if s_p <= 0.0:
            raise ValueError(f"domain_priors[{idx}] has zero total mass")
        acc = acc + wf * (p64 / s_p)
        w_sum += wf
    if w_sum <= 0.0:
        raise ValueError("Sum of domain prior weights must be > 0")
    mix = acc / w_sum
    out = (1.0 - bg) * mix + bg * unif
    return out / out.sum()


def apply_conjugate_dirichlet_shrinkage_v73(
    counts_or_mass_sums: torch.Tensor,
    total_n: float | int,
    *,
    prior_pi: torch.Tensor | None = None,
    tau: float = 1000.0,
) -> tuple[torch.Tensor, float]:
    """Exact conjugate Dirichlet posterior mean `p_hat = (n + tau * pi) / (N + tau)` (Booster I)."""
    n_f = _validate_float(total_n, "total_n", min_val=0.0, strict_min=True)
    tau_f = _validate_float(tau, "tau", min_val=0.0)
    c64 = counts_or_mass_sums.detach().to(dtype=torch.float64)
    if c64.ndim != 1 or int(c64.size(0)) == 0:
        raise ValueError(f"counts_or_mass_sums must be non-empty 1D tensor, got {tuple(c64.shape)}")
    v_sz = int(c64.size(0))
    if prior_pi is None:
        pi = torch.full((v_sz,), 1.0 / float(v_sz), device=c64.device, dtype=torch.float64)
    else:
        pi = prior_pi.detach().to(device=c64.device, dtype=torch.float64)
        if tuple(pi.shape) != (v_sz,):
            raise ValueError(f"prior_pi shape {tuple(pi.shape)} != ({v_sz},)")
        pi = pi / pi.sum().clamp(min=1.0e-300)
    alpha = tau_f / (n_f + tau_f)
    p_hat = (c64 + tau_f * pi) / (n_f + tau_f)
    p_hat = p_hat.clamp(min=0.0)
    p_hat = p_hat / p_hat.sum().clamp(min=1.0e-300)
    return p_hat, alpha


def apply_variance_adaptive_shrinkage_v73(
    p_emp: torch.Tensor,
    var_p_emp: torch.Tensor,
    prior_pi: torch.Tensor,
    var_prior: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimum-variance token-wise linear shrinkage `alpha_v = s_emp^2 / (s_emp^2 + s_pi^2)` (Booster I)."""
    pe = p_emp.detach().to(dtype=torch.float64)
    ve = var_p_emp.detach().to(device=pe.device, dtype=torch.float64).clamp(min=0.0)
    pi = prior_pi.detach().to(device=pe.device, dtype=torch.float64)
    pi = pi / pi.sum().clamp(min=1.0e-300)
    if isinstance(var_prior, torch.Tensor):
        vp = var_prior.detach().to(device=pe.device, dtype=torch.float64).clamp(min=0.0)
    else:
        vp_f = _validate_float(var_prior, "var_prior", min_val=0.0)
        vp = torch.full_like(ve, vp_f)
    denom = ve + vp
    alpha_v = torch.where(denom > 0.0, ve / torch.where(denom > 0.0, denom, torch.ones_like(denom)), torch.zeros_like(ve))
    p_hat = ((1.0 - alpha_v) * pe + alpha_v * pi).clamp(min=0.0)
    p_hat = p_hat / p_hat.sum().clamp(min=1.0e-300)
    return p_hat, alpha_v


# ============================================================================
# SECTION 3: 4-Tier Nested Zipfian Tied Vocab (`MultiTierTiedVocabV73`) &
#            Boosters II, III, IV, V, VI
# ============================================================================


class _EvalSuiteIndexedHeadAdapter:
    """Lightweight `eval_suite_v73` `indexed_callable` adapter exposing ONLY `logits_for_ids` so
    `eval_suite_v73._HeadWrapperV73` streams arbitrary 4-tier + bias/scale/residual vocab heads
    with ZERO `[M, V]` allocations and exact cross-pass checksum verification."""

    def __init__(self, vocab_mod: MultiTierTiedVocabV73) -> None:
        self._mod = vocab_mod

    def logits_for_ids(self, h_2d: torch.Tensor, ids_c: torch.Tensor) -> torch.Tensor:
        return self._mod.logits_for_ids(h_2d, ids_c)


class MultiTierTiedVocabV73(nn.Module):
    """K-Tier (`K <= 4`) Nested Zipfian Tied Embedding + Output LM Head with optional:
      - Exact weighted softmax gauge centering (`input_mean [d]`, Booster V),
      - Packed tail-only marginal bias (`tail_bias [V_tail]`, Booster III),
      - Packed tail-only radial output scale (`tail_scale [V_tail]`, Booster IV),
      - Semi-tied low-rank output residual (`u_res [V_tail, r_delta]`, `b_res [d, r_delta]`, Booster VI).

    100% static-LUT, zero `nonzero`, zero bool-mask `index`, zero `[M, V]` materialization on
    `iter_lm_head_chunks` and `logits_for_ids`, `FakeTensorMode`-pure on CUDA!
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        v_head: int,
        tier_sizes: Sequence[int],
        tier_ranks: Sequence[int],
        *,
        use_tail_bias: bool = True,
        use_tail_scale: bool = False,
        use_input_mean: bool = False,
        semitied_residual_rank: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = _validate_int(vocab_size, "vocab_size", min_val=1)
        self.d_model = _validate_int(d_model, "d_model", min_val=1)
        self.v_head = _validate_int(v_head, "v_head", min_val=0)
        if len(tier_sizes) != len(tier_ranks):
            raise ValueError(f"len(tier_sizes)={len(tier_sizes)} != len(tier_ranks)={len(tier_ranks)}")
        if len(tier_sizes) > 4:
            raise ValueError(f"Supports at most 4 tail tiers, got {len(tier_sizes)}")
        t_sizes = tuple(_validate_int(s, f"tier_sizes[{i}]", min_val=0) for i, s in enumerate(tier_sizes))
        t_ranks = tuple(_validate_int(r, f"tier_ranks[{i}]", min_val=0) for i, r in enumerate(tier_ranks))
        for i in range(len(t_ranks)):
            if t_ranks[i] > self.d_model:
                raise ValueError(f"tier_ranks[{i}]={t_ranks[i]} > d_model={self.d_model}")
            if i > 0 and t_ranks[i] > t_ranks[i - 1]:
                raise ValueError(f"tier_ranks must be non-increasing (nested shared basis), got {t_ranks}")
        self.tier_sizes = t_sizes
        self.tier_ranks = t_ranks
        self.v_tail = sum(t_sizes)
        if self.v_head + self.v_tail != self.vocab_size:
            raise ValueError(f"v_head({self.v_head}) + sum(tier_sizes)({self.v_tail}) != vocab_size({self.vocab_size})")
        self.r_max = max(t_ranks) if (self.v_tail > 0 and t_ranks) else 0
        self.r_delta = _validate_int(semitied_residual_rank, "semitied_residual_rank", min_val=0)
        if self.r_delta > self.d_model:
            raise ValueError(f"semitied_residual_rank={self.r_delta} > d_model={self.d_model}")

        fkw: dict[str, Any] = {"dtype": dtype}
        if device is not None:
            fkw["device"] = device
        dev_t = device if device is not None else torch.device("cpu")

        self.e_head = nn.Parameter(torch.zeros((self.v_head, self.d_model), **fkw))
        self.basis = nn.Parameter(torch.zeros((self.d_model, self.r_max), **fkw))
        self.tier_codes = nn.ParameterList(
            [nn.Parameter(torch.zeros((n_k, r_k), **fkw)) for n_k, r_k in zip(t_sizes, t_ranks)]
        )
        if use_tail_bias and self.v_tail > 0:
            self.tail_bias: nn.Parameter | None = nn.Parameter(torch.zeros((self.v_tail,), **fkw))
        else:
            self.register_parameter("tail_bias", None)
        if use_tail_scale and self.v_tail > 0:
            self.tail_scale: nn.Parameter | None = nn.Parameter(torch.ones((self.v_tail,), **fkw))
        else:
            self.register_parameter("tail_scale", None)
        if use_input_mean:
            self.input_mean: nn.Parameter | None = nn.Parameter(torch.zeros((self.d_model,), **fkw))
        else:
            self.register_parameter("input_mean", None)
        if self.r_delta > 0 and self.v_tail > 0:
            self.u_res: nn.Parameter | None = nn.Parameter(torch.zeros((self.v_tail, self.r_delta), **fkw))
            self.b_res: nn.Parameter | None = nn.Parameter(torch.zeros((self.d_model, self.r_delta), **fkw))
        else:
            self.register_parameter("u_res", None)
            self.register_parameter("b_res", None)

        # Static routing LUTs (initialized to identity permutation; updated via set_permutation)
        self.register_buffer("perm", torch.arange(self.vocab_size, device=dev_t, dtype=torch.long))
        self.register_buffer("inv_perm", torch.arange(self.vocab_size, device=dev_t, dtype=torch.long))
        self.register_buffer("tier_id", torch.zeros((self.vocab_size,), device=dev_t, dtype=torch.long))
        self.register_buffer("slot_id", torch.zeros((self.vocab_size,), device=dev_t, dtype=torch.long))
        self.register_buffer("tail_slot_id", torch.zeros((self.vocab_size,), device=dev_t, dtype=torch.long))
        self._rebuild_routing_luts_from_perm(self.perm)

    @property
    def param_dtype(self) -> torch.dtype:
        return self.e_head.dtype

    @torch.no_grad()
    def _rebuild_routing_luts_from_perm(self, perm: torch.Tensor) -> None:
        dev = self.perm.device
        p_long = perm.detach().to(device=dev, dtype=torch.long)
        inv = torch.empty_like(p_long)
        inv.scatter_(0, p_long, torch.arange(self.vocab_size, device=dev, dtype=torch.long))
        self.perm.copy_(p_long)
        self.inv_perm.copy_(inv)

        # Packed position `pos = inv[orig_id]` determines tier (0=head, 1..K=tail tiers) and local slot
        pos = inv
        t_id = torch.zeros_like(pos)
        s_id = pos.clamp(min=0, max=max(0, self.v_head - 1))
        off = self.v_head
        for k_idx, n_k in enumerate(self.tier_sizes):
            in_k = (pos >= off) & (pos < off + n_k)
            t_id = torch.where(in_k, torch.full_like(pos, k_idx + 1), t_id)
            s_id = torch.where(in_k, (pos - off).clamp(min=0, max=max(0, n_k - 1)), s_id)
            off += n_k
        tail_s = (pos - self.v_head).clamp(min=0, max=max(0, self.v_tail - 1))
        self.tier_id.copy_(t_id)
        self.slot_id.copy_(s_id)
        self.tail_slot_id.copy_(tail_s)

    @torch.no_grad()
    def set_permutation(self, perm: torch.Tensor, *, verify_host: bool = True) -> None:
        """Install validated bijective token permutation `perm[packed_idx] = orig_id`."""
        if perm.ndim != 1 or int(perm.size(0)) != self.vocab_size:
            raise ValueError(f"perm must have shape ({self.vocab_size},), got {tuple(perm.shape)}")
        p_l = perm.detach().to(device=self.perm.device, dtype=torch.long)
        if verify_host:
            if not bool(
                torch.equal(torch.sort(p_l).values, torch.arange(self.vocab_size, device=p_l.device, dtype=torch.long))
            ):
                raise ValueError("perm is not a valid bijection of 0..vocab_size-1")
        self._rebuild_routing_luts_from_perm(p_l)

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def dense_baseline_parameters(self) -> int:
        return self.vocab_size * self.d_model

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Honest full memory breakdown separating learned parameters vs routing LUT buffers (§4.3)."""
        param_bytes = sum(int(p.numel()) * int(p.element_size()) for p in self.parameters())
        buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in self.buffers())
        return {
            "learned_param_bytes": param_bytes,
            "routing_buffer_bytes": buf_bytes,
            "total_deployed_bytes": param_bytes + buf_bytes,
        }

    def as_eval_suite_head(self) -> _EvalSuiteIndexedHeadAdapter:
        """Return a zero-`[M, V]` `eval_suite_v73` `indexed_callable` adapter for paired KL/PPL/NIAH."""
        return _EvalSuiteIndexedHeadAdapter(self)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Tied input embedding lookup (static LUT + `torch.where`, 0 `nonzero`, 0 bool-mask `index`).

        Always uses the tied base coordinates (+ `input_mean` if gauge-centered), strictly preserving
        base input scale even when output-specific `tail_scale`, `tail_bias`, or `u_res` are active!
        """
        orig_shape = tuple(token_ids.shape)
        ids_1d = token_ids.to(device=self.perm.device, dtype=torch.long).reshape(-1)
        t_id = self.tier_id.index_select(0, ids_1d)
        s_id = self.slot_id.index_select(0, ids_1d)

        n_tok = int(ids_1d.size(0))
        out = torch.zeros((n_tok, self.d_model), device=self.e_head.device, dtype=self.e_head.dtype)
        if self.v_head > 0:
            s_h = torch.where(t_id == 0, s_id, torch.zeros_like(s_id))
            e_h = F.embedding(s_h, self.e_head)
            out = torch.where((t_id == 0).unsqueeze(-1), e_h, out)
        for k_idx, (n_k, r_k) in enumerate(zip(self.tier_sizes, self.tier_ranks)):
            if n_k == 0 or r_k == 0:
                continue
            is_k = t_id == (k_idx + 1)
            s_k = torch.where(is_k, s_id, torch.zeros_like(s_id))
            c_k = F.embedding(s_k, self.tier_codes[k_idx])  # [N, r_k]
            e_k = F.linear(c_k, self.basis[:, :r_k])  # [N, d]
            out = torch.where(is_k.unsqueeze(-1), e_k, out)
        if self.input_mean is not None:
            out = out + self.input_mean.unsqueeze(0)
        return out.reshape(*orig_shape, self.d_model)

    def iter_lm_head_chunks(
        self,
        h: torch.Tensor,
        *,
        vocab_chunk_size: int = 16384,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Stream disjoint `(orig_token_ids [c], logits_chunk [M, c])` in packed order with ZERO
        `[M, V]` allocation (computes shared bottleneck `Q = h @ B` ONCE per call!)."""
        v_chk = _effective_vocab_chunk(vocab_chunk_size, self.vocab_size)
        if h.ndim < 1 or int(h.size(-1)) != self.d_model:
            raise ValueError(f"Expected h[..., {self.d_model}], got {tuple(h.shape)}")
        h_2d = h.reshape(-1, self.d_model).to(dtype=self.e_head.dtype)
        m_tok = int(h_2d.size(0))
        q_all = F.linear(h_2d, self.basis.transpose(0, 1)) if (self.v_tail > 0 and self.r_max > 0) else None
        q_res = (
            F.linear(h_2d, self.b_res.transpose(0, 1))
            if (self.u_res is not None and self.b_res is not None and self.r_delta > 0)
            else None
        )

        # 1. Exact head chunks (scale=1, bias=0, no output residual)
        for s0 in range(0, self.v_head, v_chk):
            s1 = min(self.v_head, s0 + v_chk)
            yield self.perm[s0:s1], F.linear(h_2d, self.e_head[s0:s1])

        # 2. Nested tail tiers 0 .. K-1
        packed_off = self.v_head
        tail_off = 0
        for k_idx, (n_k, r_k) in enumerate(zip(self.tier_sizes, self.tier_ranks)):
            u_k = self.tier_codes[k_idx]
            q_k = None if (q_all is None or r_k == 0) else q_all[:, :r_k]
            for i0 in range(0, n_k, v_chk):
                i1 = min(n_k, i0 + v_chk)
                ids_c = self.perm[packed_off + i0 : packed_off + i1]
                if q_k is not None:
                    z_c = F.linear(q_k, u_k[i0:i1])
                else:
                    z_c = torch.zeros((m_tok, i1 - i0), device=h_2d.device, dtype=h_2d.dtype)
                t0_c = tail_off + i0
                t1_c = tail_off + i1
                if q_res is not None and self.u_res is not None:
                    z_c = z_c + F.linear(q_res, self.u_res[t0_c:t1_c])
                if self.tail_scale is not None:
                    z_c = z_c * self.tail_scale[t0_c:t1_c].unsqueeze(0)
                if self.tail_bias is not None:
                    z_c = z_c + self.tail_bias[t0_c:t1_c].unsqueeze(0)
                yield ids_c, z_c
            packed_off += n_k
            tail_off += n_k

    def logits_for_ids(self, h_2d: torch.Tensor, ids_c: torch.Tensor) -> torch.Tensor:
        """Exact factorized logits `[M, c]` for arbitrary original IDs `ids_c` (bit-identical to
        `iter_lm_head_chunks`, 0 `nonzero`, 0 bool-mask `index`, 0 `[M, V]` allocation)."""
        if h_2d.ndim != 2 or int(h_2d.size(1)) != self.d_model:
            raise ValueError(f"Expected h_2d [M, {self.d_model}], got {tuple(h_2d.shape)}")
        h_in = h_2d.to(dtype=self.e_head.dtype)
        m_tok = int(h_in.size(0))
        ids_d = ids_c.to(device=self.perm.device, dtype=torch.long)
        c_len = int(ids_d.size(0))
        t_id = self.tier_id.index_select(0, ids_d)
        s_id = self.slot_id.index_select(0, ids_d)
        tail_s = self.tail_slot_id.index_select(0, ids_d)

        q_all = F.linear(h_in, self.basis.transpose(0, 1)) if (self.v_tail > 0 and self.r_max > 0) else None
        q_res = (
            F.linear(h_in, self.b_res.transpose(0, 1))
            if (self.u_res is not None and self.b_res is not None and self.r_delta > 0)
            else None
        )

        z = torch.zeros((m_tok, c_len), device=h_in.device, dtype=h_in.dtype)
        if self.v_head > 0:
            is_h = t_id == 0
            s_h = torch.where(is_h, s_id, torch.zeros_like(s_id))
            z_h = F.linear(h_in, F.embedding(s_h, self.e_head))
            z = torch.where(is_h.unsqueeze(0), z_h, z)

        for k_idx, (n_k, r_k) in enumerate(zip(self.tier_sizes, self.tier_ranks)):
            if n_k == 0 or r_k == 0 or q_all is None:
                continue
            is_k = t_id == (k_idx + 1)
            s_k = torch.where(is_k, s_id, torch.zeros_like(s_id))
            z_k = F.linear(q_all[:, :r_k], F.embedding(s_k, self.tier_codes[k_idx]))
            z = torch.where(is_k.unsqueeze(0), z_k, z)

        is_tail = (t_id > 0).unsqueeze(0)
        if self.v_tail > 0:
            if q_res is not None and self.u_res is not None:
                z_r = F.linear(q_res, F.embedding(tail_s, self.u_res))
                z = torch.where(is_tail, z + z_r, z)
            if self.tail_scale is not None:
                sc_c = self.tail_scale.index_select(0, tail_s).unsqueeze(0)
                z = torch.where(is_tail, z * sc_c, z)
            if self.tail_bias is not None:
                b_c = self.tail_bias.index_select(0, tail_s).unsqueeze(0)
                z = torch.where(is_tail, z + b_c, z)
        return z

    def forward_logits(self, h: torch.Tensor, *, vocab_chunk_size: int = 16384) -> torch.Tensor:
        """Assemble full `[..., V]` logits in original vocab order (for small-V tests only!)."""
        orig_lead = tuple(h.shape[:-1])
        h_2d = h.reshape(-1, self.d_model)
        m_tok = int(h_2d.size(0))
        out = torch.empty((m_tok, self.vocab_size), device=h_2d.device, dtype=self.e_head.dtype)
        for ids_c, z_c in self.iter_lm_head_chunks(h_2d, vocab_chunk_size=vocab_chunk_size):
            out.index_copy_(1, ids_c, z_c)
        return out.reshape(*orig_lead, self.vocab_size)


def solve_zipfian_waterfilling_ranks_v73(
    tier_weights: Sequence[float],
    singular_energies: Sequence[float],
    tier_sizes: Sequence[int],
    param_budget_tail_codes: int,
    *,
    rank_quantum: int = 1,
    min_rank: int = 0,
    max_rank: int | None = None,
) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Exact globally optimal bounded integer Pareto-frontier DP (`B8`) for K-tier nested Zipfian
    ranks `r_0 >= r_1 >= ... >= r_{K-1}` maximizing `sum_k w_k sum_{j < r_k} a_j` subject to
    `sum_k n_k r_k <= budget` (§2.11), even for arbitrary unequal indivisible tier costs."""
    k_cnt = len(tier_weights)
    if k_cnt == 0 or len(tier_sizes) != k_cnt:
        raise ValueError("tier_weights and tier_sizes must be non-empty and equal length")
    d_max = len(singular_energies)
    q_step = _validate_int(rank_quantum, "rank_quantum", min_val=1)
    r_lo = _validate_int(min_rank, "min_rank", min_val=0)
    r_hi = d_max if max_rank is None else min(d_max, _validate_int(max_rank, "max_rank", min_val=0))
    if r_lo > r_hi:
        raise ValueError(f"min_rank={r_lo} > max_rank={r_hi}")
    budget = _validate_int(param_budget_tail_codes, "param_budget_tail_codes", min_val=0)
    weights = [_validate_float(w, f"tier_weights[{i}]", min_val=0.0) for i, w in enumerate(tier_weights)]
    sizes = [_validate_int(s, f"tier_sizes[{i}]", min_val=1) for i, s in enumerate(tier_sizes)]
    energies = [_validate_float(e, f"singular_energies[{j}]", min_val=0.0) for j, e in enumerate(singular_energies)]
    energies_sorted = sorted(energies, reverse=True)

    min_spent = sum(s * r_lo for s in sizes)
    if min_spent > budget:
        raise ValueError(f"min_rank={r_lo} already spends {min_spent} > budget={budget}")

    # Build discrete monotone rank grid [r_lo, r_lo + q, ..., r_hi]
    cand_r = list(range(r_lo, r_hi + 1, q_step))
    if cand_r[-1] != r_hi:
        cand_r.append(r_hi)
    pref_e = [0.0]
    for e_val in energies_sorted:
        pref_e.append(pref_e[-1] + e_val)

    def _pareto_prune(states: list[tuple[int, float, tuple[int, ...]]]) -> list[tuple[int, float, tuple[int, ...]]]:
        if len(states) <= 1:
            return states
        # Sort by ascending spent_params, descending retained_energy
        states.sort(key=lambda s: (s[0], -s[1]))
        pruned: list[tuple[int, float, tuple[int, ...]]] = []
        best_e = -1.0
        for sp, en, tup in states:
            tol_e = 1.0e-15 * max(0.0, best_e)
            if (not pruned) or (en > best_e + tol_e):
                pruned.append((sp, en, tup))
                best_e = en
        return pruned

    # Exact DP sweeping tiers k = 0 .. K-1 with nested constraint r_{k-1} >= r_k
    n_cand = len(cand_r)
    # Suffix minimum remaining spend for tiers k+1 .. K-1 at r_lo (prunes infeasible partial states early)
    rem_min_spend = [0] * k_cnt
    for k_i in range(k_cnt - 2, -1, -1):
        rem_min_spend[k_i] = rem_min_spend[k_i + 1] + sizes[k_i + 1] * r_lo

    dp_tier: list[list[tuple[int, float, tuple[int, ...]]]] = [[] for _ in range(n_cand)]
    for ri, r_val in enumerate(cand_r):
        sp0 = sizes[0] * r_val
        if sp0 + rem_min_spend[0] <= budget:
            dp_tier[ri] = [(sp0, weights[0] * pref_e[r_val], (r_val,))]

    for k_i in range(1, k_cnt):
        next_tier: list[list[tuple[int, float, tuple[int, ...]]]] = [[] for _ in range(n_cand)]
        # Sweep r_k from highest to lowest so `suffix_prev` accumulates all prev_r >= r_k incrementally!
        suffix_prev: list[tuple[int, float, tuple[int, ...]]] = []
        rem_k = rem_min_spend[k_i]
        sz_k = sizes[k_i]
        w_k = weights[k_i]
        for ri in range(n_cand - 1, -1, -1):
            if dp_tier[ri]:
                suffix_prev = _pareto_prune(suffix_prev + dp_tier[ri])
            r_val = cand_r[ri]
            add_sp = sz_k * r_val
            add_en = w_k * pref_e[r_val]
            max_prev_sp = budget - add_sp - rem_k
            if max_prev_sp < 0 or not suffix_prev:
                continue
            cand_states: list[tuple[int, float, tuple[int, ...]]] = []
            for sp, en, tup in suffix_prev:
                if sp > max_prev_sp:
                    break
                cand_states.append((sp + add_sp, en + add_en, tup + (r_val,)))
            next_tier[ri] = _pareto_prune(cand_states)
        dp_tier = next_tier

    best_state: tuple[int, float, tuple[int, ...]] | None = None
    for states_r in dp_tier:
        for st_cur in states_r:
            if best_state is None:
                best_state = st_cur
            else:
                tol_b = 1.0e-15 * max(0.0, best_state[1], st_cur[1])
                if st_cur[1] > best_state[1] + tol_b or (
                    abs(st_cur[1] - best_state[1]) <= tol_b and st_cur[0] < best_state[0]
                ):
                    best_state = st_cur
    assert best_state is not None
    spent, total_retained, ranks_tup = best_state
    total_energy = sum(weights[i] * pref_e[d_max] for i in range(k_cnt))
    return ranks_tup, {
        "spent_tail_code_params": int(spent),
        "budget_tail_code_params": int(budget),
        "retained_weighted_energy": float(total_retained),
        "residual_weighted_energy": float(max(0.0, total_energy - total_retained)),
        "solver_mode": "exact_pareto_dp",
    }


@torch.no_grad()
def compile_multitier_vocab_v73(
    w_teacher: torch.Tensor,
    h_out: torch.Tensor,
    p_out: torch.Tensor,
    *,
    v_head: int,
    tier_sizes: Sequence[int],
    tier_ranks: Sequence[int],
    p_in: torch.Tensor | None = None,
    h_in: torch.Tensor | None = None,
    lambda_in: float = 0.0,
    row_ranking_scores: torch.Tensor | None = None,
    use_gauge_centering: bool = True,
    use_tail_bias: bool = True,
    use_tail_scale: bool = False,
    semitied_residual_rank: int = 0,
    ridge: float = 1.0e-6,
    deploy_dtype: torch.dtype | None = None,
) -> tuple[MultiTierTiedVocabV73, dict[str, Any]]:
    """Compile a K-tier (`K <= 4`) nested Zipfian `MultiTierTiedVocabV73` in exact FP64 with
    Booster V (weighted softmax gauge centering) and two-metric spectral projection."""
    if w_teacher.ndim != 2:
        raise ValueError(f"w_teacher must be 2D [V, d], got {tuple(w_teacher.shape)}")
    v_sz, d_model = int(w_teacher.size(0)), int(w_teacher.size(1))
    dev = w_teacher.device
    out_dt = w_teacher.dtype if deploy_dtype is None else deploy_dtype
    lam_in = _validate_float(lambda_in, "lambda_in", min_val=0.0)

    with _no_autocast_ctx():
        e64 = w_teacher.detach().to(device=dev, dtype=torch.float64)
        if not bool(torch.isfinite(e64).all().item()):
            raise ValueError("w_teacher contains non-finite entries")
        po64 = p_out.detach().to(device=dev, dtype=torch.float64)
        if tuple(po64.shape) != (v_sz,) or (not bool(torch.isfinite(po64).all().item())) or bool((po64 < 0.0).any().item()):
            raise ValueError(f"p_out must be finite non-negative ({v_sz},)")
        po_sum = float(po64.sum().item())
        if po_sum <= 0.0:
            raise ValueError("p_out has zero total mass")
        po64 = po64 / po_sum
        if p_in is not None:
            pi64 = p_in.detach().to(device=dev, dtype=torch.float64)
            if tuple(pi64.shape) != (v_sz,) or (not bool(torch.isfinite(pi64).all().item())) or bool((pi64 < 0.0).any().item()):
                raise ValueError(f"p_in must be finite non-negative ({v_sz},)")
            pi_sum = float(pi64.sum().item())
            if pi_sum <= 0.0:
                raise ValueError("p_in has zero total mass")
            pi64 = pi64 / pi_sum
        else:
            pi64 = po64

        ho64 = h_out.detach().to(device=dev, dtype=torch.float64)
        hi64 = (
            h_in.detach().to(device=dev, dtype=torch.float64)
            if h_in is not None
            else torch.eye(d_model, device=dev, dtype=torch.float64)
        )
        # Combined two-metric weighting: row weights & hidden metric
        w_row = po64 + lam_in * pi64
        w_row = w_row / w_row.sum().clamp(min=1.0e-300)
        h_comb = (ho64 + lam_in * hi64) / (1.0 + lam_in)
        h_sqrt, h_inv_sqrt, h_diag = _spd_sqrt_and_inv_sqrt_f64(h_comb, ridge=ridge, name="h_comb")

        # Booster V: Exact weighted softmax gauge centering (`E_tilde = E - 1 mu^T`)
        gauge_diag: dict[str, float] = {"enabled": float(use_gauge_centering)}
        if use_gauge_centering:
            s_w = float(w_row.sum().item())
            mu = (w_row.unsqueeze(-1) * e64).sum(dim=0) / max(s_w, 1.0e-300)  # [d]
            e_work = e64 - mu.unsqueeze(0)
            # Verify exact Pythagorean identity: sum w_v ||e_v||_H^2 = sum w_v ||e_v - mu||_H^2 + S ||mu||_H^2
            e_h_raw = (e64 @ h_sqrt).pow(2).sum(dim=-1)
            e_h_cent = (e_work @ h_sqrt).pow(2).sum(dim=-1)
            mu_h_sq = float(((mu @ h_sqrt) ** 2).sum().item())
            energy_raw = float((w_row * e_h_raw).sum().item())
            energy_cent = float((w_row * e_h_cent).sum().item())
            gauge_diag.update(
                {
                    "energy_raw": energy_raw,
                    "energy_centered": energy_cent,
                    "pythagorean_drop": s_w * mu_h_sq,
                    "pythagorean_identity_err": abs(energy_raw - (energy_cent + s_w * mu_h_sq)),
                }
            )
        else:
            mu = torch.zeros((d_model,), device=dev, dtype=torch.float64)
            e_work = e64

        # Token ranking permutation (descending importance -> exact head, then tiers 0..K-1)
        if row_ranking_scores is not None:
            scores = row_ranking_scores.detach().to(device=dev, dtype=torch.float64)
            if tuple(scores.shape) != (v_sz,):
                raise ValueError(f"row_ranking_scores shape {tuple(scores.shape)} != ({v_sz},)")
        else:
            scores = w_row
        perm = torch.argsort(scores, descending=True, stable=True)

        mod = MultiTierTiedVocabV73(
            v_sz,
            d_model,
            v_head,
            tier_sizes,
            tier_ranks,
            use_tail_bias=use_tail_bias,
            use_tail_scale=use_tail_scale,
            use_input_mean=use_gauge_centering,
            semitied_residual_rank=semitied_residual_rank,
            device=dev,
            dtype=out_dt,
        )
        mod.set_permutation(perm, verify_host=False)

        # Install exact head rows (in centered coordinates if gauge-centered!), checking post-cast finiteness (`B7`)
        if v_head > 0:
            head_ids = perm[:v_head]
            eh_cast = e_work.index_select(0, head_ids).to(dtype=out_dt)
            if not bool(torch.isfinite(eh_cast).all().item()):
                raise ValueError(f"e_head became non-finite after cast to {out_dt}")
            mod.e_head.copy_(eh_cast)
        if mod.input_mean is not None:
            mu_cast = mu.to(dtype=out_dt)
            if not bool(torch.isfinite(mu_cast).all().item()):
                raise ValueError(f"input_mean became non-finite after cast to {out_dt}")
            mod.input_mean.copy_(mu_cast)

        # Shared metric-whitened basis over tail rows: M = sum_{v in T} w_v (H^{1/2} e_v)(H^{1/2} e_v)^T
        v_tail = mod.v_tail
        r_max = mod.r_max
        sing_energies: list[float] = []
        if v_tail > 0 and r_max > 0:
            tail_ids = perm[v_head:]
            w_tail = w_row.index_select(0, tail_ids)  # [V_tail]
            # Accumulate [d, d] weighted covariance in chunks to keep memory O(chunk * d)
            cov_wh = torch.zeros((d_model, d_model), device=dev, dtype=torch.float64)
            chunk_v = min(16384, max(1, v_tail))
            for i0 in range(0, v_tail, chunk_v):
                i1 = min(v_tail, i0 + chunk_v)
                ec = e_work.index_select(0, tail_ids[i0:i1]) @ h_sqrt  # [c, d]
                wc = w_tail[i0:i1].unsqueeze(-1)
                cov_wh = cov_wh + (ec * wc).transpose(0, 1) @ ec
            cov_wh = 0.5 * (cov_wh + cov_wh.transpose(0, 1))
            evals, evecs = torch.linalg.eigh(cov_wh)
            # Descending eigenvalues — B11: slice [:16] on GPU BEFORE host transfer!
            evals_desc = evals.flip(0).clamp(min=0.0)
            evecs_desc = evecs.flip(1)  # [d, d], columns are V_j in whitened space
            n_top_e = min(16, int(evals_desc.numel()))
            sing_energies = [float(v) for v in evals_desc[:n_top_e].detach().cpu().tolist()]

            v_top = evecs_desc[:, :r_max]  # [d, r_max]
            # B7: Stabilize zero-energy / nullspace directions so singular metrics NEVER produce inf/NaN!
            ev_top = evals_desc[:r_max]
            ev_scale = float(ev_top[0].item()) if r_max > 0 else 0.0
            active_cols = ev_top > max(1.0e-30, 1.0e-24 * ev_scale) if ev_scale > 0.0 else torch.zeros_like(ev_top, dtype=torch.bool)
            # Exact H-orthogonal projection: e_hat_v = ((e_v H^{1/2}) V_r) (V_r^T H^{+1/2}) = U_v B^T
            basis64 = (h_inv_sqrt @ v_top) * active_cols.to(dtype=torch.float64).unsqueeze(0)  # [d, r_max]
            proj64 = (h_sqrt @ v_top) * active_cols.to(dtype=torch.float64).unsqueeze(0)  # [d, r_max]

            tier_u64: list[torch.Tensor | None] = []
            u_col_max = torch.zeros((r_max,), device=dev, dtype=torch.float64)
            t_off = 0
            for _k_idx, (n_k, r_k) in enumerate(zip(mod.tier_sizes, mod.tier_ranks)):
                if n_k > 0 and r_k > 0:
                    ids_k = tail_ids[t_off : t_off + n_k]
                    ek = e_work.index_select(0, ids_k)
                    uk64 = ek @ proj64[:, :r_k]  # [n_k, r_k]
                    u_col_max[:r_k] = torch.maximum(u_col_max[:r_k], uk64.abs().amax(dim=0))
                    tier_u64.append(uk64)
                else:
                    tier_u64.append(None)
                t_off += n_k

            # Balance column scales between shared `basis` and `tier_codes` (preserves U_k @ B_k^T identically!)
            b_col_max = basis64.abs().amax(dim=0)  # [r_max]
            both_nz = (b_col_max > 0.0) & (u_col_max > 0.0) & torch.isfinite(b_col_max) & torch.isfinite(u_col_max)
            s_bal = torch.where(
                both_nz,
                torch.sqrt(torch.where(both_nz, u_col_max, torch.ones_like(u_col_max)) / torch.where(both_nz, b_col_max, torch.ones_like(b_col_max))),
                torch.ones_like(b_col_max),
            )
            basis64 = basis64 * s_bal.unsqueeze(0)
            basis_cast = basis64.to(dtype=out_dt)
            if not bool(torch.isfinite(basis_cast).all().item()):
                raise ValueError(f"Shared vocab basis became non-finite after cast to {out_dt}")

            tier_casts: list[torch.Tensor | None] = []
            for k_idx, ((_n_k, r_k), uk64) in enumerate(zip(zip(mod.tier_sizes, mod.tier_ranks), tier_u64)):
                if uk64 is not None:
                    uk_bal = uk64 / s_bal[:r_k].unsqueeze(0)
                    uk_cast = uk_bal.to(dtype=out_dt)
                    if not bool(torch.isfinite(uk_cast).all().item()):
                        raise ValueError(f"tier_codes[{k_idx}] became non-finite after cast to {out_dt}")
                    tier_casts.append(uk_cast)
                else:
                    tier_casts.append(None)

            mod.basis.copy_(basis_cast)
            for k_idx, uk_cast in enumerate(tier_casts):
                if uk_cast is not None:
                    mod.tier_codes[k_idx].copy_(uk_cast)

        diag: dict[str, Any] = {
            "vocab_params": mod.count_parameters(),
            "dense_baseline_params": mod.dense_baseline_parameters(),
            "h_comb_diag": h_diag,
            "gauge_centering": gauge_diag,
            "top_singular_energies": sing_energies,
            "zero_backprop_verified": True,
        }
        return mod, diag


def _stable_log_one_plus_q_expm1(q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Overflow-safe FP64 computation of `log(1 + q * (exp(a) - 1))` for `q in [0, 1]` and any real `a`.

    - For `a <= 0`: `1 + q * expm1(a) in [1 - q, 1]` -> direct `log1p((q * expm1(a)).clamp(min=-1 + 1e-300))`.
    - For `a > 0`: `log(1 + q * (exp(a) - 1)) = a + log(q + (1 - q) * exp(-a))` (overflow-free even at `a = +1000`!).
    """
    neg_branch = torch.log1p((q * torch.expm1(a.clamp(max=0.0))).clamp(min=-1.0 + 1.0e-300))
    pos_arg = (q + (1.0 - q) * torch.exp((-a).clamp(max=0.0))).clamp(min=1.0e-300)
    pos_branch = a + torch.log(pos_arg)
    return torch.where(a > 0.0, pos_branch, neg_branch)


@torch.no_grad()
def _stream_teacher_student_lse_for_tile(
    ht_c: torch.Tensor,
    hs_c: torch.Tensor,
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    *,
    bias_teacher_centered: torch.Tensor | None = None,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass 1 helper: exact FP64 `(max_t, log_sum_t, max_s, log_sum_s, argmax1_s, m_rest_s, sum_rest_s, has_nonfinite)`
    for one token tile `[m_c, d]` with ZERO `[m_c, V]` allocation and ZERO inner host syncs.

    Tracks exact global student `(argmax1_s, m_rest_s, sum_rest_s)` in one streaming pass so
    `log(1 - q_v)` is 53-bit exact even at extreme saturation `b = ±1000` (`B3`)!"""
    m_c = int(ht_c.size(0))
    dev = ht_c.device
    v_chk = _effective_vocab_chunk(vocab_chunk_size, student_vocab.vocab_size)
    max_t = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
    sum_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
    max_s = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
    sum_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
    argmax1_s = torch.zeros((m_c,), device=dev, dtype=torch.long)
    m_rest_s = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
    sum_rest_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
    has_nf = (~torch.isfinite(ht_c).all()) | (~torch.isfinite(hs_c).all())

    ht_proj = ht_c.to(dtype=logit_compute_dtype)
    for ids_c, zs_raw in student_vocab.iter_lm_head_chunks(hs_c, vocab_chunk_size=v_chk):
        wt_c = w_teacher.index_select(0, ids_c).to(dtype=logit_compute_dtype)
        zt = F.linear(ht_proj, wt_c).to(dtype=torch.float64)
        if bias_teacher_centered is not None:
            zt = zt + bias_teacher_centered.index_select(0, ids_c).unsqueeze(0)
        zs = zs_raw.to(dtype=torch.float64)
        has_nf = has_nf | (~torch.isfinite(zt).all()) | (~torch.isfinite(zs).all())

        mt = zt.amax(dim=-1)
        nm_t = torch.maximum(max_t, mt)
        sc_t = torch.where(torch.isfinite(max_t), torch.exp((max_t - nm_t).clamp(max=0.0)), torch.zeros_like(max_t))
        sum_t = sum_t * sc_t + torch.exp((zt - nm_t.unsqueeze(-1)).clamp(max=0.0)).sum(dim=-1)
        max_t = nm_t

        # Exact student total LSE + exact excluded-argmax LSE (`B3`)
        c_len = int(zs.size(-1))
        cm, c_loc = zs.max(dim=-1)
        c_id = ids_c.index_select(0, c_loc)
        not_cmax = torch.arange(c_len, device=dev, dtype=torch.long).unsqueeze(0) != c_loc.unsqueeze(-1)
        zs_excl = torch.where(not_cmax, zs, torch.full_like(zs, float("-inf")))
        cm2 = zs_excl.amax(dim=-1)
        cm2_fin = torch.isfinite(cm2)
        cm2_safe = torch.where(cm2_fin, cm2, torch.zeros_like(cm2))
        csum2 = torch.where(
            not_cmax & cm2_fin.unsqueeze(-1),
            torch.exp((zs_excl - cm2_safe.unsqueeze(-1)).clamp(max=0.0)),
            torch.zeros_like(zs),
        ).sum(dim=-1)

        new_wins = cm > max_s
        nm_s = torch.where(new_wins, cm, max_s)
        nidx_s = torch.where(new_wins, c_id, argmax1_s)
        loser_m = torch.where(new_wins, max_s, cm)
        sc_s = torch.where(torch.isfinite(max_s), torch.exp((max_s - nm_s).clamp(max=0.0)), torch.zeros_like(max_s))
        sum_s = sum_s * sc_s + torch.exp((zs - nm_s.unsqueeze(-1)).clamp(max=0.0)).sum(dim=-1)

        nm_rest = torch.maximum(torch.maximum(m_rest_s, cm2), loser_m)
        nm_rest_safe = torch.where(torch.isfinite(nm_rest), nm_rest, torch.zeros_like(nm_rest))
        t_prev = torch.where(
            torch.isfinite(m_rest_s),
            sum_rest_s * torch.exp((m_rest_s - nm_rest_safe).clamp(max=0.0)),
            torch.zeros_like(sum_rest_s),
        )
        t_c2 = torch.where(
            cm2_fin,
            csum2 * torch.exp((cm2 - nm_rest_safe).clamp(max=0.0)),
            torch.zeros_like(csum2),
        )
        t_los = torch.where(
            torch.isfinite(loser_m),
            torch.exp((loser_m - nm_rest_safe).clamp(max=0.0)),
            torch.zeros_like(loser_m),
        )
        m_rest_s = nm_rest
        sum_rest_s = t_prev + t_c2 + t_los
        max_s = nm_s
        argmax1_s = nidx_s

    return (
        max_t,
        torch.log(sum_t.clamp(min=1.0e-300)),
        max_s,
        torch.log(sum_s.clamp(min=1.0e-300)),
        argmax1_s,
        m_rest_s,
        sum_rest_s,
        has_nf,
    )


def _prepare_centered_bias_f64(
    bias_teacher: torch.Tensor | None,
    *,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Shift-invariant FP64 bias centering + device-resident finiteness flag (0 syncs, `B2`)."""
    if bias_teacher is None:
        return None, torch.zeros((), device=device, dtype=torch.bool)
    if bias_teacher.ndim != 1 or int(bias_teacher.size(0)) != vocab_size:
        raise ValueError(f"Expected bias_teacher ({vocab_size},), got {tuple(bias_teacher.shape)}")
    bt64 = bias_teacher.detach().to(device=device, dtype=torch.float64)
    has_nf = ~torch.isfinite(bt64).all()
    bt_cent = bt64 - bt64.amax()
    return bt_cent, has_nf


@torch.no_grad()
def compute_exact_row_restoration_scores_v73(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    *,
    bias_teacher: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
    sync_diagnostics: bool = True,
) -> tuple[torch.Tensor, float | torch.Tensor]:
    """Booster II: Exact streamed per-row KL restoration score computed purely in log-domain (`B3`):
      `B_v = (1/N) sum_i [p_iv a_iv - logaddexp(log(1 - q_iv), log(q_iv) + a_iv)]`
    where `a_iv = z_teacher_iv - z_student_iv` (exact to 53 bits even at `b = ±1000`, ZERO `[N, V]`
    allocs, and ZERO host syncs when `sync_diagnostics=False`!)."""
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    if logit_compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"logit_compute_dtype must be float32 or float64, got {logit_compute_dtype}")
    dev = student_vocab.e_head.device
    v_sz = student_vocab.vocab_size
    d = student_vocab.d_model
    v_chk = _effective_vocab_chunk(vocab_chunk_size, v_sz)
    ht_2d = h_teacher.detach().to(device=dev).reshape(-1, d)
    hs_2d = h_student.detach().to(device=dev).reshape(-1, d)
    wt = w_teacher.detach().to(device=dev)
    if wt.ndim != 2 or tuple(wt.shape) != (v_sz, d):
        raise ValueError(f"Expected w_teacher ({v_sz}, {d}), got {tuple(wt.shape)}")
    bt_cent, has_nf_all = _prepare_centered_bias_f64(bias_teacher, vocab_size=v_sz, device=dev)
    n_tot = int(ht_2d.size(0))
    if n_tot != int(hs_2d.size(0)) or n_tot == 0:
        raise ValueError(f"Mismatched or empty hidden tiles: {n_tot} vs {int(hs_2d.size(0))}")

    b_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    kl_sum = torch.zeros((), device=dev, dtype=torch.float64)

    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            ht_c = ht_2d[t0:t1]
            hs_c = hs_2d[t0:t1]
            max_t, lse_t, max_s, lse_s, argmax1_s, m_rest_s, sum_rest_s, has_nf_t = _stream_teacher_student_lse_for_tile(
                ht_c,
                hs_c,
                wt,
                student_vocab,
                bias_teacher_centered=bt_cent,
                vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )
            has_nf_all = has_nf_all | has_nf_t
            # Exact log(1 - q_{argmax}) = L_{excl argmax} - L_total (exact even when q_{argmax} rounds to 1.0!)
            m_rest_fin = torch.isfinite(m_rest_s)
            log_q_excl_max = torch.where(
                m_rest_fin,
                (torch.where(m_rest_fin, m_rest_s, torch.zeros_like(m_rest_s)) + torch.log(sum_rest_s.clamp(min=1.0e-300)))
                - (max_s + lse_s),
                torch.full_like(max_s, float("-inf")),
            )
            mu_shift = (
                (hs_c.to(dtype=torch.float64) @ student_vocab.input_mean.detach().to(dtype=torch.float64)).unsqueeze(-1)
                if student_vocab.input_mean is not None
                else None
            )
            ht_proj = ht_c.to(dtype=logit_compute_dtype)
            for ids_c, zs_raw in student_vocab.iter_lm_head_chunks(hs_c, vocab_chunk_size=v_chk):
                wt_c = wt.index_select(0, ids_c).to(dtype=logit_compute_dtype)
                zt = F.linear(ht_proj, wt_c).to(dtype=torch.float64)
                if bt_cent is not None:
                    zt = zt + bt_cent.index_select(0, ids_c).unsqueeze(0)
                zs = zs_raw.to(dtype=torch.float64)
                log_pt = (zt - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                log_qs = (zs - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                pt = torch.exp(log_pt.clamp(max=0.0))
                kl_sum = kl_sum + torch.where(pt > 0.0, pt * (log_pt - log_qs), torch.zeros_like(pt)).sum()

                zt_aligned = zt - mu_shift if mu_shift is not None else zt
                a_iv = zt_aligned - zs
                # Exact log(1 - q_v): for v == argmax1_s use exact excluded-argmax log-mass;
                # for v != argmax1_s, q_v <= 0.5 so log1p(-exp(log_qs)) has full 53-bit precision!
                is_max = ids_c.unsqueeze(0) == argmax1_s.unsqueeze(-1)
                log_rest_nonmax = torch.log1p((-torch.exp(log_qs.clamp(max=-1.0e-15))).clamp(min=-1.0 + 1.0e-300))
                log_rest = torch.where(is_max, log_q_excl_max.unsqueeze(-1), log_rest_nonmax)
                log_z_ratio = torch.logaddexp(log_rest, log_qs + a_iv)
                b_chunk = (pt * a_iv - log_z_ratio).sum(dim=0)
                b_sum.index_add_(0, ids_c, b_chunk)

    inv_n = 1.0 / float(n_tot)
    b_out = torch.where(has_nf_all, torch.full_like(b_sum, float("nan")), b_sum * inv_n)
    kl_t = torch.where(has_nf_all, torch.full((), float("nan"), device=dev, dtype=torch.float64), kl_sum * inv_n)
    if not sync_diagnostics:
        return b_out, kl_t
    return b_out, _clamp_nonneg_finite_kl(float(kl_t.item()))


@torch.no_grad()
def evaluate_streamed_vocab_kl_v73(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    *,
    bias_teacher: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
    sync_diagnostics: bool = True,
) -> dict[str, Any]:
    """Exact zero-`[N, V]` FP64 KL + teacher/student linear & exact log-domain marginals `(P_v, Q_v,
    log_P_v, log_Q_v, log_P_H, log_Q_H)`. Never masks `NaN` as `0.0` (`B4`) and is 100% zero-sync
    when `sync_diagnostics=False` (`B11`)."""
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    if logit_compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"logit_compute_dtype must be float32 or float64, got {logit_compute_dtype}")
    dev = student_vocab.e_head.device
    v_sz = student_vocab.vocab_size
    d = student_vocab.d_model
    v_chk = _effective_vocab_chunk(vocab_chunk_size, v_sz)
    ht_2d = h_teacher.detach().to(device=dev).reshape(-1, d)
    hs_2d = h_student.detach().to(device=dev).reshape(-1, d)
    wt = w_teacher.detach().to(device=dev)
    if wt.ndim != 2 or tuple(wt.shape) != (v_sz, d):
        raise ValueError(f"Expected w_teacher ({v_sz}, {d}), got {tuple(wt.shape)}")
    bt_cent, has_nf_all = _prepare_centered_bias_f64(bias_teacher, vocab_size=v_sz, device=dev)
    n_tot = int(ht_2d.size(0))
    if n_tot != int(hs_2d.size(0)) or n_tot == 0:
        raise ValueError(f"Mismatched or empty hidden tiles: {n_tot} vs {int(hs_2d.size(0))}")

    p_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    q_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    # Exact log-domain marginal accumulators (`logsumexp_i log_prob_iv - log N`, never underflows at b=±1000!)
    lp_max = torch.full((v_sz,), float("-inf"), device=dev, dtype=torch.float64)
    lp_se = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    lq_max = torch.full((v_sz,), float("-inf"), device=dev, dtype=torch.float64)
    lq_se = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    kl_sum = torch.zeros((), device=dev, dtype=torch.float64)

    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            ht_c = ht_2d[t0:t1]
            hs_c = hs_2d[t0:t1]
            max_t, lse_t, max_s, lse_s, _a1, _mr, _sr, has_nf_t = _stream_teacher_student_lse_for_tile(
                ht_c,
                hs_c,
                wt,
                student_vocab,
                bias_teacher_centered=bt_cent,
                vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )
            has_nf_all = has_nf_all | has_nf_t
            ht_proj = ht_c.to(dtype=logit_compute_dtype)
            for ids_c, zs_raw in student_vocab.iter_lm_head_chunks(hs_c, vocab_chunk_size=v_chk):
                wt_c = wt.index_select(0, ids_c).to(dtype=logit_compute_dtype)
                zt = F.linear(ht_proj, wt_c).to(dtype=torch.float64)
                if bt_cent is not None:
                    zt = zt + bt_cent.index_select(0, ids_c).unsqueeze(0)
                zs = zs_raw.to(dtype=torch.float64)
                log_pt = (zt - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                log_qs = (zs - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                pt = torch.exp(log_pt.clamp(max=0.0))
                qs = torch.exp(log_qs.clamp(max=0.0))
                kl_sum = kl_sum + torch.where(pt > 0.0, pt * (log_pt - log_qs), torch.zeros_like(pt)).sum()
                p_sum.index_add_(0, ids_c, pt.sum(dim=0))
                q_sum.index_add_(0, ids_c, qs.sum(dim=0))

                # Update online log-marginals for this chunk (`ids_c` are disjoint per pass!)
                cp_m = log_pt.amax(dim=0)
                prev_pm = lp_max.index_select(0, ids_c)
                new_pm = torch.maximum(prev_pm, cp_m)
                prev_ps = lp_se.index_select(0, ids_c) * torch.where(
                    torch.isfinite(prev_pm), torch.exp((prev_pm - new_pm).clamp(max=0.0)), torch.zeros_like(prev_pm)
                )
                add_ps = torch.exp((log_pt - new_pm.unsqueeze(0)).clamp(max=0.0)).sum(dim=0)
                lp_max.index_copy_(0, ids_c, new_pm)
                lp_se.index_copy_(0, ids_c, prev_ps + add_ps)

                cq_m = log_qs.amax(dim=0)
                prev_qm = lq_max.index_select(0, ids_c)
                new_qm = torch.maximum(prev_qm, cq_m)
                prev_qs = lq_se.index_select(0, ids_c) * torch.where(
                    torch.isfinite(prev_qm), torch.exp((prev_qm - new_qm).clamp(max=0.0)), torch.zeros_like(prev_qm)
                )
                add_qs = torch.exp((log_qs - new_qm.unsqueeze(0)).clamp(max=0.0)).sum(dim=0)
                lq_max.index_copy_(0, ids_c, new_qm)
                lq_se.index_copy_(0, ids_c, prev_qs + add_qs)

    inv_n = 1.0 / float(n_tot)
    log_n = math.log(float(n_tot))
    p_marg = p_sum * inv_n
    q_marg = q_sum * inv_n
    p_marg = p_marg / p_marg.sum().clamp(min=1.0e-300)
    q_marg = q_marg / q_marg.sum().clamp(min=1.0e-300)
    log_p_marg = torch.where(
        torch.isfinite(lp_max), lp_max + torch.log(lp_se.clamp(min=1.0e-300)) - log_n, torch.full_like(lp_max, float("-inf"))
    )
    log_q_marg = torch.where(
        torch.isfinite(lq_max), lq_max + torch.log(lq_se.clamp(min=1.0e-300)) - log_n, torch.full_like(lq_max, float("-inf"))
    )
    # Exact log-domain head aggregate marginals
    v_h = student_vocab.v_head
    if v_h > 0:
        head_ids = student_vocab.perm[:v_h]
        log_p_head = torch.logsumexp(log_p_marg.index_select(0, head_ids), dim=0)
        log_q_head = torch.logsumexp(log_q_marg.index_select(0, head_ids), dim=0)
    else:
        log_p_head = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
        log_q_head = torch.full((), float("-inf"), device=dev, dtype=torch.float64)

    kl_t = torch.where(has_nf_all, torch.full((), float("nan"), device=dev, dtype=torch.float64), kl_sum * inv_n)
    out: dict[str, Any] = {
        "kl_t": kl_t,
        "has_nonfinite_t": has_nf_all,
        "p_marg": p_marg,
        "q_marg": q_marg,
        "log_p_marg": log_p_marg,
        "log_q_marg": log_q_marg,
        "log_p_head": log_p_head,
        "log_q_head": log_q_head,
    }
    if sync_diagnostics:
        out["kl"] = _clamp_nonneg_finite_kl(float(kl_t.item()))
    return out


@torch.no_grad()
def _compute_deployed_logit_jensen_u_v73(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    *,
    new_tail_bias: torch.Tensor | None = None,
    new_tail_scale: torch.Tensor | None = None,
    bias_teacher: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
) -> float:
    """Exact zero-`[N, V]` coupled Jensen majorizer `U_deployed = log(E_Q[exp(dz)]) - E_P[dz]`
    evaluated on ACTUAL deployed-precision logit deltas `dz = z_deployed_new - z_deployed_old`
    (`B5`/`B6`), accounting for BF16/FP16/FP32/FP64 arithmetic rounding in `student_vocab`!

    Guarantees `KL(p || q_new) - KL(p || q_old) <= U_deployed` (and exact realized KL drop
    `KL_old - KL_new >= -U_deployed`) strictly across ALL deployed dtypes."""
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    dev = student_vocab.e_head.device
    v_sz = student_vocab.vocab_size
    v_h = student_vocab.v_head
    d = student_vocab.d_model
    v_chk = _effective_vocab_chunk(vocab_chunk_size, v_sz)
    dep_dt = student_vocab.e_head.dtype

    ht_2d = h_teacher.detach().to(device=dev).reshape(-1, d)
    hs_2d = h_student.detach().to(device=dev).reshape(-1, d)
    wt = w_teacher.detach().to(device=dev)
    bt_cent, has_nf = _prepare_centered_bias_f64(bias_teacher, vocab_size=v_sz, device=dev)
    n_tot = int(ht_2d.size(0))
    if n_tot != int(hs_2d.size(0)) or n_tot == 0:
        raise ValueError(f"Mismatched or empty hidden tiles: {n_tot} vs {int(hs_2d.size(0))}")

    old_b = None if student_vocab.tail_bias is None else student_vocab.tail_bias.detach()
    old_s = None if student_vocab.tail_scale is None else student_vocab.tail_scale.detach()
    cand_b = old_b if new_tail_bias is None else new_tail_bias.detach().to(device=dev, dtype=dep_dt)
    cand_s = old_s if new_tail_scale is None else new_tail_scale.detach().to(device=dev, dtype=dep_dt)

    ep_dz_sum = torch.zeros((), device=dev, dtype=torch.float64)
    log_eq_acc = torch.full((), float("-inf"), device=dev, dtype=torch.float64)

    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            ht_c = ht_2d[t0:t1]
            hs_c = hs_2d[t0:t1]
            m_c = t1 - t0
            max_t, lse_t, max_s, lse_s, _a1, _mr, _sr, nf_t = _stream_teacher_student_lse_for_tile(
                ht_c, hs_c, wt, student_vocab,
                bias_teacher_centered=bt_cent, vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )
            has_nf = has_nf | nf_t
            h_in = hs_c.to(dtype=dep_dt)
            ht_proj = ht_c.to(dtype=logit_compute_dtype)

            # 1. Exact head chunks: head logits are unchanged (dz == 0.0 -> E_P[dz]=0, E_Q[exp(0)]=Q_H)
            if v_h > 0:
                for s0 in range(0, v_h, v_chk):
                    s1 = min(v_h, s0 + v_chk)
                    zs_h = F.linear(h_in, student_vocab.e_head[s0:s1]).to(dtype=torch.float64)
                    lq_h = (zs_h - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                    log_eq_acc = torch.logaddexp(log_eq_acc, torch.logsumexp(lq_h.reshape(-1), dim=0))

            # 2. Tail chunks: compute BOTH old and candidate logits in exact deployed dtype `dep_dt`!
            q_all = F.linear(h_in, student_vocab.basis.transpose(0, 1)) if (student_vocab.v_tail > 0 and student_vocab.r_max > 0) else None
            q_res = (
                F.linear(h_in, student_vocab.b_res.transpose(0, 1))
                if (student_vocab.u_res is not None and student_vocab.b_res is not None and student_vocab.r_delta > 0)
                else None
            )
            p_off = v_h
            t_off = 0
            for k_idx, (n_k, r_k) in enumerate(zip(student_vocab.tier_sizes, student_vocab.tier_ranks)):
                u_k = student_vocab.tier_codes[k_idx]
                q_k = None if (q_all is None or r_k == 0) else q_all[:, :r_k]
                for i0 in range(0, n_k, v_chk):
                    i1 = min(n_k, i0 + v_chk)
                    tc0, tc1 = t_off + i0, t_off + i1
                    ids_c = student_vocab.perm[p_off + i0 : p_off + i1]
                    z_base = F.linear(q_k, u_k[i0:i1]) if q_k is not None else torch.zeros((m_c, i1 - i0), device=dev, dtype=dep_dt)
                    if q_res is not None and student_vocab.u_res is not None:
                        z_base = z_base + F.linear(q_res, student_vocab.u_res[tc0:tc1])

                    z_old = z_base
                    if old_s is not None:
                        z_old = z_old * old_s[tc0:tc1].unsqueeze(0)
                    if old_b is not None:
                        z_old = z_old + old_b[tc0:tc1].unsqueeze(0)

                    z_new = z_base
                    if cand_s is not None:
                        z_new = z_new * cand_s[tc0:tc1].unsqueeze(0)
                    if cand_b is not None:
                        z_new = z_new + cand_b[tc0:tc1].unsqueeze(0)

                    z_old64 = z_old.to(dtype=torch.float64)
                    z_new64 = z_new.to(dtype=torch.float64)
                    has_nf = has_nf | (~torch.isfinite(z_old64).all()) | (~torch.isfinite(z_new64).all())
                    dz = z_new64 - z_old64
                    lq_old = (z_old64 - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                    log_eq_acc = torch.logaddexp(log_eq_acc, torch.logsumexp((lq_old + dz).reshape(-1), dim=0))

                    zt_c = F.linear(ht_proj, wt.index_select(0, ids_c).to(dtype=logit_compute_dtype)).to(dtype=torch.float64)
                    if bt_cent is not None:
                        zt_c = zt_c + bt_cent.index_select(0, ids_c).unsqueeze(0)
                    pt_c = torch.exp(((zt_c - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)).clamp(max=0.0))
                    ep_dz_sum = ep_dz_sum + (pt_c * dz).sum()
                p_off += n_k
                t_off += n_k

    if bool(has_nf.item()):
        return float("nan")
    u_val = float(((log_eq_acc - math.log(float(n_tot))) - (ep_dz_sum / float(n_tot))).item())
    return u_val if math.isfinite(u_val) else float("nan")


@torch.no_grad()
def fit_closed_form_marginal_bias_v73(
    h_teacher_train: torch.Tensor,
    h_student_train: torch.Tensor,
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    *,
    h_teacher_val: torch.Tensor | None = None,
    h_student_val: torch.Tensor | None = None,
    bias_teacher: torch.Tensor | None = None,
    n_iters: int = 1,
    shrinkage_tau: float = 0.0,
    bias_clip: float | None = None,
    eps: float = 1.0e-12,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
) -> dict[str, Any]:
    """Booster III: Closed-form tail-only marginal logit bias update
    `b_v <- b_v + log(P_v / Q_v) - log(P_H / Q_H)` (`0` on exact head `H`), computed in exact
    log-domain (immune to `b = ±1000` saturation!).

    B4/B5: Separates the exact-real proposed bound `proposed_theoretical_dkl_agg` from the exact
    ALWAYS-VALID realized quantized Jensen bound `certified_min_drop_realized` (equals `0.0` if
    FP16 rounds the step to `0`, equals `D_KL(P_agg || Q_agg)` on exact FP64 steps!), validates
    post-cast finiteness, enforces monotone descent, and rolls back cleanly on nonfinite/regressed
    validation KL or exceptions."""
    if student_vocab.tail_bias is None or student_vocab.v_tail == 0:
        raise ValueError("student_vocab must be constructed with use_tail_bias=True and v_tail > 0")
    if (h_teacher_val is None) != (h_student_val is None):
        raise ValueError("h_teacher_val and h_student_val must either both be provided or both be None")
    iters = _validate_int(n_iters, "n_iters", min_val=1)
    tau_f = _validate_float(shrinkage_tau, "shrinkage_tau", min_val=0.0)
    eps_f = _validate_float(eps, "eps", min_val=1.0e-300, strict_min=True)
    clip_f = None if bias_clip is None else _validate_float(bias_clip, "bias_clip", min_val=0.0, strict_min=True)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _effective_vocab_chunk(vocab_chunk_size, student_vocab.vocab_size)

    dev = student_vocab.e_head.device
    v_h = student_vocab.v_head
    head_ids = student_vocab.perm[:v_h]
    tail_ids = student_vocab.perm[v_h:]
    orig_bias = student_vocab.tail_bias.detach().clone()

    tr_stat0 = evaluate_streamed_vocab_kl_v73(
        h_teacher_train, h_student_train, w_teacher, student_vocab,
        bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
        logit_compute_dtype=logit_compute_dtype,
    )
    kl_tr_before = tr_stat0["kl"]
    if not math.isfinite(kl_tr_before):
        raise ValueError("Initial training KL before Booster III is non-finite")
    kl_va_before: float | None = None
    if h_teacher_val is not None and h_student_val is not None:
        kl_va_before = evaluate_streamed_vocab_kl_v73(
            h_teacher_val, h_student_val, w_teacher, student_vocab,
            bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
            logit_compute_dtype=logit_compute_dtype,
        )["kl"]
        if not math.isfinite(kl_va_before):
            raise ValueError("Initial validation KL before Booster III is non-finite")

    cur_stat = tr_stat0
    n_tr = float(h_teacher_train.reshape(-1, student_vocab.d_model).size(0))
    step_history: list[dict[str, Any]] = []
    log_eps = math.log(eps_f)

    try:
        for _it in range(iters):
            b_prev = student_vocab.tail_bias.detach().clone()
            b_prev_f64 = b_prev.to(dtype=torch.float64)
            p_m = cur_stat["p_marg"]
            q_m = cur_stat["q_marg"]
            lp_m = cur_stat["log_p_marg"]
            lq_m = cur_stat["log_q_marg"]
            lp_h_raw = cur_stat["log_p_head"]
            lq_h_raw = cur_stat["log_q_head"]

            # Exact log-domain D_KL(P_agg || Q_agg) for the exact-real proposed step (immune to b=±1000!)
            p_t_raw = p_m.index_select(0, tail_ids)
            lp_t_raw = lp_m.index_select(0, tail_ids)
            lq_t_raw = lq_m.index_select(0, tail_ids)
            if v_h > 0:
                p_h_raw = p_m.index_select(0, head_ids).sum()
                d_kl_agg_t = torch.where(
                    p_h_raw > 0.0,
                    p_h_raw * (lp_h_raw - lq_h_raw),
                    torch.zeros_like(p_h_raw),
                )
            else:
                d_kl_agg_t = torch.zeros((), device=dev, dtype=torch.float64)
            d_kl_agg_t = d_kl_agg_t + torch.where(
                p_t_raw > 0.0,
                p_t_raw * (lp_t_raw - lq_t_raw),
                torch.zeros_like(p_t_raw),
            ).sum()
            proposed_dkl_agg = _clamp_nonneg_finite_kl(float(d_kl_agg_t.item()))

            if tau_f > 0.0:
                unif = torch.full_like(p_m, 1.0 / float(student_vocab.vocab_size))
                p_eff = (n_tr * p_m + tau_f * unif) / (n_tr + tau_f)
                q_eff = (n_tr * q_m + tau_f * unif) / (n_tr + tau_f)
                lp_t_use = torch.log(p_eff.index_select(0, tail_ids).clamp(min=eps_f))
                lq_t_use = torch.log(q_eff.index_select(0, tail_ids).clamp(min=eps_f))
                head_shift = (
                    torch.log(p_eff.index_select(0, head_ids).sum().clamp(min=eps_f))
                    - torch.log(q_eff.index_select(0, head_ids).sum().clamp(min=eps_f))
                    if v_h > 0
                    else torch.zeros((), device=dev, dtype=torch.float64)
                )
            else:
                # Exact log-domain step (only clamp truly zero-support tokens where log_p == -inf)
                lp_t_use = torch.where(torch.isfinite(lp_t_raw), lp_t_raw, torch.full_like(lp_t_raw, log_eps))
                lq_t_use = torch.where(torch.isfinite(lq_t_raw), lq_t_raw, torch.full_like(lq_t_raw, log_eps))
                if v_h > 0:
                    lp_h_use = torch.where(torch.isfinite(lp_h_raw), lp_h_raw, torch.full_like(lp_h_raw, log_eps))
                    lq_h_use = torch.where(torch.isfinite(lq_h_raw), lq_h_raw, torch.full_like(lq_h_raw, log_eps))
                    head_shift = lp_h_use - lq_h_use
                else:
                    head_shift = torch.zeros((), device=dev, dtype=torch.float64)

            delta_b_prop = (lp_t_use - lq_t_use) - head_shift
            b_prop_f64 = b_prev_f64 + delta_b_prop
            if clip_f is not None:
                b_prop_f64 = b_prop_f64.clamp(min=-clip_f, max=clip_f)
            b_cast = b_prop_f64.to(dtype=student_vocab.tail_bias.dtype)
            if not bool(torch.isfinite(b_cast).all().item()):
                step_history.append(
                    {
                        "kl_before": cur_stat["kl"],
                        "kl_after": cur_stat["kl"],
                        "actual_drop": 0.0,
                        "proposed_theoretical_dkl_agg": proposed_dkl_agg,
                        "certified_min_drop_realized": 0.0,
                        "certified_min_drop_dkl_agg": 0.0,
                        "step_accepted": False,
                    }
                )
                break

            # B5: Exact ALWAYS-VALID realized Jensen lower bound evaluated on ACTUAL deployed-precision
            # logit deltas `dz = z_deployed_new - z_deployed_old` (`E_P[dz] - log(E_Q[exp(dz)])`)!
            # Guarantees `certified_min_drop_realized <= actual_drop` strictly across BF16/FP16/FP32/FP64
            # (and equals exact `0.0` when BF16/FP16 logit addition rounds `z_new == z_old`!).
            u_deployed = _compute_deployed_logit_jensen_u_v73(
                h_teacher_train,
                h_student_train,
                w_teacher,
                student_vocab,
                new_tail_bias=b_cast,
                bias_teacher=bias_teacher,
                tok_chunk_size=t_chk,
                vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )
            realized_lb = _clamp_nonneg_finite_kl(-u_deployed) if math.isfinite(u_deployed) else 0.0

            student_vocab.tail_bias.copy_(b_cast)
            next_stat = evaluate_streamed_vocab_kl_v73(
                h_teacher_train, h_student_train, w_teacher, student_vocab,
                bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )
            next_kl = next_stat["kl"]
            if (not math.isfinite(next_kl)) or (next_kl > cur_stat["kl"] + 1.0e-12):
                student_vocab.tail_bias.copy_(b_prev)
                step_history.append(
                    {
                        "kl_before": cur_stat["kl"],
                        "kl_after": cur_stat["kl"],
                        "actual_drop": 0.0,
                        "proposed_theoretical_dkl_agg": proposed_dkl_agg,
                        "certified_min_drop_realized": 0.0,
                        "certified_min_drop_dkl_agg": 0.0,
                        "step_accepted": False,
                    }
                )
                break

            actual_drop = cur_stat["kl"] - next_kl
            step_history.append(
                {
                    "kl_before": cur_stat["kl"],
                    "kl_after": next_kl,
                    "actual_drop": actual_drop,
                    "proposed_theoretical_dkl_agg": proposed_dkl_agg,
                    "certified_min_drop_realized": realized_lb,
                    "certified_min_drop_dkl_agg": realized_lb,
                    "step_accepted": True,
                }
            )
            cur_stat = next_stat

        kl_tr_after = cur_stat["kl"]
        kl_va_after: float | None = None
        rolled_back = False
        if h_teacher_val is not None and h_student_val is not None:
            kl_va_after = evaluate_streamed_vocab_kl_v73(
                h_teacher_val, h_student_val, w_teacher, student_vocab,
                bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )["kl"]
            assert kl_va_before is not None
            if (not math.isfinite(kl_va_after)) or (kl_va_after > kl_va_before):
                student_vocab.tail_bias.copy_(orig_bias)
                rolled_back = True
                kl_va_after = kl_va_before
                kl_tr_after = kl_tr_before
    except Exception:
        student_vocab.tail_bias.copy_(orig_bias)
        raise

    return {
        "kl_train_before": kl_tr_before,
        "kl_train_after": kl_tr_after,
        "kl_val_before": kl_va_before,
        "kl_val_after": kl_va_after,
        "rolled_back": rolled_back,
        "step_history": step_history,
        "zero_backprop_verified": True,
    }


@torch.no_grad()
def fit_mm_bias_scale_v73(
    h_teacher_train: torch.Tensor,
    h_student_train: torch.Tensor,
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    *,
    h_teacher_val: torch.Tensor | None = None,
    h_student_val: torch.Tensor | None = None,
    bias_teacher: torch.Tensor | None = None,
    n_outer_iters: int = 2,
    n_bisect: int = 24,
    scale_bounds: tuple[float, float] = (0.75, 1.35),
    bias_clip: float | None = 8.0,
    eps: float = 1.0e-12,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
) -> dict[str, Any]:
    """Booster IV: Separable zero-backprop MM-majorized joint `(b_v, s_v)` calibration via exact
    log-domain parallel bounded bisection over ALL tail tokens (BOTH `P_v > 0` AND zero-mass
    `P_v == 0` tokens!), enforcing verified coupled MM majorizer descent `U(db, ds) <= 0` on the
    actual quantized/clipped proposal (`B4`/`B6`)!"""
    if student_vocab.tail_bias is None or student_vocab.tail_scale is None or student_vocab.v_tail == 0:
        raise ValueError("student_vocab must have use_tail_bias=True, use_tail_scale=True, and v_tail > 0")
    if (h_teacher_val is None) != (h_student_val is None):
        raise ValueError("h_teacher_val and h_student_val must either both be provided or both be None")
    outer = _validate_int(n_outer_iters, "n_outer_iters", min_val=1)
    bisect = _validate_int(n_bisect, "n_bisect", min_val=4)
    s_lo = _validate_float(scale_bounds[0], "scale_bounds[0]", min_val=0.05)
    s_hi = _validate_float(scale_bounds[1], "scale_bounds[1]", min_val=s_lo, strict_min=True)
    eps_f = _validate_float(eps, "eps", min_val=1.0e-300, strict_min=True)
    clip_f = None if bias_clip is None else _validate_float(bias_clip, "bias_clip", min_val=0.0, strict_min=True)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _effective_vocab_chunk(vocab_chunk_size, student_vocab.vocab_size)
    if logit_compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"logit_compute_dtype must be float32 or float64, got {logit_compute_dtype}")

    dev = student_vocab.e_head.device
    v_h = student_vocab.v_head
    v_tail = student_vocab.v_tail
    d = student_vocab.d_model
    head_ids = student_vocab.perm[:v_h]

    orig_bias = student_vocab.tail_bias.detach().clone()
    orig_scale = student_vocab.tail_scale.detach().clone()

    tr_stat0 = evaluate_streamed_vocab_kl_v73(
        h_teacher_train, h_student_train, w_teacher, student_vocab,
        bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
        logit_compute_dtype=logit_compute_dtype,
    )
    kl_tr_before = tr_stat0["kl"]
    if not math.isfinite(kl_tr_before):
        raise ValueError("Initial training KL before Booster IV is non-finite")
    kl_va_before: float | None = None
    if h_teacher_val is not None and h_student_val is not None:
        kl_va_before = evaluate_streamed_vocab_kl_v73(
            h_teacher_val, h_student_val, w_teacher, student_vocab,
            bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
            logit_compute_dtype=logit_compute_dtype,
        )["kl"]
        if not math.isfinite(kl_va_before):
            raise ValueError("Initial validation KL before Booster IV is non-finite")

    ht_2d = h_teacher_train.detach().to(device=dev).reshape(-1, d)
    hs_2d = h_student_train.detach().to(device=dev).reshape(-1, d)
    wt = w_teacher.detach().to(device=dev)
    bt_cent, bt_nf = _prepare_centered_bias_f64(bias_teacher, vocab_size=student_vocab.vocab_size, device=dev)
    if bool(bt_nf.item()):
        raise ValueError("bias_teacher contains non-finite entries")
    n_tot = int(ht_2d.size(0))
    inv_n = 1.0 / float(n_tot)
    log_n = math.log(float(n_tot))

    def _iter_base_tail_logits_tile(hs_c: torch.Tensor) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield `(t0_c, t1_c, ids_c, z_base_dep, z_base_f64)` for each tail chunk (BEFORE tail_scale/tail_bias)."""
        h_in = hs_c.to(dtype=student_vocab.e_head.dtype)
        m_c = int(h_in.size(0))
        q_all = F.linear(h_in, student_vocab.basis.transpose(0, 1)) if student_vocab.r_max > 0 else None
        q_res = (
            F.linear(h_in, student_vocab.b_res.transpose(0, 1))
            if (student_vocab.u_res is not None and student_vocab.b_res is not None and student_vocab.r_delta > 0)
            else None
        )
        p_off = v_h
        t_off = 0
        for k_idx, (n_k, r_k) in enumerate(zip(student_vocab.tier_sizes, student_vocab.tier_ranks)):
            u_k = student_vocab.tier_codes[k_idx]
            q_k = None if (q_all is None or r_k == 0) else q_all[:, :r_k]
            for i0 in range(0, n_k, v_chk):
                i1 = min(n_k, i0 + v_chk)
                ids_c = student_vocab.perm[p_off + i0 : p_off + i1]
                z_b = F.linear(q_k, u_k[i0:i1]) if q_k is not None else torch.zeros((m_c, i1 - i0), device=dev, dtype=h_in.dtype)
                if q_res is not None and student_vocab.u_res is not None:
                    z_b = z_b + F.linear(q_res, student_vocab.u_res[t_off + i0 : t_off + i1])
                yield t_off + i0, t_off + i1, ids_c, z_b, z_b.to(dtype=torch.float64)
            p_off += n_k
            t_off += n_k

    def _eval_log_m0_and_mean_z(
        tile_cache: list[tuple[int, int, torch.Tensor, torch.Tensor]],
        cur_s_dep: torch.Tensor,
        cur_b_dep: torch.Tensor,
        dt_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact log-domain streaming `log M_{0,v}(dt)` and tilted mean `M_{1,v}(dt) / M_{0,v}(dt)`
        using ACTUAL deployed-precision `z_cur` (`B6`)."""
        m_run = torch.full((v_tail,), float("-inf"), device=dev, dtype=torch.float64)
        s0_run = torch.zeros((v_tail,), device=dev, dtype=torch.float64)
        s1_run = torch.zeros((v_tail,), device=dev, dtype=torch.float64)
        for t0, t1, max_s, lse_s in tile_cache:
            hs_c = hs_2d[t0:t1]
            for tc0, tc1, _ids_c, z_b_dep, z_b in _iter_base_tail_logits_tile(hs_c):
                z_cur = (z_b_dep * cur_s_dep[tc0:tc1].unsqueeze(0) + cur_b_dep[tc0:tc1].unsqueeze(0)).to(dtype=torch.float64)
                log_q_c = (z_cur - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                a_c = log_q_c + dt_vec[tc0:tc1].unsqueeze(0) * z_b
                mc = a_c.amax(dim=0)
                prev_m = m_run[tc0:tc1]
                nm = torch.maximum(prev_m, mc)
                sc_p = torch.where(torch.isfinite(prev_m), torch.exp((prev_m - nm).clamp(max=0.0)), torch.zeros_like(prev_m))
                w_c = torch.exp((a_c - nm.unsqueeze(0)).clamp(max=0.0))
                s0_run[tc0:tc1] = s0_run[tc0:tc1] * sc_p + w_c.sum(dim=0)
                s1_run[tc0:tc1] = s1_run[tc0:tc1] * sc_p + (w_c * z_b).sum(dim=0)
                m_run[tc0:tc1] = nm
        log_m0 = torch.where(
            torch.isfinite(m_run),
            m_run + torch.log(s0_run.clamp(min=1.0e-300)) - log_n,
            torch.full_like(m_run, float("-inf")),
        )
        mean_z = s1_run / s0_run.clamp(min=1.0e-300)
        return log_m0, mean_z

    def _coupled_majorizer_u(
        log_q_head: torch.Tensor,
        p_tail_v: torch.Tensor,
        pz_tail_v: torch.Tensor,
        db_v: torch.Tensor,
        ds_v: torch.Tensor,
        log_m0_v: torch.Tensor,
    ) -> float:
        """Exact coupled Jensen MM majorizer `U(db, ds) >= KL(q') - KL(q)` with `U(0, 0) == 0`."""
        log_terms = log_m0_v + db_v
        if v_h > 0:
            log_z_maj = torch.logsumexp(torch.cat((log_q_head.unsqueeze(0), log_terms), dim=0), dim=0)
        else:
            log_z_maj = torch.logsumexp(log_terms, dim=0)
        u_t = log_z_maj - (p_tail_v * db_v + pz_tail_v * ds_v).sum()
        return float(u_t.item())

    outer_history: list[dict[str, Any]] = []
    cur_kl = kl_tr_before

    try:
        with _no_autocast_ctx():
            for _o_it in range(outer):
                p_tail = torch.zeros((v_tail,), device=dev, dtype=torch.float64)
                pz_tail = torch.zeros((v_tail,), device=dev, dtype=torch.float64)
                lp_tail_m = torch.full((v_tail,), float("-inf"), device=dev, dtype=torch.float64)
                lp_tail_se = torch.zeros((v_tail,), device=dev, dtype=torch.float64)
                lp_head_acc = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
                lq_head_acc = torch.full((), float("-inf"), device=dev, dtype=torch.float64)

                tile_cache: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
                for t0 in range(0, n_tot, t_chk):
                    t1 = min(n_tot, t0 + t_chk)
                    ht_c = ht_2d[t0:t1]
                    hs_c = hs_2d[t0:t1]
                    max_t, lse_t, max_s, lse_s, _a1, _mr, _sr, _nf = _stream_teacher_student_lse_for_tile(
                        ht_c, hs_c, wt, student_vocab,
                        bias_teacher_centered=bt_cent, vocab_chunk_size=v_chk,
                        logit_compute_dtype=logit_compute_dtype,
                    )
                    tile_cache.append((t0, t1, max_s, lse_s))
                    ht_proj = ht_c.to(dtype=logit_compute_dtype)
                    if v_h > 0:
                        for s0 in range(0, v_h, v_chk):
                            s1 = min(v_h, s0 + v_chk)
                            h_ids = head_ids[s0:s1]
                            zt_h = F.linear(ht_proj, wt.index_select(0, h_ids).to(dtype=logit_compute_dtype)).to(dtype=torch.float64)
                            if bt_cent is not None:
                                zt_h = zt_h + bt_cent.index_select(0, h_ids).unsqueeze(0)
                            zs_h = F.linear(hs_c.to(dtype=student_vocab.e_head.dtype), student_vocab.e_head[s0:s1]).to(dtype=torch.float64)
                            lp_h_c = (zt_h - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                            lq_h_c = (zs_h - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                            lp_head_acc = torch.logaddexp(lp_head_acc, torch.logsumexp(lp_h_c.reshape(-1), dim=0))
                            lq_head_acc = torch.logaddexp(lq_head_acc, torch.logsumexp(lq_h_c.reshape(-1), dim=0))
                    for tc0, tc1, ids_c, _z_b_dep, z_b in _iter_base_tail_logits_tile(hs_c):
                        zt_c = F.linear(ht_proj, wt.index_select(0, ids_c).to(dtype=logit_compute_dtype)).to(dtype=torch.float64)
                        if bt_cent is not None:
                            zt_c = zt_c + bt_cent.index_select(0, ids_c).unsqueeze(0)
                        lp_c = (zt_c - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                        pt_c = torch.exp(lp_c.clamp(max=0.0))
                        p_tail[tc0:tc1] = p_tail[tc0:tc1] + pt_c.sum(dim=0)
                        pz_tail[tc0:tc1] = pz_tail[tc0:tc1] + (pt_c * z_b).sum(dim=0)
                        cp_m = lp_c.amax(dim=0)
                        prev_m = lp_tail_m[tc0:tc1]
                        nm = torch.maximum(prev_m, cp_m)
                        prev_se = lp_tail_se[tc0:tc1] * torch.where(
                            torch.isfinite(prev_m), torch.exp((prev_m - nm).clamp(max=0.0)), torch.zeros_like(prev_m)
                        )
                        lp_tail_m[tc0:tc1] = nm
                        lp_tail_se[tc0:tc1] = prev_se + torch.exp((lp_c - nm.unsqueeze(0)).clamp(max=0.0)).sum(dim=0)

                p_tail = p_tail * inv_n
                pz_tail = pz_tail * inv_n
                log_p_tail = torch.where(
                    torch.isfinite(lp_tail_m),
                    lp_tail_m + torch.log(lp_tail_se.clamp(min=1.0e-300)) - log_n,
                    torch.full_like(lp_tail_m, float("-inf")),
                )
                log_p_head = lp_head_acc - log_n
                log_q_head = lq_head_acc - log_n

                cur_s_dep = student_vocab.tail_scale.detach().clone()
                cur_b_dep = student_vocab.tail_bias.detach().clone()
                cur_s64 = cur_s_dep.to(dtype=torch.float64)
                cur_b64 = cur_b_dep.to(dtype=torch.float64)
                log_q_tail, _ = _eval_log_m0_and_mean_z(tile_cache, cur_s_dep, cur_b_dep, torch.zeros_like(cur_s64))
                q_tail = torch.exp(log_q_tail.clamp(max=0.0))

                dt_lo = (s_lo - cur_s64).clone()
                dt_hi = (s_hi - cur_s64).clone()
                active_t = p_tail > eps_f
                target_z = torch.where(active_t, pz_tail / p_tail.clamp(min=eps_f), torch.zeros_like(pz_tail))

                # Step B: Exact log-domain parallel bisection for BOTH `P_v > 0` (moment matching) AND
                # `P_v == 0` (minimizing `M_{0,v}(t)` on `[dt_lo, dt_hi]`, `B6`)!
                for _bi in range(bisect):
                    dt_mid = 0.5 * (dt_lo + dt_hi)
                    _lm0, mean_z_q = _eval_log_m0_and_mean_z(tile_cache, cur_s_dep, cur_b_dep, dt_mid)
                    go_left = mean_z_q > target_z
                    dt_hi = torch.where(go_left, dt_mid, dt_hi)
                    dt_lo = torch.where(~go_left, dt_mid, dt_lo)

                dt_star = (0.5 * (dt_lo + dt_hi)).clamp(min=s_lo - cur_s64, max=s_hi - cur_s64)
                log_m0_star, _ = _eval_log_m0_and_mean_z(tile_cache, cur_s_dep, cur_b_dep, dt_star)
                if v_h > 0 and bool(torch.isfinite(log_p_head).item()) and bool(torch.isfinite(log_q_head).item()):
                    head_shift = log_p_head - log_q_head
                else:
                    head_shift = torch.zeros((), device=dev, dtype=torch.float64)

                db_active = (log_p_tail - log_m0_star) - head_shift
                # B6: Suppress excess zero-mass tail rows (`P_v == 0, Q_v > 0`) cleanly inside clip bounds!
                if clip_f is not None:
                    db_zero = torch.minimum(torch.full_like(cur_b64, -clip_f) - cur_b64, torch.zeros_like(cur_b64))
                else:
                    db_zero = torch.where(log_q_tail > -500.0, torch.full_like(cur_b64, -12.0), torch.zeros_like(cur_b64))
                db_raw = torch.where(active_t, db_active, db_zero)
                new_b_raw = cur_b64 + db_raw
                new_b64 = new_b_raw.clamp(min=-clip_f, max=clip_f) if clip_f is not None else new_b_raw
                new_s64 = (cur_s64 + dt_star).clamp(min=s_lo, max=s_hi)

                # Quantize candidate to deployed parameter dtype BEFORE majorizer check (`B6`)!
                s_cast = new_s64.to(dtype=student_vocab.tail_scale.dtype)
                b_cast = new_b64.to(dtype=student_vocab.tail_bias.dtype)
                if not (bool(torch.isfinite(s_cast).all().item()) and bool(torch.isfinite(b_cast).all().item())):
                    outer_history.append({"kl_before": cur_kl, "kl_after": cur_kl, "majorizer_delta": 0.0, "step_accepted": 0.0})
                    break

                ds_real = s_cast.to(dtype=torch.float64) - cur_s64
                db_real = b_cast.to(dtype=torch.float64) - cur_b64
                log_m0_real, _ = _eval_log_m0_and_mean_z(tile_cache, cur_s_dep, cur_b_dep, ds_real)

                term_full = torch.exp((db_real + log_m0_real + head_shift).clamp(max=500.0)) - (p_tail * db_real + pz_tail * ds_real)
                term_bonly = torch.exp((db_real + log_q_tail + head_shift).clamp(max=500.0)) - (p_tail * db_real)
                prefer_bonly = (~torch.isfinite(term_full)) | (term_bonly < term_full)
                ds_cand = torch.where(prefer_bonly, torch.zeros_like(ds_real), ds_real)
                log_m0_cand = torch.where(prefer_bonly, log_q_tail, log_m0_real)
                db_cand = db_real
                u_delta_fp64 = _coupled_majorizer_u(log_q_head, p_tail, pz_tail, db_cand, ds_cand, log_m0_cand)

                if (not math.isfinite(u_delta_fp64)) or (u_delta_fp64 > 1.0e-12):
                    phi_full = (torch.exp((db_real + log_m0_real).clamp(max=500.0)) - q_tail) - (p_tail * db_real + pz_tail * ds_real)
                    phi_bonly = (torch.exp((db_real + log_q_tail).clamp(max=500.0)) - q_tail) - (p_tail * db_real)
                    use_f = torch.isfinite(phi_full) & (phi_full <= 0.0) & (phi_full <= phi_bonly)
                    use_b = (~use_f) & torch.isfinite(phi_bonly) & (phi_bonly <= 0.0)
                    db_cand = torch.where(use_f | use_b, db_real, torch.zeros_like(db_real))
                    ds_cand = torch.where(use_f, ds_real, torch.zeros_like(ds_real))

                s_final = (cur_s64 + ds_cand).to(dtype=student_vocab.tail_scale.dtype)
                b_final = (cur_b64 + db_cand).to(dtype=student_vocab.tail_bias.dtype)
                if not (bool(torch.isfinite(s_final).all().item()) and bool(torch.isfinite(b_final).all().item())):
                    outer_history.append({"kl_before": cur_kl, "kl_after": cur_kl, "majorizer_delta": 0.0, "step_accepted": 0.0})
                    break

                # B6: Verify EXACT deployed-precision coupled majorizer `U_deployed = log(E_Q[exp(dz)]) - E_P[dz]`
                # on ACTUAL deployed BF16/FP16/FP32/FP64 logit arithmetic before accepting!
                u_deployed = _compute_deployed_logit_jensen_u_v73(
                    h_teacher_train,
                    h_student_train,
                    w_teacher,
                    student_vocab,
                    new_tail_bias=b_final,
                    new_tail_scale=s_final,
                    bias_teacher=bias_teacher,
                    tok_chunk_size=t_chk,
                    vocab_chunk_size=v_chk,
                    logit_compute_dtype=logit_compute_dtype,
                )
                if (not math.isfinite(u_deployed)) or (u_deployed > 1.0e-12):
                    # Try bias-only deployed fallback `(cur_s_dep, b_final)` in case BF16/FP16 scale rounding broke U!
                    u_bonly_dep = _compute_deployed_logit_jensen_u_v73(
                        h_teacher_train,
                        h_student_train,
                        w_teacher,
                        student_vocab,
                        new_tail_bias=b_final,
                        new_tail_scale=cur_s_dep,
                        bias_teacher=bias_teacher,
                        tok_chunk_size=t_chk,
                        vocab_chunk_size=v_chk,
                        logit_compute_dtype=logit_compute_dtype,
                    )
                    if math.isfinite(u_bonly_dep) and (u_bonly_dep <= 1.0e-12):
                        s_final = cur_s_dep
                        u_deployed = u_bonly_dep
                    else:
                        outer_history.append({"kl_before": cur_kl, "kl_after": cur_kl, "majorizer_delta": 0.0, "step_accepted": 0.0})
                        break

                prev_s = cur_s_dep
                prev_b = cur_b_dep
                student_vocab.tail_scale.copy_(s_final)
                student_vocab.tail_bias.copy_(b_final)
                next_kl = evaluate_streamed_vocab_kl_v73(
                    h_teacher_train, h_student_train, w_teacher, student_vocab,
                    bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
                    logit_compute_dtype=logit_compute_dtype,
                )["kl"]
                if (not math.isfinite(next_kl)) or (next_kl > cur_kl + 1.0e-12):
                    student_vocab.tail_scale.copy_(prev_s)
                    student_vocab.tail_bias.copy_(prev_b)
                    outer_history.append({"kl_before": cur_kl, "kl_after": cur_kl, "majorizer_delta": 0.0, "step_accepted": 0.0})
                    break
                outer_history.append(
                    {"kl_before": cur_kl, "kl_after": next_kl, "majorizer_delta": u_deployed, "step_accepted": 1.0}
                )
                cur_kl = next_kl

        kl_tr_after = cur_kl
        kl_va_after: float | None = None
        rolled_back = False
        if h_teacher_val is not None and h_student_val is not None:
            kl_va_after = evaluate_streamed_vocab_kl_v73(
                h_teacher_val, h_student_val, w_teacher, student_vocab,
                bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
                logit_compute_dtype=logit_compute_dtype,
            )["kl"]
            assert kl_va_before is not None
            if (not math.isfinite(kl_va_after)) or (kl_va_after > kl_va_before):
                student_vocab.tail_bias.copy_(orig_bias)
                student_vocab.tail_scale.copy_(orig_scale)
                rolled_back = True
                kl_va_after = kl_va_before
                kl_tr_after = kl_tr_before
    except Exception:
        student_vocab.tail_bias.copy_(orig_bias)
        student_vocab.tail_scale.copy_(orig_scale)
        raise

    return {
        "kl_train_before": kl_tr_before,
        "kl_train_after": kl_tr_after,
        "kl_val_before": kl_va_before,
        "kl_val_after": kl_va_after,
        "rolled_back": rolled_back,
        "outer_history": outer_history,
        "zero_backprop_verified": True,
    }


@torch.no_grad()
def select_head_by_restoration_score_v73(
    w_teacher: torch.Tensor,
    h_teacher_train: torch.Tensor,
    h_out: torch.Tensor,
    p_out: torch.Tensor,
    *,
    v_head: int,
    tier_sizes: Sequence[int],
    tier_ranks: Sequence[int],
    p_in: torch.Tensor | None = None,
    h_in: torch.Tensor | None = None,
    lambda_in: float = 0.0,
    h_teacher_val: torch.Tensor | None = None,
    use_gauge_centering: bool = True,
    use_tail_bias: bool = True,
    use_tail_scale: bool = False,
    semitied_residual_rank: int = 0,
    ridge: float = 1.0e-6,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    deploy_dtype: torch.dtype | None = None,
) -> tuple[MultiTierTiedVocabV73, dict[str, Any]]:
    """Stage II V7: Compile a 4-tier vocab using exact Booster II restoration-damage ranking
    (`B_v` + optional tied input-side metric error), gated against frequency-ranked baseline KL!"""
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_sz = int(w_teacher.size(0))
    v_chk = _effective_vocab_chunk(vocab_chunk_size, v_sz)

    base_voc, base_diag = compile_multitier_vocab_v73(
        w_teacher, h_out, p_out,
        v_head=v_head, tier_sizes=tier_sizes, tier_ranks=tier_ranks,
        p_in=p_in, h_in=h_in, lambda_in=lambda_in,
        use_gauge_centering=use_gauge_centering, use_tail_bias=use_tail_bias,
        use_tail_scale=use_tail_scale, semitied_residual_rank=semitied_residual_rank,
        ridge=ridge, deploy_dtype=deploy_dtype,
    )
    r_ref = tier_ranks[0] if tier_ranks else 0
    probe_voc, _ = compile_multitier_vocab_v73(
        w_teacher, h_out, p_out,
        v_head=0, tier_sizes=(v_sz,), tier_ranks=(r_ref,),
        p_in=p_in, h_in=h_in, lambda_in=lambda_in,
        use_gauge_centering=use_gauge_centering, use_tail_bias=False,
        use_tail_scale=False, semitied_residual_rank=0,
        ridge=ridge, deploy_dtype=torch.float64,
    )
    b_scores, _ = compute_exact_row_restoration_scores_v73(
        h_teacher_train, h_teacher_train, w_teacher, probe_voc,
        tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
    )
    scores = torch.where(torch.isfinite(b_scores), b_scores.clamp(min=0.0), torch.zeros_like(b_scores))
    if lambda_in > 0.0 and p_in is not None:
        dev = w_teacher.device
        hi_sq = (
            _spd_sqrt_and_inv_sqrt_f64(h_in.detach().to(device=dev, dtype=torch.float64), ridge=ridge, name="h_in")[0]
            if h_in is not None
            else None
        )
        in_sq = torch.empty((v_sz,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_sz, v_chk):
            v1 = min(v_sz, v0 + v_chk)
            ids_v = torch.arange(v0, v1, device=dev, dtype=torch.long)
            diff_c = (
                w_teacher[v0:v1].detach().to(device=dev, dtype=torch.float64)
                - probe_voc.embed(ids_v).to(dtype=torch.float64)
            )
            if hi_sq is not None:
                diff_c = diff_c @ hi_sq
            in_sq[v0:v1] = (diff_c * diff_c).sum(dim=-1)
        pi64 = p_in.detach().to(device=dev, dtype=torch.float64)
        pi64 = pi64 / pi64.sum().clamp(min=1.0e-300)
        scores = scores + float(lambda_in) * pi64 * in_sq

    cand_voc, cand_diag = compile_multitier_vocab_v73(
        w_teacher, h_out, p_out,
        v_head=v_head, tier_sizes=tier_sizes, tier_ranks=tier_ranks,
        p_in=p_in, h_in=h_in, lambda_in=lambda_in,
        row_ranking_scores=scores,
        use_gauge_centering=use_gauge_centering, use_tail_bias=use_tail_bias,
        use_tail_scale=use_tail_scale, semitied_residual_rank=semitied_residual_rank,
        ridge=ridge, deploy_dtype=deploy_dtype,
    )
    h_eval = h_teacher_val if h_teacher_val is not None else h_teacher_train
    kl_base = evaluate_streamed_vocab_kl_v73(
        h_eval, h_eval, w_teacher, base_voc, tok_chunk_size=t_chk, vocab_chunk_size=v_chk
    )["kl"]
    kl_cand = evaluate_streamed_vocab_kl_v73(
        h_eval, h_eval, w_teacher, cand_voc, tok_chunk_size=t_chk, vocab_chunk_size=v_chk
    )["kl"]
    if not math.isfinite(kl_base):
        raise ValueError("Frequency-ranked baseline KL is non-finite")
    accepted = math.isfinite(kl_cand) and (kl_cand <= kl_base)
    chosen_voc = cand_voc if accepted else base_voc
    chosen_diag = cand_diag if accepted else base_diag
    return chosen_voc, {
        "compile_diag": chosen_diag,
        "kl_freq_baseline": kl_base,
        "kl_restoration_ranked": kl_cand if math.isfinite(kl_cand) else None,
        "restoration_ranking_accepted": bool(accepted),
        "zero_backprop_verified": True,
    }


@torch.no_grad()
def fit_semitied_output_residual_v73(
    w_teacher: torch.Tensor,
    student_vocab: MultiTierTiedVocabV73,
    h_out: torch.Tensor,
    p_out: torch.Tensor,
    *,
    ridge: float = 1.0e-6,
    h_teacher_val: torch.Tensor | None = None,
    h_student_val: torch.Tensor | None = None,
    bias_teacher: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    logit_compute_dtype: torch.dtype = torch.float64,
) -> dict[str, Any]:
    """Booster VI: Exact weighted SVD low-rank output residual `E_out = E_0 + U_res B_res^T`
    minimizing `0.5 * ||D_o^{1/2} (R - C) H_o^{1/2}||_F^2` on tail rows `R = E_T - E_{0, T}`.

    B4/B7/N12: Uses unified nullspace-stabilized metric roots + column balancing + post-cast
    finiteness validation before commit, exact rollback on nonfinite/regressed val KL or exceptions,
    and reports `surrogate_loss_drop = 0.0` whenever rolled back."""
    if student_vocab.u_res is None or student_vocab.b_res is None or student_vocab.r_delta == 0 or student_vocab.v_tail == 0:
        raise ValueError("student_vocab must have semitied_residual_rank > 0 and v_tail > 0")
    if (h_teacher_val is None) != (h_student_val is None):
        raise ValueError("h_teacher_val and h_student_val must either both be provided or both be None")
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _effective_vocab_chunk(vocab_chunk_size, student_vocab.vocab_size)
    dev = student_vocab.e_head.device
    d = student_vocab.d_model
    v_h = student_vocab.v_head
    v_tail = student_vocab.v_tail
    r_d = student_vocab.r_delta
    tail_ids = student_vocab.perm[v_h:]

    orig_u = student_vocab.u_res.detach().clone()
    orig_b = student_vocab.b_res.detach().clone()
    kl_va_before: float | None = None
    if h_teacher_val is not None and h_student_val is not None:
        kl_va_before = evaluate_streamed_vocab_kl_v73(
            h_teacher_val, h_student_val, w_teacher, student_vocab,
            bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
            logit_compute_dtype=logit_compute_dtype,
        )["kl"]
        if not math.isfinite(kl_va_before):
            raise ValueError("Initial validation KL before Booster VI is non-finite")

    try:
        with _no_autocast_ctx():
            e64 = w_teacher.detach().to(device=dev, dtype=torch.float64)
            if not bool(torch.isfinite(e64).all().item()):
                raise ValueError("w_teacher contains non-finite entries")
            mu64 = (
                student_vocab.input_mean.detach().to(device=dev, dtype=torch.float64)
                if student_vocab.input_mean is not None
                else torch.zeros((d,), device=dev, dtype=torch.float64)
            )
            e_target_tail = e64.index_select(0, tail_ids) - mu64.unsqueeze(0)
            po64 = p_out.detach().to(device=dev, dtype=torch.float64)
            if tuple(po64.shape) != (student_vocab.vocab_size,) or (not bool(torch.isfinite(po64).all().item())) or bool((po64 < 0.0).any().item()):
                raise ValueError("p_out must be finite non-negative 1D tensor of length vocab_size")
            po_s = float(po64.sum().item())
            if po_s <= 0.0:
                raise ValueError("p_out has zero total mass")
            po64 = po64 / po_s
            d_o_tail = po64.index_select(0, tail_ids)
            ho_sqrt, ho_inv_sqrt, ho_diag = _spd_sqrt_and_inv_sqrt_f64(
                h_out.detach().to(device=dev, dtype=torch.float64), ridge=ridge, name="h_out"
            )
            basis64 = student_vocab.basis.detach().to(device=dev, dtype=torch.float64)

            cov_r = torch.zeros((d, d), device=dev, dtype=torch.float64)
            t_off = 0
            for k_idx, (n_k, r_k) in enumerate(zip(student_vocab.tier_sizes, student_vocab.tier_ranks)):
                uk64 = student_vocab.tier_codes[k_idx].detach().to(device=dev, dtype=torch.float64)
                bk64 = basis64[:, :r_k]
                for i0 in range(0, n_k, v_chk):
                    i1 = min(n_k, i0 + v_chk)
                    e0_c = uk64[i0:i1] @ bk64.transpose(0, 1) if r_k > 0 else torch.zeros((i1 - i0, d), device=dev, dtype=torch.float64)
                    r_c = e_target_tail[t_off + i0 : t_off + i1] - e0_c
                    rw_c = r_c @ ho_sqrt
                    wc = d_o_tail[t_off + i0 : t_off + i1].unsqueeze(-1)
                    cov_r = cov_r + (rw_c * wc).transpose(0, 1) @ rw_c
                t_off += n_k

            cov_r = 0.5 * (cov_r + cov_r.transpose(0, 1))
            evals, evecs = torch.linalg.eigh(cov_r)
            evals_desc = evals.flip(0).clamp(min=0.0)
            evecs_desc = evecs.flip(1)
            v_r = evecs_desc[:, :r_d]
            ev_r = evals_desc[:r_d]
            ev_scale = float(ev_r[0].item()) if r_d > 0 else 0.0
            active_cols = ev_r > max(1.0e-30, 1.0e-24 * ev_scale) if ev_scale > 0.0 else torch.zeros_like(ev_r, dtype=torch.bool)
            proposed_surrogate_drop = 0.5 * float(ev_r.sum().item())
            total_res_surrogate = 0.5 * float(evals_desc.sum().item())

            # Exact projection with nullspace stabilization + column balancing (`B7`)
            b_res64 = (ho_inv_sqrt @ v_r) * active_cols.to(dtype=torch.float64).unsqueeze(0)
            proj_r = (ho_sqrt @ v_r) * active_cols.to(dtype=torch.float64).unsqueeze(0)
            u_res64 = torch.empty((v_tail, r_d), device=dev, dtype=torch.float64)
            t_off = 0
            for k_idx, (n_k, r_k) in enumerate(zip(student_vocab.tier_sizes, student_vocab.tier_ranks)):
                uk64 = student_vocab.tier_codes[k_idx].detach().to(device=dev, dtype=torch.float64)
                bk64 = basis64[:, :r_k]
                for i0 in range(0, n_k, v_chk):
                    i1 = min(n_k, i0 + v_chk)
                    e0_c = uk64[i0:i1] @ bk64.transpose(0, 1) if r_k > 0 else torch.zeros((i1 - i0, d), device=dev, dtype=torch.float64)
                    r_c = e_target_tail[t_off + i0 : t_off + i1] - e0_c
                    u_res64[t_off + i0 : t_off + i1] = r_c @ proj_r
                t_off += n_k

            u_res64, b_res64 = _balance_factor_columns_f64(u_res64, b_res64)
            u_cast = u_res64.to(dtype=student_vocab.u_res.dtype)
            b_cast = b_res64.to(dtype=student_vocab.b_res.dtype)

        kl_va_after: float | None = None
        rolled_back = False
        if not (bool(torch.isfinite(u_cast).all().item()) and bool(torch.isfinite(b_cast).all().item())):
            rolled_back = True
            kl_va_after = kl_va_before
        else:
            student_vocab.u_res.copy_(u_cast)
            student_vocab.b_res.copy_(b_cast)
            if h_teacher_val is not None and h_student_val is not None:
                kl_va_after = evaluate_streamed_vocab_kl_v73(
                    h_teacher_val, h_student_val, w_teacher, student_vocab,
                    bias_teacher=bias_teacher, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
                    logit_compute_dtype=logit_compute_dtype,
                )["kl"]
                assert kl_va_before is not None
                if (not math.isfinite(kl_va_after)) or (kl_va_after > kl_va_before):
                    student_vocab.u_res.copy_(orig_u)
                    student_vocab.b_res.copy_(orig_b)
                    rolled_back = True
                    kl_va_after = kl_va_before
    except Exception:
        student_vocab.u_res.copy_(orig_u)
        student_vocab.b_res.copy_(orig_b)
        raise

    realized_drop = 0.0 if rolled_back else proposed_surrogate_drop
    return {
        "r_delta": r_d,
        "surrogate_loss_before": total_res_surrogate,
        "proposed_surrogate_loss_drop": proposed_surrogate_drop,
        "surrogate_loss_drop": realized_drop,
        "surrogate_loss_after": max(0.0, total_res_surrogate - realized_drop),
        "kl_val_before": kl_va_before,
        "kl_val_after": kl_va_after,
        "rolled_back": rolled_back,
        "h_out_diag": ho_diag,
        "zero_backprop_verified": True,
    }


# ============================================================================
# SECTION 4: Family C Shared-Input Concatenated Mixer Factorization
#            (W_Delta = [W_qkv; W_z] & W_A = [W_Q; W_K; W_V])
# ============================================================================


class SharedInputLowRankProjectionV73(nn.Module):
    """Balanced dense low-rank factorization `x -> A (B^T x)` of a concatenated shared-input
    projection stack (`W_Delta = [W_qkv; W_z]` or `W_A = [W_Q; W_K; W_V]`).

    Preserves ALL downstream head counts, recurrent state dims, QK-norm, and RoPE unchanged while
    exposing zero-copy `.split(block_sizes, dim=-1)` outputs and exact optional biases!
    """

    def __init__(
        self,
        in_features: int,
        block_out_sizes: Sequence[int],
        rank: int,
        *,
        has_bias: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = _validate_int(in_features, "in_features", min_val=1)
        if not block_out_sizes:
            raise ValueError("block_out_sizes must be non-empty")
        self.block_out_sizes = tuple(_validate_int(b, f"block_out_sizes[{i}]", min_val=1) for i, b in enumerate(block_out_sizes))
        self.total_out_features = sum(self.block_out_sizes)
        self.rank = _validate_int(rank, "rank", min_val=1)
        if self.rank > min(self.in_features, self.total_out_features):
            raise ValueError(
                f"rank={self.rank} exceeds min(in_features={self.in_features}, total_out={self.total_out_features})"
            )
        fkw: dict[str, Any] = {}
        if device is not None:
            fkw["device"] = device
        if dtype is not None:
            fkw["dtype"] = dtype
        self.down = nn.Linear(self.in_features, self.rank, bias=False, **fkw)  # B^T: [r, n]
        self.up = nn.Linear(self.rank, self.total_out_features, bias=bool(has_bias), **fkw)  # A: [m, r]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        y_stack = self.up(self.down(x))
        return torch.split(y_stack, self.block_out_sizes, dim=-1)

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def dense_baseline_parameters(self) -> int:
        b_cnt = self.total_out_features if self.up.bias is not None else 0
        return self.total_out_features * self.in_features + b_cnt

    def param_savings(self) -> int:
        return self.dense_baseline_parameters() - self.count_parameters()

    @staticmethod
    def compression_crossover_rank(total_out: int, in_features: int) -> float:
        m = _validate_int(total_out, "total_out", min_val=1)
        n = _validate_int(in_features, "in_features", min_val=1)
        return float(m * n) / float(m + n)


@torch.no_grad()
def factorize_shared_input_stack_v73(
    weights: Sequence[torch.Tensor],
    sigma_x: torch.Tensor,
    rank: int,
    *,
    biases: Sequence[torch.Tensor | None] | None = None,
    g_blocks: Sequence[torch.Tensor | None] | None = None,
    ridge_x: float = 1.0e-6,
    ridge_g: float = 1.0e-6,
    deploy_dtype: torch.dtype | None = None,
) -> tuple[SharedInputLowRankProjectionV73, dict[str, Any]]:
    """Exact FP64 activation-whitened (and optional block-diagonal output-metric `G`-weighted)
    SVD factorization of a concatenated shared-input stack `W = [W_1; ...; W_B]` (§2.6–§2.8):
      `G^{1/2} W Sigma_rho^{1/2} = U Lambda V^T`
      `A = G^{-1/2} U_r Lambda_r^{1/2}`, `B = Sigma_rho^{-1/2} V_r Lambda_r^{1/2}`."""
    if not weights:
        raise ValueError("weights must be non-empty")
    dev = weights[0].device
    out_dt = weights[0].dtype if deploy_dtype is None else deploy_dtype
    n_in = int(weights[0].size(1))
    block_sizes: list[int] = []
    for idx, w in enumerate(weights):
        if w.ndim != 2 or int(w.size(1)) != n_in:
            raise ValueError(f"weights[{idx}] must have shape (m_i, {n_in}), got {tuple(w.shape)}")
        block_sizes.append(int(w.size(0)))
    m_tot = sum(block_sizes)
    r = _validate_int(rank, "rank", min_val=1)
    if r > min(m_tot, n_in):
        raise ValueError(f"rank={r} > min(m_tot={m_tot}, n_in={n_in})")

    has_any_bias = False
    if biases is not None:
        if len(biases) != len(weights):
            raise ValueError(f"len(biases)={len(biases)} != len(weights)={len(weights)}")
        for idx, (b, b_sz) in enumerate(zip(biases, block_sizes)):
            if b is not None:
                if b.ndim != 1 or int(b.size(0)) != b_sz:
                    raise ValueError(f"biases[{idx}] must have shape ({b_sz},), got {tuple(b.shape)}")
                if not bool(torch.isfinite(b.detach()).all().item()):
                    raise ValueError(f"biases[{idx}] contains non-finite entries")
                has_any_bias = True

    if g_blocks is not None and len(g_blocks) != len(weights):
        raise ValueError(f"len(g_blocks)={len(g_blocks)} != len(weights)={len(weights)}")

    with _no_autocast_ctx():
        sig_sqrt, sig_inv_sqrt, sig_diag = _spd_sqrt_and_inv_sqrt_f64(
            sigma_x.detach().to(device=dev, dtype=torch.float64), ridge=ridge_x, name="sigma_x"
        )
        # Build G^{1/2} W Sigma^{1/2} blockwise using unified scale-aware PSD roots (`B7`)!
        m_blocks: list[torch.Tensor] = []
        g_inv_list: list[torch.Tensor | None] = []
        for idx, w in enumerate(weights):
            w64 = w.detach().to(device=dev, dtype=torch.float64)
            if not bool(torch.isfinite(w64).all().item()):
                raise ValueError(f"weights[{idx}] contains non-finite entries")
            ws = w64 @ sig_sqrt  # [m_i, n_in]
            gb = None if g_blocks is None else g_blocks[idx]
            if gb is not None:
                if gb.ndim == 1:
                    if int(gb.size(0)) != block_sizes[idx]:
                        raise ValueError(f"Diagonal g_blocks[{idx}] must have length {block_sizes[idx]}, got {int(gb.size(0))}")
                    gs_d, gi_d, _ = _diag_psd_sqrt_and_pinv_sqrt_f64(
                        gb.detach().to(device=dev, dtype=torch.float64), ridge=ridge_g, name=f"g_blocks[{idx}]"
                    )
                    m_blocks.append(gs_d.unsqueeze(-1) * ws)
                    g_inv_list.append(gi_d)
                else:
                    if tuple(gb.shape) != (block_sizes[idx], block_sizes[idx]):
                        raise ValueError(
                            f"Dense g_blocks[{idx}] must have shape ({block_sizes[idx]}, {block_sizes[idx]}), got {tuple(gb.shape)}"
                        )
                    gs, gi, _ = _spd_sqrt_and_inv_sqrt_f64(
                        gb.detach().to(device=dev, dtype=torch.float64), ridge=ridge_g, name=f"g_blocks[{idx}]"
                    )
                    m_blocks.append(gs @ ws)
                    g_inv_list.append(gi)
            else:
                m_blocks.append(ws)
                g_inv_list.append(None)

        m_mat = torch.cat(m_blocks, dim=0)  # [m_tot, n_in]
        # Direct thin FP64 SVD avoids squaring condition number (§4.4)
        u_s, s_vals, vh_s = torch.linalg.svd(m_mat, full_matrices=False)
        s_sq = s_vals * s_vals
        j_star_r = float(s_sq[r:].sum().item())
        j_total = float(s_sq.sum().item())
        sigma_next_sq = float(s_sq[r].item()) if r < int(s_sq.numel()) else 0.0
        marginal_slope = sigma_next_sq / float(2 * (m_tot + n_in))

        u_r = u_s[:, :r]  # [m_tot, r]
        s_top = s_vals[:r].clamp(min=0.0)
        s_max_val = float(s_vals[0].item()) if int(s_vals.numel()) > 0 else 0.0
        active_s = s_top > max(1.0e-30, 1.0e-15 * s_max_val) if s_max_val > 0.0 else torch.zeros_like(s_top, dtype=torch.bool)
        s_r_sqrt = torch.where(active_s, torch.sqrt(s_top), torch.zeros_like(s_top))  # [r]
        v_r = vh_s[:r, :].transpose(0, 1)  # [n_in, r]

        # Balanced factors with nullspace pseudoinverse stabilization + column equilibration (`B7`):
        # A = G^{+1/2} U_r Lambda_r^{1/2}, B = Sigma^{+1/2} V_r Lambda_r^{1/2}
        u_scaled = u_r * s_r_sqrt.unsqueeze(0)  # [m_tot, r]
        a_parts: list[torch.Tensor] = []
        off = 0
        for b_sz, g_inv in zip(block_sizes, g_inv_list):
            ub = u_scaled[off : off + b_sz]
            if g_inv is None:
                a_parts.append(ub)
            elif g_inv.ndim == 1:
                a_parts.append(g_inv.unsqueeze(-1) * ub)
            else:
                a_parts.append(g_inv @ ub)
            off += b_sz
        a64 = torch.cat(a_parts, dim=0)  # [m_tot, r]
        b64 = sig_inv_sqrt @ (v_r * s_r_sqrt.unsqueeze(0))  # [n_in, r]
        a64, b64 = _balance_factor_columns_f64(a64, b64)

        b_cast = b64.transpose(0, 1).to(dtype=out_dt)
        a_cast = a64.to(dtype=out_dt)
        if not (bool(torch.isfinite(b_cast).all().item()) and bool(torch.isfinite(a_cast).all().item())):
            raise ValueError(f"Factorized projection weights became non-finite after cast to {out_dt}")

        b_cat_cast: torch.Tensor | None = None
        if has_any_bias and biases is not None:
            b_cat_cast = torch.cat(
                [
                    (
                        b.detach().to(device=dev, dtype=out_dt)
                        if b is not None
                        else torch.zeros((bsz_i,), device=dev, dtype=out_dt)
                    )
                    for b, bsz_i in zip(biases, block_sizes)
                ],
                dim=0,
            )
            if not bool(torch.isfinite(b_cat_cast).all().item()):
                raise ValueError(f"Concatenated biases became non-finite after cast to {out_dt}")

        mod = SharedInputLowRankProjectionV73(
            n_in, block_sizes, r, has_bias=has_any_bias, device=dev, dtype=out_dt
        )
        mod.down.weight.copy_(b_cast)  # [r, n_in]
        mod.up.weight.copy_(a_cast)  # [m_tot, r]
        if b_cat_cast is not None and mod.up.bias is not None:
            mod.up.bias.copy_(b_cat_cast)

        diag: dict[str, Any] = {
            "total_out_features": m_tot,
            "in_features": n_in,
            "rank": r,
            "crossover_rank": SharedInputLowRankProjectionV73.compression_crossover_rank(m_tot, n_in),
            "dense_params": mod.dense_baseline_parameters(),
            "factored_params": mod.count_parameters(),
            "param_savings": mod.param_savings(),
            "j_star_r_exact": j_star_r,
            "j_total_energy": j_total,
            "rel_spectral_tail": (j_star_r / j_total) if j_total > 0.0 else 0.0,
            "marginal_slope_lambda_r": marginal_slope,
            "ridge_x_applied": float(ridge_x),
            "ridge_g_applied": float(ridge_g) if (g_blocks is not None and any(g is not None for g in g_blocks)) else 0.0,
            "sigma_x_diag": sig_diag,
            "zero_backprop_verified": True,
        }
        return mod, diag


@torch.no_grad()
def evaluate_mixer_rank_frontier_v73(
    name: str,
    weights: Sequence[torch.Tensor],
    sigma_x: torch.Tensor,
    candidate_ranks: Sequence[int],
    *,
    has_bias: bool | Sequence[bool] = False,
    g_blocks: Sequence[torch.Tensor | None] | None = None,
    ridge_x: float = 1.0e-6,
    ridge_g: float = 1.0e-6,
    distortion_scale: float = 1.0,
) -> vc73.ComponentSpecV73:
    """Compute exact 1-SVD rank-distortion frontier for a shared-input mixer stack and return a
    `vocab_compression_v73.ComponentSpecV73` (always including the dense identity option!)."""
    if not weights:
        raise ValueError("weights must be non-empty")
    dev = weights[0].device
    n_in = int(weights[0].size(1))
    block_sizes: list[int] = []
    for idx, w in enumerate(weights):
        if w.ndim != 2 or int(w.size(1)) != n_in:
            raise ValueError(f"weights[{idx}] must have shape (m_i, {n_in}), got {tuple(w.shape)}")
        block_sizes.append(int(w.size(0)))
    m_tot = sum(block_sizes)
    if g_blocks is not None and len(g_blocks) != len(weights):
        raise ValueError(f"len(g_blocks)={len(g_blocks)} != len(weights)={len(weights)}")
    d_scale = _validate_float(distortion_scale, "distortion_scale", min_val=0.0, strict_min=True)

    with _no_autocast_ctx():
        sig_sqrt, _, _ = _spd_sqrt_and_inv_sqrt_f64(
            sigma_x.detach().to(device=dev, dtype=torch.float64), ridge=ridge_x, name="sigma_x"
        )
        m_blocks: list[torch.Tensor] = []
        for idx, w in enumerate(weights):
            w64 = w.detach().to(device=dev, dtype=torch.float64)
            if not bool(torch.isfinite(w64).all().item()):
                raise ValueError(f"weights[{idx}] contains non-finite entries")
            ws = w64 @ sig_sqrt
            gb = None if g_blocks is None else g_blocks[idx]
            if gb is not None:
                if gb.ndim == 1:
                    if int(gb.size(0)) != block_sizes[idx]:
                        raise ValueError(f"Diagonal g_blocks[{idx}] length != {block_sizes[idx]}")
                    gs_d, _, _ = _diag_psd_sqrt_and_pinv_sqrt_f64(
                        gb.detach().to(device=dev, dtype=torch.float64), ridge=ridge_g, name=f"g_blocks[{idx}]"
                    )
                    m_blocks.append(gs_d.unsqueeze(-1) * ws)
                else:
                    if tuple(gb.shape) != (block_sizes[idx], block_sizes[idx]):
                        raise ValueError(f"Dense g_blocks[{idx}] shape != ({block_sizes[idx]}, {block_sizes[idx]})")
                    gs, _, _ = _spd_sqrt_and_inv_sqrt_f64(
                        gb.detach().to(device=dev, dtype=torch.float64), ridge=ridge_g, name=f"g_blocks[{idx}]"
                    )
                    m_blocks.append(gs @ ws)
            else:
                m_blocks.append(ws)
        s_vals = torch.linalg.svdvals(torch.cat(m_blocks, dim=0))
        s_sq = s_vals * s_vals

    if isinstance(has_bias, bool):
        dense_bias_p = m_tot if has_bias else 0
        factored_bias_p = dense_bias_p
    else:
        hb_list = [bool(x) for x in has_bias]
        if len(hb_list) != len(weights):
            raise ValueError(f"len(has_bias)={len(hb_list)} != len(weights)={len(weights)}")
        dense_bias_p = sum(b_sz for b_sz, hb in zip(block_sizes, hb_list) if hb)
        factored_bias_p = m_tot if any(hb_list) else 0
    dense_p = m_tot * n_in + dense_bias_p
    opts: list[vc73.ComponentOptionV73] = [
        vc73.ComponentOptionV73(label="dense", params=dense_p, kl_distortion=0.0, metadata={"rank": min(m_tot, n_in), "family": "mixer"})
    ]
    seen_r: set[int] = set()
    for r_raw in candidate_ranks:
        r = _validate_int(r_raw, "candidate_rank", min_val=1)
        if r >= min(m_tot, n_in) or r in seen_r:
            continue
        p_r = r * (m_tot + n_in) + factored_bias_p
        if p_r >= dense_p:
            continue
        seen_r.add(r)
        j_r = float(s_sq[r:].sum().item()) * d_scale
        opts.append(vc73.ComponentOptionV73(label=f"r={r}", params=p_r, kl_distortion=j_r, metadata={"rank": r, "family": "mixer"}))
    return vc73.ComponentSpecV73(name=str(name), options=tuple(opts))


# ============================================================================
# SECTION 5: 8-Way `(input, output, core) in {0, 1}^3` Factorial Diagnostic
# ============================================================================


@torch.no_grad()
def run_8way_factorial_diagnostic_v73(
    *,
    teacher_embed_fn: Callable[[torch.Tensor], torch.Tensor],
    student_embed_fn: Callable[[torch.Tensor], torch.Tensor],
    teacher_core_fn: Callable[..., torch.Tensor],
    student_core_fn: Callable[..., torch.Tensor],
    teacher_head: Any,
    student_head: Any,
    vocab_size: int,
    d_model: int,
    calib_batches: Mapping[str, Sequence[eval73.EvalBatchV73]],
    heldout_batches: Mapping[str, Sequence[eval73.EvalBatchV73]],
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run Astra's exact 8-way `(input, output, core) in {0, 1}^3` factorial decomposition (§1.5,
    Stage I B5–B12) on BOTH calibration and held-out splits via cleared `eval_suite_v73`.

    Cleanly isolates:
      - Input embedding error (`(1,0,0)`), output head error (`(0,1,0)`), core error (`(0,0,1)`),
      - 2-way & 3-way interaction synergies (`in x out`, `in x core`, `out x core`, `in x out x core`),
      - Exact `D / K = delta_nll / kl_t_to_s` ratio and `< 5%` relative PPL milestone gate,
      - Calibration-to-heldout generalization gap (`heldout_kl / calib_kl`).
    """
    dev = _resolve_device(device)
    v_sz = _validate_int(vocab_size, "vocab_size", min_val=1)
    d_m = _validate_int(d_model, "d_model", min_val=1)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _effective_vocab_chunk(vocab_chunk_size, v_sz)

    # B10a: Reject pre-extracted h_teacher/h_student batches that would silently bypass (input, core) factors!
    for split_lbl, b_map in (("calib_batches", calib_batches), ("heldout_batches", heldout_batches)):
        if not b_map:
            raise ValueError(f"{split_lbl} must be non-empty")
        for dom_k, b_seq in b_map.items():
            if not b_seq:
                raise ValueError(f"{split_lbl}[{dom_k!r}] must be non-empty")
            for b_i, batch in enumerate(b_seq):
                if getattr(batch, "h_teacher", None) is not None or getattr(batch, "h_student", None) is not None:
                    raise ValueError(
                        f"{split_lbl}[{dom_k!r}][{b_i}] supplies pre-extracted h_teacher/h_student, which would "
                        "bypass (input, core) factorial recomputation; supply raw input_ids batches only."
                    )
                if getattr(batch, "input_ids", None) is None:
                    raise ValueError(f"{split_lbl}[{dom_k!r}][{b_i}] must provide input_ids")

    def _safe_ratio(num: float, den: float) -> float | None:
        if not (math.isfinite(num) and math.isfinite(den) and den > 1.0e-12):
            return None
        r_val = num / den
        return r_val if math.isfinite(r_val) else None

    def _make_backbone(in_c: int, core_c: int) -> Callable[..., torch.Tensor]:
        emb_fn = student_embed_fn if in_c else teacher_embed_fn
        core_fn = student_core_fn if core_c else teacher_core_fn

        def _fn(
            input_ids: torch.Tensor,
            doc_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h0 = emb_fn(input_ids.to(device=dev, dtype=torch.long))
            return core_fn(h0, doc_ids=doc_ids, attention_mask=attention_mask)

        return _fn

    t_backbone = _make_backbone(0, 0)
    t_head_use = teacher_head.as_eval_suite_head() if isinstance(teacher_head, MultiTierTiedVocabV73) else teacher_head
    s_head_use = student_head.as_eval_suite_head() if isinstance(student_head, MultiTierTiedVocabV73) else student_head

    def _eval_split(batches: Mapping[str, Sequence[eval73.EvalBatchV73]], split_name: str) -> dict[str, dict[str, Any]]:
        cells: dict[str, dict[str, Any]] = {}
        for in_c in (0, 1):
            for out_c in (0, 1):
                for core_c in (0, 1):
                    key = f"in{in_c}_out{out_c}_core{core_c}"
                    s_backbone = _make_backbone(in_c, core_c)
                    head_s = s_head_use if out_c else t_head_use
                    res = eval73.evaluate_multidomain_kl_ppl_v73(
                        batches,
                        teacher_head=t_head_use,
                        student_head=head_s,
                        teacher_hidden_fn=t_backbone,
                        student_hidden_fn=s_backbone,
                        vocab_size=v_sz,
                        d_model_teacher=d_m,
                        d_model_student=d_m,
                        shift_labels=True,
                        vocab_chunk_size=v_chk,
                        tok_chunk_size=t_chk,
                        path_label=f"{split_name}_{key}",
                        device=dev,
                    )
                    agg = res["aggregate"]
                    kl_v = float(agg["kl_t_to_s"])
                    dnll_v = float(agg["delta_nll"])
                    cells[key] = {
                        "in_compressed": bool(in_c),
                        "out_compressed": bool(out_c),
                        "core_compressed": bool(core_c),
                        "kl_t_to_s": kl_v,
                        "delta_nll": dnll_v,
                        "d_over_k_ratio": _safe_ratio(dnll_v, kl_v),
                        "rel_ppl_delta_pct": agg["rel_ppl_delta_pct"],
                        "passes_5pct_ppl_gate": bool(agg["passes_5pct_ppl_gate"]),
                        "top1_agreement": float(agg["top1_agreement"]),
                    }
        if cells["in0_out0_core0"]["kl_t_to_s"] > 1.0e-5:
            raise RuntimeError(
                f"Factorial baseline (0,0,0) on {split_name} has unexpected nonzero KL="
                f"{cells['in0_out0_core0']['kl_t_to_s']:.3e}"
            )
        return cells

    def _decompose_effects(cells: dict[str, dict[str, Any]], metric: str) -> dict[str, float]:
        f = lambda i, o, c: float(cells[f"in{i}_out{o}_core{c}"][metric])
        base = f(0, 0, 0)
        e_in = f(1, 0, 0) - base
        e_out = f(0, 1, 0) - base
        e_core = f(0, 0, 1) - base
        e_io = f(1, 1, 0) - f(1, 0, 0) - f(0, 1, 0) + base
        e_ic = f(1, 0, 1) - f(1, 0, 0) - f(0, 0, 1) + base
        e_oc = f(0, 1, 1) - f(0, 1, 0) - f(0, 0, 1) + base
        e_ioc = f(1, 1, 1) - (base + e_in + e_out + e_core + e_io + e_ic + e_oc)
        return {
            "baseline_000": base,
            "main_input": e_in,
            "main_output": e_out,
            "main_core": e_core,
            "inter_in_out": e_io,
            "inter_in_core": e_ic,
            "inter_out_core": e_oc,
            "inter_in_out_core": e_ioc,
            "full_111": f(1, 1, 1),
        }

    cal_cells = _eval_split(calib_batches, "calib")
    val_cells = _eval_split(heldout_batches, "heldout")

    gen_gaps: dict[str, float | None] = {}
    for key in cal_cells:
        gen_gaps[key] = _safe_ratio(val_cells[key]["kl_t_to_s"], cal_cells[key]["kl_t_to_s"])

    out_rep = {
        "calib_cells": cal_cells,
        "heldout_cells": val_cells,
        "calib_kl_decomposition": _decompose_effects(cal_cells, "kl_t_to_s"),
        "heldout_kl_decomposition": _decompose_effects(val_cells, "kl_t_to_s"),
        "heldout_delta_nll_decomposition": _decompose_effects(val_cells, "delta_nll"),
        "calib_to_heldout_kl_ratio": gen_gaps,
    }
    eval73.assert_strict_rfc8259_json(out_rep)
    return out_rep


# ============================================================================
# SECTION 6: Synthetic Smoke Harness, Comprehensive Self-Test & CLI
# ============================================================================


class _TinySub5Model(nn.Module):
    """Minimal synthetic hybrid-like LM (embedding + native conv + Delta/Attn stacks + MLP + tied head)
    for fast CPU `--smoke` & `--self-test` verification of all 3 compression families + 8-way factorial."""

    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 48,
        ffn_dim: int = 96,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        fkw: dict[str, Any] = {"dtype": dtype}
        if device is not None:
            fkw["device"] = device
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.ffn_dim = ffn_dim
        self.embed = nn.Embedding(vocab_size, d_model, **fkw)
        # Delta input stack: [qkv (3*d), z (d)] = 4*d x d
        self.delta_qkv = nn.Linear(d_model, 3 * d_model, bias=False, **fkw)
        self.delta_z = nn.Linear(d_model, d_model, bias=False, **fkw)
        self.delta_conv = NativeDepthwiseConv1dV73(3 * d_model, kernel_size=4, device=device, dtype=dtype)
        self.delta_out = nn.Linear(d_model, d_model, bias=False, **fkw)
        # Attention input stack: [Q (2*d), K (d//2), V (d//2)] = 3*d x d
        self.attn_q = nn.Linear(d_model, 2 * d_model, bias=False, **fkw)
        self.attn_k = nn.Linear(d_model, d_model // 2, bias=False, **fkw)
        self.attn_v = nn.Linear(d_model, d_model // 2, bias=False, **fkw)
        self.attn_out = nn.Linear(d_model // 2, d_model, bias=False, **fkw)
        # MLP
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False, **fkw)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False, **fkw)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False, **fkw)
        self.norm_w = nn.Parameter(torch.ones((d_model,), **fkw))
        # Optional factored replacements installed by Family C
        self.delta_stack_factored: SharedInputLowRankProjectionV73 | None = None
        self.attn_stack_factored: SharedInputLowRankProjectionV73 | None = None

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1.0e-6)).to(dtype=x.dtype) * self.norm_w

    def forward_core(
        self,
        h0: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del attention_mask
        x1 = self._rmsnorm(h0)
        if self.delta_stack_factored is not None:
            qkv, z = self.delta_stack_factored(x1)
        else:
            qkv = self.delta_qkv(x1)
            z = self.delta_z(x1)
        c_out = self.delta_conv(qkv, doc_ids=doc_ids)
        d = self.d_model
        h1 = h0 + self.delta_out(c_out[..., :d] * torch.sigmoid(z))

        x2 = self._rmsnorm(h1)
        if self.attn_stack_factored is not None:
            q_a, k_a, v_a = self.attn_stack_factored(x2)
        else:
            q_a = self.attn_q(x2)
            k_a = self.attn_k(x2)
            v_a = self.attn_v(x2)
        g_a = torch.sigmoid(q_a[..., : d // 2] + k_a)
        h2 = h1 + self.attn_out(g_a * v_a)

        x3 = self._rmsnorm(h2)
        h3 = h2 + self.down_proj(F.silu(self.gate_proj(x3)) * self.up_proj(x3))
        return self._rmsnorm(h3)


def run_synthetic_smoke_v73(*, seed: int = 42, device: torch.device | str | None = None) -> dict[str, Any]:
    """Run end-to-end synthetic `--smoke` pipeline exercising ALL 4 pillars:
    streamed vocab stats + Dirichlet shrinkage, 4-tier Zipfian vocab + Boosters II–VI,
    Family C shared-input Delta/Attn factorization + 3-family Bellman DP, and 8-way factorial."""
    t0 = time.perf_counter()
    _seed_everything(seed)
    dev = _resolve_device(device)
    v_sz, d_m, ffn_d = 512, 48, 96

    teacher = _TinySub5Model(v_sz, d_m, ffn_d, device=dev, dtype=torch.float32)
    with torch.no_grad():
        # Construct realistic Zipfian-like embedding spectrum (low effective rank + tail variation)
        g_w = torch.Generator(device=dev).manual_seed(seed + 1)
        u_lat = torch.randn((v_sz, 24), generator=g_w, device=dev, dtype=torch.float32)
        v_lat = torch.randn((24, d_m), generator=g_w, device=dev, dtype=torch.float32) * 0.15
        noise = torch.randn((v_sz, d_m), generator=g_w, device=dev, dtype=torch.float32) * 0.03
        teacher.embed.weight.copy_(u_lat @ v_lat + noise + 0.08)
        for nm, p in teacher.named_parameters():
            if nm not in ("embed.weight", "norm_w"):
                p.normal_(0.0, 1.0 / math.sqrt(float(d_m)) * 0.5)
        teacher.delta_conv.weight.normal_(0.0, 0.25)

    # Disjoint Zipfian-skewed calibration train / val / held-out streams
    ranks_1 = torch.arange(1, v_sz + 1, dtype=torch.float64)
    zipf_probs = (1.0 / ranks_1.pow(1.05))
    zipf_probs = (zipf_probs / zipf_probs.sum()).to(dtype=torch.float32)

    def _sample_ids(n_seq: int, seq_l: int, s_off: int) -> torch.Tensor:
        g_s = torch.Generator().manual_seed(seed + s_off)
        return torch.multinomial(zipf_probs, n_seq * seq_l, replacement=True, generator=g_s).reshape(n_seq, seq_l).to(dev)

    cal_tr_ids = _sample_ids(4, 48, 10)
    cal_va_ids = _sample_ids(2, 48, 20)
    eval_ids = _sample_ids(3, 48, 30)

    with torch.no_grad():
        h_tr = teacher.forward_core(teacher.embed(cal_tr_ids))
        h_va = teacher.forward_core(teacher.embed(cal_va_ids))

        # 1. Streamed Vocab Stats + Booster I Conjugate Dirichlet Shrinkage
        stats_col = StreamedVocabStatsV73(v_sz, d_m, device=dev)
        stats_col.update(h_tr, teacher.embed.weight, input_ids=cal_tr_ids, tok_chunk_size=32, vocab_chunk_size=128)
        st = stats_col.finalize()
        p_in_shrunk, alpha_in = apply_conjugate_dirichlet_shrinkage_v73(st["input_counts"], st["n_tokens_in"], tau=128.0)
        p_out_shrunk, alpha_out = apply_conjugate_dirichlet_shrinkage_v73(st["p_out_sum"], st["n_tokens_out"], tau=64.0)

        # 2. 4-Tier Nested Zipfian Vocab + Booster V (Gauge Centering)
        v_head = 64
        t_sizes = (64, 96, 128, 160)
        t_ranks = (28, 22, 16, 12)
        vocab_s, v_diag = compile_multitier_vocab_v73(
            teacher.embed.weight,
            st["h_out"],
            p_out_shrunk,
            v_head=v_head,
            tier_sizes=t_sizes,
            tier_ranks=t_ranks,
            p_in=p_in_shrunk,
            lambda_in=1.0,
            use_gauge_centering=True,
            use_tail_bias=True,
            use_tail_scale=True,
            semitied_residual_rank=2,
            deploy_dtype=torch.float32,
        )

        # Booster II: Exact per-row restoration score
        b_scores, kl_pre_boost = compute_exact_row_restoration_scores_v73(
            h_tr, h_tr, teacher.embed.weight, vocab_s, tok_chunk_size=32, vocab_chunk_size=128
        )

        # Booster VI -> Booster III -> Booster IV (exact zero-backprop calibration cascade with val rollback!)
        res_diag = fit_semitied_output_residual_v73(
            teacher.embed.weight, vocab_s, st["h_out"], p_out_shrunk,
            h_teacher_val=h_va, h_student_val=h_va, tok_chunk_size=32, vocab_chunk_size=128,
        )
        bias_diag = fit_closed_form_marginal_bias_v73(
            h_tr, h_tr, teacher.embed.weight, vocab_s,
            h_teacher_val=h_va, h_student_val=h_va, n_iters=2, tok_chunk_size=32, vocab_chunk_size=128,
        )
        mm_diag = fit_mm_bias_scale_v73(
            h_tr, h_tr, teacher.embed.weight, vocab_s,
            h_teacher_val=h_va, h_student_val=h_va, n_outer_iters=2, n_bisect=20, tok_chunk_size=32, vocab_chunk_size=128,
        )

        # 3. Family C Shared-Input Concatenated Delta & Attention Mixer Frontiers + 3-Family Bellman DP (`B9`)
        x1_tr = teacher._rmsnorm(teacher.embed(cal_tr_ids)).reshape(-1, d_m)
        sig_x1 = (x1_tr.to(torch.float64).transpose(0, 1) @ x1_tr.to(torch.float64)) / float(x1_tr.size(0))
        qkv_tr, z_tr = teacher.delta_qkv(teacher._rmsnorm(teacher.embed(cal_tr_ids))), teacher.delta_z(teacher._rmsnorm(teacher.embed(cal_tr_ids)))
        h1_tr = teacher.embed(cal_tr_ids) + teacher.delta_out(teacher.delta_conv(qkv_tr)[..., :d_m] * torch.sigmoid(z_tr))
        x2_tr = teacher._rmsnorm(h1_tr).reshape(-1, d_m)
        sig_x2 = (x2_tr.to(torch.float64).transpose(0, 1) @ x2_tr.to(torch.float64)) / float(x2_tr.size(0))
        q_a_tr = teacher.attn_q(teacher._rmsnorm(h1_tr))
        k_a_tr = teacher.attn_k(teacher._rmsnorm(h1_tr))
        v_a_tr = teacher.attn_v(teacher._rmsnorm(h1_tr))
        h2_tr = h1_tr + teacher.attn_out(torch.sigmoid(q_a_tr[..., : d_m // 2] + k_a_tr) * v_a_tr)
        x3_tr = teacher._rmsnorm(h2_tr).reshape(-1, d_m)
        ffn_act_e = ((F.silu(teacher.gate_proj(x3_tr)) * teacher.up_proj(x3_tr)).to(torch.float64) ** 2).mean(dim=0)
        ffn_scores = ffn_act_e * (teacher.down_proj.weight.detach().to(torch.float64) ** 2).sum(dim=0)
        ffn_order = torch.argsort(ffn_scores, descending=True, stable=True)

        c_delta = evaluate_mixer_rank_frontier_v73(
            "delta_stack", [teacher.delta_qkv.weight, teacher.delta_z.weight], sig_x1, [36, 32, 24]
        )
        c_attn = evaluate_mixer_rank_frontier_v73(
            "attn_stack", [teacher.attn_q.weight, teacher.attn_k.weight, teacher.attn_v.weight], sig_x2, [32, 28, 20]
        )
        c_vocab = vc73.ComponentSpecV73(
            name="vocab_4tier",
            options=(
                vc73.ComponentOptionV73("dense", v_sz * d_m, 0.0, metadata={"family": "vocab"}),
                vc73.ComponentOptionV73("4tier", vocab_s.count_parameters(), kl_pre_boost, metadata={"family": "vocab"}),
            ),
        )
        ffn_opts: list[vc73.ComponentOptionV73] = []
        for w_cand in (96, 80, 64):
            drop_e = float(ffn_scores[ffn_order[w_cand:]].sum().item()) if w_cand < ffn_d else 0.0
            ffn_opts.append(
                vc73.ComponentOptionV73(str(w_cand), 3 * d_m * w_cand, drop_e, metadata={"width": w_cand, "family": "ffn"})
            )
        c_ffn = vc73.ComponentSpecV73(name="ffn_0", options=tuple(ffn_opts))
        tot_dense_dp = sum(c.options[0].params for c in (c_vocab, c_delta, c_attn, c_ffn))
        dp_budget = int(0.8 * tot_dense_dp)
        dp_res, dp_cert_ok = solve_three_family_budget_dp_v73(
            [c_vocab, c_delta, c_attn, c_ffn], dp_budget, device=dev
        )

        # B9: Build the evaluated compressed student DIRECTLY from `dp_res.selected_options`,
        # unregistering replaced dense projections so registered params == DP ledger EXACTLY!
        sel_vocab = dp_res.selected_options["vocab_4tier"]
        sel_delta = dp_res.selected_options["delta_stack"]
        sel_attn = dp_res.selected_options["attn_stack"]
        sel_ffn = dp_res.selected_options["ffn_0"]
        sel_ffn_w = int(sel_ffn.metadata["width"])

        student_core_mod = _TinySub5Model(v_sz, d_m, ffn_d, device=dev, dtype=torch.float32)
        student_core_mod.load_state_dict(teacher.state_dict(), strict=True)
        # Remove duplicate embedding table from core (tied vocab module owns embedding parameters!)
        student_core_mod.embed = None  # type: ignore[assignment]

        d_stack_diag: dict[str, Any]
        if sel_delta.label != "dense":
            r_d_sel = int(sel_delta.metadata["rank"])
            d_stack_mod, d_stack_diag = factorize_shared_input_stack_v73(
                [teacher.delta_qkv.weight, teacher.delta_z.weight], sig_x1, rank=r_d_sel, deploy_dtype=torch.float32
            )
            student_core_mod.delta_stack_factored = d_stack_mod
            student_core_mod.delta_qkv = None  # type: ignore[assignment]
            student_core_mod.delta_z = None  # type: ignore[assignment]
        else:
            d_stack_diag = {"mode": "dense_kept_by_dp", "factored_params": sel_delta.params, "param_savings": 0}

        a_stack_diag: dict[str, Any]
        if sel_attn.label != "dense":
            r_a_sel = int(sel_attn.metadata["rank"])
            a_stack_mod, a_stack_diag = factorize_shared_input_stack_v73(
                [teacher.attn_q.weight, teacher.attn_k.weight, teacher.attn_v.weight], sig_x2, rank=r_a_sel, deploy_dtype=torch.float32
            )
            student_core_mod.attn_stack_factored = a_stack_mod
            student_core_mod.attn_q = None  # type: ignore[assignment]
            student_core_mod.attn_k = None  # type: ignore[assignment]
            student_core_mod.attn_v = None  # type: ignore[assignment]
        else:
            a_stack_diag = {"mode": "dense_kept_by_dp", "factored_params": sel_attn.params, "param_savings": 0}

        if sel_ffn_w < ffn_d:
            keep_ffn = ffn_order[:sel_ffn_w].sort().values
            g_pr = nn.Linear(d_m, sel_ffn_w, bias=False, device=dev, dtype=torch.float32)
            u_pr = nn.Linear(d_m, sel_ffn_w, bias=False, device=dev, dtype=torch.float32)
            d_pr = nn.Linear(sel_ffn_w, d_m, bias=False, device=dev, dtype=torch.float32)
            g_pr.weight.copy_(teacher.gate_proj.weight.index_select(0, keep_ffn))
            u_pr.weight.copy_(teacher.up_proj.weight.index_select(0, keep_ffn))
            d_pr.weight.copy_(teacher.down_proj.weight.index_select(1, keep_ffn))
            student_core_mod.gate_proj = g_pr
            student_core_mod.up_proj = u_pr
            student_core_mod.down_proj = d_pr
            student_core_mod.ffn_dim = sel_ffn_w

        student_emb_fn = vocab_s.embed if sel_vocab.label == "4tier" else teacher.embed
        student_head_obj: Any = vocab_s if sel_vocab.label == "4tier" else teacher.embed.weight
        deployed_vocab_params = vocab_s.count_parameters() if sel_vocab.label == "4tier" else (v_sz * d_m)
        fixed_core_params = (
            sum(int(p.numel()) for p in teacher.delta_conv.parameters())
            + sum(int(p.numel()) for p in teacher.delta_out.parameters())
            + sum(int(p.numel()) for p in teacher.attn_out.parameters())
            + int(teacher.norm_w.numel())
        )
        registered_core_params = sum(int(p.numel()) for p in student_core_mod.parameters())
        deployed_student_params = registered_core_params + deployed_vocab_params
        expected_ledger_params = int(dp_res.total_params) + fixed_core_params
        if deployed_student_params != expected_ledger_params:
            raise RuntimeError(
                f"B9 deployed parameter mismatch: registered={deployed_student_params} != ledger={expected_ledger_params}"
            )

        # 4. 8-way (input, output, core) in {0,1}^3 Factorial Diagnostic on exact DP-selected student!
        cal_batches = {"calib_zipf": [eval73.EvalBatchV73(input_ids=cal_tr_ids, target_ids=cal_tr_ids)]}
        val_batches = {"heldout_zipf": [eval73.EvalBatchV73(input_ids=eval_ids, target_ids=eval_ids)]}
        fact8 = run_8way_factorial_diagnostic_v73(
            teacher_embed_fn=teacher.embed,
            student_embed_fn=student_emb_fn,
            teacher_core_fn=teacher.forward_core,
            student_core_fn=student_core_mod.forward_core,
            teacher_head=teacher.embed.weight,
            student_head=student_head_obj,
            vocab_size=v_sz,
            d_model=d_m,
            calib_batches=cal_batches,
            heldout_batches=val_batches,
            vocab_chunk_size=128,
            tok_chunk_size=32,
            device=dev,
        )

    provenance = eval73.build_provenance_metadata(
        device=dev,
        datasets=[
            eval73.DatasetProvenanceV73(
                name="synthetic_zipf_smoke",
                split="heldout",
                domain="prose",
                token_count=int(eval_ids.size(0) * (eval_ids.size(1) - 1)),
                n_docs=int(eval_ids.size(0)),
            )
        ],
        teacher_config={"vocab_size": v_sz, "d_model": d_m, "ffn_dim": ffn_d},
        student_config={
            "v_head": v_head,
            "tier_sizes": list(t_sizes),
            "tier_ranks": list(t_ranks),
            "dp_selected_options": {k: opt.label for k, opt in dp_res.selected_options.items()},
        },
        seeds={"smoke_seed": int(seed)},
        student_path_label="sub5pct_zero_backprop",
        repo_root=_REPO_ROOT,
        extra_dependency_files=[_THIS_FILE, _V70_DIR / "vocab_compression_v73.py", _V70_DIR / "eval_suite_v73.py"],
        notes={"mode": "smoke", "committed_training_updates": 0},
    )

    rep: dict[str, Any] = {
        "schema_version": "chord_v73_sub5pct_compression_v1",
        "provenance": provenance,
        "monograph_reference_ledgers": {k: v.to_ledger_dict() for k, v in get_monograph_reference_candidates_v73().items()},
        "streamed_stats": {
            "n_tokens_in": st["n_tokens_in"],
            "n_tokens_out": st["n_tokens_out"],
            "zero_input_token_fraction": round(st["zero_input_token_fraction"], 4),
            "alpha_in": round(alpha_in, 4),
            "alpha_out": round(alpha_out, 4),
        },
        "vocab_4tier": {
            "compile_diag": v_diag,
            "memory_footprint": vocab_s.memory_footprint_bytes(),
            "top_restoration_score": float(b_scores.amax().item()),
            "kl_pre_boosters": kl_pre_boost,
            "booster_vi_semitied": res_diag,
            "booster_iii_marginal_bias": bias_diag,
            "booster_iv_mm_bias_scale": mm_diag,
        },
        "family_c_mixers": {
            "delta_stack": d_stack_diag,
            "attn_stack": a_stack_diag,
        },
        "three_family_bellman_dp": {
            "budget_params": dp_budget,
            "selected_total_params": int(dp_res.total_params),
            "selected_total_distortion": float(dp_res.total_kl_distortion),
            "selected_options": {k: opt.label for k, opt in dp_res.selected_options.items()},
            "deployed_student_params": deployed_student_params,
            "expected_ledger_params": expected_ledger_params,
            "ledger_matches_registered_params": True,
            "cert_valid": bool(dp_cert_ok),
        },
        "factorial_8way": fact8,
        "committed_training_updates": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    eval73.assert_strict_rfc8259_json(rep)
    return rep


def _run_self_test() -> dict[str, Any]:
    """Exhaustive CPU verification suite (`-B -Werror`) testing ALL Astra monograph theorems,
    exact integer ledgers, Boosters I–VI, Family C factorization, 8-way factorial, Round 2
    `B1`–`B12` + `N1`–`N15` regressions, and upgraded `#666` dispatch purity."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    cpu = torch.device("cpu")
    _seed_everything(2026073)
    report: dict[str, Any] = {}

    # 1. Exact Monograph 0.8B (A, B, C) & 4B (4A, 4B) Integer Parameter Ledgers + Native Conv Recovery
    cands = get_monograph_reference_candidates_v73()
    assert cands["0p8b_candidate_a"].vocab_params() == 116_982_784
    assert cands["0p8b_candidate_a"].student_params() == 601_726_784
    assert cands["0p8b_candidate_b"].student_params() == 601_857_856
    assert cands["0p8b_candidate_c"].vocab_params() == 117_849_088
    assert cands["0p8b_candidate_c"].student_params() == 601_544_512
    assert cands["4b_candidate_4a"].vocab_params() == 294_267_904
    assert cands["4b_candidate_4a"].student_params() == 3_363_952_640
    assert cands["4b_candidate_4b"].student_params() == 3_363_952_640
    assert cands["4b_candidate_4b"].delta_mixer_removed_params() == 70_778_880
    assert cands["4b_candidate_4b"].attn_mixer_removed_params() == 19_660_800
    assert NativeDepthwiseConv1dV73.seg_conj_conv_recovery_params(18, 6144) == 1_437_696
    assert NativeDepthwiseConv1dV73.seg_conj_conv_recovery_params(24, 8192) == 2_555_904
    assert all(c.student_params() <= c.target_max_params for c in cands.values())
    report["1_exact_monograph_ledgers"] = {k: v.student_params() for k, v in cands.items()}

    # 2. B1: NativeDepthwiseConv1dV73 contiguous-segment isolation on reused doc_ids ([-1, 3, -1] & [0, 1, 0])
    #    + NaN isolation across ALL 4 dtypes + `load_from_silu_conv1d` ATG transplant hook!
    conv_chk = NativeDepthwiseConv1dV73(16, kernel_size=4, device=cpu, dtype=torch.float64)
    with torch.no_grad():
        conv_chk.weight.normal_(0.0, 0.3)
        x_d0 = torch.randn((1, 10, 16), dtype=torch.float64)
        x_d1 = torch.randn((1, 8, 16), dtype=torch.float64)
        y_d0 = conv_chk(x_d0)
        y_d1 = conv_chk(x_d1)
        docs_c = torch.tensor([[0] * 10 + [1] * 8], dtype=torch.long)
        y_pack = conv_chk(torch.cat((x_d0, x_d1), dim=1), doc_ids=docs_c)
        docs_neg = torch.tensor([[-1] * 10 + [7] * 8], dtype=torch.long)
        y_pack_neg = conv_chk(torch.cat((x_d0, x_d1), dim=1), doc_ids=docs_neg)
        conv_err = max(
            float((y_d0 - y_pack[:, :10, :]).abs().amax().item()),
            float((y_d1 - y_pack[:, 10:, :]).abs().amax().item()),
            float((y_d0 - y_pack_neg[:, :10, :]).abs().amax().item()),
            float((y_d1 - y_pack_neg[:, 10:, :]).abs().amax().item()),
        )
        # Reused doc_ids [-1, 3, -1] and [0, 1, 0] with NaN in first segment across ALL 4 dtypes!
        for dt_c in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
            c_dt = NativeDepthwiseConv1dV73(8, kernel_size=4, bias=True, device=cpu, dtype=dt_c)
            w_src = torch.randn((8, 1, 4), dtype=torch.float64) * 0.25
            b_src = torch.randn((8,), dtype=torch.float64) * 0.1
            c_dt.load_from_silu_conv1d(w_src, bias=b_src, activate_third_branch=False)
            x_a = torch.randn((1, 1, 8), dtype=dt_c)
            x_b = torch.randn((1, 1, 8), dtype=dt_c)
            x_c = torch.randn((1, 1, 8), dtype=dt_c)
            y_c_solo = c_dt(x_c)
            for reused_ids in ([[-1, 3, -1]], [[0, 1, 0]]):
                d_re = torch.tensor(reused_ids, dtype=torch.long)
                x_re = torch.cat((x_a, x_b, x_c), dim=1)
                y_re = c_dt(x_re, doc_ids=d_re)
                solo_diff = float((y_re[:, 2:3, :].float() - y_c_solo.float()).abs().amax().item())
                assert solo_diff <= (1.0e-6 if dt_c == torch.float32 else 0.0), f"Reused doc diff {solo_diff} for {dt_c}"
                x_re_nan = x_re.clone()
                x_re_nan[:, 0, :] = float("nan")
                y_re_nan = c_dt(x_re_nan, doc_ids=d_re)
                assert bool(torch.isfinite(y_re_nan[:, 2:3, :]).all().item())
                assert float((y_re_nan[:, 2:3, :].float() - y_re[:, 2:3, :].float()).abs().amax().item()) == 0.0
    assert conv_err < 1.0e-14, f"NativeDepthwiseConv1dV73 doc isolation error: {conv_err}"
    report["2_native_conv_b1_doc_iso_err"] = conv_err

    # 3. Booster I + B2: StreamedVocabStatsV73 bit-exact parity vs dense FP64, FP16 256*256 non-overflow,
    #    bias_teacher=1e16 offset preservation, masked-row 0*NaN isolation, and active nonfinite rejection!
    v_t, d_t = 96, 16
    ht_64 = torch.randn((3, 12, d_t), dtype=torch.float64)
    wt_64 = torch.randn((v_t, d_t), dtype=torch.float64) * 0.25
    ids_64 = torch.randint(0, v_t, (3, 12), dtype=torch.long)
    mask_64 = torch.ones((3, 12), dtype=torch.long)
    mask_64[1, 8:] = 0
    ht_64_nan = ht_64.clone()
    ht_64_nan[1, 9, :] = float("nan")  # NaN inside masked-out row must NEVER leak!
    col = StreamedVocabStatsV73(v_t, d_t, device=cpu)
    col.update(ht_64_nan, wt_64, input_ids=ids_64, valid_mask=mask_64, tok_chunk_size=7, vocab_chunk_size=19)
    st64 = col.finalize()
    valid_flat = mask_64.reshape(-1).bool()
    h_act = ht_64.reshape(-1, d_t)[valid_flat]
    p_den = torch.softmax(h_act @ wt_64.transpose(0, 1), dim=-1)
    h_gram_ref = (h_act.transpose(0, 1) @ h_act) / float(h_act.size(0))
    p_mean_ref = p_den.mean(dim=0)
    var_ref = ((p_den - p_mean_ref.unsqueeze(0)) ** 2).sum(dim=0) / float(h_act.size(0) * (h_act.size(0) - 1))
    st_h_err = float((st64["h_out"] - h_gram_ref).abs().amax().item())
    st_p_err = float((st64["p_out"] - p_mean_ref).abs().amax().item())
    st_v_err = float((st64["var_p_out_mean"] - var_ref).abs().amax().item())
    assert st_h_err < 1.0e-13 and st_p_err < 1.0e-14 and st_v_err < 1.0e-15

    # B2(a): FP16 256 * 256 overflow immunity!
    col_fp16 = StreamedVocabStatsV73(2, 1, device=cpu)
    col_fp16.update(
        torch.tensor([[[256.0]]], dtype=torch.float16),
        torch.tensor([[256.0], [256.0]], dtype=torch.float16),
    )
    st_fp16 = col_fp16.finalize()
    assert bool(torch.isfinite(st_fp16["p_out"]).all().item())
    assert float((st_fp16["p_out"] - torch.tensor([0.5, 0.5], dtype=torch.float64)).abs().amax().item()) < 1.0e-14

    # B2(b): Huge common bias_teacher = 1e16 preserves exact logit diffs!
    col_b16 = StreamedVocabStatsV73(2, 1, device=cpu)
    col_b16.update(
        torch.tensor([[[1.0]]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        bias_teacher=torch.tensor([1.0e16, 1.0e16], dtype=torch.float64),
    )
    st_b16 = col_b16.finalize()
    p_b16_ref = torch.softmax(torch.tensor([0.0, 1.0], dtype=torch.float64), dim=0)
    assert float((st_b16["p_out"] - p_b16_ref).abs().amax().item()) < 1.0e-14

    # B2(c): Active non-finite row rejected on finalize()!
    col_nf = StreamedVocabStatsV73(2, 1, device=cpu)
    col_nf.update(torch.tensor([[[float("nan")]]], dtype=torch.float64), torch.ones((2, 1), dtype=torch.float64))
    nf_raised = False
    try:
        _ = col_nf.finalize()
    except ValueError:
        nf_raised = True
    assert nf_raised, "Expected ValueError on non-finite active logits in StreamedVocabStatsV73"

    p_dir, alpha_d = apply_conjugate_dirichlet_shrinkage_v73(st64["input_counts"], st64["n_tokens_in"], tau=10.0)
    assert abs(alpha_d - 10.0 / (float(st64["n_tokens_in"]) + 10.0)) < 1.0e-15 and abs(float(p_dir.sum().item()) - 1.0) < 1.0e-14
    pi_md = build_multidomain_prior_v73(v_t, [(0.6, p_dir), (0.4, p_mean_ref)], background_eps=0.01, device=cpu)
    p_va, _ = apply_variance_adaptive_shrinkage_v73(st64["p_out"], st64["var_p_out_mean"], pi_md, 1.0e-4)
    assert abs(float(p_va.sum().item()) - 1.0) < 1.0e-14
    report["3_booster_i_and_b2_max_err"] = max(st_h_err, st_p_err, st_v_err)

    # 4. Booster V (Gauge Centering) + 4-Tier Vocab Parity + B8 Exact Integer DP Waterfilling!
    vocab64, v_diag64 = compile_multitier_vocab_v73(
        wt_64 + 0.5,
        st64["h_out"],
        st64["p_out"],
        v_head=16,
        tier_sizes=(16, 20, 20, 24),
        tier_ranks=(14, 12, 10, 8),
        use_gauge_centering=True,
        use_tail_bias=True,
        use_tail_scale=True,
        semitied_residual_rank=2,
        deploy_dtype=torch.float64,
    )
    assert v_diag64["gauge_centering"]["pythagorean_identity_err"] < 1.0e-11
    assert v_diag64["gauge_centering"]["pythagorean_drop"] > 0.0
    vocab_full64, _ = compile_multitier_vocab_v73(
        wt_64 + 0.5, st64["h_out"], st64["p_out"],
        v_head=v_t, tier_sizes=(), tier_ranks=(), use_gauge_centering=True,
        use_tail_bias=False, use_tail_scale=False, deploy_dtype=torch.float64,
    )
    with torch.no_grad():
        p_orig_sm = torch.softmax(h_act @ (wt_64 + 0.5).transpose(0, 1), dim=-1)
        p_cent_sm = torch.softmax(vocab_full64.forward_logits(h_act), dim=-1)
        gauge_sm_err = float((p_orig_sm - p_cent_sm).abs().amax().item())
        emb_restored_err = float((vocab_full64.embed(torch.arange(v_t)) - (wt_64 + 0.5)).abs().amax().item())
        vocab64.tail_bias.uniform_(-0.3, 0.3)
        vocab64.tail_scale.uniform_(0.85, 1.15)
        vocab64.u_res.normal_(0.0, 0.1)
        vocab64.b_res.normal_(0.0, 0.1)
        z_fwd = vocab64.forward_logits(h_act, vocab_chunk_size=13)
        z_lfi = vocab64.logits_for_ids(h_act, torch.arange(v_t))
        chunk_lfi_err = float((z_fwd - z_lfi).abs().amax().item())
    assert gauge_sm_err < 1.0e-14 and emb_restored_err < 1.0e-14 and chunk_lfi_err < 1.0e-13

    # B8: Exact integer DP beats greedy on unequal indivisible rank costs (Astra's exact counterexample!)
    # AND relative tolerance keeps tiny 1e-17 energies optimal!
    wf_b8, wf_b8_diag = solve_zipfian_waterfilling_ranks_v73([16.0, 19.0], [1.0, 1.0], [2, 3], 5, rank_quantum=1)
    assert wf_b8 == (1, 1) and abs(wf_b8_diag["retained_weighted_energy"] - 35.0) < 1.0e-12
    assert wf_b8_diag["solver_mode"] == "exact_pareto_dp"
    wf_b8_tiny, _ = solve_zipfian_waterfilling_ranks_v73([16.0, 19.0], [1.0e-17, 1.0e-17], [2, 3], 5, rank_quantum=1)
    assert wf_b8_tiny == (1, 1), f"B8 tiny-scale optimality failed: {wf_b8_tiny}"
    wf_ranks, _ = solve_zipfian_waterfilling_ranks_v73(
        [1.0, 0.5, 0.25, 0.1], [1.0 / ((j + 1) ** 1.3) for j in range(16)], [16, 20, 20, 24], 880, rank_quantum=2
    )
    assert all(wf_ranks[i] >= wf_ranks[i + 1] for i in range(len(wf_ranks) - 1))
    assert sum(n * r for n, r in zip((16, 20, 20, 24), wf_ranks)) <= 880
    report["4_booster_v_4tier_and_b8_dp"] = {
        "gauge_softmax_err": gauge_sm_err,
        "embed_restore_err": emb_restored_err,
        "chunk_vs_logits_for_ids_err": chunk_lfi_err,
        "b8_indivisible_optimal_ranks": list(wf_b8),
        "waterfilling_ranks": list(wf_ranks),
    }

    # 5. Booster II + B3: Exact log-domain restoration at normal AND extreme `b = +1000` / `b = -1000`!
    with torch.no_grad():
        vocab64.tail_bias.zero_()
        vocab64.tail_scale.fill_(1.0)
        vocab64.u_res.zero_()
        b_vec, kl_base = compute_exact_row_restoration_scores_v73(
            h_act, h_act, wt_64 + 0.5, vocab64, tok_chunk_size=11, vocab_chunk_size=17
        )
        zt_full = h_act @ (wt_64 + 0.5).transpose(0, 1)
        zs_full = vocab64.forward_logits(h_act)
        pt_full = torch.softmax(zt_full, dim=-1)
        log_pt_full = torch.log_softmax(zt_full, dim=-1)
        kl_base_ref = float((pt_full * (log_pt_full - torch.log_softmax(zs_full, dim=-1))).sum(dim=-1).mean().item())
        mu_sh = (h_act @ vocab64.input_mean).unsqueeze(-1)
        max_bv_err = 0.0
        for check_v in (0, 17, 45, 95):
            zs_mod = zs_full.clone()
            zs_mod[:, check_v] = (zt_full - mu_sh)[:, check_v]
            kl_mod = float((pt_full * (log_pt_full - torch.log_softmax(zs_mod, dim=-1))).sum(dim=-1).mean().item())
            exact_gain = kl_base_ref - kl_mod
            max_bv_err = max(max_bv_err, abs(float(b_vec[check_v].item()) - exact_gain))
        assert max_bv_err < 1.0e-12, f"Booster II B_v mismatch: {max_bv_err}"

        # B3 extreme saturation: b = +1000 AND b = -1000 -> BOTH exact 500 - ln(2) = 499.30685281944005!
        exact_b1000 = 500.0 - math.log(2.0)
        for b_ext in (1000.0, -1000.0):
            v_ext = MultiTierTiedVocabV73(2, 1, 1, (1,), (0,), use_tail_bias=True, dtype=torch.float64)
            v_ext.e_head.zero_()
            v_ext.tail_bias.fill_(b_ext)
            b_ext_sc, _ = compute_exact_row_restoration_scores_v73(
                torch.ones((1, 1), dtype=torch.float64),
                torch.ones((1, 1), dtype=torch.float64),
                torch.zeros((2, 1), dtype=torch.float64),
                v_ext,
                vocab_chunk_size=1,
            )
            assert abs(float(b_ext_sc[1].item()) - exact_b1000) < 1.0e-11, (
                f"B3 saturation mismatch at b={b_ext}: got {float(b_ext_sc[1].item())} vs {exact_b1000}"
            )
        # Stage II V7 restoration-score head selection
        v7_voc, v7_diag = select_head_by_restoration_score_v73(
            wt_64 + 0.5, h_act, st64["h_out"], st64["p_out"],
            v_head=16, tier_sizes=(16, 20, 20, 24), tier_ranks=(14, 12, 10, 8),
            p_in=p_dir, lambda_in=0.5, tok_chunk_size=11, vocab_chunk_size=17, deploy_dtype=torch.float64,
        )
        assert v7_voc.count_parameters() == vocab64.count_parameters() - vocab64.u_res.numel() - vocab64.b_res.numel() - vocab64.tail_scale.numel()
        assert v7_diag["kl_restoration_ranked"] is not None and math.isfinite(v7_diag["kl_restoration_ranked"])
    report["5_booster_ii_and_b3_extreme_err"] = max_bv_err

    # 6. Booster III + B4 + B5: Exact theorem, FP16 quantized honesty, `b=+1000` saturation, & NaN rollback!
    with torch.no_grad():
        vocab64.tail_bias.uniform_(-0.8, 0.8)
        z_head_before = vocab64.forward_logits(h_act)[:, vocab64.perm[: vocab64.v_head]].clone()
        b3_diag = fit_closed_form_marginal_bias_v73(
            h_act, h_act, wt_64 + 0.5, vocab64, n_iters=2, tok_chunk_size=11, vocab_chunk_size=17
        )
        z_head_after = vocab64.forward_logits(h_act)[:, vocab64.perm[: vocab64.v_head]]
        head_unchanged_err = float((z_head_after - z_head_before).abs().amax().item())
        for stp in b3_diag["step_history"]:
            assert stp["actual_drop"] + 1.0e-12 >= stp["certified_min_drop_realized"]
            assert stp["certified_min_drop_dkl_agg"] > 0.0
        assert head_unchanged_err == 0.0

        # B5(a): Deployed BF16 & FP16 logit-rounding counterexample (`[4, 4]` vs `[4, 4.015]`):
        # parameter delta != 0 in BF16/FP16, but `4.0 + bias` rounds back to `4.0` -> actual_drop == 0.0
        # AND certified_min_drop_realized MUST equal 0.0 (<= actual_drop)!
        for dt_q in (torch.bfloat16, torch.float16):
            v_q_b3 = MultiTierTiedVocabV73(2, 1, 1, (1,), (1,), use_tail_bias=True, dtype=dt_q)
            v_q_b3.e_head.fill_(4.0)
            v_q_b3.basis.fill_(1.0)
            v_q_b3.tier_codes[0].fill_(4.0)
            v_q_b3.tail_bias.zero_()
            h_q = torch.ones((1, 1), dtype=dt_q)
            wt_q = torch.tensor([[4.0], [4.015]], dtype=torch.float64)
            z_old_q = v_q_b3.forward_logits(h_q).to(torch.float64)
            b3_q = fit_closed_form_marginal_bias_v73(h_q, h_q, wt_q, v_q_b3, n_iters=1)
            z_new_q = v_q_b3.forward_logits(h_q).to(torch.float64)
            s0_q = b3_q["step_history"][0]
            assert s0_q["certified_min_drop_realized"] <= s0_q["actual_drop"] + 1.0e-12, (
                f"B5 {dt_q} invalid realized cert: {s0_q}"
            )
            assert s0_q["certified_min_drop_dkl_agg"] <= s0_q["actual_drop"] + 1.0e-12
            if float((z_new_q - z_old_q).abs().amax().item()) == 0.0:
                assert s0_q["certified_min_drop_realized"] == 0.0 and s0_q["actual_drop"] == 0.0

        # B5(b): Extreme b=+1000 saturation exact drop == 500 - ln(2) = 499.30685... (NOT 13.12!)
        v_sat = MultiTierTiedVocabV73(2, 1, 1, (1,), (0,), use_tail_bias=True, dtype=torch.float64)
        v_sat.e_head.zero_()
        v_sat.tail_bias.fill_(1000.0)
        b3_sat = fit_closed_form_marginal_bias_v73(
            torch.ones((1, 1), dtype=torch.float64),
            torch.ones((1, 1), dtype=torch.float64),
            torch.zeros((2, 1), dtype=torch.float64),
            v_sat,
            n_iters=1,
        )
        assert abs(b3_sat["step_history"][0]["proposed_theoretical_dkl_agg"] - (500.0 - math.log(2.0))) < 1.0e-10
        assert abs(b3_sat["step_history"][0]["actual_drop"] - (500.0 - math.log(2.0))) < 1.0e-10

        # B4: NaN KL NEVER masked to 0.0 by evaluate_streamed_vocab_kl_v73, and validation rollback restores exact bias!
        v_nan = MultiTierTiedVocabV73(4, 2, 2, (2,), (1,), use_tail_bias=True, dtype=torch.float64)
        v_nan.tail_bias.fill_(float("nan"))
        nan_kl_out = evaluate_streamed_vocab_kl_v73(
            torch.ones((2, 2), dtype=torch.float64),
            torch.ones((2, 2), dtype=torch.float64),
            torch.zeros((4, 2), dtype=torch.float64),
            v_nan,
        )["kl"]
        assert math.isnan(nan_kl_out), f"B4 failure: NaN KL masked as {nan_kl_out!r}"

        b_saved = vocab64.tail_bias.detach().clone()
        b3_rb = fit_closed_form_marginal_bias_v73(
            -5.0 * h_act, h_act, wt_64 + 0.5, vocab64,
            h_teacher_val=h_act, h_student_val=h_act, n_iters=1, tok_chunk_size=11, vocab_chunk_size=17,
        )
        assert b3_rb["rolled_back"] is True and bool(torch.equal(vocab64.tail_bias, b_saved))
    report["6_booster_iii_b4_b5_verified"] = {
        "step0_actual_drop": b3_diag["step_history"][0]["actual_drop"],
        "step0_realized_lb": b3_diag["step_history"][0]["certified_min_drop_realized"],
        "b1000_exact_drop": round(b3_sat["step_history"][0]["actual_drop"], 6),
        "head_unchanged_err": head_unchanged_err,
    }

    # 7. Booster IV + B6: Radial scale improvement + tight bias_clip & zero-mass tail (-1000*w) majorizer monotonicity!
    with torch.no_grad():
        vocab64.tail_bias.zero_()
        vocab64.tail_scale.fill_(0.80)
        kl_pre_mm = evaluate_streamed_vocab_kl_v73(h_act, h_act, wt_64 + 0.5, vocab64, tok_chunk_size=11, vocab_chunk_size=17)["kl"]
        b4_diag = fit_mm_bias_scale_v73(
            h_act, h_act, wt_64 + 0.5, vocab64, n_outer_iters=2, n_bisect=24, scale_bounds=(0.7, 1.4),
            tok_chunk_size=11, vocab_chunk_size=17,
        )
        assert b4_diag["kl_train_after"] < kl_pre_mm
        for stp in b4_diag["outer_history"]:
            assert stp["kl_after"] <= stp["kl_before"] + 1.0e-12
            assert stp["majorizer_delta"] <= 1.0e-12

        # B6 adversarial: zero-mass tail token (teacher logit = -1000) + tight bias_clip -> majorizer <= 0 & KL drops!
        v_zm = MultiTierTiedVocabV73(3, 2, 1, (2,), (2,), use_tail_bias=True, use_tail_scale=True, dtype=torch.float64)
        v_zm.e_head.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.float64))
        v_zm.basis.copy_(torch.eye(2, dtype=torch.float64))
        v_zm.tier_codes[0].copy_(torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=torch.float64))
        h_zm = torch.tensor([[1.0, 0.5], [0.8, -0.3], [1.2, 0.7]], dtype=torch.float64)
        w_zm_t = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1000.0, -1000.0]], dtype=torch.float64)  # token 2 has P=0!
        b4_zm = fit_mm_bias_scale_v73(
            h_zm, h_zm, w_zm_t, v_zm, n_outer_iters=2, n_bisect=24, scale_bounds=(0.5, 1.5), bias_clip=4.0
        )
        assert b4_zm["kl_train_after"] < b4_zm["kl_train_before"]
        assert float(v_zm.tail_bias[1].item()) < 0.0  # Zero-mass tail row actively suppressed!
        assert all(stp["majorizer_delta"] <= 1.0e-12 for stp in b4_zm["outer_history"])

        # B6 BF16 & FP16 deployed-logit counterexample (`h=[3.5, 8.0], w=[0, 1], init_bias=0.035`):
        # independently recomputed dense deployed-logit majorizer U_dense MUST be <= 1e-12!
        for dt_q in (torch.bfloat16, torch.float16):
            v_b6 = MultiTierTiedVocabV73(2, 1, 1, (1,), (1,), use_tail_bias=True, use_tail_scale=True, dtype=dt_q)
            v_b6.e_head.zero_()
            v_b6.basis.fill_(1.0)
            v_b6.tier_codes[0].fill_(1.0)
            v_b6.tail_scale.fill_(1.0)
            v_b6.tail_bias.fill_(0.035)
            h_b6 = torch.tensor([[3.5], [8.0]], dtype=dt_q)
            w_b6 = torch.tensor([[0.0], [1.0]], dtype=dt_q)
            z_old_b6 = v_b6.forward_logits(h_b6).to(torch.float64)
            zt_b6 = (h_b6.to(torch.float64) @ w_b6.to(torch.float64).transpose(0, 1))
            pt_b6 = torch.softmax(zt_b6, dim=-1)
            q_old_b6 = torch.softmax(z_old_b6, dim=-1)
            b4_q = fit_mm_bias_scale_v73(h_b6, h_b6, w_b6, v_b6, n_outer_iters=1, n_bisect=24)
            z_new_b6 = v_b6.forward_logits(h_b6).to(torch.float64)
            dz_b6 = z_new_b6 - z_old_b6
            u_dense_b6 = float(
                (
                    torch.log((q_old_b6 * torch.exp(dz_b6)).sum(dim=-1).mean())
                    - (pt_b6 * dz_b6).sum(dim=-1).mean()
                ).item()
            )
            assert u_dense_b6 <= 1.0e-12, f"B6 {dt_q} accepted positive deployed majorizer U={u_dense_b6}"
            if b4_q["outer_history"] and b4_q["outer_history"][0]["step_accepted"] > 0.5:
                assert abs(b4_q["outer_history"][0]["majorizer_delta"] - u_dense_b6) < 1.0e-12
    report["7_booster_iv_and_b6"] = {
        "kl_before": kl_pre_mm,
        "kl_after": b4_diag["kl_train_after"],
        "zero_mass_tail_suppressed_kl_drop": b4_zm["kl_train_before"] - b4_zm["kl_train_after"],
    }

    # 8. Booster VI + B7 + N12: Semi-tied drop, zero-metric stability (0 inf/NaN!), & rollback drop=0.0!
    with torch.no_grad():
        vocab64.tail_bias.zero_()
        vocab64.tail_scale.fill_(1.0)
        vocab64.u_res.zero_()
        vocab64.b_res.zero_()
        emb_pre_vi = vocab64.embed(torch.arange(v_t)).clone()
        b6_diag = fit_semitied_output_residual_v73(
            wt_64 + 0.5, vocab64, st64["h_out"], st64["p_out"], tok_chunk_size=11, vocab_chunk_size=17
        )
        emb_post_vi = vocab64.embed(torch.arange(v_t))
        assert float((emb_post_vi - emb_pre_vi).abs().amax().item()) == 0.0
        assert b6_diag["surrogate_loss_drop"] > 0.0
        # B7 zero metric stability in Booster V & VI (ridge=0 -> exact finite 0 factors, ZERO inf/NaN!)
        voc_zero_h, _ = compile_multitier_vocab_v73(
            wt_64, torch.zeros((d_t, d_t), dtype=torch.float64), st64["p_out"],
            v_head=8, tier_sizes=(v_t - 8,), tier_ranks=(4,), semitied_residual_rank=2,
            ridge=0.0, deploy_dtype=torch.float16,
        )
        assert all(bool(torch.isfinite(p).all().item()) for p in voc_zero_h.parameters())
        b6_zero = fit_semitied_output_residual_v73(
            wt_64, voc_zero_h, torch.zeros((d_t, d_t), dtype=torch.float64), st64["p_out"], ridge=0.0
        )
        assert all(bool(torch.isfinite(p).all().item()) for p in voc_zero_h.parameters())
        assert b6_zero["surrogate_loss_drop"] == 0.0
        # N12 rollback reports surrogate_loss_drop == 0.0
        vocab64.u_res.zero_()
        vocab64.b_res.zero_()
        b6_rb = fit_semitied_output_residual_v73(
            wt_64 + 0.5, vocab64, st64["h_out"], st64["p_out"],
            h_teacher_val=-5.0 * h_act, h_student_val=h_act, tok_chunk_size=11, vocab_chunk_size=17,
        )
        if b6_rb["rolled_back"]:
            assert b6_rb["surrogate_loss_drop"] == 0.0 and b6_rb["proposed_surrogate_loss_drop"] >= 0.0
    report["8_booster_vi_b7_n12_drop"] = b6_diag["surrogate_loss_drop"]

    # 9. Family C + B7 + N9/N10/N11: Eckart-Young (1-sided & 2-sided), singular G=[0,1] FP16 parity,
    #    negative-definite `-I` rejection, and bias shape/param-count checks!
    w1_c = torch.randn((32, 16), dtype=torch.float64)
    w2_c = torch.randn((16, 16), dtype=torch.float64)
    x_cal_c = torch.randn((128, 16), dtype=torch.float64)
    sig_c = (x_cal_c.transpose(0, 1) @ x_cal_c) / float(x_cal_c.size(0))
    mod_full, _ = factorize_shared_input_stack_v73([w1_c, w2_c], sig_c, rank=16, ridge_x=0.0, deploy_dtype=torch.float64)
    with torch.no_grad():
        y1_f, y2_f = mod_full(x_cal_c)
        full_rank_err = max(
            float((y1_f - x_cal_c @ w1_c.transpose(0, 1)).abs().amax().item()),
            float((y2_f - x_cal_c @ w2_c.transpose(0, 1)).abs().amax().item()),
        )
    assert full_rank_err < 1.0e-12
    mod_r10, diag_r10 = factorize_shared_input_stack_v73([w1_c, w2_c], sig_c, rank=10, ridge_x=0.0, deploy_dtype=torch.float64)
    with torch.no_grad():
        y1_r, y2_r = mod_r10(x_cal_c)
        err_cat = torch.cat((y1_r - x_cal_c @ w1_c.transpose(0, 1), y2_r - x_cal_c @ w2_c.transpose(0, 1)), dim=-1)
        meas_j = float((err_cat * err_cat).sum().item()) / float(x_cal_c.size(0))
    ey_err_1 = abs(meas_j - diag_r10["j_star_r_exact"])
    assert ey_err_1 < 1.0e-11 and mod_r10.param_savings() == 48 * 16 - 10 * (48 + 16)
    g1_diag = torch.linspace(0.5, 2.0, 32, dtype=torch.float64)
    a_tmp = torch.randn((16, 16), dtype=torch.float64)
    g2_spd = a_tmp.transpose(0, 1) @ a_tmp + torch.eye(16, dtype=torch.float64)
    mod_2s, diag_2s = factorize_shared_input_stack_v73(
        [w1_c, w2_c], sig_c, rank=10, g_blocks=[g1_diag, g2_spd], ridge_x=0.0, ridge_g=0.0, deploy_dtype=torch.float64
    )
    with torch.no_grad():
        y1_2, y2_2 = mod_2s(x_cal_c)
        e1 = y1_2 - x_cal_c @ w1_c.transpose(0, 1)
        e2 = y2_2 - x_cal_c @ w2_c.transpose(0, 1)
        meas_j2 = (
            float(((e1 * e1) * g1_diag.unsqueeze(0)).sum().item())
            + float(((e2 @ g2_spd) * e2).sum().item())
        ) / float(x_cal_c.size(0))
    ey_err_2 = abs(meas_j2 - diag_2s["j_star_r_exact"])
    assert ey_err_2 < 1.0e-10

    # B7: Singular G=[0, 1] in FP16 -> exact finite [[0, 0], [3, 4]] AND matches dense diag(0, 1) identically!
    w_sing = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16)
    g_sing_1d = torch.tensor([0.0, 1.0], dtype=torch.float64)
    g_sing_2d = torch.diag(g_sing_1d)
    m_sing_1d, _ = factorize_shared_input_stack_v73(
        [w_sing], torch.eye(2, dtype=torch.float64), rank=2, g_blocks=[g_sing_1d], ridge_x=0.0, ridge_g=0.0, deploy_dtype=torch.float16
    )
    m_sing_2d, _ = factorize_shared_input_stack_v73(
        [w_sing], torch.eye(2, dtype=torch.float64), rank=2, g_blocks=[g_sing_2d], ridge_x=0.0, ridge_g=0.0, deploy_dtype=torch.float16
    )
    with torch.no_grad():
        rec_1d = (m_sing_1d.up.weight @ m_sing_1d.down.weight).float()
        rec_2d = (m_sing_2d.up.weight @ m_sing_2d.down.weight).float()
        assert bool(torch.isfinite(rec_1d).all().item()) and bool(torch.isfinite(rec_2d).all().item())
        assert float((rec_1d - rec_2d).abs().amax().item()) == 0.0
        assert float((rec_1d - torch.tensor([[0.0, 0.0], [3.0, 4.0]])).abs().amax().item()) < 1.0e-2

    # N11: Mixed biased/biasless frontier param count matches dense & SharedInputLowRankProjectionV73 exactly!
    sp_mix = evaluate_mixer_rank_frontier_v73(
        "mixed_bias",
        [torch.randn((4, 9), dtype=torch.float64), torch.randn((4, 9), dtype=torch.float64)],
        torch.eye(9, dtype=torch.float64),
        [2],
        has_bias=[True, False],
    )
    assert sp_mix.options[0].params == 4 * 9 + 4 + 4 * 9  # 76 exact dense params (NOT 80!)
    assert sp_mix.options[1].params == 2 * (8 + 9) + 8  # 42 exact factored params!

    # N9/N10/N7/N8 guards: negative-definite `-I`, bad bias len, partial val, non-positive chunk
    for guard_lbl, fn_bad in (
        ("neg_def_metric", lambda: _spd_sqrt_and_inv_sqrt_f64(-torch.eye(4, dtype=torch.float64))),
        ("bad_bias_len", lambda: factorize_shared_input_stack_v73([w1_c], sig_c, rank=8, biases=[torch.zeros(5)])),
        ("partial_val_b3", lambda: fit_closed_form_marginal_bias_v73(h_act, h_act, wt_64, vocab64, h_teacher_val=h_act)),
        ("bad_tok_chunk", lambda: evaluate_streamed_vocab_kl_v73(h_act, h_act, wt_64, vocab64, tok_chunk_size=0)),
    ):
        raised = False
        try:
            fn_bad()
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for guard {guard_lbl}"
    report["9_family_c_eckart_young_and_b7"] = {
        "full_rank_err": full_rank_err,
        "one_sided_ey_err": ey_err_1,
        "two_sided_ey_err": ey_err_2,
        "singular_g_diag_vs_dense_fp16_ok": True,
    }

    # 10. Full Synthetic `--smoke` (B9 registered==ledger, B10 pre-extracted rejection, N1 max_bins, N14 dep hash!)
    smoke_rep = run_synthetic_smoke_v73(seed=42, device=cpu)
    assert smoke_rep["three_family_bellman_dp"]["cert_valid"] is True
    assert smoke_rep["three_family_bellman_dp"]["ledger_matches_registered_params"] is True
    assert smoke_rep["factorial_8way"]["heldout_cells"]["in0_out0_core0"]["kl_t_to_s"] < 1.0e-10
    assert smoke_rep["committed_training_updates"] == 0
    dep_keys = set(smoke_rep["provenance"]["dependency_sha256"].keys())
    assert any("sub5pct_compression_v73.py" in k for k in dep_keys), f"N14 missing _THIS_FILE hash: {dep_keys}"
    eval73.assert_strict_rfc8259_json(smoke_rep)
    # B10a: Factorial rejects pre-extracted h_teacher batches!
    b10_raised = False
    try:
        bad_batch = {"d": [eval73.EvalBatchV73(input_ids=torch.zeros((1, 4), dtype=torch.long), h_teacher=torch.zeros((1, 4, d_t)))]}
        _ = run_8way_factorial_diagnostic_v73(
            teacher_embed_fn=lambda ids: torch.zeros((*ids.shape, d_t)),
            student_embed_fn=lambda ids: torch.zeros((*ids.shape, d_t)),
            teacher_core_fn=lambda h, **kw: h,
            student_core_fn=lambda h, **kw: h,
            teacher_head=wt_64,
            student_head=vocab64,
            vocab_size=v_t,
            d_model=d_t,
            calib_batches=bad_batch,
            heldout_batches=bad_batch,
            device=cpu,
        )
    except ValueError:
        b10_raised = True
    assert b10_raised, "B10a expected ValueError on pre-extracted EvalBatchV73"
    report["10_smoke_b9_b10_passed"] = True

    # 11. Upgraded `#666` / `#786` Dispatch Purity Audit (`B11`/`B12`: forbidden ops incl. aten::equal,
    #     bool index, full torch.device args+kwargs, CPU factories, [M, V] oversize trap, .tolist/.cpu/.numpy!)
    forbidden = {
        "aten::nonzero",
        "aten::_local_scalar_dense",
        "aten::_linalg_check_errors",
        "aten::linalg_svd",
        "aten::_linalg_svd",
        "aten::linalg_qr",
        "aten::geqrf",
        "aten::qr",
        "aten::equal",
        "aten::masked_select",
    }

    def _has_bool_t(obj: Any) -> bool:
        if isinstance(obj, torch.Tensor):
            return obj.dtype == torch.bool
        if isinstance(obj, (list, tuple)):
            return any(_has_bool_t(x) for x in obj)
        return False

    def _collect_full_devs(obj: Any, out: set[tuple[str, int | None]]) -> None:
        if isinstance(obj, torch.Tensor):
            out.add((str(obj.device.type), obj.device.index))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_full_devs(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_full_devs(x, out)

    def _collect_numels(obj: Any, out: list[int]) -> None:
        if isinstance(obj, torch.Tensor):
            out.append(int(obj.numel()))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_numels(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_numels(x, out)

    class _PuritySpy(TorchDispatchMode):
        def __init__(
            self,
            *,
            expect_device_type: str | None = None,
            max_alloc_numel: int | None = None,
            trap_host_methods: bool = True,
        ) -> None:
            super().__init__()
            self.expect_device_type = expect_device_type
            self.max_alloc_numel = max_alloc_numel
            self.trap_host_methods = trap_host_methods
            self.hits: list[str] = []
            self.bool_idx: list[str] = []
            self.transfers: list[str] = []
            self.cpu_factories: list[str] = []
            self.oversize_allocs: list[str] = []
            self.host_methods: list[str] = []
            self._orig_methods: dict[str, Any] = {}

        def __enter__(self) -> _PuritySpy:
            super().__enter__()
            if self.trap_host_methods:
                for mname in ("tolist", "cpu", "numpy"):
                    orig = getattr(torch.Tensor, mname)
                    self._orig_methods[mname] = orig

                    def _wrap(t_self: torch.Tensor, *a: Any, _mn: str = mname, _orig: Any = orig, **kw: Any) -> Any:
                        self.host_methods.append(_mn)
                        return _orig(t_self, *a, **kw)

                    setattr(torch.Tensor, mname, _wrap)
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            for mname, orig in self._orig_methods.items():
                setattr(torch.Tensor, mname, orig)
            self._orig_methods.clear()
            super().__exit__(exc_type, exc_val, exc_tb)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = {} if kwargs is None else kwargs
            sname = func._schema.name if hasattr(func, "_schema") else str(func)
            if sname in forbidden:
                self.hits.append(sname)
            if sname == "aten::index" and _has_bool_t(args[1:]):
                self.bool_idx.append(sname)
            in_d: set[tuple[str, int | None]] = set()
            _collect_full_devs(args, in_d)
            _collect_full_devs(kwargs, in_d)
            if (
                sname == "aten::copy_"
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and isinstance(args[1], torch.Tensor)
                and args[0].device != args[1].device
            ):
                self.transfers.append(f"aten::copy_:{args[1].device}->{args[0].device}")
            out = func(*args, **kwargs)
            out_d: set[tuple[str, int | None]] = set()
            _collect_full_devs(out, out_d)
            if in_d and out_d and ((not out_d.issubset(in_d)) or len(in_d) > 1):
                self.transfers.append(f"{sname}:{sorted(in_d)}->{sorted(out_d)}")
            if self.expect_device_type is not None and out_d:
                if any(dt != self.expect_device_type for dt, _ in out_d):
                    self.cpu_factories.append(f"{sname}:{sorted(out_d)}")
            if self.max_alloc_numel is not None:
                nums: list[int] = []
                _collect_numels(out, nums)
                for n_el in nums:
                    if n_el > self.max_alloc_numel:
                        self.oversize_allocs.append(f"{sname}:numel={n_el}>{self.max_alloc_numel}")
            return out

    # Working positive controls for EVERY SINGLE trap!
    with _PuritySpy() as sp_c1:
        t_pos = torch.tensor([1.0, 2.0])
        _ = t_pos[0].item()
        _ = torch.nonzero(torch.tensor([1, 0, 1]))
        _ = torch.equal(t_pos, t_pos)
        _ = torch.masked_select(t_pos, torch.tensor([True, False]))
        _ = t_pos.tolist()
        _ = t_pos.cpu()
        _ = t_pos.numpy()
    assert (
        "aten::_local_scalar_dense" in sp_c1.hits
        and "aten::nonzero" in sp_c1.hits
        and "aten::equal" in sp_c1.hits
        and "aten::masked_select" in sp_c1.hits
    )
    assert {"tolist", "cpu", "numpy"}.issubset(set(sp_c1.host_methods))
    with FakeTensorMode(allow_non_fake_inputs=False):
        xf_c = torch.empty((4,), device="cuda", dtype=torch.float32)
        xc_pre = torch.empty((4,), device="cpu", dtype=torch.float32)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=100) as sp_c2:
            _ = xf_c.cpu().to("cuda:0")
            xf_c.copy_(xc_pre)
            _ = xc_pre + 1.0  # Existing CPU tensor op trapped under expect_device_type="cuda"!
            _ = torch.zeros((4,), device="cpu")
            _ = torch.empty((16, 16), device="cuda")
    assert len(sp_c2.transfers) >= 3 and len(sp_c2.cpu_factories) >= 2 and len(sp_c2.oversize_allocs) >= 1

    # Simulated CUDA FakeTensorMode purity on ALL runtime, stats, Booster II (sync=False), & KL eval (sync=False)
    # paths — EVEN WITH DEFAULT `vocab_chunk_size=16384` (proving zero `[M, V]` allocs, `B11`/`B12`)!
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda")
        fk_v, fk_d, fk_m = 256, 32, 64  # M*V = 16,384 > V*D = 8,192 & mixer_out = 8,192!
        fk_voc = MultiTierTiedVocabV73(
            fk_v, fk_d, 16, (32, 48, 64, 96), (24, 20, 16, 12),
            use_tail_bias=True, use_tail_scale=True, use_input_mean=True, semitied_residual_rank=2,
            device=fk_dev, dtype=torch.bfloat16,
        )
        fk_ids = torch.zeros((4, 16), device=fk_dev, dtype=torch.long)
        fk_h = torch.zeros((4, 16, fk_d), device=fk_dev, dtype=torch.bfloat16)
        fk_w = torch.zeros((fk_v, fk_d), device=fk_dev, dtype=torch.bfloat16)
        fk_mix = SharedInputLowRankProjectionV73(fk_d, (96, fk_d), rank=24, device=fk_dev, dtype=torch.bfloat16)
        fk_conv = NativeDepthwiseConv1dV73(96, kernel_size=4, device=fk_dev, dtype=torch.bfloat16)
        fk_docs = torch.zeros((4, 16), device=fk_dev, dtype=torch.long)
        fk_stats = StreamedVocabStatsV73(fk_v, fk_d, device=fk_dev)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=fk_m * fk_v - 1) as sp_fk:
            _ = fk_voc.embed(fk_ids)
            for _ic, _zc in fk_voc.iter_lm_head_chunks(fk_h):  # DEFAULT vocab_chunk_size=16384!
                pass
            _ = fk_voc.logits_for_ids(fk_h.reshape(-1, fk_d), torch.arange(32, device=fk_dev, dtype=torch.long))
            qkv_fk, _z_fk = fk_mix(fk_h)
            _ = fk_conv(qkv_fk, doc_ids=fk_docs)
            fk_stats.update(fk_h, fk_w, input_ids=fk_ids, tok_chunk_size=16)  # DEFAULT vocab_chunk_size=16384!
            _ = compute_exact_row_restoration_scores_v73(
                fk_h, fk_h, fk_w, fk_voc, tok_chunk_size=16, sync_diagnostics=False
            )
            _ = evaluate_streamed_vocab_kl_v73(
                fk_h, fk_h, fk_w, fk_voc, tok_chunk_size=16, sync_diagnostics=False
            )
        assert (
            not sp_fk.hits
            and not sp_fk.bool_idx
            and not sp_fk.transfers
            and not sp_fk.cpu_factories
            and not sp_fk.oversize_allocs
            and not sp_fk.host_methods
        ), (
            f"FakeTensor CUDA purity violation: hits={sp_fk.hits}, bool={sp_fk.bool_idx}, "
            f"transfers={sp_fk.transfers}, cpu_factories={sp_fk.cpu_factories}, "
            f"oversize={sp_fk.oversize_allocs}, host_methods={sp_fk.host_methods}"
        )

    report["11_dispatch_purity_b11_b12_passed"] = True
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    report["all_passed"] = True
    eval73.assert_strict_rfc8259_json(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 Sub-5% PPL @ -20% Total Params Zero-Backprop Compression Suite"
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive CPU verification suite")
    parser.add_argument("--smoke", action="store_true", help="Run end-to-end synthetic 3-family + 8-way smoke pipeline")
    parser.add_argument("--print-ledgers", action="store_true", help="Print exact 0.8B (A/B/C) & 4B (4A/4B) ledgers")
    parser.add_argument("--device", type=str, default=None, help="Target device (default: cuda if available else cpu)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Optional output path for strict RFC-8259 JSON report")
    args = parser.parse_args(argv)

    if args.self_test:
        res = _run_self_test()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if args.print_ledgers:
        ledgers = {k: v.to_ledger_dict() for k, v in get_monograph_reference_candidates_v73().items()}
        print(json.dumps(ledgers, indent=2, allow_nan=False))
        return 0

    if args.smoke:
        rep = run_synthetic_smoke_v73(seed=int(args.seed), device=args.device)
        if args.out:
            sha = eval73.save_json_atomic(args.out, rep)
            print(f"[SAVED] {args.out} (sha256={sha})")
        else:
            print(json.dumps(rep, indent=2, allow_nan=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
