# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact parameter/VRAM ledgers, L4 memory admission, common-event vocab map & 50%/80%/95% knee laws."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.numerics import (
    _dd_add_f64_v80,
    _two_diff_f64_v80,
    binary_entropy_bits_v80,
)

__all__ = [
    "L4_USABLE_VRAM_BYTES_V80",
    "QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80",
    "QWEN25_1P5B_EXACT_PARAMS_V80",
    "QWEN25_1P5B_VOCAB_SIZE_V80",
    "QWEN25_7B_EXACT_LINEAR_PARAMS_V80",
    "QWEN25_7B_EXACT_PARAMS_V80",
    "QWEN25_7B_VOCAB_SIZE_V80",
    "CommonVocabMappingV80",
    "check_l4_memory_admission_v80",
    "compute_50_80_95_knee_ledger_v80",
    "compute_fano_fact_bits_lower_bound_v80",
    "measure_instantiated_model_ledger_v80",
    "qwen25_reference_pair_ledger_v80",
]

# Exact verified parameter counts (Chord.V73.OneShotQwen25Dense.dense_ledger & Transformers Qwen2 meta check)
QWEN25_1P5B_EXACT_PARAMS_V80: int = 1_543_714_304
QWEN25_7B_EXACT_PARAMS_V80: int = 7_615_616_512
# Exact linear-layer weight counts (excluding embeddings, RMSNorms, and biases) for 1-token matmul FLOPs:
# 7B: 28*(3584*3584 + 3584*512*2 + 3584*3584 + 3*3584*18944) + 152064*3584 = 7,070,285,824
QWEN25_7B_EXACT_LINEAR_PARAMS_V80: int = 7_070_285_824
# 1.5B (tied lm_head = embed_tokens included as linear matmul): 28*(1536^2*2 + 2*1536*256 + 3*1536*8960) + 151936*1536
QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80: int = 1_543_569_408
QWEN25_1P5B_VOCAB_SIZE_V80: int = 151_936
QWEN25_7B_VOCAB_SIZE_V80: int = 152_064
L4_USABLE_VRAM_BYTES_V80: int = 23_659_151_360  # 22.034 GiB usable on 24 GB NVIDIA L4


def _req_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _req_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return int(val)


def _req_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    return float(val)


def qwen25_reference_pair_ledger_v80() -> dict[str, int]:
    """Exact Qwen2.5-7B + Qwen2.5-1.5B BF16 reference parameter, byte & 1-token linear matmul FLOP ledger."""
    t_p = QWEN25_7B_EXACT_PARAMS_V80
    s_p = QWEN25_1P5B_EXACT_PARAMS_V80
    c_p = t_p + s_p
    return {
        "teacher_params": t_p,
        "teacher_linear_params": QWEN25_7B_EXACT_LINEAR_PARAMS_V80,
        "teacher_bf16_bytes": 2 * t_p,
        "teacher_vocab_size": QWEN25_7B_VOCAB_SIZE_V80,
        "teacher_decode_flops_per_token": 2 * QWEN25_7B_EXACT_LINEAR_PARAMS_V80,
        "student_params": s_p,
        "student_linear_params": QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80,
        "student_bf16_bytes": 2 * s_p,
        "student_vocab_size": QWEN25_1P5B_VOCAB_SIZE_V80,
        "student_decode_flops_per_token": 2 * QWEN25_1P5B_EXACT_LINEAR_PARAMS_V80,
        "combined_params": c_p,
        "combined_bf16_bytes": 2 * c_p,
        "l4_usable_vram_bytes": L4_USABLE_VRAM_BYTES_V80,
    }


def _merged_interval_total(intervals_by_key: dict[Any, list[tuple[int, int]]]) -> int:
    """Compute exact union span total across possibly overlapping intervals keyed by storage."""
    total = 0
    for spans in intervals_by_key.values():
        if not spans:
            continue
        ordered = sorted(spans)
        cur_lo, cur_hi = ordered[0]
        for lo, hi in ordered[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                total += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        total += cur_hi - cur_lo
    return total


def _touched_element_intervals(p: Tensor) -> list[tuple[int, int]]:
    """Return exact minimal ``[lo, hi)`` element-offset intervals touched by ``p`` (handles ``buf[::2]``!)."""
    n_el = int(p.numel())
    off_el = int(p.storage_offset())
    if n_el == 0:
        return []
    if p.is_contiguous():
        return [(off_el, off_el + n_el)]
    # Exact distinct touched offsets for strided / non-contiguous views (zero gap overcounting!).
    coords = torch.zeros((1,), dtype=torch.int64) + off_el
    for sz, sd in zip(p.shape, p.stride(), strict=True):
        dim_off = torch.arange(int(sz), dtype=torch.int64) * int(sd)
        coords = (coords.unsqueeze(-1) + dim_off.unsqueeze(0)).reshape(-1)
    uniq = sorted({int(x) for x in coords.tolist()})
    runs: list[tuple[int, int]] = []
    run_lo = uniq[0]
    run_hi = run_lo + 1
    for idx in uniq[1:]:
        if idx == run_hi:
            run_hi = idx + 1
        else:
            runs.append((run_lo, run_hi))
            run_lo, run_hi = idx, idx + 1
    runs.append((run_lo, run_hi))
    return runs


def measure_instantiated_model_ledger_v80(model: nn.Module) -> dict[str, int]:
    """Measure exact merged-storage parameter count, storage bytes & linear-layer decode FLOPs."""
    if not isinstance(model, nn.Module):
        raise ValueError(f"model must be an nn.Module, got {type(model).__name__}")
    spans_by_storage: dict[int, list[tuple[int, int]]] = {}
    elem_spans_all: dict[tuple[int, int], list[tuple[int, int]]] = {}
    elem_spans_train: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p in model.parameters():
        eb = int(p.element_size())
        st = p.untyped_storage()
        st_ptr = int(st.data_ptr())
        for lo_el, hi_el in _touched_element_intervals(p):
            spans_by_storage.setdefault(st_ptr, []).append((lo_el * eb, hi_el * eb))
            elem_spans_all.setdefault((st_ptr, eb), []).append((lo_el, hi_el))
            if p.requires_grad:
                elem_spans_train.setdefault((st_ptr, eb), []).append((lo_el, hi_el))

    total_params = _merged_interval_total(elem_spans_all)
    trainable_params = _merged_interval_total(elem_spans_train)

    linear_params = 0
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            linear_params += int(mod.weight.numel())

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "linear_params": linear_params,
        "weight_bytes": _merged_interval_total(spans_by_storage),
        "decode_flops_per_token": 2 * linear_params,
    }


def check_l4_memory_admission_v80(
    *,
    teacher_bytes: int,
    student_bytes: int,
    workspace_bytes: int,
    mode: str = "phase_separated",
    optimizer_state_multiplier: int = 0,
    vram_budget_bytes: int = L4_USABLE_VRAM_BYTES_V80,
) -> dict[str, Any]:
    """Fail-closed L4 memory admission separating phase-separated vs co-resident execution."""
    t_b = _req_pos_int(teacher_bytes, "teacher_bytes")
    s_b = _req_pos_int(student_bytes, "student_bytes")
    w_b = _req_nonneg_int(workspace_bytes, "workspace_bytes")
    opt_m = _req_nonneg_int(optimizer_state_multiplier, "optimizer_state_multiplier")
    budget = _req_pos_int(vram_budget_bytes, "vram_budget_bytes")

    if mode == "phase_separated":
        peak_teacher = t_b + w_b
        peak_student = s_b + opt_m * s_b + w_b
        peak = max(peak_teacher, peak_student)
    elif mode == "coresident_inference":
        if opt_m != 0:
            raise ValueError("coresident_inference requires optimizer_state_multiplier == 0")
        peak = t_b + s_b + w_b
    elif mode == "coresident_dense_optimizer":
        if opt_m < 2:
            raise ValueError("coresident_dense_optimizer requires optimizer_state_multiplier >= 2")
        peak = t_b + s_b + opt_m * s_b + w_b
    else:
        raise ValueError(f"Unsupported L4 memory admission mode: {mode!r}")

    admitted = peak <= budget
    return {
        "mode": mode,
        "admitted": admitted,
        "peak_bytes": peak,
        "vram_budget_bytes": budget,
        "headroom_bytes": budget - peak,
    }


@dataclass(frozen=True)
class CommonVocabMappingV80:
    """Explicit common-event vocabulary mapping ``{0..shared_vocab-1} U {OTHER}``.

    Maps shared events ``[0, shared_vocab_size)`` bijectively and assigns any out-of-shared
    teacher/student rows strictly to the distinct sentinel ``other_bucket_id == shared_vocab_size``
    (NEVER colliding with ``pad_token_id`` or any shared token ID!).
    """

    teacher_vocab_size: int
    student_vocab_size: int
    shared_vocab_size: int
    eos_token_id: int
    pad_token_id: int

    def __post_init__(self) -> None:
        vt = _req_pos_int(self.teacher_vocab_size, "teacher_vocab_size")
        vs = _req_pos_int(self.student_vocab_size, "student_vocab_size")
        vsh = _req_pos_int(self.shared_vocab_size, "shared_vocab_size")
        eos = _req_nonneg_int(self.eos_token_id, "eos_token_id")
        pad = _req_nonneg_int(self.pad_token_id, "pad_token_id")
        if vsh > min(vt, vs):
            raise ValueError(f"shared_vocab_size={vsh} exceeds min(teacher={vt}, student={vs})")
        if eos >= vsh or pad >= vsh:
            raise ValueError(f"eos={eos} and pad={pad} must lie inside shared_vocab_size={vsh}")

    @property
    def other_bucket_id(self) -> int:
        return self.shared_vocab_size

    @property
    def num_common_events(self) -> int:
        return self.shared_vocab_size + 1

    def map_teacher_ids_to_common(self, teacher_ids: Tensor) -> Tensor:
        """Map teacher token IDs onto ``[0, shared_vocab_size]`` (``shared_vocab_size`` = OTHER)."""
        if teacher_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"teacher_ids must be int32/int64, got {teacher_ids.dtype}")
        ids = teacher_ids.to(torch.int64)
        if not torch._subclasses.fake_tensor.is_fake(ids) and ids.numel() > 0:
            lo = int(ids.amin().item())
            hi = int(ids.amax().item())
            if lo < 0 or hi >= self.teacher_vocab_size:
                raise ValueError(f"teacher_ids out of [0, {self.teacher_vocab_size}): [{lo}, {hi}]")
        other = torch.full_like(ids, self.other_bucket_id)
        return torch.where(ids < self.shared_vocab_size, ids, other)

    def map_student_ids_to_common(self, student_ids: Tensor) -> Tensor:
        """Map student token IDs onto ``[0, shared_vocab_size]`` (``shared_vocab_size`` = OTHER)."""
        if student_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"student_ids must be int32/int64, got {student_ids.dtype}")
        ids = student_ids.to(torch.int64)
        if not torch._subclasses.fake_tensor.is_fake(ids) and ids.numel() > 0:
            lo = int(ids.amin().item())
            hi = int(ids.amax().item())
            if lo < 0 or hi >= self.student_vocab_size:
                raise ValueError(f"student_ids out of [0, {self.student_vocab_size}): [{lo}, {hi}]")
        other = torch.full_like(ids, self.other_bucket_id)
        return torch.where(ids < self.shared_vocab_size, ids, other)

    def is_shared_event(self, common_ids: Tensor) -> Tensor:
        """Boolean mask indicating which common-event IDs lie in the bijective shared vocabulary."""
        if common_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"common_ids must be int32/int64, got {common_ids.dtype}")
        ids = common_ids.to(torch.int64)
        return (ids >= 0) & (ids < self.shared_vocab_size)

    def map_shared_common_ids_to_student(self, common_ids: Tensor) -> Tensor:
        """Bijectively map shared common-event IDs ``[0, shared_vocab_size)`` to student IDs.

        Rejects ``OTHER`` sentinel IDs fail-closed rather than silently colliding them with ``pad_token_id``.
        """
        if common_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"common_ids must be int32/int64, got {common_ids.dtype}")
        ids = common_ids.to(torch.int64)
        if not torch._subclasses.fake_tensor.is_fake(ids) and ids.numel() > 0:
            lo = int(ids.amin().item())
            hi = int(ids.amax().item())
            if lo < 0 or hi >= self.shared_vocab_size:
                raise ValueError(
                    f"common_ids contains non-shared / OTHER sentinel outside "
                    f"[0, {self.shared_vocab_size}): [{lo}, {hi}]"
                )
        return ids


def compute_fano_fact_bits_lower_bound_v80(
    *,
    num_facts: int,
    alphabet_size: int,
    target_retention: float,
    baseline_retention: float | None = None,
) -> dict[str, Any]:
    """Exact unconditional Fano & baseline-conditional erasure bit lower bounds for ``N`` ``A``-ary facts.

    - Unconditional standard Fano bound: ``N * [log2(A) - h2(e) - e * log2(A - 1)]`` with
      ``e = min(1 - alpha, (A - 1) / A)`` (zero for ``alpha <= 1/A``).
    - Baseline-conditional erasure bound: requires ``baseline_retention in [1/A, 1)`` (defaults to ``1/A``)
      so the unknown population fraction ``w = (1 - b) / (1 - 1/A)`` always lies in ``(0, 1]``.
    """
    n_f = _req_pos_int(num_facts, "num_facts")
    a_sz = _req_pos_int(alphabet_size, "alphabet_size")
    if a_sz < 2:
        raise ValueError(f"alphabet_size must be >= 2, got {a_sz}")
    alpha = _req_finite_float(target_retention, "target_retention")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"target_retention must lie in [0, 1], got {alpha}")
    chance = 1.0 / float(a_sz)
    base = chance if baseline_retention is None else _req_finite_float(baseline_retention, "baseline_retention")
    if not (chance - 1.0e-12 <= base < 1.0):
        raise ValueError(f"baseline_retention must lie in [1/A={chance:.6g}, 1), got {base}")
    base = max(chance, base)

    # 1. Exact unconditional standard Fano lower bound
    if alpha <= chance:
        e_std = (a_sz - 1.0) / float(a_sz)
        std_bits = 0.0
    else:
        e_std = min(1.0 - alpha, (a_sz - 1.0) / float(a_sz))
        std_bits = float(n_f) * max(
            0.0, math.log2(a_sz) - binary_entropy_bits_v80(e_std) - e_std * math.log2(a_sz - 1.0)
        )

    # 2. Baseline-conditional erasure-channel bound weighted by unknown-population fraction w_mass!
    w_mass = (1.0 - base) / (1.0 - chance)
    n_unknown = float(n_f) * w_mass
    if alpha <= base:
        erasure_bits = 0.0
        cond_fano_bits = 0.0
        e_cond = (a_sz - 1.0) / float(a_sz)
    else:
        t_frac = (alpha - base) / (1.0 - base)
        erasure_bits = n_unknown * math.log2(a_sz) * t_frac
        e_cond = min((1.0 - alpha) / w_mass, (a_sz - 1.0) / float(a_sz))
        cond_fano_bits = n_unknown * max(
            0.0, math.log2(a_sz) - binary_entropy_bits_v80(e_cond) - e_cond * math.log2(a_sz - 1.0)
        )

    return {
        "num_facts": n_f,
        "alphabet_size": a_sz,
        "target_retention": alpha,
        "baseline_retention": base,
        "effective_error": e_std,
        "conditional_effective_error": e_cond,
        "shannon_bits_lower_bound": std_bits,
        "conditional_fano_bits_lower_bound": cond_fano_bits,
        "erasure_bits_exact": erasure_bits,
    }


def _safe_pow_ratio(num: float, den: float, exp: float) -> tuple[float | None, bool]:
    """Compute ``(num / den) ** exp`` in log-space without uncaught OverflowError."""
    log_val = exp * math.log(num / den)
    if log_val > 709.0:
        return None, True
    return math.exp(log_val), False


def compute_50_80_95_knee_ledger_v80(
    *,
    zipf_beta: float = 2.0,
    d_inf_floor: float = 0.0,
) -> dict[str, Any]:
    """Exact overflow-safe ``50% / 80% / 95%`` Zipf & approximation-floor knee ledger (`#2071 §3`)."""
    beta = _req_finite_float(zipf_beta, "zipf_beta")
    d_inf = _req_finite_float(d_inf_floor, "d_inf_floor")
    if beta <= 1.0:
        raise ValueError(f"zipf_beta must be > 1.0 for convergent tail, got {beta}")
    if d_inf < 0.0 or d_inf >= 0.5:
        raise ValueError(f"d_inf_floor must lie in [0.0, 0.5), got {d_inf}")

    s_tgt = 1.0 / (beta - 1.0)
    s_pas = beta / (beta - 1.0)
    feasible_80 = d_inf < 0.20
    feasible_95 = d_inf < 0.05

    kl_suff = {"50%": 2.0 * (0.50**2), "80%": 2.0 * (0.20**2), "95%": 2.0 * (0.05**2)}
    overflowed = False
    if feasible_80:
        pas_50_80, ov1 = _safe_pow_ratio(0.50 - d_inf, 0.20 - d_inf, s_pas)
        tgt_50_80, ov2 = _safe_pow_ratio(0.50 - d_inf, 0.20 - d_inf, s_tgt)
        overflowed = overflowed or ov1 or ov2
    else:
        pas_50_80, tgt_50_80 = None, None
    if feasible_95:
        pas_80_95, ov3 = _safe_pow_ratio(0.20 - d_inf, 0.05 - d_inf, s_pas)
        tgt_80_95, ov4 = _safe_pow_ratio(0.20 - d_inf, 0.05 - d_inf, s_tgt)
        pas_50_95, ov5 = _safe_pow_ratio(0.50 - d_inf, 0.05 - d_inf, s_pas)
        tgt_50_95, ov6 = _safe_pow_ratio(0.50 - d_inf, 0.05 - d_inf, s_tgt)
        overflowed = overflowed or ov3 or ov4 or ov5 or ov6
    else:
        pas_80_95, tgt_80_95, pas_50_95, tgt_50_95 = None, None, None, None

    return {
        "zipf_beta": beta,
        "d_inf_floor": d_inf,
        "s_passive": s_pas,
        "s_targeted": s_tgt,
        "feasible_80": feasible_80,
        "feasible_95": feasible_95,
        "ratio_overflowed": overflowed,
        "sufficient_kl_nats": kl_suff,
        "passive_ratio_50_to_80": pas_50_80,
        "passive_ratio_80_to_95": pas_80_95,
        "passive_ratio_50_to_95": pas_50_95,
        "targeted_ratio_50_to_80": tgt_50_80,
        "targeted_ratio_80_to_95": tgt_80_95,
        "targeted_ratio_50_to_95": tgt_50_95,
    }


def effective_vocab_tile_v80(vocab_size: int, tile_v: int) -> int:
    """Enforce ``tile_v < vocab_size`` whenever ``vocab_size >= 2`` so ``[M, V]`` is never materialized."""
    if isinstance(tile_v, bool) or not isinstance(tile_v, int) or tile_v <= 0:
        raise ValueError(f"tile_v must be positive int, got {tile_v!r}")
    if vocab_size <= 1:
        return 1
    return min(tile_v, max(1, vocab_size - 1))


def _validate_lm_head_inputs_v80(
    hidden: Tensor, lm_weight: Tensor, lm_bias: Tensor | None, caller: str
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Validate 2D hidden/weight, optional 1D [V] bias, and full-tensor finiteness for tiled LM-head APIs."""
    if hidden.ndim != 2 or lm_weight.ndim != 2:
        raise ValueError(f"{caller}: hidden must be [M, d] and lm_weight must be [V, d]")
    m_rows, d_h = int(hidden.shape[0]), int(hidden.shape[1])
    v_size, d_w = int(lm_weight.shape[0]), int(lm_weight.shape[1])
    if d_h != d_w or m_rows == 0 or v_size == 0 or d_h == 0:
        raise ValueError(f"{caller}: invalid or empty shapes hidden={tuple(hidden.shape)}, w={tuple(lm_weight.shape)}")
    dev = hidden.device
    if lm_bias is not None and (lm_bias.ndim != 1 or int(lm_bias.shape[0]) != v_size):
        raise ValueError(f"{caller}: lm_bias must be 1D [V={v_size}], got {tuple(lm_bias.shape)}")
    h64, w64 = hidden.to(torch.float64), lm_weight.to(device=dev, dtype=torch.float64)
    b_raw = lm_bias.to(device=dev, dtype=torch.float64) if lm_bias is not None else None
    if not is_fake(h64) and not bool(torch.isfinite(h64).all().item()):
        raise ValueError(f"{caller}: received non-finite hidden states")
    if not is_fake(w64) and not bool(torch.isfinite(w64).all().item()):
        raise ValueError(f"{caller}: received non-finite lm_weight")
    if b_raw is not None and not is_fake(b_raw) and not bool(torch.isfinite(b_raw).all().item()):
        raise ValueError(f"{caller}: received non-finite lm_bias")
    return h64, w64, b_raw


def _two_prod_f64_v80(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Exact Veltkamp-Dekker TwoProd ``(a * b, err)`` in FP64."""
    sp = 134217729.0
    p, ca, cb = a * b, sp * a, sp * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    return p, ((ah * bh - p) + ah * (b - bh) + (a - ah) * bh) + (a - ah) * (b - bh)


@torch.no_grad()
def _dd_dot_f64_v80(
    h64: Tensor,
    w_sl: Tensor,
    b_hi: Tensor | None = None,
    b_lo: Tensor | None = None,
    *,
    dd_tol: float = 1.0e-12,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Per-entry FP64 matmul (+ optional DD bias) upgrading uncertain entries to vectorized 106-bit tree DD."""
    dot = h64 @ w_sl.transpose(0, 1)
    h_abs, w_abs = h64.abs(), w_sl.abs()
    hw_abs = h_abs @ w_abs.transpose(0, 1)
    d_k = int(h64.shape[1])
    ov = (h_abs > 0.0).to(torch.float64) @ (w_abs > 0.0).to(torch.float64).transpose(0, 1)
    need_dd = (ov > 1.0) if dd_tol > 0.0 else (ov > 0.0)
    dd_safe = (
        need_dd
        & torch.isfinite(dot)
        & (h_abs.amax(dim=1, keepdim=True) < 2.0**490)
        & (w_abs.amax(dim=1).unsqueeze(0) < 2.0**490)
    )
    ch_h, ch_l = dot, torch.zeros_like(dot)
    dd_used = torch.zeros_like(dd_safe)
    if not is_fake(h64) and d_k > 0 and bool(dd_safe.any().item()):
        idx = torch.nonzero(dd_safe, as_tuple=False)
        sh, sl = _two_prod_f64_v80(h64.index_select(0, idx[:, 0]), w_sl.index_select(0, idx[:, 1]))
        while int(sh.shape[1]) > 1:
            half = int(sh.shape[1]) // 2
            ph, pl = _dd_add_f64_v80(sh[:, :half], sl[:, :half], sh[:, half : 2 * half], sl[:, half : 2 * half])
            if int(sh.shape[1]) % 2 == 1:
                sh, sl = torch.cat([ph, sh[:, -1:]], dim=1), torch.cat([pl, sl[:, -1:]], dim=1)
            else:
                sh, sl = ph, pl
        ch_h, ch_l = ch_h.clone(), ch_l.clone()
        ch_h[idx[:, 0], idx[:, 1]], ch_l[idx[:, 0], idx[:, 1]] = sh[:, 0], sl[:, 0]
        dd_used = dd_safe
    if b_hi is not None and b_lo is not None:
        ch_h, ch_l = _dd_add_f64_v80(ch_h, ch_l, b_hi, b_lo)
    return ch_h, ch_l, hw_abs, dot, dd_used


@torch.no_grad()
def _dd_ref_dot_f64_v80(
    h64: Tensor, w_sl: Tensor, w_ref: Tensor, b_hi: Tensor | None = None, b_lo: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact TwoDiff ``(W_sl - W_ref)`` 106-bit DD contraction + optional DD bias."""
    wd_hi, wd_lo = _two_diff_f64_v80(w_sl, w_ref)
    ch_h, ch_l, hw_abs, dot_raw, dd_used = _dd_dot_f64_v80(h64, wd_hi, b_hi, b_lo)
    if not is_fake(wd_lo) and bool((wd_lo != 0.0).any().item()):
        lo_h, lo_l, lo_abs, _, lo_dd = _dd_dot_f64_v80(h64, wd_lo, dd_tol=0.0)
        ch_h, ch_l = _dd_add_f64_v80(ch_h, ch_l, lo_h, lo_l)
        hw_abs = hw_abs + lo_abs
        dd_used = dd_used & (lo_dd | (lo_abs == 0.0))
    return ch_h, ch_l, hw_abs, dot_raw, wd_hi, wd_lo, dd_used


@torch.no_grad()
def tiled_logsumexp_shifted_lm_head_v80(
    hidden: Tensor, lm_weight: Tensor, lm_bias: Tensor | None = None, *, tile_v: int = 32
) -> tuple[Tensor, Tensor]:
    """Two-pass shift-centered FP64 ``(row_max, log_z_shifted)`` via ``log1p`` (zero ``[M, V]`` alloc)."""
    h64, w64, b_raw = _validate_lm_head_inputs_v80(hidden, lm_weight, lm_bias, "tiled_logsumexp")
    m_rows, v_size = int(h64.shape[0]), int(w64.shape[0])
    step, dev = effective_vocab_tile_v80(v_size, tile_v), h64.device
    b_shift = b_raw.amax() if b_raw is not None else torch.zeros((), device=dev, dtype=torch.float64)
    b_hi, b_lo = _two_diff_f64_v80(b_raw, b_shift) if b_raw is not None else (None, None)
    mx_h = torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64)
    mx_l = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
    argmax_z = torch.zeros((m_rows,), device=dev, dtype=torch.int64)
    for start in range(0, v_size, step):
        end = min(v_size, start + step)
        bh_s = b_hi[start:end].unsqueeze(0) if b_hi is not None else None
        bl_s = b_lo[start:end].unsqueeze(0) if b_lo is not None else None
        ch_h, ch_l, _, _, _ = _dd_dot_f64_v80(h64, w64[start:end], bh_s, bl_s)
        cm_h = ch_h.amax(dim=-1)
        cm_l, ci = torch.where(ch_h == cm_h.unsqueeze(-1), ch_l, -float("inf")).max(dim=-1)
        bt = (cm_h > mx_h) | ((cm_h == mx_h) & (cm_l > mx_l))
        mx_h = torch.where(bt, cm_h, mx_h)
        mx_l = torch.where(bt, cm_l, mx_l)
        argmax_z = torch.where(bt, ci + start, argmax_z)
    sum_other = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
    for start in range(0, v_size, step):
        end = min(v_size, start + step)
        tile_ids = torch.arange(start, end, device=dev, dtype=torch.int64)
        bh_s = b_hi[start:end].unsqueeze(0) if b_hi is not None else None
        bl_s = b_lo[start:end].unsqueeze(0) if b_lo is not None else None
        ch_h, ch_l, _, _, _ = _dd_dot_f64_v80(h64, w64[start:end], bh_s, bl_s)
        zh, zl = _dd_add_f64_v80(ch_h, ch_l, -mx_h.unsqueeze(-1), -mx_l.unsqueeze(-1))
        e_other = torch.where(tile_ids.unsqueeze(0) == argmax_z.unsqueeze(1), 0.0, torch.exp((zh + zl).clamp_max(0.0)))
        sum_other = sum_other + e_other.sum(dim=-1)
    rm_h, rm_l = _dd_add_f64_v80(mx_h, mx_l, b_shift, torch.zeros_like(mx_h))
    return rm_h + rm_l, torch.log1p(sum_other.clamp_min(0.0))


@torch.no_grad()
def tiled_logsumexp_lm_head_v80(
    hidden: Tensor, lm_weight: Tensor, lm_bias: Tensor | None = None, *, tile_v: int = 32
) -> Tensor:
    """Two-pass shift-centered vocab-tiled FP64 ``logsumexp`` (zero ``[M, V]`` alloc, shift-safe at +1e16)."""
    max_z, log_z_shifted = tiled_logsumexp_shifted_lm_head_v80(hidden, lm_weight, lm_bias, tile_v=tile_v)
    return max_z + log_z_shifted
