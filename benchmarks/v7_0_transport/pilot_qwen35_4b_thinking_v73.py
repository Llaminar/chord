#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 Config-Driven Streaming `Qwen/Qwen3.5-4B` Thinking (`4.21B`) Pilot on Single 24 GB L4.

Scales the cleared Chord v7.3 pipeline (Two-Metric Matched 2-Tier Head-Tail Vocab + Exact Deployable
Joint Bellman DP + Group-OBS/DP Nonuniform FFN + Subquadratic Dyadic `grouped_paged` K=9 Attention +
AdamW-Free `O6` Healing) to `Qwen/Qwen3.5-4B` (`32L, d=2560, f=9216, 24 Delta + 8 Full Attn,
V=248,320`, `4,205,751,296` tied text parameters) within `<= 18 GiB` peak VRAM on a 24 GB L4 GPU:

  1. Config-Driven Architecture, Direct BF16 HF CausalLM/ConditionalGeneration Loader, & Exact
     Deployable Chord Bellman DP Catalog (matching structural dimensions independent of RMSNorm
     offset storage, charging exact `ChordV70Config` parameter costs, preserving trained terminal
     RMSNorm gains with `absorbed_rms_gains=False`, and asserting deployed `total_params <= budget`).
  2. Memory-Lean Streaming Stage Lifecycle: zero-FP32-spike CPU BF16 teacher construction -> S2
     sketch & chunked vocab metrics -> one-pass pinned-CPU top-K cache (with exact pre-quantization
     FP64 residual tail mass) -> core compilation -> weakref-verified teacher unload -> CPU-offloaded
     core during vocab compilation (`--vocab-compile-device {auto, gpu, cpu}`) -> blockwise AdamW-free
     `O6` healing (`<= 11 GiB` peak VRAM on 4B).
  3. Unified Zero-`[M, V]`, Zero-`[M, K, d]` Differentiable Lump-Tail KL (`_ChunkedLumpTailKLFn` +
     `cached_topk_tail_kl_loss`): exact `F.linear`-consistent selected/excluded log-partition
     accumulation (`0 <= KL^(K) <= KL_full` in BF16/FP16/FP32/FP64 even at logit gap `>= 100`),
     exact `±1e16` forward & backward shift invariance via weight-reference subtraction, zero-rank
     tier bias gradients, complete ignored-row sanitization, strict ID/bounds/distinctness contract,
     and `p.dtype` backward gradient buffers.
  4. AdamW-Free `O6` Healing (`_PureDeviceO6Optimizer` wrapping cleared `ChunkedVocabO6Optimizer`
     with `fast_mode=True, no_host_sync=True` on core groups + pure-device zero-CPU-staging chunked
     BF16 rowwise O6 on vocab groups, atomic two-phase commit/rollback reporting actual committed vs
     skipped steps, blockwise shared-state preservation, inactive `.grad = None` clearing, and a
     dedicated tied-vocab stage).
  5. Nested `<think>...</think>` Span Classifier, Exact Rational Fraction Answer Extraction,
     Tagged Reasoning Validation Split, Zero-Sync EOS Chunked Greedy Decode, and Strict RFC-8259
     Provenance (exact executed attention path label & HF commit/parity metadata).
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, replace as dc_replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

V70_DIR = Path(__file__).resolve().parent
REPO_ROOT = V70_DIR.parents[1]
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V67_DIR = REPO_ROOT / "benchmarks" / "v6_7_colab"
for _p in (V70_DIR, V65_DIR, V67_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import atg_transport_v70 as tr70  # noqa: E402
import chord_v70_macroblock as mb70  # noqa: E402
import eval_suite_v73 as es73  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import pilot_qwen35_0p8b_v70 as pilot  # noqa: E402
import subquadratic_grouped_paged_v73 as gp73  # noqa: E402
import vocab_compression_v73 as vc73  # noqa: E402

SCHEMA_VERSION_4B_V73 = "chord_v73_qwen35_4b_thinking_pilot_v2"
PATH_LABEL_CHOICES: Tuple[str, str] = ("fast", "certified")
_CUDA_DEV_RE = re.compile(r"^cuda(?::([0-9]+))?$")
_SPECIAL_TOK_RE = re.compile(r"<\|[^|]+\|>")

DEFAULT_THINKING_PROMPTS_V73: Tuple[Dict[str, str], ...] = (
    {
        "id": "gsm_apples",
        "prompt": "Solve step by step inside <think>...</think> and give the final number after ####.\n"
        "Question: A bakery makes 14 trays of muffins with 12 muffins per tray, then sells 95 muffins. How many muffins remain?\n",
        "expected": "73",
    },
    {
        "id": "gsm_train",
        "prompt": "Solve step by step inside <think>...</think> and give the final number after ####.\n"
        "Question: A train travels at 65 miles per hour for 3 hours and then 50 miles per hour for 2 hours. What is the total distance in miles?\n",
        "expected": "295",
    },
    {
        "id": "gsm_books",
        "prompt": "Solve step by step inside <think>...</think> and give the final number after ####.\n"
        "Question: Maya buys 4 notebooks at $7 each and 3 pens at $2 each. If she pays with a $50 bill, how many dollars in change does she receive?\n",
        "expected": "16",
    },
    {
        "id": "gsm_squares",
        "prompt": "Solve step by step inside <think>...</think> and give the final number after ####.\n"
        "Question: What is the sum of the squares of the first four positive integers?\n",
        "expected": "30",
    },
)

DEFAULT_TAGGED_REASONING_VAL_TEXTS: Tuple[str, ...] = (
    "Question: A bakery makes 14 trays of muffins with 12 muffins per tray, then sells 95 muffins. How many remain?\n"
    "<think>First compute total baked muffins: 14 * 12 = 168. Subtract the 95 sold muffins: 168 - 95 = 73.</think>\n"
    "There are 73 muffins remaining.\n#### 73",
    "Question: A train travels at 65 mph for 3 hours and 50 mph for 2 hours. Find the total distance.\n"
    "<think>First leg distance is 65 * 3 = 195 miles. Second leg is 50 * 2 = 100 miles. Total = 195 + 100 = 295 miles.</think>\n"
    "The total distance traveled is 295 miles.\n#### 295",
    "Question: What is 3/4 of 24 plus 1/2 of 10?\n"
    "<think>Three quarters of 24 is 18. One half of 10 is 5. Adding them yields 18 + 5 = 23.</think>\n"
    "The final value is \\boxed{23}.\n#### 23",
    "Question: Simplify 3/8 + 3/8 as a reduced fraction.\n"
    "<think>3/8 + 3/8 = 6/8. Dividing numerator and denominator by 2 gives 3/4 = 0.75.</think>\n"
    "The simplified result is \\boxed{\\frac{3}{4}}.\n#### 3/4",
)


def _resolve_device_strict(req: str) -> torch.device:
    if not isinstance(req, str) or not req.strip():
        raise ValueError(f"--device must be 'cpu' or 'cuda[:<index>]', got {req!r}")
    s = req.strip()
    if s == "cpu":
        return torch.device("cpu")
    m = _CUDA_DEV_RE.match(s)
    if m is None:
        raise ValueError(f"Unsupported --device {req!r}; only 'cpu', 'cuda', or 'cuda:<idx>' allowed")
    if not torch.cuda.is_available():
        raise RuntimeError(f"Requested --device {req!r} but CUDA is unavailable on this host")
    if m.group(1) is not None:
        idx = int(m.group(1))
        if idx >= int(torch.cuda.device_count()):
            raise ValueError(f"CUDA device index {idx} out of range")
        return torch.device("cuda", idx)
    return torch.device("cuda")


# =============================================================================
# 1. Config-Driven Architecture, Direct BF16 HF Loader, & Exact Deployable DP
# =============================================================================


def qwen35_4b_config() -> mb70.QwenHybridTeacherConfig:
    """Verified HuggingFace `Qwen/Qwen3.5-4B` text architecture (`4,205,751,296` tied params)."""
    return mb70.QwenHybridTeacherConfig(
        vocab_size=248320,
        hidden_size=2560,
        n_macro_blocks=8,
        delta_per_macro=3,
        ffn_size=9216,
        delta_num_k_heads=16,
        delta_num_v_heads=32,
        delta_head_k_dim=128,
        delta_head_v_dim=128,
        conv_kernel_size=4,
        attn_num_q_heads=16,
        attn_num_kv_heads=4,
        attn_head_dim=256,
        partial_rotary_factor=0.25,
        rope_theta=1.0e7,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=True,
    )


def _structural_arch_key(cfg: mb70.QwenHybridTeacherConfig) -> Dict[str, Any]:
    """Compare architecture geometry independent of RMSNorm storage offset (`B1`)."""
    return {
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "n_macro_blocks": int(cfg.n_macro_blocks),
        "delta_per_macro": int(cfg.delta_per_macro),
        "ffn_size": int(cfg.ffn_size),
        "delta_num_k_heads": int(cfg.delta_num_k_heads),
        "delta_num_v_heads": int(cfg.delta_num_v_heads),
        "delta_head_k_dim": int(cfg.delta_head_k_dim),
        "delta_head_v_dim": int(cfg.delta_head_v_dim),
        "conv_kernel_size": int(cfg.conv_kernel_size),
        "attn_num_q_heads": int(cfg.attn_num_q_heads),
        "attn_num_kv_heads": int(cfg.attn_num_kv_heads),
        "attn_head_dim": int(cfg.attn_head_dim),
        "partial_rotary_factor": round(float(cfg.partial_rotary_factor), 6),
        "tie_word_embeddings": bool(cfg.tie_word_embeddings),
    }


def exact_teacher_text_param_count(cfg: mb70.QwenHybridTeacherConfig) -> Dict[str, int]:
    """Exact analytic tied/untied text parameter breakdown for any ``QwenHybridTeacherConfig``."""
    d = int(cfg.hidden_size)
    v = int(cfg.vocab_size)
    n_m = int(cfg.n_macro_blocks)
    n_d_per_m = int(cfg.delta_per_macro)
    n_delta = n_m * n_d_per_m
    n_attn = n_m
    n_layers = n_delta + n_attn

    vocab_params = v * d if cfg.tie_word_embeddings else 2 * v * d
    ffn_params = n_layers * 3 * d * int(cfg.ffn_size)

    k_dim = int(cfg.delta_num_k_heads) * int(cfg.delta_head_k_dim)
    v_dim = int(cfg.delta_num_v_heads) * int(cfg.delta_head_v_dim)
    qkv_dim = 2 * k_dim + v_dim
    nv_h = int(cfg.delta_num_v_heads)
    delta_one = (
        d * qkv_dim
        + d * v_dim
        + v_dim * d
        + d * nv_h
        + d * nv_h
        + qkv_dim * int(cfg.conv_kernel_size)
        + nv_h
        + nv_h
        + int(cfg.delta_head_v_dim)
    )
    delta_params = n_delta * delta_one

    q_dim = int(cfg.attn_num_q_heads) * int(cfg.attn_head_dim)
    kv_dim = int(cfg.attn_num_kv_heads) * int(cfg.attn_head_dim)
    attn_one = d * (2 * q_dim) + d * kv_dim + d * kv_dim + q_dim * d + 2 * int(cfg.attn_head_dim)
    attn_params = n_attn * attn_one
    norm_params = (2 * n_layers + 1) * d
    core_params = ffn_params + delta_params + attn_params + norm_params
    total_params = vocab_params + core_params
    return {
        "vocab_params": int(vocab_params),
        "ffn_params": int(ffn_params),
        "delta_params": int(delta_params),
        "attn_params": int(attn_params),
        "norm_params": int(norm_params),
        "core_params": int(core_params),
        "total_params": int(total_params),
    }


def build_student_config_from_teacher(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    *,
    per_layer_ffn_sizes: Sequence[int],
    attn_mode: str = "grouped_paged",
    window_size: int = 256,
    page_size: int = 16,
    sink_tokens: int = 4,
    page_outliers: int = 1,
    secant_rank: int = 2,
) -> mb70.ChordV70Config:
    """Build a width-preserving, RoPE-exact ``ChordV70Config`` preserving trained terminal norms (`B4`)."""
    if attn_mode not in ("anchor_exact", "paged_secant", "grouped_paged"):
        raise ValueError(f"Unsupported attn_mode={attn_mode!r}")
    widths_t = tuple(int(w) for w in per_layer_ffn_sizes)
    n_layers = int(teacher_cfg.n_macro_blocks) * (int(teacher_cfg.delta_per_macro) + 1)
    if len(widths_t) != n_layers or any(w < 1 or w > int(teacher_cfg.ffn_size) for w in widths_t):
        raise ValueError(f"Invalid per_layer_ffn_sizes={widths_t} for {n_layers} layers (max={teacher_cfg.ffn_size})")
    avg_ffn = int(round(sum(widths_t) / float(len(widths_t))))
    # B4: Keep absorbed_rms_gains=False when embeddings are tied so non-unit trained final_norm compiles cleanly!
    absorbed_gains = not bool(teacher_cfg.tie_word_embeddings)
    return mb70.ChordV70Config(
        vocab_size=int(teacher_cfg.vocab_size),
        hidden_size=int(teacher_cfg.hidden_size),
        n_macro_blocks=int(teacher_cfg.n_macro_blocks),
        delta_per_macro=int(teacher_cfg.delta_per_macro),
        ffn_size=avg_ffn,
        delta_num_k_heads=int(teacher_cfg.delta_num_k_heads),
        delta_num_v_heads=int(teacher_cfg.delta_num_v_heads),
        delta_head_k_dim=int(teacher_cfg.delta_head_k_dim),
        delta_head_v_dim=int(teacher_cfg.delta_head_v_dim),
        conv_kernel_size=int(teacher_cfg.conv_kernel_size),
        attn_num_q_heads=int(teacher_cfg.attn_num_q_heads),
        attn_num_kv_heads=int(teacher_cfg.attn_num_kv_heads),
        attn_head_dim=int(teacher_cfg.attn_head_dim),
        partial_rotary_factor=float(teacher_cfg.partial_rotary_factor),
        rope_theta=float(teacher_cfg.rope_theta),
        rms_norm_eps=float(teacher_cfg.rms_norm_eps),
        clos_b=4,
        use_clos3=False,
        strict_clos3=False,
        attn_mode=attn_mode,
        window_size=int(window_size),
        page_size=int(page_size),
        secant_rank=int(secant_rank),
        sink_tokens=int(sink_tokens),
        page_outliers=int(page_outliers),
        tie_word_embeddings=bool(teacher_cfg.tie_word_embeddings),
        absorbed_rms_gains=absorbed_gains,
        per_layer_ffn_sizes=widths_t,
    )


def build_dynamic_joint_catalog(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    *,
    attn_mode: str = "grouped_paged",
) -> Tuple[int, int, List[vc73.ComponentSpecV73]]:
    """Build an EXACT deployable Chord Bellman DP catalog matching instantiated student params (`B1`, `B2`).

    Returns ``(teacher_orig_total, chord_uncompressed_total, components)`` where EVERY option
    in ``components`` is directly deployable by this pilot and uses exact ``ChordV70Config``
    parameter counts (including ``SegConjConv4SiLU`` and ``absorbed_rms_gains=False`` norms).
    """
    counts = exact_teacher_text_param_count(teacher_cfg)
    teacher_orig_total = int(counts["total_params"])
    v_sz = int(teacher_cfg.vocab_size)
    d_m = int(teacher_cfg.hidden_size)
    ffn_full = int(teacher_cfg.ffn_size)
    n_layers = int(teacher_cfg.n_macro_blocks) * (int(teacher_cfg.delta_per_macro) + 1)

    # Exact deployed Chord non-FFN core parameter count (0-param discrepancy vs ChordV70Model!)
    base_s_cfg = build_student_config_from_teacher(
        teacher_cfg,
        per_layer_ffn_sizes=[ffn_full] * n_layers,
        attn_mode=attn_mode,
    )
    chord_fixed_core = int(base_s_cfg.parameter_summary()["core_params"]) - n_layers * 3 * d_m * ffn_full

    arch_key = _structural_arch_key(teacher_cfg)
    if arch_key == _structural_arch_key(qwen35_4b_config()):
        _, ref_comps = vc73.build_qwen35_4b_reference_catalog()
        components: List[vc73.ComponentSpecV73] = []
        for comp in ref_comps:
            if comp.name == "mixers":
                # Keep ONLY deployable full-mixer geometry charged at exact Chord core cost (B2!)
                components.append(
                    vc73.ComponentSpecV73(
                        "mixers",
                        (vc73.ComponentOptionV73("Mixers_chord_full", chord_fixed_core, 0.0, {"scale": 1.0}),),
                    )
                )
            else:
                components.append(comp)
        chord_uncomp_total = sum(max(o.params for o in c.options) for c in components)
        return teacher_orig_total, int(chord_uncomp_total), components

    if arch_key == _structural_arch_key(mb70.qwen35_0p8b_config()):
        _, ref_comps = vc73.build_qwen35_0p8b_reference_catalog()
        components = []
        for comp in ref_comps:
            if comp.name in ("delta_mixers", "attn_mixers"):
                continue
            components.append(comp)
        components.insert(
            1,
            vc73.ComponentSpecV73(
                "mixers",
                (vc73.ComponentOptionV73("Mixers_chord_full", chord_fixed_core, 0.0, {"scale": 1.0}),),
            ),
        )
        chord_uncomp_total = sum(max(o.params for o in c.options) for c in components)
        return teacher_orig_total, int(chord_uncomp_total), components

    # Generic / synthetic config: deployable vocab + exact Chord fixed core + fine FFN widths
    v_head_hi = max(1, min(v_sz - 1, v_sz // 4))
    v_head_lo = max(1, min(v_sz - 1, v_sz // 8))
    r_hi = max(1, min(d_m - 1, (3 * d_m) // 4))
    r_mid = max(1, min(r_hi, d_m // 2))
    r_lo = max(1, min(r_mid, d_m // 4))

    vocab_opts_raw = [
        vc73.ComponentOptionV73("V_full", counts["vocab_params"], 0.0, {"v_head": v_sz, "r": 0}),
    ]
    if teacher_cfg.tie_word_embeddings and v_sz > 8 and d_m >= 4:
        for lbl, vh, rk, dist in (
            (f"H{v_head_hi}_r{r_hi}", v_head_hi, r_hi, 0.004),
            (f"H{v_head_hi}_r{r_mid}", v_head_hi, r_mid, 0.015),
            (f"H{v_head_lo}_r{r_lo}", v_head_lo, r_lo, 0.055),
        ):
            p_v = vc73.vocab_storage_params(d_m, vh, v_sz - vh, rk)
            if p_v < counts["vocab_params"]:
                vocab_opts_raw.append(vc73.ComponentOptionV73(lbl, p_v, dist, {"v_head": vh, "r": rk}))
    components = [
        vc73.ComponentSpecV73("vocab", tuple(vocab_opts_raw)),
        vc73.ComponentSpecV73(
            "mixers", (vc73.ComponentOptionV73("Mixers_chord_full", chord_fixed_core, 0.0, {"scale": 1.0}),)
        ),
    ]
    step = max(4, ffn_full // 8)
    min_w = max(step, ffn_full // 4)
    cand_w = sorted({w for w in range(min_w, ffn_full + 1, step)} | {ffn_full})
    for ell in range(n_layers):
        depth_w = 1.0 + 0.30 * ((2.0 * ell / max(1.0, float(n_layers - 1)) - 1.0) ** 2)
        opts_l = tuple(
            vc73.ComponentOptionV73(
                f"w{w}",
                3 * d_m * w,
                float(depth_w * 0.012 * ((ffn_full - w) / max(1.0, float(step))) ** 2),
                {"ffn_width": w},
            )
            for w in cand_w
        )
        components.append(vc73.ComponentSpecV73(f"ffn_{ell:02d}", opts_l))
    chord_uncomp_total = sum(max(o.params for o in c.options) for c in components)
    return teacher_orig_total, int(chord_uncomp_total), components


def resolve_dp_plan_for_compression(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    *,
    target_compression: float,
    device: torch.device,
    attn_mode: str = "grouped_paged",
) -> Dict[str, Any]:
    """Solve & certify the exact deployable Joint Bellman DP plan for ``target_compression`` (`B1`, `B2`)."""
    if isinstance(target_compression, bool) or not math.isfinite(target_compression) or not (0.0 < target_compression < 0.70):
        raise ValueError(f"target_compression must lie strictly in (0, 0.70), got {target_compression!r}")
    teacher_orig_total, chord_uncomp_total, catalog = build_dynamic_joint_catalog(teacher_cfg, attn_mode=attn_mode)
    budget_params = int(math.floor(teacher_orig_total * (1.0 - target_compression)))
    min_feasible = sum(min(o.params for o in c.options) for c in catalog)
    if budget_params < min_feasible:
        max_cut = 100.0 * (teacher_orig_total - min_feasible) / float(teacher_orig_total)
        raise ValueError(
            f"target_compression={target_compression:.4f} requires budget_params={budget_params:,} "
            f"< deployable catalog minimum {min_feasible:,} (max deployable cut {max_cut:.2f}%)"
        )
    dp_res = vc73.solve_joint_compression_dp_v73(catalog, budget_params=budget_params, device=device)
    cert_ok = vc73.verify_joint_bellman_certificate_v73(catalog, dp_res)
    if not cert_ok:
        raise RuntimeError("Joint Bellman DP optimality certificate failed verification")
    if int(dp_res.total_params) > budget_params:
        raise RuntimeError(f"DP selected_total_params={dp_res.total_params} exceeds budget_params={budget_params}")

    v_opt = dp_res.selected_options["vocab"]
    n_layers = int(teacher_cfg.n_macro_blocks) * (int(teacher_cfg.delta_per_macro) + 1)
    ffn_widths = tuple(int(dp_res.selected_options[f"ffn_{ell:02d}"].metadata["ffn_width"]) for ell in range(n_layers))
    return {
        "orig_total_params": int(teacher_orig_total),
        "chord_uncompressed_total_params": int(chord_uncomp_total),
        "budget_params": int(budget_params),
        "selected_total_params": int(dp_res.total_params),
        "cut_pct": float(100.0 * (teacher_orig_total - dp_res.total_params) / float(teacher_orig_total)),
        "certificate_valid": bool(cert_ok),
        "bellman_approx_slack": float(dp_res.bellman_approx_slack),
        "vocab_option": v_opt.label,
        "vocab_v_head": int(v_opt.metadata.get("v_head", teacher_cfg.vocab_size)),
        "vocab_r_single": int(v_opt.metadata.get("r", 0)),
        "ffn_widths": list(ffn_widths),
        "ffn_mean_width": int(round(sum(ffn_widths) / float(len(ffn_widths)))),
    }


def _select_hf_loader_class(transformers_mod: Any, hf_cfg: Any, archs: Sequence[str]) -> Any:
    """Select the exact compatible HF AutoModel class for text-only OR multimodal Qwen3.5 (`B3`)."""
    cfg_cls = type(hf_cfg)
    if "Qwen3_5ForConditionalGeneration" in archs:
        cg = getattr(transformers_mod, "Qwen3_5ForConditionalGeneration", None)
        if cg is not None:
            return cg
    for cand_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        cand = getattr(transformers_mod, cand_name, None)
        if cand is None:
            continue
        mapping = getattr(cand, "_model_mapping", None)
        if mapping is None or cfg_cls in mapping:
            return cand
    raise RuntimeError(
        f"No compatible transformers AutoModel class found for config class {cfg_cls.__name__} (archs={list(archs)})"
    )


def _build_teacher_from_canonical_low_mem(
    canonical: mb70.CanonicalTeacherWeights,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> mb70.QwenHybridTeacher:
    """Instantiate ``QwenHybridTeacher`` directly in ``dtype`` on CPU -> ``device`` with 0 FP32 spike (`B5`)."""
    cfg_direct = dc_replace(canonical.config, rmsnorm_unit_offset=False)
    with torch.device("meta"):
        teacher = mb70.QwenHybridTeacher(cfg_direct)
    teacher = teacher.to_empty(device=torch.device("cpu"))
    teacher = teacher.to(dtype=dtype)
    if cfg_direct.tie_word_embeddings:
        teacher.lm_head.weight = teacher.embed_tokens.weight

    def _copy_(dst: torch.Tensor, src: torch.Tensor, label: str) -> None:
        if tuple(dst.shape) != tuple(src.shape):
            raise ValueError(f"Canonical shape mismatch on {label}: dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
        with torch.no_grad():
            dst.copy_(src.detach().to(device=dst.device, dtype=dst.dtype))

    _copy_(teacher.embed_tokens.weight, canonical.embed_tokens, "embed_tokens.weight")
    _copy_(teacher.final_norm.weight, canonical.final_norm_gain, "final_norm.weight")
    if not cfg_direct.tie_word_embeddings:
        _copy_(teacher.lm_head.weight, canonical.lm_head, "lm_head.weight")
    elif not bool(torch.equal(canonical.lm_head, canonical.embed_tokens)):
        raise ValueError("tie_word_embeddings=True but canonical.lm_head != canonical.embed_tokens")

    for m_idx, (blk, c_blk) in enumerate(zip(teacher.macro_blocks, canonical.macro_blocks)):
        for j, (dl, c_dl) in enumerate(zip(blk.deltas, c_blk.deltas)):
            pfx = f"macro[{m_idx}].delta[{j}]"
            _copy_(dl.input_norm.weight, c_dl.input_norm_gain, f"{pfx}.input_norm")
            _copy_(dl.mixer.in_proj_qkv.weight, c_dl.in_proj_qkv, f"{pfx}.in_proj_qkv")
            _copy_(dl.mixer.in_proj_z.weight, c_dl.in_proj_z, f"{pfx}.in_proj_z")
            _copy_(dl.mixer.in_proj_a.weight, c_dl.in_proj_a, f"{pfx}.in_proj_a")
            _copy_(dl.mixer.in_proj_b.weight, c_dl.in_proj_b, f"{pfx}.in_proj_b")
            _copy_(dl.mixer.conv1d.weight, c_dl.conv1d_weight, f"{pfx}.conv1d.weight")
            if c_dl.conv1d_bias is not None:
                if dl.mixer.conv1d.bias is None:
                    if float(c_dl.conv1d_bias.abs().max().item()) > 0.0:
                        raise ValueError(f"{pfx}: nonzero conv1d.bias unsupported by QwenGatedDeltaNetMixer")
                else:
                    _copy_(dl.mixer.conv1d.bias, c_dl.conv1d_bias, f"{pfx}.conv1d.bias")
            _copy_(dl.mixer.A_log, c_dl.A_log, f"{pfx}.A_log")
            _copy_(dl.mixer.dt_bias, c_dl.dt_bias, f"{pfx}.dt_bias")
            _copy_(dl.mixer.norm.weight, c_dl.norm_weight, f"{pfx}.norm.weight")
            _copy_(dl.mixer.out_proj.weight, c_dl.out_proj, f"{pfx}.out_proj")
            _copy_(dl.post_attn_norm.weight, c_dl.post_attn_norm_gain, f"{pfx}.post_attn_norm")
            _copy_(dl.mlp.gate_proj.weight, c_dl.gate_proj, f"{pfx}.mlp.gate_proj")
            _copy_(dl.mlp.up_proj.weight, c_dl.up_proj, f"{pfx}.mlp.up_proj")
            _copy_(dl.mlp.down_proj.weight, c_dl.down_proj, f"{pfx}.mlp.down_proj")

        al = blk.attn
        c_al = c_blk.attn
        apfx = f"macro[{m_idx}].attn"
        _copy_(al.input_norm.weight, c_al.input_norm_gain, f"{apfx}.input_norm")
        _copy_(al.mixer.q_proj.weight, c_al.q_proj, f"{apfx}.q_proj")
        _copy_(al.mixer.k_proj.weight, c_al.k_proj, f"{apfx}.k_proj")
        _copy_(al.mixer.v_proj.weight, c_al.v_proj, f"{apfx}.v_proj")
        _copy_(al.mixer.q_norm.weight, c_al.q_norm_gain, f"{apfx}.q_norm")
        _copy_(al.mixer.k_norm.weight, c_al.k_norm_gain, f"{apfx}.k_norm")
        _copy_(al.mixer.o_proj.weight, c_al.o_proj, f"{apfx}.o_proj")
        _copy_(al.post_attn_norm.weight, c_al.post_attn_norm_gain, f"{apfx}.post_attn_norm")
        _copy_(al.mlp.gate_proj.weight, c_al.gate_proj, f"{apfx}.mlp.gate_proj")
        _copy_(al.mlp.up_proj.weight, c_al.up_proj, f"{apfx}.mlp.up_proj")
        _copy_(al.mlp.down_proj.weight, c_al.down_proj, f"{apfx}.mlp.down_proj")

    teacher.eval()
    if device.type != "cpu":
        teacher = teacher.to(device=device)
        if cfg_direct.tie_word_embeddings:
            teacher.lm_head.weight = teacher.embed_tokens.weight
    return teacher


def load_hf_qwen35_teacher_streaming(
    model_id: str,
    *,
    device: torch.device,
    teacher_dtype: torch.dtype,
    verify_hf_parity: bool = True,
    hf_parity_tol: Optional[float] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[mb70.QwenHybridTeacher, Any, Dict[str, Any]]:
    """Streaming BF16-direct HF loader supporting text-only ``Qwen3_5ForCausalLM`` & multimodal (`B3`, `B5`, `B20`)."""
    try:
        import transformers
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Full HF mode requires `transformers` installed") from exc

    resolved_source, pinned_commit = pilot.resolve_immutable_hf_checkpoint_dir(model_id, cache_dir=cache_dir)
    hf_cfg = AutoConfig.from_pretrained(resolved_source, local_files_only=True)
    hf_cfg_dict = hf_cfg.to_dict()
    archs = list(hf_cfg_dict.get("architectures") or [])

    model_cls = _select_hf_loader_class(transformers, hf_cfg, archs)
    raw_keys = pilot.inspect_raw_hf_checkpoint_keys(
        resolved_source, explicit_filename=hf_cfg_dict.get("transformers_weights")
    )
    pilot.prevalidate_raw_hf_checkpoint_keys(raw_keys, hf_cfg_dict)

    load_kwargs: Dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "output_loading_info": True,
        "local_files_only": True,
    }
    load_kwargs.update(pilot._from_pretrained_dtype_kwarg(model_cls.from_pretrained, teacher_dtype))
    loaded = model_cls.from_pretrained(resolved_source, **load_kwargs)
    if not (isinstance(loaded, tuple) and len(loaded) == 2):
        raise RuntimeError("Expected `(model, loading_info)` tuple from `from_pretrained(output_loading_info=True)`")
    hf_model, loading_info = loaded
    del loaded
    hf_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(resolved_source, local_files_only=True)

    hf_sd = hf_model.state_dict()
    prov_summary = pilot.validate_hf_loading_info(loading_info, hf_sd, hf_cfg_dict, raw_checkpoint_keys=raw_keys)
    del loading_info

    canonical = mb70.extract_qwen35_or_38_macroblocks(hf_sd, hf_cfg_dict)
    load_meta: Dict[str, Any] = {
        "verified": False,
        "source_format": canonical.source_format,
        "hf_loader_class": model_cls.__name__,
        "hf_model_class": type(hf_model).__name__,
        "hf_commit_hash": str(pinned_commit or getattr(hf_cfg, "_commit_hash", "") or ""),
        "loading_provenance": prov_summary,
        "teacher_dtype": str(teacher_dtype),
    }

    # Construct Chord teacher on CPU directly in teacher_dtype (0 FP32 GPU spike!)
    teacher_cpu = _build_teacher_from_canonical_low_mem(canonical, dtype=teacher_dtype, device=torch.device("cpu"))
    if verify_hf_parity:
        probe_text = "The Chord architecture compresses Qwen3.5 hybrid macro-blocks with exact guarantees."
        enc = tokenizer(probe_text, return_tensors="pt", add_special_tokens=True)
        probe_ids = enc["input_ids"][:, :16].to(dtype=torch.long)
        if int(probe_ids.numel()) < 4:
            raise RuntimeError(f"Tokenizer for {model_id!r} produced < 4 tokens on parity probe")
        with torch.no_grad():
            # Compare hidden states on CPU -> ZERO [1, T, V] dense logit materialization (B5)!
            backbone = getattr(hf_model, "model", None)
            if backbone is not None and hasattr(backbone, "language_model"):
                backbone = backbone.language_model
            ch_h = forward_teacher_backbone_h_post(teacher_cpu, probe_ids).float()
            if backbone is not None:
                hf_out = backbone(input_ids=probe_ids, attention_mask=torch.ones_like(probe_ids), use_cache=False)
                hf_h = hf_out.last_hidden_state.float()
                diff_h = hf_h - ch_h
                max_abs = float(diff_h.abs().max().item())
                mean_abs = float(diff_h.abs().mean().item())
                rel_l2 = float(
                    torch.linalg.vector_norm(diff_h.reshape(-1), ord=2).item()
                    / max(float(torch.linalg.vector_norm(hf_h.reshape(-1), ord=2).item()), 1.0e-12)
                )
                cos_sim = float(
                    F.cosine_similarity(hf_h.reshape(1, -1), ch_h.reshape(1, -1), dim=-1, eps=1.0e-12).item()
                )
                parity_scope = "last_hidden_state"
                del hf_out, hf_h, diff_h
            else:
                hf_out = hf_model(input_ids=probe_ids, attention_mask=torch.ones_like(probe_ids), use_cache=False)
                hf_logits = hf_out.logits.float()
                ch_logits = F.linear(ch_h.to(dtype=teacher_cpu.lm_head.weight.dtype), teacher_cpu.lm_head.weight).float()
                diff_l = hf_logits - ch_logits
                max_abs = float(diff_l.abs().max().item())
                mean_abs = float(diff_l.abs().mean().item())
                rel_l2 = float(
                    torch.linalg.vector_norm(diff_l.reshape(-1), ord=2).item()
                    / max(float(torch.linalg.vector_norm(hf_logits.reshape(-1), ord=2).item()), 1.0e-12)
                )
                cos_sim = float(
                    F.cosine_similarity(hf_logits.reshape(1, -1), ch_logits.reshape(1, -1), dim=-1, eps=1.0e-12).item()
                )
                parity_scope = "logits"
                del hf_out, hf_logits, ch_logits, diff_l
            del ch_h

        # B3: Depth- and dtype-aware parity gate (32-layer BF16 accumulates ~0.11 rounding abs diff
        # while staying < 1% rel_l2 and > 0.9999 cosine similarity; FP32/FP64 stays <= 1e-3!).
        n_layers_t = int(teacher_cpu.cfg.n_macro_blocks) * (int(teacher_cpu.cfg.delta_per_macro) + 1)
        if teacher_dtype in (torch.float32, torch.float64):
            abs_tol = 1.0e-3 if hf_parity_tol is None else float(hf_parity_tol)
            rel_tol = 1.0e-3
            cos_min = 0.99999
        else:
            depth_abs = max(0.08, 0.08 * math.sqrt(float(max(1, n_layers_t)) / 4.0))
            abs_tol = depth_abs if hf_parity_tol is None else float(hf_parity_tol)
            rel_tol = 0.025
            cos_min = 0.999
        if (
            (not math.isfinite(max_abs))
            or (not math.isfinite(rel_l2))
            or (not math.isfinite(cos_sim))
            or max_abs > abs_tol
            or rel_l2 > rel_tol
            or cos_sim < cos_min
        ):
            raise RuntimeError(
                f"Live HF vs QwenHybridTeacher {parity_scope} parity failed (n_layers={n_layers_t}, dtype={teacher_dtype}): "
                f"max_abs={max_abs:.3e} (tol={abs_tol:.3e}), rel_l2={rel_l2:.3e} (tol={rel_tol:.3e}), "
                f"cos_sim={cos_sim:.6f} (min={cos_min:.6f})"
            )
        load_meta.update(
            {
                "verified": True,
                "parity_scope": parity_scope,
                "parity_device": "cpu",
                "probe_tokens": int(probe_ids.numel()),
                "n_layers": n_layers_t,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "rel_l2_diff": rel_l2,
                "cosine_sim": cos_sim,
                "abs_tol_used": abs_tol,
                "rel_tol_used": rel_tol,
                "cos_min_used": cos_min,
            }
        )

    del hf_model, hf_sd, canonical
    gc.collect()
    teacher = teacher_cpu.to(device=device)
    if teacher.cfg.tie_word_embeddings:
        teacher.lm_head.weight = teacher.embed_tokens.weight
    del teacher_cpu
    gc.collect()
    return teacher, tokenizer, load_meta


class DyadicK9AttentionMixerAdapter(nn.Module):
    """Wraps compiled ``PositiveNullAnchorPagedAttentionV70`` to route attention via cleared ``gp73`` Dyadic ``K=9``.

    Honors ``certified_path`` (``_need_cert``) so provenance matches actual executed attention mode (`B20`).
    """

    def __init__(
        self,
        base_mixer: mb70.PositiveNullAnchorPagedAttentionV70,
        dyadic_cfg: gp73.SubquadraticDyadicConfig,
        *,
        certified_path: bool = False,
    ) -> None:
        super().__init__()
        self.base_mixer = base_mixer
        self.certified_path = bool(certified_path)
        dev = base_mixer.q_proj.weight.device
        self.dyadic_attn = gp73.SubquadraticDyadicGroupedPagedAttention(
            num_q_heads=int(base_mixer.num_q_heads),
            num_kv_heads=int(base_mixer.num_kv_heads),
            head_dim=int(base_mixer.head_dim),
            cfg=dyadic_cfg,
            device=dev,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        mode: Optional[str] = None,
        return_trace: bool = False,
        _need_cert: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        _ = mode
        bm = self.base_mixer
        bsz, seqlen, _ = x.shape
        qg = bm.q_proj(x).view(bsz, seqlen, bm.num_q_heads, bm.head_dim * 2)
        q_raw, gate = torch.chunk(qg, 2, dim=-1)
        k_raw = bm.k_proj(x).view(bsz, seqlen, bm.num_kv_heads, bm.head_dim)
        v_raw = bm.v_proj(x).view(bsz, seqlen, bm.num_kv_heads, bm.head_dim)
        q = mb70.apply_partial_rope(bm.q_norm(q_raw), bm.rotary_dim, rope_theta=bm.rope_theta, positions=positions)
        k = mb70.apply_partial_rope(bm.k_norm(k_raw), bm.rotary_dim, rope_theta=bm.rope_theta, positions=positions)
        eff_cert = bool(self.certified_path or bool(_need_cert))
        attn_out, cert = self.dyadic_attn(q, k, v_raw, doc_ids=doc_ids, need_cert=eff_cert, sync_diagnostics=False)
        gated = attn_out.to(dtype=gate.dtype) * torch.sigmoid(gate)
        out = bm.o_proj(gated.reshape(bsz, seqlen, bm.num_q_heads * bm.head_dim))
        if return_trace:
            return out, {"q": q, "k": k_raw, "k_rope": k, "v": v_raw, "gate": gate, "attn_out": attn_out, "out": out, "cert": cert}
        return out, cert


def install_dyadic_k9_attention_inplace(
    student: "ChordV73TiedStudentModel",
    *,
    sink_tokens: int = 4,
    window_size: int = 256,
    page_size: int = 16,
    certified_path: bool = False,
) -> gp73.SubquadraticDyadicConfig:
    """Upgrade every full-attention macroblock boundary mixer to cleared ``gp73`` Dyadic ``K=9``."""
    head_dim = int(student.cfg.attn_head_dim)
    rot_dim = int(student.cfg.rotary_dim)
    if page_size > 9 and head_dim > rot_dim:
        n_inv, n_full = 4, 4
    elif page_size > 9:
        n_inv, n_full = 0, 8
    elif page_size >= 4 and head_dim > rot_dim:
        n_inv, n_full = 1, 1
    else:
        n_inv, n_full = 0, max(0, min(2, page_size - 2))
    dyadic_cfg = gp73.SubquadraticDyadicConfig(
        sink_tokens=int(sink_tokens),
        window_size=int(window_size),
        page_size=int(page_size),
        num_dir_inv=n_inv,
        num_dir_full=n_full,
        use_centered_outlier=True,
        rotary_dim=rot_dim,
    )
    for blk in student.macro_blocks:
        if isinstance(blk.attn.mixer, mb70.PositiveNullAnchorPagedAttentionV70):
            blk.attn.mixer = DyadicK9AttentionMixerAdapter(
                blk.attn.mixer, dyadic_cfg, certified_path=certified_path
            )
    return dyadic_cfg


class ChordV73TiedStudentModel(nn.Module):
    """Memory-lean deployed Chord v7.3 student holding ONLY core macroblocks + ``TiedHeadTailVocabV73``."""

    def __init__(
        self,
        cfg: mb70.ChordV70Config,
        macro_blocks: nn.ModuleList,
        final_norm: nn.Module,
        vocab: Union[vc73.TiedHeadTailVocabV73, nn.Linear],
        *,
        terminal_gain: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if not bool(cfg.tie_word_embeddings):
            raise ValueError("ChordV73TiedStudentModel requires cfg.tie_word_embeddings=True")
        self.cfg = cfg
        self.macro_blocks = macro_blocks
        self.final_norm = final_norm
        self.vocab = vocab
        if terminal_gain is not None:
            self.register_buffer("terminal_gain", terminal_gain.detach().clone())
        else:
            self.terminal_gain: Optional[torch.Tensor] = None

    @classmethod
    def from_compiled_student(
        cls,
        compiled_student: mb70.ChordV70Model,
        vocab: Union[vc73.TiedHeadTailVocabV73, nn.Linear],
        *,
        terminal_gain: Optional[torch.Tensor] = None,
    ) -> "ChordV73TiedStudentModel":
        inst = cls(
            compiled_student.cfg,
            compiled_student.macro_blocks,
            compiled_student.final_norm,
            vocab,
            terminal_gain=terminal_gain,
        )
        compiled_student.embed_tokens = None  # type: ignore[assignment]
        compiled_student.lm_head = None  # type: ignore[assignment]
        return inst

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if isinstance(self.vocab, vc73.TiedHeadTailVocabV73):
            return self.vocab.embed(input_ids)
        return F.embedding(input_ids, self.vocab.weight)

    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        """Compute ``h_final_post_norm [B, T, d]`` with optional gradient checkpointing (0 ``[B, T, V]``)."""
        h = self.embed_input_ids(input_ids)
        for blk in self.macro_blocks:
            if use_checkpoint and torch.is_grad_enabled():
                h = torch_checkpoint(
                    lambda x_in, _b=blk: _b(x_in, doc_ids=doc_ids),
                    h,
                    use_reentrant=False,
                )
            else:
                h = blk(h, doc_ids=doc_ids)
        h_post = self.final_norm(h)
        if self.terminal_gain is not None:
            h_post = h_post * self.terminal_gain.to(device=h_post.device, dtype=h_post.dtype).view(1, 1, -1)
        if attention_mask is not None:
            am = attention_mask.to(device=h_post.device, dtype=torch.bool).unsqueeze(-1)
            h_post = torch.where(am, h_post, torch.zeros_like(h_post))
        return h_post

    def count_parameters(self) -> Dict[str, int]:
        """Exact parameter counts including optional vocab bias (`N1`)."""
        seen: set[int] = set()
        core_p = 0
        for mod in (self.macro_blocks, self.final_norm):
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    core_p += int(p.numel())
        if isinstance(self.vocab, vc73.TiedHeadTailVocabV73):
            vocab_p = int(self.vocab.count_parameters(include_bias=True))
        else:
            vocab_p = sum(int(p.numel()) for p in self.vocab.parameters())
        return {
            "core_params": int(core_p),
            "vocab_params": int(vocab_p),
            "total_params": int(core_p + vocab_p),
        }

    def apply_heal_scope(
        self,
        scope: str,
        *,
        active_macro_indices: Optional[Sequence[int]] = None,
        enable_vocab: bool = False,
    ) -> int:
        """Set ``requires_grad`` and clear stale ``.grad`` on EVERY newly frozen parameter (`B14`)."""
        if scope not in ("all", "ffn_and_norms", "blockwise"):
            raise ValueError(f"Unsupported heal_scope={scope!r}; expected 'all', 'ffn_and_norms', or 'blockwise'")
        for p in self.parameters():
            p.requires_grad_(False)
        if scope == "all":
            for p in self.parameters():
                p.requires_grad_(True)
        elif scope == "ffn_and_norms":
            for name, p in self.named_parameters():
                if any(k in name for k in ("gate_proj", "up_proj", "down_proj", "norm", "ffn")):
                    p.requires_grad_(True)
            for p in self.final_norm.parameters():
                p.requires_grad_(True)
        else:
            n_m = len(self.macro_blocks)
            if active_macro_indices is not None:
                active = {int(i) for i in active_macro_indices}
                if any(i < 0 or i >= n_m for i in active):
                    raise ValueError(f"active_macro_indices={active} out of range [0, {n_m})")
                for idx in active:
                    for p in self.macro_blocks[idx].parameters():
                        p.requires_grad_(True)
            if enable_vocab:
                for p in self.vocab.parameters():
                    p.requires_grad_(True)
            if active_macro_indices is None and not enable_vocab:
                for idx in range(n_m):
                    for p in self.macro_blocks[idx].parameters():
                        p.requires_grad_(True)
            for p in self.final_norm.parameters():
                p.requires_grad_(True)

        # B14: Clear stale gradients on every frozen parameter immediately so 0 frozen grads accumulate!
        for p in self.parameters():
            if not p.requires_grad:
                p.grad = None
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)


def estimate_stage_b1_compile_vram_bytes(
    teacher_cfg: mb70.QwenHybridTeacherConfig,
    student_cfg: mb70.ChordV70Config,
    teacher_dtype: torch.dtype,
    *,
    max_ffn_x_samples: int = 2048,
    offload_teacher_to_cpu: bool = True,
) -> Dict[str, Any]:
    """Analytical worst-case live GPU VRAM during Stage B1 ATG core compile (`B5`).

    With ``offload_teacher_to_cpu=True`` (used on CUDA), BOTH the teacher and the full-vocab
    built student stay in host CPU RAM (0.0 GiB GPU VRAM) while ``compile_atg_transport_v70``
    executes layerwise FP64 OBS / ridge math on ``compute_device=dev`` (~3.5 GiB on 4B << 18 GiB).
    """
    elem_b = int(torch.empty((), dtype=teacher_dtype).element_size())
    t_tot = int(exact_teacher_text_param_count(teacher_cfg)["total_params"])
    s_tot = int(student_cfg.parameter_summary()["total_params"])
    d_t = int(teacher_cfg.hidden_size)
    d_ff_t = int(teacher_cfg.ffn_size)

    teacher_gpu_b = 0 if offload_teacher_to_cpu else t_tot * elem_b
    student_gpu_b = 0 if offload_teacher_to_cpu else s_tot * elem_b
    # Worst-case simultaneously live FP64 OBS certification tensors on active layer (atg_transport_v70.py L6776, L8206):
    # [d_ff, d_ff] Gram/inv + [N_x, d_ff] activations + [d_t, d_ff] weights + factor scratch
    n_x = max(1, int(max_ffn_x_samples))
    obs_fp64_b = (
        3 * d_ff_t * d_ff_t * 8
        + 4 * n_x * d_ff_t * 8
        + 6 * d_t * d_ff_t * 8
        + 6 * d_t * d_t * 8
    )
    cuda_ctx_b = 256 * 1024 * 1024
    total_b = teacher_gpu_b + student_gpu_b + obs_fp64_b + cuda_ctx_b
    return {
        "offload_teacher_to_cpu": bool(offload_teacher_to_cpu),
        "teacher_gpu_gib": float(teacher_gpu_b / (1024.0**3)),
        "student_gpu_gib": float(student_gpu_b / (1024.0**3)),
        "layerwise_fp64_obs_workspace_gib": float(obs_fp64_b / (1024.0**3)),
        "estimated_peak_vram_gib": float(total_b / (1024.0**3)),
    }


def estimate_o6_healing_vram_bytes(student: ChordV73TiedStudentModel, heal_scope: str) -> Dict[str, Any]:
    """Analytical worst-case live VRAM accounting for weights + grads + O6 momentum + staged proposals (`B5`)."""
    weights_b = sum(int(p.numel()) * int(p.element_size()) for p in student.parameters())

    def _core_extra(params: Sequence[nn.Parameter]) -> int:
        # grad (elem_b) + FP32 momentum (4 B) + staged BF16/FP32 proposal & scratch (~6 B)
        return sum(int(p.numel()) * (int(p.element_size()) + 10) for p in params)

    def _vocab_extra(params: Sequence[nn.Parameter]) -> int:
        # grad (elem_b) + FP32 momentum (4 B); rowwise update is chunked in-place!
        return sum(int(p.numel()) * (int(p.element_size()) + 4) for p in params)

    core_all = list(student.macro_blocks.parameters()) + list(student.final_norm.parameters())
    vocab_all = list(student.vocab.parameters())
    if heal_scope == "all":
        n_train = sum(int(p.numel()) for p in student.parameters())
        opt_extra_b = _core_extra(core_all) + _vocab_extra(vocab_all)
    elif heal_scope == "ffn_and_norms":
        ffn_ps = [
            p
            for name, p in student.named_parameters()
            if any(k in name for k in ("gate_proj", "up_proj", "down_proj", "norm", "ffn"))
        ]
        n_train = sum(int(p.numel()) for p in ffn_ps)
        opt_extra_b = _core_extra(ffn_ps)
    else:
        # Blockwise: max(single macroblock + final_norm, tied vocab + final_norm)
        fn_ps = list(student.final_norm.parameters())
        fn_n = sum(int(p.numel()) for p in fn_ps)
        fn_extra = _core_extra(fn_ps)
        max_blk_n = max((sum(int(p.numel()) for p in blk.parameters()) for blk in student.macro_blocks), default=0)
        max_blk_extra = max((_core_extra(list(blk.parameters())) for blk in student.macro_blocks), default=0)
        core_stage_extra = max_blk_extra + fn_extra
        vocab_stage_extra = _vocab_extra(vocab_all) + fn_extra
        vocab_n = sum(int(p.numel()) for p in vocab_all)
        n_train = max(max_blk_n + fn_n, vocab_n + fn_n)
        opt_extra_b = max(core_stage_extra, vocab_stage_extra)

    act_overhead_b = 512 * 1024 * 1024  # ~0.5 GiB gradient-checkpointed activations + chunk buffers
    total_b = weights_b + opt_extra_b + act_overhead_b
    return {
        "heal_scope": heal_scope,
        "weights_gib": float(weights_b / (1024.0**3)),
        "max_stage_trainable_params": int(n_train),
        "opt_grad_state_gib": float(opt_extra_b / (1024.0**3)),
        "estimated_peak_vram_gib": float(total_b / (1024.0**3)),
    }


@torch.no_grad()
def forward_teacher_backbone_h_post(
    teacher: mb70.QwenHybridTeacher,
    input_ids: torch.Tensor,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute teacher ``h_final_post_norm`` directly without materializing ``[B, T, V]`` logits."""
    h = teacher.embed_tokens(input_ids)
    for blk in teacher.macro_blocks:
        h = blk(h, doc_ids=doc_ids)
    h_post = teacher.final_norm(h)
    if attention_mask is not None:
        am = attention_mask.to(device=h_post.device, dtype=torch.bool).unsqueeze(-1)
        h_post = torch.where(am, h_post, torch.zeros_like(h_post))
    return h_post


# =============================================================================
# 2. Unified Zero-[M, V] Differentiable Lump-Tail KL (Closes B6-B12!)
# =============================================================================


@dataclass(frozen=True)
class CachedTopKBatchV73:
    """Compact pinned-CPU cached top-K teacher targets + exact pre-quantization FP64 tail mass."""

    input_ids: torch.Tensor  # [B, T] int64
    doc_ids: torch.Tensor  # [B, T] int64
    topk_ids: torch.Tensor  # [B, T-1, K] int32
    topk_logp: torch.Tensor  # [B, T-1, K] float16/bfloat16/float32
    tail_prob: torch.Tensor  # [B, T-1] float32 (exact pre-quantization 1 - sum_k p_k >= 0)
    valid_mask: torch.Tensor  # [B, T-1] bool


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    stack = contextlib.ExitStack()
    if hasattr(torch, "autocast"):
        stack.enter_context(torch.autocast(device_type="cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.autocast(device_type="cuda", enabled=False))
    return stack


def _encode_text_ids(tokenizer: Any, text: str) -> List[int]:
    try:
        raw = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        raw = tokenizer.encode(text)
    ids = raw.ids if hasattr(raw, "ids") else raw
    if not isinstance(ids, (list, tuple)) or len(ids) == 0:
        raise ValueError(f"Tokenizer returned empty encoding for {text!r}")
    return [int(x) for x in ids]


def _resolve_think_tag_ids(tokenizer: Any) -> Tuple[Optional[int], Optional[int]]:
    """Strictly resolve single-token non-negative IDs for ``<think>`` & ``</think>`` (`B17`)."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    s_enc: Optional[List[int]] = None
    e_enc: Optional[List[int]] = None
    try:
        s_enc = _encode_text_ids(tokenizer, "<think>")
        e_enc = _encode_text_ids(tokenizer, "</think>")
    except (TypeError, ValueError):
        s_enc, e_enc = None, None

    if callable(conv):
        s_id = conv("<think>")
        e_id = conv("</think>")
        if (
            isinstance(s_id, int)
            and not isinstance(s_id, bool)
            and isinstance(e_id, int)
            and not isinstance(e_id, bool)
            and s_id >= 0
            and e_id >= 0
            and s_id != e_id
            and s_id != unk_id
            and e_id != unk_id
        ):
            # B17: Reject if tokenizer.encode splits the tag into multiple tokens!
            if s_enc is not None and len(s_enc) != 1:
                return None, None
            if e_enc is not None and len(e_enc) != 1:
                return None, None
            if s_enc is not None and s_enc[0] != s_id:
                return None, None
            if e_enc is not None and e_enc[0] != e_id:
                return None, None
            return int(s_id), int(e_id)

    if (
        s_enc is not None
        and e_enc is not None
        and len(s_enc) == 1
        and len(e_enc) == 1
        and s_enc[0] >= 0
        and e_enc[0] >= 0
        and s_enc[0] != e_enc[0]
        and s_enc[0] != unk_id
        and e_enc[0] != unk_id
    ):
        return int(s_enc[0]), int(e_enc[0])
    return None, None


def _head_vocab_size(head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor]) -> int:
    if isinstance(head, vc73.TiedHeadTailVocabV73):
        return int(head.vocab_size)
    if isinstance(head, nn.Linear):
        return int(head.weight.shape[0])
    if isinstance(head, torch.Tensor) and head.ndim == 2:
        return int(head.shape[0])
    raise TypeError(f"Unsupported head type {type(head).__name__}")


def _effective_vocab_chunk(vocab_size: int, requested_chunk: int) -> int:
    """Guarantee strict ``chunk < vocab_size`` whenever ``vocab_size >= 2`` so ``[M, V]`` NEVER allocates (`B12`)."""
    if requested_chunk < 1:
        raise ValueError(f"vocab_chunk_size must be >= 1, got {requested_chunk}")
    if vocab_size <= 1:
        return 1
    if requested_chunk >= vocab_size:
        return max(1, vocab_size // 2)
    return int(requested_chunk)


def _extract_head_params(
    head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor]
) -> Tuple[str, Tuple[str, ...], Tuple[torch.Tensor, ...]]:
    if isinstance(head, vc73.TiedHeadTailVocabV73):
        names: List[str] = []
        plist: List[torch.Tensor] = []
        if head.v_head > 0:
            names.append("e_head")
            plist.append(head.e_head)
        if head.v_tail > 0 and head.r_mid > 0:
            names.append("b_tail")
            plist.append(head.b_tail)
        if head.v_mid > 0 and head.r_mid > 0:
            names.append("u_mid")
            plist.append(head.u_mid)
        if head.v_far > 0 and head.r_far > 0:
            names.append("u_far")
            plist.append(head.u_far)
        if head.bias is not None:
            names.append("bias")
            plist.append(head.bias)
        return "tied", tuple(names), tuple(plist)
    if isinstance(head, nn.Linear):
        if head.bias is not None:
            return "linear", ("weight", "bias"), (head.weight, head.bias)
        return "linear", ("weight",), (head.weight,)
    if isinstance(head, torch.Tensor) and head.ndim == 2:
        return "tensor", ("weight",), (head,)
    raise TypeError(f"Unsupported head type {type(head).__name__}; expected TiedHeadTailVocabV73, nn.Linear, or 2D Tensor")


def _iter_head_chunks_with_packed_spans(
    head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor],
    h_2d: torch.Tensor,
    vocab_chunk_size: int,
) -> Iterator[Tuple[str, int, int, torch.Tensor, torch.Tensor]]:
    """Yield ``(tier, p0, p1, orig_ids [c], logits_f64 [M, c])`` covering EVERY tier & rank (incl. ``r=0``!).

    Strict ``c <= eff_chunk < V`` (for ``V >= 2``) ensures ZERO ``[M, V]`` allocations (`B6`, `B8`, `B12`).
    """
    dev = h_2d.device
    v_sz = _head_vocab_size(head)
    eff_c = _effective_vocab_chunk(v_sz, vocab_chunk_size)

    if isinstance(head, vc73.TiedHeadTailVocabV73):
        h_in = h_2d.detach().to(dtype=head.param_dtype)
        bias_d = None if head.bias is None else head.bias.detach()
        if head.v_head > 0:
            eh_d = head.e_head.detach()
            for c0 in range(0, head.v_head, eff_c):
                c1 = min(head.v_head, c0 + eff_c)
                ids_c = head.perm[c0:c1]
                z_c = F.linear(h_in, eh_d[c0:c1])
                if bias_d is not None:
                    z_c = z_c + bias_d.index_select(0, ids_c).to(dtype=z_c.dtype).unsqueeze(0)
                yield "head", c0, c1, ids_c, z_c.to(dtype=torch.float64)
        if head.v_tail > 0:
            q_mid = F.linear(h_in, head.b_tail.detach().transpose(0, 1)) if head.r_mid > 0 else None
            if head.v_mid > 0:
                um_d = head.u_mid.detach() if head.r_mid > 0 else None
                base_m = head.v_head
                for c0 in range(0, head.v_mid, eff_c):
                    c1 = min(head.v_mid, c0 + eff_c)
                    ids_c = head.perm[base_m + c0 : base_m + c1]
                    z_c = (
                        F.linear(q_mid, um_d[c0:c1])
                        if (q_mid is not None and um_d is not None)
                        else torch.zeros((h_in.shape[0], c1 - c0), device=dev, dtype=h_in.dtype)
                    )
                    if bias_d is not None:
                        z_c = z_c + bias_d.index_select(0, ids_c).to(dtype=z_c.dtype).unsqueeze(0)
                    yield "mid", base_m + c0, base_m + c1, ids_c, z_c.to(dtype=torch.float64)
            if head.v_far > 0:
                q_far = q_mid[:, : head.r_far] if (q_mid is not None and head.r_far > 0) else None
                uf_d = head.u_far.detach() if (q_far is not None) else None
                base_f = head.v_head + head.v_mid
                for c0 in range(0, head.v_far, eff_c):
                    c1 = min(head.v_far, c0 + eff_c)
                    ids_c = head.perm[base_f + c0 : base_f + c1]
                    z_c = (
                        F.linear(q_far, uf_d[c0:c1])
                        if (q_far is not None and uf_d is not None)
                        else torch.zeros((h_in.shape[0], c1 - c0), device=dev, dtype=h_in.dtype)
                    )
                    if bias_d is not None:
                        z_c = z_c + bias_d.index_select(0, ids_c).to(dtype=z_c.dtype).unsqueeze(0)
                    yield "far", base_f + c0, base_f + c1, ids_c, z_c.to(dtype=torch.float64)
        return

    w_d = head.weight.detach() if isinstance(head, nn.Linear) else head.detach()
    b_d = head.bias.detach() if (isinstance(head, nn.Linear) and head.bias is not None) else None
    h_in = h_2d.detach().to(dtype=w_d.dtype)
    for v0 in range(0, v_sz, eff_c):
        v1 = min(v_sz, v0 + eff_c)
        ids_c = torch.arange(v0, v1, device=dev, dtype=torch.int64)
        z_c = F.linear(h_in, w_d[v0:v1])
        if b_d is not None:
            z_c = z_c + b_d[v0:v1].to(dtype=z_c.dtype).unsqueeze(0)
        yield "linear", v0, v1, ids_c, z_c.to(dtype=torch.float64)


def _chunk_topk_membership(
    head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor],
    ic_raw: torch.Tensor,  # [M, K] int view (never materialized as [M, K] copy!)
    lpt_raw: Optional[torch.Tensor],  # [M, K] teacher logp view or None
    tot_p: Optional[torch.Tensor],  # [M] float64 normalizing denominator or None
    vc: torch.Tensor,  # [M] bool active-row mask
    p0: int,
    p1: int,
    k_blk: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Map selected top-K IDs into packed chunk ``[p0, p1)`` strictly in ``O(M * (p1-p0) + M * k_blk)`` (`B10`–`B12`).

    Returns ``(is_sel_c [M, c], pt_c [M, c] | None, dup_row_c [M] bool)`` with ZERO ``[M, K]`` or ``[M, V]`` allocs!
    """
    m_rows, k_len = int(ic_raw.shape[0]), int(ic_raw.shape[1])
    v_sz = _head_vocab_size(head)
    c_len = p1 - p0
    dev = ic_raw.device
    is_tied = isinstance(head, vc73.TiedHeadTailVocabV73)
    inv_perm = head.inv_perm if is_tied else None
    vc_col = vc.unsqueeze(-1)

    sel_cnt = torch.zeros((m_rows, c_len), device=dev, dtype=torch.int32)
    pt_c = torch.zeros((m_rows, c_len), device=dev, dtype=torch.float64) if (lpt_raw is not None and tot_p is not None) else None
    for k0 in range(0, k_len, k_blk):
        k1 = min(k_len, k0 + k_blk)
        cur_k = k1 - k0
        ic_slice = ic_raw[:, k0:k1].detach().to(device=dev, dtype=torch.int64)
        in_rng = (ic_slice >= 0) & (ic_slice < v_sz)
        valid_entry = vc_col & in_rng
        ic_safe_b = torch.where(valid_entry, ic_slice, torch.zeros_like(ic_slice))
        pos_b = inv_perm.index_select(0, ic_safe_b.reshape(-1)).reshape(m_rows, cur_k) if inv_perm is not None else ic_safe_b
        in_c = valid_entry & (pos_b >= p0) & (pos_b < p1)
        col_c = (pos_b - p0).clamp(0, c_len - 1)
        sel_cnt.scatter_add_(1, col_c, in_c.to(dtype=torch.int32))
        if pt_c is not None and lpt_raw is not None and tot_p is not None:
            lpt_b = lpt_raw[:, k0:k1].detach().to(device=dev, dtype=torch.float64)
            lpt_clean = torch.where(in_c & torch.isfinite(lpt_b), lpt_b, torch.zeros_like(lpt_b))
            pt_b = torch.where(in_c, torch.exp(lpt_clean.clamp(max=0.0)) / tot_p.unsqueeze(-1), torch.zeros_like(lpt_clean))
            pt_c.scatter_add_(1, col_c, pt_b)
    dup_row_c = (sel_cnt > 1).any(dim=-1)
    return sel_cnt > 0, pt_c, dup_row_c


class _ChunkedLumpTailKLFn(torch.autograd.Function):
    """Unified zero-``[M, V]``, zero-``[M, K]``, zero-``[M, K, d]`` differentiable Lump-Tail KL (`B6`–`B12`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_c: torch.Tensor,
        ic_raw: torch.Tensor,
        lpt_raw: torch.Tensor,
        tot_p: torch.Tensor,
        ptail_norm: torch.Tensor,
        vc: torch.Tensor,
        inv_temp: float,
        eff_chunk: int,
        head_obj: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor],
        param_names: Tuple[str, ...],
        *head_params: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m_rows = int(h_c.shape[0])
        dev = h_c.device
        k_blk = min(eff_chunk, 256)
        neg_inf = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
        zeros_m = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
        ones_m = torch.ones((m_rows,), device=dev, dtype=torch.float64)

        with torch.no_grad(), _no_autocast_ctx():
            # Pass 1: exact online centered log-sum-exp for BOTH all tokens AND excluded tail (~is_sel_c)!
            max_all = torch.full((m_rows,), float("-inf"), device=dev, dtype=torch.float64)
            sum_all = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
            max_excl = torch.full((m_rows,), float("-inf"), device=dev, dtype=torch.float64)
            sum_excl = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
            has_dup_row = torch.zeros((m_rows,), device=dev, dtype=torch.bool)

            for _tier, p0, p1, _ids_c, z_c in _iter_head_chunks_with_packed_spans(head_obj, h_c, eff_chunk):
                is_sel_c, _, dup_c = _chunk_topk_membership(head_obj, ic_raw, None, None, vc, p0, p1, k_blk)
                has_dup_row = has_dup_row | dup_c
                cm = z_c.amax(dim=-1)
                nm = torch.maximum(max_all, cm)
                d_prev = (max_all - nm) * inv_temp
                d_cur = (z_c - nm.unsqueeze(-1)) * inv_temp
                sum_all = sum_all * torch.exp(d_prev.clamp(max=0.0)) + torch.exp(d_cur.clamp(max=0.0)).sum(
                    dim=-1, dtype=torch.float64
                )
                max_all = nm

                excl_c = ~is_sel_c
                z_ex = torch.where(excl_c, z_c, neg_inf)
                cm_ex = z_ex.amax(dim=-1)
                nm_ex = torch.maximum(max_excl, cm_ex)
                nm_ex_fin = torch.isfinite(nm_ex)
                prev_ex_fin = torch.isfinite(max_excl) & nm_ex_fin
                d_prev_ex = torch.where(prev_ex_fin, (max_excl - nm_ex) * inv_temp, neg_inf)
                d_cur_ex = torch.where(excl_c & nm_ex_fin.unsqueeze(-1), (z_c - nm_ex.unsqueeze(-1)) * inv_temp, neg_inf)
                sum_excl = sum_excl * torch.exp(d_prev_ex.clamp(max=0.0)) + torch.exp(d_cur_ex.clamp(max=0.0)).sum(
                    dim=-1, dtype=torch.float64
                )
                max_excl = nm_ex

            log_sum_all = torch.log(sum_all.clamp_min(1e-300))
            has_excl = torch.isfinite(max_excl) & (sum_excl > 0.0)
            log_sum_excl = torch.where(has_excl, torch.log(sum_excl.clamp_min(1e-300)), zeros_m)
            vc_eff = vc & (~has_dup_row)

            # Pass 2: exact Lump-Tail KL forward using IDENTICAL F.linear logits (0 [M, K] or [M, V]!)
            kl_row = torch.zeros((m_rows,), device=dev, dtype=torch.float64)
            for _tier, p0, p1, _ids_c, z_c in _iter_head_chunks_with_packed_spans(head_obj, h_c, eff_chunk):
                _sel_c, pt_c, _ = _chunk_topk_membership(head_obj, ic_raw, lpt_raw, tot_p, vc_eff, p0, p1, k_blk)
                assert pt_c is not None
                log_q_c = ((z_c - max_all.unsqueeze(-1)) * inv_temp) - log_sum_all.unsqueeze(-1)
                pos_pt = pt_c > 0.0
                lpt_c = torch.log(torch.where(pos_pt, pt_c, torch.ones_like(pt_c)))
                kl_row = kl_row + torch.where(pos_pt, pt_c * (lpt_c - log_q_c), torch.zeros_like(pt_c)).sum(
                    dim=-1, dtype=torch.float64
                )

            log_q_tail = torch.where(
                has_excl, ((max_excl - max_all) * inv_temp) + log_sum_excl - log_sum_all, zeros_m
            )
            has_tail = (ptail_norm > 0.0) & has_excl
            ptail_safe = torch.where(has_tail, ptail_norm, ones_m)
            kl_tail = torch.where(has_tail, ptail_norm * (torch.log(ptail_safe) - log_q_tail), zeros_m)
            kl_row = torch.where(vc_eff, kl_row + kl_tail, zeros_m)

        ctx.inv_temp = float(inv_temp)
        ctx.eff_chunk = int(eff_chunk)
        ctx.k_blk = int(k_blk)
        ctx.head_obj = head_obj
        ctx.param_names = param_names
        ctx.save_for_backward(
            h_c, ic_raw, lpt_raw, tot_p, ptail_norm, vc_eff, max_all, log_sum_all, max_excl, log_sum_excl, has_excl, *head_params
        )
        ctx.mark_non_differentiable(has_dup_row)
        return kl_row, has_dup_row

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_kl_row: Optional[torch.Tensor],
        grad_has_dup: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        _ = grad_has_dup
        saved = ctx.saved_tensors
        h_c, ic_raw, lpt_raw, tot_p, ptail_norm, vc_eff, max_all, log_sum_all, max_excl, log_sum_excl, has_excl = saved[:11]
        head_params = saved[11:]
        param_names: Tuple[str, ...] = ctx.param_names
        n_params = len(head_params)
        if grad_kl_row is None:
            return (None, None, None, None, None, None, None, None, None, None, *([None] * n_params))

        need_h = bool(ctx.needs_input_grad[0])
        need_map = {name: bool(ctx.needs_input_grad[10 + i]) for i, name in enumerate(param_names)}
        if not need_h and not any(need_map.values()):
            return (None, None, None, None, None, None, None, None, None, None, *([None] * n_params))

        inv_temp = ctx.inv_temp
        eff_chunk = ctx.eff_chunk
        k_blk = ctx.k_blk
        head_obj = ctx.head_obj
        dev = h_c.device
        m_rows = int(h_c.shape[0])
        d_m = int(h_c.shape[1])

        neg_inf = torch.full((), float("-inf"), device=dev, dtype=torch.float64)
        g_scale = torch.where(
            vc_eff, grad_kl_row.detach().to(dtype=torch.float64) * inv_temp, torch.zeros((m_rows,), device=dev, dtype=torch.float64)
        )
        grad_h_f64 = torch.zeros((m_rows, d_m), device=dev, dtype=torch.float64) if need_h else None

        grad_map: Dict[str, Optional[torch.Tensor]] = {}
        for name, p in zip(param_names, head_params):
            if not need_map[name]:
                grad_map[name] = None
            elif name in ("b_tail", "bias"):
                grad_map[name] = torch.zeros(p.shape, device=dev, dtype=torch.float64)
            else:
                grad_map[name] = torch.zeros(p.shape, device=dev, dtype=p.dtype)

        with torch.no_grad(), _no_autocast_ctx():
            if isinstance(head_obj, vc73.TiedHeadTailVocabV73):
                h_in_f = h_c.detach().to(dtype=head_obj.param_dtype)
                h_in_64 = h_in_f.to(dtype=torch.float64)
                has_tail_proj = head_obj.v_tail > 0 and head_obj.r_mid > 0
                bt_d = head_obj.b_tail.detach() if has_tail_proj else None
                bt_64 = bt_d.to(dtype=torch.float64) if bt_d is not None else None
                q_mid_f = F.linear(h_in_f, bt_d.transpose(0, 1)) if bt_d is not None else None
                q_mid_64 = q_mid_f.to(dtype=torch.float64) if q_mid_f is not None else None
                q_far_64 = q_mid_64[:, : head_obj.r_far] if (q_mid_64 is not None and head_obj.r_far > 0) else None

                if head_obj.v_head > 0:
                    w_ref = head_obj.e_head.detach()[0].to(dtype=torch.float64)
                elif head_obj.v_mid > 0 and has_tail_proj and bt_64 is not None:
                    w_ref = head_obj.u_mid.detach()[0].to(dtype=torch.float64) @ bt_64.transpose(0, 1)
                elif head_obj.v_far > 0 and has_tail_proj and head_obj.r_far > 0 and bt_64 is not None:
                    w_ref = head_obj.u_far.detach()[0].to(dtype=torch.float64) @ bt_64[:, : head_obj.r_far].transpose(0, 1)
                else:
                    w_ref = torch.zeros((d_m,), device=dev, dtype=torch.float64)

                u_ref_mid = (
                    head_obj.u_mid.detach()[0].to(dtype=torch.float64)
                    if (head_obj.v_mid > 0 and has_tail_proj)
                    else None
                )
                u_ref_far = (
                    head_obj.u_far.detach()[0].to(dtype=torch.float64)
                    if (head_obj.v_far > 0 and has_tail_proj and head_obj.r_far > 0)
                    else None
                )

                need_tail_q = has_tail_proj and (need_h or need_map.get("b_tail", False))
                grad_q_mid_shift = torch.zeros((m_rows, head_obj.r_mid), device=dev, dtype=torch.float64) if need_tail_q else None
                sum_gz_mid = torch.zeros((m_rows,), device=dev, dtype=torch.float64) if need_tail_q else None
                sum_gz_far = torch.zeros((m_rows,), device=dev, dtype=torch.float64) if need_tail_q else None

                eh_d = head_obj.e_head.detach() if head_obj.v_head > 0 else None
                um_d = head_obj.u_mid.detach() if (head_obj.v_mid > 0 and has_tail_proj) else None
                uf_d = head_obj.u_far.detach() if (head_obj.v_far > 0 and has_tail_proj and head_obj.r_far > 0) else None
                g_eh = grad_map.get("e_head")
                g_um = grad_map.get("u_mid")
                g_uf = grad_map.get("u_far")
                g_bias = grad_map.get("bias")

                for tier, p0, p1, ids_c, z_c in _iter_head_chunks_with_packed_spans(head_obj, h_c, eff_chunk):
                    is_sel_c, pt_c, _ = _chunk_topk_membership(head_obj, ic_raw, lpt_raw, tot_p, vc_eff, p0, p1, k_blk)
                    assert pt_c is not None
                    q_all_c = torch.exp((((z_c - max_all.unsqueeze(-1)) * inv_temp) - log_sum_all.unsqueeze(-1)).clamp(max=0.0))
                    excl_c = (~is_sel_c) & has_excl.unsqueeze(-1)
                    d_ex_c = torch.where(excl_c, ((z_c - max_excl.unsqueeze(-1)) * inv_temp) - log_sum_excl.unsqueeze(-1), neg_inf)
                    q_excl_c = torch.where(excl_c, torch.exp(d_ex_c.clamp(max=0.0)), torch.zeros_like(z_c))
                    target_c = torch.where(is_sel_c, pt_c, ptail_norm.unsqueeze(-1) * q_excl_c)
                    g_z_c = g_scale.unsqueeze(-1) * (q_all_c - target_c)

                    if g_bias is not None:
                        g_bias.index_add_(0, ids_c, g_z_c.sum(dim=0, dtype=torch.float64))

                    if tier == "head" and eh_d is not None:
                        eh_c = eh_d[p0:p1]
                        if grad_h_f64 is not None:
                            grad_h_f64 = grad_h_f64 + (g_z_c @ (eh_c.to(dtype=torch.float64) - w_ref.unsqueeze(0)))
                        if g_eh is not None:
                            g_eh[p0:p1] = (g_z_c.transpose(0, 1) @ h_in_64).to(dtype=g_eh.dtype)
                    elif tier == "mid":
                        if um_d is not None and u_ref_mid is not None:
                            c0, c1 = p0 - head_obj.v_head, p1 - head_obj.v_head
                            um_c = um_d[c0:c1]
                            if grad_q_mid_shift is not None and sum_gz_mid is not None:
                                grad_q_mid_shift = grad_q_mid_shift + (g_z_c @ (um_c.to(dtype=torch.float64) - u_ref_mid.unsqueeze(0)))
                                sum_gz_mid = sum_gz_mid + g_z_c.sum(dim=-1, dtype=torch.float64)
                            if g_um is not None and q_mid_64 is not None:
                                g_um[c0:c1] = (g_z_c.transpose(0, 1) @ q_mid_64).to(dtype=g_um.dtype)
                        elif grad_h_f64 is not None:
                            grad_h_f64 = grad_h_f64 - g_z_c.sum(dim=-1, dtype=torch.float64).unsqueeze(-1) * w_ref.unsqueeze(0)
                    elif tier == "far":
                        if uf_d is not None and u_ref_far is not None:
                            base_f = head_obj.v_head + head_obj.v_mid
                            c0, c1 = p0 - base_f, p1 - base_f
                            uf_c = uf_d[c0:c1]
                            if grad_q_mid_shift is not None and sum_gz_far is not None:
                                grad_q_mid_shift[:, : head_obj.r_far] = grad_q_mid_shift[:, : head_obj.r_far] + (
                                    g_z_c @ (uf_c.to(dtype=torch.float64) - u_ref_far.unsqueeze(0))
                                )
                                sum_gz_far = sum_gz_far + g_z_c.sum(dim=-1, dtype=torch.float64)
                            if g_uf is not None and q_far_64 is not None:
                                g_uf[c0:c1] = (g_z_c.transpose(0, 1) @ q_far_64).to(dtype=g_uf.dtype)
                        elif grad_h_f64 is not None:
                            grad_h_f64 = grad_h_f64 - g_z_c.sum(dim=-1, dtype=torch.float64).unsqueeze(-1) * w_ref.unsqueeze(0)

                if grad_q_mid_shift is not None and bt_64 is not None:
                    if grad_h_f64 is not None:
                        grad_h_f64 = grad_h_f64 + (grad_q_mid_shift @ bt_64.transpose(0, 1))
                        if u_ref_mid is not None and sum_gz_mid is not None:
                            w_mid_ref = u_ref_mid @ bt_64.transpose(0, 1)
                            grad_h_f64 = grad_h_f64 + sum_gz_mid.unsqueeze(-1) * (w_mid_ref - w_ref).unsqueeze(0)
                        if u_ref_far is not None and sum_gz_far is not None:
                            w_far_ref = u_ref_far @ bt_64[:, : head_obj.r_far].transpose(0, 1)
                            grad_h_f64 = grad_h_f64 + sum_gz_far.unsqueeze(-1) * (w_far_ref - w_ref).unsqueeze(0)
                    g_bt = grad_map.get("b_tail")
                    if g_bt is not None:
                        gq_unshifted = grad_q_mid_shift.clone()
                        if u_ref_mid is not None and sum_gz_mid is not None:
                            gq_unshifted = gq_unshifted + sum_gz_mid.unsqueeze(-1) * u_ref_mid.unsqueeze(0)
                        if u_ref_far is not None and sum_gz_far is not None:
                            gq_unshifted[:, : head_obj.r_far] = gq_unshifted[:, : head_obj.r_far] + (
                                sum_gz_far.unsqueeze(-1) * u_ref_far.unsqueeze(0)
                            )
                        g_bt.add_(h_in_64.transpose(0, 1) @ gq_unshifted)
            else:
                w_d = head_obj.weight.detach() if isinstance(head_obj, nn.Linear) else head_obj.detach()
                h_in_f = h_c.detach().to(dtype=w_d.dtype)
                h_in_64 = h_in_f.to(dtype=torch.float64)
                w_ref = w_d[0].to(dtype=torch.float64)
                g_w = grad_map.get("weight")
                g_b = grad_map.get("bias")

                for _tier, p0, p1, _ids_c, z_c in _iter_head_chunks_with_packed_spans(head_obj, h_c, eff_chunk):
                    is_sel_c, pt_c, _ = _chunk_topk_membership(head_obj, ic_raw, lpt_raw, tot_p, vc_eff, p0, p1, k_blk)
                    assert pt_c is not None
                    q_all_c = torch.exp((((z_c - max_all.unsqueeze(-1)) * inv_temp) - log_sum_all.unsqueeze(-1)).clamp(max=0.0))
                    excl_c = (~is_sel_c) & has_excl.unsqueeze(-1)
                    d_ex_c = torch.where(excl_c, ((z_c - max_excl.unsqueeze(-1)) * inv_temp) - log_sum_excl.unsqueeze(-1), neg_inf)
                    q_excl_c = torch.where(excl_c, torch.exp(d_ex_c.clamp(max=0.0)), torch.zeros_like(z_c))
                    target_c = torch.where(is_sel_c, pt_c, ptail_norm.unsqueeze(-1) * q_excl_c)
                    g_z_c = g_scale.unsqueeze(-1) * (q_all_c - target_c)

                    if grad_h_f64 is not None:
                        grad_h_f64 = grad_h_f64 + (g_z_c @ (w_d[p0:p1].to(dtype=torch.float64) - w_ref.unsqueeze(0)))
                    if g_w is not None:
                        g_w[p0:p1] = (g_z_c.transpose(0, 1) @ h_in_64).to(dtype=g_w.dtype)
                    if g_b is not None:
                        g_b[p0:p1] = g_z_c.sum(dim=0, dtype=torch.float64)

        out_h = None if grad_h_f64 is None else grad_h_f64.to(dtype=h_c.dtype)
        out_ps = tuple(
            None if grad_map[name] is None else grad_map[name].to(dtype=p.dtype)  # type: ignore[union-attr]
            for name, p in zip(param_names, head_params)
        )
        return (out_h, None, None, None, None, None, None, None, None, None, *out_ps)


def cached_topk_tail_kl_loss(
    student_head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor],
    h_student: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logp_teacher: torch.Tensor,
    tail_prob_teacher: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 128,
    check_cache_values: Optional[bool] = None,
) -> torch.Tensor:
    """Exact differentiable Lump-Tail KL divergence over cached top-K + exact residual tail mass (`B6`–`B12`)."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be positive finite float, got {temperature!r}")
    inv_temp = 1.0 / float(temperature)
    if not math.isfinite(inv_temp) or inv_temp <= 0.0:
        raise ValueError(f"1/temperature overflowed for temperature={temperature!r}")
    if vocab_chunk_size < 1 or tok_chunk_size < 1:
        raise ValueError("vocab_chunk_size and tok_chunk_size must be >= 1")
    if topk_ids.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise TypeError(f"topk_ids must have an integer dtype (not bool/float), got {topk_ids.dtype}")

    v_sz = _head_vocab_size(student_head)
    d_m = int(h_student.shape[-1])
    k_len = int(topk_ids.shape[-1])
    if k_len < 1 or k_len > v_sz:
        raise ValueError(f"topk_ids last dim K={k_len} must satisfy 1 <= K <= V={v_sz}")
    if tuple(h_student.shape[:-1]) != tuple(topk_ids.shape[:-1]):
        raise ValueError(f"Leading shape mismatch: h_student={tuple(h_student.shape[:-1])} vs topk_ids={tuple(topk_ids.shape[:-1])}")
    if tuple(topk_logp_teacher.shape) != tuple(topk_ids.shape):
        raise ValueError(f"topk_logp_teacher shape {tuple(topk_logp_teacher.shape)} != topk_ids {tuple(topk_ids.shape)}")
    if tuple(tail_prob_teacher.shape) != tuple(topk_ids.shape[:-1]):
        raise ValueError(f"tail_prob_teacher shape {tuple(tail_prob_teacher.shape)} != {tuple(topk_ids.shape[:-1])}")

    h_flat = h_student.reshape(-1, d_m)
    ids_flat = topk_ids.reshape(-1, k_len)
    lp_t_flat = topk_logp_teacher.reshape(-1, k_len)
    tail_t_flat = tail_prob_teacher.reshape(-1)
    m_tot = int(h_flat.shape[0])
    dev = h_flat.device
    if valid_mask is not None:
        if tuple(valid_mask.shape) != tuple(topk_ids.shape[:-1]):
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != {tuple(topk_ids.shape[:-1])}")
        val_flat = valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
    else:
        val_flat = torch.ones((m_tot,), device=dev, dtype=torch.bool)

    eff_chunk = _effective_vocab_chunk(v_sz, vocab_chunk_size)
    k_blk = min(eff_chunk, 256)
    _, head_pnames, head_params = _extract_head_params(student_head)
    do_host_check = (dev.type == "cpu") if check_cache_values is None else bool(check_cache_values)

    kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    n_valid = val_flat.to(dtype=torch.float64).sum(dtype=torch.float64)

    for t0 in range(0, m_tot, tok_chunk_size):
        t1 = min(m_tot, t0 + tok_chunk_size)
        m_c = t1 - t0
        vc = val_flat[t0:t1]
        vc_col = vc.unsqueeze(-1)

        # B10 + B12: Sanitize h & compute bounds/fin/tot_p strictly in k_blk < V tiles (ZERO [M, K] alloc!)
        hc = torch.where(vc_col, h_flat[t0:t1], torch.zeros_like(h_flat[t0:t1]))
        ic_view = ids_flat[t0:t1]
        lpt_view = lp_t_flat[t0:t1]
        ptail_raw = tail_t_flat[t0:t1].detach().to(device=dev, dtype=torch.float64)
        ptail_safe = torch.where(vc, ptail_raw, torch.zeros_like(ptail_raw))

        bounds_row = torch.ones((m_c,), device=dev, dtype=torch.bool)
        fin_row = torch.isfinite(ptail_safe) & (ptail_safe >= -1e-7) & (ptail_safe <= 1.0 + 1e-7)
        pt_sum_row = torch.zeros((m_c,), device=dev, dtype=torch.float64)
        for k0 in range(0, k_len, k_blk):
            k1 = min(k_len, k0 + k_blk)
            ic_b = ic_view[:, k0:k1].detach().to(device=dev, dtype=torch.int64)
            lpt_b = lpt_view[:, k0:k1].detach().to(device=dev, dtype=torch.float64)
            bounds_row = bounds_row & torch.where(vc_col, (ic_b >= 0) & (ic_b < v_sz), torch.ones_like(ic_b, dtype=torch.bool)).all(dim=-1)
            fin_row = fin_row & torch.where(vc_col, torch.isfinite(lpt_b), torch.ones_like(lpt_b, dtype=torch.bool)).all(dim=-1)
            lpt_clean_b = torch.where(vc_col & torch.isfinite(lpt_b), lpt_b, torch.zeros_like(lpt_b))
            pt_sum_row = pt_sum_row + torch.where(vc_col, torch.exp(lpt_clean_b.clamp(max=0.0)), torch.zeros_like(lpt_clean_b)).sum(
                dim=-1, dtype=torch.float64
            )

        row_pre_ok = (~vc) | (bounds_row & fin_row)
        ptail_c = torch.where(vc & row_pre_ok, ptail_safe.clamp(min=0.0, max=1.0), torch.zeros_like(ptail_safe))
        tot_p = (pt_sum_row + ptail_c).clamp_min(1e-300)
        ptail_norm = torch.where(vc & row_pre_ok, ptail_c / tot_p, torch.zeros_like(ptail_c))

        kl_row, has_dup_row = _ChunkedLumpTailKLFn.apply(
            hc, ic_view, lpt_view, tot_p, ptail_norm, vc & row_pre_ok, inv_temp, eff_chunk, student_head, head_pnames, *head_params
        )
        distinct_row = (~vc) | (~has_dup_row)
        row_cache_ok = row_pre_ok & distinct_row

        if do_host_check:
            ok_flags = torch.stack((bounds_row.all(), distinct_row.all(), fin_row.all())).tolist()
            if not ok_flags[0]:
                raise ValueError(f"Active topk_ids contains out-of-range token ID outside [0, {v_sz})")
            if not ok_flags[1]:
                raise ValueError("Active topk_ids contains duplicate token IDs within a row")
            if not ok_flags[2]:
                raise ValueError("Active teacher topk_logp or tail_prob contains non-finite or out-of-range values")

        kl_row = torch.where(row_cache_ok, kl_row, torch.full_like(kl_row, float("nan")))
        kl_sum = kl_sum + torch.where(vc, kl_row, torch.zeros_like(kl_row)).sum(dtype=torch.float64)

    return kl_sum / n_valid.clamp_min(1.0)


@torch.no_grad()
def build_cached_teacher_topk_dataset(
    teacher: mb70.QwenHybridTeacher,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    topk: int = 64,
    temperature: float = 1.0,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 128,
    cache_dtype: torch.dtype = torch.float16,
    device: torch.device = torch.device("cpu"),
    pin_memory: bool = False,
) -> List[CachedTopKBatchV73]:
    """One-pass streaming chunked top-K teacher cache stored on CPU with exact pre-quantization FP64 tail (`B8`, `B12`)."""
    v_sz = int(teacher.cfg.vocab_size)
    k_eff = int(topk)
    if k_eff < 1 or k_eff > v_sz:
        raise ValueError(f"topk={k_eff} must lie in [1, vocab_size={v_sz}]")
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be positive finite float, got {temperature!r}")
    inv_temp = 1.0 / float(temperature)
    if vocab_chunk_size < 1 or tok_chunk_size < 1:
        raise ValueError("vocab_chunk_size and tok_chunk_size must be >= 1")

    eff_chunk = _effective_vocab_chunk(v_sz, vocab_chunk_size)
    cached: List[CachedTopKBatchV73] = []
    use_pin = bool(pin_memory and device.type == "cuda" and torch.cuda.is_available())
    t_head = teacher.lm_head

    with _no_autocast_ctx():
        for inp_raw, doc_raw in batches:
            inp_d = inp_raw.detach().to(device=device, dtype=torch.int64)
            doc_d = doc_raw.detach().to(device=device, dtype=torch.int64)
            bsz, slen = int(inp_d.shape[0]), int(inp_d.shape[1])
            if slen < 2:
                continue
            h_post = forward_teacher_backbone_h_post(teacher, inp_d, doc_ids=doc_d)
            ht_flat = h_post[:, :-1, :].reshape(-1, int(h_post.shape[-1]))
            val_flat = (doc_d[:, :-1] == doc_d[:, 1:]).reshape(-1)
            m_tot = int(ht_flat.shape[0])

            out_ids = torch.empty((m_tot, k_eff), device=device, dtype=torch.int32)
            out_lp = torch.empty((m_tot, k_eff), device=device, dtype=cache_dtype)
            out_tail = torch.empty((m_tot,), device=device, dtype=torch.float32)

            for t0 in range(0, m_tot, tok_chunk_size):
                t1 = min(m_tot, t0 + tok_chunk_size)
                m_c = t1 - t0
                hc = ht_flat[t0:t1]
                max_z = torch.full((m_c,), float("-inf"), device=device, dtype=torch.float64)
                sum_exp = torch.zeros((m_c,), device=device, dtype=torch.float64)
                top_vals = torch.full((m_c, k_eff), float("-inf"), device=device, dtype=torch.float64)
                top_ids = torch.full((m_c, k_eff), -1, device=device, dtype=torch.int64)

                for _tier, _p0, _p1, ids_c, z_c in _iter_head_chunks_with_packed_spans(t_head, hc, eff_chunk):
                    cm = z_c.amax(dim=-1)
                    nm = torch.maximum(max_z, cm)
                    sum_exp = sum_exp * torch.exp(((max_z - nm) * inv_temp).clamp(max=0.0)) + torch.exp(
                        ((z_c - nm.unsqueeze(-1)) * inv_temp).clamp(max=0.0)
                    ).sum(dim=-1, dtype=torch.float64)
                    max_z = nm

                    k_loc = min(k_eff, int(ids_c.shape[0]))
                    lv, li = torch.topk(z_c, k_loc, dim=-1, largest=True, sorted=True)
                    lid = ids_c.index_select(0, li.reshape(-1)).reshape(m_c, k_loc)
                    cand_v = torch.cat((top_vals, lv), dim=-1)
                    cand_i = torch.cat((top_ids, lid), dim=-1)
                    top_vals, merge_idx = torch.topk(cand_v, k_eff, dim=-1, largest=True, sorted=True)
                    top_ids = torch.gather(cand_i, 1, merge_idx)

                log_sum = torch.log(sum_exp.clamp_min(1e-300))
                lp_k_f64 = ((top_vals - max_z.unsqueeze(-1)) * inv_temp) - log_sum.unsqueeze(-1)
                # B8: Compute exact residual tail mass in FP64 BEFORE quantizing lp_k to BF16/FP16!
                if k_eff == v_sz:
                    p_tail_f64 = torch.zeros((m_c,), device=device, dtype=torch.float64)
                else:
                    p_k_sum_f64 = torch.exp(lp_k_f64.clamp(max=0.0)).sum(dim=-1, dtype=torch.float64)
                    p_tail_f64 = (1.0 - p_k_sum_f64).clamp(min=0.0, max=1.0)

                out_ids[t0:t1] = top_ids.to(dtype=torch.int32)
                out_lp[t0:t1] = lp_k_f64.to(dtype=cache_dtype)
                out_tail[t0:t1] = p_tail_f64.to(dtype=torch.float32)

            def _to_cpu_cache(t: torch.Tensor) -> torch.Tensor:
                tc = t.detach().to(device="cpu")
                return tc.pin_memory() if use_pin else tc

            cached.append(
                CachedTopKBatchV73(
                    input_ids=_to_cpu_cache(inp_d),
                    doc_ids=_to_cpu_cache(doc_d),
                    topk_ids=_to_cpu_cache(out_ids.reshape(bsz, slen - 1, k_eff)),
                    topk_logp=_to_cpu_cache(out_lp.reshape(bsz, slen - 1, k_eff)),
                    tail_prob=_to_cpu_cache(out_tail.reshape(bsz, slen - 1)),
                    valid_mask=_to_cpu_cache(val_flat.reshape(bsz, slen - 1)),
                )
            )
    return cached


# =============================================================================
# 3. AdamW-Free `O6` Healing (Pure-Device BF16 Vocab + Blockwise State, B13-B15, B18)
# =============================================================================


def build_tied_v73_o6_param_groups(
    student: ChordV73TiedStudentModel,
    *,
    base_lr: float,
    base_wd: float = 0.01,
    norm_box_bound: Optional[float] = 4.0,
    max_rect_group_params: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Classify EVERY non-empty trainable parameter into AdamW-free ``O6`` groups (`B15`)."""
    if base_lr <= 0.0 or not math.isfinite(base_lr):
        raise ValueError(f"base_lr must be positive finite float, got {base_lr!r}")
    eff_max_rect = (
        int(max_rect_group_params)
        if max_rect_group_params is not None
        else (2 if int(student.cfg.hidden_size) >= 640 else 8)
    )
    assigned: set[int] = set()
    groups: List[Dict[str, Any]] = []

    def _add(
        params: List[nn.Parameter],
        kind: str,
        *,
        wd: float = 0.0,
        box_bounds: Optional[Tuple[float, float]] = None,
    ) -> None:
        nonempty = [p for p in params if p.numel() > 0]
        if not nonempty:
            return
        if kind == "rect_matrix":
            for i0 in range(0, len(nonempty), eff_max_rect):
                groups.append(
                    {
                        "params": nonempty[i0 : i0 + eff_max_rect],
                        "kind": kind,
                        "lr": float(base_lr),
                        "weight_decay": float(wd),
                        "lr_mult": 1.0,
                        "monarch_factors": 1,
                        "base_wd": float(wd),
                        "use_mup": False,
                        "box_bounds": box_bounds,
                    }
                )
            return
        groups.append(
            {
                "params": nonempty,
                "kind": kind,
                "lr": float(base_lr),
                "weight_decay": float(wd),
                "lr_mult": 1.0,
                "monarch_factors": 1,
                "base_wd": float(wd),
                "use_mup": False,
                "box_bounds": box_bounds,
            }
        )

    # 1. TiedHeadTailVocabV73 / nn.Linear vocabulary geometries (skip numel()==0 everywhere! B15)
    vocab_rows: List[nn.Parameter] = []
    vocab_rect: List[nn.Parameter] = []
    vocab_scalar: List[nn.Parameter] = []
    if isinstance(student.vocab, vc73.TiedHeadTailVocabV73):
        for p in (student.vocab.e_head, student.vocab.u_mid, student.vocab.u_far):
            if p.requires_grad and p.numel() > 0 and id(p) not in assigned:
                assigned.add(id(p))
                vocab_rows.append(p)
        if student.vocab.b_tail.requires_grad and student.vocab.b_tail.numel() > 0 and id(student.vocab.b_tail) not in assigned:
            assigned.add(id(student.vocab.b_tail))
            vocab_rect.append(student.vocab.b_tail)
        if student.vocab.bias is not None and student.vocab.bias.requires_grad and student.vocab.bias.numel() > 0 and id(student.vocab.bias) not in assigned:
            assigned.add(id(student.vocab.bias))
            vocab_scalar.append(student.vocab.bias)
    elif isinstance(student.vocab, nn.Linear):
        if student.vocab.weight.requires_grad and student.vocab.weight.numel() > 0 and id(student.vocab.weight) not in assigned:
            assigned.add(id(student.vocab.weight))
            vocab_rows.append(student.vocab.weight)
        if student.vocab.bias is not None and student.vocab.bias.requires_grad and student.vocab.bias.numel() > 0 and id(student.vocab.bias) not in assigned:
            assigned.add(id(student.vocab.bias))
            vocab_scalar.append(student.vocab.bias)
    _add(vocab_rows, "tied_vocab_row", wd=0.0)

    # 2. Depthwise conv / SegConjConv4SiLU filters (`filter_dw`)
    dw_ps: List[nn.Parameter] = []
    for mod in student.modules():
        if isinstance(mod, mb70.SegConjConv4SiLU):
            for p in (mod.w_a, mod.w_b, mod.w_c):
                if p.requires_grad and p.numel() > 0 and id(p) not in assigned:
                    assigned.add(id(p))
                    dw_ps.append(p)
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d)) and mod.groups == mod.in_channels == mod.out_channels:
            if mod.weight.requires_grad and mod.weight.numel() > 0 and id(mod.weight) not in assigned:
                assigned.add(id(mod.weight))
                dw_ps.append(mod.weight)
    _add(dw_ps, "filter_dw", wd=base_wd)

    # 3. RMSNorm gains (`scalar_softsign` with Lean Part V.4 box bounds)
    norm_ps: List[nn.Parameter] = []
    for mod in student.modules():
        if isinstance(mod, (mb70.RMSNormV70, mb70.RMSNormGatedV70)):
            w = getattr(mod, "weight", None)
            if isinstance(w, nn.Parameter) and w.requires_grad and w.numel() > 0 and id(w) not in assigned:
                assigned.add(id(w))
                norm_ps.append(w)
    nb = None if norm_box_bound is None else (-float(norm_box_bound), float(norm_box_bound))
    _add(norm_ps, "scalar_softsign", wd=0.0, box_bounds=nb)

    # 4. Remaining non-empty 2D+ -> `rect_matrix`, 0D/1D -> `scalar_softsign` (B15: skip numel()==0!)
    rect_ps: List[nn.Parameter] = list(vocab_rect)
    scalar_ps: List[nn.Parameter] = list(vocab_scalar)
    for p in student.parameters():
        if not p.requires_grad or p.numel() == 0 or id(p) in assigned:
            continue
        assigned.add(id(p))
        if p.ndim >= 2:
            rect_ps.append(p)
        else:
            scalar_ps.append(p)
    _add(rect_ps, "rect_matrix", wd=base_wd)
    _add(scalar_ps, "scalar_softsign", wd=0.0)
    return groups


class _PureDeviceVocabRowO6State:
    """Zero-CPU-staging, zero-sync, bit-exact reference O6 chunked BF16/FP16/FP32 rowwise stepper (`B18`).

    Directly implements the exact Lean ``tied_embedding_head_intersection`` + ``atgGuardedGroupStep``
    algorithm of ``optim_chord_v67.ChordATGOptim`` / ``pilot_qwen35_0p8b_v70.ChunkedVocabO6Optimizer``:
      - ``r_star = min(lr * emb_lr_scale * sqrt(d), lr * head_logit_scale / sqrt(d))``
      - Exact FP64 outward-enclosed alignment guard with restart fallback (zero uphill steps on
        gradient reversal!)
      - Pure on-device ``opt67._safe_frob_norm_full`` + ``opt67._inward_unit_vectors_f32(no_host_sync=True)``
      - Masked device-resident commit ``torch.where(ok_mask, ...)`` with 0 ``.tolist()``/``.item()`` syncs
      - Exactly ``4.0 B/param`` FP32 momentum on-device.
    """

    def __init__(self, vocab_groups: Sequence[Dict[str, Any]], *, vocab_row_chunk: int, rms_floor: float, guard_gamma: float) -> None:
        self.vocab_groups: List[Dict[str, Any]] = []
        for g in vocab_groups:
            vg = dict(g)
            vg.setdefault("kind", "tied_vocab_row")
            vg.setdefault("beta", 0.9)
            vg.setdefault("eps", 1.0e-12)
            vg.setdefault("nesterov", True)
            vg.setdefault("emb_lr_scale", 2.0)
            vg.setdefault("head_logit_scale", 256.0)
            vg.setdefault("rms_floor", float(rms_floor))
            vg.setdefault("guard_gamma", float(guard_gamma))
            self.vocab_groups.append(vg)
        self.vocab_row_chunk = int(vocab_row_chunk)
        self.state: Dict[nn.Parameter, Dict[str, Any]] = {}

    @staticmethod
    def _safe_frob_norm_pure(flat: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure zero-sync on-device overflow/underflow-safe FP64 Frobenius norm (`0` `.item()` syncs!)."""
        flat_d = flat.double()
        scale_d = flat_d.abs().amax(dim=-1)
        nz = scale_d > 0.0
        safe_scale_d = torch.where(nz, scale_d, torch.ones_like(scale_d))
        scaled_d = torch.where(nz.unsqueeze(-1), flat_d / safe_scale_d.unsqueeze(-1), torch.zeros_like(flat_d))
        frob_scaled_d = torch.linalg.vector_norm(scaled_d, ord=2, dim=-1)
        frob_d = torch.where(nz, frob_scaled_d * safe_scale_d, torch.zeros_like(scale_d))
        active = nz & (frob_d > float(eps)) if eps > 0.0 else nz
        return frob_d, safe_scale_d, nz, active

    @staticmethod
    def _guarded_vector_direction_pure(
        g_vec: torch.Tensor,
        g_eff: torch.Tensor,
        eps: float,
        frob_floor: float,
        guard_gamma: float,
        *,
        step_scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact zero-sync on-device equivalent of ``ChordATGOptim._guarded_vector_direction`` (`B18`)."""
        s_d = float(step_scale)
        f32_max = float(torch.finfo(torch.float32).max)
        f64_unit = float(opt67._F64_UNIT)
        f64_min_sub = math.nextafter(0.0, 1.0)
        dev = g_vec.device

        frob_eff_d, safe_seff_d, _nz_eff, active_eff = _PureDeviceVocabRowO6State._safe_frob_norm_pure(g_eff, eps=eps)
        u_cand = opt67._inward_unit_vectors_f32(g_eff, active_eff, safe_seff_d, frob_eff_d, no_host_sync=True)
        h_cand_d = opt67._rms_trust_f64(frob_eff_d, frob_floor)

        if guard_gamma <= 0.0 and frob_floor <= 0.0:
            eff_step_f = (h_cand_d * s_d).clamp_max(f32_max).float()
            return u_cand * eff_step_f.unsqueeze(-1), torch.ones((), device=dev, dtype=torch.bool)

        frob_gd, safe_sg_d, nz_g, _ = _PureDeviceVocabRowO6State._safe_frob_norm_pure(g_vec, eps=0.0)
        h_g_d = opt67._rms_trust_f64(frob_gd, frob_floor)
        h_cand_d = torch.minimum(h_cand_d, h_g_d).clamp_min(0.0)
        eff_step_cand_f = (h_cand_d * s_d).clamp_max(f32_max).float()
        delta_cand = u_cand * eff_step_cand_f.unsqueeze(-1)

        if guard_gamma <= 0.0:
            return delta_cand, torch.ones((), device=dev, dtype=torch.bool)

        g_vec_d = g_vec.double()
        d_elem = int(g_vec_d.size(-1))
        g_scaled_d = torch.where(nz_g.unsqueeze(-1), g_vec_d / safe_sg_d.unsqueeze(-1), torch.zeros_like(g_vec_d))
        nnz_g = (g_vec_d != 0.0).sum(dim=-1)
        frob_sg_d = torch.where(nz_g, frob_gd / safe_sg_d, torch.zeros_like(safe_sg_d))
        frob_sg_ub = torch.where(
            nnz_g <= 1,
            torch.where(nz_g, torch.ones_like(frob_sg_d), torch.zeros_like(frob_sg_d)),
            frob_sg_d * (1.0 + float(d_elem + 16) * f64_unit),
        )
        frob_gd_ub = torch.where(nnz_g <= 1, safe_sg_d, (frob_sg_ub * safe_sg_d) * (1.0 + 4.0 * f64_unit))
        h_g_ub = (
            ((frob_gd_ub / float(frob_floor)) * (1.0 + 4.0 * f64_unit)).clamp(0.0, 1.0)
            if frob_floor > 0.0
            else torch.ones_like(frob_sg_d)
        )
        eff_step_g_d = h_g_d * s_d
        if s_d > 0.0:
            eff_step_g_ub = (h_g_ub * s_d) * (1.0 + 8.0 * f64_unit) + 4.0 * f64_min_sub
            lhs_ub = (float(guard_gamma) * eff_step_g_ub * frob_sg_ub) * (1.0 + 16.0 * f64_unit) + 4.0 * f64_min_sub
        else:
            lhs_ub = (float(guard_gamma) * h_g_ub * frob_sg_ub) * (1.0 + 16.0 * f64_unit) + 4.0 * f64_min_sub

        def _check_align(d_v: torch.Tensor, u_v: torch.Tensor, h_d: torch.Tensor) -> torch.Tensor:
            if s_d > 0.0:
                prod = g_scaled_d * d_v.double()
                ip_v = prod.sum(dim=-1)
                abs_ip = prod.abs().sum(dim=-1)
                rhs_lb = ip_v - (float(d_elem + 16) * f64_unit) * abs_ip - 4.0 * float(d_elem + 2) * f64_min_sub
            else:
                prod = g_scaled_d * u_v.double()
                ip_v = prod.sum(dim=-1)
                abs_ip = prod.abs().sum(dim=-1)
                ip_lb = ip_v - (float(d_elem + 16) * f64_unit) * abs_ip - 4.0 * float(d_elem + 2) * f64_min_sub
                h_fd = h_d.float().double()
                rhs_lb = h_fd * ip_lb - 4.0 * f64_unit * (h_fd * ip_lb).abs() - 4.0 * f64_min_sub
            return (~nz_g) | ((h_d >= 0.0) & torch.isfinite(rhs_lb) & torch.isfinite(lhs_ub) & (rhs_lb >= lhs_ub))

        ok = _check_align(delta_cand, u_cand, h_cand_d)
        failed = ~ok
        eff_step_g_f = eff_step_g_d.clamp_max(f32_max).float()
        u_fb = opt67._inward_unit_vectors_f32(g_vec, nz_g, safe_sg_d, frob_gd, no_host_sync=True)
        delta_fb = u_fb * eff_step_g_f.unsqueeze(-1)
        fb_ok = _check_align(delta_fb, u_fb, h_g_d)
        guard_ok = (ok | fb_ok).all()
        delta_eff = torch.where(failed.unsqueeze(-1), delta_fb, delta_cand)
        return delta_eff, guard_ok

    def _eval_chunk_pure(
        self,
        p_c: torch.Tensor,
        g_c: torch.Tensor,
        mom_c: torch.Tensor,
        *,
        kind: str,
        lr: float,
        wd: float,
        beta: float,
        eps: float,
        nesterov: bool,
        emb_lr_scale: float,
        head_logit_scale: float,
        rms_floor: float,
        guard_gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_row = int(p_c.size(-1))
        sqrt_d = math.sqrt(float(max(1, d_row)))
        frob_floor = sqrt_d * rms_floor if rms_floor > 0.0 else 0.0
        b_in = lr * emb_lr_scale
        b_out = lr * head_logit_scale
        if kind in ("vocab_row", "pos_row"):
            r_star = b_in * sqrt_d
        elif kind == "head_row":
            r_star = b_out / sqrt_d
        else:
            r_star = min(b_in * sqrt_d, b_out / sqrt_d)

        p_old = p_c.detach()
        p32 = p_old.to(dtype=torch.float32)
        g_rows = g_c.detach().resolve_conj().resolve_neg().to(dtype=torch.float32)
        m32 = mom_c.detach().to(dtype=torch.float32)
        ok_in = torch.isfinite(p_old).all() & torch.isfinite(g_rows).all() & torch.isfinite(m32).all()
        p32_s = torch.where(torch.isfinite(p32), p32, torch.zeros_like(p32))
        g_safe = torch.where(torch.isfinite(g_rows), g_rows, torch.zeros_like(g_rows))
        m_safe = torch.where(torch.isfinite(m32), m32, torch.zeros_like(m32))

        g_scaled = g_safe * (1.0 - beta)
        mom_new = m_safe * beta + g_scaled
        g_eff = (mom_new * beta + g_scaled) if nesterov else mom_new

        deltas, g_ok = self._guarded_vector_direction_pure(
            g_safe, g_eff, eps, frob_floor, guard_gamma, step_scale=r_star
        )
        p_f32 = p32_s * (1.0 - lr * wd) if wd != 0.0 else p32_s
        p_f32 = p_f32 - deltas.reshape_as(p_f32)
        p_prop = p_f32.to(dtype=p_c.dtype)
        ok_out = ok_in & g_ok & torch.isfinite(mom_new).all() & torch.isfinite(p_prop).all()
        return p_prop, mom_new, ok_out

    @torch.no_grad()
    def preflight_device_ok(self, active_vocab: Sequence[Tuple[Dict[str, Any], nn.Parameter]], device: torch.device) -> torch.Tensor:
        all_ok = torch.ones((), device=device, dtype=torch.bool)
        for g, p in active_vocab:
            st = self.state.get(p)
            mom_full = st["momentum"] if st is not None else None
            n_rows, d_full = int(p.shape[0]), int(p.shape[1])
            for r0 in range(0, n_rows, self.vocab_row_chunk):
                r1 = min(n_rows, r0 + self.vocab_row_chunk)
                mom_c = mom_full[r0:r1] if mom_full is not None else torch.zeros((r1 - r0, d_full), device=p.device, dtype=torch.float32)
                _pp, _mn, ok_c = self._eval_chunk_pure(
                    p[r0:r1],
                    p.grad[r0:r1],  # type: ignore[index]
                    mom_c,
                    kind=str(g["kind"]),
                    lr=float(g["lr"]),
                    wd=float(g["weight_decay"]),
                    beta=float(g["beta"]),
                    eps=float(g["eps"]),
                    nesterov=bool(g["nesterov"]),
                    emb_lr_scale=float(g["emb_lr_scale"]),
                    head_logit_scale=float(g["head_logit_scale"]),
                    rms_floor=float(g["rms_floor"]),
                    guard_gamma=float(g["guard_gamma"]),
                )
                all_ok = all_ok & ok_c
        return all_ok

    @torch.no_grad()
    def commit_inplace(
        self,
        active_vocab: Sequence[Tuple[Dict[str, Any], nn.Parameter]],
        *,
        ok_mask: Optional[torch.Tensor] = None,
    ) -> None:
        for g, p in active_vocab:
            st = self.state.get(p)
            if st is None:
                st = {
                    "step": 0,
                    "step_dev": torch.zeros((), device=p.device, dtype=torch.int64),
                    "momentum": torch.zeros(p.shape, device=p.device, dtype=torch.float32),
                }
                self.state[p] = st
            mom_full = st["momentum"]
            n_rows = int(p.shape[0])
            mask_p = None if ok_mask is None else ok_mask.to(device=p.device, dtype=torch.bool)
            for r0 in range(0, n_rows, self.vocab_row_chunk):
                r1 = min(n_rows, r0 + self.vocab_row_chunk)
                p_slice = p[r0:r1]
                m_slice = mom_full[r0:r1]
                p_prop, mom_new, _ = self._eval_chunk_pure(
                    p_slice,
                    p.grad[r0:r1],  # type: ignore[index]
                    m_slice,
                    kind=str(g["kind"]),
                    lr=float(g["lr"]),
                    wd=float(g["weight_decay"]),
                    beta=float(g["beta"]),
                    eps=float(g["eps"]),
                    nesterov=bool(g["nesterov"]),
                    emb_lr_scale=float(g["emb_lr_scale"]),
                    head_logit_scale=float(g["head_logit_scale"]),
                    rms_floor=float(g["rms_floor"]),
                    guard_gamma=float(g["guard_gamma"]),
                )
                if mask_p is not None:
                    p_slice.copy_(torch.where(mask_p, p_prop, p_slice))
                    m_slice.copy_(torch.where(mask_p, mom_new, m_slice))
                else:
                    p_slice.copy_(p_prop)
                    m_slice.copy_(mom_new)
            if mask_p is not None:
                st["step_dev"] = st["step_dev"] + mask_p.to(dtype=torch.int64)
            else:
                st["step"] = int(st["step"]) + 1

    def persistent_bytes(self) -> Tuple[int, int]:
        alloc_p = sum(int(st["momentum"].numel()) for st in self.state.values())
        total_b = sum(int(st["momentum"].numel() * st["momentum"].element_size()) for st in self.state.values())
        return alloc_p, total_b


class _PureDeviceO6Optimizer:
    """Atomic two-phase AdamW-free O6 optimizer (`4.0 B/param`, 0 CPU vocab staging, 0-sync commit, `B13`/`B14`/`B18`)."""

    def __init__(
        self,
        groups: Sequence[Dict[str, Any]],
        *,
        lr: float,
        weight_decay: float,
        rms_floor: float = 1.0e-6,
        guard_gamma: float = 0.1,
        vocab_row_chunk: int = 16384,
        fast_mode: bool = True,
        no_host_sync: bool = True,
    ) -> None:
        core_groups = [g for g in groups if g["kind"] != "tied_vocab_row"]
        vocab_groups = [g for g in groups if g["kind"] == "tied_vocab_row"]
        self.core_wrapper: Optional[pilot.ChunkedVocabO6Optimizer] = (
            pilot.ChunkedVocabO6Optimizer(
                core_groups,
                lr=lr,
                weight_decay=weight_decay,
                rms_floor=rms_floor,
                guard_gamma=guard_gamma,
                vocab_row_chunk=vocab_row_chunk,
                fast_mode=fast_mode,
                no_host_sync=no_host_sync,
                ns_cadence=1,
            )
            if core_groups
            else None
        )
        self.vocab_stepper: Optional[_PureDeviceVocabRowO6State] = (
            _PureDeviceVocabRowO6State(
                vocab_groups, vocab_row_chunk=vocab_row_chunk, rms_floor=rms_floor, guard_gamma=guard_gamma
            )
            if vocab_groups
            else None
        )
        self._committed_host = 0
        self._skipped_host = 0
        self._committed_dev: Optional[torch.Tensor] = None
        self._skipped_dev: Optional[torch.Tensor] = None

    def _flush_step_counters(self) -> None:
        if self._committed_dev is not None and self._skipped_dev is not None:
            vals = torch.stack((self._committed_dev, self._skipped_dev)).tolist()
            self._committed_host += int(vals[0])
            self._skipped_host += int(vals[1])
            self._committed_dev = None
            self._skipped_dev = None

    @property
    def committed_steps(self) -> int:
        self._flush_step_counters()
        return int(self._committed_host)

    @property
    def nonfinite_skips(self) -> int:
        self._flush_step_counters()
        return int(self._skipped_host)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.core_wrapper is not None:
            self.core_wrapper.zero_grad(set_to_none=set_to_none)
        if self.vocab_stepper is not None:
            for g in self.vocab_stepper.vocab_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        if set_to_none:
                            p.grad = None
                        else:
                            p.grad.zero_()

    def migrate_shared_state_from(self, prev: Optional["_PureDeviceO6Optimizer"]) -> int:
        """Preserve optimizer state (e.g., ``final_norm`` ``step`` & ``momentum``) across block transitions (`B14`)."""
        if prev is None:
            return 0
        migrated = 0
        if (
            self.core_wrapper is not None
            and self.core_wrapper.core_opt is not None
            and prev.core_wrapper is not None
            and prev.core_wrapper.core_opt is not None
        ):
            cur_params = {p for g in self.core_wrapper.core_opt.param_groups for p in g["params"]}
            for p, st in prev.core_wrapper.core_opt.state.items():
                if p in cur_params:
                    self.core_wrapper.core_opt.state[p] = st
                    migrated += 1
        if self.vocab_stepper is not None and prev.vocab_stepper is not None:
            cur_v = {p for g in self.vocab_stepper.vocab_groups for p in g["params"]}
            for p, st in prev.vocab_stepper.state.items():
                if p in cur_v:
                    self.vocab_stepper.state[p] = st
                    migrated += 1
        return migrated

    def _record_step_device(self, ok_t: torch.Tensor) -> None:
        if self._committed_dev is None or self._committed_dev.device != ok_t.device:
            self._flush_step_counters()
            self._committed_dev = torch.zeros((), device=ok_t.device, dtype=torch.int64)
            self._skipped_dev = torch.zeros((), device=ok_t.device, dtype=torch.int64)
        self._committed_dev = self._committed_dev + ok_t.to(dtype=torch.int64)
        self._skipped_dev = self._skipped_dev + (~ok_t).to(dtype=torch.int64)  # type: ignore[operator]

    @torch.no_grad()
    def step(self, *, sync_diagnostics: bool = False) -> Union[bool, torch.Tensor]:
        """Execute strictly atomic two-phase O6 step with 0 host syncs by default (`sync_diagnostics=False`)."""
        active_vocab: List[Tuple[Dict[str, Any], nn.Parameter]] = []
        if self.vocab_stepper is not None:
            for g in self.vocab_stepper.vocab_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        active_vocab.append((g, p))

        active_core_first: Optional[nn.Parameter] = None
        if self.core_wrapper is not None and self.core_wrapper.core_opt is not None:
            for g in self.core_wrapper.core_opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        active_core_first = p
                        break
                if active_core_first is not None:
                    break

        if not active_vocab and active_core_first is None:
            self._committed_host += 1
            return True

        step_dev = active_vocab[0][1].device if active_vocab else active_core_first.device  # type: ignore[union-attr]

        # Phase 1: Pure-device vocab preflight (0 .tolist()/.item() syncs!)
        ok_v_t = (
            self.vocab_stepper.preflight_device_ok(active_vocab, step_dev)
            if (self.vocab_stepper is not None and active_vocab)
            else torch.ones((), device=step_dev, dtype=torch.bool)
        )

        if sync_diagnostics and active_vocab:
            if not bool(ok_v_t.tolist()):
                self._skipped_host += 1
                return False

        # Phase 2A: Atomic core O6 step; when co-resident with vocab under sync_diagnostics=False,
        # propagate ok_v_t purely on-device via one temporary masked grad so core skips atomically if vocab failed!
        core_ok = True
        if self.core_wrapper is not None and active_core_first is not None:
            saved_g: Optional[torch.Tensor] = None
            if (not sync_diagnostics) and active_vocab:
                saved_g = active_core_first.grad
                assert saved_g is not None
                ok_c_dev = ok_v_t.to(device=saved_g.device, dtype=torch.bool)
                active_core_first.grad = torch.where(ok_c_dev, saved_g, torch.full_like(saved_g, float("nan")))
            try:
                core_ok = bool(self.core_wrapper.step())
            finally:
                if saved_g is not None:
                    active_core_first.grad = saved_g

        ok_all_t = ok_v_t if core_ok else torch.zeros_like(ok_v_t)

        # Phase 2B: Pure-device masked in-place vocab commit (0 CPU staging, 0 .tolist()/.item() syncs!)
        if self.vocab_stepper is not None and active_vocab:
            self.vocab_stepper.commit_inplace(active_vocab, ok_mask=ok_all_t)

        if sync_diagnostics:
            committed = bool(core_ok)
            if committed:
                self._committed_host += 1
            else:
                self._skipped_host += 1
            return committed

        self._record_step_device(ok_all_t)
        return ok_all_t

    def persistent_state_bytes(self) -> Dict[str, Any]:
        c_alloc, c_bytes = 0, 0
        if self.core_wrapper is not None:
            ca = self.core_wrapper.persistent_state_bytes()
            c_alloc = int(ca.get("allocated_params", 0))
            c_bytes = int(ca.get("total_persistent_bytes", 0))
        v_alloc, v_bytes = self.vocab_stepper.persistent_bytes() if self.vocab_stepper is not None else (0, 0)
        tot_alloc = c_alloc + v_alloc
        tot_bytes = c_bytes + v_bytes
        return {
            "adamw_groups": 0,
            "allocated_params": int(tot_alloc),
            "total_persistent_bytes": int(tot_bytes),
            "bytes_per_allocated_param": float(tot_bytes / float(tot_alloc)) if tot_alloc > 0 else 0.0,
        }


def heal_student_o6_cached_topk(
    student: ChordV73TiedStudentModel,
    train_cache: Sequence[CachedTopKBatchV73],
    *,
    val_cache: Optional[Sequence[CachedTopKBatchV73]] = None,
    steps: int = 20,
    lr: float = 2.0e-4,
    weight_decay: float = 0.01,
    heal_scope: str = "blockwise",
    blockwise_include_vocab: bool = True,
    use_checkpoint: bool = True,
    temperature: float = 1.0,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 128,
    device: torch.device = torch.device("cpu"),
    path_label: str = "fast",
) -> Dict[str, Any]:
    """Heal ``student`` with AdamW-free ``O6`` on cached top-K + tail KL (`B13`, `B14`, `B15`, `B18`, `N3`)."""
    if len(train_cache) == 0:
        raise ValueError("train_cache must be non-empty")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")

    t0 = time.perf_counter()
    n_macros = len(student.macro_blocks)
    n_train_sample = min(2, len(train_cache))
    use_fast_opt = path_label == "fast"

    @torch.no_grad()
    def _eval_cached_kl(cache_seq: Sequence[CachedTopKBatchV73]) -> float:
        student.eval()
        tot_kl = torch.zeros((), device=device, dtype=torch.float64)
        tot_tok = torch.zeros((), device=device, dtype=torch.float64)
        for cb in cache_seq:
            inp_d = cb.input_ids.to(device=device, non_blocking=True)
            doc_d = cb.doc_ids.to(device=device, non_blocking=True)
            ids_d = cb.topk_ids.to(device=device, non_blocking=True)
            lp_d = cb.topk_logp.to(device=device, non_blocking=True)
            tp_d = cb.tail_prob.to(device=device, non_blocking=True)
            vm_d = cb.valid_mask.to(device=device, non_blocking=True)
            h_s = student.forward_backbone(inp_d, doc_ids=doc_d, use_checkpoint=False)[:, :-1, :]
            n_b = vm_d.to(dtype=torch.float64).sum(dtype=torch.float64)
            kl_b = cached_topk_tail_kl_loss(
                student.vocab,
                h_s,
                ids_d,
                lp_d,
                tp_d,
                valid_mask=vm_d,
                temperature=temperature,
                vocab_chunk_size=vocab_chunk_size,
                tok_chunk_size=tok_chunk_size,
                check_cache_values=False,
            )
            tot_kl = tot_kl + kl_b * n_b
            tot_tok = tot_tok + n_b
        pair = torch.stack((tot_kl, tot_tok)).tolist()
        return float(pair[0] / max(1.0, pair[1]))

    init_train_kl = _eval_cached_kl(train_cache[:n_train_sample])
    init_val_kl = _eval_cached_kl(val_cache) if val_cache else None
    history: List[float] = []

    if steps == 0:
        return {
            "steps_requested": 0,
            "steps_attempted": 0,
            "steps_completed": 0,
            "steps_committed": 0,
            "steps_skipped": 0,
            "optimizer_nonfinite_skips": 0,
            "heal_scope": heal_scope,
            "trainable_params": 0,
            "max_stage_trainable_params": 0,
            "persistent_state_audit": {"adamw_groups": 0, "allocated_params": 0, "total_persistent_bytes": 0, "bytes_per_allocated_param": 0.0},
            "train_kl_sample_batches": int(n_train_sample),
            "init_sampled_train_topk_kl": float(init_train_kl),
            "final_sampled_train_topk_kl": float(init_train_kl),
            "init_train_topk_kl": float(init_train_kl),
            "final_train_topk_kl": float(init_train_kl),
            "init_val_topk_kl": init_val_kl,
            "final_val_topk_kl": init_val_kl,
            "blockwise_stages_executed": [],
            "shared_state_migrations": 0,
            "loss_history": history,
            "wall_s": float(time.perf_counter() - t0),
        }

    # Build explicit blockwise stage schedule: macroblocks 0..n_macros-1 + optional tied vocab stage (B14)
    blockwise_stages: List[str] = [f"macro_{i}" for i in range(n_macros)]
    if blockwise_include_vocab:
        blockwise_stages.append("vocab")
    n_stages = len(blockwise_stages)

    cur_stage_id: Optional[int] = None
    opt: Optional[_PureDeviceO6Optimizer] = None
    trainable_params = 0
    max_stage_trainable = 0
    stages_executed: List[str] = []
    total_migrations = 0
    peak_state_audit: Dict[str, Any] = {
        "adamw_groups": 0,
        "allocated_params": 0,
        "total_persistent_bytes": 0,
        "bytes_per_allocated_param": 0.0,
    }

    if heal_scope != "blockwise":
        trainable_params = student.apply_heal_scope(heal_scope)
        max_stage_trainable = trainable_params
        groups = build_tied_v73_o6_param_groups(student, base_lr=lr, base_wd=weight_decay)
        opt = _PureDeviceO6Optimizer(
            groups,
            lr=lr,
            weight_decay=weight_decay,
            rms_floor=1.0e-6,
            guard_gamma=0.1,
            vocab_row_chunk=vocab_chunk_size,
            fast_mode=use_fast_opt,
            no_host_sync=use_fast_opt,
        )

    steps_committed = 0
    steps_skipped = 0
    total_nonfinite_skips = 0
    loss_tensors: List[torch.Tensor] = []
    student.train()
    for step_i in range(steps):
        if heal_scope == "blockwise":
            if steps >= n_stages:
                stage_idx = (step_i * n_stages) // steps
            else:
                # Evenly sample across stages when steps < n_stages (explicitly tracked in report! B14)
                stage_idx = 0 if steps == 1 else int(round(step_i * (n_stages - 1) / float(steps - 1)))
            if stage_idx != cur_stage_id:
                cur_stage_id = stage_idx
                stage_name = blockwise_stages[stage_idx]
                stages_executed.append(stage_name)
                prev_opt = opt
                if prev_opt is not None:
                    steps_committed += prev_opt.committed_steps
                    sk_prev = prev_opt.nonfinite_skips
                    steps_skipped += sk_prev
                    total_nonfinite_skips += sk_prev
                if stage_name == "vocab":
                    trainable_params = student.apply_heal_scope("blockwise", active_macro_indices=(), enable_vocab=True)
                else:
                    blk_i = int(stage_name.split("_")[1])
                    trainable_params = student.apply_heal_scope("blockwise", active_macro_indices=(blk_i,), enable_vocab=False)
                max_stage_trainable = max(max_stage_trainable, trainable_params)
                groups = build_tied_v73_o6_param_groups(student, base_lr=lr, base_wd=weight_decay)
                new_opt = _PureDeviceO6Optimizer(
                    groups,
                    lr=lr,
                    weight_decay=weight_decay,
                    rms_floor=1.0e-6,
                    guard_gamma=0.1,
                    vocab_row_chunk=vocab_chunk_size,
                    fast_mode=use_fast_opt,
                    no_host_sync=use_fast_opt,
                )
                total_migrations += new_opt.migrate_shared_state_from(prev_opt)
                opt = new_opt
                del prev_opt
                gc.collect()
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        assert opt is not None
        cb = train_cache[step_i % len(train_cache)]
        inp_d = cb.input_ids.to(device=device, non_blocking=True)
        doc_d = cb.doc_ids.to(device=device, non_blocking=True)
        ids_d = cb.topk_ids.to(device=device, non_blocking=True)
        lp_d = cb.topk_logp.to(device=device, non_blocking=True)
        tp_d = cb.tail_prob.to(device=device, non_blocking=True)
        vm_d = cb.valid_mask.to(device=device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        h_s = student.forward_backbone(inp_d, doc_ids=doc_d, use_checkpoint=use_checkpoint)[:, :-1, :]
        loss = cached_topk_tail_kl_loss(
            student.vocab,
            h_s,
            ids_d,
            lp_d,
            tp_d,
            valid_mask=vm_d,
            temperature=temperature,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=tok_chunk_size,
            check_cache_values=False,
        )
        loss.backward()
        opt.step(sync_diagnostics=False)

        st_audit = opt.persistent_state_bytes()
        if int(st_audit["total_persistent_bytes"]) >= int(peak_state_audit["total_persistent_bytes"]):
            peak_state_audit = st_audit
        loss_tensors.append(loss.detach())

    # Flush final optimizer counters & batched loss history ONCE after training loop (0 per-step syncs!)
    if opt is not None:
        steps_committed += opt.committed_steps
        sk_last = opt.nonfinite_skips
        steps_skipped += sk_last
        total_nonfinite_skips += sk_last
        opt.zero_grad(set_to_none=True)
    if loss_tensors:
        history = [float(x) for x in torch.stack(loss_tensors).tolist()]
    for p in student.parameters():
        p.grad = None

    student.eval()
    final_train_kl = _eval_cached_kl(train_cache[:n_train_sample])
    final_val_kl = _eval_cached_kl(val_cache) if val_cache else None
    return {
        "steps_requested": int(steps),
        "steps_attempted": int(steps),
        "steps_completed": int(steps_committed),
        "steps_committed": int(steps_committed),
        "steps_skipped": int(steps_skipped),
        "optimizer_nonfinite_skips": int(total_nonfinite_skips),
        "heal_scope": heal_scope,
        "trainable_params": int(trainable_params),
        "max_stage_trainable_params": int(max_stage_trainable),
        "persistent_state_audit": peak_state_audit,
        "train_kl_sample_batches": int(n_train_sample),
        "init_sampled_train_topk_kl": float(init_train_kl),
        "final_sampled_train_topk_kl": float(final_train_kl),
        "init_train_topk_kl": float(init_train_kl),
        "final_train_topk_kl": float(final_train_kl),
        "init_val_topk_kl": init_val_kl,
        "final_val_topk_kl": final_val_kl,
        "blockwise_stages_total": int(n_stages) if heal_scope == "blockwise" else None,
        "blockwise_stages_executed": stages_executed if heal_scope == "blockwise" else [],
        "shared_state_migrations": int(total_migrations),
        "loss_history": history,
        "wall_s": float(time.perf_counter() - t0),
    }


# =============================================================================
# 4. Nested `<think>...</think>` Classifier, Exact Rational Answers & Zero-Sync Decode
# =============================================================================


def classify_think_answer_masks(
    input_ids: torch.Tensor,
    *,
    think_start_id: int,
    think_end_id: int,
    doc_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition ``input_ids [B, T]`` into ``(think_mask, answer_mask)`` with integer nesting depth (`B17`).

    Resets cleanly at ``doc_ids`` boundaries (0 ``.cpu()``, 0 ``nonzero``):
      - ``think_mask[b, t]`` is True strictly inside any open ``<think> ... </think>`` span
        (maintaining nesting depth so inner ``</think>`` does NOT prematurely close outer thinking).
      - ``answer_mask[b, t]`` is True strictly after an outer ``</think>`` closes (depth ``1 -> 0``)
        within the same document.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
    if think_start_id == think_end_id:
        raise ValueError("think_start_id and think_end_id must differ")
    dev = input_ids.device
    bsz, slen = int(input_ids.shape[0]), int(input_ids.shape[1])
    if doc_ids is not None and tuple(doc_ids.shape) != (bsz, slen):
        raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {(bsz, slen)}")

    think_m = torch.zeros((bsz, slen), device=dev, dtype=torch.bool)
    ans_m = torch.zeros((bsz, slen), device=dev, dtype=torch.bool)
    think_depth = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    in_ans = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    zeros_i = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    ones_b = torch.ones((bsz,), device=dev, dtype=torch.bool)
    zeros_b = torch.zeros((bsz,), device=dev, dtype=torch.bool)

    for t in range(slen):
        if doc_ids is not None and t > 0:
            same_doc = doc_ids[:, t] == doc_ids[:, t - 1]
            think_depth = torch.where(same_doc, think_depth, zeros_i)
            in_ans = in_ans & same_doc
        tok_t = input_ids[:, t]
        is_open = tok_t == think_start_id
        is_close = tok_t == think_end_id
        in_think = think_depth > 0
        think_m[:, t] = in_think & (~is_open) & (~is_close)
        ans_m[:, t] = in_ans & (~is_open) & (~is_close)

        closing_outer = is_close & (think_depth == 1)
        in_ans = torch.where(closing_outer, ones_b, torch.where(is_open, zeros_b, in_ans))
        think_depth = torch.where(
            is_open,
            think_depth + 1,
            torch.where(is_close, (think_depth - 1).clamp_min(0), think_depth),
        )
    return think_m, ans_m


def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    pos = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        pos += 1
    if depth != 0:
        return None
    return "".join(out).strip()


def _fraction_to_canonical_str(frac: Fraction) -> str:
    """Format exact ``Fraction`` as canonical decimal when terminating (e.g. ``3/4 -> '0.75'``) else ``'p/q'``."""
    if frac == 0:
        return "0"
    if frac.denominator == 1:
        return str(frac.numerator)
    # Check if denominator has only factors of 2 and 5 (exact finite decimal!)
    rem = frac.denominator
    n2 = 0
    while rem % 2 == 0:
        rem //= 2
        n2 += 1
    n5 = 0
    while rem % 5 == 0:
        rem //= 5
        n5 += 1
    if rem == 1:
        scale_p = max(n2, n5)
        num_scaled = frac.numerator * (5 ** max(0, n2 - n5)) * (2 ** max(0, n5 - n2))
        dec = Decimal(num_scaled).scaleb(-scale_p).normalize()
        s = format(dec, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return f"{frac.numerator}/{frac.denominator}"


def _parse_numeric_fraction(raw: str) -> Optional[Fraction]:
    """Parse integer, decimal, leading-dot decimal, slash fraction, or LaTeX ``\\frac`` (`B16`)."""
    s = raw.strip().replace(",", "").replace("$", "").strip()
    if not s:
        return None
    # Strip surrounding outer braces if present
    while len(s) >= 2 and s[0] == "{" and s[-1] == "}":
        s = s[1:-1].strip()
    # LaTeX \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b} with optional leading sign
    m_tex = re.fullmatch(r"([+-]?)\s*\\(?:d|t)?frac\s*\{\s*([^{}]+)\s*\}\s*\{\s*([^{}]+)\s*\}", s)
    if m_tex:
        sign = -1 if m_tex.group(1) == "-" else 1
        num_f = _parse_numeric_fraction(m_tex.group(2))
        den_f = _parse_numeric_fraction(m_tex.group(3))
        if num_f is None or den_f is None or den_f == 0:
            return None
        return sign * (num_f / den_f)
    # Slash fraction: a/b (e.g. -3/4, 1/2, +1.5/2)
    m_sl = re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*/\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))", s)
    if m_sl:
        try:
            num_f = Fraction(Decimal(m_sl.group(1)))
            den_f = Fraction(Decimal(m_sl.group(2)))
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None
        if den_f == 0:
            return None
        return num_f / den_f
    # Plain integer or decimal (including leading-dot -.25 / .5)
    m_num = re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s)
    if not m_num:
        return None
    try:
        return Fraction(Decimal(s))
    except (InvalidOperation, ValueError):
        return None


def _normalize_numeric_token(raw: str) -> Optional[str]:
    frac = _parse_numeric_fraction(raw)
    return None if frac is None else _fraction_to_canonical_str(frac)


_NUM_EXPR_PAT = r"(?:[+-]?\$?\\(?:d|t)?frac\s*\{[^{}]+\}\s*\{[^{}]+\}|[+-]?\$?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))?)"


def extract_final_numeric_answer(text: str) -> Optional[str]:
    """Extract canonical numeric/rational answer strictly from completed post-``</think>`` span (`B16`)."""
    last_open = text.rfind("<think>")
    last_close = text.rfind("</think>")
    # B16: Unclosed <think> has NO completed final answer!
    if last_open >= 0 and last_close < last_open:
        return None
    ans_span = text[last_close + len("</think>") :] if last_close >= 0 else text
    ans_span = _SPECIAL_TOK_RE.sub("", ans_span)

    boxed = _extract_last_boxed(ans_span)
    if boxed is not None:
        norm = _normalize_numeric_token(boxed)
        if norm is not None:
            return norm
    hashes = re.findall(rf"####\s*({_NUM_EXPR_PAT})", ans_span)
    if hashes:
        norm = _normalize_numeric_token(hashes[-1])
        if norm is not None:
            return norm
    labeled = re.findall(rf"(?:final\s+answer|answer)\s*[:=]\s*({_NUM_EXPR_PAT})", ans_span, flags=re.IGNORECASE)
    if labeled:
        norm = _normalize_numeric_token(labeled[-1])
        if norm is not None:
            return norm
    nums = re.findall(_NUM_EXPR_PAT, ans_span)
    for cand in reversed(nums):
        norm = _normalize_numeric_token(cand)
        if norm is not None:
            return norm
    return None


def analyze_think_coherence(
    text: str,
    *,
    ngram_n: int = 6,
    max_repeats: int = 4,
) -> Dict[str, Any]:
    """Check ``<think>...</think>`` balance, non-emptiness (excluding special tokens `N5`), and loops."""
    n_open = text.count("<think>")
    n_close = text.count("</think>")
    open_idx = text.find("<think>")
    close_idx = text.find("</think>")
    balanced = bool(n_open == 1 and n_close == 1 and 0 <= open_idx < close_idx)
    think_body = _SPECIAL_TOK_RE.sub("", text[open_idx + len("<think>") : close_idx]).strip() if balanced else ""
    answer_body = _SPECIAL_TOK_RE.sub("", text[close_idx + len("</think>") :]).strip() if balanced else ""
    non_empty_think = len(think_body) > 0
    non_empty_answer = len(answer_body) > 0

    clean_text = _SPECIAL_TOK_RE.sub("", text)
    words = clean_text.split()
    loop_detected = False
    max_ngram_count = 0
    if len(words) >= ngram_n:
        counts: Dict[Tuple[str, ...], int] = {}
        for i in range(len(words) - ngram_n + 1):
            ng = tuple(words[i : i + ngram_n])
            c = counts.get(ng, 0) + 1
            counts[ng] = c
            if c > max_ngram_count:
                max_ngram_count = c
        if max_ngram_count >= max_repeats:
            loop_detected = True

    if not loop_detected and len(clean_text) >= 24:
        tail = clean_text[-200:]
        for period in range(4, min(41, len(tail) // 4 + 1)):
            unit = tail[-period:]
            if unit.strip() and tail.endswith(unit * 4):
                loop_detected = True
                break

    coherent = bool(balanced and non_empty_think and non_empty_answer and (not loop_detected))
    return {
        "balanced_think_tags": balanced,
        "n_open_tags": int(n_open),
        "n_close_tags": int(n_close),
        "think_chars": int(len(think_body)),
        "answer_chars": int(len(answer_body)),
        "non_empty_think": non_empty_think,
        "non_empty_answer": non_empty_answer,
        "max_ngram_repeat": int(max_ngram_count),
        "repetition_loop_detected": bool(loop_detected),
        "coherent": coherent,
    }


@torch.no_grad()
def greedy_generate_chunked(
    hidden_fn: Callable[[torch.Tensor], torch.Tensor],
    head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor],
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    eos_token_id: Optional[int] = None,
    early_stop: bool = False,
    vocab_chunk_size: int = 16384,
) -> Tuple[torch.Tensor, float]:
    """Deterministic greedy decode using chunked argmax (ZERO ``[1, V]`` alloc, 0 syncs by default, `B12`/`B18`/`N7`).

    When ``eos_token_id`` is provided and ``early_stop=False`` (default `#666` zero-sync GPU contract),
    an on-device ``finished`` mask pads all positions after the first EOS with ``eos_token_id``
    without triggering per-token host synchronization. Set ``early_stop=True`` for interactive early exit.
    """
    if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) != 1:
        raise ValueError(f"Expected prompt_ids [1, T], got {tuple(prompt_ids.shape)}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    dev = prompt_ids.device
    cur = prompt_ids.detach().to(device=dev, dtype=torch.int64)
    v_sz = _head_vocab_size(head)
    eff_c = _effective_vocab_chunk(v_sz, vocab_chunk_size)
    eos_t = None if eos_token_id is None else torch.full((1,), int(eos_token_id), device=dev, dtype=torch.int64)
    finished = torch.zeros((1,), device=dev, dtype=torch.bool)
    zero_id = torch.zeros((1,), device=dev, dtype=torch.int64)

    t0 = time.perf_counter()
    n_gen = 0
    for _ in range(max_new_tokens):
        h_last = hidden_fn(cur)[:, -1, :]  # [1, d]
        best_val = torch.full((1,), float("-inf"), device=dev, dtype=torch.float64)
        best_id = torch.full((1,), v_sz, device=dev, dtype=torch.int64)
        has_fin = torch.zeros((1,), device=dev, dtype=torch.bool)
        with _no_autocast_ctx():
            for _tier, _p0, _p1, ids_c, z_c in _iter_head_chunks_with_packed_spans(head, h_last, eff_c):
                fin_c = torch.isfinite(z_c)
                z_safe = torch.where(fin_c, z_c, torch.full_like(z_c, float("-inf")))
                cm = z_safe.amax(dim=-1)
                c_has_fin = fin_c.any(dim=-1)
                cid = torch.where(
                    fin_c & (z_safe == cm.unsqueeze(-1)),
                    ids_c.unsqueeze(0),
                    torch.full_like(ids_c, v_sz).unsqueeze(0),
                ).amin(dim=-1)
                bet = c_has_fin & ((~has_fin) | (cm > best_val) | ((cm == best_val) & (cid < best_id)))
                best_val = torch.where(bet, cm, best_val)
                best_id = torch.where(bet, cid, best_id)
                has_fin = has_fin | c_has_fin

        # N7: Never emit out-of-vocabulary sentinel V when all logits are NaN!
        next_id = torch.where(has_fin, best_id, zero_id)
        if eos_t is not None:
            next_id = torch.where(finished, eos_t, next_id)
            finished = finished | (next_id == eos_t)
        cur = torch.cat((cur, next_id.unsqueeze(1)), dim=1)
        n_gen += 1
        if early_stop and eos_token_id is not None and int(next_id.tolist()[0]) == int(eos_token_id):
            break
    elapsed = max(1e-9, time.perf_counter() - t0)
    return cur[:, int(prompt_ids.shape[1]) :], float(n_gen / elapsed)


@torch.no_grad()
def evaluate_split_think_answer_kl_v73(
    *,
    teacher_head: Any,
    student_head: Any,
    teacher_hidden_fn: Callable[..., torch.Tensor],
    student_hidden_fn: Callable[..., torch.Tensor],
    eval_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    think_start_id: Optional[int],
    think_end_id: Optional[int],
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 128,
    device: torch.device = torch.device("cpu"),
    path_label: str = "fast",
) -> Dict[str, Any]:
    """Evaluate Overall, ``<think>``-span, and Answer-span exact KL/PPL/Top-1 with 1 batched readout (`N4`, `N6`)."""
    prepared: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
    count_tensors: List[torch.Tensor] = []

    for inp_raw, doc_raw in eval_batches:
        inp_d = inp_raw.detach().to(device=device, dtype=torch.int64)
        doc_d = doc_raw.detach().to(device=device, dtype=torch.int64)
        if int(inp_d.shape[1]) < 2:
            continue
        same_doc = doc_d[:, :-1] == doc_d[:, 1:]
        c_ov = same_doc.to(dtype=torch.int64).sum()
        if think_start_id is not None and think_end_id is not None:
            tm, am = classify_think_answer_masks(
                inp_d, think_start_id=think_start_id, think_end_id=think_end_id, doc_ids=doc_d
            )
            c_tm = (tm[:, 1:] & same_doc).to(dtype=torch.int64).sum()
            c_am = (am[:, 1:] & same_doc).to(dtype=torch.int64).sum()
        else:
            tm, am = None, None
            c_tm = torch.zeros((), device=device, dtype=torch.int64)
            c_am = torch.zeros((), device=device, dtype=torch.int64)
        prepared.append((inp_d, doc_d, tm, am))
        count_tensors.append(torch.stack((c_ov, c_tm, c_am)))

    if not prepared:
        return {"overall": None, "think_span": None, "answer_span": None}

    # N4: ONE single batched readout across ALL batches (0 per-batch syncs!)
    counts_host = torch.stack(count_tensors, dim=0).tolist()
    overall_b: List[es73.EvalBatchV73] = []
    think_b: List[es73.EvalBatchV73] = []
    answer_b: List[es73.EvalBatchV73] = []
    for (inp_d, doc_d, tm, am), (n_ov, n_tm, n_am) in zip(prepared, counts_host):
        if n_ov > 0:
            overall_b.append(es73.EvalBatchV73(input_ids=inp_d, doc_ids=doc_d))
        if n_tm > 0 and tm is not None:
            think_b.append(es73.EvalBatchV73(input_ids=inp_d, doc_ids=doc_d, mask=tm))
        if n_am > 0 and am is not None:
            answer_b.append(es73.EvalBatchV73(input_ids=inp_d, doc_ids=doc_d, mask=am))

    domain_map: Dict[str, List[es73.EvalBatchV73]] = {}
    if overall_b:
        domain_map["overall"] = overall_b
    if think_b:
        domain_map["think_span"] = think_b
    if answer_b:
        domain_map["answer_span"] = answer_b
    if not domain_map:
        return {"overall": None, "think_span": None, "answer_span": None}

    res = es73.evaluate_multidomain_kl_ppl_v73(
        domain_map,
        teacher_head=teacher_head,
        student_head=student_head,
        teacher_hidden_fn=teacher_hidden_fn,
        student_hidden_fn=student_hidden_fn,
        shift_labels=True,
        vocab_chunk_size=vocab_chunk_size,
        tok_chunk_size=tok_chunk_size,
        path_label=path_label,
        device=device,
    )
    return {
        "overall": res["per_domain"].get("overall"),
        "think_span": res["per_domain"].get("think_span"),
        "answer_span": res["per_domain"].get("answer_span"),
    }


def evaluate_reasoning_prompts_v73(
    *,
    prompts: Sequence[Mapping[str, str]],
    tokenizer: Any,
    hidden_fn: Callable[[torch.Tensor], torch.Tensor],
    head: Union[vc73.TiedHeadTailVocabV73, nn.Linear, torch.Tensor],
    device: torch.device,
    max_new_tokens: int = 128,
    vocab_chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Run deterministic greedy reasoning generation and measure accuracy, coherence & tok/s."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    rows: List[Dict[str, Any]] = []
    n_correct = 0
    n_coherent = 0
    speeds: List[float] = []
    for item in prompts:
        p_ids = _encode_text_ids(tokenizer, item["prompt"])
        p_t = torch.tensor([p_ids], device=device, dtype=torch.int64)
        gen_ids, tps = greedy_generate_chunked(
            hidden_fn,
            head,
            p_t,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
            early_stop=False,
            vocab_chunk_size=vocab_chunk_size,
        )
        gen_list = [int(x) for x in gen_ids[0].tolist()]
        if eos_id is not None and int(eos_id) in gen_list:
            gen_list = gen_list[: gen_list.index(int(eos_id))]
        gen_text = tokenizer.decode(gen_list, skip_special_tokens=False)
        coh = analyze_think_coherence(gen_text)
        pred_ans = extract_final_numeric_answer(gen_text)
        exp_ans = _normalize_numeric_token(item["expected"])
        correct = bool(pred_ans is not None and exp_ans is not None and pred_ans == exp_ans)
        n_correct += int(correct)
        n_coherent += int(coh["coherent"])
        speeds.append(tps)
        rows.append(
            {
                "id": str(item["id"]),
                "expected": exp_ans,
                "predicted": pred_ans,
                "correct": correct,
                "coherence": coh,
                "decode_tok_s": float(tps),
            }
        )
    n_tot = max(1, len(rows))
    return {
        "n_prompts": len(rows),
        "exact_answer_accuracy": float(n_correct / float(n_tot)),
        "coherence_rate": float(n_coherent / float(n_tot)),
        "mean_decode_tok_s": float(sum(speeds) / float(n_tot)),
        "per_prompt": rows,
    }


def _build_tagged_reasoning_val_batches(
    tokenizer: Any,
    *,
    reasoning_val_jsonl: Optional[Path] = None,
    max_seq_len: int = 512,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], str]:
    """Build tagged ``<think>...</think>`` validation batches for full runs (`B17`)."""
    if reasoning_val_jsonl is not None:
        fp = Path(reasoning_val_jsonl)
        if not fp.is_file():
            raise FileNotFoundError(f"--reasoning-val-jsonl not found: {fp}")
        texts = [
            str(json.loads(ln)["text"])
            for ln in fp.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        src_lbl = f"external_reasoning_jsonl:{fp.name}"
    else:
        texts = list(DEFAULT_TAGGED_REASONING_VAL_TEXTS)
        src_lbl = "builtin_tagged_reasoning_exemplars"

    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for idx, txt in enumerate(texts):
        ids = _encode_text_ids(tokenizer, txt)[:max_seq_len]
        if len(ids) < 2:
            continue
        t_ten = torch.tensor([ids], dtype=torch.long)
        d_ten = torch.full((1, len(ids)), idx, dtype=torch.long)
        batches.append((t_ten, d_ten))
    return batches, src_lbl


# =============================================================================
# 5. End-to-End Streaming Pipeline (`--smoke` CPU & Full `Qwen/Qwen3.5-4B` L4)
# =============================================================================


def _build_smoke_thinking_teacher_and_data(
    *, seed: int, device: torch.device, non_unit_final_norm: bool = True
) -> Tuple[
    mb70.QwenHybridTeacher,
    List[Tuple[torch.Tensor, torch.Tensor]],
    List[Tuple[torch.Tensor, torch.Tensor]],
    List[Tuple[torch.Tensor, torch.Tensor]],
    int,
    int,
]:
    """Synthetic tied-embedding hybrid teacher with non-unit ``final_norm`` (`B4`) and ``<think>`` spans."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    think_start_id, think_end_id = 1, 2
    cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=96,
        hidden_size=32,
        n_macro_blocks=2,
        delta_per_macro=2,
        ffn_size=64,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        conv_kernel_size=4,
        attn_num_q_heads=2,
        attn_num_kv_heads=2,
        attn_head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=1.0e4,
        rms_norm_eps=1.0e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    teacher = mb70.QwenHybridTeacher(cfg).to(device=device, dtype=torch.float32)
    if non_unit_final_norm:
        # B4: Non-unit trained final_norm weight so tied compilation path is ALWAYS exercised!
        with torch.no_grad():
            teacher.final_norm.weight.copy_(torch.randn_like(teacher.final_norm.weight) * 0.15 + 0.125)
    teacher.eval()

    def _make_think_batches(n_b: int, seq_len: int = 32) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_b):
            x = torch.randint(3, cfg.vocab_size, (2, seq_len), generator=gen, dtype=torch.int64)
            x[:, 4] = think_start_id
            x[:, 18] = think_end_id
            doc = torch.zeros((2, seq_len), dtype=torch.int64)
            out.append((x.to(device=device), doc.to(device=device)))
        return out

    return teacher, _make_think_batches(4), _make_think_batches(4), _make_think_batches(2), think_start_id, think_end_id


def _vram_snapshot_mb(device: torch.device) -> Optional[Dict[str, float]]:
    """Record live allocated, reserved, AND per-stage peak VRAM (`N8`)."""
    if device.type == "cuda" and torch.cuda.is_available():
        mb = 1024.0 * 1024.0
        return {
            "allocated_mb": float(torch.cuda.memory_allocated(device) / mb),
            "reserved_mb": float(torch.cuda.memory_reserved(device) / mb),
            "stage_peak_mb": float(torch.cuda.max_memory_allocated(device) / mb),
        }
    return None


def _reset_stage_peak(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _validate_cli_args_upfront(args: argparse.Namespace) -> torch.device:
    """Validate ALL CLI hyperparameters BEFORE any expensive HF model loading (`N2`)."""
    dev = _resolve_device_strict(args.device)
    if isinstance(args.seed, bool) or int(args.seed) < 0:
        raise ValueError(f"--seed must be a non-negative integer, got {args.seed!r}")
    if isinstance(args.target_compression, bool) or not math.isfinite(args.target_compression) or not (0.0 < args.target_compression < 0.70):
        raise ValueError(f"--target-compression must lie in (0, 0.70), got {args.target_compression!r}")
    if args.teacher_topk < 1 or args.heal_steps < 0 or args.vocab_chunk_size < 1 or args.tok_chunk_size < 1:
        raise ValueError("teacher-topk, heal-steps, vocab-chunk-size, tok-chunk-size out of range")
    if args.seq_len < 16 or args.batch_size < 1 or args.calib_batches < 1 or args.heal_batches < 1 or args.val_batches < 1:
        raise ValueError("seq-len (>=16), batch-size, calib-batches, heal-batches, val-batches must be positive")
    if not (math.isfinite(args.heal_lr) and args.heal_lr > 0.0):
        raise ValueError(f"--heal-lr must be positive finite float, got {args.heal_lr!r}")
    if not (math.isfinite(args.heal_wd) and args.heal_wd >= 0.0):
        raise ValueError(f"--heal-wd must be finite >= 0, got {args.heal_wd!r}")
    if args.max_new_tokens < 1:
        raise ValueError(f"--max-new-tokens must be >= 1, got {args.max_new_tokens!r}")
    if args.heal_scope not in ("all", "ffn_and_norms", "blockwise"):
        raise ValueError(f"Unsupported --heal-scope {args.heal_scope!r}")
    if args.path_label not in PATH_LABEL_CHOICES:
        raise ValueError(f"--path-label must be one of {PATH_LABEL_CHOICES}, got {args.path_label!r}")
    if args.vocab_compile_device not in ("auto", "gpu", "cpu"):
        raise ValueError(f"--vocab-compile-device must be 'auto', 'gpu', or 'cpu', got {args.vocab_compile_device!r}")
    if not (math.isfinite(args.vram_budget_gib) and args.vram_budget_gib > 0.0):
        raise ValueError(f"--vram-budget-gib must be positive finite, got {args.vram_budget_gib!r}")
    return dev


def run_pilot_4b_thinking(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the full streaming compile -> unload teacher -> cached top-K O6 heal -> eval pipeline."""
    dev = _validate_cli_args_upfront(args)
    _reset_stage_peak(dev)
    t_start = time.perf_counter()

    tokenizer: Any = None
    hf_load_meta: Optional[Dict[str, Any]] = None
    reasoning_val_b: List[Tuple[torch.Tensor, torch.Tensor]] = []
    reasoning_val_source: Optional[str] = None

    if args.smoke:
        teacher, calib_b, heal_b, val_b, think_s_id, think_e_id = _build_smoke_thinking_teacher_and_data(
            seed=args.seed, device=dev, non_unit_final_norm=True
        )
        v_chunk = min(args.vocab_chunk_size, 24)
        k_cache = min(args.teacher_topk, 24)
        dp_quantum = 8
        max_ffn_x = 128
        gp_win, gp_page = 8, 4
        cache_dt = torch.float32
        ds_prov = [
            es73.DatasetProvenanceV73(
                "smoke_thinking_synthetic", "synthetic", "math", int(sum(int(x.numel()) for x, _ in val_b))
            )
        ]
    else:
        teacher_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        teacher, tokenizer, hf_load_meta = load_hf_qwen35_teacher_streaming(
            args.model_id, device=dev, teacher_dtype=teacher_dt, cache_dir=args.cache_dir
        )
        calib_b, heal_b, val_b, ds_meta = pilot.load_wikitext2_batches(
            tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            calib_batches_n=args.calib_batches,
            heal_batches_n=args.heal_batches,
            val_batches_n=args.val_batches,
            cache_dir=args.cache_dir,
        )
        think_s_id, think_e_id = _resolve_think_tag_ids(tokenizer)
        # B17: Always supply tagged <think>...</think> validation batches in full mode when tags resolve!
        if think_s_id is not None and think_e_id is not None:
            reasoning_val_b, reasoning_val_source = _build_tagged_reasoning_val_batches(
                tokenizer, reasoning_val_jsonl=args.reasoning_val_jsonl, max_seq_len=args.seq_len
            )
        v_chunk = int(args.vocab_chunk_size)
        k_cache = int(args.teacher_topk)
        dp_quantum = 128
        max_ffn_x = 512
        gp_win, gp_page = 256, 16
        cache_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        ds_prov = [
            es73.DatasetProvenanceV73(
                "Salesforce/wikitext:wikitext-2-raw-v1",
                "validation",
                "prose",
                int(ds_meta.get("val_tokens", sum(int(x.numel()) for x, _ in val_b))),
            )
        ]
        if reasoning_val_b and reasoning_val_source is not None:
            ds_prov.append(
                es73.DatasetProvenanceV73(
                    reasoning_val_source,
                    "validation_tagged_reasoning",
                    "math",
                    int(sum(int(x.numel()) for x, _ in reasoning_val_b)),
                )
            )

    t_cfg = teacher.cfg
    # N9: Fail closed if teacher is untied rather than silently tying output weight onto input!
    if not bool(t_cfg.tie_word_embeddings):
        raise ValueError("pilot_qwen35_4b_thinking_v73 requires tie_word_embeddings=True on the teacher")
    teacher_counts = exact_teacher_text_param_count(t_cfg)
    dp_plan = resolve_dp_plan_for_compression(
        t_cfg, target_compression=args.target_compression, device=dev, attn_mode=args.attn_mode
    )

    # Combine prose validation + tagged reasoning validation for split think/answer eval (B17)
    all_val_b = list(val_b) + list(reasoning_val_b)

    # Stage A: Streamed Teacher S2 Sketch + Vocab Metrics + One-Pass Top-K Cache (CPU pinned)
    t_a0 = time.perf_counter()
    sketch = tr70.collect_s2_sketch(
        teacher,
        calib_b,
        device=dev,
        return_device="cpu",
        max_sketch_vram_mb=1536.0,
        max_ffn_x_samples=max_ffn_x,
    )
    with torch.no_grad():
        cal_h_list = [
            forward_teacher_backbone_h_post(teacher, x.to(dev), doc_ids=d.to(dev))[:, :-1, :].reshape(-1, t_cfg.hidden_size)
            for x, d in calib_b
        ]
        cal_id_list = [x.to(dev)[:, :-1].reshape(-1) for x, _ in calib_b]
    v_metrics = vc73.collect_vocab_metrics_streamed_v73(
        teacher.embed_tokens.weight.detach(),
        cal_h_list,
        input_id_batches=cal_id_list,
        default_h_in_eye=True,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=args.tok_chunk_size,
        device=dev,
    )
    del cal_h_list, cal_id_list
    train_topk_cache = build_cached_teacher_topk_dataset(
        teacher,
        heal_b,
        topk=k_cache,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=args.tok_chunk_size,
        cache_dtype=cache_dt,
        device=dev,
        pin_memory=(dev.type == "cuda"),
    )
    val_topk_cache = build_cached_teacher_topk_dataset(
        teacher,
        val_b,
        topk=k_cache,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=args.tok_chunk_size,
        cache_dtype=cache_dt,
        device=dev,
        pin_memory=(dev.type == "cuda"),
    )
    teacher_dt = teacher.embed_tokens.weight.dtype
    with torch.no_grad():
        val_t_hiddens_cpu = [
            forward_teacher_backbone_h_post(teacher, x.to(dev), doc_ids=d.to(dev)).detach().to(device="cpu")
            for x, d in all_val_b
        ]
    t_head_weight_cpu = teacher.lm_head.weight.detach().to(device="cpu").clone()
    reasoning_teacher: Optional[Dict[str, Any]] = None
    if tokenizer is not None and args.eval_reasoning:
        reasoning_teacher = evaluate_reasoning_prompts_v73(
            prompts=DEFAULT_THINKING_PROMPTS_V73,
            tokenizer=tokenizer,
            hidden_fn=lambda x: forward_teacher_backbone_h_post(teacher, x),
            head=teacher.lm_head,
            device=dev,
            max_new_tokens=args.max_new_tokens,
            vocab_chunk_size=v_chunk,
        )
    stage_a_s = time.perf_counter() - t_a0
    vram_stage_a = _vram_snapshot_mb(dev)

    # Stage B1: Offload teacher to CPU BEFORE Core Compile (B5: 0 GiB teacher/student on GPU during FP64 OBS!)
    _reset_stage_peak(dev)
    t_b0 = time.perf_counter()
    s_cfg = build_student_config_from_teacher(
        t_cfg,
        per_layer_ffn_sizes=dp_plan["ffn_widths"],
        attn_mode=args.attn_mode,
        window_size=gp_win,
        page_size=gp_page,
        sink_tokens=4,
        page_outliers=1,
    )
    stage_b1_vram_est = estimate_stage_b1_compile_vram_bytes(
        t_cfg,
        s_cfg,
        teacher_dt,
        max_ffn_x_samples=max_ffn_x,
        offload_teacher_to_cpu=(dev.type == "cuda"),
    )
    if (
        dev.type == "cuda"
        and stage_b1_vram_est["estimated_peak_vram_gib"] > float(args.vram_budget_gib)
        and not args.allow_over_vram_budget
    ):
        raise ValueError(
            f"Stage B1 estimated GPU peak {stage_b1_vram_est['estimated_peak_vram_gib']:.2f} GiB > "
            f"--vram-budget-gib={args.vram_budget_gib:.2f}"
        )
    if dev.type == "cuda":
        # B5: Teacher + built full-vocab student stay in CPU RAM (0.0 GiB VRAM); sketch is already on CPU;
        # compile_atg_transport_v70 executes layerwise FP64 OBS math on CUDA (`compute_device=dev`) at ~3.5 GiB peak!
        teacher.to(device="cpu")
        gc.collect()
        torch.cuda.empty_cache()
    t_trans_cfg = tr70.TransportConfig(
        mode="s2_atg_full",
        use_downstream_metric=True,
        swiglu_compress_mode="obs_hybrid",
        enable_nonuniform_ffn_dp=False,
        ffn_dp_quantum=dp_quantum,
        seed=args.seed,
        compute_device=dev,
    )
    comp_res = tr70.compile_atg_transport_v70(
        teacher, s_cfg, sketch=sketch, transport_cfg=t_trans_cfg, dtype=teacher_dt, compute_device=dev
    )
    core_macro_blocks = comp_res.student.macro_blocks
    core_final_norm = comp_res.student.final_norm
    comp_res.student.embed_tokens = None  # type: ignore[assignment]
    comp_res.student.lm_head = None  # type: ignore[assignment]

    # B19: Real weakref verification of teacher destruction (NEVER hardcoded!)
    teacher_wref = weakref.ref(teacher)
    del teacher, sketch, comp_res
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    teacher_unloaded_before_vocab = bool(teacher_wref() is None)
    if not teacher_unloaded_before_vocab:
        raise RuntimeError("Teacher object remained referenced after Stage B1 unload!")
    vram_stage_b1 = _vram_snapshot_mb(dev)

    # Stage B2: Offload Core to CPU during 2-Tier Vocab Compile to keep peak VRAM <= 18 GiB (B5!)
    _reset_stage_peak(dev)
    if dev.type == "cuda":
        core_macro_blocks.to(device="cpu")
        core_final_norm.to(device="cpu")
        gc.collect()
        torch.cuda.empty_cache()

    v_head_use = int(dp_plan["vocab_v_head"])
    r_single_use = int(dp_plan["vocab_r_single"])
    v_sz_int, d_m_int = int(t_cfg.vocab_size), int(t_cfg.hidden_size)
    r_mid_est = min(d_m_int - 1, max(r_single_use + 1, int(round(r_single_use * 4.0 / 3.0)))) if r_single_use > 0 else 0
    v_tail_int = max(0, v_sz_int - v_head_use)
    est_vocab_fp64_gib = float((4.0 * v_sz_int * d_m_int * 8 + 3.0 * v_tail_int * r_mid_est * 8) / (1024.0**3))

    if dev.type == "cpu" or args.vocab_compile_device == "cpu":
        vc_dev = torch.device("cpu")
    elif args.vocab_compile_device == "gpu":
        if est_vocab_fp64_gib > float(args.vram_budget_gib) and not args.allow_over_vram_budget:
            raise ValueError(
                f"--vocab-compile-device=gpu estimated FP64 ALS peak {est_vocab_fp64_gib:.2f} GiB > "
                f"--vram-budget-gib={args.vram_budget_gib:.2f}; use --vocab-compile-device=auto or cpu"
            )
        vc_dev = dev
    else:
        # auto: run on GPU if FP64 ALS working set fits safely inside 85% of VRAM budget, else host RAM!
        vc_dev = dev if est_vocab_fp64_gib <= 0.85 * float(args.vram_budget_gib) else torch.device("cpu")

    v_metrics_vc = vc73.VocabMetricsV73(
        h_out=v_metrics.h_out.to(device=vc_dev),
        p_out=v_metrics.p_out.to(device=vc_dev),
        h_in=None if v_metrics.h_in is None else v_metrics.h_in.to(device=vc_dev),
        p_in=None if v_metrics.p_in is None else v_metrics.p_in.to(device=vc_dev),
        n_tokens=v_metrics.n_tokens,
    )
    del v_metrics
    t_head_vc = t_head_weight_cpu.to(device=vc_dev)
    tr_h_out = float(torch.trace(v_metrics_vc.h_out).item())
    tr_h_in = float(torch.trace(v_metrics_vc.h_in).item()) if v_metrics_vc.h_in is not None else float(d_m_int)
    auto_lambda_in = float(0.25 * tr_h_out / max(1.0e-12, tr_h_in))

    if r_single_use > 0 and v_head_use < v_sz_int:
        r_mid_2t = min(d_m_int - 1, max(r_single_use + 1, int(round(r_single_use * 4.0 / 3.0))))
        r_far_2t = max(1, min(r_single_use - 1, int(round(r_single_use * 2.0 / 3.0))))
        if r_far_2t < r_single_use < r_mid_2t:
            v_mid_2t, _, _ = vc73.compute_matched_two_tier_split(v_tail_int, d_m_int, r_single_use, r_mid_2t, r_far_2t)
            vocab_mod: Union[vc73.TiedHeadTailVocabV73, nn.Linear] = vc73.compile_tied_head_tail_vocab_v73(
                t_head_vc,
                v_metrics_vc,
                v_head=v_head_use,
                r_mid=r_mid_2t,
                v_mid=v_mid_2t,
                r_far=r_far_2t,
                lambda_in=auto_lambda_in,
                target_dtype=teacher_dt,
            ).module
        else:
            vocab_mod = vc73.compile_tied_head_tail_vocab_v73(
                t_head_vc,
                v_metrics_vc,
                v_head=v_head_use,
                r_mid=r_single_use,
                lambda_in=auto_lambda_in,
                target_dtype=teacher_dt,
            ).module
    else:
        vocab_mod = nn.Linear(d_m_int, v_sz_int, bias=False, device=vc_dev, dtype=teacher_dt)
        with torch.no_grad():
            vocab_mod.weight.copy_(t_head_vc)
    del v_metrics_vc, t_head_vc
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Restore BF16 core + compact BF16 vocab onto target device
    if dev.type == "cuda":
        core_macro_blocks.to(device=dev)
        core_final_norm.to(device=dev)
        vocab_mod.to(device=dev)

    student = ChordV73TiedStudentModel(s_cfg, core_macro_blocks, core_final_norm, vocab_mod)
    dyadic_cfg_used: Optional[gp73.SubquadraticDyadicConfig] = None
    if args.attn_mode == "grouped_paged":
        dyadic_cfg_used = install_dyadic_k9_attention_inplace(
            student,
            sink_tokens=4,
            window_size=gp_win,
            page_size=gp_page,
            certified_path=(args.path_label == "certified"),
        )
    student_counts = student.count_parameters()
    # B2: Hard post-construction budget enforcement!
    if int(student_counts["total_params"]) > int(dp_plan["budget_params"]):
        raise RuntimeError(
            f"Deployed student_counts['total_params']={student_counts['total_params']:,} "
            f"exceeds DP budget_params={dp_plan['budget_params']:,}!"
        )

    # B5: Preflight O6 healing VRAM budget check!
    heal_vram_est = estimate_o6_healing_vram_bytes(student, args.heal_scope)
    if (
        dev.type == "cuda"
        and args.heal_steps > 0
        and heal_vram_est["estimated_peak_vram_gib"] > float(args.vram_budget_gib)
        and not args.allow_over_vram_budget
    ):
        raise ValueError(
            f"--heal-scope={args.heal_scope!r} estimated peak VRAM {heal_vram_est['estimated_peak_vram_gib']:.2f} GiB "
            f"> --vram-budget-gib={args.vram_budget_gib:.2f}; use --heal-scope=blockwise or pass --allow-over-vram-budget"
        )

    @torch.no_grad()
    def _eval_split_against_cached_teacher(head_gpu: torch.Tensor) -> Dict[str, Any]:
        student.eval()
        prepared: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        cnt_t: List[torch.Tensor] = []
        for (inp_raw, doc_raw), ht_cpu in zip(all_val_b, val_t_hiddens_cpu):
            inp_d = inp_raw.to(device=dev, dtype=torch.int64)
            doc_d = doc_raw.to(device=dev, dtype=torch.int64)
            if int(inp_d.shape[1]) < 2:
                continue
            ht_d = ht_cpu.to(device=dev)
            hs_d = student.forward_backbone(inp_d, doc_ids=doc_d, use_checkpoint=False)
            same_doc = doc_d[:, :-1] == doc_d[:, 1:]
            c_ov = same_doc.to(dtype=torch.int64).sum()
            if think_s_id is not None and think_e_id is not None:
                tm, am = classify_think_answer_masks(
                    inp_d, think_start_id=think_s_id, think_end_id=think_e_id, doc_ids=doc_d
                )
                c_tm = (tm[:, 1:] & same_doc).to(dtype=torch.int64).sum()
                c_am = (am[:, 1:] & same_doc).to(dtype=torch.int64).sum()
            else:
                tm, am = None, None
                c_tm = torch.zeros((), device=dev, dtype=torch.int64)
                c_am = torch.zeros((), device=dev, dtype=torch.int64)
            prepared.append((inp_d, doc_d, ht_d, hs_d, tm, am))
            cnt_t.append(torch.stack((c_ov, c_tm, c_am)))

        if not prepared:
            return {"overall": None, "think_span": None, "answer_span": None}
        # N4: Single batched host readout across all validation batches!
        counts_host = torch.stack(cnt_t, dim=0).tolist()
        dom_b: Dict[str, List[es73.EvalBatchV73]] = {"overall": [], "think_span": [], "answer_span": []}
        for (inp_d, doc_d, ht_d, hs_d, tm, am), (n_ov, n_tm, n_am) in zip(prepared, counts_host):
            if n_ov > 0:
                dom_b["overall"].append(es73.EvalBatchV73(h_teacher=ht_d, h_student=hs_d, target_ids=inp_d, doc_ids=doc_d))
            if n_tm > 0 and tm is not None:
                dom_b["think_span"].append(
                    es73.EvalBatchV73(h_teacher=ht_d, h_student=hs_d, target_ids=inp_d, doc_ids=doc_d, mask=tm)
                )
            if n_am > 0 and am is not None:
                dom_b["answer_span"].append(
                    es73.EvalBatchV73(h_teacher=ht_d, h_student=hs_d, target_ids=inp_d, doc_ids=doc_d, mask=am)
                )
        nonempty = {k: v for k, v in dom_b.items() if len(v) > 0}
        if not nonempty:
            return {"overall": None, "think_span": None, "answer_span": None}
        ev_raw = es73.evaluate_multidomain_kl_ppl_v73(
            nonempty,
            teacher_head=head_gpu,
            student_head=student.vocab,
            shift_labels=True,
            vocab_chunk_size=v_chunk,
            tok_chunk_size=args.tok_chunk_size,
            path_label=args.path_label,
            device=dev,
        )
        return {
            "overall": ev_raw["per_domain"].get("overall"),
            "think_span": ev_raw["per_domain"].get("think_span"),
            "answer_span": ev_raw["per_domain"].get("answer_span"),
        }

    t_head_eval0 = t_head_weight_cpu.to(device=dev)
    eval_zero_backprop = _eval_split_against_cached_teacher(t_head_eval0)
    del t_head_eval0
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    reasoning_compiled: Optional[Dict[str, Any]] = None
    if tokenizer is not None and args.eval_reasoning:
        reasoning_compiled = evaluate_reasoning_prompts_v73(
            prompts=DEFAULT_THINKING_PROMPTS_V73,
            tokenizer=tokenizer,
            hidden_fn=lambda x: student.forward_backbone(x, use_checkpoint=False),
            head=student.vocab,
            device=dev,
            max_new_tokens=args.max_new_tokens,
            vocab_chunk_size=v_chunk,
        )
    stage_b_s = time.perf_counter() - t_b0
    vram_stage_b2 = _vram_snapshot_mb(dev)

    # Stage C: AdamW-Free `O6` Healing on Cached Top-K + Tail KL (ONLY 1 Student in VRAM!)
    _reset_stage_peak(dev)
    teacher_unloaded_before_healing = bool(teacher_wref() is None)
    heal_report = heal_student_o6_cached_topk(
        student,
        train_topk_cache,
        val_cache=val_topk_cache,
        steps=args.heal_steps,
        lr=args.heal_lr,
        weight_decay=args.heal_wd,
        heal_scope=args.heal_scope,
        use_checkpoint=not args.no_checkpoint,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=args.tok_chunk_size,
        device=dev,
        path_label=args.path_label,
    )
    vram_stage_c = _vram_snapshot_mb(dev)

    # Stage D: Post-Healing Full-Vocab Split KL/PPL Eval
    _reset_stage_peak(dev)
    t_head_eval1 = t_head_weight_cpu.to(device=dev)
    eval_healed = _eval_split_against_cached_teacher(t_head_eval1)
    del t_head_eval1
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    reasoning_healed: Optional[Dict[str, Any]] = None
    if tokenizer is not None and args.eval_reasoning:
        reasoning_healed = evaluate_reasoning_prompts_v73(
            prompts=DEFAULT_THINKING_PROMPTS_V73,
            tokenizer=tokenizer,
            hidden_fn=lambda x: student.forward_backbone(x, use_checkpoint=False),
            head=student.vocab,
            device=dev,
            max_new_tokens=args.max_new_tokens,
            vocab_chunk_size=v_chunk,
        )
    vram_stage_d = _vram_snapshot_mb(dev)

    stage_peaks = [
        s["stage_peak_mb"]
        for s in (vram_stage_a, vram_stage_b1, vram_stage_b2, vram_stage_c, vram_stage_d)
        if s is not None
    ]
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_4B_V73,
        "mode": "smoke" if args.smoke else "full",
        "path_label": args.path_label,
        "hf_load_metadata": hf_load_meta,
        "teacher_param_counts": teacher_counts,
        "student_param_counts": student_counts,
        "deployed_total_cut_pct": float(
            100.0 * (teacher_counts["total_params"] - student_counts["total_params"]) / float(teacher_counts["total_params"])
        ),
        "deployed_within_dp_budget": bool(student_counts["total_params"] <= dp_plan["budget_params"]),
        "joint_bellman_dp_plan": dp_plan,
        "vocab_compile_device_used": str(vc_dev),
        "vocab_compile_est_fp64_gib": est_vocab_fp64_gib,
        "lambda_in_used": auto_lambda_in,
        "stage_b1_compile_vram_estimate": stage_b1_vram_est,
        "o6_healing_vram_estimate": heal_vram_est,
        "dyadic_grouped_paged_cfg": None if dyadic_cfg_used is None else {
            "sink_tokens": int(dyadic_cfg_used.sink_tokens),
            "window_size": int(dyadic_cfg_used.window_size),
            "page_size": int(dyadic_cfg_used.page_size),
            "k_total": int(dyadic_cfg_used.k_total),
            "num_dir_inv": int(dyadic_cfg_used.num_dir_inv),
            "num_dir_full": int(dyadic_cfg_used.num_dir_full),
            "certified_path": bool(args.path_label == "certified"),
        },
        "teacher_unloaded_before_vocab_compile": teacher_unloaded_before_vocab,
        "teacher_unloaded_before_healing": teacher_unloaded_before_healing,
        "reasoning_val_source": reasoning_val_source,
        "eval_zero_backprop": eval_zero_backprop,
        "o6_healing": heal_report,
        "eval_healed": eval_healed,
        "reasoning": {
            "teacher": reasoning_teacher,
            "compiled_zero_backprop": reasoning_compiled,
            "healed_o6": reasoning_healed,
        },
        "vram_mb": {
            "stage_a_calib_and_topk_cache": vram_stage_a,
            "stage_b1_core_compile_and_teacher_unload": vram_stage_b1,
            "stage_b2_vocab_compile_and_init_eval": vram_stage_b2,
            "stage_c_o6_healing": vram_stage_c,
            "stage_d_final_eval": vram_stage_d,
            "max_stage_peak_mb": max(stage_peaks) if stage_peaks else None,
        },
        "wall_s": {
            "stage_a_calib_and_topk_cache": float(stage_a_s),
            "stage_b_compile_and_unload": float(stage_b_s),
            "stage_c_o6_healing": float(heal_report["wall_s"]),
            "total": float(time.perf_counter() - t_start),
        },
        "provenance": es73.build_provenance_metadata(
            device=dev,
            datasets=ds_prov,
            teacher_config=t_cfg,
            student_config=s_cfg,
            seeds={"main": int(args.seed)},
            student_path_label=args.path_label,
            repo_root=REPO_ROOT,
            extra_dependency_files=(Path(__file__).resolve(), V70_DIR / "chord_v70_macroblock.py"),
            notes={
                "heal_scope": args.heal_scope,
                "teacher_topk": int(k_cache),
                "attn_mode": args.attn_mode,
                "target_compression": float(args.target_compression),
                "hf_commit_hash": None if hf_load_meta is None else hf_load_meta.get("hf_commit_hash"),
                "hf_parity_verified": None if hf_load_meta is None else hf_load_meta.get("verified"),
            },
        ),
    }
    es73.assert_strict_rfc8259_json(report)
    if args.output is not None:
        # N10: Do NOT mutate the returned report after atomic write so in-memory dict == serialized file!
        es73.save_json_atomic(args.output, report)
    return report


# =============================================================================
# 6. Comprehensive CPU & FakeTensorMode `--self-test` (Covering B1-B20!)
# =============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify exact 4B deployable DP, KL B6-B12, O6 B13-B15, think B16-B17, real-backbone K=9 & #666 purity!"""
    from unittest import mock
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    cpu = torch.device("cpu")

    # 1. B1 + B2: Exact 4B parameter count, RMSNorm-offset invariance, & deployable DP budget parity!
    cfg_4b = qwen35_4b_config()
    cnt_4b = exact_teacher_text_param_count(cfg_4b)
    assert cnt_4b["total_params"] == 4_205_751_296, f"4B total mismatch: {cnt_4b}"
    plan_4b_t = resolve_dp_plan_for_compression(cfg_4b, target_compression=0.20, device=cpu)
    plan_4b_f = resolve_dp_plan_for_compression(dc_replace(cfg_4b, rmsnorm_unit_offset=False), target_compression=0.20, device=cpu)
    assert plan_4b_t["vocab_option"] == plan_4b_f["vocab_option"]
    assert plan_4b_t["selected_total_params"] == plan_4b_f["selected_total_params"]
    assert plan_4b_t["ffn_widths"] == plan_4b_f["ffn_widths"]
    assert plan_4b_t["certificate_valid"] is True and plan_4b_t["cut_pct"] >= 20.0
    # Verify deployable Chord core + vocab matches selected_total_params identically (0 discrepancy!)
    s4_cfg = build_student_config_from_teacher(cfg_4b, per_layer_ffn_sizes=plan_4b_t["ffn_widths"])
    assert s4_cfg.absorbed_rms_gains is False
    v4_p = vc73.vocab_storage_params(
        cfg_4b.hidden_size, plan_4b_t["vocab_v_head"], cfg_4b.vocab_size - plan_4b_t["vocab_v_head"], plan_4b_t["vocab_r_single"]
    )
    deployed_4b = int(s4_cfg.parameter_summary()["core_params"]) + int(v4_p)
    assert deployed_4b == plan_4b_t["selected_total_params"] <= plan_4b_t["budget_params"], (
        f"4B deployed {deployed_4b} != DP {plan_4b_t['selected_total_params']} (budget {plan_4b_t['budget_params']})"
    )

    # 2. B6-B12: Exact Lump-Tail KL, zero-rank bias gradcheck, gap=40/100, BF16/FP16 >= 0, ±1e16 bwd, masked NaN/-1, bad IDs!
    gen = torch.Generator(device="cpu").manual_seed(42)
    v_sz, d_m, m_rows = 32, 12, 6
    lin_t = nn.Linear(d_m, v_sz, bias=True, dtype=torch.float64)
    with torch.no_grad():
        lin_t.weight.copy_(torch.randn((v_sz, d_m), generator=gen, dtype=torch.float64) * 0.4)
        lin_t.bias.copy_(torch.randn((v_sz,), generator=gen, dtype=torch.float64) * 0.1)
    tied_s = vc73.TiedHeadTailVocabV73(
        v_sz, d_m, v_head=8, r_mid=6, v_mid=12, r_far=3, perm=torch.randperm(v_sz, generator=gen), bias=True, dtype=torch.float64
    )
    with torch.no_grad():
        tied_s.e_head.copy_(torch.randn_like(tied_s.e_head) * 0.3)
        tied_s.b_tail.copy_(torch.randn_like(tied_s.b_tail) * 0.3)
        tied_s.u_mid.copy_(torch.randn_like(tied_s.u_mid) * 0.3)
        tied_s.u_far.copy_(torch.randn_like(tied_s.u_far) * 0.3)
        assert tied_s.bias is not None
        tied_s.bias.copy_(torch.randn_like(tied_s.bias) * 0.1)

    h_t = torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    h_s = h_t + torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64) * 0.15
    temp_test = 1.25
    with torch.no_grad():
        lpt_full = F.log_softmax(lin_t(h_t) / temp_test, dim=-1)
        lps_full = F.log_softmax(tied_s.lm_head(h_s) / temp_test, dim=-1)
        kl_full_oracle = float((torch.exp(lpt_full) * (lpt_full - lps_full)).sum(dim=-1).mean().tolist())

    vals_v, ids_v = torch.topk(lpt_full, v_sz, dim=-1)
    kl_kv = float(
        cached_topk_tail_kl_loss(
            tied_s, h_s, ids_v, vals_v, torch.zeros((m_rows,), dtype=torch.float64), temperature=temp_test, vocab_chunk_size=7, tok_chunk_size=4
        ).tolist()
    )
    kv_err = abs(kl_kv - kl_full_oracle)
    assert kv_err < 1e-12, f"K==V mismatch: err={kv_err}"

    prev_kl = 0.0
    for k_sub in (4, 12, 24, v_sz):
        vk, ik = torch.topk(lpt_full, k_sub, dim=-1)
        p_tail_k = (1.0 - torch.exp(vk).sum(dim=-1)).clamp(min=0.0) if k_sub < v_sz else torch.zeros((m_rows,), dtype=torch.float64)
        kl_k = float(
            cached_topk_tail_kl_loss(
                tied_s, h_s, ik, vk, p_tail_k, temperature=temp_test, vocab_chunk_size=7, tok_chunk_size=4
            ).tolist()
        )
        assert -1e-12 <= kl_k and kl_k >= prev_kl - 1e-12 and kl_k <= kl_full_oracle + 1e-12
        prev_kl = kl_k

    # Full gradcheck: 2-tier tied, linear, AND B6 zero-rank tiers (r_mid=0 & r_far=0 with bias=True!)
    h_gc = torch.randn((3, d_m), generator=gen, dtype=torch.float64, requires_grad=True)
    vk_gc, ik_gc = torch.topk(lpt_full[:3], 6, dim=-1)
    pt_gc = (1.0 - torch.exp(vk_gc).sum(dim=-1)).clamp(min=0.0)
    assert torch.autograd.gradcheck(
        lambda h_in, eh, bt, um, uf, bi: cached_topk_tail_kl_loss(
            tied_s, h_in, ik_gc, vk_gc, pt_gc, temperature=1.25, vocab_chunk_size=7, tok_chunk_size=2
        ),
        (h_gc, tied_s.e_head, tied_s.b_tail, tied_s.u_mid, tied_s.u_far, tied_s.bias),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda h_in, w_in, b_in: cached_topk_tail_kl_loss(
            lin_t, h_in, ik_gc, vk_gc, pt_gc, temperature=1.25, vocab_chunk_size=7, tok_chunk_size=2
        ),
        (h_gc, lin_t.weight, lin_t.bias),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )
    # B6: r_mid=0 + bias=True (with v_head=1 AND v_head=0!) and r_far=0 + v_far>0 + bias=True
    for vh_z, rm_z, vm_z, rf_z in ((1, 0, 2, 0), (0, 0, 3, 0), (1, 1, 1, 0)):
        tz = vc73.TiedHeadTailVocabV73(3, 1, vh_z, rm_z, v_mid=vm_z, r_far=rf_z, bias=True, dtype=torch.float64)
        with torch.no_grad():
            if tz.v_head > 0:
                tz.e_head.fill_(0.2)
            assert tz.bias is not None
            tz.bias.copy_(torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64))
        hz = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        active_ps = [p for p in tz.parameters() if p.numel() > 0]
        assert torch.autograd.gradcheck(
            lambda x, *_: cached_topk_tail_kl_loss(
                tz, x, torch.tensor([[0]], dtype=torch.int64), torch.tensor([[0.5]], dtype=torch.float64).log(), torch.tensor([0.5], dtype=torch.float64), vocab_chunk_size=1
            ),
            (hz, *active_ps),
            eps=1e-6, atol=1e-5, rtol=1e-4,
        )

    # B7: Exact excluded log-partition at logit gaps 40 and 100 (exact KL & non-zero h.grad!)
    for gap, expected_kl in ((40.0, 0.5 * (math.log(0.5) - 0.0) + 0.5 * (math.log(0.5) + 40.0)), (100.0, 0.5 * (math.log(0.5) - 0.0) + 0.5 * (math.log(0.5) + 100.0))):
        wg = torch.tensor([[gap], [0.0]], dtype=torch.float64, requires_grad=True)
        hg = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        lg = cached_topk_tail_kl_loss(
            wg, hg, torch.tensor([[0]], dtype=torch.int64), torch.tensor([[0.5]], dtype=torch.float64).log(), torch.tensor([0.5], dtype=torch.float64), vocab_chunk_size=1
        )
        lg.backward()
        assert abs(float(lg.item()) - expected_kl) < 1e-10, f"B7 gap={gap} KL={lg.item()} != {expected_kl}"
        assert hg.grad is not None and abs(float(hg.grad.item()) - 0.5 * gap) < 1e-8, f"B7 gap={gap} h.grad={hg.grad}"

    # B8: BF16 & FP16 quantized caches MUST satisfy KL >= -1e-14 on BOTH linear AND tied!
    for dt, sd in ((torch.bfloat16, 9), (torch.float16, 2)):
        torch.manual_seed(sd)
        wb = torch.cat([torch.randn(2, 2, dtype=dt), torch.tensor([[-10.0, 0.0]], dtype=dt)], dim=0)
        hb = torch.randn(1, 2, dtype=dt)
        lp_b, id_b = (hb.double() @ wb.double().T).log_softmax(-1).topk(2)
        tl_b = (1.0 - lp_b.exp().sum(-1)).clamp_min(0.0).float()
        kl_b = float(cached_topk_tail_kl_loss(wb, hb, id_b, lp_b.to(dtype=dt), tl_b, vocab_chunk_size=1).tolist())
        assert kl_b >= -1e-14, f"B8 negative KL in {dt}: {kl_b}"

    # B9: Exact ±1e16 forward AND backward shift invariance at T=1.25 AND T=0.37!
    for temp_s in (1.25, 0.37):
        h_ref_s = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        w_base = torch.tensor([[0.0], [2.0], [-4.0]], dtype=torch.float64)
        l_ref_s = cached_topk_tail_kl_loss(
            w_base, h_ref_s, torch.tensor([[1, 0]], dtype=torch.int64),
            torch.tensor([[0.5, 0.3]], dtype=torch.float64).log(), torch.tensor([0.2], dtype=torch.float64),
            temperature=temp_s, vocab_chunk_size=1,
        )
        l_ref_s.backward()
        assert h_ref_s.grad is not None
        g_ref_val = float(h_ref_s.grad.item())
        for off in (1e16, -1e16):
            h_off_s = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
            l_off_s = cached_topk_tail_kl_loss(
                w_base + off, h_off_s, torch.tensor([[1, 0]], dtype=torch.int64),
                torch.tensor([[0.5, 0.3]], dtype=torch.float64).log(), torch.tensor([0.2], dtype=torch.float64),
                temperature=temp_s, vocab_chunk_size=1,
            )
            l_off_s.backward()
            assert abs(float(l_off_s.item()) - float(l_ref_s.item())) < 1e-12
            assert h_off_s.grad is not None and abs(float(h_off_s.grad.item()) - g_ref_val) < 1e-10, (
                f"B9 shift T={temp_s} off={off}: grad={h_off_s.grad.item()} != {g_ref_val}"
            )

    # B10: Ignored-row NaN in h, topk_logp, tail_prob AND -1 ID -> 0.0 contamination in h.grad & w.grad!
    w_m = torch.tensor([[2.0], [0.0]], dtype=torch.float64, requires_grad=True)
    h_m = torch.tensor([[1.0], [float("nan")]], dtype=torch.float64, requires_grad=True)
    lp_m = torch.tensor([[-math.log(2.0)], [float("nan")]], dtype=torch.float64)
    tp_m = torch.tensor([0.5, float("nan")], dtype=torch.float64)
    id_m = torch.tensor([[0], [-1]], dtype=torch.int64)
    l_m = cached_topk_tail_kl_loss(w_m, h_m, id_m, lp_m, tp_m, valid_mask=torch.tensor([True, False]), vocab_chunk_size=1)
    l_m.backward()
    assert math.isfinite(float(l_m.item())) and w_m.grad is not None and torch.isfinite(w_m.grad).all()
    assert h_m.grad is not None and torch.isfinite(h_m.grad).all() and float(h_m.grad[1].abs().item()) == 0.0

    # B11: Duplicate IDs, float IDs, active OOB IDs, invalid K rejected!
    for bad_call in (
        lambda: cached_topk_tail_kl_loss(w_m.detach(), torch.ones(1, 1, dtype=torch.float64), torch.tensor([[0, 0]]), torch.full((1, 2), -math.log(2.0), dtype=torch.float64), torch.zeros(1), vocab_chunk_size=1),
        lambda: cached_topk_tail_kl_loss(w_m.detach(), torch.ones(1, 1, dtype=torch.float64), torch.tensor([[0.9]]), torch.zeros(1, 1, dtype=torch.float64), torch.zeros(1), vocab_chunk_size=1),
        lambda: cached_topk_tail_kl_loss(w_m.detach(), torch.ones(1, 1, dtype=torch.float64), torch.tensor([[-1]]), torch.zeros(1, 1, dtype=torch.float64), torch.zeros(1), vocab_chunk_size=1),
        lambda: cached_topk_tail_kl_loss(w_m.detach(), torch.ones(1, 1, dtype=torch.float64), torch.tensor([[2]]), torch.zeros(1, 1, dtype=torch.float64), torch.zeros(1), vocab_chunk_size=1),
        lambda: cached_topk_tail_kl_loss(w_m.detach(), torch.ones(1, 1, dtype=torch.float64), torch.zeros(1, 3, dtype=torch.int64), torch.zeros(1, 3, dtype=torch.float64), torch.zeros(1), vocab_chunk_size=1),
    ):
        try:
            bad_call()
            raise AssertionError("Expected B11 invalid cache rejection")
        except (ValueError, TypeError):
            pass

    # 3. B12 + B18 + B19: Comprehensive #666 Purity Spy on CPU AND FakeTensorMode CUDA!
    # Covers: real backbone with TRUE K=9 (page_size=16, head_dim=32, rot_dim=8), tied & linear KL
    # (including K==V & vocab_chunk_size>=V!), backward, greedy WITH eos_token_id=0, & pure-device vocab O6!
    _VIEWS = frozenset({"aten::t", "aten::transpose", "aten::view", "aten::reshape", "aten::slice", "aten::select", "aten::expand", "aten::unsqueeze", "aten::squeeze", "aten::alias", "aten::detach", "aten::as_strided", "aten::permute"})
    purity_hits: List[str] = []

    class _Spy(TorchDispatchMode):
        def __init__(self, forbid_v: int, *, forbid_cpu_on_cuda: bool = False) -> None:
            self.forbid_v = forbid_v
            self.forbid_cpu_on_cuda = forbid_cpu_on_cuda

        def __enter__(self) -> "_Spy":
            self._orig_tolist = torch.Tensor.tolist
            self._orig_numpy = torch.Tensor.numpy
            self._orig_item = torch.Tensor.item
            self._orig_cpu = torch.Tensor.cpu

            def _bad_host(name: str) -> Any:
                def _fn(*_a: Any, **_kw: Any) -> Any:
                    purity_hits.append(f"host:{name}")
                    raise RuntimeError(f"Forbidden host sync {name} inside #666 purity region")

                return _fn

            torch.Tensor.tolist = _bad_host("tolist")  # type: ignore[method-assign]
            torch.Tensor.numpy = _bad_host("numpy")  # type: ignore[method-assign]
            torch.Tensor.item = _bad_host("item")  # type: ignore[method-assign]
            if self.forbid_cpu_on_cuda:
                torch.Tensor.cpu = _bad_host("cpu")  # type: ignore[method-assign]
            return super().__enter__()

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            torch.Tensor.tolist = self._orig_tolist  # type: ignore[method-assign]
            torch.Tensor.numpy = self._orig_numpy  # type: ignore[method-assign]
            torch.Tensor.item = self._orig_item  # type: ignore[method-assign]
            torch.Tensor.cpu = self._orig_cpu  # type: ignore[method-assign]
            return super().__exit__(exc_type, exc, tb)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            s_name = func._schema.name
            if s_name in (
                "aten::nonzero",
                "aten::nonzero_numpy",
                "aten::nonzero_static",
                "aten::_local_scalar_dense",
                "aten::_linalg_check_errors",
                "aten::equal",
                "aten::masked_select",
            ):
                purity_hits.append(s_name)
            if self.forbid_cpu_on_cuda:
                in_stack = [args, kwargs or {}]
                while in_stack:
                    cur = in_stack.pop()
                    if isinstance(cur, torch.Tensor):
                        if cur.device.type == "cpu":
                            purity_hits.append(f"cpu_in:{s_name}")
                    elif isinstance(cur, (list, tuple)):
                        in_stack.extend(cur)
                    elif isinstance(cur, dict):
                        in_stack.extend(cur.values())
            if s_name == "aten::copy_" and len(args) >= 2:
                if isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                    if args[0].device != args[1].device:
                        purity_hits.append(f"cross_device_copy:{args[1].device}->{args[0].device}")
            if s_name == "aten::index" and len(args) >= 2:
                for it in args[1]:
                    if isinstance(it, torch.Tensor) and it.dtype == torch.bool:
                        purity_hits.append("bool_index")
            out = func(*args, **(kwargs or {}))
            if s_name not in _VIEWS:
                stack = [out]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, torch.Tensor):
                        if self.forbid_cpu_on_cuda and cur.device.type == "cpu":
                            purity_hits.append(f"cpu_out:{s_name}")
                        if cur.ndim >= 2 and int(cur.shape[-1]) == self.forbid_v and int(cur.shape[-2]) >= 1:
                            purity_hits.append(f"big:{tuple(int(x) for x in cur.shape)}:{s_name}")
                    elif isinstance(cur, (list, tuple)):
                        stack.extend(cur)
            return out

    # CPU purity: tied + linear KL with K==V AND vocab_chunk_size>=V, greedy with eos_token_id=0, & vocab O6!
    h_sp = h_s.detach().clone().requires_grad_(True)
    with _Spy(forbid_v=v_sz):
        l_sp1 = cached_topk_tail_kl_loss(tied_s, h_sp, ids_v, vals_v, torch.zeros((m_rows,), dtype=torch.float64), vocab_chunk_size=v_sz + 10, tok_chunk_size=3, check_cache_values=False)
        l_sp1.backward()
        l_sp2 = cached_topk_tail_kl_loss(lin_t, h_sp, ids_v, vals_v, torch.zeros((m_rows,), dtype=torch.float64), vocab_chunk_size=v_sz + 10, tok_chunk_size=3, check_cache_values=False)
        l_sp2.backward()
        g_eos, _ = greedy_generate_chunked(
            lambda x: torch.ones((x.shape[0], x.shape[1], d_m), dtype=torch.float64),
            lin_t,
            torch.tensor([[1, 2, 3]], dtype=torch.int64),
            max_new_tokens=3,
            eos_token_id=0,
            vocab_chunk_size=v_sz + 10,
        )
    assert int(g_eos.max().item()) < v_sz
    assert len(purity_hits) == 0, f"#666 CPU purity violations: {purity_hits}"

    # FakeTensorMode CUDA purity: REAL 1-macro K=9 backbone + tied & linear KL + backward + EOS greedy + vocab O6!
    k9_cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=96, hidden_size=32, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=32,
        partial_rotary_factor=0.25, rope_theta=1e4, rms_norm_eps=1e-6, tie_word_embeddings=True,
    )
    k9_scfg = build_student_config_from_teacher(k9_cfg, per_layer_ffn_sizes=[32, 32], attn_mode="grouped_paged", window_size=16, page_size=16)
    with FakeTensorMode():
        old_dt = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("cuda"):
                fk_base = mb70.ChordV70Model(k9_scfg)
        finally:
            torch.set_default_dtype(old_dt)
        fk_tied = vc73.TiedHeadTailVocabV73(96, 32, v_head=16, r_mid=8, v_mid=40, r_far=4, bias=True, device="cuda", dtype=torch.bfloat16)
        fk_st = ChordV73TiedStudentModel.from_compiled_student(fk_base, fk_tied)
        fk_dy_cfg = install_dyadic_k9_attention_inplace(fk_st, sink_tokens=4, window_size=16, page_size=16, certified_path=False)
        assert fk_dy_cfg.k_total == 9, f"Expected true K=9 in Fake CUDA purity test, got {fk_dy_cfg.k_total}"

        fk_lin = nn.Linear(32, 96, bias=True, device="cuda", dtype=torch.bfloat16)
        fk_seq = torch.randint(0, 96, (1, 40), device="cuda", dtype=torch.int64)
        fk_doc = torch.zeros((1, 40), device="cuda", dtype=torch.int64)
        fk_ik = torch.randint(0, 96, (4, 8), device="cuda", dtype=torch.int32)
        fk_vk = torch.full((4, 8), -2.0, device="cuda", dtype=torch.bfloat16)
        fk_pt = torch.full((4,), 0.1, device="cuda", dtype=torch.float32)

        # Prepare complete _PureDeviceO6Optimizer (vocab-only BF16) with synthetic BF16 grads (0 syncs!)
        fk_st.apply_heal_scope("all")
        fk_vgroups = [g for g in build_tied_v73_o6_param_groups(fk_st, base_lr=1e-3) if g["kind"] == "tied_vocab_row"]
        fk_vopt = _PureDeviceO6Optimizer(fk_vgroups, lr=1e-3, weight_decay=0.0, vocab_row_chunk=16)
        assert fk_vopt.vocab_stepper is not None
        for g in fk_vopt.vocab_stepper.vocab_groups:
            for p in g["params"]:
                p.grad = torch.randn_like(p)

        class _FakeCtx:
            def save_for_backward(self, *ts: Any) -> None:
                self.saved_tensors = ts

            def mark_non_differentiable(self, *ts: Any) -> None:
                return None

        with _Spy(forbid_v=96, forbid_cpu_on_cuda=True):
            fk_h_out = fk_st.forward_backbone(fk_seq, doc_ids=fk_doc, use_checkpoint=False)
            assert fk_h_out.device.type == "cuda"
            fk_h4 = fk_h_out[0, :4, :]
            fk_l1 = cached_topk_tail_kl_loss(fk_tied, fk_h4, fk_ik, fk_vk, fk_pt, vocab_chunk_size=128, tok_chunk_size=2)
            fk_l2 = cached_topk_tail_kl_loss(fk_lin, fk_h4, fk_ik, fk_vk, fk_pt, vocab_chunk_size=128, tok_chunk_size=2)
            assert fk_l1.device.type == "cuda" and fk_l2.device.type == "cuda"
            # Directly trace _ChunkedLumpTailKLFn.forward + backward on Fake CUDA BF16 tensors (avoids C++ CUDA primary context check)
            _, fk_pnames, fk_params = _extract_head_params(fk_tied)
            fk_ctx = _FakeCtx()
            fk_ctx.needs_input_grad = (True,) + (False,) * 9 + tuple(True for _ in fk_params)
            fk_eff_c = _effective_vocab_chunk(96, 128)
            fk_valid_row = torch.ones((4,), device="cuda", dtype=torch.bool)
            fk_tot_p = torch.ones((4,), device="cuda", dtype=torch.float64)
            fk_p_tail = fk_pt.to(torch.float64)
            fk_loss_b, _ = _ChunkedLumpTailKLFn.forward(
                fk_ctx, fk_h4, fk_ik.to(torch.int64), fk_vk, fk_tot_p, fk_p_tail, fk_valid_row,
                float(1.0), int(fk_eff_c), fk_tied, fk_pnames, *fk_params,
            )
            fk_grads_b = _ChunkedLumpTailKLFn.backward(fk_ctx, torch.ones_like(fk_loss_b), None)
            assert fk_grads_b[0].device.type == "cuda" and fk_grads_b[10].dtype == torch.bfloat16
            fk_gen, _ = greedy_generate_chunked(
                lambda x: fk_st.forward_backbone(x, use_checkpoint=False),
                fk_tied,
                fk_seq[:, :8],
                max_new_tokens=2,
                eos_token_id=0,
                vocab_chunk_size=128,
            )
            assert fk_gen.device.type == "cuda"
            fk_step_ok = fk_vopt.step(sync_diagnostics=False)
            assert isinstance(fk_step_ok, torch.Tensor) and fk_step_ok.device.type == "cuda"
    assert len(purity_hits) == 0, f"#666 FakeTensorMode CUDA purity violations: {purity_hits}"

    # 3b. B18: Exact d=2560 reference O6 parity vs ChordATGOptim + BF16 + gradient-reversal non-uphill guard!
    torch.manual_seed(17)
    for dt_v in (torch.float32, torch.bfloat16):
        w_ref = nn.Parameter(torch.randn(8, 2560, dtype=dt_v))
        w_new = nn.Parameter(w_ref.detach().clone())
        g_step1 = torch.randn(8, 2560, dtype=dt_v)
        g_step2 = -g_step1.clone()  # exact gradient reversal!
        grp_ref = [{"params": [w_ref], "kind": "tied_vocab_row", "lr": 1e-2, "weight_decay": 0.0, "beta": 0.9, "eps": 1e-12, "nesterov": True, "emb_lr_scale": 2.0, "head_logit_scale": 256.0, "rms_floor": 1e-6, "guard_gamma": 0.1}]
        grp_new = [{"params": [w_new], "kind": "tied_vocab_row", "lr": 1e-2, "weight_decay": 0.0, "beta": 0.9, "eps": 1e-12, "nesterov": True, "emb_lr_scale": 2.0, "head_logit_scale": 256.0, "rms_floor": 1e-6, "guard_gamma": 0.1}]
        o_ref = opt67.ChordATGOptim(grp_ref, lr=1e-2, mode="O6", fast_mode=True)
        o_new = _PureDeviceO6Optimizer(grp_new, lr=1e-2, weight_decay=0.0, vocab_row_chunk=3)
        for g_cur in (g_step1, g_step2):
            w_prev = w_new.detach().float().clone()
            w_ref.grad = g_cur.clone()
            w_new.grad = g_cur.clone()
            o_ref.step()
            o_new.step(sync_diagnostics=False)
            diff_o6 = float((w_ref.detach().float() - w_new.detach().float()).abs().max().item())
            assert diff_o6 < 1e-6, f"B18 d=2560 {dt_v} parity failed vs ChordATGOptim: {diff_o6:.3e}"
            # Verify non-uphill alignment: <g_cur, w_prev - w_new> >= 0 on every row!
            desc_ip = (g_cur.float() * (w_prev - w_new.detach().float())).sum(dim=-1)
            assert bool((desc_ip >= -1e-4).all().item()), f"B18 uphill update detected on {dt_v}: min_ip={desc_ip.min().item()}"

    # 3c. N2/B20: Certified DyadicK9AttentionMixerAdapter honors need_cert=True even under blk.attn(..., return_trace=False)!
    c_base = mb70.ChordV70Model(k9_scfg)
    c_tied = vc73.TiedHeadTailVocabV73(96, 32, v_head=16, r_mid=8, v_mid=40, r_far=4, dtype=torch.float32)
    c_st = ChordV73TiedStudentModel.from_compiled_student(c_base, c_tied)
    install_dyadic_k9_attention_inplace(c_st, sink_tokens=4, window_size=16, page_size=16, certified_path=True)
    seen_need_cert: List[bool] = []
    adp_c = c_st.macro_blocks[0].attn.mixer
    assert isinstance(adp_c, DyadicK9AttentionMixerAdapter)
    orig_dy_fwd = adp_c.dyadic_attn.forward

    def _rec_dy_fwd(*a: Any, **kw: Any) -> Any:
        seen_need_cert.append(bool(kw.get("need_cert", False)))
        return orig_dy_fwd(*a, **kw)

    adp_c.dyadic_attn.forward = _rec_dy_fwd  # type: ignore[method-assign]
    _ = c_st.forward_backbone(torch.randint(0, 96, (1, 24)), use_checkpoint=False)
    assert seen_need_cert == [True], f"N2/B20 certified_path=True received need_cert={seen_need_cert}"

    # 4. B15: Empty vocabulary tiers (v_head=0, v_tail=0, r_mid=0) construct O6 optimizer cleanly!
    sm_t, sm_cal, _, _, _, _ = _build_smoke_thinking_teacher_and_data(seed=7, device=cpu)
    for vh_e, rm_e in ((0, 8), (96, 0), (16, 0)):
        sc_e = build_student_config_from_teacher(sm_t.cfg, per_layer_ffn_sizes=[32] * 6)
        bm_e = mb70.ChordV70Model(sc_e)
        vm_e = vc73.TiedHeadTailVocabV73(96, 32, vh_e, rm_e, dtype=torch.float32)
        st_e = ChordV73TiedStudentModel.from_compiled_student(bm_e, vm_e)
        st_e.apply_heal_scope("all")
        grps_e = build_tied_v73_o6_param_groups(st_e, base_lr=1e-3)
        _ = _PureDeviceO6Optimizer(grps_e, lr=1e-3, weight_decay=0.01)

    # 5. B16 + B17 + N5 + N7: Fractions, unclosed <think>, nested tags, special-token stripping, all-NaN greedy!
    assert extract_final_numeric_answer(r"\boxed{1,234.500}") == "1234.5"
    assert extract_final_numeric_answer("#### -1,234.500") == "-1234.5"
    assert extract_final_numeric_answer(r"\boxed{\frac{3}{4}}") == "0.75"
    assert extract_final_numeric_answer("#### -3/4") == "-0.75"
    assert extract_final_numeric_answer("1/2") == "0.5"
    assert extract_final_numeric_answer("-.25") == "-0.25"
    assert extract_final_numeric_answer("<think>73") is None
    assert analyze_think_coherence("<think>x</think><|im_end|>")["non_empty_answer"] is False

    # Nested <think> depth test (B17)
    x_nest = torch.tensor([[1, 6, 1, 7, 2, 8, 2, 9]], dtype=torch.int64)
    tm_n, am_n = classify_think_answer_masks(x_nest, think_start_id=1, think_end_id=2)
    assert x_nest[tm_n].tolist() == [6, 7, 8] and x_nest[am_n].tolist() == [9]

    # N7: All-NaN logits must return valid token ID in [0, V), never V!
    w_nan = torch.full((8, 4), float("nan"), dtype=torch.float32)
    g_nan, _ = greedy_generate_chunked(lambda x: torch.ones((1, x.shape[1], 4)), w_nan, torch.tensor([[1, 2]]), max_new_tokens=1, vocab_chunk_size=3)
    assert 0 <= int(g_nan[0, 0].item()) < 8

    # 6. End-to-end streaming `--smoke` (incl. non-unit final_norm B4, weakref unload B19, B13 poisoned Inf step, B14 blockwise!)
    smoke_args = build_arg_parser().parse_args(
        ["--smoke", "--heal-steps", "4", "--heal-lr", "0.02", "--heal-scope", "blockwise", "--teacher-topk", "24"]
    )
    smoke_rep = run_pilot_4b_thinking(smoke_args)
    assert smoke_rep["teacher_unloaded_before_vocab_compile"] is True
    assert smoke_rep["teacher_unloaded_before_healing"] is True
    assert smoke_rep["deployed_within_dp_budget"] is True
    assert smoke_rep["dyadic_grouped_paged_cfg"] is not None
    assert smoke_rep["eval_zero_backprop"]["think_span"] is not None
    assert smoke_rep["eval_zero_backprop"]["answer_span"] is not None
    assert smoke_rep["o6_healing"]["steps_committed"] == 4 and smoke_rep["o6_healing"]["steps_skipped"] == 0
    assert smoke_rep["o6_healing"]["shared_state_migrations"] >= 1
    assert "vocab" in smoke_rep["o6_healing"]["blockwise_stages_executed"]
    assert smoke_rep["o6_healing"]["final_sampled_train_topk_kl"] < smoke_rep["o6_healing"]["init_sampled_train_topk_kl"]
    es73.assert_strict_rfc8259_json(smoke_rep)

    # B13: Poisoned Inf gradient -> reported steps_committed == 0, steps_skipped == 1!
    orig_step = pilot.ChunkedVocabO6Optimizer.step

    def _poison_step(self_opt: Any) -> bool:
        if self_opt.core_opt is not None:
            for g in self_opt.core_opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        p.grad.flatten()[0] = float("inf")
                        break
        return orig_step(self_opt)

    with mock.patch.object(pilot.ChunkedVocabO6Optimizer, "step", _poison_step):
        p_rep = run_pilot_4b_thinking(build_arg_parser().parse_args(["--smoke", "--heal-steps", "1", "--heal-scope", "blockwise"]))
    assert p_rep["o6_healing"]["steps_committed"] == 0 and p_rep["o6_healing"]["steps_skipped"] == 1

    # 7. Fail-closed CLI validation checks (N2, B20)
    for bad_argv in (
        ["--smoke", "--device", "meta"],
        ["--smoke", "--seed", "-1"],
        ["--smoke", "--teacher-topk", "0"],
        ["--smoke", "--target-compression", "0.0"],
        ["--smoke", "--heal-lr", "0.0"],
    ):
        try:
            run_pilot_4b_thinking(build_arg_parser().parse_args(bad_argv))
            raise AssertionError(f"Expected fail-closed ValueError for {bad_argv}")
        except ValueError:
            pass

    return {
        "qwen35_4b_exact_params": int(cnt_4b["total_params"]),
        "dp_4b_cut_pct": float(plan_4b_t["cut_pct"]),
        "kv_exact_kl_err": float(kv_err),
        "smoke_init_kl": float(smoke_rep["o6_healing"]["init_sampled_train_topk_kl"]),
        "smoke_final_kl": float(smoke_rep["o6_healing"]["final_sampled_train_topk_kl"]),
        "purity_hits": len(purity_hits),
        "wall_s": float(time.perf_counter() - t0),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chord v7.3 Streaming Qwen/Qwen3.5-4B Thinking Pilot on 24 GB L4.")
    p.add_argument("--self-test", action="store_true", help="Run comprehensive mathematical, gradcheck & #666 self-test")
    p.add_argument("--smoke", action="store_true", help="Run fast CPU synthetic streaming compile + O6 heal + think eval")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B", help="HuggingFace Qwen3.5 model ID")
    p.add_argument("--device", default="cpu", help="Target device ('cpu', 'cuda', or 'cuda:<idx>')")
    p.add_argument("--target-compression", type=float, default=0.20, help="Target total parameter reduction fraction")
    p.add_argument("--attn-mode", default="grouped_paged", choices=("anchor_exact", "paged_secant", "grouped_paged"))
    p.add_argument("--teacher-topk", type=int, default=64, help="Cached top-K teacher logits per token (plus exact tail mass)")
    p.add_argument("--heal-steps", type=int, default=20, help="AdamW-free O6 healing steps after teacher unload")
    p.add_argument("--heal-lr", type=float, default=2.0e-4, help="Base O6 healing learning rate")
    p.add_argument("--heal-wd", type=float, default=0.01, help="O6 weight decay on matrix/filter groups")
    p.add_argument(
        "--heal-scope",
        default="blockwise",
        choices=("all", "ffn_and_norms", "blockwise"),
        help="O6 healing parameter scope (default: 'blockwise' <= 18 GiB peak VRAM on 4B L4)",
    )
    p.add_argument(
        "--vocab-compile-device",
        default="auto",
        choices=("auto", "gpu", "cpu"),
        help="Device for offline FP64 vocab ALS compilation (default: 'auto' respects --vram-budget-gib)",
    )
    p.add_argument("--vram-budget-gib", type=float, default=18.0, help="Target live GPU VRAM budget in GiB")
    p.add_argument("--allow-over-vram-budget", action="store_true", help="Override VRAM preflight guard for > 24 GB GPUs")
    p.add_argument("--no-checkpoint", action="store_true", help="Disable gradient checkpointing during healing")
    p.add_argument("--calib-batches", type=int, default=8, help="Calibration batches in full mode")
    p.add_argument("--heal-batches", type=int, default=16, help="Healing batches cached from teacher in full mode")
    p.add_argument("--val-batches", type=int, default=4, help="Held-out validation batches in full mode")
    p.add_argument("--reasoning-val-jsonl", type=Path, default=None, help="Optional JSONL of tagged <think>...</think> texts")
    p.add_argument("--seq-len", type=int, default=512, help="Sequence length in full mode")
    p.add_argument("--batch-size", type=int, default=1, help="Microbatch size in full mode")
    p.add_argument("--vocab-chunk-size", type=int, default=16384, help="Vocab chunk size (0 [M, V] allocation)")
    p.add_argument("--tok-chunk-size", type=int, default=128, help="Token chunk size")
    p.add_argument("--eval-reasoning", action="store_true", help="Run deterministic greedy math/<think> generation eval")
    p.add_argument("--max-new-tokens", type=int, default=128, help="Max new tokens for greedy reasoning eval")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic non-negative RNG seed")
    p.add_argument(
        "--path-label",
        default="fast",
        choices=PATH_LABEL_CHOICES,
        help="Attention execution & provenance path ('fast' default; or 'certified')",
    )
    p.add_argument("--cache-dir", default=None, help="Optional HF cache directory")
    p.add_argument("--output", type=Path, default=None, help="Optional output path for strict RFC-8259 JSON")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        s = run_self_test()
        print(
            f"[PASS] pilot_qwen35_4b_thinking_v73 --self-test: "
            f"4b_params={s['qwen35_4b_exact_params']:,}, dp_cut={s['dp_4b_cut_pct']:.3f}%, "
            f"kv_err={s['kv_exact_kl_err']:.2e}, "
            f"o6_kl={s['smoke_init_kl']:.4f}->{s['smoke_final_kl']:.4f}, "
            f"purity={s['purity_hits']}, wall={s['wall_s']:.2f}s"
        )
        return
    rep = run_pilot_4b_thinking(args)
    ev0 = rep["eval_zero_backprop"].get("overall")
    ev1 = rep["eval_healed"].get("overall")
    kl0_s = "None" if not isinstance(ev0, dict) or ev0.get("kl_t_to_s") is None else f"{ev0['kl_t_to_s']:.4f}"
    kl1_s = "None" if not isinstance(ev1, dict) or ev1.get("kl_t_to_s") is None else f"{ev1['kl_t_to_s']:.4f}"
    print(
        f"[PASS] pilot_qwen35_4b_thinking_v73 ({rep['mode']}): "
        f"cut={rep['deployed_total_cut_pct']:.2f}%, "
        f"kl_0step={kl0_s}, "
        f"kl_healed={kl1_s}, "
        f"steps={rep['o6_healing']['steps_committed']}/{rep['o6_healing']['steps_requested']}, "
        f"wall={rep['wall_s']['total']:.2f}s"
    )


if __name__ == "__main__":
    main()
