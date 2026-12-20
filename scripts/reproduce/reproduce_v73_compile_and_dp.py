#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""One-command reproducible runner for the Chord v7.3 compile ladder & multi-seed DP ablation.

Reproduces both:
  1. The full 8-arm zero-backprop compile ladder published in
     ``l4_qwen35_0p8b_v73_compile_ladder.json`` (``A1_ward_legacy``, ``A3_energy_prune``,
     ``A4_obs_prune``, ``A5_obs_adaptive_eta``, ``A6_obs_hybrid_eta``,
     ``A7_obs_hybrid_dp_eta``, ``A8_full_v73_dense``, ``A9_full_v73_paged_secant``), with
     WikiText-103 calibration (default 16,384 tokens), BOTH ``std`` (2,048 tok) and
     ``div16`` (8,192 tok) validation splits, and separate folded-``beta*`` vs prior-adjusted
     Tier-1 evaluation.
  2. The 3-cut x 3-seed non-uniform FFN DP stability & matched-budget shuffled-width ablation
     published in ``l4_v73_dp_stability_shuffled_ablation.json`` (default FFN widths
     ``3200,2944,2304`` -> actual core cuts ``5.40% / 9.18% / 18.66%``), with purely
     seed-addressed calibration slices, tie-aware pairwise Spearman rank stability, and BOTH
     ``std`` and ``div16`` metrics.

Delegates 100% of math, sketching, compilation, Tier-1 alignment, evaluation, and strict RFC-8259
provenance stamping to cleared modules under ``benchmarks/v7_0_transport/``.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as common  # noqa: E402
import atg_transport_v70 as tr70  # noqa: E402
import eval_suite_v73 as es73  # noqa: E402
import pilot_qwen35_0p8b_v70 as pilot  # noqa: E402
import tier1_zero_backprop_v70 as t1  # noqa: E402

# (arm_name, swiglu_mode, enable_dp, adaptive_eta, fit_terminal_norm_gamma, enable_varproj_gate_lm, attn_mode_override)
LADDER_SPECS: tuple[tuple[str, str, bool, bool, bool, bool, str | None], ...] = (
    ("A1_ward_legacy", "ward_legacy", False, False, False, False, None),
    ("A3_energy_prune", "energy_prune", False, False, False, False, None),
    ("A4_obs_prune", "obs_prune", False, False, False, False, None),
    ("A5_obs_adaptive_eta", "obs_prune", False, True, False, False, None),
    ("A6_obs_hybrid_eta", "obs_hybrid", False, True, False, False, None),
    ("A7_obs_hybrid_dp_eta", "obs_hybrid", True, True, False, False, None),
    ("A8_full_v73_dense", "obs_hybrid", True, True, True, True, None),
    ("A9_full_v73_paged_secant", "obs_hybrid", True, True, True, True, "paged_secant"),
)
LADDER_ARM_NAMES: tuple[str, ...] = tuple(spec[0] for spec in LADDER_SPECS)


def _deterministic_shuffle_widths(widths: tuple[int, ...], seed: int, cut_ffn: int) -> tuple[int, ...]:
    """Deterministic matched-multiset permutation addressed by ``(seed, cut_ffn)``."""
    if len(set(widths)) <= 1:
        return widths
    rng = random.Random((int(seed) * 1000003) ^ int(cut_ffn) ^ 0x5A5A5A5A)
    cand = list(widths)
    for _ in range(32):
        rng.shuffle(cand)
        if tuple(cand) != widths:
            return tuple(cand)
    for shift in range(1, len(widths)):
        rot = widths[shift:] + widths[:shift]
        if rot != widths:
            return rot
    return widths


def _eval_split(
    *,
    teacher: Any,
    student: Any,
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    uq: torch.Tensor,
    lam_width: float,
    attn_mode: str,
    val_scored_utf8_bytes: int | None,
    certified_attn_trace: bool,
    logit_scale: float | None = None,
    logit_bias: torch.Tensor | None = None,
) -> dict[str, Any]:
    with common.fast_sdpa_eval_context(pilot, enabled=(not certified_attn_trace)):
        return pilot.evaluate_model_vs_teacher(
            teacher,
            student,
            val_batches,
            uq=uq,
            lam_width=lam_width,
            attn_mode=attn_mode,
            kl_chunk_tokens=64,
            val_scored_utf8_bytes=val_scored_utf8_bytes,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            certified_attn_trace=certified_attn_trace,
        )


def _compile_and_eval_arm(
    *,
    arm_name: str,
    teacher: Any,
    teacher_counts: dict[str, int],
    student_cfg: Any,
    sketch: tr70.S2CalibrationSketch,
    calib_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_std: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_div16: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_std_bytes: int | None,
    val_div16_bytes: int | None,
    swiglu_mode: str,
    enable_dp: bool,
    ffn_dp_quantum: int,
    seed: int,
    device: torch.device,
    enable_tier1: bool,
    adaptive_eta: bool,
    fit_terminal_norm_gamma: bool,
    enable_varproj_gate_lm: bool,
    vocab_chunk_size: int,
    path_label: str,
    ffn_dp_min_width: int | None = None,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    eff_attn_mode = str(student_cfg.attn_mode)
    cert_trace = path_label == "certified"
    t_cfg = tr70.TransportConfig(
        mode="s2_atg_full",
        use_downstream_metric=True,
        swiglu_compress_mode=swiglu_mode,
        enable_nonuniform_ffn_dp=enable_dp,
        ffn_dp_quantum=ffn_dp_quantum,
        ffn_dp_min_width=ffn_dp_min_width,
        seed=seed,
        compute_device=device,
    )
    t_arm0 = time.perf_counter()
    res = tr70.compile_atg_transport_v70(
        teacher, student_cfg, sketch=sketch, transport_cfg=t_cfg, compute_device=device
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    compile_s = time.perf_counter() - t_arm0

    widths = tuple(int(w) for w in res.student.cfg.resolved_per_layer_ffn_sizes())
    counts = pilot.count_core_and_total_parameters(res.student)
    t_core = int(teacher_counts["core_params"])
    t_tot = int(teacher_counts["total_params"])
    s_core = int(counts["core_params"])
    s_tot = int(counts["total_params"])

    ev_pre_std = _eval_split(
        teacher=teacher,
        student=res.student,
        val_batches=val_std,
        uq=res.uq,
        lam_width=res.lam_width,
        attn_mode=eff_attn_mode,
        val_scored_utf8_bytes=val_std_bytes,
        certified_attn_trace=cert_trace,
    )
    ev_pre_div16 = _eval_split(
        teacher=teacher,
        student=res.student,
        val_batches=val_div16,
        uq=res.uq,
        lam_width=res.lam_width,
        attn_mode=eff_attn_mode,
        val_scored_utf8_bytes=val_div16_bytes,
        certified_attn_trace=cert_trace,
    )

    res_diag = res.diagnostics if isinstance(getattr(res, "diagnostics", None), dict) else {}
    merge_cert = float(res_diag.get("total_swiglu_merge_cert", 0.0) or 0.0)
    trunc_cert = float(res_diag.get("total_swiglu_truncation_cert", 0.0) or 0.0)
    compile_swiglu_cert = float(merge_cert + trunc_cert)

    entry: dict[str, Any] = {
        "arm_name": arm_name,
        "attn_mode": eff_attn_mode,
        "path_label": path_label,
        "certified_attn_trace": bool(cert_trace),
        "swiglu_compress_mode": swiglu_mode,
        "enable_nonuniform_ffn_dp": bool(enable_dp),
        "adaptive_drift_eta": bool(adaptive_eta),
        "fit_terminal_norm_gamma": bool(fit_terminal_norm_gamma),
        "enable_varproj_gate_lm": bool(enable_varproj_gate_lm),
        "ffn_size": int(student_cfg.ffn_size),
        "per_layer_ffn_sizes": list(widths),
        "per_layer_ffn_sum": int(sum(widths)),
        "core_params": s_core,
        "total_params": s_tot,
        "core_compression_ratio": float(t_core / float(s_core)),
        "total_compression_ratio": float(t_tot / float(s_tot)),
        "core_cut_pct": float(100.0 * (t_core - s_core) / float(t_core)),
        "total_cut_pct": float(100.0 * (t_tot - s_tot) / float(t_tot)),
        "compile_swiglu_cert": compile_swiglu_cert,
        "compile_swiglu_merge_cert": merge_cert,
        "compile_swiglu_truncation_cert": trunc_cert,
        "compile_wall_s": float(compile_s),
        "eval_pre_t1_std": ev_pre_std,
        "eval_pre_t1_div16": ev_pre_div16,
    }

    if enable_tier1:
        t1_t0 = time.perf_counter()
        is_gp = eff_attn_mode == "grouped_paged"
        t1_cfg = t1.Tier1AlignmentConfig(
            adaptive_drift_eta=adaptive_eta,
            vocab_chunk_size=vocab_chunk_size,
            fit_terminal_norm_gamma=fit_terminal_norm_gamma,
            enable_varproj_gate_lm=enable_varproj_gate_lm,
            fit_grouped_paged_calib=is_gp,
            fit_attn_v_proj_ridge=is_gp,
        )
        t1_res = t1.apply_tier1_zero_backprop_alignment(
            teacher,
            res.student,
            res.uq,
            res.lam_width,
            calib_batches,
            cfg=t1_cfg,
            device=device,
            use_megakernel=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1_s = time.perf_counter() - t1_t0

        zero_bp_ok = bool(
            bool(t1_res.zero_backprop_verified)
            and all(p.grad is None for p in teacher.parameters())
            and all(p.grad is None for p in res.student.parameters())
        )
        if not zero_bp_ok:
            raise AssertionError(f"Tier-1 zero-backprop invariant violated on {arm_name!r}")

        beta_star = float(t1_res.beta_star)
        beta_prior = float(t1_res.beta_prior)
        prior_scale = float(t1_res.prior_logit_scale)
        has_bias = t1_res.logit_bias is not None
        tied_after_t1 = bool(
            res.student.embed_tokens.weight.data_ptr() == res.student.lm_head.weight.data_ptr()
        )

        # Mode 1 (primary published metric): folded-beta* directly in weights (0 extra params)
        ev_post_std = _eval_split(
            teacher=teacher,
            student=res.student,
            val_batches=val_std,
            uq=res.uq,
            lam_width=res.lam_width,
            attn_mode=eff_attn_mode,
            val_scored_utf8_bytes=val_std_bytes,
            certified_attn_trace=cert_trace,
        )
        ev_post_div16 = _eval_split(
            teacher=teacher,
            student=res.student,
            val_batches=val_div16,
            uq=res.uq,
            lam_width=res.lam_width,
            attn_mode=eff_attn_mode,
            val_scored_utf8_bytes=val_div16_bytes,
            certified_attn_trace=cert_trace,
        )

        # Mode 2 (separate optional diagnostic): folded-beta* + marginal prior bias
        try:
            if has_bias or abs(prior_scale - 1.0) > 1.0e-12:
                ev_prior_std = _eval_split(
                    teacher=teacher,
                    student=res.student,
                    val_batches=val_std,
                    uq=res.uq,
                    lam_width=res.lam_width,
                    attn_mode=eff_attn_mode,
                    val_scored_utf8_bytes=val_std_bytes,
                    certified_attn_trace=cert_trace,
                    logit_scale=prior_scale,
                    logit_bias=t1_res.logit_bias,
                )
                ev_prior_div16 = _eval_split(
                    teacher=teacher,
                    student=res.student,
                    val_batches=val_div16,
                    uq=res.uq,
                    lam_width=res.lam_width,
                    attn_mode=eff_attn_mode,
                    val_scored_utf8_bytes=val_div16_bytes,
                    certified_attn_trace=cert_trace,
                    logit_scale=prior_scale,
                    logit_bias=t1_res.logit_bias,
                )
            else:
                ev_prior_std = dict(ev_post_std)
                ev_prior_div16 = dict(ev_post_div16)
        finally:
            t1_res.logit_bias = None

        entry.update(
            {
                "tier1_wall_s": float(t1_s),
                "zero_backprop_verified": bool(zero_bp_ok),
                "tied_after_tier1": tied_after_t1,
                "beta_star": beta_star,
                "beta_prior": beta_prior,
                "prior_logit_scale": prior_scale,
                "has_logit_bias": bool(has_bias),
                "eval_post_t1_std": ev_post_std,
                "eval_post_t1_div16": ev_post_div16,
                "eval_post_t1_prior_std": ev_prior_std,
                "eval_post_t1_prior_div16": ev_prior_div16,
            }
        )

    entry["total_run_s"] = float(time.perf_counter() - t_arm0)
    return entry, widths


def _build_student_cfg_for_ffn(
    teacher_cfg: Any,
    *,
    ffn_size: int,
    attn_mode: str,
    smoke: bool,
    smoke_base_cfg: Any | None = None,
) -> Any:
    if int(ffn_size) > int(teacher_cfg.ffn_size):
        raise ValueError(f"Requested ffn_size ({ffn_size}) exceeds teacher ffn_size ({teacher_cfg.ffn_size})")
    if smoke:
        assert smoke_base_cfg is not None
        return dc_replace(
            smoke_base_cfg,
            ffn_size=int(ffn_size),
            per_layer_ffn_sizes=None,
            attn_mode=str(attn_mode),
        )
    p_ns = pilot.build_arg_parser().parse_args(
        [
            "--chord-v73",
            "--no-clos3",
            "--student-hidden-size",
            str(teacher_cfg.hidden_size),
            "--student-ffn-size",
            str(int(ffn_size)),
            "--student-delta-k-dim",
            str(teacher_cfg.delta_head_k_dim),
            "--student-delta-v-dim",
            str(teacher_cfg.delta_head_v_dim),
            "--student-attn-head-dim",
            str(teacher_cfg.attn_head_dim),
            "--attn-mode",
            str(attn_mode),
            "--tie-word-embeddings",
        ]
    )
    return pilot.build_t4_student_config(teacher_cfg, p_ns)


def _select_ladder_specs(raw_arms: str) -> tuple[tuple[str, str, bool, bool, bool, bool, str | None], ...]:
    if raw_arms.strip().lower() == "all":
        return LADDER_SPECS
    req = common.parse_csv_strings(raw_arms, "--arms", unique=True)
    by_name = {spec[0]: spec for spec in LADDER_SPECS}
    unknown = [a for a in req if a not in by_name]
    if unknown:
        raise ValueError(f"Unknown --arms entries {unknown}; valid choices: {list(LADDER_ARM_NAMES)} or 'all'")
    return tuple(by_name[a] for a in req)


def run_reproduction(args: argparse.Namespace) -> dict[str, Any]:
    if (
        args.ffn_size < 8
        or args.calib_batches < 1
        or args.dp_calib_batches < 1
        or args.val_batches < 1
        or args.val_div16_batches < 1
        or args.seq_len < 16
        or args.batch_size < 1
        or (args.max_ffn_x_samples is not None and args.max_ffn_x_samples < 16)
    ):
        raise ValueError("Numeric hyperparameters out of valid range")
    if args.path_label not in common.PATH_LABEL_CHOICES:
        raise ValueError(f"--path-label must be one of {common.PATH_LABEL_CHOICES}, got {args.path_label!r}")

    seeds = common.parse_csv_ints(args.seeds, "--seeds", min_val=0, unique=True)
    ladder_specs = _select_ladder_specs(args.arms)
    dev = common.resolve_device(args.device)
    t_start = time.perf_counter()

    train_articles: list[str] | None = None
    tok: Any = None
    val_std_bytes: int | None = None
    val_div16_bytes: int | None = None

    if args.smoke:
        teacher, smoke_base_cfg, calib_batches, heal_smoke, val_std, _ = pilot.build_smoke_planted_teacher_and_data(
            seed=seeds[0], device=dev, dtype=torch.float32, use_clos3=False, attn_mode=args.attn_mode
        )
        # Use disjoint planted heal split as the secondary `div16` smoke validation split
        val_div16 = heal_smoke[: max(1, min(len(heal_smoke), 4))]
        dp_quantum = 8
        max_ffn_x = 128 if args.max_ffn_x_samples is None else int(args.max_ffn_x_samples)
        v_chunk = 32
        smoke_ffn = int(smoke_base_cfg.ffn_size) if args.ffn_size == 3072 else int(args.ffn_size)
        base_s_cfg = _build_student_cfg_for_ffn(
            teacher.cfg, ffn_size=smoke_ffn, attn_mode=args.attn_mode, smoke=True, smoke_base_cfg=smoke_base_cfg
        )
        dp_ffn_raw = args.dp_ffn_sizes if args.dp_ffn_sizes is not None else "40,32,24"
        dp_ffn_sizes = common.parse_csv_ints(
            dp_ffn_raw, "--dp-ffn-sizes", min_val=8, max_val=int(teacher.cfg.ffn_size), unique=True
        )
        ds_prov = [
            es73.DatasetProvenanceV73(
                "smoke_planted_hybrid_std",
                "synthetic",
                "prose",
                int(sum(int(x.numel()) for x, _ in val_std)),
            ),
            es73.DatasetProvenanceV73(
                "smoke_planted_hybrid_div16",
                "synthetic",
                "prose",
                int(sum(int(x.numel()) for x, _ in val_div16)),
            ),
        ]
        val_meta: dict[str, Any] = {
            "calib_corpus": "smoke_planted_hybrid",
            "calib_tokens": int(sum(int(x.numel()) for x, _ in calib_batches)),
            "val_std_tokens": int(sum(int(x.numel()) for x, _ in val_std)),
            "val_std_same_doc_transitions": common.count_same_doc_transitions(val_std),
            "val_div16_tokens": int(sum(int(x.numel()) for x, _ in val_div16)),
            "val_div16_same_doc_transitions": common.count_same_doc_transitions(val_div16),
        }
    else:
        smoke_base_cfg = None
        teacher, tok, _ = pilot.load_hf_qwen35_teacher(
            args.model_id, device=dev, teacher_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32
        )
        train_articles, val_articles, calib_ds_name = common.load_wikitext_articles(
            calib_corpus=args.calib_corpus, cache_dir=args.cache_dir
        )
        calib_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        calib_arts_n = 0
        if args.section in ("both", "ladder"):
            calib_batches, calib_arts_n, _ = common.pack_diverse_articles(
                train_articles,
                tok,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                max_batches=args.calib_batches,
                target_articles=32,
                seed=None,
                track_bytes=False,
            )
        val_std, val_div16, v_meta = common.load_wikitext_std_and_div16_val(
            val_articles,
            tok,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            val_std_batches_n=args.val_batches,
            val_div16_batches_n=args.val_div16_batches,
        )
        val_std_bytes = v_meta["val_std_scored_utf8_bytes"]
        val_div16_bytes = v_meta["val_div16_scored_utf8_bytes"]
        dp_quantum = 128
        max_ffn_x = 16384 if args.max_ffn_x_samples is None else int(args.max_ffn_x_samples)
        v_chunk = 16384
        base_s_cfg = _build_student_cfg_for_ffn(
            teacher.cfg, ffn_size=int(args.ffn_size), attn_mode=args.attn_mode, smoke=False
        )
        dp_ffn_raw = args.dp_ffn_sizes if args.dp_ffn_sizes is not None else "3200,2944,2304"
        dp_ffn_sizes = common.parse_csv_ints(
            dp_ffn_raw, "--dp-ffn-sizes", min_val=dp_quantum, max_val=int(teacher.cfg.ffn_size), unique=True
        )
        ds_prov = []
        if args.section in ("both", "ladder"):
            ds_prov.append(
                es73.DatasetProvenanceV73(
                    calib_ds_name,
                    "train_calib",
                    "prose",
                    int(sum(int(x.numel()) for x, _ in calib_batches)),
                    n_docs=int(calib_arts_n),
                )
            )
        ds_prov.extend(
            [
                es73.DatasetProvenanceV73(
                    "Salesforce/wikitext:wikitext-2-raw-v1",
                    "validation_std",
                    "prose",
                    int(v_meta["val_std_tokens"]),
                    n_docs=int(v_meta["val_std_articles"]),
                ),
                es73.DatasetProvenanceV73(
                    "Salesforce/wikitext:wikitext-2-raw-v1",
                    "validation_div16",
                    "prose",
                    int(v_meta["val_div16_tokens"]),
                    n_docs=int(v_meta["val_div16_articles"]),
                ),
            ]
        )
        val_meta = {
            "calib_corpus": args.calib_corpus,
            "calib_tokens": (
                int(sum(int(x.numel()) for x, _ in calib_batches))
                if args.section in ("both", "ladder")
                else int(args.dp_calib_batches * args.batch_size * args.seq_len)
            ),
            **v_meta,
        }

    teacher_counts = {k: int(v) for k, v in pilot.count_core_and_total_parameters(teacher).items()}

    # 1. Full 8-Arm Compile Ladder (A1 .. A9)
    ladder: dict[str, Any] = {}
    s2_sketch_wall_s: float | None = None
    if args.section in ("both", "ladder"):
        t_sk0 = time.perf_counter()
        sketch0 = tr70.collect_s2_sketch(teacher, calib_batches, device=dev, max_ffn_x_samples=max_ffn_x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        s2_sketch_wall_s = float(time.perf_counter() - t_sk0)

        for arm_name, sw_mode, use_dp, use_eta, fit_gamma, use_vp, arm_attn_override in ladder_specs:
            arm_attn = args.attn_mode if arm_attn_override is None else arm_attn_override
            arm_s_cfg = dc_replace(base_s_cfg, attn_mode=arm_attn, per_layer_ffn_sizes=None)
            ladder[arm_name], _ = _compile_and_eval_arm(
                arm_name=arm_name,
                teacher=teacher,
                teacher_counts=teacher_counts,
                student_cfg=arm_s_cfg,
                sketch=sketch0,
                calib_batches=calib_batches,
                val_std=val_std,
                val_div16=val_div16,
                val_std_bytes=val_std_bytes,
                val_div16_bytes=val_div16_bytes,
                swiglu_mode=sw_mode,
                enable_dp=use_dp,
                ffn_dp_quantum=dp_quantum,
                seed=seeds[0],
                device=dev,
                enable_tier1=args.enable_tier1,
                adaptive_eta=use_eta,
                fit_terminal_norm_gamma=fit_gamma,
                enable_varproj_gate_lm=use_vp,
                vocab_chunk_size=v_chunk,
                path_label=args.path_label,
            )

    # 2. Multi-Cut x Multi-Seed DP Stability & Matched-Budget Uniform / Shuffled-DP Control
    dp_section: dict[str, Any] | None = None
    if args.section in ("both", "dp"):
        ev_std_key = "eval_post_t1_std" if args.enable_tier1 else "eval_pre_t1_std"
        ev_div_key = "eval_post_t1_div16" if args.enable_tier1 else "eval_pre_t1_div16"
        per_seed: dict[str, Any] = {}
        dp_vecs_by_cut: dict[str, list[tuple[int, ...]]] = {}
        metrics_by_cut: dict[str, dict[str, dict[str, list[float]]]] = {}

        for cut_ffn in dp_ffn_sizes:
            cut_key = f"ffn_{cut_ffn}"
            dp_vecs_by_cut[cut_key] = []
            metrics_by_cut[cut_key] = {
                arm: {"std_kl": [], "div16_kl": [], "compile_wall_s": []}
                for arm in ("dp_nonuniform", "uniform", "shuffled_dp")
            }

        # Published archived DP stability min-width table for Qwen3.5-0.8B (ffn=3584, quantum=128)
        published_dp_min_widths = {3200: 2560, 2944: 2176, 2304: 1408}
        dp_seed_n_docs: list[int] = []
        for s_val in seeds:
            if args.smoke:
                t_s, smoke_cfg_s, cal_s, heal_s, val_s_std, _ = pilot.build_smoke_planted_teacher_and_data(
                    seed=s_val, device=dev, dtype=torch.float32, use_clos3=False, attn_mode=args.attn_mode
                )
                val_s_div16 = heal_s[: max(1, min(len(heal_s), 4))]
                t_s_counts = {k: int(v) for k, v in pilot.count_core_and_total_parameters(t_s).items()}
                v_std_b_s, v_div_b_s = None, None
                cal_s_docs = 0
            else:
                assert train_articles is not None and tok is not None
                t_s, smoke_cfg_s = teacher, None
                val_s_std, val_s_div16 = val_std, val_div16
                t_s_counts = teacher_counts
                v_std_b_s, v_div_b_s = val_std_bytes, val_div16_bytes
                # Purely seed-addressed calibration slice (independent of list position!)
                cal_s, cal_s_docs, _ = common.pack_diverse_articles(
                    train_articles,
                    tok,
                    seq_len=args.seq_len,
                    batch_size=args.batch_size,
                    max_batches=args.dp_calib_batches,
                    target_articles=16,
                    seed=s_val,
                    track_bytes=False,
                )
            dp_seed_n_docs.append(int(cal_s_docs))

            t_sk_s0 = time.perf_counter()
            sk_s = tr70.collect_s2_sketch(t_s, cal_s, device=dev, max_ffn_x_samples=max_ffn_x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            sk_s_wall = float(time.perf_counter() - t_sk_s0)

            seed_cuts: dict[str, Any] = {}
            for cut_ffn in dp_ffn_sizes:
                cut_key = f"ffn_{cut_ffn}"
                s_cfg_cut = _build_student_cfg_for_ffn(
                    t_s.cfg,
                    ffn_size=cut_ffn,
                    attn_mode=args.attn_mode,
                    smoke=args.smoke,
                    smoke_base_cfg=smoke_cfg_s,
                )
                dp_min_w: int | None = None
                if int(t_s.cfg.ffn_size) == 3584 and dp_quantum == 128:
                    dp_min_w = published_dp_min_widths.get(int(cut_ffn))
                dp_arm, dp_widths = _compile_and_eval_arm(
                    arm_name=f"dp_{cut_key}_s{s_val}",
                    teacher=t_s,
                    teacher_counts=t_s_counts,
                    student_cfg=s_cfg_cut,
                    sketch=sk_s,
                    calib_batches=cal_s,
                    val_std=val_s_std,
                    val_div16=val_s_div16,
                    val_std_bytes=v_std_b_s,
                    val_div16_bytes=v_div_b_s,
                    swiglu_mode="obs_hybrid",
                    enable_dp=True,
                    ffn_dp_quantum=dp_quantum,
                    ffn_dp_min_width=dp_min_w,
                    seed=s_val,
                    device=dev,
                    enable_tier1=args.enable_tier1,
                    adaptive_eta=True,
                    fit_terminal_norm_gamma=False,
                    enable_varproj_gate_lm=False,
                    vocab_chunk_size=v_chunk,
                    path_label=args.path_label,
                )
                unif_arm, _ = _compile_and_eval_arm(
                    arm_name=f"uniform_{cut_key}_s{s_val}",
                    teacher=t_s,
                    teacher_counts=t_s_counts,
                    student_cfg=s_cfg_cut,
                    sketch=sk_s,
                    calib_batches=cal_s,
                    val_std=val_s_std,
                    val_div16=val_s_div16,
                    val_std_bytes=v_std_b_s,
                    val_div16_bytes=v_div_b_s,
                    swiglu_mode="obs_hybrid",
                    enable_dp=False,
                    ffn_dp_quantum=dp_quantum,
                    seed=s_val,
                    device=dev,
                    enable_tier1=args.enable_tier1,
                    adaptive_eta=True,
                    fit_terminal_norm_gamma=False,
                    enable_varproj_gate_lm=False,
                    vocab_chunk_size=v_chunk,
                    path_label=args.path_label,
                )
                shuf_widths = _deterministic_shuffle_widths(dp_widths, s_val, cut_ffn)
                if sorted(shuf_widths) != sorted(dp_widths):
                    raise RuntimeError(f"Shuffled width multiset mismatch on seed={s_val}, cut={cut_ffn}")
                shuf_cfg = dc_replace(s_cfg_cut, per_layer_ffn_sizes=shuf_widths)
                shuf_arm, _ = _compile_and_eval_arm(
                    arm_name=f"shuffled_{cut_key}_s{s_val}",
                    teacher=t_s,
                    teacher_counts=t_s_counts,
                    student_cfg=shuf_cfg,
                    sketch=sk_s,
                    calib_batches=cal_s,
                    val_std=val_s_std,
                    val_div16=val_s_div16,
                    val_std_bytes=v_std_b_s,
                    val_div16_bytes=v_div_b_s,
                    swiglu_mode="obs_hybrid",
                    enable_dp=False,
                    ffn_dp_quantum=dp_quantum,
                    seed=s_val,
                    device=dev,
                    enable_tier1=args.enable_tier1,
                    adaptive_eta=True,
                    fit_terminal_norm_gamma=False,
                    enable_varproj_gate_lm=False,
                    vocab_chunk_size=v_chunk,
                    path_label=args.path_label,
                )
                if not (dp_arm["per_layer_ffn_sum"] == unif_arm["per_layer_ffn_sum"] == shuf_arm["per_layer_ffn_sum"]):
                    raise RuntimeError(
                        f"Seed {s_val} cut {cut_ffn} FFN budget mismatch: "
                        f"dp={dp_arm['per_layer_ffn_sum']}, unif={unif_arm['per_layer_ffn_sum']}, "
                        f"shuf={shuf_arm['per_layer_ffn_sum']}"
                    )
                seed_cuts[cut_key] = {
                    "target_avg_ffn_size": int(cut_ffn),
                    "core_cut_pct": float(dp_arm["core_cut_pct"]),
                    "total_cut_pct": float(dp_arm["total_cut_pct"]),
                    "dp_nonuniform": dp_arm,
                    "uniform": unif_arm,
                    "shuffled_dp": shuf_arm,
                    "shuffled_distinct_from_dp": bool(shuf_widths != dp_widths),
                    "shuffled_multiset_exact": True,
                }
                dp_vecs_by_cut[cut_key].append(dp_widths)
                for arm_k, arm_d in (("dp_nonuniform", dp_arm), ("uniform", unif_arm), ("shuffled_dp", shuf_arm)):
                    metrics_by_cut[cut_key][arm_k]["std_kl"].append(float(arm_d[ev_std_key]["teacher_student_kl_mean"]))
                    metrics_by_cut[cut_key][arm_k]["div16_kl"].append(float(arm_d[ev_div_key]["teacher_student_kl_mean"]))
                    metrics_by_cut[cut_key][arm_k]["compile_wall_s"].append(float(arm_d["compile_wall_s"]))

            per_seed[str(s_val)] = {
                "seed": int(s_val),
                "calib_tokens": int(sum(int(x.numel()) for x, _ in cal_s)),
                "shared_sketch_wall_s": sk_s_wall,
                "cuts": seed_cuts,
            }

        summary_by_cut: dict[str, Any] = {}
        for cut_ffn in dp_ffn_sizes:
            cut_key = f"ffn_{cut_ffn}"
            vecs = dp_vecs_by_cut[cut_key]
            pair_matches: list[float] = []
            pair_mad: list[float] = []
            pair_spearman: list[float] = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    a_w, b_w = vecs[i], vecs[j]
                    pair_matches.append(sum(1 for x, y in zip(a_w, b_w, strict=True) if x == y) / float(len(a_w)))
                    pair_mad.append(sum(abs(x - y) for x, y in zip(a_w, b_w, strict=True)) / float(len(a_w)))
                    rho = common.spearman_rank_corr(a_w, b_w)
                    if rho is not None:
                        pair_spearman.append(rho)
            cut_sum: dict[str, Any] = {}
            for arm_k in ("dp_nonuniform", "uniform", "shuffled_dp"):
                s_stats = common.mean_std(metrics_by_cut[cut_key][arm_k]["std_kl"])
                d_stats = common.mean_std(metrics_by_cut[cut_key][arm_k]["div16_kl"])
                w_stats = common.mean_std(metrics_by_cut[cut_key][arm_k]["compile_wall_s"])
                cut_sum[arm_k] = {
                    "std_kl_mean": s_stats["mean"],
                    "std_kl_std": s_stats["std"],
                    "div16_kl_mean": d_stats["mean"],
                    "div16_kl_std": d_stats["std"],
                    "compile_wall_s_mean": w_stats["mean"],
                }
            cut_sum["dp_width_stability"] = {
                "pairwise_exact_width_match_mean": (sum(pair_matches) / len(pair_matches)) if pair_matches else None,
                "pairwise_mean_abs_width_diff": (sum(pair_mad) / len(pair_mad)) if pair_mad else None,
                "pairwise_spearman_mean": (sum(pair_spearman) / len(pair_spearman)) if pair_spearman else None,
                "pairwise_spearman_min": min(pair_spearman) if pair_spearman else None,
            }
            summary_by_cut[cut_key] = cut_sum

        dp_per_seed_tokens = [int(v["calib_tokens"]) for v in per_seed.values()]
        if args.section == "dp":
            val_meta["calib_tokens"] = int(dp_per_seed_tokens[0]) if dp_per_seed_tokens else 0
            val_meta["dp_calib_tokens_per_seed"] = dp_per_seed_tokens
            if not args.smoke:
                ds_prov.insert(
                    0,
                    es73.DatasetProvenanceV73(
                        calib_ds_name,
                        "train_calib_dp_per_seed",
                        "prose",
                        int(dp_per_seed_tokens[0]) if dp_per_seed_tokens else 0,
                        n_docs=int(dp_seed_n_docs[0]) if dp_seed_n_docs else None,
                    ),
                )
        elif args.section == "both":
            val_meta["dp_calib_tokens_per_seed"] = dp_per_seed_tokens

        dp_section = {
            "seeds": list(seeds),
            "dp_ffn_sizes": list(dp_ffn_sizes),
            "calib_tokens_per_seed": dp_per_seed_tokens,
            "calib_selection_policy": "seed_addressed_deterministic_article_shuffle",
            "shuffle_policy": "deterministic_seed_and_cut_addressed_distinct_multiset_permutation",
            "per_seed": per_seed,
            "summary_by_cut": summary_by_cut,
        }

    report: dict[str, Any] = {
        "schema_version": "chord_v73_reproduce_compile_and_dp_v2",
        "mode": "smoke" if args.smoke else "full",
        "section": args.section,
        "attn_mode": args.attn_mode,
        "path_label": args.path_label,
        "enable_tier1": bool(args.enable_tier1),
        "max_ffn_x_samples": int(max_ffn_x),
        "dataset_summary": val_meta,
        "teacher_counts": teacher_counts,
        "s2_sketch_wall_s": s2_sketch_wall_s,
        "compile_ladder": ladder if args.section in ("both", "ladder") else None,
        "dp_stability_ablation": dp_section,
        "total_wall_s": float(time.perf_counter() - t_start),
        "provenance": es73.build_provenance_metadata(
            device=dev,
            datasets=ds_prov,
            teacher_config=teacher.cfg,
            student_config=base_s_cfg,
            seeds={f"seed_{i}": s for i, s in enumerate(seeds)},
            student_path_label=args.path_label,
            repo_root=common.REPO_ROOT,
            extra_dependency_files=(
                Path(__file__).resolve(),
                Path(common.__file__).resolve(),
                common.V70_DIR / "chord_v70_macroblock.py",
            ),
            notes={
                "runner": "reproduce_v73_compile_and_dp.py",
                "mode": "smoke" if args.smoke else "full",
                "section": args.section,
                "calib_corpus": val_meta["calib_corpus"],
            },
        ),
    }
    es73.assert_strict_rfc8259_json(report)
    if args.output is not None:
        report["artifact_sha256"] = es73.save_json_atomic(args.output, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reproduce Chord v7.3 8-arm compile ladder & 3-cut x 3-seed DP stability ablation."
    )
    p.add_argument("--smoke", action="store_true", help="Fast CPU synthetic planted-teacher verification mode")
    p.add_argument(
        "--section",
        default="both",
        choices=("both", "ladder", "dp"),
        help="Which experiment section to run: 'ladder' (8 arms), 'dp' (3 cuts x seeds), or 'both'",
    )
    p.add_argument(
        "--arms",
        default="all",
        help=f"Comma-separated compile ladder arms or 'all' ({','.join(LADDER_ARM_NAMES)})",
    )
    p.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B", help="HF model ID for full GPU runs")
    p.add_argument("--device", default="cpu", help="Torch device ('cpu', 'cuda', or 'cuda:<idx>')")
    p.add_argument(
        "--calib-corpus",
        default="wikitext103",
        choices=("wikitext103", "wikitext2"),
        help="Calibration corpus for full runs (default: 'wikitext103' matching published ladder)",
    )
    p.add_argument("--ffn-size", type=int, default=3072, help="Target average FFN width for compile ladder")
    p.add_argument(
        "--dp-ffn-sizes",
        default=None,
        help="Comma-separated average FFN widths for DP stability (default: '40,32,24' smoke; '3200,2944,2304' full)",
    )
    p.add_argument("--attn-mode", default="anchor_exact", choices=("anchor_exact", "paged_secant", "grouped_paged"))
    p.add_argument("--seeds", default=None, help="Comma-separated seeds (default: '2026,2027' smoke; 3-seed L4 full)")
    p.add_argument(
        "--calib-batches", type=int, default=128, help="Calibration batches for compile ladder (128x128=16384 tok)"
    )
    p.add_argument(
        "--dp-calib-batches",
        type=int,
        default=32,
        help="Calibration batches per seed for DP stability (32x128=4096 tok)",
    )
    p.add_argument(
        "--val-batches",
        type=int,
        default=16,
        help="Standard validation batches (16x128=2048 tok, 2032 same-doc transitions)",
    )
    p.add_argument(
        "--val-div16-batches",
        type=int,
        default=64,
        help="Diverse-16 validation batches (64x128=8192 tok, 8128 same-doc transitions)",
    )
    p.add_argument(
        "--max-ffn-x-samples",
        type=int,
        default=None,
        help="S2 FFN activation sample budget (default: 128 smoke, 16384 full)",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="Sequence length for full mode (default: 128 matching published L4 artifacts)",
    )
    p.add_argument("--batch-size", type=int, default=1, help="Batch size for full mode")
    p.add_argument("--enable-tier1", action="store_true", help="Run zero-backprop Tier-1 alignment after compile")
    p.add_argument(
        "--path-label",
        default="certified",
        choices=common.PATH_LABEL_CHOICES,
        help="Attention execution & provenance path ('certified' or 'fast')",
    )
    p.add_argument("--cache-dir", default=None, help="Optional HF cache directory")
    p.add_argument("--output", type=Path, default=None, help="Optional output path for strict RFC-8259 JSON")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.seeds is None:
        args.seeds = "2026,2027" if args.smoke else "20260730,20260731,20260732"
    rep = run_reproduction(args)
    parts = [f"mode={rep['mode']}", f"section={rep['section']}"]
    if rep["compile_ladder"]:
        parts.append(f"ladder_arms={len(rep['compile_ladder'])}")
    if rep["dp_stability_ablation"]:
        s_cut = rep["dp_stability_ablation"]["summary_by_cut"]
        first_k = next(iter(s_cut))
        parts.append(
            f"dp_cuts={len(s_cut)} ({first_k}: dp_kl={s_cut[first_k]['dp_nonuniform']['std_kl_mean']:.4f}, "
            f"unif_kl={s_cut[first_k]['uniform']['std_kl_mean']:.4f}, "
            f"shuf_kl={s_cut[first_k]['shuffled_dp']['std_kl_mean']:.4f})"
        )
    parts.append(f"wall={rep['total_wall_s']:.2f}s")
    print(f"[PASS] reproduce_v73_compile_and_dp ({', '.join(parts)})")


if __name__ == "__main__":
    main()
