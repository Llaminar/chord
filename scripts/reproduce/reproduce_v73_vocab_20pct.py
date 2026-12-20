#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""One-command reproducible runner for the Chord v7.3 -20% Two-Metric Tied Vocab Flagship Shootout.

Reproduces ``l4_v73_vocab_20pct_flagship_shootout.json`` by invoking cleared library APIs in
``vocab_compression_v73.py``, ``pilot_qwen35_0p8b_v70.py``, ``atg_transport_v70.py``, and
``eval_suite_v73.py`` (zero duplicated solver math):
  1. Exact Joint Bellman DP allocation & optimality certificate at ``--target-cut-pct`` (default
     ``20.0``), binding deployed vocab & joint-core dimensions directly to the solved DP plan
     unless explicitly overridden via CLI.
  2. All 7 end-to-end tied shootout arms evaluated on BOTH ``std`` and ``div16`` validation splits
     (with true student hidden states recomputed through the backbone via ``embed_override=mod.embed``
     for BOTH terminal-gain fitting AND evaluation, plus folded-norm verification):
     - ``arm0_original_teacher`` (dense teacher reference),
     - ``arm4a_naive_global_euclidean_svd`` (unweighted global SVD at matched params),
     - ``arm4b_unweighted_head_tail`` (unweighted Euclidean head-tail at matched params),
     - ``arm1_two_metric_single_tier`` (Two-Metric single-tier head-tail + terminal gain),
     - ``arm2_two_metric_2tier_matched`` (Two-Metric matched-cost 2-tier head-tail + terminal gain),
     - ``arm3a_joint_flagship_single_tier`` (DP core + 1-tier tied vocab, when ``--include-joint-core``),
     - ``arm3b_joint_flagship_2tier`` (DP core + 2-tier tied vocab, when ``--include-joint-core``).
  3. BF16 ``lm_head_packed`` vs dense latency microbenchmark on CUDA (``T=1, 16, 128``) plus
     analytical BF16 decode read-byte speedup on all devices.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as common  # noqa: E402
import atg_transport_v70 as tr70  # noqa: E402
import chord_v70_macroblock as mb70  # noqa: E402
import eval_suite_v73 as es73  # noqa: E402
import pilot_qwen35_0p8b_v70 as pilot  # noqa: E402
import vocab_compression_v73 as vc73  # noqa: E402


def _build_smoke_tied_teacher_and_data(
    *, seed: int, device: torch.device
) -> tuple[
    mb70.QwenHybridTeacher,
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    dict[str, int],
]:
    """Build a tiny genuine 1-macro tied ``QwenHybridTeacher`` with Zipfian low-rank embeddings."""
    v_sz, d_m, ffn_sz = 192, 32, 64
    cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=v_sz,
        hidden_size=d_m,
        ffn_size=ffn_sz,
        n_macro_blocks=1,
        delta_per_macro=1,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=2,
        attn_num_kv_heads=1,
        attn_head_dim=16,
        conv_kernel_size=4,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    teacher = mb70.QwenHybridTeacher(cfg).to(device=device, dtype=torch.float32).eval()

    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    b_mid = torch.randn((16, d_m), generator=gen, dtype=torch.float32) * 0.30
    b_far = b_mid[:6]
    w_emb = torch.randn((v_sz, d_m), generator=gen, dtype=torch.float32) * 0.015
    w_emb[:32] = torch.randn((32, d_m), generator=gen, dtype=torch.float32) * 0.40
    w_emb[32:104] = w_emb[32:104] + torch.randn((72, 16), generator=gen, dtype=torch.float32) @ b_mid
    w_emb[104:] = w_emb[104:] + torch.randn((v_sz - 104, 6), generator=gen, dtype=torch.float32) @ b_far
    with torch.no_grad():
        teacher.embed_tokens.weight.copy_(w_emb.to(device=device, dtype=torch.float32))
        teacher.lm_head.weight = teacher.embed_tokens.weight

    zipf_p = torch.arange(1, v_sz + 1, dtype=torch.float64).pow(-1.25)
    zipf_p = zipf_p / zipf_p.sum()

    def _sample_batches(n_b: int, bsz: int, seq_l: int, doc_base: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out_b: list[tuple[torch.Tensor, torch.Tensor]] = []
        for bi in range(n_b):
            ids = torch.multinomial(zipf_p, bsz * seq_l, replacement=True, generator=gen).view(bsz, seq_l).to(
                dtype=torch.long
            )
            docs = torch.full((bsz, seq_l), doc_base + bi, dtype=torch.long)
            out_b.append((ids, docs))
        return out_b

    calib_b = _sample_batches(4, 2, 16, doc_base=0)
    val_std_b = _sample_batches(2, 2, 16, doc_base=100)
    val_div16_b = _sample_batches(4, 2, 16, doc_base=200)
    dims = {
        "v_sz": v_sz,
        "d_m": d_m,
        "v_head": 32,
        "r_single": 12,
        "r_mid": 16,
        "r_far": 8,
        "v_chunk": 32,
        "joint_ffn": 40,
        "dp_quantum": 8,
    }
    return teacher, calib_b, val_std_b, val_div16_b, dims


@torch.no_grad()
def _extract_backbone_hiddens_and_targets(
    model: Any,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    embed_override: Any | None = None,
    path_label: str = "fast",
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Extract full-position ``h_post`` (`B*T`), input token IDs, and same-doc shifted targets (`-100` masked)."""
    h_list: list[torch.Tensor] = []
    inp_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    for x, doc in batches:
        x_d = x.to(device=device)
        d_d = doc.to(device=device)
        bsz, seq_len = x_d.shape
        h_post = common.forward_backbone_h_post(
            model, x_d, d_d, embed_override=embed_override, path_label=path_label
        ).detach()
        tgt = torch.full((bsz, seq_len), -100, dtype=torch.long, device=device)
        if seq_len > 1:
            same_doc = d_d[:, 1:].eq(d_d[:, :-1])
            tgt[:, :-1] = x_d[:, 1:].masked_fill(~same_doc, -100)
        h_list.append(h_post.reshape(-1, h_post.shape[-1]))
        inp_list.append(x_d.reshape(-1))
        tgt_list.append(tgt.reshape(-1))
    return h_list, inp_list, tgt_list


@torch.no_grad()
def _benchmark_lm_head_bf16(
    vocab_mod: vc73.TiedHeadTailVocabV73,
    w_teacher: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Benchmark BF16 packed vs unpacked vs dense ``lm_head`` latency on CUDA (skipped cleanly on CPU)."""
    dense_bytes = int(vocab_mod.dense_baseline_parameters()) * 2
    comp_bytes = int(vocab_mod.count_parameters()) * 2
    theo_speedup = float(dense_bytes) / float(max(1, comp_bytes))
    if device.type != "cuda":
        return {
            "skipped_reason": "bf16_cuda_microbench_requires_cuda",
            "dense_read_bytes_bf16": dense_bytes,
            "decode_read_bytes_bf16": comp_bytes,
            "theoretical_decode_read_speedup": theo_speedup,
        }
    w_bf16 = w_teacher.detach().to(device=device, dtype=torch.bfloat16)
    mod_bf16 = vc73.TiedHeadTailVocabV73(
        vocab_mod.vocab_size,
        vocab_mod.d_model,
        vocab_mod.v_head,
        vocab_mod.r_mid,
        v_mid=vocab_mod.v_mid,
        r_far=vocab_mod.r_far,
        perm=vocab_mod.perm,
        bias=(vocab_mod.bias is not None),
        device=device,
        dtype=torch.bfloat16,
        _validate_perm=False,
    )
    mod_bf16.load_state_dict(
        {
            k: v.to(device=device, dtype=(torch.bfloat16 if v.is_floating_point() else v.dtype))
            for k, v in vocab_mod.state_dict().items()
        }
    )
    mod_bf16.eval()

    out: dict[str, Any] = {}
    for n_tok in (1, 16, 128):
        h_in = torch.randn((n_tok, vocab_mod.d_model), device=device, dtype=torch.bfloat16)

        def _time_fn(fn: Any, warmup: int = 8, iters: int = 24, x: torch.Tensor = h_in) -> float:
            for _ in range(warmup):
                _ = fn(x)
            stream = torch.cuda.current_stream(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(stream)
            for _ in range(iters):
                _ = fn(x)
            ev1.record(stream)
            torch.cuda.synchronize(device)
            return float(ev0.elapsed_time(ev1)) / float(iters)

        dense_ms = _time_fn(lambda x: F.linear(x, w_bf16))
        packed_ms = _time_fn(mod_bf16.lm_head_packed)
        unpacked_ms = _time_fn(mod_bf16.lm_head)
        out[f"tok_{n_tok}"] = {
            "dense_bf16_ms": dense_ms,
            "compressed_packed_bf16_ms": packed_ms,
            "compressed_unpacked_bf16_ms": unpacked_ms,
            "packed_speedup_vs_dense": float(dense_ms / max(1e-9, packed_ms)),
            "unpacked_speedup_vs_dense": float(dense_ms / max(1e-9, unpacked_ms)),
        }
    return out


def _annotate_rel_ppl(metrics: dict[str, float], teacher_ppl: float) -> dict[str, float]:
    out = dict(metrics)
    if math.isfinite(teacher_ppl) and teacher_ppl > 0.0 and math.isfinite(float(out["ppl"])):
        out["rel_ppl_increase_pct_vs_teacher"] = float(100.0 * (float(out["ppl"]) - teacher_ppl) / teacher_ppl)
    return out


def _fit_and_eval_tied_arm(
    *,
    label: str,
    backbone: Any,
    vocab_mod: vc73.TiedHeadTailVocabV73,
    w_teacher: torch.Tensor,
    calib_b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_std_b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    val_div16_b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    calib_h_teacher: Sequence[torch.Tensor],
    val_h_teacher_std: torch.Tensor,
    val_tgt_std: torch.Tensor,
    val_h_teacher_div16: torch.Tensor,
    val_tgt_div16: torch.Tensor,
    teacher_ppl_std: float,
    teacher_ppl_div16: float,
    core_params: int,
    teacher_total_params: int,
    vocab_chunk_size: int,
    path_label: str,
    device: torch.device,
    compile_diag: dict[str, Any],
    compile_wall_s: float,
    run_microbench: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """True end-to-end tied arm evaluation: recomputes student hiddens via ``embed_override=vocab_mod.embed``."""
    # 1. Recompute TRUE student calibration hiddens with compressed input embedding
    cal_hs_list, _, _ = _extract_backbone_hiddens_and_targets(
        backbone, calib_b, device, embed_override=vocab_mod.embed, path_label=path_label
    )
    if len(calib_h_teacher) >= 2:
        g_tr_t = torch.cat(list(calib_h_teacher[:-1]), dim=0)
        g_tr_s = torch.cat(cal_hs_list[:-1], dim=0)
        g_va_t: torch.Tensor | None = calib_h_teacher[-1]
        g_va_s: torch.Tensor | None = cal_hs_list[-1]
    else:
        g_tr_t = calib_h_teacher[0]
        g_tr_s = cal_hs_list[0]
        g_va_t = None
        g_va_s = None

    t_g0 = time.perf_counter()
    g_vec, g_diag = vc73.fit_terminal_gain_v73(
        vocab_mod,
        g_tr_t,
        w_teacher,
        g_tr_s,
        val_h_teacher=g_va_t,
        val_y_student_pre_gain=g_va_s,
        vocab_chunk_size=vocab_chunk_size,
        tok_chunk_size=128,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gain_wall_s = float(time.perf_counter() - t_g0)
    gain_rolled_back = bool(g_diag["rolled_back"])
    gain_accepted = not gain_rolled_back

    # 2. Recompute TRUE student validation hiddens on BOTH std and div16 splits
    t_e0 = time.perf_counter()
    val_hs_std_list, _, _ = _extract_backbone_hiddens_and_targets(
        backbone, val_std_b, device, embed_override=vocab_mod.embed, path_label=path_label
    )
    val_hs_div16_list, _, _ = _extract_backbone_hiddens_and_targets(
        backbone, val_div16_b, device, embed_override=vocab_mod.embed, path_label=path_label
    )
    val_hs_std = torch.cat(val_hs_std_list, dim=0)
    val_hs_div16 = torch.cat(val_hs_div16_list, dim=0)

    std_pre = _annotate_rel_ppl(
        vc73.chunked_vocab_kl_and_nll(
            vocab_mod,
            val_h_teacher_std,
            w_teacher,
            val_hs_std,
            target_ids=val_tgt_std,
            ignore_index=-100,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=128,
            terminal_gain=None,
        ),
        teacher_ppl_std,
    )
    std_post = _annotate_rel_ppl(
        vc73.chunked_vocab_kl_and_nll(
            vocab_mod,
            val_h_teacher_std,
            w_teacher,
            val_hs_std,
            target_ids=val_tgt_std,
            ignore_index=-100,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=128,
            terminal_gain=g_vec,
        ),
        teacher_ppl_std,
    )
    div16_pre = _annotate_rel_ppl(
        vc73.chunked_vocab_kl_and_nll(
            vocab_mod,
            val_h_teacher_div16,
            w_teacher,
            val_hs_div16,
            target_ids=val_tgt_div16,
            ignore_index=-100,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=128,
            terminal_gain=None,
        ),
        teacher_ppl_div16,
    )
    div16_post = _annotate_rel_ppl(
        vc73.chunked_vocab_kl_and_nll(
            vocab_mod,
            val_h_teacher_div16,
            w_teacher,
            val_hs_div16,
            target_ids=val_tgt_div16,
            ignore_index=-100,
            vocab_chunk_size=vocab_chunk_size,
            tok_chunk_size=128,
            terminal_gain=g_vec,
        ),
        teacher_ppl_div16,
    )

    # 3. Fold terminal gain directly into final RMSNorm weight (0 extra deployed parameters!)
    norm_mod = backbone.final_norm
    orig_norm_w = norm_mod.weight.detach().clone()
    unit_off = bool(getattr(norm_mod, "unit_offset", False))
    try:
        folded_w = vc73.fold_scalar_gain_into_norm_weight(orig_norm_w, g_vec, unit_offset=unit_off)
        with torch.no_grad():
            norm_mod.weight.copy_(folded_w.to(device=orig_norm_w.device, dtype=orig_norm_w.dtype))
        val_hs_folded_list, _, _ = _extract_backbone_hiddens_and_targets(
            backbone, val_std_b, device, embed_override=vocab_mod.embed, path_label=path_label
        )
        val_hs_folded = torch.cat(val_hs_folded_list, dim=0)
        std_folded = _annotate_rel_ppl(
            vc73.chunked_vocab_kl_and_nll(
                vocab_mod,
                val_h_teacher_std,
                w_teacher,
                val_hs_folded,
                target_ids=val_tgt_std,
                ignore_index=-100,
                vocab_chunk_size=vocab_chunk_size,
                tok_chunk_size=128,
                terminal_gain=None,
            ),
            teacher_ppl_std,
        )
    finally:
        with torch.no_grad():
            norm_mod.weight.copy_(orig_norm_w)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_wall_s = float(time.perf_counter() - t_e0)

    orig_vocab_params = int(vocab_mod.dense_baseline_parameters())
    comp_vocab_params = int(vocab_mod.count_parameters())
    total_params = int(core_params + comp_vocab_params)
    out: dict[str, Any] = {
        "label": label,
        "end_to_end_tied_input_output": True,
        "path_label": path_label,
        "core_params": int(core_params),
        "vocab_params": comp_vocab_params,
        "orig_vocab_params": orig_vocab_params,
        "total_params": total_params,
        "vocab_cut_pct": float(100.0 * (orig_vocab_params - comp_vocab_params) / float(orig_vocab_params)),
        "total_cut_pct": float(100.0 * (teacher_total_params - total_params) / float(teacher_total_params)),
        "theoretical_decode_read_speedup": float(orig_vocab_params) / float(max(1, comp_vocab_params)),
        "compile_wall_s": float(compile_wall_s),
        "gain_fit_wall_s": gain_wall_s,
        "eval_wall_s": eval_wall_s,
        "gain_accepted": bool(gain_accepted),
        "gain_rolled_back": bool(gain_rolled_back),
        "gain_rollback_reason": g_diag.get("rollback_reason"),
        "gain_diagnostics": dict(g_diag),
        "compile_diagnostics": dict(compile_diag),
        "std_pre_gain": std_pre,
        "std_post_gain": std_post,
        "std_folded_norm": std_folded,
        "div16_pre_gain": div16_pre,
        "div16_post_gain": div16_post,
    }
    if run_microbench:
        out["lm_head_bf16_microbench"] = _benchmark_lm_head_bf16(vocab_mod, w_teacher, device)
    if extra:
        out.update(extra)
    return out


def _derive_two_tier_ranks(r_single: int, d_model: int) -> tuple[int, int]:
    """Derive matched 2-tier ``(r_mid, r_far)`` satisfying ``1 <= r_far < r_single < r_mid < d_model``."""
    if r_single == 384 and d_model >= 1024:
        return 512, 256
    r_mid = min(d_model - 1, max(r_single + 1, int(round(r_single * 4.0 / 3.0))))
    r_far = max(1, min(r_single - 1, int(round(r_single * 2.0 / 3.0))))
    if not (1 <= r_far < r_single < r_mid < d_model):
        raise ValueError(
            f"Cannot form valid 2-tier ranks around r_single={r_single} for d_model={d_model}; "
            "pass explicit --r-mid and --r-far"
        )
    return r_mid, r_far


def _build_joint_student_cfg(teacher_cfg: Any, joint_ffn: int) -> Any:
    """Build the exact deployed tied ``ChordV70Config`` used by Joint Flagship Arm 3a/3b."""
    p_ns = pilot.build_arg_parser().parse_args(
        [
            "--chord-v73",
            "--no-clos3",
            "--student-hidden-size",
            str(teacher_cfg.hidden_size),
            "--student-ffn-size",
            str(joint_ffn),
            "--student-delta-k-dim",
            str(teacher_cfg.delta_head_k_dim),
            "--student-delta-v-dim",
            str(teacher_cfg.delta_head_v_dim),
            "--student-attn-head-dim",
            str(teacher_cfg.attn_head_dim),
            "--attn-mode",
            "anchor_exact",
            "--tie-word-embeddings",
        ]
    )
    return pilot.build_t4_student_config(teacher_cfg, p_ns)


def _resolve_deployed_joint_ffn(
    *,
    teacher_cfg: Any,
    teacher_total_params: int,
    target_cut_pct: float,
    v_head: int,
    r_single: int,
    r_mid: int,
    r_far: int,
    dp_quantum: int,
) -> int:
    """Compute exact quantum-feasible deployed FFN width meeting ``target_cut_pct`` (`B4`).

    Uses the exact deployed ``ChordV70Config.parameter_summary()['core_params']`` minus SwiGLU
    FFN weights plus deployed 1-tier / 2-tier tied vocab storage so the compiled Arm 3a/3b
    student strictly satisfies ``deployed_total_params <= floor(teacher_total * (1 - cut))``
    AND ``(n_ffn_layers * joint_ffn) % dp_quantum == 0`` for exact-budget per-layer FFN DP.
    """
    v_sz = int(teacher_cfg.vocab_size)
    d_m = int(teacher_cfg.hidden_size)
    n_ffn_layers = int(teacher_cfg.n_macro_blocks) * (int(teacher_cfg.delta_per_macro) + 1)
    t_ffn = int(teacher_cfg.ffn_size)
    v_tail = v_sz - int(v_head)
    v_mid_2t, v_far_2t, _ = vc73.compute_matched_two_tier_split(v_tail, d_m, r_single, r_mid, r_far)
    vp_1t = int(vc73.vocab_storage_params(d_m, v_head, v_tail, r_single))
    vp_2t = int(vc73.vocab_storage_params(d_m, v_head, v_mid_2t, r_mid, v_far=v_far_2t, r_far=r_far))
    deployed_vocab_max = max(vp_1t, vp_2t)

    ref_cfg = _build_joint_student_cfg(teacher_cfg, t_ffn)
    ref_core = int(ref_cfg.parameter_summary()["core_params"])
    non_ffn_core = ref_core - n_ffn_layers * 3 * d_m * t_ffn

    budget_params = int(math.floor(int(teacher_total_params) * (1.0 - float(target_cut_pct) / 100.0)))
    rem_ffn_params = budget_params - deployed_vocab_max - non_ffn_core
    step_w = dp_quantum // math.gcd(n_ffn_layers, dp_quantum)
    w_max = (t_ffn // dp_quantum) * dp_quantum
    if w_max < dp_quantum:
        raise ValueError(f"Teacher ffn_size={t_ffn} < dp_quantum={dp_quantum}")
    raw_avg_ffn = rem_ffn_params // (n_ffn_layers * 3 * d_m)
    feas_ffn = min(w_max, (raw_avg_ffn // step_w) * step_w)
    if feas_ffn < dp_quantum:
        min_dep = non_ffn_core + n_ffn_layers * 3 * d_m * dp_quantum + deployed_vocab_max
        max_cut = 100.0 * (teacher_total_params - min_dep) / float(teacher_total_params)
        raise ValueError(
            f"--target-cut-pct={target_cut_pct:.2f}% is infeasible for deployed architecture "
            f"(budget={budget_params:,} < minimum quantum-feasible deployed params={min_dep:,}, "
            f"max feasible cut={max_cut:.2f}% with v_head={v_head}, r_single={r_single})"
        )
    return int(feas_ffn)


def run_reproduction(args: argparse.Namespace) -> dict[str, Any]:
    common.validate_nonneg_seed(args.seed, "--seed")
    if not (math.isfinite(args.target_cut_pct) and 0.0 < args.target_cut_pct < 90.0):
        raise ValueError(f"--target-cut-pct must be finite and in (0, 90), got {args.target_cut_pct}")
    if args.lambda_in is not None and not (math.isfinite(args.lambda_in) and args.lambda_in >= 0.0):
        raise ValueError(f"--lambda-in must be finite and >= 0, got {args.lambda_in}")
    if (
        args.calib_batches < 1
        or args.val_batches < 1
        or args.val_div16_batches < 1
        or args.seq_len < 16
        or args.batch_size < 1
    ):
        raise ValueError("Numeric batch/sequence hyperparameters must be strictly positive")
    if args.path_label not in common.PATH_LABEL_CHOICES:
        raise ValueError(f"--path-label must be one of {common.PATH_LABEL_CHOICES}, got {args.path_label!r}")

    dev = common.resolve_device(args.device)
    t_start = time.perf_counter()

    # 1. Exact Qwen3.5-0.8B Joint Bellman DP budget & optimality certificate (fail-closed if infeasible!)
    orig_total, catalog = vc73.build_qwen35_0p8b_reference_catalog()
    min_feasible_params = sum(min(opt.params for opt in comp.options) for comp in catalog)
    budget_params = int(math.floor(orig_total * (1.0 - args.target_cut_pct / 100.0)))
    if budget_params < min_feasible_params:
        max_cut_pct = 100.0 * (orig_total - min_feasible_params) / float(orig_total)
        raise ValueError(
            f"--target-cut-pct={args.target_cut_pct:.2f}% requires budget_params={budget_params:,}, "
            f"which is below the reference catalog minimum {min_feasible_params:,} (max cut {max_cut_pct:.2f}%)"
        )
    dp_res = vc73.solve_joint_compression_dp_v73(catalog, budget_params=budget_params, device=dev)
    dp_cert_ok = vc73.verify_joint_bellman_certificate_v73(catalog, dp_res)
    if not dp_cert_ok:
        raise RuntimeError("Joint Bellman DP certificate failed verification")

    dp_vocab_meta = dict(dp_res.selected_options["vocab"].metadata)
    dp_ffn_widths = [
        int(opt.metadata["ffn_width"])
        for name, opt in sorted(dp_res.selected_options.items())
        if name.startswith("ffn_")
    ]
    dp_avg_ffn = int(sum(dp_ffn_widths) // max(1, len(dp_ffn_widths)))
    joint_dp_summary: dict[str, Any] = {
        "orig_total_params": int(orig_total),
        "budget_params": int(budget_params),
        "selected_total_params": int(dp_res.total_params),
        "removed_params": int(orig_total - dp_res.total_params),
        "cut_pct": float(100.0 * (orig_total - dp_res.total_params) / float(orig_total)),
        "certificate_valid": bool(dp_cert_ok),
        "bellman_approx_slack": float(dp_res.bellman_approx_slack),
        "dp_planned_v_head": int(dp_vocab_meta["v_head"]),
        "dp_planned_r_single": int(dp_vocab_meta["r"]),
        "dp_planned_avg_ffn_size": int(dp_avg_ffn),
        "selected_options": {
            k: {
                "label": v.label,
                "params": int(v.params),
                "kl_distortion": float(v.kl_distortion),
                "metadata": dict(v.metadata),
            }
            for k, v in dp_res.selected_options.items()
        },
    }

    # 2. Load genuine tied teacher backbone + calibration / std / div16 datasets
    cli_overrode_dp = any(
        x is not None for x in (args.v_head, args.r_single, args.r_mid, args.r_far, args.joint_core_ffn_size)
    )
    if args.smoke:
        teacher, calib_b, val_std_b, val_div16_b, s_dims = _build_smoke_tied_teacher_and_data(
            seed=args.seed, device=dev
        )
        v_sz, d_m = s_dims["v_sz"], s_dims["d_m"]
        v_head = s_dims["v_head"] if args.v_head is None else int(args.v_head)
        r_single = s_dims["r_single"] if args.r_single is None else int(args.r_single)
        r_mid = s_dims["r_mid"] if args.r_mid is None else int(args.r_mid)
        r_far = s_dims["r_far"] if args.r_far is None else int(args.r_far)
        v_chunk = s_dims["v_chunk"]
        joint_ffn = s_dims["joint_ffn"] if args.joint_core_ffn_size is None else int(args.joint_core_ffn_size)
        dp_quantum = s_dims["dp_quantum"]
        max_ffn_x = 128
        ds_prov = [
            es73.DatasetProvenanceV73(
                "smoke_zipf_tied_std", "synthetic", "prose", int(sum(int(x.numel()) for x, _ in val_std_b))
            ),
            es73.DatasetProvenanceV73(
                "smoke_zipf_tied_div16", "synthetic", "prose", int(sum(int(x.numel()) for x, _ in val_div16_b))
            ),
        ]
        val_meta: dict[str, Any] = {
            "calib_tokens": int(sum(int(x.numel()) for x, _ in calib_b)),
            "val_std_tokens": int(sum(int(x.numel()) for x, _ in val_std_b)),
            "val_std_same_doc_transitions": common.count_same_doc_transitions(val_std_b),
            "val_div16_tokens": int(sum(int(x.numel()) for x, _ in val_div16_b)),
            "val_div16_same_doc_transitions": common.count_same_doc_transitions(val_div16_b),
        }
    else:
        teacher, tok, _ = pilot.load_hf_qwen35_teacher(
            args.model_id, device=dev, teacher_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32
        )
        train_articles, val_articles, calib_ds_name = common.load_wikitext_articles(
            calib_corpus=args.calib_corpus, cache_dir=args.cache_dir
        )
        calib_b, calib_arts_n, _ = common.pack_diverse_articles(
            train_articles,
            tok,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            max_batches=args.calib_batches,
            target_articles=32,
            seed=None,
            track_bytes=False,
        )
        val_std_b, val_div16_b, v_meta = common.load_wikitext_std_and_div16_val(
            val_articles,
            tok,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            val_std_batches_n=args.val_batches,
            val_div16_batches_n=args.val_div16_batches,
        )
        v_sz, d_m = int(teacher.cfg.vocab_size), int(teacher.cfg.hidden_size)
        # Bind deployed dimensions directly to the solved Joint Bellman DP plan unless overridden!
        if args.v_head is None and args.r_single is None and int(dp_vocab_meta["r"]) == 0:
            raise ValueError(
                f"Joint Bellman DP at --target-cut-pct={args.target_cut_pct:.2f}% selected uncompressed vocab "
                f"({dp_res.selected_options['vocab'].label}); increase --target-cut-pct or pass explicit "
                "--v-head/--r-single to run the vocab compression shootout"
            )
        v_head = int(dp_vocab_meta["v_head"]) if args.v_head is None else int(args.v_head)
        r_single = int(dp_vocab_meta["r"]) if args.r_single is None else int(args.r_single)
        if args.r_mid is None and args.r_far is None:
            r_mid, r_far = _derive_two_tier_ranks(r_single, d_m)
        else:
            auto_mid, auto_far = _derive_two_tier_ranks(r_single, d_m)
            r_mid = auto_mid if args.r_mid is None else int(args.r_mid)
            r_far = auto_far if args.r_far is None else int(args.r_far)
        joint_ffn = int(dp_avg_ffn) if args.joint_core_ffn_size is None else int(args.joint_core_ffn_size)
        v_chunk = 16384
        dp_quantum = 128
        max_ffn_x = 4096
        ds_prov = [
            es73.DatasetProvenanceV73(
                calib_ds_name,
                "train_calib",
                "prose",
                int(sum(int(x.numel()) for x, _ in calib_b)),
                n_docs=int(calib_arts_n),
            ),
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
        val_meta = {"calib_tokens": int(sum(int(x.numel()) for x, _ in calib_b)), **v_meta}

    if not (0 <= v_head < v_sz and 1 <= r_far < r_single < r_mid < d_m):
        raise ValueError(
            f"Invalid vocab split dimensions: v_head={v_head}, v_sz={v_sz}, "
            f"r_far={r_far}, r_single={r_single}, r_mid={r_mid}, d_model={d_m}"
        )
    teacher_counts = {k: int(v) for k, v in pilot.count_core_and_total_parameters(teacher).items()}
    if args.joint_core_ffn_size is None and args.include_joint_core:
        joint_ffn = _resolve_deployed_joint_ffn(
            teacher_cfg=teacher.cfg,
            teacher_total_params=teacher_counts["total_params"],
            target_cut_pct=float(args.target_cut_pct),
            v_head=v_head,
            r_single=r_single,
            r_mid=r_mid,
            r_far=r_far,
            dp_quantum=dp_quantum,
        )
        if args.smoke:
            joint_ffn = min(joint_ffn, s_dims["joint_ffn"])

    n_ffn_layers_chk = int(teacher.cfg.n_macro_blocks) * (int(teacher.cfg.delta_per_macro) + 1)
    if args.include_joint_core:
        if joint_ffn < dp_quantum or joint_ffn > int(teacher.cfg.ffn_size):
            raise ValueError(f"joint_core_ffn_size ({joint_ffn}) must be in [{dp_quantum}, {teacher.cfg.ffn_size}]")
        if (n_ffn_layers_chk * joint_ffn) % dp_quantum != 0:
            step_req = dp_quantum // math.gcd(n_ffn_layers_chk, dp_quantum)
            raise ValueError(
                f"joint_core_ffn_size={joint_ffn} fails exact-budget DP divisibility: "
                f"{n_ffn_layers_chk} * {joint_ffn} not divisible by dp_quantum={dp_quantum} "
                f"(must be a multiple of {step_req})"
            )

    w_teacher = teacher.embed_tokens.weight.detach()
    calib_h, calib_ids, _ = _extract_backbone_hiddens_and_targets(
        teacher, calib_b, dev, path_label=args.path_label
    )
    val_h_std_list, _, val_t_std_list = _extract_backbone_hiddens_and_targets(
        teacher, val_std_b, dev, path_label=args.path_label
    )
    val_h_div16_list, _, val_t_div16_list = _extract_backbone_hiddens_and_targets(
        teacher, val_div16_b, dev, path_label=args.path_label
    )
    val_h_std = torch.cat(val_h_std_list, dim=0)
    val_tgt_std = torch.cat(val_t_std_list, dim=0)
    val_h_div16 = torch.cat(val_h_div16_list, dim=0)
    val_tgt_div16 = torch.cat(val_t_div16_list, dim=0)

    # Arm 0: Frozen Teacher Baseline (std + div16)
    arm0_std = es73.evaluate_multidomain_kl_ppl_v73(
        {"val": [es73.EvalBatchV73(h_teacher=val_h_std, h_student=val_h_std, target_ids=val_tgt_std)]},
        teacher_head=w_teacher,
        student_head=w_teacher,
        shift_labels=False,
        ignore_index=-100,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=128,
        path_label=args.path_label,
        device=dev,
    )["aggregate"]
    arm0_div16 = es73.evaluate_multidomain_kl_ppl_v73(
        {"val": [es73.EvalBatchV73(h_teacher=val_h_div16, h_student=val_h_div16, target_ids=val_tgt_div16)]},
        teacher_head=w_teacher,
        student_head=w_teacher,
        shift_labels=False,
        ignore_index=-100,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=128,
        path_label=args.path_label,
        device=dev,
    )["aggregate"]
    teacher_ppl_std = float(arm0_std["teacher_ppl"])
    teacher_ppl_div16 = float(arm0_div16["teacher_ppl"])

    # 3. Streamed two-metric Fisher/covariance collection & trace-calibrated lambda_in
    t_m0 = time.perf_counter()
    metrics = vc73.collect_vocab_metrics_streamed_v73(
        w_teacher,
        calib_h,
        input_id_batches=calib_ids,
        default_h_in_eye=True,
        vocab_chunk_size=v_chunk,
        device=dev,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    metrics_s = float(time.perf_counter() - t_m0)

    tr_h_out = float(torch.trace(metrics.h_out).item())
    tr_h_in = float(torch.trace(metrics.h_in).item()) if metrics.h_in is not None else float(d_m)
    lambda_in_used = (
        float(0.25 * tr_h_out / max(1.0e-12, tr_h_in))
        if args.lambda_in is None
        else float(args.lambda_in)
    )

    euclid_metrics = vc73.VocabMetricsV73(
        h_out=torch.eye(d_m, device=dev, dtype=torch.float64),
        p_out=torch.full((v_sz,), 1.0 / float(v_sz), device=dev, dtype=torch.float64),
        n_tokens=metrics.n_tokens,
    )
    single_params = vc73.vocab_storage_params(d_m, v_head, v_sz - v_head, r_single)
    r_svd = min(d_m, max(1, single_params // (d_m + v_sz)))
    v_mid_2t, v_far_2t, delta_2t = vc73.compute_matched_two_tier_split(v_sz - v_head, d_m, r_single, r_mid, r_far)

    # Compile all 4 vocab modules (timed cleanly)
    t0 = time.perf_counter()
    c_4a = vc73.compile_tied_head_tail_vocab_v73(
        w_teacher, euclid_metrics, v_head=0, r_mid=r_svd, lambda_in=0.0, als_iters=1, target_dtype=w_teacher.dtype
    )
    t_4a_s = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    c_4b = vc73.compile_tied_head_tail_vocab_v73(
        w_teacher,
        euclid_metrics,
        v_head=v_head,
        r_mid=r_single,
        lambda_in=0.0,
        als_iters=1,
        target_dtype=w_teacher.dtype,
    )
    t_4b_s = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    c_1 = vc73.compile_tied_head_tail_vocab_v73(
        w_teacher, metrics, v_head=v_head, r_mid=r_single, lambda_in=lambda_in_used, target_dtype=w_teacher.dtype
    )
    t_1_s = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    c_2 = vc73.compile_tied_head_tail_vocab_v73(
        w_teacher,
        metrics,
        v_head=v_head,
        r_mid=r_mid,
        v_mid=v_mid_2t,
        r_far=r_far,
        lambda_in=lambda_in_used,
        target_dtype=w_teacher.dtype,
    )
    t_2_s = float(time.perf_counter() - t0)

    arms: dict[str, Any] = {
        "arm0_original_teacher": {
            "core_params": teacher_counts["core_params"],
            "vocab_params": teacher_counts["vocab_params"],
            "total_params": teacher_counts["total_params"],
            "std": {
                "n_tokens": int(val_h_std.shape[0]),
                "n_valid_ce_tokens": int(arm0_std["n_tokens"]),
                "nll": float(arm0_std["teacher_nll"]),
                "ppl": teacher_ppl_std,
                "kl_mean": 0.0,
                "top1_agreement_pct": 100.0,
            },
            "div16": {
                "n_tokens": int(val_h_div16.shape[0]),
                "n_valid_ce_tokens": int(arm0_div16["n_tokens"]),
                "nll": float(arm0_div16["teacher_nll"]),
                "ppl": teacher_ppl_div16,
                "kl_mean": 0.0,
                "top1_agreement_pct": 100.0,
            },
        },
        "arm4a_naive_global_euclidean_svd": _fit_and_eval_tied_arm(
            label=f"Arm4a_Control_NaiveGlobalEuclideanSVD_r{r_svd}",
            backbone=teacher,
            vocab_mod=c_4a.module,
            w_teacher=w_teacher,
            calib_b=calib_b,
            val_std_b=val_std_b,
            val_div16_b=val_div16_b,
            calib_h_teacher=calib_h,
            val_h_teacher_std=val_h_std,
            val_tgt_std=val_tgt_std,
            val_h_teacher_div16=val_h_div16,
            val_tgt_div16=val_tgt_div16,
            teacher_ppl_std=teacher_ppl_std,
            teacher_ppl_div16=teacher_ppl_div16,
            core_params=teacher_counts["core_params"],
            teacher_total_params=teacher_counts["total_params"],
            vocab_chunk_size=v_chunk,
            path_label=args.path_label,
            device=dev,
            compile_diag=c_4a.diagnostics,
            compile_wall_s=t_4a_s,
            run_microbench=False,
        ),
        "arm4b_unweighted_head_tail": _fit_and_eval_tied_arm(
            label=f"Arm4b_Control_UnweightedEuclideanHeadTail_H{v_head}_r{r_single}",
            backbone=teacher,
            vocab_mod=c_4b.module,
            w_teacher=w_teacher,
            calib_b=calib_b,
            val_std_b=val_std_b,
            val_div16_b=val_div16_b,
            calib_h_teacher=calib_h,
            val_h_teacher_std=val_h_std,
            val_tgt_std=val_tgt_std,
            val_h_teacher_div16=val_h_div16,
            val_tgt_div16=val_tgt_div16,
            teacher_ppl_std=teacher_ppl_std,
            teacher_ppl_div16=teacher_ppl_div16,
            core_params=teacher_counts["core_params"],
            teacher_total_params=teacher_counts["total_params"],
            vocab_chunk_size=v_chunk,
            path_label=args.path_label,
            device=dev,
            compile_diag=c_4b.diagnostics,
            compile_wall_s=t_4b_s,
            run_microbench=False,
        ),
        "arm1_two_metric_single_tier": _fit_and_eval_tied_arm(
            label=f"Arm1_VocabOnly_H{v_head}_r{r_single}_SingleTier",
            backbone=teacher,
            vocab_mod=c_1.module,
            w_teacher=w_teacher,
            calib_b=calib_b,
            val_std_b=val_std_b,
            val_div16_b=val_div16_b,
            calib_h_teacher=calib_h,
            val_h_teacher_std=val_h_std,
            val_tgt_std=val_tgt_std,
            val_h_teacher_div16=val_h_div16,
            val_tgt_div16=val_tgt_div16,
            teacher_ppl_std=teacher_ppl_std,
            teacher_ppl_div16=teacher_ppl_div16,
            core_params=teacher_counts["core_params"],
            teacher_total_params=teacher_counts["total_params"],
            vocab_chunk_size=v_chunk,
            path_label=args.path_label,
            device=dev,
            compile_diag=c_1.diagnostics,
            compile_wall_s=t_1_s,
            run_microbench=True,
        ),
        "arm2_two_metric_2tier_matched": _fit_and_eval_tied_arm(
            label=f"Arm2_VocabOnly_H{v_head}_r{r_mid}_r{r_far}_2Tier",
            backbone=teacher,
            vocab_mod=c_2.module,
            w_teacher=w_teacher,
            calib_b=calib_b,
            val_std_b=val_std_b,
            val_div16_b=val_div16_b,
            calib_h_teacher=calib_h,
            val_h_teacher_std=val_h_std,
            val_tgt_std=val_tgt_std,
            val_h_teacher_div16=val_h_div16,
            val_tgt_div16=val_tgt_div16,
            teacher_ppl_std=teacher_ppl_std,
            teacher_ppl_div16=teacher_ppl_div16,
            core_params=teacher_counts["core_params"],
            teacher_total_params=teacher_counts["total_params"],
            vocab_chunk_size=v_chunk,
            path_label=args.path_label,
            device=dev,
            compile_diag=c_2.diagnostics,
            compile_wall_s=t_2_s,
            run_microbench=True,
            extra={
                "v_mid": int(v_mid_2t),
                "v_far": int(v_far_2t),
                "param_delta_vs_1tier": int(delta_2t),
            },
        ),
    }

    s_cfg_j: Any = None
    arm3_winner_label: str | None = None
    deployed_budget: dict[str, Any] = {
        "target_cut_pct": float(args.target_cut_pct),
        "dp_plan_overridden_by_cli": bool(cli_overrode_dp),
        "v_head": int(v_head),
        "r_single": int(r_single),
        "r_mid": int(r_mid),
        "r_far": int(r_far),
        "include_joint_core": bool(args.include_joint_core),
        "joint_core_ffn_size": int(joint_ffn) if args.include_joint_core else None,
        "vocab_only_total_params": int(arms["arm2_two_metric_2tier_matched"]["total_params"]),
        "vocab_only_total_cut_pct": float(arms["arm2_two_metric_2tier_matched"]["total_cut_pct"]),
    }

    if args.include_joint_core:
        t_sk0 = time.perf_counter()
        sk_core = tr70.collect_s2_sketch(teacher, calib_b, device=dev, max_ffn_x_samples=max_ffn_x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        core_sk_s = float(time.perf_counter() - t_sk0)

        s_cfg_j = _build_joint_student_cfg(teacher.cfg, joint_ffn)
        t_cfg_j = tr70.TransportConfig(
            mode="s2_atg_full",
            use_downstream_metric=True,
            swiglu_compress_mode="obs_hybrid",
            enable_nonuniform_ffn_dp=True,
            ffn_dp_quantum=dp_quantum,
            seed=args.seed,
            compute_device=dev,
        )
        t_c0 = time.perf_counter()
        res_j = tr70.compile_atg_transport_v70(
            teacher, s_cfg_j, sketch=sk_core, transport_cfg=t_cfg_j, compute_device=dev
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        core_dp_s = float(time.perf_counter() - t_c0)

        core_c = int(pilot.count_core_and_total_parameters(res_j.student)["core_params"])
        dp_layer_widths = [int(w) for w in res_j.student.cfg.resolved_per_layer_ffn_sizes()]

        # Arm 3a: Joint DP core + 1-tier tied vocab (end-to-end tied!)
        arms["arm3a_joint_flagship_single_tier"] = _fit_and_eval_tied_arm(
            label=f"Arm3a_JointFlagship_SingleTier_r{r_single}",
            backbone=res_j.student,
            vocab_mod=c_1.module,
            w_teacher=w_teacher,
            calib_b=calib_b,
            val_std_b=val_std_b,
            val_div16_b=val_div16_b,
            calib_h_teacher=calib_h,
            val_h_teacher_std=val_h_std,
            val_tgt_std=val_tgt_std,
            val_h_teacher_div16=val_h_div16,
            val_tgt_div16=val_tgt_div16,
            teacher_ppl_std=teacher_ppl_std,
            teacher_ppl_div16=teacher_ppl_div16,
            core_params=core_c,
            teacher_total_params=teacher_counts["total_params"],
            vocab_chunk_size=v_chunk,
            path_label=args.path_label,
            device=dev,
            compile_diag=c_1.diagnostics,
            compile_wall_s=float(core_dp_s + t_1_s),
            run_microbench=False,
            extra={
                "core_s2_sketch_wall_s": core_sk_s,
                "core_dp_compile_wall_s": core_dp_s,
                "dp_per_layer_ffn_sizes": dp_layer_widths,
            },
        )
        # Arm 3b: Joint DP core + 2-tier tied vocab (end-to-end tied!)
        arms["arm3b_joint_flagship_2tier"] = _fit_and_eval_tied_arm(
            label=f"Arm3b_JointFlagship_2Tier_r{r_mid}_r{r_far}",
            backbone=res_j.student,
            vocab_mod=c_2.module,
            w_teacher=w_teacher,
            calib_b=calib_b,
            val_std_b=val_std_b,
            val_div16_b=val_div16_b,
            calib_h_teacher=calib_h,
            val_h_teacher_std=val_h_std,
            val_tgt_std=val_tgt_std,
            val_h_teacher_div16=val_h_div16,
            val_tgt_div16=val_tgt_div16,
            teacher_ppl_std=teacher_ppl_std,
            teacher_ppl_div16=teacher_ppl_div16,
            core_params=core_c,
            teacher_total_params=teacher_counts["total_params"],
            vocab_chunk_size=v_chunk,
            path_label=args.path_label,
            device=dev,
            compile_diag=c_2.diagnostics,
            compile_wall_s=float(core_dp_s + t_2_s),
            run_microbench=False,
            extra={
                "core_s2_sketch_wall_s": core_sk_s,
                "core_dp_compile_wall_s": core_dp_s,
                "dp_per_layer_ffn_sizes": dp_layer_widths,
                "v_mid": int(v_mid_2t),
                "v_far": int(v_far_2t),
            },
        )
        kl_3a = float(arms["arm3a_joint_flagship_single_tier"]["std_post_gain"]["kl_T_to_S"])
        kl_3b = float(arms["arm3b_joint_flagship_2tier"]["std_post_gain"]["kl_T_to_S"])
        arm3_winner_label = (
            arms["arm3b_joint_flagship_2tier"]["label"]
            if kl_3b <= kl_3a
            else arms["arm3a_joint_flagship_single_tier"]["label"]
        )
        dep_budget_params = int(math.floor(teacher_counts["total_params"] * (1.0 - float(args.target_cut_pct) / 100.0)))
        arm3a_tot = int(arms["arm3a_joint_flagship_single_tier"]["total_params"])
        arm3b_tot = int(arms["arm3b_joint_flagship_2tier"]["total_params"])
        deployed_budget["deployed_budget_params"] = dep_budget_params
        deployed_budget["joint_arm3a_total_params"] = arm3a_tot
        deployed_budget["joint_total_params"] = arm3b_tot
        deployed_budget["joint_total_cut_pct"] = float(arms["arm3b_joint_flagship_2tier"]["total_cut_pct"])
        deployed_budget["joint_meets_target_cut_pct"] = bool(
            arm3a_tot <= dep_budget_params and arm3b_tot <= dep_budget_params
        )
        if not deployed_budget["joint_meets_target_cut_pct"]:
            raise RuntimeError(
                f"Deployed joint flagship params (3a={arm3a_tot:,}, 3b={arm3b_tot:,}) exceed "
                f"target -{args.target_cut_pct:.2f}% budget ({dep_budget_params:,}); "
                f"actual cut={deployed_budget['joint_total_cut_pct']:.4f}%"
            )

    # Fingerprint BOTH compiled core config AND 2-tier vocab module when joint core ran (N1)
    student_cfg_for_prov: Any = (
        {
            "vocab_2tier": common.module_structural_summary(c_2.module),
            "joint_core_cfg": asdict(s_cfg_j),
        }
        if s_cfg_j is not None
        else c_2.module
    )

    report: dict[str, Any] = {
        "schema_version": "chord_v73_reproduce_vocab_20pct_v2",
        "mode": "smoke" if args.smoke else "full",
        "path_label": args.path_label,
        "dataset_summary": val_meta,
        "teacher_param_counts": teacher_counts,
        "tr_h_out": tr_h_out,
        "tr_h_in": tr_h_in,
        "lambda_in_used": lambda_in_used,
        "lambda_in_policy": "auto_0p25_tr_h_out_over_tr_h_in" if args.lambda_in is None else "explicit_cli",
        "metrics_collection_wall_s": metrics_s,
        "reference_catalog_dp_cert": joint_dp_summary,
        "deployed_architecture_budget": deployed_budget,
        "arm3_winner_label": arm3_winner_label,
        "arms": arms,
        "total_wall_s": float(time.perf_counter() - t_start),
        "provenance": es73.build_provenance_metadata(
            device=dev,
            datasets=ds_prov,
            teacher_config=teacher.cfg,
            student_config=student_cfg_for_prov,
            seeds={"main": int(args.seed)},
            student_path_label=args.path_label,
            repo_root=common.REPO_ROOT,
            extra_dependency_files=(
                Path(__file__).resolve(),
                Path(common.__file__).resolve(),
                common.V70_DIR / "chord_v70_macroblock.py",
            ),
            notes={
                "runner": "reproduce_v73_vocab_20pct.py",
                "target_cut_pct": float(args.target_cut_pct),
                "include_joint_core": bool(args.include_joint_core),
                "dp_plan_overridden_by_cli": bool(cli_overrode_dp),
            },
        ),
    }
    es73.assert_strict_rfc8259_json(report)
    if args.output is not None:
        report["artifact_sha256"] = es73.save_json_atomic(args.output, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproduce Chord v7.3 -20% Two-Metric 2-Tier Vocab Shootout.")
    p.add_argument("--smoke", action="store_true", help="Fast CPU tied-backbone 1-macro verification mode")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B", help="HF model ID for full GPU runs")
    p.add_argument("--device", default="cpu", help="Torch device ('cpu', 'cuda', or 'cuda:<idx>')")
    p.add_argument(
        "--calib-corpus",
        default="wikitext2",
        choices=("wikitext2", "wikitext103"),
        help="Calibration corpus for full runs (default: 'wikitext2')",
    )
    p.add_argument(
        "--target-cut-pct",
        type=float,
        default=20.0,
        help="Target total parameter cut %% for Joint Bellman DP (binds deployed dims unless overridden)",
    )
    p.add_argument("--v-head", type=int, default=None, help="Override exact head vocab size (default: from Joint DP)")
    p.add_argument("--r-single", type=int, default=None, help="Override 1-tier tail rank (default: from Joint DP)")
    p.add_argument("--r-mid", type=int, default=None, help="Override 2-tier mid rank (default: derived from r-single)")
    p.add_argument("--r-far", type=int, default=None, help="Override 2-tier far rank (default: derived from r-single)")
    p.add_argument(
        "--lambda-in",
        type=float,
        default=None,
        help="Input-side Fisher weight for tied ALS (default: auto 0.25 * tr(H_out)/tr(H_in))",
    )
    p.add_argument(
        "--include-joint-core",
        action="store_true",
        help="Also compile joint DP core + 1-tier (Arm 3a) and 2-tier (Arm 3b) tied flagship arms",
    )
    p.add_argument(
        "--joint-core-ffn-size",
        type=int,
        default=None,
        help="Override average FFN width for joint flagship core (default: from Joint DP)",
    )
    p.add_argument("--calib-batches", type=int, default=32, help="Calibration batches in full mode (32x128=4096 tok)")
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
        "--seq-len",
        type=int,
        default=128,
        help="Sequence length in full mode (default: 128 matching published L4 artifacts)",
    )
    p.add_argument("--batch-size", type=int, default=1, help="Batch size in full mode")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic non-negative RNG seed")
    p.add_argument(
        "--path-label",
        default="fast",
        choices=common.PATH_LABEL_CHOICES,
        help="Backbone attention execution & provenance path ('fast' or 'certified')",
    )
    p.add_argument("--cache-dir", default=None, help="Optional HF cache directory")
    p.add_argument("--output", type=Path, default=None, help="Optional output path for strict RFC-8259 JSON")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    rep = run_reproduction(args)
    arms = rep["arms"]
    msg = (
        f"[PASS] reproduce_v73_vocab_20pct ({rep['mode']}): "
        f"dp_cut={rep['reference_catalog_dp_cert']['cut_pct']:.3f}%% "
        f"(valid={rep['reference_catalog_dp_cert']['certificate_valid']}), "
        f"svd_kl={arms['arm4a_naive_global_euclidean_svd']['std_post_gain']['kl_T_to_S']:.4f}, "
        f"1tier_kl={arms['arm1_two_metric_single_tier']['std_post_gain']['kl_T_to_S']:.4f}, "
        f"2tier_kl={arms['arm2_two_metric_2tier_matched']['std_post_gain']['kl_T_to_S']:.4f}"
    ).replace("%%", "%")
    if "arm3b_joint_flagship_2tier" in arms:
        msg += f", joint3b_kl={arms['arm3b_joint_flagship_2tier']['std_post_gain']['kl_T_to_S']:.4f}"
    msg += f", wall={rep['total_wall_s']:.2f}s"
    print(msg)


if __name__ == "__main__":
    main()
