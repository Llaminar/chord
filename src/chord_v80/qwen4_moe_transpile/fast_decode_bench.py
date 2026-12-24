# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Benchmark harness, full-scale synthetic allocator, self-test & CLI for Qwen4 fast Triton decode."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

import chord_v80.qwen4_moe_transpile.fast_decode_ops as _fast_ops_mod
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.provenance import build_run_provenance_v80
from chord_v80.qwen4_moe_transpile.composed_student import Qwen4OptionCModelV80
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.fast_decode_audit import (
    audit_qwen4_fast_decode_triton_aot_v80,
    verify_qwen4_fast_decode_fakecuda_v80,
    verify_qwen4_fast_decode_kernels_cuda_v80,
    verify_qwen4_fast_decode_parity_v80,
)
from chord_v80.qwen4_moe_transpile.fast_decode_engine import (
    FastQwen4DecodeEngineV80,
    analyze_qwen4_decode_roofline_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import Logical256AliasedMoEV80
from chord_v80.qwen4_moe_transpile.qsa_and_layers import W8EmbeddingV80, W8LinearV80
from chord_v80.qwen4_moe_transpile.safetensors_streaming import stream_transpile_hf_safetensors_v80
from chord_v80.qwen4_moe_transpile.selective_o6_healing import run_selective_o6_healing_v80
from chord_v80.qwen4_moe_transpile.self_test import _make_deterministic_tokens_v80
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
)
from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80, TieredLosslessPLETableV80

__all__ = [
    "benchmark_qwen4_fast_decode_v80",
    "build_full_scale_option_c_synthetic_v80",
    "build_qwen4_fast_decode_parser_v80",
    "main_qwen4_fast_decode_v80",
    "run_qwen4_fast_decode_self_test_v80",
]


@torch.no_grad()
def build_full_scale_option_c_synthetic_v80(
    device: torch.device,
    *,
    cfg: Qwen4OptionCConfigV80 | None = None,
    n_ple_rows: int = 65_536,
) -> Qwen4OptionCModelV80:
    """Allocate Option C shapes on ``device`` with calibrated ``1/sqrt(d)`` W8 scales for synthetic benchmarking."""
    use_cfg = cfg if cfg is not None else Qwen4OptionCConfigV80()
    n_heads = int(use_cfg.num_ple_heads)
    shard = max(1, int(n_ple_rows) // max(1, n_heads))
    tot_ple = shard * n_heads
    ple_backing = torch.randn((tot_ple, use_cfg.ple_head_dim), device="cpu", dtype=torch.bfloat16) * 0.02
    hot_cnt = min(4096, tot_ple)
    ple_tbl = TieredLosslessPLETableV80(ple_backing, torch.arange(hot_cnt, dtype=torch.int64), hot_device=device)
    offs = torch.arange(n_heads, device=device, dtype=torch.int64) * shard
    vocs = torch.full((n_heads,), shard, device=device, dtype=torch.int64)
    ple_bufs = PLEAddressingBuffersV80(
        layer_multipliers=torch.tensor([3, 5, 7], device=device, dtype=torch.int64),
        ngram_heads_offsets=offs,
        ngram_heads_vocab_sizes=vocs,
        shard_rows=shard,
        total_rows=tot_ple,
        eos_token_id=int(use_cfg.eos_token_id) if isinstance(use_cfg.eos_token_id, int) else 0,
        from_checkpoint=False,
    )
    student = Qwen4OptionCModelV80(
        use_cfg,
        is_teacher=False,
        ple_table=ple_tbl,
        ple_buffers=ple_bufs,
        quantize_embed_w8=True,
        device=device,
        dtype=torch.bfloat16,
    )
    for mod in student.modules():
        if isinstance(mod, W8EmbeddingV80):
            mod.weight_w8.random_(-127, 128)
            mod.weight_scales.fill_(0.0003)
        elif isinstance(mod, W8LinearV80):
            mod.weight_w8.random_(-127, 128)
            mod.weight_scales.fill_(1.0 / (127.0 * math.sqrt(float(max(1, mod.in_features)))))
        elif isinstance(mod, Logical256AliasedMoEV80):
            mod.gate_up_w8.random_(-127, 128)
            mod.gate_up_scales.fill_(1.0 / (127.0 * math.sqrt(float(mod.d_model))))
            mod.down_w8.random_(-127, 128)
            mod.down_scales.fill_(1.0 / (127.0 * math.sqrt(float(mod.f_dim))))
    return student


def _mean_kl_f32_v80(ref_logits: Tensor, cand_logits: Tensor) -> float:
    """Compute exact FP32 mean next-token KL(softmax(ref) || softmax(cand)) in nats."""
    lp_ref = torch.log_softmax(ref_logits.to(torch.float32), dim=-1)
    lp_cand = torch.log_softmax(cand_logits.to(torch.float32), dim=-1)
    return max(0.0, float((lp_ref.exp() * (lp_ref - lp_cand)).sum(dim=-1).mean().item()))


def _parity_entry_ok_v80(v: dict[str, Any], *, synth: bool) -> bool:
    """Fail-closed parity gate anchored to the apples-to-apples Triton-OFF PyTorch baseline."""
    off_kl = float(v["triton_off_vs_eager_kl"])
    kl_tol = min(0.50, max(0.10, 2.0 * off_kl + 0.05))
    if off_kl > 0.50 or float(v["triton_on_vs_off_kl"]) > kl_tol or float(v["fused_kl_vs_eager"]) > kl_tol:
        return False
    if v["cudagraph_captured"] and (
        float(v["cudagraph_kl_vs_eager"]) > kl_tol or float(v["cudagraph_vs_fused_max_diff"]) != 0.0
    ):
        return False
    if not synth:
        if (
            float(v["triton_off_vs_eager_exact_token_match"]) < 0.85
            or float(v["triton_on_vs_off_exact_token_match"]) < 0.85
            or float(v["fused_exact_token_match"]) < 0.85
        ):
            return False
        if v["cudagraph_captured"] and float(v["cudagraph_exact_token_match"]) < 0.85:
            return False
    return True


@torch.no_grad()
def benchmark_qwen4_fast_decode_v80(
    student: Qwen4OptionCModelV80,
    *,
    batch_sizes: tuple[int, ...] = (1, 4),
    prompt_len: int = 16,
    decode_tokens: int = 32,
    max_ctx: int = 256,
    eager_tokens: int = 8,
) -> dict[str, Any]:
    """Benchmark Eager vs Fused-W8 Eager vs Fused-W8+CUDAGraph on the exact same Qwen4OptionCModelV80."""
    dev = student.embed_device
    is_cuda = dev.type == "cuda"
    out_by_b: dict[str, Any] = {}
    for bsz in batch_sizes:
        p_ids = _make_deterministic_tokens_v80(
            student.cfg.vocab_size, bsz=bsz, seq_len=prompt_len, seed=202670 + bsz
        ).to(dev)
        pre = student(p_ids, use_dyadic_box=True, logits_to_keep=1)
        init_cache = pre["cache"]
        first_tok = pre["logits"][:, -1:, :].argmax(dim=-1)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        cache_e = init_cache
        cur_e = first_tok.clone()
        eager_logits: list[Tensor] = []
        eager_toks: list[Tensor] = []
        t0 = time.perf_counter()
        for _ in range(eager_tokens):
            o_e = student(cur_e, cache=cache_e, use_dyadic_box=True, logits_to_keep=1)
            cache_e = o_e["cache"]
            eager_logits.append(o_e["logits"].detach().clone())
            nxt = o_e["logits"][:, -1, :].argmax(dim=-1)
            eager_toks.append(nxt.detach().clone())
            cur_e = nxt.unsqueeze(1)
        if is_cuda:
            torch.cuda.synchronize(dev)
        eager_s = time.perf_counter() - t0
        eager_peak_mb = int(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if is_cuda else 0.0
        eager_tok_s = float(bsz * eager_tokens) / max(eager_s, 1.0e-6)
        eager_ms_per_step = eager_s * 1000.0 / float(max(1, eager_tokens))

        engine = FastQwen4DecodeEngineV80(student, batch_size=bsz, max_ctx=max_ctx, enable_cuda_graph=is_cuda)
        engine.load_from_eager_cache(init_cache)
        cur_p = first_tok.clone()
        max_diff = 0.0
        fused_rel_l2 = 0.0
        fused_kl_sum = 0.0
        eager_max_abs = 0.0
        tok_match = 0
        fused_ref_logits: list[Tensor] = []
        for si in range(eager_tokens):
            lg_f, nxt_f = engine.decode_step(cur_p, use_graph=False)
            fused_ref_logits.append(lg_f.detach().clone())
            e32, f32 = eager_logits[si].to(torch.float32), lg_f.to(torch.float32)
            eager_max_abs = max(eager_max_abs, float(e32.abs().amax().item()))
            diff = float((e32 - f32).abs().amax().item())
            rl2 = float((e32 - f32).square().sum().sqrt().item() / max(float(e32.square().sum().sqrt().item()), 1.0e-8))
            max_diff = max(max_diff, diff)
            fused_rel_l2 = max(fused_rel_l2, rl2)
            fused_kl_sum += _mean_kl_f32_v80(e32, f32)
            tok_match += int((eager_toks[si] == nxt_f).sum().item())
            cur_p = eager_toks[si].unsqueeze(1)
        fused_kl_mean = fused_kl_sum / float(max(1, eager_tokens))

        # Apples-to-apples Triton-OFF (PyTorch W8 fallback) baseline isolating genuine Triton drift vs BF16 MoE flips.
        orig_get_triton = _fast_ops_mod.get_triton_qwen4_fast_decode_mod_if_eligible_v80
        _fast_ops_mod.get_triton_qwen4_fast_decode_mod_if_eligible_v80 = lambda *_a: None
        try:
            engine.load_from_eager_cache(init_cache)
            cur_off = first_tok.clone()
            off_eag_rl2, off_eag_kl_sum, off_eag_match = 0.0, 0.0, 0
            on_off_rl2, on_off_md, on_off_kl_sum, on_off_match = 0.0, 0.0, 0.0, 0
            for si in range(eager_tokens):
                lg_o, nxt_o = engine.decode_step(cur_off, use_graph=False)
                e32, o32, f32 = (
                    eager_logits[si].to(torch.float32),
                    lg_o.to(torch.float32),
                    fused_ref_logits[si].to(torch.float32),
                )
                off_eag_rl2 = max(
                    off_eag_rl2,
                    float(
                        (e32 - o32).square().sum().sqrt().item() / max(float(e32.square().sum().sqrt().item()), 1e-8)
                    ),
                )
                off_eag_kl_sum += _mean_kl_f32_v80(e32, o32)
                off_eag_match += int((eager_toks[si] == nxt_o).sum().item())
                on_off_md = max(on_off_md, float((o32 - f32).abs().amax().item()))
                on_off_rl2 = max(
                    on_off_rl2,
                    float(
                        (o32 - f32).square().sum().sqrt().item() / max(float(o32.square().sum().sqrt().item()), 1e-8)
                    ),
                )
                on_off_kl_sum += _mean_kl_f32_v80(o32, f32)
                on_off_match += int((nxt_o == fused_ref_logits[si][:, -1, :].argmax(dim=-1)).sum().item())
                cur_off = eager_toks[si].unsqueeze(1)
        finally:
            _fast_ops_mod.get_triton_qwen4_fast_decode_mod_if_eligible_v80 = orig_get_triton
        off_eag_kl_mean = off_eag_kl_sum / float(max(1, eager_tokens))
        on_off_kl_mean = on_off_kl_sum / float(max(1, eager_tokens))

        engine.load_from_eager_cache(init_cache)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        cur_f = first_tok.clone()
        t1 = time.perf_counter()
        for _ in range(decode_tokens):
            _, nxt_f = engine.decode_step(cur_f, use_graph=False)
            cur_f = nxt_f.unsqueeze(1)
        if is_cuda:
            torch.cuda.synchronize(dev)
        fused_s = time.perf_counter() - t1
        fused_peak_mb = int(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if is_cuda else 0.0
        fused_tok_s = float(bsz * decode_tokens) / max(fused_s, 1.0e-6)
        fused_ms_per_step = fused_s * 1000.0 / float(max(1, decode_tokens))

        graph_ok = engine.capture_cuda_graph(warmup_steps=3) if is_cuda else False
        graph_tok_s, graph_ms_per_step, graph_peak_mb = 0.0, 0.0, 0.0
        graph_match, graph_max_diff, graph_rel_l2, graph_vs_fused_max_diff, graph_kl_sum = 0, 0.0, 0.0, 0.0, 0.0
        if graph_ok:
            engine.load_from_eager_cache(init_cache)
            cur_gp = first_tok.clone()
            for si in range(eager_tokens):
                lg_g, nxt_g = engine.decode_step(cur_gp, use_graph=True)
                e32, g32 = eager_logits[si].to(torch.float32), lg_g.to(torch.float32)
                diff_g = float((e32 - g32).abs().amax().item())
                rl2_g = float(
                    (e32 - g32).square().sum().sqrt().item() / max(float(e32.square().sum().sqrt().item()), 1.0e-8)
                )
                gf_d = float((fused_ref_logits[si].to(torch.float32) - g32).abs().amax().item())
                graph_max_diff = max(graph_max_diff, diff_g)
                graph_rel_l2 = max(graph_rel_l2, rl2_g)
                graph_vs_fused_max_diff = max(graph_vs_fused_max_diff, gf_d)
                graph_kl_sum += _mean_kl_f32_v80(e32, g32)
                graph_match += int((eager_toks[si] == nxt_g).sum().item())
                cur_gp = eager_toks[si].unsqueeze(1)
            engine.load_from_eager_cache(init_cache)
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
            cur_g = first_tok.clone()
            t2 = time.perf_counter()
            for _ in range(decode_tokens):
                _, nxt_g = engine.decode_step(cur_g, use_graph=True)
                cur_g = nxt_g.unsqueeze(1)
            torch.cuda.synchronize(dev)
            graph_s = time.perf_counter() - t2
            graph_peak_mb = int(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            graph_tok_s = float(bsz * decode_tokens) / max(graph_s, 1.0e-6)
            graph_ms_per_step = graph_s * 1000.0 / float(max(1, decode_tokens))

        out_by_b[f"B={bsz}"] = {
            "batch_size": bsz,
            "eager_logit_max_abs": round(eager_max_abs, 4),
            "eager_ms_per_step": round(eager_ms_per_step, 2),
            "eager_tok_s": round(eager_tok_s, 2),
            "eager_peak_vram_mb": round(eager_peak_mb, 1),
            "fused_ms_per_step": round(fused_ms_per_step, 2),
            "fused_tok_s": round(fused_tok_s, 2),
            "fused_speedup_vs_eager": round(fused_tok_s / max(eager_tok_s, 1.0e-6), 2),
            "fused_peak_vram_mb": round(fused_peak_mb, 1),
            "fused_max_logit_diff": round(max_diff, 5),
            "fused_rel_l2": round(fused_rel_l2, 5),
            "fused_kl_vs_eager": round(fused_kl_mean, 6),
            "fused_exact_token_match": float(tok_match) / float(max(1, bsz * eager_tokens)),
            "triton_off_vs_eager_rel_l2": round(off_eag_rl2, 5),
            "triton_off_vs_eager_kl": round(off_eag_kl_mean, 6),
            "triton_off_vs_eager_exact_token_match": float(off_eag_match) / float(max(1, bsz * eager_tokens)),
            "triton_on_vs_off_max_logit_diff": round(on_off_md, 5),
            "triton_on_vs_off_rel_l2": round(on_off_rl2, 5),
            "triton_on_vs_off_kl": round(on_off_kl_mean, 6),
            "triton_on_vs_off_exact_token_match": float(on_off_match) / float(max(1, bsz * eager_tokens)),
            "cudagraph_captured": graph_ok,
            "cudagraph_ms_per_step": round(graph_ms_per_step, 2),
            "cudagraph_tok_s": round(graph_tok_s, 2),
            "cudagraph_speedup_vs_eager": round(graph_tok_s / max(eager_tok_s, 1.0e-6), 2) if graph_ok else 0.0,
            "cudagraph_peak_vram_mb": round(graph_peak_mb, 1),
            "cudagraph_max_logit_diff": round(graph_max_diff, 5),
            "cudagraph_rel_l2": round(graph_rel_l2, 5),
            "cudagraph_kl_vs_eager": round(graph_kl_sum / float(max(1, eager_tokens)), 6) if graph_ok else 0.0,
            "cudagraph_vs_fused_max_diff": round(graph_vs_fused_max_diff, 6),
            "cudagraph_exact_token_match": float(graph_match) / float(max(1, bsz * eager_tokens)) if graph_ok else 0.0,
        }
    return out_by_b


def run_qwen4_fast_decode_self_test_v80(
    output_json: str | Path | None = None,
    *,
    require_triton_aot: bool = False,
) -> dict[str, Any]:
    """Run FP32+BF16 exact parity (raw & O6-adapted, B=1 & B=4), FakeCUDA purity, Triton AOT & roofline audit."""
    cfg = build_mini_qwen4_config_v80()
    calib_ids = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=202661)
    p1 = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=1, seq_len=7, seed=202662)
    p4 = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=4, seq_len=9, seed=202663)

    t32 = build_mini_qwen4_teacher_v80(cfg, seed=202660, device="cpu", dtype=torch.float32)
    st32 = cast(
        Qwen4OptionCModelV80,
        build_option_c_student_streaming_v80(t32, calib_ids, quantize_w8=True, enforce_admission=False)["student"],
    )
    fp32_raw_b4 = verify_qwen4_fast_decode_parity_v80(st32, p4, decode_steps=10, max_ctx=48, teacher_forced=False)
    heal32 = run_selective_o6_healing_v80(
        st32, t32, calib_ids, calib_ids, steps=2, lr=2.0e-3, rollback_safe=True, enforce_admission=False
    )
    fp32_adapted_b1 = verify_qwen4_fast_decode_parity_v80(st32, p1, decode_steps=10, max_ctx=48, teacher_forced=False)
    fp32_adapted_b4 = verify_qwen4_fast_decode_parity_v80(st32, p4, decode_steps=10, max_ctx=48, teacher_forced=False)

    t16 = build_mini_qwen4_teacher_v80(cfg, seed=202660, device="cpu", dtype=torch.bfloat16)
    st16 = cast(
        Qwen4OptionCModelV80,
        build_option_c_student_streaming_v80(t16, calib_ids, quantize_w8=True, enforce_admission=True)["student"],
    )
    bf16_raw_b1 = verify_qwen4_fast_decode_parity_v80(st16, p1, decode_steps=10, max_ctx=48, teacher_forced=True)
    heal16 = run_selective_o6_healing_v80(st16, t16, calib_ids, calib_ids, steps=2, lr=2.0e-3, rollback_safe=True)
    bf16_adapted_b1 = verify_qwen4_fast_decode_parity_v80(st16, p1, decode_steps=10, max_ctx=48, teacher_forced=True)
    bf16_adapted_b4_tf = verify_qwen4_fast_decode_parity_v80(st16, p4, decode_steps=10, max_ctx=48, teacher_forced=True)

    aot = audit_qwen4_fast_decode_triton_aot_v80((89, 80))
    aot_ok = bool(aot["passed"]) if (require_triton_aot or aot["available"]) else True
    fakecuda = verify_qwen4_fast_decode_fakecuda_v80()
    roofline_35b = analyze_qwen4_decode_roofline_v80(Qwen4OptionCConfigV80())

    passed = bool(
        fp32_raw_b4["passed"]
        and fp32_adapted_b1["passed"]
        and fp32_adapted_b4["passed"]
        and bf16_raw_b1["passed"]
        and bf16_adapted_b1["passed"]
        and bf16_adapted_b4_tf["passed"]
        and heal32["ok"]
        and heal16["ok"]
        and aot_ok
        and fakecuda["passed"]
    )
    report: dict[str, Any] = {
        "passed": passed,
        "synthetic_verification_only": True,
        "roofline_35b_option_c": roofline_35b,
        "triton_aot_audit": aot,
        "fakecuda_decode_purity": fakecuda,
        "parity_fp32_raw_b4": fp32_raw_b4,
        "parity_fp32_adapted_b1": fp32_adapted_b1,
        "parity_fp32_adapted_b4": fp32_adapted_b4,
        "parity_bf16_raw_b1": bf16_raw_b1,
        "parity_bf16_adapted_b1": bf16_adapted_b1,
        "parity_bf16_adapted_b4_tf": bf16_adapted_b4_tf,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def build_qwen4_fast_decode_parser_v80() -> argparse.ArgumentParser:
    """Build strict CLI argument parser (``allow_abbrev=False``) for Qwen4 fast decode benchmark."""
    parser = argparse.ArgumentParser(
        prog="qwen4_fast_decode_v80",
        description="Chord v8.0 Qwen4 Option C Fast Triton-W8 + CUDAGraph Decode Engine & Benchmark",
        allow_abbrev=False,
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true", help="Run Triton AOT sm_89/sm_80 + parity + FakeCUDA audit")
    grp.add_argument("--bench-live", action="store_true", help="Benchmark Eager vs Fused-W8 vs CUDAGraph")
    parser.add_argument(
        "--student-pt", type=str, default=None, help="Saved Qwen4 Option C .pt checkpoint (instant load)"
    )
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Real HF Qwen4 checkpoint dir (optional)")
    parser.add_argument("--full-scale-synthetic", action="store_true", help="Exact 40-layer 11.99B Option C shapes")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-sizes", type=str, default="1,4")
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--eager-tokens", type=int, default=8)
    parser.add_argument("--max-ctx", type=int, default=256)
    parser.add_argument("--output-json", type=str, default=None)
    return parser


def main_qwen4_fast_decode_v80(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on pass and 1 on failure."""
    parser = build_qwen4_fast_decode_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        rep = run_qwen4_fast_decode_self_test_v80(output_json=args.output_json)
        print(dumps_strict_rfc8259(rep, indent=2))
        return 0 if rep["passed"] else 1

    dev = torch.device(args.device)
    bszs = tuple(int(x.strip()) for x in args.batch_sizes.split(",") if x.strip())
    synth = True
    model_id = "synthetic://qwen4-option-c-11.99b"
    if args.student_pt:
        from chord_v80.qwen4_moe_transpile.student_checkpoint import load_qwen4_student_checkpoint_v80

        student, _ = load_qwen4_student_checkpoint_v80(
            Path(args.student_pt),
            device=dev,
            checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        )
        synth = False
        model_id = str(args.checkpoint_dir or args.student_pt)
    elif args.checkpoint_dir:
        ckpt = Path(args.checkpoint_dir)
        cfg = Qwen4OptionCConfigV80.from_hf_config_json(ckpt / "config.json")
        c_ids = _make_deterministic_tokens_v80(
            cfg.vocab_size, bsz=2, seq_len=min(32, cfg.max_resident_context), seed=202660
        )
        built = stream_transpile_hf_safetensors_v80(ckpt, c_ids, device=dev, dtype=torch.bfloat16)
        student = cast(Qwen4OptionCModelV80, built["student"])
        synth = False
        model_id = str(ckpt)
    elif args.full_scale_synthetic:
        student = build_full_scale_option_c_synthetic_v80(dev)
    else:
        cfg = build_mini_qwen4_config_v80()
        teacher = build_mini_qwen4_teacher_v80(cfg, seed=202660, device=dev, dtype=torch.bfloat16)
        c_ids = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=202661)
        student = cast(
            Qwen4OptionCModelV80, build_option_c_student_streaming_v80(teacher, c_ids, quantize_w8=True)["student"]
        )
        model_id = "synthetic://mini-qwen4-option-c"

    kernel_unit = verify_qwen4_fast_decode_kernels_cuda_v80(dev)
    bench = benchmark_qwen4_fast_decode_v80(
        student,
        batch_sizes=bszs,
        prompt_len=min(16, max(2, student.cfg.max_resident_context // 4)),
        decode_tokens=int(args.decode_tokens),
        max_ctx=int(args.max_ctx),
        eager_tokens=int(args.eager_tokens),
    )
    prov = build_run_provenance_v80(
        source_paths=["src/chord_v80/qwen4_moe_transpile"],
        model_id=model_id,
        argv=sys.argv[1:] if argv is None else list(argv),
        entrypoint="chord_v80.qwen4_moe_transpile.fast_decode_bench",
        extra={"synthetic_verification_only": synth, "device": str(dev)},
        probe_packages=(dev.type == "cuda"),
    )
    parity_ok = all(_parity_entry_ok_v80(v, synth=synth) for v in bench.values())
    report: dict[str, Any] = {
        "ok": bool(kernel_unit["passed"] and parity_ok),
        "parity_ok": parity_ok,
        "synthetic_verification_only": synth,
        "model_id": model_id,
        "roofline": analyze_qwen4_decode_roofline_v80(student.cfg),
        "triton_kernel_unit_parity": kernel_unit,
        "benchmarks": bench,
        "run_provenance": prov,
    }
    if args.output_json:
        atomic_write_text(Path(args.output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    print(dumps_strict_rfc8259(report, indent=2))
    return 0 if report["ok"] else 1
