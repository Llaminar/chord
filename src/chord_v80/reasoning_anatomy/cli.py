# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI entrypoints, comprehensive self-test (all-path 4-dtype FakeCUDA audit), and synthetic smoke test."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.reasoning_anatomy.causal_patching import (
    build_pointer_shared_swap_models_v80,
    run_single_layer_causal_sweep_gpu_v80,
    run_single_layer_causal_sweep_v80,
    run_surgical_causal_patches_gpu_v80,
    run_surgical_causal_patches_v80,
)
from chord_v80.reasoning_anatomy.census_recensus import recensus_report_file_v80
from chord_v80.reasoning_anatomy.fcd_locator import (
    extract_gsm8k_answer_v80,
    generate_counterfactual_batch_gpu_v80,
    locate_fcd_pivots_batched_v80,
    score_dual_prefix_v80,
)
from chord_v80.reasoning_anatomy.live_loader import run_observatory_live_hf_v80
from chord_v80.reasoning_anatomy.pipeline import run_observatory_pipeline_v80
from chord_v80.reasoning_anatomy.stage1_eval import batched_score_prefixes_gpu_v80
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80, chunked_greedy_argmax_v80
from chord_v80.reasoning_anatomy.subspace_geometry import (
    accumulate_masked_gram_gpu_v80,
    analyze_gdn_and_attn_at_pivots_gpu_v80,
    collect_layer_geometry_gpu_v80,
    compute_gram_rank_metrics_f64,
    compute_grassmann_angles_f64,
    decompose_logit_flip_attribution_v80,
)
from chord_v80.reasoning_anatomy.synthetic_model import (
    TinyObservatoryTokenizerV80,
    build_synthetic_teacher_student_pair_v80,
)
from chord_v80.reasoning_anatomy.types import ReasoningObservatoryConfigV80, extract_hybrid_layers_v80

_FORBIDDEN_OPS = frozenset(
    {
        "aten._local_scalar_dense.default",
        "aten.lift_fresh.default",
        "aten.lift_fresh_copy.default",
        "aten.nonzero.default",
        "aten.linalg_eigh.default",
        "aten._linalg_svd.default",
        "aten.linalg_qr.default",
        "aten._linalg_solve_ex.default",
    }
)


class _FakeCUDAPurityAuditor(TorchDispatchMode):
    def __init__(self, *, vocab_size: int) -> None:
        self.traps: list[str] = []
        self.op_count = 0
        self.vocab_size = int(vocab_size)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kw = {} if kwargs is None else kwargs
        self.op_count += 1
        op_name = str(func)
        if op_name in _FORBIDDEN_OPS:
            self.traps.append(op_name)
        out = func(*args, **kw)
        if (
            isinstance(out, torch.Tensor)
            and out.ndim == 2
            and int(out.shape[-1]) == self.vocab_size
            and 1 < int(out.shape[0]) < self.vocab_size
            and op_name not in ("aten.embedding.default", "aten.index_select.default")
        ):
            self.traps.append(f"FULL_VOCAB_ALLOC:{op_name}:{tuple(out.shape)}")
        return out


def _audit_fakecuda_4dtype_v80() -> dict[str, Any]:
    """Verify ZERO CPU/linalg/sync/nonzero/full-vocab traps across ALL GPU paths (incl. Stage 2!) & 4 dtypes."""
    per_dtype: dict[str, dict[str, Any]] = {}
    total_traps = 0
    v_sz = 41
    for dt_name, dt in (
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
        ("float32", torch.float32),
        ("float64", torch.float64),
    ):
        t_cpu, _ = build_synthetic_teacher_student_pair_v80(
            vocab_size=v_sz, hidden_size=8, ffn_size=16, n_macro_blocks=1, dtype=torch.float32, seed=17
        )
        _, s_cpu = build_synthetic_teacher_student_pair_v80(
            vocab_size=v_sz, hidden_size=8, ffn_size=16, n_macro_blocks=1, dtype=torch.float32, seed=19
        )
        with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
            with fake_mode:
                dev = torch.device("cuda")
                t_mod = t_cpu.to(device=dev, dtype=dt)
                s_mod = s_cpu.to(device=dev, dtype=dt)
                t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
                s_dec = StatefulHybridDecoderV80(s_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
                cache = t_dec.allocate_cache(2, device=dev, dtype=dt)
                inp = torch.arange(8, device=dev, dtype=torch.int64).view(2, 4) % v_sz
                tok = torch.arange(2, device=dev, dtype=torch.int64)
                act = torch.ones((2,), device=dev, dtype=torch.bool)
                m2 = torch.ones((2, 4), device=dev, dtype=torch.bool)
                g_a = torch.eye(4, device=dev, dtype=torch.float64) + 0.1
                g_b = torch.eye(4, device=dev, dtype=torch.float64) * 2.0
                g_acc = torch.zeros((8, 8), device=dev, dtype=torch.float64)
                with _FakeCUDAPurityAuditor(vocab_size=v_sz) as auditor:
                    h_pre = t_dec.prefill(inp, cache)
                    h_st = t_dec.step_hidden(tok, cache, active_mask=act)
                    _ = chunked_greedy_argmax_v80(t_dec.lm_head, h_st, vocab_size=v_sz, vocab_chunk_size=v_sz)
                    _ = chunked_greedy_argmax_v80(
                        t_dec.lm_head, h_st, vocab_size=v_sz, vocab_chunk_size=v_sz, compute_dtype=dt
                    )
                    _ = t_dec.generate_batched_gpu(
                        inp, None, max_new_tokens=3, eos_token_id=(0, 1), dtype=dt, early_stop_check_every=0
                    )
                    _ = generate_counterfactual_batch_gpu_v80(
                        t_dec, inp, m2, max_new_tokens=2, eos_token_id=(0, 1), dtype=dt
                    )
                    sc = batched_score_prefixes_gpu_v80(t_dec, s_dec, [(inp, m2)], vocab_chunk_size=16)[0]
                    _ = accumulate_masked_gram_gpu_v80(h_pre, m2, g_acc)
                    _ = compute_gram_rank_metrics_f64(g_a)
                    _ = compute_grassmann_angles_f64(g_a, g_b, k=4)
                    ga = analyze_gdn_and_attn_at_pivots_gpu_v80(
                        t_dec, s_dec, inp[:1, :3], inp[:1, 3], operand_mask=m2[:1, :3], device=dev, dtype=dt
                    )
                    _ = collect_layer_geometry_gpu_v80(
                        t_dec,
                        {"P_fcd": [(inp[:1], m2[:1])], "P_wt2": [(inp[1:], m2[1:])]},
                        grassmann_ks=(4,),
                        device=dev,
                        dtype=dt,
                        teacher_student_pair=(t_mod, s_mod),
                        pivot_hidden_drifts=ga["ffn_hidden_drifts"],
                    )
                    t1_0, t2_0 = sc["teacher_top1_id"][:, 0], sc["teacher_runnerup_id"][:, 0]
                    _ = decompose_logit_flip_attribution_v80(t_dec.lm_head, s_dec.lm_head, h_st, h_st, t1_0, t2_0)
                    _ = run_surgical_causal_patches_gpu_v80(
                        t_mod, s_mod, inp[:1, :3], inp[:1, 3], t1_0[:1], t2_0[:1],
                        max_seq_len=32, vocab_chunk_size=16, device=dev, dtype=dt,
                    )
                    _ = run_single_layer_causal_sweep_gpu_v80(
                        t_mod, s_mod, inp[:1, :3], inp[:1, 3], t1_0[:1], t2_0[:1],
                        max_seq_len=32, vocab_chunk_size=16, device=dev, dtype=dt,
                    )
                per_dtype[dt_name] = {"ops": auditor.op_count, "traps": list(auditor.traps)}
                total_traps += len(auditor.traps)
    return {"total_traps": total_traps, "per_dtype": per_dtype}


@torch.no_grad()
def run_observatory_self_test_v80(*, device: str = "cpu", seed: int = 20260801) -> dict[str, Any]:
    """Run comprehensive mathematical, parity, biased-head, parser, and 4-dtype FakeCUDA self-test."""
    dev = torch.device(device)
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=96, hidden_size=24, n_macro_blocks=2, dtype=torch.float64, device=dev, seed=seed
    )
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=64, vocab_chunk_size=24, use_cuda_graph=False)
    s_dec = StatefulHybridDecoderV80(s_mod, max_seq_len=64, vocab_chunk_size=24, use_cuda_graph=False)

    seq = torch.tensor([[0, 0, 5, 11, 17, 23], [3, 7, 13, 19, 29, 31]], device=dev, dtype=torch.int64)
    mask = torch.tensor([[False, False, True, True, True, True], [True, True, True, True, True, True]], device=dev)
    c_pref = t_dec.allocate_cache(2, device=dev, dtype=torch.float64)
    h_pref = t_dec.prefill(seq, c_pref, attention_mask=mask)
    c_step = t_dec.allocate_cache(2, device=dev, dtype=torch.float64)
    h_seq = torch.stack([t_dec.step_hidden(seq[:, t], c_step, active_mask=mask[:, t]) for t in range(6)], dim=1)
    prefill_vs_step_err = float((h_pref[mask] - h_seq[mask]).abs().max().item())

    snap = c_step.snapshot()
    h_a = t_dec.step_hidden(torch.tensor([9, 10], device=dev), c_step)
    c_step.restore(snap)
    h_b = t_dec.step_hidden(torch.tensor([9, 10], device=dev), c_step)
    snap_err = float((h_a - h_b).abs().max().item())

    sc = score_dual_prefix_v80(t_dec, s_dec, seq[:, 2:], vocab_chunk_size=19)
    c_tr = t_dec.allocate_cache(2, device=dev, dtype=torch.float64)
    c_sr = s_dec.allocate_cache(2, device=dev, dtype=torch.float64)
    ht_ref, hs_ref = t_dec.prefill(seq[:, 2:-1], c_tr), s_dec.prefill(seq[:, 2:-1], c_sr)
    lp_ref, lq_ref = torch.log_softmax(t_mod.lm_head(ht_ref), dim=-1), torch.log_softmax(s_mod.lm_head(hs_ref), dim=-1)
    kl_err = float((sc["kl_forward"] - (torch.exp(lp_ref) * (lp_ref - lq_ref)).sum(dim=-1)).abs().max().item())

    s_biased = nn.Linear(24, 96, bias=True, device=dev, dtype=torch.float64)
    s_biased.weight.data.copy_(s_mod.lm_head.weight.data)
    s_biased.bias.data.copy_(torch.linspace(-2.5, 2.5, 96, device=dev, dtype=torch.float64))
    t1_end, t2_end = sc["teacher_top1_id"][:, -1], sc["teacher_runnerup_id"][:, -1]
    attr = decompose_logit_flip_attribution_v80(
        t_dec.lm_head, s_biased, ht_ref[:, -1, :], hs_ref[:, -1, :], t1_end, t2_end
    )
    zs_direct = s_biased(hs_ref[:, -1, :])
    gamma_s_direct = zs_direct.gather(1, sc["teacher_top1_id"][:, -1:].long()).squeeze(1) - zs_direct.gather(
        1, sc["teacher_runnerup_id"][:, -1:].long()
    ).squeeze(1)
    biased_margin_err = float((attr["gamma_student"] - gamma_s_direct).abs().max().item())

    swaps = build_pointer_shared_swap_models_v80(t_mod, s_mod)
    t_lays, s_lays = extract_hybrid_layers_v80(t_mod), extract_hybrid_layers_v80(s_mod)
    gdn_shared = all(
        next(tl.mixer.parameters()).data_ptr() == next(sl.mixer.parameters()).data_ptr()
        for tl, sl in zip(t_lays, s_lays, strict=True)
        if tl.kind == "gdn"
    )
    e0, e1 = torch.zeros((4, 4), dtype=torch.float64), torch.zeros((4, 4), dtype=torch.float64)
    e0[0, 0], e1[1, 1] = 1.0, 1.0
    p0, p1 = compute_gram_rank_metrics_f64(e0), compute_gram_rank_metrics_f64(e1)
    r0, r1 = int(p0["positive_rank"].item()), int(p1["positive_rank"].item())
    ang_o = compute_grassmann_angles_f64(p0["evecs"], p1["evecs"], k=4, rank_a=r0, rank_b=r1)
    orth_ov = float(ang_o["mean_cos_sq_overlap"].item())
    parser_ok = (
        extract_gsm8k_answer_v80("#### 12/", gold_answer="12")["strict_pred"] is None
        and extract_gsm8k_answer_v80(r"\boxed{\frac{3}{4}}", gold_answer="3/4")["correct_strict"]
        and extract_gsm8k_answer_v80("#### .5", gold_answer="1/2")["correct_strict"]
        and extract_gsm8k_answer_v80("#### 42 <|im_end|>", gold_answer="42")["correct_strict"]
        and extract_gsm8k_answer_v80("<think>ok</think><think>#### 42", gold_answer="42")["strict_pred"] is None
        and extract_gsm8k_answer_v80("<think>still working", gold_answer="42")["strict_outcome"] == "truncated"
        and extract_gsm8k_answer_v80("loop", gold_answer="9", token_ids=[1, 2, 3, 4] * 6)["failure_mode"]
        == "repetition_loop"
    )
    piv_pref, piv_in = seq[0:1, 2:5], seq[0:1, 5]
    t1, t2 = sc["teacher_top1_id"][0:1, -1], sc["teacher_runnerup_id"][0:1, -1]
    surg = run_surgical_causal_patches_v80(
        t_mod, s_mod, piv_pref, piv_in, t1, t2, max_seq_len=64, vocab_chunk_size=24, device=dev, dtype=torch.float64
    )
    sweep = run_single_layer_causal_sweep_v80(
        t_mod, s_mod, piv_pref, piv_in, t1, t2, max_seq_len=64, vocab_chunk_size=24, device=dev, dtype=torch.float64
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=96)
    fcd_prob = {
        "problem_id": "st0",
        "prompt_ids": [5, 11, 17],
        "teacher_gen_ids": [23, 29, 31, 37],
        "student_gen_ids": [23, 29, 41, 43],
        "gold_answer": "42",
    }
    fcd_out = locate_fcd_pivots_batched_v80(
        t_dec, s_dec, [fcd_prob], decode_tokens_fn=tok.decode, max_new_tokens=6,
        eos_token_id=tok.eos_token_id, device=dev, dtype=torch.float64, batch_size=4,
    )
    fake_audit = _audit_fakecuda_4dtype_v80()

    passed = (
        prefill_vs_step_err < 1e-12
        and snap_err == 0.0
        and kl_err < 1e-13
        and float(attr["max_identity_residual"].item()) < 1e-12
        and biased_margin_err < 1e-12
        and orth_ov < 1e-12
        and parser_ok
        and gdn_shared
        and len(swaps) == 6
        and len(surg["patches"]) == 10
        and sweep["n_layers"] == 8
        and len(fcd_out) == 1
        and fake_audit["total_traps"] == 0
    )
    return {
        "passed": bool(passed),
        "synthetic_verification_only": True,
        "prefill_vs_step_max_err": prefill_vs_step_err,
        "snapshot_restore_max_err": snap_err,
        "dual_prefix_kl_max_err": kl_err,
        "v_flip_identity_residual": float(attr["max_identity_residual"].item()),
        "biased_margin_max_err": biased_margin_err,
        "orth_rank1_grassmann_overlap": orth_ov,
        "parser_b08_ok": parser_ok,
        "gdn_pointers_shared": gdn_shared,
        "macro_swap_arms": len(swaps),
        "surgical_patch_count": len(surg["patches"]),
        "single_layer_sweep_layers": sweep["n_layers"],
        "fakecuda_4dtype_audit": fake_audit,
    }


def run_observatory_smoke_v80(
    *,
    device: str = "cpu",
    seed: int = 20260801,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run full 2-budget Stages 1–3 smoke test on miniature 3:1 GDN+Full-Attn hybrid Teacher/Student pair."""
    dev = torch.device(device)
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=96, hidden_size=24, n_macro_blocks=2, dtype=dt, device=dev, seed=seed
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=96)
    problems = [
        {"problem_id": f"smoke_{i}", "prompt_ids": tok.encode(f"Question {i}: 6 + {i} = ?"), "gold_answer": str(6 + i)}
        for i in range(4)
    ]
    wt2_windows = [tok.encode(f"WikiText window {i} prose tokens for calibration") for i in range(2)]
    cfg = ReasoningObservatoryConfigV80(
        max_new_tokens_short=8, max_new_tokens_long=12, batch_size=2, max_seq_len=64,
        vocab_chunk_size=24, grassmann_ks=(4, 8), use_cuda_graph=(dev.type == "cuda"), seed=seed,
    )
    return run_observatory_pipeline_v80(
        t_mod, s_mod, problems, wt2_windows, tok, cfg, device=dev, dtype=dt,
        output_json=output_json, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
    )


def build_arg_parser_v80() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chord v8.0 Empirical Reasoning-Trace & Causal Observatory")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run mathematical, parity & 4-dtype FakeCUDA self-test")
    mode.add_argument("--smoke", action="store_true", help="Run full 2-budget Stages 1–3 synthetic hybrid smoke test")
    mode.add_argument("--live-hf", action="store_true", help="Run live CUDA Qwen/Qwen3.5-4B observatory (fail-closed)")
    mode.add_argument(
        "--recensus-json",
        default=None,
        help="Offline post-hoc re-census of a saved observatory JSON/partial JSON without regenerating traces",
    )
    p.add_argument("--device", default="cpu", help="Target torch device (cpu for synthetic; cuda required for live-hf)")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B", help="HuggingFace teacher model ID")
    p.add_argument("--student-checkpoint", default=None, help="Path to compiled Iter-5 student checkpoint")
    p.add_argument("--n-problems", type=int, default=100, help="Held-out GSM8K problem count")
    p.add_argument("--budgets", type=int, nargs="+", default=[768, 1536], help="Token budgets")
    p.add_argument("--batch-size", type=int, default=16, help="Decode batch size")
    p.add_argument("--max-seq-len", type=int, default=2048, help="Static KV cache length")
    p.add_argument("--vocab-chunk-size", type=int, default=16384, help="Vocab tile size (< V)")
    p.add_argument("--early-stop-check-every", type=int, default=0, help="EOS check cadence during decode (0=off)")
    p.add_argument(
        "--decode-logit-dtype",
        choices=("bfloat16", "float16", "float32", "float64"),
        default="float32",
        help="Greedy decode lm_head dtype (dual-prefix KLD/LSE & causal patching always remain FP64)",
    )
    p.add_argument("--output-json", default=None, help="Path to write strict RFC-8259 JSON report")
    p.add_argument("--seed", type=int, default=20260801, help="Deterministic seed")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser_v80().parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        res = run_observatory_self_test_v80(device=args.device, seed=args.seed)
        if args.output_json:
            Path(args.output_json).write_text(dumps_strict_rfc8259(res, indent=2) + "\n", encoding="utf-8")
        print(dumps_strict_rfc8259(res, indent=2))
        return 0 if res["passed"] else 1
    if args.smoke:
        res = run_observatory_smoke_v80(device=args.device, seed=args.seed, output_json=args.output_json)
        print(dumps_strict_rfc8259({"schema_version": res["schema_version"], "ok": True}, indent=2))
        return 0
    if args.recensus_json:
        try:
            res = recensus_report_file_v80(args.recensus_json, output_json=args.output_json)
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(dumps_strict_rfc8259({"ok": True, "posthoc_recensus": res["posthoc_recensus"]}, indent=2))
        return 0
    try:
        res = run_observatory_live_hf_v80(
            model_id=args.model_id, student_checkpoint=args.student_checkpoint, device=args.device,
            n_problems=args.n_problems, budgets=args.budgets, batch_size=args.batch_size,
            max_seq_len=args.max_seq_len, vocab_chunk_size=args.vocab_chunk_size,
            early_stop_check_every=args.early_stop_check_every, decode_logit_dtype=args.decode_logit_dtype,
            output_json=args.output_json, seed=args.seed,
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(dumps_strict_rfc8259({"schema_version": res["schema_version"], "ok": True}, indent=2))
    return 0
