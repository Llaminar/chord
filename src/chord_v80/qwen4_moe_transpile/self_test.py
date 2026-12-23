# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Expanded 4-dtype FakeCUDA audit & end-to-end self-test for Qwen4-35B-A3B -> 12B Option C."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4DecoderLayerV80,
    Qwen4OptionCModelV80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import (
    check_qwen4_admission_v80,
    validate_head_budget_manifest_v80,
    verify_lean_m60_ledger_parity_v80,
)
from chord_v80.qwen4_moe_transpile.gdn_and_hc import (
    RollbackHistoryBufferV80,
    certify_gdn_gauge_and_contraction_v80,
    verify_gdn_two_to_one_fiber_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import (
    Logical256AliasedMoEV80,
    merge_logical_experts_coactivation_v80,
)
from chord_v80.qwen4_moe_transpile.qsa_dyadic_box import calibrate_qsa_head_budget_schedule_v80
from chord_v80.qwen4_moe_transpile.selective_o6_healing import (
    AdaptedLogicalMoEV80,
    flatten_decode_cache_v80,
    restore_decode_cache_v80,
    run_selective_o6_healing_v80,
)
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
)
from chord_v80.qwen4_moe_transpile.tiered_ple import (
    PLEAddressingBuffersV80,
    TieredLosslessPLETableV80,
    certify_ple_j1_prefetch_v80,
    quantize_ple_rows_int8_v80,
    verify_ple_prime_sieve_v80,
)

__all__ = [
    "_iter_tensors_v80",
    "check_ozaki_fp64_env_v80",
    "run_qwen4_fakecuda_4dtype_audit_v80",
    "run_qwen4_moe_transpile_self_test_v80",
]

_FORBIDDEN_OPS_V80 = tuple(
    (
        "_local_scalar_dense aten.equal nonzero lift_fresh linalg_solve linalg_inv "
        "linalg_eigh linalg_svd linalg_qr linalg_cholesky linalg_lu linalg_pinv"
    ).split()
)


def check_ozaki_fp64_env_v80() -> dict[str, Any]:
    """Verify mandatory Ozaki FP64 emulation env vars required on Blackwell / CUDA."""
    emul = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION")
    strat = os.environ.get("CUBLAS_EMULATION_STRATEGY")
    return {
        "cublas_emulate_double_precision": emul,
        "cublas_emulation_strategy": strat,
        "ozaki_configured": (emul == "1" and strat == "performant"),
    }


def _iter_tensors_v80(obj: Any) -> list[Tensor]:
    if isinstance(obj, Tensor):
        return [obj]
    if isinstance(obj, (list, tuple, dict)):
        items = obj.values() if isinstance(obj, dict) else obj
        return [t for item in items for t in _iter_tensors_v80(item)]
    return []


class _FakeCudaTrapV80(TorchDispatchMode):
    """Dispatch trap catching host syncs, cuSOLVER .linalg calls, and non-CUDA tensor escapes."""

    def __init__(self) -> None:
        super().__init__()
        self.op_count: int = 0
        self.violations: list[str] = []

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kw = kwargs or {}
        name = str(func)
        self.op_count += 1
        for bad in _FORBIDDEN_OPS_V80:
            if bad in name:
                self.violations.append(f"forbidden_op:{name}")
        res = func(*args, **kw)
        for t in _iter_tensors_v80(res):
            if t.device.type != "cuda":
                self.violations.append(f"non_cuda_tensor:{name}:{t.device}")
        return res


def _run_positive_trap_controls_v80() -> dict[str, bool]:
    with FakeTensorMode(allow_non_fake_inputs=False):
        with _FakeCudaTrapV80() as trap_nz:
            x = torch.ones((4,), device="cuda:0", dtype=torch.float32)
            try:
                _ = x.nonzero()
            except Exception:
                pass
        with _FakeCudaTrapV80() as trap_cpu:
            y = torch.ones((4,), device="cuda:0", dtype=torch.float32)
            _ = y.to(device="cpu")
        with _FakeCudaTrapV80() as trap_item:
            z = torch.ones((2,), device="cuda:0", dtype=torch.float32)
            try:
                _ = z.sum().item()
            except Exception:
                pass
    return {
        "caught_nonzero": len(trap_nz.violations) > 0,
        "caught_cpu_escape": len(trap_cpu.violations) > 0,
        "caught_host_sync": len(trap_item.violations) > 0,
    }


@torch.no_grad()
def run_qwen4_fakecuda_4dtype_audit_v80() -> dict[str, Any]:
    """Run expanded 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA zero-sync, calibration, merge & host-tier audit."""
    pos_controls = _run_positive_trap_controls_v80()
    cfg = build_mini_qwen4_config_v80()
    dtypes: list[tuple[str, torch.dtype]] = [
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
        ("fp64", torch.float64),
    ]
    ops_by_dtype: dict[str, int] = {}
    violations_by_dtype: dict[str, list[str]] = {}
    host_tier_ok = True

    for label, dt in dtypes:
        with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda:0"):
            dev = torch.device("cuda:0")
            n_rows = 128
            # Verify real CPU-backed host-tier PLE stays strictly on CPU across .to("cuda:0") AND runs 0-trap FakeCUDA!
            cpu_backing = torch.zeros((n_rows, cfg.ple_head_dim), device="cpu", dtype=dt)
            hot_ids = torch.arange(cfg.hot_ple_rows, device=dev, dtype=torch.int64)
            ple_tbl = TieredLosslessPLETableV80(cpu_backing, hot_ids, hot_device=dev)
            ple_tbl.to(device=dev)
            if ple_tbl.backing_table.device.type != "cpu" or ple_tbl.hot_rows.device.type != "cuda":
                host_tier_ok = False
            ple_bufs = PLEAddressingBuffersV80(
                layer_multipliers=torch.arange(1, cfg.ngram_size + 1, device=dev, dtype=torch.int64),
                ngram_heads_offsets=torch.arange(0, cfg.num_ple_heads * 16, 16, device=dev, dtype=torch.int64),
                ngram_heads_vocab_sizes=torch.full((cfg.num_ple_heads,), 17, device=dev, dtype=torch.int64),
                shard_rows=32,
                total_rows=n_rows,
                eos_token_id=cfg.vocab_size - 1,
                from_checkpoint=True,
            )
            hb_sched = torch.full((cfg.num_qsa_total_layers, cfg.num_attention_heads), 4, device=dev, dtype=torch.int32)
            student = Qwen4OptionCModelV80(
                cfg,
                is_teacher=False,
                ple_table=ple_tbl,
                ple_buffers=ple_bufs,
                head_budget_schedule=hb_sched,
                max_head_budget=4,
                budget_policy="lean_m61_sensitivity_optimal",
                quantize_embed_w8=True,
                dtype=dt,
            )
            l0 = cast(Qwen4DecoderLayerV80, student.layers[0])
            l0.moe_block = AdaptedLogicalMoEV80(
                cast(Logical256AliasedMoEV80, l0.moe_block), rank=4, num_adapted_slots=4
            )
            toks = torch.arange(1, 17, device=dev, dtype=torch.int64).view(2, 8)
            next_tok = torch.arange(17, 19, device=dev, dtype=torch.int64).view(2, 1)
            # Host-side static-shape Layer-0 async PLE prefetch (Lean #60): staged on GPU before zero-sync dispatch!
            pref_cold = ple_tbl.prefetch_cold_rows_cpu(
                torch.zeros((2, 8, cfg.num_ple_heads), device="cpu", dtype=torch.int64), target_device=dev
            )
            dec_cold = ple_tbl.prefetch_cold_rows_cpu(
                torch.zeros((2, 1, cfg.num_ple_heads), device="cpu", dtype=torch.int64), target_device=dev
            )
            j_mat = torch.ones((2, 4), device=dev, dtype=dt)
            c_mat = torch.ones((2, 4), device=dev, dtype=dt)
            gu = torch.zeros((8, 16, 16), device=dev, dtype=dt)
            dn = torch.zeros((8, 16, 8), device=dev, dtype=dt)
            cx = torch.zeros((8, 16), device=dev, dtype=dt)
            tids = torch.arange(16, device=dev, dtype=torch.int64).remainder(8).view(8, 2)
            tw = torch.full((8, 2), 0.5, device=dev, dtype=dt)

            with _FakeCudaTrapV80() as trap:
                pref = student(toks, use_dyadic_box=True, prefetched_ple_cold_rows=pref_cold)
                dec = student(next_tok, cache=pref["cache"], use_dyadic_box=True, prefetched_ple_cold_rows=dec_cold)
                _ = student.draft_mtp(dec["hidden"], next_tok, use_dyadic_box=True)
                _ = calibrate_qsa_head_budget_schedule_v80(
                    j_mat, c_mat, total_budget=16, decay_exponent_p=1.5, min_head_budget=1, max_head_budget=6
                )
                _ = merge_logical_experts_coactivation_v80(
                    gu, dn, cx, tids, tw, num_physical=4, ridge_lambda=1.0e-2, quantize_w8=True
                )
            ops_by_dtype[label] = trap.op_count
            violations_by_dtype[label] = list(trap.violations)

    total_ops = sum(ops_by_dtype.values())
    total_violations = sum(len(v) for v in violations_by_dtype.values())
    passed = bool(all(pos_controls.values()) and host_tier_ok and total_violations == 0 and total_ops > 0)
    return {
        "passed": passed,
        "host_tier_cpu_resident": host_tier_ok,
        "positive_controls": pos_controls,
        "ops_by_dtype": ops_by_dtype,
        "total_ops": total_ops,
        "violations_by_dtype": violations_by_dtype,
        "total_violations": total_violations,
    }


def _make_deterministic_tokens_v80(vocab_size: int, bsz: int, seq_len: int, seed: int) -> Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randint(1, max(2, vocab_size - 2), (bsz, seq_len), generator=gen, dtype=torch.int64)


def run_qwen4_moe_transpile_self_test_v80(*, output_json: str | Path | None = None) -> dict[str, Any]:
    """Run comprehensive self-test covering Lean #60, Rule 6 #61, cached decode, causality, O6 & FakeCUDA."""
    ledger_check = verify_lean_m60_ledger_parity_v80()
    admissions = {
        m: check_qwen4_admission_v80(m)
        for m in ("infer", "construct", "heal_o6", "heal_o6_rollback", "host_ple", "a100_infer", "a100_heal")
    }
    gdn_fiber = verify_gdn_two_to_one_fiber_v80(16, 32)
    gen = torch.Generator(device="cpu").manual_seed(202660)
    u_raw = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    v_raw = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    h_u = u_raw[:, 0:1] / torch.sqrt(u_raw[:, 0:1].square().sum().clamp_min(1.0e-12))
    h_v = v_raw[:, 0:1] / torch.sqrt(v_raw[:, 0:1].square().sum().clamp_min(1.0e-12))
    u_orth = torch.eye(4, dtype=torch.float64) - 2.0 * (h_u @ h_u.transpose(0, 1))
    v_orth = torch.eye(4, dtype=torch.float64) - 2.0 * (h_v @ h_v.transpose(0, 1))
    k_vec = torch.randn((4,), generator=gen, dtype=torch.float64)
    k_vec = k_vec / torch.sqrt(k_vec.square().sum().clamp_min(1.0e-12))
    gdn_gauge = certify_gdn_gauge_and_contraction_v80(
        torch.randn((4, 4), generator=gen, dtype=torch.float64),
        u_orth,
        v_orth,
        torch.randn((4,), generator=gen, dtype=torch.float64),
        k_vec,
        torch.randn((4,), generator=gen, dtype=torch.float64),
        alpha=0.85,
        beta=0.35,
        unroll_alphas=[0.9, 0.85, 0.8],
        unroll_defects=[0.01, 0.01, 0.01],
        e0=0.05,
    )
    gdn_gauge_ok = bool(
        gdn_gauge["state_gauge_err"] < 1.0e-12
        and gdn_gauge["readout_gauge_err"] < 1.0e-12
        and gdn_gauge["contractive_hypothesis_holds"]
        and gdn_gauge["householder_op_norm"] <= 1.0 + 1.0e-12
    )

    ple_sieve = verify_ple_prime_sieve_v80()
    ple_prefetch = certify_ple_j1_prefetch_v80(
        num_cold_rows=16, fixed_overhead_us=12.0, queue_width=8, wave_latency_us=15.0, layer0_exec_us=180.0
    )
    ple_int8 = quantize_ple_rows_int8_v80(torch.randn((8, 16), generator=gen, dtype=torch.bfloat16))
    ple_int8_bound_ok = bool((ple_int8["max_abs_err"] <= ple_int8["linf_bound"] + 1.0e-4).all().item())

    uniform_rejected = False
    try:
        validate_head_budget_manifest_v80(
            {"budget_policy": "uniform_uncalibrated_fallback", "head_budget_schedule": [[4, 4, 4, 4], [4, 4, 4, 4]]},
            num_qsa_layers=2,
            num_heads=4,
            require_calibrated=True,
        )
    except ValueError:
        uniform_rejected = True

    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202660, device="cpu", dtype=torch.bfloat16)
    calib_ids = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=101)
    eval_ids = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=202)
    built = build_option_c_student_streaming_v80(
        teacher, calib_ids, quantize_w8=True, enforce_admission=True, ple_eval_ids=eval_ids
    )
    student: Qwen4OptionCModelV80 = built["student"]

    with torch.no_grad():
        out_box = student(eval_ids, use_dyadic_box=True)
        out_flat = student(eval_ids, use_dyadic_box=False)
        qsa_box_max_diff = float(
            (out_box["logits"].to(torch.float32) - out_flat["logits"].to(torch.float32)).abs().max().item()
        )
        tri = torch.tensor([[9, 15, 42]], dtype=torch.int64)
        full_tri = student(tri, use_dyadic_box=True)
        pre_tri = student(tri[:, :2], use_dyadic_box=True)
        dec_tri = student(tri[:, 2:], cache=pre_tri["cache"], use_dyadic_box=True)
        cached_decode_diff = float(
            (full_tri["logits"][:, -1].to(torch.float32) - dec_tri["logits"][:, -1].to(torch.float32))
            .abs()
            .max()
            .item()
        )
        pref6 = student(eval_ids[:, :6], use_dyadic_box=True)["logits"][:, 5]
        causal_ext_diff = float(
            (pref6.to(torch.float32) - out_box["logits"][:, 5].to(torch.float32)).abs().max().item()
        )
        mtp_out = student.draft_mtp(out_box["hidden"][:, :-1, :], eval_ids[:, 1:], use_dyadic_box=True)
        mtp_finite = bool(torch.isfinite(mtp_out["draft_logits"]).all().item())

    ring = RollbackHistoryBufferV80(max_versions=6)
    snap0 = flatten_decode_cache_v80(out_box["cache"], recurrent_only=True)
    ring.snapshot(0, snap0)
    with torch.no_grad():
        nxt_tok = eval_ids[:, -1:]
        step_a = student(
            nxt_tok,
            cache=restore_decode_cache_v80(
                ring.restore(0), live_cache=out_box["cache"], compress_ratio=cfg.indexer_compress_ratio
            ),
            use_dyadic_box=True,
        )
        step_b = student(
            nxt_tok,
            cache=restore_decode_cache_v80(
                ring.restore(0), live_cache=step_a["cache"], compress_ratio=cfg.indexer_compress_ratio
            ),
            use_dyadic_box=True,
        )
        rollback_exact = bool(torch.equal(step_a["logits"], step_b["logits"]))

    heal = run_selective_o6_healing_v80(
        student, teacher, calib_ids, eval_ids, steps=2, lr=2.0e-3, rollback_safe=True, max_kl_regression=0.0
    )
    heal_rb = run_selective_o6_healing_v80(
        student, teacher, calib_ids, eval_ids, steps=1, lr=2.0e-3, rollback_safe=True, force_rollback_probe=True
    )
    fakecuda = run_qwen4_fakecuda_4dtype_audit_v80()

    passed = bool(
        ledger_check["parity_exact"]
        and all(a["admitted"] for a in admissions.values())
        and gdn_fiber["exact_two_to_one"]
        and gdn_gauge_ok
        and ple_sieve["matches_lean_m60_offsets"]
        and ple_prefetch["fits"]
        and ple_int8_bound_ok
        and uniform_rejected
        and built["ok"]
        and qsa_box_max_diff == 0.0
        and cached_decode_diff == 0.0
        and causal_ext_diff == 0.0
        and mtp_finite
        and rollback_exact
        and heal["ok"]
        and heal_rb["rolled_back"]
        and fakecuda["passed"]
    )
    report: dict[str, Any] = {
        "passed": passed,
        "synthetic_verification_only": True,
        "ozaki_env": check_ozaki_fp64_env_v80(),
        "lean_m60_parity": {k: ledger_check[k] for k in ("parity_exact", "checked_keys", "offsets_exact")},
        "admissions_all_ok": all(a["admitted"] for a in admissions.values()),
        "gdn_fiber_ok": gdn_fiber["exact_two_to_one"],
        "gdn_gauge_ok": gdn_gauge_ok,
        "ple_sieve_ok": bool(ple_sieve["matches_lean_m60_offsets"] and ple_sieve["divisible_by_shards"]),
        "ple_prefetch_fits": ple_prefetch["fits"],
        "ple_int8_bound_ok": ple_int8_bound_ok,
        "rule6_uniform_rejected": uniform_rejected,
        "rule6_strictly_beats_uniform": built["head_budget_manifest"]["strictly_beats_uniform"],
        "qsa_dyadic_vs_flat_max_diff": qsa_box_max_diff,
        "cached_decode_max_diff": cached_decode_diff,
        "causal_extension_max_diff": causal_ext_diff,
        "mtp_draft_finite": mtp_finite,
        "rollback_decode_exact": rollback_exact,
        "post_build_kl": built["post_build_kl"],
        "heal_kl_before": heal["kl_before"],
        "heal_kl_after": heal["kl_after"],
        "heal_rollback_verified": heal_rb["rolled_back"],
        "fakecuda_passed": fakecuda["passed"],
        "fakecuda": fakecuda,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


_REAL_TEXT_CALIB_PROMPTS_V80: tuple[str, ...] = (
    "Modern GPUs achieve peak throughput when matrix multiplications stay compute bound, whereas autoregressive "
    "decoding streams full weights once per token and saturates HBM bandwidth. Coactivation-weighted expert merging "
    "and per-row INT8 quantization cut memory traffic per step while preserving routing fidelity across domains.",
    "In constrained convex optimization, Lagrange multipliers balance competing distortion terms against a global "
    "capacity budget. Assigning more sparse attention slots to high-sensitivity heavy-tailed heads strictly lowers "
    "aggregate error compared to uniform allocation under the exact same total memory and latency envelope.",
    "During the seventeenth century, Johannes Kepler derived three empirical laws of planetary motion from decades "
    "of astronomical tables compiled by Tycho Brahe. Isaac Newton unified those elliptical orbits with terrestrial "
    "mechanics through universal gravitation and calculus, establishing a predictive framework for physics.",
    'def merge_sorted_runs(left: list[int], right: list[int]) -> list[int]:\n    """Merge two sorted lists."""\n'
    "    out, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n"
    "        if left[i] <= right[j]: out.append(left[i]); i += 1\n"
    "        else: out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]\n",
    "Relational databases guarantee atomicity and durability through write-ahead logging: every page modification "
    "appends a sequential log record flushed to stable storage before dirty buffer frames reach disk, enabling "
    "crash recovery to redo committed transactions and undo partial uncommitted work cleanly.",
    "Transport Layer Security combines asymmetric elliptic-curve Diffie-Hellman key exchange with authenticated "
    "symmetric encryption such as AES-GCM or ChaCha20-Poly1305. Forward secrecy ensures ephemeral session keys "
    "protect past traffic even if long-term server signing keys are later compromised.",
    "Compiler register allocators model variable liveness as an interference graph whose vertices represent virtual "
    "registers and edges mark simultaneously live values. Graph coloring assigns physical registers while spilling "
    "minimum-cost nodes to stack slots whenever chromatic pressure exceeds architectural register limits.",
    "Earth atmosphere circulates heat from equatorial oceans toward polar latitudes via Hadley, Ferrel, and polar "
    "cells deflected by the Coriolis force. Jet streams form along steep horizontal temperature gradients near the "
    "tropopause, steering mid-latitude cyclones and shaping seasonal precipitation patterns.",
    "Distributed caching clusters partition keys across storage shards via consistent hashing on a logical ring, "
    "minimizing key movement when nodes join or depart while virtual replicas smooth load variance across machines.",
    "Linear programming maximizes a linear objective over a convex polytope defined by linear inequalities; the "
    "simplex algorithm traverses adjacent vertices while interior-point methods follow the central analytic path.",
    "Extreme ultraviolet lithography focuses 13.5-nanometer light through multilayer Bragg mirrors in vacuum to "
    "pattern sub-10-nanometer FinFET and gate-all-around transistors across silicon wafers with atomic precision.",
    'def trie_contains(words: list[str], query: str) -> bool:\n    """Insert words into a prefix tree and query."""\n'
    "    root: dict[str, Any] = {}\n    for w in words:\n        cur = root\n        for ch in w:\n"
    "            cur = cur.setdefault(ch, {})\n        cur['#'] = True\n    cur = root\n"
    "    for ch in query:\n        if ch not in cur: return False\n        cur = cur[ch]\n    return '#' in cur\n",
    "Adaptive immunity pairs somatic hypermutation in B-cell germinal centers with clonal selection so antibodies "
    "gain nanomolar binding affinity against novel pathogens while memory lymphocytes enable rapid recall.",
    "Acoustic waves in elastic solids separate into faster longitudinal compressional modes and slower transverse "
    "shear modes; seismologists invert arrival-time differences to map crust, mantle, and liquid outer core depths.",
    "Cryptographic hash functions such as SHA-256 combine modular additions, bitwise rotations, and logical mixes "
    "across 64 compression rounds to provide preimage resistance, second-preimage resistance, and collision safety.",
    'def heapsort_asc(xs: list[int]) -> list[int]:\n    """Sort a list of integers using a binary min-heap."""\n'
    "    import heapq\n    h = list(xs)\n    heapq.heapify(h)\n    return [heapq.heappop(h) for _ in range(len(h))]\n",
)

# 32 diverse heal passages interleaved (prose/math/science, Python docstring+code) so every micro-batch is 50/50.
_REAL_TEXT_HEAL_PROMPTS_V80: tuple[str, ...] = (
    "Operating system kernels isolate untrusted user processes inside virtual address spaces backed by hardware "
    "page tables and translation lookaside buffers. Copy-on-write fork delays physical page duplication until a "
    "process writes to a shared frame, keeping process creation fast and memory overhead minimal.",
    'def binary_search(nums: list[int], target: int) -> int:\n    """Return index of target or -1."""\n'
    "    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n"
    "        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n"
    "            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "In graph theory, Dijkstra shortest-path search maintains a min-priority queue of tentative distances over "
    "nonnegative edge weights. Extracting the minimum frontier vertex settles its exact distance permanently, "
    "running in O((V + E) log V) time with a binary heap or O(E + V log V) with a pairing heap.",
    'def gcd_euclid(a: int, b: int) -> int:\n    """Compute the greatest common divisor iteratively."""\n'
    "    a, b = abs(a), abs(b)\n    while b != 0:\n        a, b = b, a % b\n    return a\n",
    "Quantum harmonic oscillators possess discrete equally spaced energy eigenvalues E_n = hbar omega (n + 1/2), "
    "implying a strictly positive zero-point energy even in the ground state. Ladder operators raise or lower the "
    "excitation number while preserving canonical commutation relations between position and momentum.",
    'def is_prime(n: int) -> bool:\n    """Return True if integer n is a prime number."""\n'
    "    if n < 2:\n        return False\n    d = 2\n    while d * d <= n:\n"
    "        if n % d == 0:\n            return False\n        d += 1\n    return True\n",
    "Fourier analysis decomposes periodic and square-integrable signals into orthogonal complex exponentials. The "
    "Cooley-Tukey fast Fourier transform factors an N-point discrete transform into recursive radix-2 butterflies, "
    "reducing arithmetic complexity from O(N^2) to O(N log N) across spectral estimation and convolution.",
    'def quickselect(arr: list[int], k: int) -> int:\n    """Return the k-th smallest element in arr."""\n'
    "    pivot = arr[len(arr) // 2]\n    lows = [x for x in arr if x < pivot]\n"
    "    highs = [x for x in arr if x > pivot]\n    eqs = [x for x in arr if x == pivot]\n"
    "    if k < len(lows):\n        return quickselect(lows, k)\n"
    "    if k < len(lows) + len(eqs):\n        return pivot\n"
    "    return quickselect(highs, k - len(lows) - len(eqs))\n",
    "In macroeconomics, central banks adjust short-term policy interest rates to stabilize inflation expectations "
    "and smooth output gaps. When nominal rates approach the effective lower bound, forward guidance and large-scale "
    "asset purchases flatten the yield curve to stimulate investment and aggregate demand.",
    "def matrix_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:\n"
    '    """Multiply two compatible 2D matrices a (m x k) and b (k x n)."""\n'
    "    m, k, n = len(a), len(a[0]), len(b[0])\n    out = [[0.0] * n for _ in range(m)]\n"
    "    for i in range(m):\n        for p in range(k):\n            aip = a[i][p]\n"
    "            for j in range(n):\n                out[i][j] += aip * b[p][j]\n    return out\n",
    "Consensus protocols such as Raft and Paxos replicate state machines across asynchronous networks despite "
    "crash failures and message delays. Raft elects a single leader per term via majority quorums and replicates "
    "ordered log entries so committed prefixes remain durable across leadership transitions.",
    'def topo_sort(adj: dict[str, list[str]]) -> list[str]:\n    """Return topological order of a DAG."""\n'
    "    indeg = {u: 0 for u in adj}\n    for nbrs in adj.values():\n        for v in nbrs:\n"
    "            indeg[v] = indeg.get(v, 0) + 1\n    q, order = [u for u, d in indeg.items() if d == 0], []\n"
    "    while q:\n        u = q.pop()\n        order.append(u)\n        for v in adj.get(u, []):\n"
    "            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return order\n",
    "Photosynthesis converts solar photons into chemical energy inside chloroplast thylakoid membranes. Light "
    "reactions split water to generate ATP, NADPH, and molecular oxygen, driving the Calvin cycle in the stroma "
    "to fix atmospheric carbon dioxide into triose phosphates and structural carbohydrates.",
    'def edit_distance(s: str, t: str) -> int:\n    """Compute Levenshtein edit distance between s and t."""\n'
    "    prev = list(range(len(t) + 1))\n    for i, ch_s in enumerate(s, 1):\n        cur = [i] + [0] * len(t)\n"
    "        for j, ch_t in enumerate(t, 1):\n            cost = 0 if ch_s == ch_t else 1\n"
    "            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)\n"
    "        prev = cur\n    return prev[-1]\n",
    "Bayesian inference updates a prior belief distribution over latent parameters using the likelihood of observed "
    "data via Bayes theorem. When exact posterior integration is intractable, Markov chain Monte Carlo and "
    "variational inference approximate expectations while quantifying epistemic uncertainty.",
    "def knapsack_01(weights: list[int], values: list[int], cap: int) -> int:\n"
    '    """Maximize total value within integer weight capacity cap."""\n'
    "    dp = [0] * (cap + 1)\n    for w, v in zip(weights, values):\n"
    "        for c in range(cap, w - 1, -1):\n            if dp[c - w] + v > dp[c]:\n"
    "                dp[c] = dp[c - w] + v\n    return dp[cap]\n",
    "Plate tectonics explains continental drift, mid-ocean ridge seafloor spreading, and deep-sea trench subduction "
    "through rigid lithospheric plates riding atop the ductile asthenosphere. Mantle convection and slab pull "
    "drive earthquakes, volcanic arcs, and mountain-building orogenies along active plate boundaries.",
    'def flatten_nested(items: list[object]) -> list[object]:\n    """Recursively flatten nested lists."""\n'
    "    out: list[object] = []\n    for item in items:\n        if isinstance(item, list):\n"
    "            out.extend(flatten_nested(item))\n        else:\n            out.append(item)\n    return out\n",
    "Error-correcting codes add structured redundancy so receivers can detect and repair channel bit flips without "
    "retransmission. Low-density parity-check and Reed-Solomon codes approach the Shannon channel capacity limit "
    "across deep-space telemetry, solid-state flash memory, and optical fiber links.",
    'def power_mod(base: int, exp: int, mod: int) -> int:\n    """Compute (base ** exp) % mod iteratively."""\n'
    "    res, b, e = 1 % mod, base % mod, exp\n    while e > 0:\n        if e & 1:\n"
    "            res = (res * b) % mod\n        b = (b * b) % mod\n        e >>= 1\n    return res\n",
    "Numerical solution of stiff ordinary differential equations requires implicit integrators such as backward "
    "differentiation formulas or implicit Runge-Kutta schemes. Explicit methods suffer severe step-size limits "
    "dictated by the fastest decaying eigenvalue even when the physical solution evolves slowly.",
    'def sliding_window_max(nums: list[int], k: int) -> list[int]:\n    """Return max in each k-window."""\n'
    "    from collections import deque\n    dq, out = deque(), []\n    for i, val in enumerate(nums):\n"
    "        while dq and dq[0] <= i - k:\n            dq.popleft()\n        while dq and nums[dq[-1]] <= val:\n"
    "            dq.pop()\n        dq.append(i)\n        if i >= k - 1:\n            out.append(nums[dq[0]])\n"
    "    return out\n",
    "In computer graphics, physically based path tracing estimates the rendering equation by shooting stochastic "
    "rays from camera pixels and recursively sampling bidirectional reflectance distribution functions. Importance "
    "sampling concentrates samples along bright light sources to reduce Monte Carlo variance.",
    'def longest_inc_subseq(nums: list[int]) -> int:\n    """Return length of longest increasing subseq."""\n'
    "    import bisect\n    tails: list[int] = []\n    for x in nums:\n        idx = bisect.bisect_left(tails, x)\n"
    "        if idx == len(tails):\n            tails.append(x)\n        else:\n            tails[idx] = x\n"
    "    return len(tails)\n",
    "Thermodynamic heat engines operating between a hot reservoir at temperature T_h and a cold sink at T_c can "
    "never exceed the Carnot efficiency eta = 1 - T_c / T_h. Real turbines and combustion cycles incur additional "
    "irreversible entropy generation from friction, finite-rate heat transfer, and fluid turbulence.",
    'def rle_encode(text: str) -> list[tuple[str, int]]:\n    """Run-length encode repeated characters."""\n'
    "    if not text:\n        return []\n    out, cur, cnt = [], text[0], 1\n    for ch in text[1:]:\n"
    "        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n"
    "            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out\n",
    "Information retrieval engines combine inverted lexical indexes with dense neural vector search to balance "
    "exact term matching against semantic recall. BM25 scores rare query terms with sublinear frequency saturation "
    "and document-length normalization before cross-encoder rerankers refine the top candidates.",
    "def union_find_components(n: int, edges: list[tuple[int, int]]) -> int:\n"
    '    """Count connected components in an undirected graph on 0..n-1."""\n'
    "    parent = list(range(n))\n    def find(x: int) -> int:\n        while parent[x] != x:\n"
    "            parent[x] = parent[parent[x]]\n            x = parent[x]\n        return x\n    comps = n\n"
    "    for u, v in edges:\n        ru, rv = find(u), find(v)\n        if ru != rv:\n"
    "            parent[ru] = rv\n            comps -= 1\n    return comps\n",
    "In number theory, the prime number theorem states that the count of primes up to x grows asymptotically like "
    "x / ln(x). Riemann linked prime distribution fluctuations to the non-trivial zeros of the analytic zeta "
    "function, motivating deep connections between complex analysis and algebraic geometry.",
    "def lru_get_put(cap: int, ops: list[tuple[str, int, int]]) -> list[int]:\n"
    '    """Simulate an O(1) LRU cache over get/put operations."""\n    from collections import OrderedDict\n'
    "    cache, res = OrderedDict(), []\n    for kind, k, v in ops:\n        if kind == 'get':\n"
    "            if k in cache:\n                cache.move_to_end(k)\n                res.append(cache[k])\n"
    "            else:\n                res.append(-1)\n        else:\n            cache[k] = v\n"
    "            cache.move_to_end(k)\n            if len(cache) > cap:\n                cache.popitem(last=False)\n"
    "    return res\n",
    "Modern garbage collectors partition heap objects by age under the weak generational hypothesis that most "
    "allocations die young. Minor collections evacuate surviving objects from nursery arenas quickly, while "
    "concurrent mark-and-sweep collectors reclaim long-lived tenured regions with sub-millisecond pauses.",
    'def parse_rpn(tokens: list[str]) -> int:\n    """Evaluate an integer Reverse Polish expression."""\n'
    "    st: list[int] = []\n    for tok in tokens:\n        if tok in {'+', '-', '*', '/'}:\n"
    "            b, a = st.pop(), st.pop()\n"
    "            v = a + b if tok == '+' else a - b if tok == '-' else a * b if tok == '*' else int(a / b)\n"
    "            st.append(v)\n        else:\n            st.append(int(tok))\n    return st[-1]\n",
)

_REAL_TEXT_EVAL_PROMPTS_V80: tuple[str, ...] = (
    "Protein folding depends on a delicate balance between hydrophobic collapse, hydrogen bonding along the "
    "polypeptide backbone, electrostatic salt bridges, and conformational entropy loss. Chaperone complexes "
    "assist newly synthesized chains inside crowded cellular environments so misfolded intermediates do not "
    "aggregate into insoluble fibrils or impair metabolic pathways.",
    "Out-of-order superscalar microprocessors hide main memory latency by dynamically scheduling independent "
    "instructions across multiple execution ports while maintaining precise architectural exception semantics "
    "through a reorder buffer. Accurate branch prediction feeds the front end, whereas mispredictions trigger "
    "a pipeline flush and rollback to the last committed checkpoint.",
    "def bfs_shortest_path(graph: dict[int, list[int]], start: int, goal: int) -> int:\n"
    '    """Return the minimum number of edges from start to goal, or -1."""\n'
    "    from collections import deque\n    q, seen = deque([(start, 0)]), {start}\n    while q:\n"
    "        node, dist = q.popleft()\n        if node == goal:\n            return dist\n"
    "        for nxt in graph.get(node, []):\n            if nxt not in seen:\n"
    "                seen.add(nxt)\n                q.append((nxt, dist + 1))\n    return -1\n",
    "By the spectral theorem, every real symmetric matrix A admits an orthogonal diagonalization A = Q Lambda Q^T "
    "with real eigenvalues and mutually orthogonal eigenvectors. Singular value decomposition generalizes this "
    "factorization to arbitrary rectangular matrices, yielding optimal low-rank approximations in Frobenius norm.",
)

_REAL_TEXT_GEN_PROMPTS_V80: tuple[str, ...] = (
    "In computer science, a hash table achieves expected O(1) lookup time by",
    'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number iteratively."""\n',
)
