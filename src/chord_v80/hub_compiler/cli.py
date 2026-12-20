# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI orchestration & live HuggingFace CUDA runner for ``chord_v80.hub_compiler``."""

from __future__ import annotations

import argparse
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.derived_ledger import NVIDIA_L4_PROFILE_V80, DeploymentPolicyV80
from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.provenance import DEFAULT_REPO_ROOT, build_run_provenance_v80, validate_run_provenance_v80
from chord_v80.hub.specs_schema import DEFAULT_SPECS_PATH
from chord_v80.hub_compiler.covariance_compiler import (
    BackboneOptionV80,
    VocabOptionV80,
    apply_weight_patches_v80,
    build_ffn_band_pruning_option_v80,
    run_covariance_aware_compiler_experiment_v80,
)
from chord_v80.hub_compiler.hub_model_verifier import (
    build_synthetic_hub_model_pair_v80,
    verify_hub_model_masterhub_v80,
    verify_real_layer_slice_masterhub_v80,
)
from chord_v80.hub_compiler.iso_budget_ablations import (
    run_canonical_seven_ablation_pareto_v80,
    run_hnoret_iso_budget_test_v80,
    run_hrank1_iso_budget_test_v80,
    run_htied_iso_storage_test_v80,
)
from chord_v80.hub_compiler.replica import (
    SCHEMA_VERSION_HUB_COMPILER_V80,
    ScaledHybridReplicaLMV80,
    build_option_menu_v80,
    greedy_student_rollout_v80,
    load_canonical_seven_specs_v80,
    run_replica_validation_v80,
)
from chord_v80.hub_compiler.triton_fisher_cov import clear_triton_fisher_cov_graph_cache_v80
from chord_v80.reasoning_anatomy.live_loader import (
    GPUMonitorThreadV80,
    resolve_immutable_model_revision_v80,
)

_MULTI_DOMAIN_CAL_PROMPTS: tuple[str, ...] = (
    "Explain how Gauss-Seidel relaxation differs from Jacobi iteration for sparse linear systems in detail.",
    "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n",
    "Let p be a prime and G a finite group of order p^n. Prove that the center of G is nontrivial.",
    '{"service": "router", "replicas": 4, "retry_policy": {"max_attempts": 3, "backoff_ms": 250}}',
)

_MULTI_DOMAIN_EVAL_PROMPTS: tuple[str, ...] = (
    "In spectral graph theory, Cheeger's inequality relates the second eigenvalue of the normalized Laplacian.",
    "def dijkstra(graph, src):\n    import heapq\n    dist = {src: 0}\n    pq = [(0, src)]\n",
    "Suppose X and Y are independent Gaussian random variables with mean zero and variances a and b.",
    '{"schema": "telemetry.v2", "metrics": [{"name": "hbm_bw", "unit": "GB/s", "value": 284.5}]}',
)

_REASONING_ROLLOUT_PROMPTS: tuple[str, ...] = (
    "Problem: A train goes 120 km at 60 km/h and returns at 40 km/h. Find average speed step by step.\nSolution:",
    "Problem: Write Python function is_balanced(s) for balanced parentheses and explain complexity.\nSolution:",
)

_AUDITED_SOURCE_FILES: tuple[str, ...] = (
    "src/chord_v80/hub/derived_ledger.py",
    "src/chord_v80/hub/__init__.py",
    "src/chord_v80/hub_compiler/__init__.py",
    "src/chord_v80/hub_compiler/triton_fisher_src.py",
    "src/chord_v80/hub_compiler/triton_fisher_cov.py",
    "src/chord_v80/hub_compiler/lean_hub_model.py",
    "src/chord_v80/hub_compiler/hub_model_verifier.py",
    "src/chord_v80/hub_compiler/option_builders.py",
    "src/chord_v80/hub_compiler/covariance_compiler.py",
    "src/chord_v80/hub_compiler/iso_budget_ablations.py",
    "src/chord_v80/hub_compiler/replica.py",
    "src/chord_v80/hub_compiler/cli.py",
    "benchmarks/v7_0_transport/hub_compiler_validation_v80.py",
)


def _tokenize_prompt_batch(
    tokenizer: Any, prompts: Sequence[str], max_len: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Left-pad prompt batch and return ``(input_ids, attention_mask)`` (B18)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    rows: list[list[int]] = []
    for txt in prompts:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
        rows.append(ids if ids else [pad_id])
    width = max(len(r) for r in rows)
    padded_ids = [[pad_id] * (width - len(r)) + r for r in rows]
    padded_mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(padded_mask, dtype=torch.long, device=device),
    )


def resolve_hf_revision_before_load_v80(model_id: str, explicit_revision: str | None = None) -> str:
    """Resolve an immutable HF commit SHA BEFORE loading (Transformers 5.27.1 compatible, B17)."""
    local_dir = Path(model_id)
    if local_dir.is_dir():
        return resolve_immutable_model_revision_v80(model_id, {"hf_commit_hash": ""})
    if explicit_revision is not None and explicit_revision.strip():
        cand_rev = explicit_revision.strip()
        if not re.fullmatch(r"[0-9a-fA-F]{40}", cand_rev):
            raise ValueError(
                f"Explicit --revision must be a 40-char immutable git commit SHA (B17), got {cand_rev!r}"
            )
        return resolve_immutable_model_revision_v80(model_id, {"hf_commit_hash": cand_rev})
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_id)
        sha = str(getattr(info, "sha", "") or "").strip()
    except Exception as exc:
        raise RuntimeError(f"Failed to resolve immutable HuggingFace revision for {model_id!r} (B17): {exc}") from exc
    return resolve_immutable_model_revision_v80(model_id, {"hf_commit_hash": sha})


def _capture_two_layer_teacher_and_counterfactuals_v80(
    forward_fn: Any,
    layers: Sequence[nn.Module],
    ids: Tensor,
    attn_mask: Tensor,
    patch_specs: Sequence[tuple[nn.Module, str, Tensor]],
) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
    """Capture raw residual states ``h_T``, student ``h_S``, AND true counterfactuals ``S_j(h_T[j])`` (B14)."""
    t_states: list[Tensor] = []
    t_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _capture_pass(out_list: list[Tensor], record_calls: bool) -> None:
        handles = []

        def _pre_hook(idx: int) -> Any:
            def _fn(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                if idx == 0:
                    out_list.append(args[0].detach())
                if record_calls:
                    t_calls.append((tuple(a.detach() if isinstance(a, Tensor) else a for a in args), dict(kwargs)))
            return _fn

        def _post_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            out_list.append((output[0] if isinstance(output, tuple) else output).detach())

        handles.append(layers[0].register_forward_pre_hook(_pre_hook(0), with_kwargs=True))
        handles.append(layers[1].register_forward_pre_hook(_pre_hook(1), with_kwargs=True))
        handles.append(layers[0].register_forward_hook(_post_hook))
        handles.append(layers[1].register_forward_hook(_post_hook))
        try:
            _ = forward_fn(ids, attn_mask)
        finally:
            for hd in handles:
                hd.remove()

    _capture_pass(t_states, record_calls=True)
    s_states: list[Tensor] = []
    st_outputs: list[Tensor] = []
    with apply_weight_patches_v80(patch_specs):
        _capture_pass(s_states, record_calls=False)
        for j in range(2):
            c_args, c_kwargs = t_calls[j]
            out_j = layers[j](*c_args, **c_kwargs)
            st_outputs.append((out_j[0] if isinstance(out_j, tuple) else out_j).detach())
    return t_states, s_states, st_outputs


def _check_report_validity_gates_v80(report: dict[str, Any]) -> None:
    """Fail-closed acceptance gate across ALL report validity predicates (B31)."""
    if not report["executable_hub_oracle"]["sandwich_holds"]:
        raise RuntimeError("Executable HubModel masterHub KL sandwich or EX12 witness failed!")
    if not report["layer_slice_masterhub"]["sandwich_holds"]:
        raise RuntimeError("Layer-slice masterHub KL sandwich failed!")
    cov = report["covariance_compiler"]
    if not cov["all_certificates_valid"]:
        raise RuntimeError("Covariance compiler masterHub certificate validity gate failed!")
    roll = cov.get("student_rollout_eval")
    if isinstance(roll, dict):
        for rkey in (
            "additive_winner", "covariance_winner",
            "additive_winner_continuation_only", "covariance_winner_continuation_only",
        ):
            if rkey in roll and not bool(roll[rkey].get("sandwich_holds", False)):
                raise RuntimeError(f"Rollout certificate validity gate failed on {rkey!r} (B31)!")
    iso = report["iso_budget_ablations"]
    if not iso["hTied"]["all_arms_within_budget"]:
        raise RuntimeError("hTied iso-storage budget compliance gate failed!")
    if not (iso["hRank1"]["within_budget"] and iso["hRank1"]["solver_converged"]):
        raise RuntimeError("hRank1 iso-budget / solver convergence gate failed!")
    if iso["hNoRet"].get("remote_compression_exercised") and not iso["hNoRet"].get("solver_converged", False):
        raise RuntimeError("hNoRet solver convergence gate failed!")


@torch.no_grad()
def run_live_hf_validation_v80(
    *,
    model_id: str,
    device: torch.device,
    revision: str | None = None,
    seq_len: int = 64,
    chunk_v: int = 4096,
    rollout_tokens: int = 16,
    seed: int = 2026,
    use_triton: bool = True,
    verify_lean_hashes: bool = True,
) -> dict[str, Any]:
    """Run full 4-pillar Universal Pareto Hub validation on a real HuggingFace model on CUDA."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("AGENTS.md #666 fail-closed: --live-hf requires a CUDA GPU (refusing CPU execution).")
    if (
        os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") != "1"
        or os.environ.get("CUBLAS_EMULATION_STRATEGY") != "performant"
    ):
        raise RuntimeError(
            "AGENTS.md Rule 2 fail-closed (B30): launch --live-hf via hub_compiler_validation_v80.py "
            "with CUBLAS_EMULATE_DOUBLE_PRECISION=1 and CUBLAS_EMULATION_STRATEGY=performant set pre-import."
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    t_stage = t0
    rev = resolve_hf_revision_before_load_v80(model_id, explicit_revision=revision)
    use_rev = None if Path(model_id).is_dir() else rev

    with GPUMonitorThreadV80(
        interval_s=15.0, low_gpu_util_threshold_pct=20.0, strict_stop_and_fix=True
    ) as monitor:
        tok_kw: dict[str, Any] = {"trust_remote_code": False}
        mod_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": None, "trust_remote_code": False}
        if use_rev is not None:
            tok_kw["revision"] = use_rev
            mod_kw["revision"] = use_rev
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kw)
        model = AutoModelForCausalLM.from_pretrained(model_id, **mod_kw).to(device)
        model.eval()
        unwrapped = unwrap_text_backbone_v80(model)
        layers = list(unwrapped.decoder_layers)
        lm_head_ref = unwrapped.lm_head.weight.detach().clone()
        v_size, d_m = int(lm_head_ref.shape[0]), int(lm_head_ref.shape[1])
        c_v = min(max(1, int(chunk_v)), v_size - 1)
        monitor.record_step("model_loaded", time.perf_counter() - t_stage)
        t_stage = time.perf_counter()

        def _forward_hidden(input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
            kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": False, "return_dict": True}
            if attention_mask is not None:
                kw["attention_mask"] = attention_mask
            return unwrapped.text_backbone(**kw).last_hidden_state

        cal_ids, cal_mask = _tokenize_prompt_batch(tokenizer, _MULTI_DOMAIN_CAL_PROMPTS, seq_len, device)
        eval_ids, eval_mask = _tokenize_prompt_batch(tokenizer, _MULTI_DOMAIN_EVAL_PROMPTS, seq_len, device)
        roll_ids, roll_mask = _tokenize_prompt_batch(
            tokenizer, _REASONING_ROLLOUT_PROMPTS, max(16, seq_len // 2), device
        )
        # Host-computed min unpadded eval length (zero GPU->CPU .item() sync, B18/B26!)
        eval_min_valid = min(
            max(1, len(tokenizer.encode(txt, add_special_tokens=False)[:seq_len]))
            for txt in _MULTI_DOMAIN_EVAL_PROMPTS
        )

        # Pillar 1: Executable HubModel + Lean EX12 + True Raw-Counterfactual Real 2-Layer Slice (B14/B15)
        t_hub, s_hub = build_synthetic_hub_model_pair_v80(d_model=16, vocab_size=128, seed=seed, device=device)
        gen = torch.Generator(device=device).manual_seed(seed + 3)
        x_hub = torch.randn((2, 16, 16), generator=gen, dtype=torch.float64, device=device) * 0.5
        hub_oracle_res = verify_hub_model_masterhub_v80(t_hub, s_hub, x_hub, chunk_v=32, use_triton=use_triton)

        slice_opt = build_ffn_band_pruning_option_v80(
            layers[:2], name="real_slice_prune_80", keep_frac_by_layer=[0.80, 0.80]
        )
        t_st, s_st, st_cf = _capture_two_layer_teacher_and_counterfactuals_v80(
            _forward_hidden, layers, eval_ids, eval_mask, slice_opt.patch_specs
        )
        layer_slice_res = verify_real_layer_slice_masterhub_v80(
            t_st, s_st, st_cf, lm_head_ref, final_norm_fn=unwrapped.final_norm,
            token_mask=eval_mask, chunk_v=c_v, use_triton=use_triton,
        )
        del t_st, s_st, st_cf, slice_opt
        clear_triton_fisher_cov_graph_cache_v80()
        monitor.record_step("pillar1_hub_model_verified", time.perf_counter() - t_stage)
        t_stage = time.perf_counter()

        # Pillar 2: Covariance-Aware vs Additive Compiler (static masked extraction -> ZERO aten.nonzero, B26!)
        h_t_cal_full = _forward_hidden(cal_ids, cal_mask)
        cal_w = (cal_mask.reshape(-1).to(device=h_t_cal_full.device) > 0).to(torch.float64).unsqueeze(-1)
        h_t_cal = h_t_cal_full.reshape(-1, d_m).to(torch.float64) * cal_w
        v_opts, f_opts, m_opts, budget_b = build_option_menu_v80(lm_head_ref, layers, h_t_cal)
        ret_emb_bytes = (
            0 if unwrapped.is_tied_embeddings
            else int(unwrapped.embed_tokens.weight.numel() * unwrapped.embed_tokens.weight.element_size())
        )

        def _roll_fn(
            pr: Tensor, pm: Tensor | None, vo: VocabOptionV80, fo: BackboneOptionV80, mo: BackboneOptionV80
        ) -> tuple[Tensor, Tensor, Tensor]:
            return greedy_student_rollout_v80(
                _forward_hidden, pr, pm, vo, fo, mo,
                vocab_size=v_size, chunk_v=c_v, max_new_tokens=rollout_tokens,
                embed_mod=unwrapped.embed_tokens, apply_vocab_to_embed=unwrapped.is_tied_embeddings,
            )

        cov_res = run_covariance_aware_compiler_experiment_v80(
            _forward_hidden, lm_head_ref, cal_input_ids=cal_ids, eval_input_ids=eval_ids,
            rollout_input_ids=roll_ids, cal_attention_mask=cal_mask, eval_attention_mask=eval_mask,
            rollout_attention_mask=roll_mask, vocab_options=v_opts, ffn_options=f_opts, mixer_options=m_opts,
            embed_mod=unwrapped.embed_tokens, apply_vocab_to_embed=unwrapped.is_tied_embeddings,
            retained_dense_embed_bytes=ret_emb_bytes, total_budget_bytes=budget_b + ret_emb_bytes,
            chunk_v=c_v, use_triton=use_triton, rollout_fn=_roll_fn, monitor=monitor,
        )
        del v_opts, f_opts, m_opts, h_t_cal, h_t_cal_full, cal_w
        clear_triton_fisher_cov_graph_cache_v80()
        monitor.record_step("pillar2_covariance_compiler", time.perf_counter() - t_stage)
        t_stage = time.perf_counter()

        # Pillar 3: Honest Iso-Budget Ablations (hTied, hRank1, hNoRet)
        htied_res = run_htied_iso_storage_test_v80(
            _forward_hidden, unwrapped.embed_tokens, lm_head_ref, layers,
            cal_input_ids=cal_ids, eval_input_ids=eval_ids, cal_attention_mask=cal_mask, eval_attention_mask=eval_mask,
            native_tie_word_embeddings=unwrapped.is_tied_embeddings, chunk_v=c_v, use_triton=use_triton,
            monitor=monitor,
        )
        monitor.record_step("pillar3a_htied_done", time.perf_counter() - t_stage)
        t_stage = time.perf_counter()

        # B18/B26: exclude left-padded positions using host-known eval_min_valid (ZERO .item() host sync!)
        h_eval_raw = _forward_hidden(eval_ids, eval_mask)
        min_valid_len = min(int(h_eval_raw.shape[1]), max(1, eval_min_valid))
        h_eval_seq = h_eval_raw[:, -min_valid_len:, :]
        hrank1_res = run_hrank1_iso_budget_test_v80(
            h_eval_seq, lm_head_ref, n_heads=4, head_dim=16, seed=seed, chunk_v=c_v, use_triton=use_triton
        )
        hnoret_res = run_hnoret_iso_budget_test_v80(
            h_eval_seq, lm_head_ref, local_window=8, sink_tokens=2, page_size=4,
            seed=seed, chunk_v=c_v, use_triton=use_triton,
        )
        del h_eval_seq, h_eval_raw
        clear_triton_fisher_cov_graph_cache_v80()
        monitor.record_step("pillar3b_hrank1_hnoret_done", time.perf_counter() - t_stage)
        t_stage = time.perf_counter()

        # Pillar 4: Derived Resource Ledger & Constrained Pareto over canonical 7 Lean specs (ZERO fabricated KLs!)
        canon_specs = load_canonical_seven_specs_v80(verify_hashes=verify_lean_hashes)
        pol = DeploymentPolicyV80(seq_len=4096, batch_size=1)
        kl_map: dict[str, tuple[float, str, str] | None] = {k: None for k in canon_specs}
        pareto_res = run_canonical_seven_ablation_pareto_v80(
            canon_specs, kl_map, policy=pol, hw=NVIDIA_L4_PROFILE_V80, enforce_hw_vram=True
        )
        monitor.record_step("pillar4_constrained_pareto", time.perf_counter() - t_stage)

        return {
            "schema_version": SCHEMA_VERSION_HUB_COMPILER_V80,
            "synthetic_verification_only": False,
            "lean_specs_hash_verified": bool(verify_lean_hashes),
            "mode": "live_hf",
            "model_id": model_id,
            "model_revision": rev,
            "tokenizer_revision": rev,
            "native_tie_word_embeddings": unwrapped.is_tied_embeddings,
            "device": str(device),
            "wall_s": time.perf_counter() - t0,
            "executable_hub_oracle": hub_oracle_res,
            "layer_slice_masterhub": layer_slice_res,
            "covariance_compiler": cov_res,
            "iso_budget_ablations": {"hTied": htied_res, "hRank1": hrank1_res, "hNoRet": hnoret_res},
            "canonical_seven_ablation_pareto": pareto_res,
            "gpu_monitor_samples": list(monitor.samples),
            "gpu_monitor_alerts": list(monitor.stop_and_fix_alerts),
        }


def build_arg_parser_v80() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chord v8.0 Universal Pareto Hub Compiler, Executable HubModel & Iso-Budget Validation"
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="Run fast deterministic self-test on scaled replica")
    g.add_argument("--smoke", action="store_true", help="Run scaled replica smoke validation across all 4 pillars")
    g.add_argument("--live-hf", action="store_true", help="Run live HuggingFace validation on CUDA GPU (fail-closed)")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B", help="HF model ID for --live-hf")
    p.add_argument("--revision", default=None, help="Optional pinned HF commit SHA for --live-hf")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Target device")
    p.add_argument("--seq-len", type=int, default=64, help="Prompt token length for --live-hf")
    p.add_argument("--chunk-v", type=int, default=4096, help="Vocab tile width (< V, zero [M,V] allocs)")
    p.add_argument("--rollout-tokens", type=int, default=16, help="Student rollout tokens for --live-hf")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    p.add_argument("--no-triton", action="store_true", help="Disable Triton kernels (use pure-Torch reference)")
    p.add_argument(
        "--allow-uncertified-specs-diagnostic",
        action="store_true",
        help="Explicit diagnostic opt-in bypassing Lean source hash check while untracked Lean modules are in flight",
    )
    p.add_argument("--out-json", type=str, default=None, help="Optional output path for strict RFC-8259 JSON report")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser_v80().parse_args(list(argv) if argv is not None else None)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    use_triton = not bool(args.no_triton)
    verify_hashes = not bool(args.allow_uncertified_specs_diagnostic)

    src_paths = [DEFAULT_REPO_ROOT / p for p in _AUDITED_SOURCE_FILES if (DEFAULT_REPO_ROOT / p).is_file()]
    if DEFAULT_SPECS_PATH.is_file():
        src_paths.append(DEFAULT_SPECS_PATH)
    raw_splits = {
        "cal_prompts": list(_MULTI_DOMAIN_CAL_PROMPTS),
        "eval_prompts": list(_MULTI_DOMAIN_EVAL_PROMPTS),
        "rollout_prompts": list(_REASONING_ROLLOUT_PROMPTS),
    }

    if args.live_hf:
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                "AGENTS.md #666 fail-closed: --live-hf strictly requires CUDA GPU; refusing CPU execution."
            )
        report = run_live_hf_validation_v80(
            model_id=args.model_id, device=dev, revision=args.revision, seq_len=args.seq_len,
            chunk_v=args.chunk_v, rollout_tokens=args.rollout_tokens, seed=args.seed,
            use_triton=use_triton, verify_lean_hashes=verify_hashes,
        )
        prov = build_run_provenance_v80(
            source_paths=src_paths, model_id=args.model_id, model_revision=report["model_revision"],
            dataset_splits=raw_splits, argv=argv, entrypoint="chord_v80.hub_compiler.cli",
            seeds={"main": int(args.seed)}, probe_packages=True,
        )
    else:
        mode = "self_test" if args.self_test else "smoke"
        report = run_replica_validation_v80(
            mode=mode, device=dev, seed=args.seed, use_triton=use_triton, verify_lean_hashes=verify_hashes
        )
        prov = build_run_provenance_v80(
            source_paths=src_paths, dataset_splits=raw_splits, argv=argv,
            entrypoint="chord_v80.hub_compiler.cli", seeds={"main": int(args.seed)}, probe_packages=False,
        )

    validate_run_provenance_v80(prov)
    report["run_provenance"] = prov
    _check_report_validity_gates_v80(report)

    payload = dumps_strict_rfc8259(report)
    if args.out_json is not None:
        atomic_write_text(Path(args.out_json), payload + "\n")
    else:
        print(payload)
    return 0


__all__ = [
    "SCHEMA_VERSION_HUB_COMPILER_V80",
    "ScaledHybridReplicaLMV80",
    "build_arg_parser_v80",
    "main",
    "resolve_hf_revision_before_load_v80",
    "run_live_hf_validation_v80",
    "run_replica_validation_v80",
]
