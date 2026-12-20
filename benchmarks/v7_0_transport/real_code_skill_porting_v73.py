# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible facade & CLI for ``chord_v80.skill_porting`` (< 250 lines)."""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests._skill_porting_selftest import (  # noqa: E402, F401
    _build_synthetic_pair_tokenizers,
    _run_self_test,
    _run_smoke,
    _SyntheticCodeTokenizer,
)

from chord_v80.hub.json_strict import dumps_strict_rfc8259  # noqa: E402
from chord_v80.skill_porting import (  # noqa: E402, F401
    _MAX_VALID_SEED,
    _PYTHON_PRIORITY_STRINGS,
    REAL_CODE_SKILL_PORT_SCHEMA_V73,
    RealCodePortConfigV73,
    _apply_sandbox_rlimits,
    _build_live_dataset_provenance,
    _device_orthonormalize_columns_jacobi,
    _device_top_r_right_directions,
    _extract_signature_header_only,
    _extract_unique_decoded_utf8_map,
    _format_mbpp_prompt,
    _normalize_mbpp_test_setup,
    _pack_token_batches,
    _select_endpoint_index_device,
    _select_live_cuda_dtype,
    _should_stop_mbpp_generation,
    _slice_code_prefixes,
    _slice_prose_prefixes,
    _tokenize_prompt_list,
    _tokenize_prompt_pair_aligned,
    _ur12_tolerance_for_dtype,
    build_cli_parser_v73,
    build_shared_vocab_bijection_v73,
    capture_endpoint_layer_and_event_tensors_v73,
    chunked_greedy_next_token_v73,
    evaluate_full_vocab_ppl_v73,
    evaluate_mbpp_functional_v73,
    export_large_k_adapter_metrics_v73,
    export_stage1_ffn_report_v73,
    extract_python_completion_v73,
    fit_large_k_shared_code_adapter_v73,
    forward_backbone_hidden_v73,
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    get_lm_head_weights_v73,
    graft_multilayer_ffn_protected_v73,
    greedy_decode_chunked_v73,
    load_v73_transport_deps,
    match_relative_layer_indices_v73,
    parse_and_validate_cli_v73,
    run_python_unittest_sandboxed_v73,
    run_real_code_port_pipeline_v73,
    summarize_problem_flips_v73,
    unwrap_causal_backbone_v73,
)

__all__ = [
    "REAL_CODE_SKILL_PORT_SCHEMA_V73",
    "RealCodePortConfigV73",
    "build_shared_vocab_bijection_v73",
    "capture_endpoint_layer_and_event_tensors_v73",
    "chunked_greedy_next_token_v73",
    "evaluate_full_vocab_ppl_v73",
    "evaluate_mbpp_functional_v73",
    "export_large_k_adapter_metrics_v73",
    "export_stage1_ffn_report_v73",
    "extract_python_completion_v73",
    "fit_large_k_shared_code_adapter_v73",
    "forward_backbone_hidden_v73",
    "get_decoder_layers_v73",
    "get_ffn_down_proj_v73",
    "get_lm_head_weights_v73",
    "graft_multilayer_ffn_protected_v73",
    "greedy_decode_chunked_v73",
    "main",
    "match_relative_layer_indices_v73",
    "run_python_unittest_sandboxed_v73",
    "run_real_code_port_pipeline_v73",
    "summarize_problem_flips_v73",
    "unwrap_causal_backbone_v73",
]


@torch.no_grad()
def _run_live_hf_real_code_port(
    source_hf: str,
    target_hf: str,
    *,
    cfg: RealCodePortConfigV73,
    n_fit: int = 128,
    n_val: int = 64,
    n_test: int = 64,
    n_mbpp_eval: int = 50,
    eval_ppl_tokens: int = 32768,
    output_json: str | None = None,
    seed: int = 20260703,
) -> dict[str, Any]:
    """Load HF models/tokenizers + MBPP/WikiText datasets and run the full live code porting pipeline."""
    usp73, _ = load_v73_transport_deps()
    source_hf = usp73._validate_model_locator(source_hf, "source_hf")
    target_hf = usp73._validate_model_locator(target_hf, "target_hf")
    usp73._check_int(n_fit, "n_fit", min_val=4, max_val=10000)
    usp73._check_int(n_val, "n_val", min_val=4, max_val=10000)
    usp73._check_int(n_test, "n_test", min_val=4, max_val=10000)
    usp73._check_int(n_mbpp_eval, "n_mbpp_eval", min_val=1, max_val=500)
    usp73._check_int(eval_ppl_tokens, "eval_ppl_tokens", min_val=512, max_val=1000000)
    usp73._check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    cfg.validate()

    from datasets import load_dataset  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dt = _select_live_cuda_dtype(dev)
    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tok_a = AutoTokenizer.from_pretrained(source_hf, trust_remote_code=False)
    tok_b = AutoTokenizer.from_pretrained(target_hf, trust_remote_code=False)
    mod_a = AutoModelForCausalLM.from_pretrained(source_hf, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    mod_b = AutoModelForCausalLM.from_pretrained(target_hf, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    t_load = time.perf_counter() - t0

    mbpp_train = list(load_dataset("google-research-datasets/mbpp", "full", split="train"))
    mbpp_val = list(load_dataset("google-research-datasets/mbpp", "full", split="validation"))
    mbpp_full_test = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
    mbpp_san_test = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    wt_train = [
        str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        if len(str(r["text"]).strip()) > 80
    ]
    wt_val = [
        str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        if len(str(r["text"]).strip()) > 80
    ]
    wt_test = [
        str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        if len(str(r["text"]).strip()) > 80
    ]
    return run_real_code_port_pipeline_v73(
        mod_a, mod_b, tok_a, tok_b,
        mbpp_train=mbpp_train, mbpp_val=mbpp_val, mbpp_full_test=mbpp_full_test, mbpp_san_test=mbpp_san_test,
        wt_train=wt_train, wt_val=wt_val, wt_test=wt_test,
        source_hf=source_hf, target_hf=target_hf, cfg=cfg,
        n_fit=n_fit, n_val=n_val, n_test=n_test, n_mbpp_eval=n_mbpp_eval,
        eval_ppl_tokens=eval_ppl_tokens, output_json=output_json, seed=seed,
        load_sec=t_load, load_dtype=load_dt,
        extra_dependency_files=(
            Path(__file__).resolve(),
            _THIS_DIR / "unified_skill_porting_v73.py",
            _REPO_ROOT / "Chord" / "UnifiedRepresentationAndSkillTransportV73.lean",
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser, args, cfg, live_params = parse_and_validate_cli_v73(argv)
    is_live = args.source_hf is not None and args.target_hf is not None
    if not args.self_test and not args.smoke and not is_live:
        parser.print_help()
        return 0
    if args.self_test:
        print(dumps_strict_rfc8259(_run_self_test(), indent=2))
        return 0
    if args.smoke:
        rep = _run_smoke(output_json=args.output_json, seed=args.seed)
        sm_summary = {
            "smoke_bijection_selected": rep["shared_vocab_bijection"]["n_selected"],
            "smoke_stage1_accepted": rep["stage1_multilayer_ffn_graft"]["layers_accepted"],
            "smoke_stage2_accepted": bool(rep["stage2_shared_code_adapter"]["accepted"] >= 0.5),
            "smoke_stage2_certificate_valid": rep["stage2_shared_code_adapter"]["certificate_valid"],
            "smoke_stage2_skill_pre": rep["stage2_shared_code_adapter"]["test_skill_kl_pre"],
            "smoke_stage2_skill_post": rep["stage2_shared_code_adapter"]["test_skill_kl_post"],
            "smoke_stage2_base_post": rep["stage2_shared_code_adapter"]["test_base_kl_post"],
            "smoke_code_ppl_pre": rep["heldout_full_vocab_ppl"]["base_code_ppl"],
            "smoke_code_ppl_post": rep["heldout_full_vocab_ppl"]["ported_code_ppl"],
            "smoke_sandbox_delta_pass_pct": rep["sandbox_flip_smoke"]["delta_pass_at_1_pct"],
        }
        print(dumps_strict_rfc8259(sm_summary, indent=2))
        return 0
    rep = _run_live_hf_real_code_port(
        args.source_hf, args.target_hf, cfg=cfg,
        n_fit=live_params["n_fit"], n_val=live_params["n_val"], n_test=live_params["n_test"],
        n_mbpp_eval=live_params["n_mbpp"], eval_ppl_tokens=live_params["eval_ppl_tokens"],
        output_json=args.output_json, seed=args.seed,
    )
    print(
        dumps_strict_rfc8259(
            {
                k: rep[k]
                for k in (
                    "certificate_valid", "shared_vocab_bijection", "stage1_multilayer_ffn_graft",
                    "stage2_shared_code_adapter", "ur12_full_vocab_verification",
                    "heldout_full_vocab_ppl", "functional_mbpp_eval", "timings_sec", "vram_bytes",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
