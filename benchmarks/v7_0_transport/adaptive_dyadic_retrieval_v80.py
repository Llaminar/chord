# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Backward-compatible facade & CLI for ``chord_v80.adaptive_retrieval`` (< 240 lines)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests._adaptive_retrieval_fakecuda import (  # noqa: E402, F401
    _HardenedAdaptiveFakeCudaSpyV80,
    _run_hardened_fake_cuda_purity_audit_v80,
)
from tests._adaptive_retrieval_selftest import (  # noqa: E402, F401
    run_self_test_v80,
    run_synthetic_smoke_v80,
)

from chord_v80.adaptive_retrieval import (  # noqa: E402, F401
    _DOC_RUN_PROVENANCE,
    _FILLER_SENTENCES_V80,
    _MAX_SAFE_INT_CFG,
    _MAX_SEED_INT,
    _MAX_UNIQUE_DECOYS_V80,
    _VALID_ARMS,
    V70_DIR,
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveDyadicDecodeCacheV80,
    AdaptiveDyadicHFAttentionWrapperV80,
    AdaptiveEnvelopeTreeV80,
    AdaptiveTreeLayoutV80,
    FixedBeamTreeV80,
    RetrievalProbeV80,
    _adaptive_dyadic_attention_body_v80,
    _build_default_dir_bank_device,
    _build_fixed_beam_tree_v80,
    _chord_v80_compact_mask_pre_hook,
    _compute_static_dyadic_roots_for_chunk,
    _create_device_safe_hf_cache,
    _dense_causal_attention_tiled_v80,
    _detect_rotary_dim_from_config,
    _exact_dot_and_lb,
    _extract_key_valid_mask_from_attn_mask,
    _fixed_or_beam_baseline_attention_v80,
    _forward_last_logit_only,
    _gather_kv_node_scalar,
    _gather_kv_node_vec,
    _get_hf_cache_seq_len,
    _get_hf_decoder_layers,
    _get_hf_text_model,
    _hf_cache_kwarg_name,
    _import_eval_suite_v73,
    _infer_attn_head_geometry,
    _invalidate_stats_for_prefix_mismatch,
    _is_fake_mode_active,
    _lookup_doc_run_provenance,
    _no_autocast_ctx,
    _online_softmax_merge,
    _Qwen35PureLinearAttnWrapperV80,
    _record_doc_run_provenance,
    _remove_compact_mask_hook,
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
    _sample_unique_vault_records,
    _select_v73_k_prom_exact,
    _summarize_stats_host,
    _tensor_matches_sig,
    _tensor_sig,
    _tensor_version_safe,
    _validate_bool_strict,
    _validate_external_tree_v80,
    _validate_int_strict,
    _validate_layout_coverage_v80,
    _validate_qkv_shapes,
    _validate_seed_strict,
    adaptive_best_first_diagnostic_oracle_v80,
    adaptive_dyadic_attention_v80,
    build_adaptive_envelope_tree_v80,
    compute_adaptive_tree_layout_v80,
    compute_doc_runs_device_v80,
    compute_exact_p95_from_histogram_v80,
    generate_multidepth_distractor_probes_v80,
    patch_hf_model_adaptive_dyadic_v80,
    run_same_config_shootout_on_model_v80,
    score_complete_answer_v80,
    score_envelopes_device_v80,
    stable_select_topw_device_v80,
    unpatch_hf_model_v80,
)

_LIVE_ONLY_FLAGS: tuple[str, ...] = (
    "lengths", "depths", "decoys", "trials", "extra_pages", "beam_width",
    "page_size", "window_size", "sink_tokens", "max_new_tokens", "seed", "allow_extrapolation",
)


def run_live_hf_same_config_shootout_v80(
    model_name: str,
    *,
    context_lengths: Sequence[int] = (2048, 8192, 16384, 32768, 65536, 131072),
    depths: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 2,
    extra_page_budget: int = 8,
    beam_width: int = 2,
    page_size: int = 16,
    window_size: int = 256,
    sink_tokens: int = 4,
    max_new_tokens: int = 12,
    seed: int = 20261219,
    arms: Sequence[str] = _VALID_ARMS,
    allow_extrapolation: bool = False,
) -> dict[str, Any]:
    """Live GPU same-configuration 5-arm retrieval + speed shootout (`B14`–`B25` hardened)."""
    if not torch.cuda.is_available():
        raise RuntimeError("Live HF shootout requires CUDA GPU (strict #666 hard rule — refusing CPU model eval!)")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    run_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    archs = list(getattr(hf_cfg, "architectures", []) or [])
    load_kw: dict[str, Any] = {
        "torch_dtype": run_dtype,
        "device_map": {"": 0},
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
    }
    if any("ConditionalGeneration" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kw)
    return run_same_config_shootout_on_model_v80(
        model,
        tokenizer,
        model_name=model_name,
        dev=dev,
        run_dtype=run_dtype,
        gpu_name=gpu_name,
        cc_str=f"{cc_major}.{cc_minor}",
        context_lengths=context_lengths,
        depths=depths,
        decoy_counts=decoy_counts,
        trials_per_cell=trials_per_cell,
        extra_page_budget=extra_page_budget,
        beam_width=beam_width,
        page_size=page_size,
        window_size=window_size,
        sink_tokens=sink_tokens,
        max_new_tokens=max_new_tokens,
        seed=seed,
        arms=arms,
        allow_extrapolation=allow_extrapolation,
        synthetic_verification_only=False,
    )


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Chord v8.0 GPU-Native Adaptive Query-Dependent Dyadic Retrieval & Same-Config Benchmark"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run synthetic mathematical & 4-dtype FakeCUDA audit")
    mode.add_argument("--smoke", action="store_true", help="Run miniature synthetic 5-arm smoke verification")
    mode.add_argument("--live-hf", type=str, default=None, help="Run live GPU 5-arm shootout on HF checkpoint")
    p.add_argument("--lengths", type=str, default=None)
    p.add_argument("--depths", type=str, default=None)
    p.add_argument("--decoys", type=str, default=None)
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--extra-pages", type=int, default=None)
    p.add_argument("--beam-width", type=int, default=None)
    p.add_argument("--page-size", type=int, default=None)
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--sink-tokens", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--allow-extrapolation", action="store_true", default=None)
    p.add_argument("--out", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)
    if args.self_test or args.smoke:
        bad_flags = [f"--{name.replace('_', '-')}" for name in _LIVE_ONLY_FLAGS if getattr(args, name) is not None]
        if bad_flags:
            parser.error(f"Live-only flag(s) {bad_flags} are not permitted with --self-test / --smoke (`B13`)")
        res = run_self_test_v80() if args.self_test else run_synthetic_smoke_v80()
    else:
        lengths_s = args.lengths if args.lengths is not None else "2048,8192,16384,32768,65536,131072"
        depths_s = args.depths if args.depths is not None else "0.05,0.25,0.50,0.75,0.95"
        decoys_s = args.decoys if args.decoys is not None else "0,8,64"
        res = run_live_hf_same_config_shootout_v80(
            args.live_hf,
            context_lengths=tuple(int(x.strip()) for x in lengths_s.split(",") if x.strip()),
            depths=tuple(float(x.strip()) for x in depths_s.split(",") if x.strip()),
            decoy_counts=tuple(int(x.strip()) for x in decoys_s.split(",") if x.strip()),
            trials_per_cell=args.trials if args.trials is not None else 2,
            extra_page_budget=args.extra_pages if args.extra_pages is not None else 8,
            beam_width=args.beam_width if args.beam_width is not None else 2,
            page_size=args.page_size if args.page_size is not None else 16,
            window_size=args.window_size if args.window_size is not None else 256,
            sink_tokens=args.sink_tokens if args.sink_tokens is not None else 4,
            max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 12,
            seed=args.seed if args.seed is not None else 20261219,
            allow_extrapolation=bool(args.allow_extrapolation),
        )
    text = json.dumps(res, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
