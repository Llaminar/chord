# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Modular Chord v8.0 real multi-token cross-architecture code skill porting package."""

from __future__ import annotations

from chord_v80.skill_porting.backbone import (
    _select_endpoint_index_device,
    capture_endpoint_layer_and_event_tensors_v73,
    forward_backbone_hidden_v73,
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    get_lm_head_weights_v73,
    match_relative_layer_indices_v73,
    unwrap_causal_backbone_v73,
)
from chord_v80.skill_porting.bijection import (
    _extract_unique_decoded_utf8_map,
    build_shared_vocab_bijection_v73,
)
from chord_v80.skill_porting.chunked_eval import (
    chunked_greedy_next_token_v73,
    evaluate_full_vocab_ppl_v73,
    greedy_decode_chunked_v73,
)
from chord_v80.skill_porting.config import (
    _MAX_VALID_SEED,
    _PYTHON_PRIORITY_STRINGS,
    REAL_CODE_SKILL_PORT_SCHEMA_V73,
    RealCodePortConfigV73,
    _build_live_dataset_provenance,
    _select_live_cuda_dtype,
    _ur12_tolerance_for_dtype,
    load_v73_transport_deps,
)
from chord_v80.skill_porting.mbpp_sandbox import (
    _apply_sandbox_rlimits,
    _should_stop_mbpp_generation,
    evaluate_mbpp_functional_v73,
    extract_python_completion_v73,
    run_python_unittest_sandboxed_v73,
    summarize_problem_flips_v73,
)
from chord_v80.skill_porting.pipeline import (
    build_cli_parser_v73,
    parse_and_validate_cli_v73,
    run_real_code_port_pipeline_v73,
)
from chord_v80.skill_porting.prompts import (
    _extract_signature_header_only,
    _format_mbpp_prompt,
    _normalize_mbpp_test_setup,
    _pack_token_batches,
    _slice_code_prefixes,
    _slice_prose_prefixes,
    _tokenize_prompt_list,
    _tokenize_prompt_pair_aligned,
)
from chord_v80.skill_porting.stage1_ffn import (
    export_stage1_ffn_report_v73,
    graft_multilayer_ffn_protected_v73,
)
from chord_v80.skill_porting.stage2_adapter import (
    export_large_k_adapter_metrics_v73,
    fit_large_k_shared_code_adapter_v73,
)
from chord_v80.skill_porting.subspace import (
    _device_orthonormalize_columns_jacobi,
    _device_top_r_right_directions,
)

__all__ = [
    "REAL_CODE_SKILL_PORT_SCHEMA_V73",
    "RealCodePortConfigV73",
    "_MAX_VALID_SEED",
    "_PYTHON_PRIORITY_STRINGS",
    "_apply_sandbox_rlimits",
    "_build_live_dataset_provenance",
    "_device_orthonormalize_columns_jacobi",
    "_device_top_r_right_directions",
    "_extract_signature_header_only",
    "_extract_unique_decoded_utf8_map",
    "_format_mbpp_prompt",
    "_normalize_mbpp_test_setup",
    "_pack_token_batches",
    "_select_endpoint_index_device",
    "_select_live_cuda_dtype",
    "_should_stop_mbpp_generation",
    "_slice_code_prefixes",
    "_slice_prose_prefixes",
    "_tokenize_prompt_list",
    "_tokenize_prompt_pair_aligned",
    "_ur12_tolerance_for_dtype",
    "build_cli_parser_v73",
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
    "load_v73_transport_deps",
    "match_relative_layer_indices_v73",
    "parse_and_validate_cli_v73",
    "run_python_unittest_sandboxed_v73",
    "run_real_code_port_pipeline_v73",
    "summarize_problem_flips_v73",
    "unwrap_causal_backbone_v73",
]
