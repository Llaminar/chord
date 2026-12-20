# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 GPU-Native Adaptive Query-Dependent Dyadic Retrieval package."""

from __future__ import annotations

from chord_v80.adaptive_retrieval.baselines import (  # noqa: F401
    _dense_causal_attention_tiled_v80,
    _fixed_or_beam_baseline_attention_v80,
)
from chord_v80.adaptive_retrieval.config import (  # noqa: F401
    _MAX_SAFE_INT_CFG,
    _MAX_SEED_INT,
    _VALID_ARMS,
    V70_DIR,
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    _import_eval_suite_v73,
    _is_fake_mode_active,
    _validate_bool_strict,
    _validate_int_strict,
    _validate_seed_strict,
    compute_adaptive_tree_layout_v80,
    compute_exact_p95_from_histogram_v80,
)
from chord_v80.adaptive_retrieval.decode_cache import AdaptiveDyadicDecodeCacheV80  # noqa: F401
from chord_v80.adaptive_retrieval.decode_carry import close_carry_chain_batched_v80  # noqa: F401
from chord_v80.adaptive_retrieval.decode_step import decode_step_body_v80  # noqa: F401
from chord_v80.adaptive_retrieval.fixed_beam_tree import (  # noqa: F401
    FixedBeamTreeV80,
    _build_fixed_beam_tree_v80,
    _select_v73_k_prom_exact,
)
from chord_v80.adaptive_retrieval.hf_patch import (  # noqa: F401
    patch_hf_model_adaptive_dyadic_v80,
    unpatch_hf_model_v80,
)
from chord_v80.adaptive_retrieval.hf_utils import (  # noqa: F401
    _chord_v80_compact_mask_pre_hook,
    _create_device_safe_hf_cache,
    _detect_rotary_dim_from_config,
    _extract_key_valid_mask_from_attn_mask,
    _forward_last_logit_only,
    _get_hf_cache_seq_len,
    _get_hf_decoder_layers,
    _get_hf_text_model,
    _hf_cache_kwarg_name,
    _infer_attn_head_geometry,
    _invalidate_stats_for_prefix_mismatch,
    _Qwen35PureLinearAttnWrapperV80,
    _remove_compact_mask_hook,
    _summarize_stats_host,
)
from chord_v80.adaptive_retrieval.hf_wrapper import AdaptiveDyadicHFAttentionWrapperV80  # noqa: F401
from chord_v80.adaptive_retrieval.numerics import (  # noqa: F401
    _DOC_RUN_PROVENANCE,
    _build_default_dir_bank_device,
    _lookup_doc_run_provenance,
    _no_autocast_ctx,
    _record_doc_run_provenance,
    _rotary_pair_norms_ub,
    _rounding_consts,
    _safe_l2_norm_ub,
    _tensor_matches_sig,
    _tensor_sig,
    _tensor_version_safe,
    _validate_layout_coverage_v80,
    _validate_qkv_shapes,
    compute_doc_runs_device_v80,
)
from chord_v80.adaptive_retrieval.oracle import adaptive_best_first_diagnostic_oracle_v80  # noqa: F401
from chord_v80.adaptive_retrieval.prefill import (  # noqa: F401
    _adaptive_dyadic_attention_body_v80,
    adaptive_dyadic_attention_v80,
)
from chord_v80.adaptive_retrieval.probes import (  # noqa: F401
    _FILLER_SENTENCES_V80,
    _MAX_UNIQUE_DECOYS_V80,
    RetrievalProbeV80,
    _sample_unique_vault_records,
    generate_multidepth_distractor_probes_v80,
    score_complete_answer_v80,
)
from chord_v80.adaptive_retrieval.scoring import (  # noqa: F401
    _compute_static_dyadic_roots_for_chunk,
    _exact_dot_and_lb,
    _gather_kv_node_scalar,
    _gather_kv_node_vec,
    _online_softmax_merge,
    score_envelopes_device_v80,
    stable_select_topw_device_v80,
)
from chord_v80.adaptive_retrieval.shootout import run_same_config_shootout_on_model_v80  # noqa: F401
from chord_v80.adaptive_retrieval.tree import (  # noqa: F401
    AdaptiveEnvelopeTreeV80,
    _validate_external_tree_v80,
    build_adaptive_envelope_tree_v80,
)
from chord_v80.adaptive_retrieval.triton_adaptive_kernels import (  # noqa: F401
    CUDAGraphDecodeCacheV80,
    can_use_triton_adaptive_cuda,
    run_triton_adaptive_decode_step_v80,
    run_triton_adaptive_envelope_attn_v80,
)
from chord_v80.adaptive_retrieval.triton_fixed_beam_kernels import (  # noqa: F401
    can_use_triton_fixed_beam_cuda,
    run_triton_fixed_beam_attn_v80,
    run_triton_fixed_beam_decode_step_v80,
)

__all__ = [
    "AdaptiveAttentionStatsV80",
    "AdaptiveDyadicConfigV80",
    "AdaptiveDyadicDecodeCacheV80",
    "AdaptiveDyadicHFAttentionWrapperV80",
    "AdaptiveEnvelopeTreeV80",
    "AdaptiveTreeLayoutV80",
    "CUDAGraphDecodeCacheV80",
    "FixedBeamTreeV80",
    "RetrievalProbeV80",
    "V70_DIR",
    "adaptive_best_first_diagnostic_oracle_v80",
    "adaptive_dyadic_attention_v80",
    "build_adaptive_envelope_tree_v80",
    "can_use_triton_adaptive_cuda",
    "can_use_triton_fixed_beam_cuda",
    "close_carry_chain_batched_v80",
    "compute_adaptive_tree_layout_v80",
    "compute_doc_runs_device_v80",
    "compute_exact_p95_from_histogram_v80",
    "decode_step_body_v80",
    "generate_multidepth_distractor_probes_v80",
    "patch_hf_model_adaptive_dyadic_v80",
    "run_same_config_shootout_on_model_v80",
    "run_triton_adaptive_decode_step_v80",
    "run_triton_adaptive_envelope_attn_v80",
    "run_triton_fixed_beam_attn_v80",
    "run_triton_fixed_beam_decode_step_v80",
    "score_complete_answer_v80",
    "score_envelopes_device_v80",
    "stable_select_topw_device_v80",
    "unpatch_hf_model_v80",
]
