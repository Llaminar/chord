# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict recursive schema validation and loader for ``_lean_certified_specs.json``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chord_v80.hub.json_strict import (
    loads_strict_rfc8259,
    validate_bool,
    validate_int,
    validate_int_list,
    validate_mapping,
    validate_nonempty_str,
)
from chord_v80.hub.provenance import DEFAULT_REPO_ROOT, verify_lean_source_hashes
from chord_v80.hub.specs_v80_policies import (
    FLEET_53_TO_62_REQUIRED_THEOREMS,
    M64_CANONICAL_POLICY_INTS,
    M64_REQUIRED_THEOREMS,
    M65_CANONICAL_POLICY_INTS,
    M65_REQUIRED_THEOREMS,
    M66_CANONICAL_POLICY_INTS,
    M66_REQUIRED_THEOREMS,
    M67_CANONICAL_POLICY_INTS,
    M67_REQUIRED_THEOREMS,
    M68_CANONICAL_POLICY_INTS,
    M68_REQUIRED_THEOREMS,
    M69_CANONICAL_POLICY_INTS,
    M69_REQUIRED_THEOREMS,
    M70_CANONICAL_POLICY_INTS,
    M70_REQUIRED_THEOREMS,
    M71_CANONICAL_POLICY_INTS,
    M71_REQUIRED_THEOREMS,
    M72_CANONICAL_POLICY_INTS,
    M72_REQUIRED_THEOREMS,
)
from chord_v80.hub.specs_v80_policies import (
    validate_attention_accuracy_scaling_law_section as _validate_attention_accuracy_scaling_law_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_bridge_tail_tightening_section as _validate_bridge_tail_tightening_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_d2h_iter2_section as _validate_d2h_iter2_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_decode_regime_optimization_section as _validate_decode_regime_optimization_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_dense_attention_bridge_section as _validate_dense_attention_bridge_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_derived_ledger_executable_hub_section as _validate_derived_ledger_executable_hub_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_exact_keys_int as _validate_exact_keys_int,
)
from chord_v80.hub.specs_v80_sections import (
    validate_native_mtp_kernel_section as _validate_native_mtp_kernel_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_prompt_subcircuit_mtp_section as _validate_prompt_subcircuit_mtp_section,
)
from chord_v80.hub.specs_v80_sections import (
    validate_vas_section as _validate_vas_section,
)

SCHEMA_VERSION_V80 = "chord.v8_0.lean_certified_specs.v1"
DEFAULT_SPECS_FILENAME = "_lean_certified_specs.json"
DEFAULT_SPECS_PATH = DEFAULT_REPO_ROOT / "benchmarks" / "v7_0_transport" / DEFAULT_SPECS_FILENAME


def validate_hub_entry_schema(entry: Any, name: str) -> None:
    d = validate_mapping(entry, name, non_empty=True)
    for k in (
        "rails",
        "d",
        "vocab",
        "banks",
        "head",
        "draft",
        "chunk",
        "nr",
        "nt",
        "state_bytes",
        "table_params",
        "fixed_ops",
        "private_ff_total",
        "private_ff_active",
        "ops_length",
    ):
        validate_int(d.get(k), f"{name}.{k}", min_val=0)
    for k in ("tied", "o6", "ready", "ranks_ok"):
        validate_bool(d.get(k), f"{name}.{k}")
    validate_int_list(d.get("shape"), f"{name}.shape", min_val=0, exact_len=4)
    tails = d.get("tails")
    if not isinstance(tails, list):
        raise ValueError(f"{name}.tails must be a list of [count, rank] pairs")
    for idx, pair in enumerate(tails):
        validate_int_list(pair, f"{name}.tails[{idx}]", min_val=0, exact_len=2)
    ops = d.get("ops")
    if not isinstance(ops, list) or len(ops) != d["ops_length"]:
        raise ValueError(f"{name}.ops must be a list of length {d['ops_length']}")
    for idx, op in enumerate(ops):
        opm = validate_mapping(op, f"{name}.ops[{idx}]", non_empty=True)
        kind = validate_nonempty_str(opm.get("kind"), f"{name}.ops[{idx}].kind")
        if kind == "delta":
            for fk in ("p", "heads", "dk", "dv"):
                validate_int(opm.get(fk), f"{name}.ops[{idx}].{fk}", min_val=0)
        elif kind == "readKV":
            validate_nonempty_str(opm.get("path"), f"{name}.ops[{idx}].path")
        elif kind == "feature":
            for fk in ("experts", "live", "shared", "latent", "width"):
                validate_int(opm.get(fk), f"{name}.ops[{idx}].{fk}", min_val=0)
            validate_bool(opm.get("square"), f"{name}.ops[{idx}].square")
        else:
            raise ValueError(f"{name}.ops[{idx}].kind unknown: {kind!r}")
    tables = d.get("tables")
    if not isinstance(tables, list):
        raise ValueError(f"{name}.tables must be a list")
    for idx, tb in enumerate(tables):
        tbm = validate_mapping(tb, f"{name}.tables[{idx}]", non_empty=True)
        for fk in ("layer", "rows", "width", "shards", "hot"):
            validate_int(tbm.get(fk), f"{name}.tables[{idx}].{fk}", min_val=0)


def _validate_ooc_section(ooc: Mapping[str, Any]) -> None:
    _validate_exact_keys_int(
        ooc.get("capacities"),
        "ooc_ledgers.capacities",
        ("gib", "gpu_cap_bytes", "ram_cap_bytes", "disk_cap_bytes", "combined_cap_bytes"),
    )
    _validate_exact_keys_int(
        ooc.get("l4_ridge_ceilings_ooc43"),
        "ooc_ledgers.l4_ridge_ceilings_ooc43",
        ("bw_1_gbs", "bw_5_gbs", "bw_16_gbs", "bw_32_gbs"),
    )
    _validate_exact_keys_int(
        ooc.get("cross_lane_ooc42"),
        "ooc_ledgers.cross_lane_ooc42",
        (
            "combined_three_tier_cap_bytes",
            "dense_fisher_fp64_4096_5120_bytes",
            "nemochonk_quantized_storage_bytes",
            "qwen38_bf16_plus_35_f64",
            "deepseek_engram_params",
            "deepseek_moe_params",
            "deepseek_four_bank_memory_1m_384",
            "deepseek_vocab_bf16_bytes",
        ),
    )
    _validate_exact_keys_int(
        ooc.get("reference_witnesses"),
        "ooc_ledgers.reference_witnesses",
        (
            "ooc05_reads_10_1_4",
            "ooc18_nonuniform_makespan",
            "ooc63_input_backpressure_run",
            "ooc63_input_backpressure_run2",
            "ooc63_output_backpressure_run",
            "ooc63_output_backpressure_run2",
        ),
    )
    models = validate_mapping(ooc.get("models"), "ooc_ledgers.models", non_empty=True)
    for mname, mval in models.items():
        mm = validate_mapping(mval, f"ooc_ledgers.models.{mname}", non_empty=True)
        validate_nonempty_str(mm.get("theorem"), f"ooc_ledgers.models.{mname}.theorem")
        for fk in (
            "exact_params",
            "bf16_w_in_bytes",
            "two_x_w_in_bytes",
            "disk_free_bytes",
            "disk_deficit_bytes",
            "slot_p_bytes",
            "pinned_ram_bytes",
            "host_res_bytes",
            "peak_gpu_bytes",
            "host_cache_cap_bytes",
            "two_pass_ssd_reads_bytes",
            "hidden_dim",
            "rails",
        ):
            validate_int(mm.get(fk), f"ooc_ledgers.models.{mname}.{fk}", min_val=0)
        for bk in ("fits_l4_vram", "fits_colab_ram", "fits_colab_235gib_raw"):
            validate_bool(mm.get(bk), f"ooc_ledgers.models.{mname}.{bk}")
        validate_int_list(mm.get("tile_bytes"), f"ooc_ledgers.models.{mname}.tile_bytes", min_val=0, exact_len=5)
        validate_int_list(mm.get("record"), f"ooc_ledgers.models.{mname}.record", min_val=0, exact_len=10)
        for opt_k in ("dense_block_bytes", "ffn_2pass_bytes"):
            if opt_k in mm:
                validate_int(mm[opt_k], f"ooc_ledgers.models.{mname}.{opt_k}", min_val=0)


def _validate_adaptive_section(ar: Mapping[str, Any]) -> None:
    _validate_exact_keys_int(
        ar.get("canonical_constants"),
        "adaptive_retrieval_specs.canonical_constants",
        ("page_size", "window_size", "sink_tokens", "default_beam_width", "default_extra_page_budget"),
    )
    _validate_exact_keys_int(
        ar.get("subquadratic_G_witnesses"),
        "adaptive_retrieval_specs.subquadratic_G_witnesses",
        ("G_2048", "G_8192", "G_32768", "G_65536"),
    )
    q_vecs = ar.get("quota_reference_vectors")
    if not isinstance(q_vecs, list) or not q_vecs:
        raise ValueError("adaptive_retrieval_specs.quota_reference_vectors must be a non-empty list")
    for idx, item in enumerate(q_vecs):
        im = validate_mapping(item, f"quota_reference_vectors[{idx}]", non_empty=True)
        validate_int(im.get("extra_page_budget"), f"quota_reference_vectors[{idx}].extra_page_budget", min_val=0)
        validate_int(im.get("beam_width"), f"quota_reference_vectors[{idx}].beam_width", min_val=0)
        validate_int_list(
            im.get("quotas_j0_to_j11"),
            f"quota_reference_vectors[{idx}].quotas_j0_to_j11",
            min_val=0,
            exact_len=12,
        )

    sc_vecs = ar.get("split_cap_reference_vectors")
    if not isinstance(sc_vecs, list) or not sc_vecs:
        raise ValueError("adaptive_retrieval_specs.split_cap_reference_vectors must be a non-empty list")
    for idx, item in enumerate(sc_vecs):
        _validate_exact_keys_int(
            item,
            f"split_cap_reference_vectors[{idx}]",
            ("n_pages", "levels", "split_cap_B4_b2", "split_cap_B8_b2", "split_cap_B16_b2", "split_cap_B64_b2"),
        )

    lay_vecs = ar.get("layout_reference_vectors")
    if not isinstance(lay_vecs, list) or not lay_vecs:
        raise ValueError("adaptive_retrieval_specs.layout_reference_vectors must be a non-empty list")
    lay_scalar_keys = (
        "seqlen", "page_size", "window_size", "sink_tokens", "extra_page_budget", "beam_width",
        "n_pages_max", "n_levels", "levels_log_bound", "total_slots", "split_cap", "full_quota_opens",
        "lean_pages", "lean_depth", "lean_nodes", "lean_G", "lean_slots_remote", "lean_row_units",
    )
    lay_list_keys = ("level_widths", "level_caps", "level_offsets", "level_quotas", "avail_per_level")
    for idx, item in enumerate(lay_vecs):
        im = validate_mapping(item, f"layout_reference_vectors[{idx}]", non_empty=True)
        for sk in lay_scalar_keys:
            validate_int(im.get(sk), f"layout_reference_vectors[{idx}].{sk}", min_val=0)
        n_lvls = im["n_levels"]
        for lk in lay_list_keys:
            validate_int_list(im.get(lk), f"layout_reference_vectors[{idx}].{lk}", min_val=0, exact_len=n_lvls)


def validate_specs_schema(data: Mapping[str, Any]) -> None:
    """Recursively validate ALL exported sections, required keys, and scalar/vector types."""
    validate_nonempty_str(data.get("lean_version"), "lean_version")
    if not validate_bool(data.get("provenance_traces_verified"), "provenance_traces_verified"):
        raise ValueError("Lean certified specs has provenance_traces_verified=False")
    mod_count = validate_int(data.get("module_count"), "module_count", min_val=1)
    validate_int(data.get("declared_constants_count"), "declared_constants_count", min_val=1)

    mods = data.get("chord_modules")
    if not isinstance(mods, list) or len(mods) != mod_count or not all(isinstance(x, str) and x for x in mods):
        raise ValueError("chord_modules must be a list of non-empty strings matching module_count")
    if mods != sorted(set(mods)):
        raise ValueError("chord_modules must be strictly sorted and duplicate-free")

    hashes = validate_mapping(data.get("chord_file_sha256"), "chord_file_sha256", non_empty=True)
    for rel_path, digest in hashes.items():
        if not isinstance(rel_path, str) or (
            rel_path != "Chord.lean" and not (rel_path.startswith("Chord/") and rel_path.endswith(".lean"))
        ):
            raise ValueError(f"chord_file_sha256 invalid relative key: {rel_path!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"chord_file_sha256[{rel_path!r}] must be 64-char lowercase hex, got {digest!r}")
    expected_mods = sorted(
        f"Chord.{rel.removeprefix('Chord/').removesuffix('.lean')}" for rel in hashes if rel != "Chord.lean"
    )
    if "Chord.lean" not in hashes or mods != expected_mods:
        raise ValueError("chord_modules must match chord_file_sha256 Chord/*.lean keys exactly")

    for decl_key in ("declared_theorems", "declared_definitions"):
        decls = data.get(decl_key)
        if not isinstance(decls, list) or not decls or not all(isinstance(x, str) and x for x in decls):
            raise ValueError(f"{decl_key} must be a non-empty list of non-empty strings")
        if decls != sorted(set(decls)):
            raise ValueError(f"{decl_key} must be strictly sorted and duplicate-free")

    hs = validate_mapping(data.get("hub_specs"), "hub_specs", non_empty=True)
    for sub in ("canonical", "ablations"):
        group = validate_mapping(hs.get(sub), f"hub_specs.{sub}", non_empty=True)
        for hk, hv in group.items():
            validate_hub_entry_schema(hv, f"hub_specs.{sub}.{hk}")
    _validate_exact_keys_int(
        hs.get("family_bridges"),
        "hub_specs.family_bridges",
        (
            "q35_4b_teacher",
            "q35_4b_cand_4a",
            "q35_0p8b_teacher",
            "q25_0p5b",
            "nemo_total",
            "nemo_active",
            "flash_total",
            "flash_active",
        ),
    )
    cow = validate_mapping(hs.get("canonical_ops_witness"), "hub_specs.canonical_ops_witness", non_empty=True)
    for fk in (
        "prefill_log_coeff", "prefill_base_coeff", "fixed_ops_canonical",
        "decode_log_coeff", "decode_base_coeff", "crossover_context_pow2_16",
    ):
        validate_int(cow.get(fk), f"hub_specs.canonical_ops_witness.{fk}", min_val=0)
    tiers4 = cow.get("canonical_tiers4")
    if not isinstance(tiers4, list) or len(tiers4) != 4:
        raise ValueError("hub_specs.canonical_ops_witness.canonical_tiers4 must be a 4-element list")
    for idx, pair in enumerate(tiers4):
        validate_int_list(pair, f"canonical_ops_witness.canonical_tiers4[{idx}]", min_val=0, exact_len=2)

    _validate_ooc_section(validate_mapping(data.get("ooc_ledgers"), "ooc_ledgers", non_empty=True))

    fl = validate_mapping(data.get("five_lane_ledgers"), "five_lane_ledgers", non_empty=True)
    _validate_exact_keys_int(
        fl.get("qwen35_budget08"),
        "five_lane_ledgers.qwen35_budget08",
        ("teacher_total", "cap_80pct", "cand_a_vocab", "cand_a_total", "slack", "earlier_flagship", "two_tier_20pct"),
    )
    _validate_exact_keys_int(
        fl.get("qwen35_budget4"),
        "five_lane_ledgers.qwen35_budget4",
        ("teacher_total", "cap_80pct", "four_tier_vocab", "cand_4a_total", "cand_4b_total", "slack"),
    )
    _validate_exact_keys_int(
        fl.get("qwen25_dense"),
        "five_lane_ledgers.qwen25_dense",
        (
            "params_0p5b", "params_1p5b", "params_3b", "params_7b", "tier_cost_0p5b",
            "parity_411m", "above_80pct_104_groups", "cut_20pct_395m",
            "cache_8192_dense_bytes", "cache_8192_d18_live_bytes", "cache_8192_pages",
            "cache_8192_nodes", "cache_8192_G", "delta_bytes_w32", "delta_bytes_w26",
        ),
    )
    _validate_exact_keys_int(
        fl.get("nemochonk_nano"),
        "five_lane_ledgers.nemochonk_nano",
        ("text_total_512", "text_active_10", "quantized_storage_bytes", "full_model_total"),
    )
    _validate_exact_keys_int(
        fl.get("deepseek_v41"),
        "five_lane_ledgers.deepseek_v41",
        ("nominal_total_b", "nominal_encoder_b", "nominal_decoder_b", "engram_params", "four_bank_memory_1m_384"),
    )
    _validate_exact_keys_int(
        fl.get("qwen38_flash_next"),
        "five_lane_ledgers.qwen38_flash_next",
        ("total_params", "active_params"),
    )

    mv = validate_mapping(data.get("minimax_vocab_ledgers"), "minimax_vocab_ledgers", non_empty=True)
    _validate_exact_keys_int(
        mv.get("qwen35_0p8b_mv44"),
        "minimax_vocab_ledgers.qwen35_0p8b_mv44",
        (
            "vocab_size", "hidden_size", "teacher_vocab_params", "teacher_core_params",
            "teacher_total_params", "cap_80pct_params", "cand_a_vocab_params",
            "cand_a_core_params", "cand_a_total_params", "cand_a_cut_params",
        ),
    )
    mv45 = validate_mapping(
        mv.get("qwen35_0p8b_m1_m2_mv45_mv46"),
        "minimax_vocab_ledgers.qwen35_0p8b_m1_m2_mv45_mv46",
        non_empty=True,
    )
    mv45_lists = ("cluster_sizes", "head_sizes", "tail_sizes", "m1_tied_ranks", "m2_tied_ranks")
    mv45_scalars = (
        "head_total", "tail_total", "m1_sum_tied_ranks", "m1_vocab_params", "m1_total_params",
        "m2_sum_tied_ranks", "m2_residual_rank_per_cluster", "m2_residual_params",
        "m2_vocab_params", "m2_total_params", "vocab_savings_vs_cand_a",
        "max_pooled_rank_no_bias", "max_pooled_rank_with_bias",
        "illustration_200k_multi_params", "illustration_200k_pooled_params", "illustration_200k_pooled_rank_cap",
    )
    for lk in mv45_lists:
        validate_int_list(mv45.get(lk), f"qwen35_0p8b_m1_m2_mv45_mv46.{lk}", min_val=0, exact_len=6)
    for sk in mv45_scalars:
        validate_int(mv45.get(sk), f"qwen35_0p8b_m1_m2_mv45_mv46.{sk}", min_val=0)

    _validate_adaptive_section(
        validate_mapping(data.get("adaptive_retrieval_specs"), "adaptive_retrieval_specs", non_empty=True)
    )
    _validate_d2h_iter2_section(
        validate_mapping(
            data.get("dense_to_hybrid_iter2_ledgers"),
            "dense_to_hybrid_iter2_ledgers",
            non_empty=True,
        )
    )
    _validate_vas_section(
        validate_mapping(
            data.get("vocab_allocation_sparse_ledgers"),
            "vocab_allocation_sparse_ledgers",
            non_empty=True,
        )
    )
    _validate_derived_ledger_executable_hub_section(
        validate_mapping(
            data.get("derived_ledger_executable_hub_ledgers"),
            "derived_ledger_executable_hub_ledgers",
            non_empty=True,
        )
    )
    _validate_dense_attention_bridge_section(
        validate_mapping(
            data.get("dense_attention_bridge_ledgers"),
            "dense_attention_bridge_ledgers",
            non_empty=True,
        )
    )
    _validate_bridge_tail_tightening_section(
        validate_mapping(
            data.get("bridge_tail_tightening_ledgers"),
            "bridge_tail_tightening_ledgers",
            non_empty=True,
        )
    )
    _validate_decode_regime_optimization_section(
        validate_mapping(
            data.get("decode_regime_optimization_ledgers"),
            "decode_regime_optimization_ledgers",
            non_empty=True,
        )
    )
    _validate_prompt_subcircuit_mtp_section(
        validate_mapping(
            data.get("prompt_subcircuit_mtp_ledgers"),
            "prompt_subcircuit_mtp_ledgers",
            non_empty=True,
        )
    )
    _validate_native_mtp_kernel_section(
        validate_mapping(
            data.get("native_mtp_kernel_ledgers"),
            "native_mtp_kernel_ledgers",
            non_empty=True,
        )
    )
    aasl = validate_mapping(
        data.get("attention_accuracy_scaling_law_ledgers"),
        "attention_accuracy_scaling_law_ledgers",
        non_empty=True,
    )
    _validate_attention_accuracy_scaling_law_section(aasl)
    decl_thm_set = frozenset(data["declared_theorems"])
    decl_def_set = frozenset(data["declared_definitions"])
    mod_set = frozenset(mods)
    for mod_label, mod_name, policy_def, req_thms, spec_key, exp_ints in (
        (
            "#64",
            "Chord.RoPEEnvelopeAndTiltGainCertV80",
            "Chord.V80.RoPEEnvelopeAndTiltCert.policyTuple64",
            M64_REQUIRED_THEOREMS,
            "rope_envelope_tilt_m64_spec",
            M64_CANONICAL_POLICY_INTS,
        ),
        (
            "#65",
            "Chord.ZeroShotDenseToMoEKLDV80",
            "Chord.V80.ZeroShotDenseToMoEKLD.policyTuple65",
            M65_REQUIRED_THEOREMS,
            "zero_shot_dense_to_moe_m65_spec",
            M65_CANONICAL_POLICY_INTS,
        ),
        (
            "#66",
            "Chord.HorizonParityAndEnvelopeCertV80",
            "Chord.V80.HorizonParity.policyTuple66",
            M66_REQUIRED_THEOREMS,
            "horizon_parity_m66_spec",
            M66_CANONICAL_POLICY_INTS,
        ),
        (
            "#67",
            "Chord.RoPEPhaseInvariantRetrievalV80",
            "Chord.V80.RoPEPhaseInvariantRetrieval.policyTuple67",
            M67_REQUIRED_THEOREMS,
            "rope_phase_invariant_m67_spec",
            M67_CANONICAL_POLICY_INTS,
        ),
        (
            "#68",
            "Chord.RetrievalBudgetAndTailCertV80",
            "Chord.V80.RetrievalBudgetAndTailCert.policyTuple68",
            M68_REQUIRED_THEOREMS,
            "retrieval_budget_tail_m68_spec",
            M68_CANONICAL_POLICY_INTS,
        ),
        (
            "#69",
            "Chord.UniversalHubCalibrationV80",
            "Chord.V80.UniversalHubCalibration.policyTuple69",
            M69_REQUIRED_THEOREMS,
            "universal_hub_calibration_m69_spec",
            M69_CANONICAL_POLICY_INTS,
        ),
        (
            "#70",
            "Chord.AutoregressiveTerminationStabilityV80",
            "Chord.V80.AutoregressiveTerminationStability.policyTuple70",
            M70_REQUIRED_THEOREMS,
            "autoregressive_termination_m70_spec",
            M70_CANONICAL_POLICY_INTS,
        ),
        (
            "#71",
            "Chord.AnisotropicOutlierEnvelopeV80",
            "Chord.V80.AnisotropicOutlierEnvelope.policyTuple71",
            M71_REQUIRED_THEOREMS,
            "anisotropic_outlier_envelope_m71_spec",
            M71_CANONICAL_POLICY_INTS,
        ),
        (
            "#72",
            "Chord.LayerSensitivityProtectionV80",
            "Chord.V80.LayerSensitivityProtection.policyTuple72",
            M72_REQUIRED_THEOREMS,
            "layer_sensitivity_protection_m72_spec",
            M72_CANONICAL_POLICY_INTS,
        ),
    ):
        if mod_name not in mod_set:
            raise ValueError(f"chord_modules missing required Module {mod_label} entry: {mod_name!r}")
        if policy_def not in decl_def_set:
            raise ValueError(f"declared_definitions missing required Module {mod_label} definition: {policy_def!r}")
        missing = [t for t in req_thms if t not in decl_thm_set]
        if missing:
            raise ValueError(f"declared_theorems missing required Module {mod_label} theorems: {missing}")
        spec_map = aasl[spec_key]
        for pk, expected_val in exp_ints.items():
            if spec_map[pk] != expected_val:
                raise ValueError(f"{spec_key}.{pk} expected {expected_val}, got {spec_map[pk]!r}")
    for sec_key, thm_keys in (
        (
            "rule6_optimal_head_budget_spec",
            ("optimal_head_budget_theorem", "stochastic_allocation_theorem", "power_budget_iff_theorem"),
        ),
        ("wide_cell_variance_cert_m63_spec", ("master_theorem", "zero_slack_theorem", "policy_coupling_theorem")),
    ):
        sec = aasl[sec_key]
        for tk in thm_keys:
            if sec[tk] not in decl_thm_set:
                raise ValueError(f"declared_theorems missing {sec_key}.{tk}: {sec[tk]!r}")
    missing_fleet = [t for t in FLEET_53_TO_62_REQUIRED_THEOREMS if t not in decl_thm_set]
    if missing_fleet:
        raise ValueError(f"declared_theorems missing required fleet #53-#62 theorems: {missing_fleet}")


def load_lean_certified_specs(
    specs_path: str | Path | None = None,
    *,
    verify_hashes: bool = True,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and strictly validate ``benchmarks/v7_0_transport/_lean_certified_specs.json``."""
    validate_bool(verify_hashes, "verify_hashes")
    path = Path(specs_path).resolve() if specs_path is not None else DEFAULT_SPECS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Lean certified specs file not found: {path}")

    data = loads_strict_rfc8259(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Lean certified specs root must be a JSON object, got {type(data).__name__}")
    if data.get("schema_version") != SCHEMA_VERSION_V80:
        raise ValueError(f"Unsupported Lean specs schema_version {data.get('schema_version')!r}")

    validate_specs_schema(data)
    if verify_hashes:
        verify_lean_source_hashes(data, repo_root=repo_root)
    return data
