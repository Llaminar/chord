# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict recursive schema validation and loader for ``_lean_certified_specs.json``."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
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

SCHEMA_VERSION_V80 = "chord.v8_0.lean_certified_specs.v1"
DEFAULT_SPECS_FILENAME = "_lean_certified_specs.json"
DEFAULT_SPECS_PATH = DEFAULT_REPO_ROOT / "benchmarks" / "v7_0_transport" / DEFAULT_SPECS_FILENAME


def _validate_exact_keys_int(mapping: Any, name: str, required_keys: Sequence[str]) -> None:
    m = validate_mapping(mapping, name, non_empty=True)
    missing = [k for k in required_keys if k not in m]
    if missing:
        raise ValueError(f"{name} missing required keys: {missing}")
    for k, v in m.items():
        validate_int(v, f"{name}.{k}", min_val=0)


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


def _validate_d2h_iter2_section(dhi2: Mapping[str, Any]) -> None:
    _validate_exact_keys_int(
        dhi2.get("iter2_cache8_dhi16"),
        "dense_to_hybrid_iter2_ledgers.iter2_cache8_dhi16",
        (
            "affine_window_sum_44_w64",
            "bounded4_het_bytes",
            "adaptive_slots_4_512",
            "adaptive_512_4_1_bytes",
            "bounded6_mixed_cap_bytes",
            "bounded4_d18_beat_bytes",
            "d18_hybrid_cache_8192_bytes",
            "dense_8192_bytes",
            "bounded6_full_cap_bytes",
            "split12_ab1024_bytes",
            "split12_v2_het_bytes",
        ),
    )
    _validate_exact_keys_int(
        dhi2.get("iter2_cache128_dhi17"),
        "dense_to_hybrid_iter2_ledgers.iter2_cache128_dhi17",
        (
            "dense_131072_bytes",
            "bounded4_d18_beat_min_ratio",
            "bounded6_mixed_cap_min_ratio",
            "bounded4_het_min_ratio",
            "bounded6_full_cap_min_ratio",
            "split12_v2_het_min_ratio",
        ),
    )
    bundle = validate_mapping(
        dhi2.get("seven_arch_bundle_dhi14"),
        "dense_to_hybrid_iter2_ledgers.seven_arch_bundle_dhi14",
        non_empty=True,
    )
    validate_nonempty_str(bundle.get("bundle_predicate"), "seven_arch_bundle_dhi14.bundle_predicate")
    if not validate_bool(bundle.get("all_ready_verified"), "seven_arch_bundle_dhi14.all_ready_verified"):
        raise ValueError("seven_arch_bundle_dhi14.all_ready_verified must be True")
    if not validate_bool(bundle.get("qwen25_bridge_verified"), "seven_arch_bundle_dhi14.qwen25_bridge_verified"):
        raise ValueError("seven_arch_bundle_dhi14.qwen25_bridge_verified must be True")
    archs = bundle.get("seven_architectures")
    if (
        not isinstance(archs, list)
        or len(archs) != 7
        or not all(isinstance(x, str) and x for x in archs)
        or len(set(archs)) != 7
    ):
        raise ValueError("seven_arch_bundle_dhi14.seven_architectures must be 7 unique non-empty strings")


def _validate_vas_section(vas: Mapping[str, Any]) -> None:
    _validate_exact_keys_int(
        vas.get("qwen35_0p8b_vas09"),
        "vocab_allocation_sparse_ledgers.qwen35_0p8b_vas09",
        (
            "vocab_size",
            "hidden_size",
            "dense_total_params",
            "tied_vocab_params",
            "core_params",
            "ffn_group_params",
            "matched_budget_total_params",
            "arm_a_core_params",
            "arm_a_vocab_params",
            "arm_b_core_params",
            "arm_b_vocab_params",
            "arm_c_core_params",
            "arm_c_vocab_params",
            "arm_d_core_params",
            "arm_d_vocab_params",
            "lrs_csr_r384_bytes",
            "lrs_csr_r640_bytes",
            "lrs_hybrid_h32k_r256_bytes",
            "lrs_hybrid_h64k_r512_bytes",
        ),
    )
    _validate_exact_keys_int(
        vas.get("qwen35_4b_vas10"),
        "vocab_allocation_sparse_ledgers.qwen35_4b_vas10",
        (
            "vocab_size",
            "hidden_size",
            "dense_total_params",
            "iter5_q4a_total_params",
            "iter5_four_tier_vocab_params",
            "tied_vocab_params",
            "core_params",
            "ffn_group_params",
            "balanced_core_params",
            "balanced_vocab_params",
            "balanced_total_params",
            "full_vocab_core_params",
            "full_vocab_total_params",
            "lrs_csr_r1920_bytes",
        ),
    )
    bundle = validate_mapping(
        vas.get("seven_arch_bundle_vas07"),
        "vocab_allocation_sparse_ledgers.seven_arch_bundle_vas07",
        non_empty=True,
    )
    validate_nonempty_str(bundle.get("bundle_predicate"), "seven_arch_bundle_vas07.bundle_predicate")
    if not validate_bool(bundle.get("all_ready_verified"), "seven_arch_bundle_vas07.all_ready_verified"):
        raise ValueError("seven_arch_bundle_vas07.all_ready_verified must be True")
    if not validate_bool(bundle.get("qwen35_bridge_verified"), "seven_arch_bundle_vas07.qwen35_bridge_verified"):
        raise ValueError("seven_arch_bundle_vas07.qwen35_bridge_verified must be True")
    archs = bundle.get("seven_architectures")
    if (
        not isinstance(archs, list)
        or len(archs) != 7
        or not all(isinstance(x, str) and x for x in archs)
        or len(set(archs)) != 7
    ):
        raise ValueError("seven_arch_bundle_vas07.seven_architectures must be 7 unique non-empty strings")


_SEVEN_ARCH_NAMES: tuple[str, ...] = (
    "hubQwen3508B",
    "hubQwen354B",
    "hubQwen2505B",
    "hubNemoChonk95B",
    "hubDeepSeekV41",
    "hubQwen38Flash180B",
    "v80ParetoHubCanonical",
)
_DERIVED_LEDGER_INT_KEYS: tuple[str, ...] = (
    "lexicon_params",
    "backbone_params",
    "trainable_params",
    "external_table_bytes",
    "resident_table_bytes",
    "pinned_ram_bytes",
    "resident_weight_bytes",
    "active_weight_bytes",
    "optimizer_state_bytes",
    "recurrent_state_bytes",
    "kv_cache_bytes",
    "decode_kv_read_bytes",
    "decode_traffic_bytes",
    "prefill_ops",
    "decode_ops",
    "inference_mem_bytes",
    "train_mem_bytes",
    "roofline_ns",
)


def _validate_derived_ledger_executable_hub_section(dlex: Mapping[str, Any]) -> None:
    dl01 = validate_mapping(
        dlex.get("dl01_seven_spec_ledgers"),
        "derived_ledger_executable_hub_ledgers.dl01_seven_spec_ledgers",
        non_empty=True,
    )
    req_specs = (
        "v80ParetoHubCanonical",
        "ablateDenseAttn",
        "ablateDenseFFN",
        "ablateAdamW",
        "ablateRank1",
        "ablateNoRetrieval",
        "ablateTiedVocab",
    )
    missing_specs = [k for k in req_specs if k not in dl01]
    if missing_specs:
        raise ValueError(f"dl01_seven_spec_ledgers missing specs: {missing_specs}")
    for sname in req_specs:
        _validate_exact_keys_int(
            dl01.get(sname),
            f"dl01_seven_spec_ledgers.{sname}",
            ("lexicon_params", "core_params", "projection_base", "nt", "full_reads", "tree_banks", "fixed_ops"),
        )

    iso = validate_mapping(
        dlex.get("iso_storage_reinvestment"),
        "derived_ledger_executable_hub_ledgers.iso_storage_reinvestment",
        non_empty=True,
    )
    for fk in (
        "canonical_lexicon_params",
        "core_param_gain",
        "dense_ffn_param_delta_dl06",
        "invest_c_960_lexicon_params",
        "lexicon_param_gain",
        "reinvested_core_params",
        "reinvested_lexicon_params",
        "reinvested_nt",
    ):
        validate_int(iso.get(fk), f"iso_storage_reinvestment.{fk}", min_val=0)
    for bk in ("invest_c_960_ready", "reinvested_ready", "reinvested_tied"):
        if not validate_bool(iso.get(bk), f"iso_storage_reinvestment.{bk}"):
            raise ValueError(f"iso_storage_reinvestment.{bk} must be True")
    rtails = iso.get("reinvested_tails")
    if not isinstance(rtails, list) or len(rtails) != 4:
        raise ValueError("iso_storage_reinvestment.reinvested_tails must be a 4-element list")
    for idx, pair in enumerate(rtails):
        validate_int_list(pair, f"iso_storage_reinvestment.reinvested_tails[{idx}]", min_val=0, exact_len=2)

    wit = validate_mapping(
        dlex.get("executable_hub_witnesses"),
        "derived_ledger_executable_hub_ledgers.executable_hub_witnesses",
        non_empty=True,
    )
    for bk in ("core_theorems_verified", "all_59_theorems_verified"):
        if not validate_bool(wit.get(bk), f"executable_hub_witnesses.{bk}"):
            raise ValueError(f"executable_hub_witnesses.{bk} must be True")
    _validate_exact_keys_int(
        wit.get("ex12_complete_cancellation"),
        "executable_hub_witnesses.ex12_complete_cancellation",
        ("a_num", "a_den", "b_neg", "var_a", "var_b", "cov_neg", "joint_kl"),
    )
    _validate_exact_keys_int(
        wit.get("partial_cancellation"),
        "executable_hub_witnesses.partial_cancellation",
        (
            "a_num",
            "a_den",
            "b_neg_num",
            "b_neg_den",
            "var_a",
            "var_b_num",
            "var_b_den",
            "cov_neg_num",
            "cov_neg_den",
            "var_joint_num",
            "var_joint_den",
        ),
    )
    _validate_exact_keys_int(
        wit.get("provenance_strength_loss"),
        "executable_hub_witnesses.provenance_strength_loss",
        ("proved", "measured_hw", "sampled_eval", "analytical_estimate", "unavailable"),
    )
    tiny = validate_mapping(wit.get("tiny_spec"), "executable_hub_witnesses.tiny_spec", non_empty=True)
    for fk in ("d", "vocab", "banks", "draft", "ops_length"):
        validate_int(tiny.get(fk), f"executable_hub_witnesses.tiny_spec.{fk}", min_val=0)
    if not validate_bool(tiny.get("ready"), "executable_hub_witnesses.tiny_spec.ready"):
        raise ValueError("executable_hub_witnesses.tiny_spec.ready must be True")

    kref = validate_mapping(
        dlex.get("derived_ledger_kernel_reference"),
        "derived_ledger_executable_hub_ledgers.derived_ledger_kernel_reference",
        non_empty=True,
    )
    _validate_exact_keys_int(
        kref.get("canonical_t324_m2_resident_draft"),
        "derived_ledger_kernel_reference.canonical_t324_m2_resident_draft",
        _DERIVED_LEDGER_INT_KEYS,
    )
    for grp in ("probe_main_seven_arch", "probe_mtp_seven_arch"):
        tbl = validate_mapping(kref.get(grp), f"derived_ledger_kernel_reference.{grp}", non_empty=True)
        missing_a = [k for k in _SEVEN_ARCH_NAMES if k not in tbl]
        if missing_a:
            raise ValueError(f"derived_ledger_kernel_reference.{grp} missing architectures: {missing_a}")
        for aname in _SEVEN_ARCH_NAMES:
            _validate_exact_keys_int(
                tbl.get(aname), f"derived_ledger_kernel_reference.{grp}.{aname}", _DERIVED_LEDGER_INT_KEYS
            )


def _validate_dense_attention_bridge_section(dab: Mapping[str, Any]) -> None:
    acc = validate_mapping(
        dab.get("accounting_seven_arch_table"),
        "dense_attention_bridge_ledgers.accounting_seven_arch_table",
        non_empty=True,
    )
    missing_archs = [k for k in _SEVEN_ARCH_NAMES if k not in acc]
    if missing_archs:
        raise ValueError(f"accounting_seven_arch_table missing architectures: {missing_archs}")
    for aname in _SEVEN_ARCH_NAMES:
        _validate_exact_keys_int(
            acc.get(aname),
            f"accounting_seven_arch_table.{aname}",
            ("nt", "banks", "d", "node_bytes_d"),
        )

    axes = validate_mapping(
        dab.get("family_axes_seven_arch_table"),
        "dense_attention_bridge_ledgers.family_axes_seven_arch_table",
        non_empty=True,
    )
    missing_axes = [k for k in _SEVEN_ARCH_NAMES if k not in axes]
    if missing_axes:
        raise ValueError(f"family_axes_seven_arch_table missing architectures: {missing_axes}")
    for aname in _SEVEN_ARCH_NAMES:
        _validate_exact_keys_int(
            axes.get(aname),
            f"family_axes_seven_arch_table.{aname}",
            ("rails", "nt", "banks", "tables_count", "tied_flag", "head", "tail_tiers", "draft"),
        )

    _validate_exact_keys_int(
        dab.get("node_bytes_reference"),
        "dense_attention_bridge_ledgers.node_bytes_reference",
        ("d_0", "d_1", "d_64", "d_128", "d_256"),
    )

    bc = validate_mapping(
        dab.get("bridge_exact_constants"),
        "dense_attention_bridge_ledgers.bridge_exact_constants",
        non_empty=True,
    )
    for fk in (
        "rank_floor_num",
        "rank_floor_den",
        "gap_bound_denom",
        "minimax_half_denom",
        "fit_quad_denom",
        "certify_kl_gap_scale",
        "certify_kl_quad_denom",
        "wake_top_k_cap",
    ):
        validate_int(bc.get(fk), f"bridge_exact_constants.{fk}", min_val=1)
    for bk in (
        "all_81_theorems_verified",
        "all_ready_verified",
        "seven_hub_models_nonempty_verified",
        "shared_schedules_verified",
    ):
        if not validate_bool(bc.get(bk), f"bridge_exact_constants.{bk}"):
            raise ValueError(f"bridge_exact_constants.{bk} must be True")
    archs = bc.get("seven_architectures")
    if (
        not isinstance(archs, list)
        or len(archs) != 7
        or not all(isinstance(x, str) and x for x in archs)
        or len(set(archs)) != 7
    ):
        raise ValueError("bridge_exact_constants.seven_architectures must be 7 unique non-empty strings")


def _validate_bridge_tail_tightening_section(btt: Mapping[str, Any]) -> None:
    tbl = validate_mapping(
        btt.get("seven_arch_tail_bytes_table"),
        "bridge_tail_tightening_ledgers.seven_arch_tail_bytes_table",
        non_empty=True,
    )
    missing_archs = [k for k in _SEVEN_ARCH_NAMES if k not in tbl]
    if missing_archs:
        raise ValueError(f"seven_arch_tail_bytes_table missing architectures: {missing_archs}")
    for aname in _SEVEN_ARCH_NAMES:
        _validate_exact_keys_int(
            tbl.get(aname),
            f"seven_arch_tail_bytes_table.{aname}",
            (
                "banks",
                "d",
                "per_bank_base_fp32_4096",
                "per_bank_tight_fp16_4096_l2_m16",
                "base_fp32_bytes_4096",
                "tight_fp16_bytes_4096_l2_m16",
            ),
        )

    _validate_exact_keys_int(
        btt.get("tail_state_bytes_reference"),
        "bridge_tail_tightening_ledgers.tail_state_bytes_reference",
        (
            "cross_slots_4096_p16_l0",
            "cross_slots_4096_p16_l1",
            "cross_slots_4096_p16_l2",
            "d64_base_fp32_4096",
            "d64_tight_fp16_4096_l2_m16",
            "d128_base_fp32_4096",
            "d128_tight_fp16_4096_l2_m16",
        ),
    )

    tc = validate_mapping(
        btt.get("tail_exact_constants"),
        "bridge_tail_tightening_ledgers.tail_exact_constants",
        non_empty=True,
    )
    for fk in (
        "spike_numerator",
        "spike_head_dim",
        "spike_bound",
        "fp16_max",
        "rare_excess_half_lb",
        "rare_width",
        "rare_weighted_ub_ppb",
        "cross_ce_raw_peak",
        "cross_ce_h4_peak",
    ):
        validate_int(tc.get(fk), f"tail_exact_constants.{fk}", min_val=1)
    if not validate_bool(tc.get("all_54_theorems_verified"), "tail_exact_constants.all_54_theorems_verified"):
        raise ValueError("tail_exact_constants.all_54_theorems_verified must be True")
    archs = tc.get("seven_architectures")
    if (
        not isinstance(archs, list)
        or len(archs) != 7
        or not all(isinstance(x, str) and x for x in archs)
        or len(set(archs)) != 7
    ):
        raise ValueError("tail_exact_constants.seven_architectures must be 7 unique non-empty strings")


def _validate_decode_regime_optimization_section(dro: Mapping[str, Any]) -> None:
    tbl = validate_mapping(
        dro.get("seven_arch_decode_table"),
        "decode_regime_optimization_ledgers.seven_arch_decode_table",
        non_empty=True,
    )
    missing_archs = [k for k in _SEVEN_ARCH_NAMES if k not in tbl]
    if missing_archs:
        raise ValueError(f"seven_arch_decode_table missing architectures: {missing_archs}")
    for aname in _SEVEN_ARCH_NAMES:
        _validate_exact_keys_int(
            tbl.get(aname),
            f"seven_arch_decode_table.{aname}",
            ("d", "draft", "min_proj_saving_ns", "node_record_bytes_r1_b1"),
        )

    _validate_exact_keys_int(
        dro.get("qwen25_7b_l4_ledgers"),
        "decode_regime_optimization_ledgers.qwen25_7b_l4_ledgers",
        (
            "params_7b",
            "resident_weight_bytes",
            "unused_embed_bytes",
            "active_weight_bytes",
            "dense_kv_32k_bytes",
            "dense_active_total_bytes",
            "dense_floor_ns",
            "node_record_bytes_int4",
            "node_record_bytes_r4_b2",
            "resident_tree_bytes_int4",
            "smooth_slots_4_128",
            "consistent_attn_bytes_272",
            "consistent_attn_floor_ns_272",
            "consistent_attn_bytes_276",
            "consistent_attn_floor_ns_276",
            "full_head_draft_bytes",
            "qwen_gqa_blocks",
            "batch5_active_weight_bytes",
            "full_head_cycle_cap_bytes",
            "quarter_cycle_cap_bytes",
        ),
    )

    dc = validate_mapping(
        dro.get("decode_exact_constants"),
        "decode_regime_optimization_ledgers.decode_exact_constants",
        non_empty=True,
    )
    for fk in ("emission90_num", "emission90_den"):
        validate_int(dc.get(fk), f"decode_exact_constants.{fk}", min_val=1)
    for bk in (
        "all_149_theorems_verified",
        "h128_orth_and_spike_verified",
        "read_floors_verified",
        "seven_decode_bridge_verified",
    ):
        if not validate_bool(dc.get(bk), f"decode_exact_constants.{bk}"):
            raise ValueError(f"decode_exact_constants.{bk} must be True")
    archs = dc.get("seven_architectures")
    if (
        not isinstance(archs, list)
        or len(archs) != 7
        or not all(isinstance(x, str) and x for x in archs)
        or len(set(archs)) != 7
    ):
        raise ValueError("decode_exact_constants.seven_architectures must be 7 unique non-empty strings")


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
