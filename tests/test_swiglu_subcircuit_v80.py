# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive verification & regression suite for ``chord_v80.swiglu_subcircuit``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.hub.run_provenance import validate_run_provenance_v80
from chord_v80.numerics.jacobi import jacobi_svd_f64
from chord_v80.swiglu_subcircuit import (
    CAPABILITY_TIERS_V80,
    PAIRED_WORLD_ARMS_V80,
    PARTITION_STRATEGIES_V80,
    QWEN25_7B_BF16_CHECKPOINT_BYTES,
    QWEN25_7B_D_FF,
    QWEN25_7B_D_MODEL,
    QWEN25_7B_N_LAYERS,
    QWEN25_7B_WHOLE_MODEL_BUDGETS,
    ROUTER_MODES_V80,
    SWIGLU_SUBCIRCUIT_SCHEMA_V80,
    AdditiveResidualMoELayerV80,
    MiniSwiGLUGqaModelV80,
    PackedLowRankAllSwiGLUV80,
    PackedLowRankDownSwiGLUV80,
    PackedWidthSwiGLUV80,
    StratifiedItemV80,
    build_background_features_v80,
    build_balanced_expert_partition_v80,
    build_locked_3way_tier_splits_v80,
    build_matched_support_strata_v80,
    build_paired_world_controls_v80,
    build_random_matched_span_v80,
    coarsen_nested_partition_v80,
    collect_shared_swiglu_stats_v80,
    compute_exact_whole_model_width_plan_v80,
    compute_expert_union_stats_v80,
    compute_gauge_invariant_neuron_features_v80,
    compute_kronecker_separability_gap_v80,
    compute_mask_consistent_router_targets_v80,
    compute_matched_width_and_down_rank_v80,
    compute_moe_bandwidth_ledger_v80,
    compute_passive_spectral_observables_v80,
    compute_problem_normalized_weights_v80,
    compute_signed_bridge_interaction_v80,
    estimate_collector_bytes_v80,
    estimate_terminal_fisher_zero_backprop_v80,
    evaluate_phase_a_sparsity_ceiling_v80,
    evaluate_whole_model_packed_swiglu_v80,
    exact_terminal_fisher_matrix_v80,
    extract_swiglu_layers_v80,
    fit_dual_ridge_down_compensation_v80,
    fit_mask_conditioned_background_rrr_v80,
    fit_mixed_signed_ridge_router_v80,
    fit_support_stratum_edges_v80,
    forward_text_backbone_hidden_v80,
    load_locked_corpus_manifest_v80,
    main,
    normalize_group_fingerprint_v80,
    permute_tier_labels_within_strata_v80,
    primitive_onesided_asvd_v80,
    primitive_ordinary_svd_v80,
    primitive_output_gram_fisher_svd_v80,
    primitive_protected_span_low_rank_v80,
    rmsnorm_jacobian_apply_t_v80,
    run_2x2_bridge_compression_crossing_v80,
    run_4arm_moe_bridge_factorial_v80,
    run_layer27_matched_size_shootout_v80,
    run_live_hf_swiglu_subcircuit_v80,
    run_smoke_v80,
    run_swiglu_subcircuit_observatory_v80,
    select_width_channels_v80,
    serialize_passive_spectral_observables_v80,
    serialize_phase_a_sparsity_ceiling_v80,
    solve_epsilon_robust_frontier_v80,
    solve_gram_omission_bounds_v80,
    solve_moe_layer_budget_dp_v80,
    stratify_token_roles_v80,
    swap_reasoning_world_priority_v80,
)
from chord_v80.swiglu_subcircuit.cli import _persist_stop_and_fix_abort_v80
from chord_v80.swiglu_subcircuit.observatory_moe import choose_moe_layout_v80


def _write_test_manifest(path: Path, *, cal_n: int = 2, val_n: int = 1, eval_n: int = 2) -> Path:
    items: dict[str, list[dict[str, Any]]] = {}
    tot = cal_n + val_n + eval_n
    for tier in CAPABILITY_TIERS_V80:
        items[tier] = [
            {
                "item_id": f"{tier}_{i}",
                "group_key": f"{tier}_grp_{i}",
                "text": f"Tier {tier} problem {i}: compute {i} + {i + 1} = {2 * i + 1}",
                "answer": str(2 * i + 1),
            }
            for i in range(tot)
        ]
    manifest = {
        "seed": "test_manifest_seed",
        "cal_count": cal_n,
        "val_count": val_n,
        "eval_count": eval_n,
        "items_by_tier": items,
        "paired_world_facts": [
            {
                "question": "What is the capital of France?",
                "answer": "Paris",
                "relevant_fact": "Paris is the capital of France.",
                "unrelated_fact": "Mercury is closest to the Sun.",
            }
        ],
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_corpus_hygiene_splits_strata_and_controls() -> None:
    """Verify NFKC math-op fingerprinting, order-independent 3-way splits, BPE roles, O(N) weights & controls."""
    # Math operators MUST be preserved (2+2 != 2-2, x >= y != x < y), while NFKC + spacing canonicalizes
    assert normalize_group_fingerprint_v80("What is 2+2?!") == normalize_group_fingerprint_v80("what is 2 + 2")
    assert normalize_group_fingerprint_v80("2+2") != normalize_group_fingerprint_v80("2-2")
    assert normalize_group_fingerprint_v80("x >= y") != normalize_group_fingerprint_v80("x < y")
    assert normalize_group_fingerprint_v80("\uff12\uff0b\uff12") == normalize_group_fingerprint_v80("2 + 2")

    # Order-independent deduplication + question-only dedup (different answers cannot span splits) + scarcity order
    items_by_tier: dict[str, list[StratifiedItemV80]] = {}
    for tier in CAPABILITY_TIERS_V80:
        rows: list[StratifiedItemV80] = []
        for i in range(10):
            gk = f"{tier}_g{i % 9}"
            rows.append(
                StratifiedItemV80(
                    item_id=f"{tier}_{i}",
                    tier=tier,
                    group_key=gk,
                    text=f"Sample {tier} prompt {i % 9}",
                    token_ids=(1, 2, 3, i + 4),
                    answer=str(i),
                )
            )
        items_by_tier[tier] = rows

    splits_a = build_locked_3way_tier_splits_v80(items_by_tier, cal_count=4, val_count=2, eval_count=3)
    rev_items = {t: list(reversed(v)) for t, v in items_by_tier.items()}
    splits_b = build_locked_3way_tier_splits_v80(rev_items, cal_count=4, val_count=2, eval_count=3)
    for sp in ("calibration", "validation", "evaluation"):
        for tier in CAPABILITY_TIERS_V80:
            assert [it.item_id for it in splits_a[sp][tier]] == [it.item_id for it in splits_b[sp][tier]]

    all_groups = [it.group_key for sp in splits_a.values() for lst in sp.values() for it in lst]
    assert len(all_groups) == len(set(all_groups))

    # Same question text with different explicit group_key & answer must STILL deduplicate across splits!
    dup_q_items = {
        t: [
            StratifiedItemV80(
                item_id=f"{t}_0", tier=t, group_key=f"{t}_a", text="Same Q 2+2", token_ids=(), answer="4"
            ),
            StratifiedItemV80(
                item_id=f"{t}_1", tier=t, group_key=f"{t}_b", text="Same Q 2+2", token_ids=(), answer="5"
            ),
        ]
        for t in CAPABILITY_TIERS_V80
    }
    with pytest.raises(ValueError, match="unique groups"):
        build_locked_3way_tier_splits_v80(dup_q_items, cal_count=1, val_count=1, eval_count=0)

    # Scarcity-first tier ordering: reasoning has extra items sharing a group with scarce world -> still succeeds!
    scarcity_items: dict[str, list[StratifiedItemV80]] = {
        "reasoning": [
            StratifiedItemV80(item_id="r0", tier="reasoning", group_key="shared", text="Shared Q", token_ids=()),
            StratifiedItemV80(item_id="r1", tier="reasoning", group_key="r1", text="R1 Q", token_ids=()),
            StratifiedItemV80(item_id="r2", tier="reasoning", group_key="r2", text="R2 Q", token_ids=()),
        ],
        "code": [
            StratifiedItemV80(item_id="c0", tier="code", group_key="c0", text="C0 Q", token_ids=()),
            StratifiedItemV80(item_id="c1", tier="code", group_key="c1", text="C1 Q", token_ids=()),
        ],
        "scaffold": [
            StratifiedItemV80(item_id="s0", tier="scaffold", group_key="s0", text="S0 Q", token_ids=()),
            StratifiedItemV80(item_id="s1", tier="scaffold", group_key="s1", text="S1 Q", token_ids=()),
        ],
        "world": [
            StratifiedItemV80(item_id="w0", tier="world", group_key="shared", text="Shared Q", token_ids=()),
            StratifiedItemV80(item_id="w1", tier="world", group_key="w1", text="W1 Q", token_ids=()),
        ],
    }
    sc_splits = build_locked_3way_tier_splits_v80(scarcity_items, cal_count=1, val_count=1, eval_count=0)
    assert len(sc_splits["calibration"]["world"]) == 1 and len(sc_splits["validation"]["reasoning"]) == 1

    with pytest.raises(ValueError, match="Split counts"):
        build_locked_3way_tier_splits_v80(items_by_tier, cal_count=-1)

    # BPE-aware token roles & automatic unscored <|...|> special tokens even when ignore_mask=None
    toks = ["<|im_start|>", "\u0120Therefore,", "\u25812+2=4", "\u0120hello", "####", "42"]
    roles, scored = stratify_token_roles_v80(toks, answer_span=(5, 6))
    assert roles == ["formatting", "discourse", "math_op", "prose", "formatting", "answer"]
    assert scored == [False, True, True, True, True, True]
    with pytest.raises(ValueError, match="ignore_mask"):
        stratify_token_roles_v80(toks, ignore_mask=[True])

    # O(N) problem-normalized weights (both arbitrary negative/large IDs and fast num_problems path)
    pids_arb = torch.tensor([-10, -10, -10, -10, 999999, 5], dtype=torch.int64)
    sc_m = torch.tensor([True, True, True, True, True, False], dtype=torch.bool)
    pw_arb = compute_problem_normalized_weights_v80(pids_arb, sc_m)
    assert abs(float(pw_arb[:4].sum().item()) - 0.5) <= 1.0e-12
    assert abs(float(pw_arb[4].item()) - 0.5) <= 1.0e-12 and float(pw_arb[5].item()) == 0.0
    pids_c = torch.tensor([0, 0, 0, 0, 1, 2], dtype=torch.int64)
    pw_fast = compute_problem_normalized_weights_v80(pids_c, sc_m, num_problems=3)
    assert torch.allclose(pw_arb, pw_fast, atol=1.0e-15)
    assert compute_problem_normalized_weights_v80(torch.tensor([7]), torch.tensor([True])).item() == pytest.approx(1.0)
    assert (
        compute_problem_normalized_weights_v80(
            torch.empty((0,), dtype=torch.int64), torch.empty((0,), dtype=torch.bool)
        ).numel()
        == 0
    )
    with pytest.raises(ValueError, match="1D"):
        compute_problem_normalized_weights_v80(pids_c.unsqueeze(0), sc_m)
    with pytest.raises(ValueError, match="num_problems"):
        compute_problem_normalized_weights_v80(pids_c, sc_m, num_problems=0)
    with pytest.raises(ValueError, match="lie in"):
        compute_problem_normalized_weights_v80(pids_c, sc_m, num_problems=2)

    # Frozen quantile edges, NaN rejection, length_bins/script_tags & effective within-stratum permutation
    edges = fit_support_stratum_edges_v80(
        [0.1, 0.2, 0.5, 100.0], [0.1, 0.3, 0.4, 50.0], n_entropy_bins=4, n_margin_bins=3
    )
    strata = build_matched_support_strata_v80(
        [0.1, 0.15, 0.6, 5.0],
        [0.1, 0.2, 0.35, 2.0],
        [0.1, 0.12, 0.5, 0.9],
        ["prose", "prose", "math_op", "answer"],
        entropy_edges=edges["entropy_edges"],
        margin_edges=edges["margin_edges"],
        length_bins=[0, 0, 1, 2],
        script_tags=["latin", "latin", "latin", "latin"],
    )
    assert strata[0] == strata[1] and "|l=0|s=latin" in strata[0]
    # Effective swap on ["code", "code", "world"] inside ONE stratum MUST NOT return identical labels!
    perm_eff = permute_tier_labels_within_strata_v80(["code", "code", "world"], ["s", "s", "s"], seed=1)
    assert perm_eff != ["code", "code", "world"] and sorted(perm_eff) == ["code", "code", "world"]
    assert permute_tier_labels_within_strata_v80(["code", "code"], ["s", "s"], seed=1) == ["code", "code"]
    with pytest.raises(ValueError, match="finite"):
        build_matched_support_strata_v80([float("nan")], [0.1], [0.1], ["prose"])
    with pytest.raises(ValueError, match="finite"):
        fit_support_stratum_edges_v80([float("inf")], [0.1])
    with pytest.raises(ValueError, match="Bin counts"):
        fit_support_stratum_edges_v80([0.1], [0.1], n_entropy_bins=0)
    with pytest.raises(ValueError, match="identical length"):
        build_matched_support_strata_v80([0.1], [0.1, 0.2], [0.1], ["prose"])
    with pytest.raises(ValueError, match="length_bins"):
        build_matched_support_strata_v80([0.1], [0.1], [0.1], ["prose"], length_bins=[0, 1])
    with pytest.raises(ValueError, match="script_tags"):
        build_matched_support_strata_v80([0.1], [0.1], [0.1], ["prose"], script_tags=["a", "b"])
    with pytest.raises(ValueError, match="Bin counts"):
        build_matched_support_strata_v80([0.1], [0.1], [0.1], ["prose"], n_pos_bins=0)
    with pytest.raises(ValueError, match="strata length"):
        permute_tier_labels_within_strata_v80(["reasoning"], ["a", "b"])

    # 4-way paired world controls, priority swap, and RANK+ENERGY matched random span
    paired = build_paired_world_controls_v80(
        [
            {
                "question": "Capital of France?",
                "answer": "Paris",
                "relevant_fact": "Paris is the capital of France.",
                "unrelated_fact": "Mercury is closest to the Sun.",
            }
        ]
    )
    assert len(paired) == 1 and tuple(paired[0].keys()) == PAIRED_WORLD_ARMS_V80
    sw = swap_reasoning_world_priority_v80({"reasoning": 4.0, "world": 0.25, "code": 3.0})
    assert sw["reasoning"] == 0.25 and sw["world"] == 4.0
    with pytest.raises(ValueError, match="reasoning"):
        swap_reasoning_world_priority_v80({"code": 1.0})

    # Rank-1 protected_outputs -> build_random_matched_span_v80 MUST produce rank-1 matched-energy span!
    v_col = torch.randn((8, 1), dtype=torch.float64)
    rank1_prot = torch.cat((v_col, 2.0 * v_col, -3.0 * v_col), dim=1)
    rnd_r1 = build_random_matched_span_v80(rank1_prot, seed=123)
    assert abs(float(rnd_r1.square().sum().item()) - float(rank1_prot.square().sum().item())) <= 1.0e-10
    # Check exact rank-1 via direct QR (no Gram squaring!)
    _, s_rnd, _ = torch.svd(rnd_r1)
    assert float(s_rnd[1].item()) <= 1.0e-12 * float(s_rnd[0].item())
    assert build_random_matched_span_v80(torch.empty((8, 0), dtype=torch.float64)).shape == (8, 0)
    with pytest.raises(ValueError, match="2D"):
        build_random_matched_span_v80(torch.zeros((8,)))


def test_hf_backbone_contract_alignment_bf16_replay_and_7b_vram_gate() -> None:
    """Mandatory Regressions #1, #2 & #12b: HF BaseModelOutputWithPast (0 lm_head/cache), alignment, BF16 & VRAM."""
    torch.manual_seed(42)
    base = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)

    class _StrictHFBackbone(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.layers = inner.layers
            self.norm = inner.norm
            self.embed_tokens = inner.embed_tokens
            self.call_count = 0

        def forward(self, input_ids: torch.Tensor, *, use_cache: bool = True, return_dict: bool = True) -> Any:
            assert use_cache is False, "MUST disable KV cache during hidden-state collection!"
            assert return_dict is True
            self.call_count += 1
            return SimpleNamespace(last_hidden_state=self.inner(input_ids, use_cache=False, return_dict=False))

    class _StrictHFCausalLM(nn.Module):
        def __init__(self, inner_lm: MiniSwiGLUGqaModelV80) -> None:
            super().__init__()
            self.config = inner_lm.config
            self.model = _StrictHFBackbone(inner_lm.model)
            self.lm_head = inner_lm.lm_head

        def forward(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("MUST NEVER invoke full CausalLM forward / lm_head during hidden-state passes!")

    hf_m = _StrictHFCausalLM(base)
    lm_head_calls = [0]
    lh_hook = hf_m.lm_head.register_forward_hook(lambda *_a: lm_head_calls.__setitem__(0, lm_head_calls[0] + 1))
    try:
        # Unequal-length 4-tier batches (128, 32, 64, 16 tokens!) truncated at max_cached_tokens_per_tier=12
        batches_unequal = {
            "reasoning": torch.randint(0, 64, (4, 32), dtype=torch.int64),  # 128 toks
            "code": torch.randint(0, 64, (2, 16), dtype=torch.int64),  # 32 toks
            "scaffold": torch.randint(0, 64, (4, 16), dtype=torch.int64),  # 64 toks
            "world": torch.randint(0, 64, (1, 16), dtype=torch.int64),  # 16 toks
        }
        stats = collect_shared_swiglu_stats_v80(
            hf_m, batches_unequal, sketch_dim=8, max_cached_tokens_per_tier=12, cov_layer_indices=(1,)
        )
        assert lm_head_calls[0] == 0
        assert hf_m.model.call_count == 4  # Exactly 1 backbone call per tier!
        assert stats["layer_stats"][0].output_cov_by_tier == {}  # Bounded [d, d] cov allocation!
        assert len(stats["layer_stats"][1].output_cov_by_tier) == 4

        # Verify EXACT token-by-token alignment across ALL 48 cached rows (0/48 mismatches!)
        st1 = stats["layer_stats"][1]
        assert st1.cached_u_pre_mlp is not None
        assert torch.equal(st1.cached_tier_idx, stats["cached_final_tier_idx"])
        assert st1.cached_x.shape == (48, 16) and stats["cached_final_u_pre"].shape == (48, 16)
        u_reconstructed = st1.cached_u_pre_mlp + st1.cached_y
        assert torch.allclose(u_reconstructed, stats["cached_final_u_pre"], atol=1.0e-5)

        # Verify BF16 alpha=1.0 exact replay parity (0 differing elements vs direct BF16 forward!)
        bf_m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2).to(
            torch.bfloat16
        )
        bf_batches = {t: torch.randint(0, 64, (1, 12), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
        bf_stats = collect_shared_swiglu_stats_v80(bf_m, bf_batches, sketch_dim=8, max_cached_tokens_per_tier=6)
        st_bf = bf_stats["layer_stats"][1]
        assert st_bf.cached_u_pre_mlp is not None
        kept_idx, _ = select_width_channels_v80(
            bf_m.model.layers[1].mlp.gate_proj.weight.detach(),
            bf_m.model.layers[1].mlp.up_proj.weight.detach(),
            bf_m.model.layers[1].mlp.down_proj.weight.detach(),
            32,
            mode="magnitude_width",
        )
        from chord_v80.swiglu_subcircuit.priority_primitives import build_packed_width_swiglu_v80

        orig_mlp = bf_m.model.layers[1].mlp
        packed = build_packed_width_swiglu_v80(orig_mlp.gate_proj, orig_mlp.up_proj, orig_mlp.down_proj, kept_idx)
        y_cand = packed(st_bf.cached_x)
        h_replay = bf_m.model.norm(st_bf.cached_u_pre_mlp + y_cand)
        bf_m.model.layers[1].mlp = packed
        try:
            h_direct_list = [
                forward_text_backbone_hidden_v80(bf_m, bf_batches[t]).reshape(-1, 16)[:6] for t in CAPABILITY_TIERS_V80
            ]
        finally:
            bf_m.model.layers[1].mlp = orig_mlp
        h_direct = torch.cat(h_direct_list, dim=0)
        assert int((h_replay != h_direct).sum().item()) == 0  # ZERO differing BF16 elements!
    finally:
        lh_hook.remove()

    # 7B collector VRAM admission gate: single-layer output_cov < 1 GiB (vs 79.71 GiB in R1!)
    est_7b = estimate_collector_bytes_v80(
        n_selected_layers=28,
        n_cov_layers=1,
        n_tiers=4,
        d_model=QWEN25_7B_D_MODEL,
        d_ff=QWEN25_7B_D_FF,
        sketch_dim=16,
        max_cached_tokens_per_tier=64,
        collect_input_cov=False,
        collect_output_cov=True,
    )
    assert est_7b < 1 * 1024**3  # Strictly < 1 GiB collector overhead (total with 14.2 GiB weights < 16 GiB << 24 GiB!)
    with pytest.raises(MemoryError, match="byte admission failed"):
        collect_shared_swiglu_stats_v80(
            base, {t: torch.randint(0, 64, (1, 8)) for t in CAPABILITY_TIERS_V80}, max_collector_bytes=128
        )

    # Zero-energy passive spectral observable & FakeTensor unwrap safety
    z_cov = {"reasoning": torch.zeros((4, 4), dtype=torch.float64), "world": torch.zeros((4, 4), dtype=torch.float64)}
    z_spec = serialize_passive_spectral_observables_v80(compute_passive_spectral_observables_v80(z_cov, top_r=2))
    assert z_spec["spectra"]["reasoning"]["effective_rank"] == 0.0 and z_spec["solver_ok"] is True
    with FakeTensorMode(), torch.device("cuda:0"):
        fm = MiniSwiGLUGqaModelV80(vocab_size=32, d_model=8, d_ff=16, n_layers=1, num_heads=2, num_kv_heads=1)
        bb_f, refs_f = extract_swiglu_layers_v80(fm)
        assert len(refs_f) == 1 and bb_f.is_tied_embeddings is False
    # Malformed backbone output guard
    from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80

    bb_base, _ = extract_swiglu_layers_v80(base)
    bad_bb = UnwrappedBackboneV80(
        root_model=bb_base.root_model,
        text_backbone=lambda *_a, **_kw: 123,  # type: ignore[arg-type]
        decoder_layers=bb_base.decoder_layers,
        final_norm=bb_base.final_norm,
        embed_tokens=bb_base.embed_tokens,
        lm_head=bb_base.lm_head,
        text_config=bb_base.text_config,
        is_vlm_wrapped=False,
        is_tied_embeddings=False,
    )
    with pytest.raises(TypeError, match="Unsupported text_backbone output"):
        forward_text_backbone_hidden_v80(bad_bb, torch.zeros((1, 4), dtype=torch.int64))
    bad_bb2 = UnwrappedBackboneV80(
        root_model=bb_base.root_model,
        text_backbone=lambda *_a, **_kw: torch.zeros((4, 8)),  # type: ignore[arg-type]
        decoder_layers=bb_base.decoder_layers,
        final_norm=bb_base.final_norm,
        embed_tokens=bb_base.embed_tokens,
        lm_head=bb_base.lm_head,
        text_config=bb_base.text_config,
        is_vlm_wrapped=False,
        is_tied_embeddings=False,
    )
    with pytest.raises(ValueError, match="3D"):
        forward_text_backbone_hidden_v80(bad_bb2, torch.zeros((1, 4), dtype=torch.int64))


def test_kl_independent_oracle_ties_fisher_boundary_and_worst_decile() -> None:
    """Mandatory Regression #6: Full-vocab KL oracle, all-zero ties, invalid weights, Fisher u=0 & problem decile."""
    g = torch.Generator().manual_seed(1001)
    ht = torch.randn((10, 8), generator=g, dtype=torch.float64)
    ha = ht + 0.35 * torch.randn((10, 8), generator=g, dtype=torch.float64)
    hc = ha + 0.25 * torch.randn((10, 8), generator=g, dtype=torch.float64)
    w_lm = torch.randn((37, 8), generator=g, dtype=torch.float64)

    # Independent un-tiled full-vocab KL reference
    zt, zc = ht @ w_lm.T, hc @ w_lm.T
    pt = F.softmax(zt, dim=-1)
    lpt, lpc = F.log_softmax(zt, dim=-1), F.log_softmax(zc, dim=-1)
    kl_ref = (pt * (lpt - lpc)).sum(dim=-1)
    res = compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, chunk_v=7)
    assert torch.allclose(res["kl_p_qp_per_tok"], kl_ref, atol=1.0e-13)
    assert float(res["identity_max_residual"].item()) <= 1.0e-13

    # Deterministic all-zero logit ties -> 0% top-1 disagreement!
    z0 = torch.zeros((6, 8), dtype=torch.float64)
    res_tie = compute_signed_bridge_interaction_v80(z0, z0, z0, w_lm, chunk_v=5)
    assert float(res_tie["top1_disagreement"].item()) == 0.0
    assert float(res_tie["margin_loss_mean"].item()) == 0.0

    # Invalid token_weights MUST fail closed (2D, NaN, negative, all-zero)
    with pytest.raises(ValueError, match="1D"):
        compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, token_weights=torch.ones((10, 1)))
    with pytest.raises(ValueError, match="finite"):
        compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, token_weights=torch.tensor([float("nan")] + [1.0] * 9))
    with pytest.raises(ValueError, match="non-negative"):
        compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, token_weights=torch.tensor([-1.0] + [1.0] * 9))
    with pytest.raises(ValueError, match="positive sum"):
        compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, token_weights=torch.zeros(10))

    # Problem-level worst-decile: P=10 problems -> takes EXACT 1 worst problem (ignoring zero-weight problem!)
    pids = torch.arange(10, dtype=torch.int64)
    res_p = compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, chunk_v=7, problem_ids=pids)
    assert float(res_p["worst_decile_kl"].item()) == pytest.approx(float(kl_ref.amax().item()), abs=1.0e-12)
    with pytest.raises(ValueError, match="problem_ids"):
        compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, problem_ids=pids[:5])

    # Fisher u=0.0 zero-mass boundary draw: p = [0.0, 1.0, 0.0] -> Fisher MUST be exact 0 (never picks index 0!)
    u_bd = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    rw_bd = torch.ones((2,), dtype=torch.float64)
    wlm_bd = torch.tensor([[-1000.0, 0.0], [1000.0, 0.0], [-1000.0, 0.0]], dtype=torch.float64)
    f_bd = estimate_terminal_fisher_zero_backprop_v80(u_bd, rw_bd, wlm_bd, chunk_v=2, n_draws=8, seed=0)
    assert float(f_bd["fisher_matrix"].abs().amax().item()) <= 1.0e-15
    with pytest.raises(ValueError, match="Need M >= 1 and V >= 2"):
        estimate_terminal_fisher_zero_backprop_v80(u_bd, rw_bd, wlm_bd[:1])
    with pytest.raises(ValueError, match="Need M >= 1 and V >= 2"):
        exact_terminal_fisher_matrix_v80(u_bd, rw_bd, wlm_bd[:1])

    # Exact RMSNorm transpose Jacobian J^T v vs finite difference & Kronecker gap
    u_pre = torch.randn((4, 6), generator=g, dtype=torch.float64)
    rw = torch.ones((6,), dtype=torch.float64) + 0.2 * torch.randn((6,), generator=g, dtype=torch.float64)
    v_dir = torch.randn((4, 6), generator=g, dtype=torch.float64)
    jt_v = rmsnorm_jacobian_apply_t_v80(u_pre, rw, 1.0e-6, v_dir)
    eps_fd = 1.0e-7
    for j in range(6):
        e_j = torch.zeros_like(u_pre)
        e_j[:, j : j + 1].fill_(eps_fd)
        y_p = ((u_pre + e_j) * torch.rsqrt((u_pre + e_j).square().mean(dim=-1, keepdim=True) + 1.0e-6)) * rw
        y_m = ((u_pre - e_j) * torch.rsqrt((u_pre - e_j).square().mean(dim=-1, keepdim=True) + 1.0e-6)) * rw
        assert float((jt_v[:, j] - ((y_p - y_m) / (2.0 * eps_fd) * v_dir).sum(dim=-1)).abs().amax().item()) <= 1.0e-7
    f_ex = exact_terminal_fisher_matrix_v80(u_pre, rw, w_lm[:, :6], chunk_v=10)
    f_mc = estimate_terminal_fisher_zero_backprop_v80(u_pre, rw, w_lm[:, :6], chunk_v=10, n_draws=256, seed=99)
    assert float(((f_mc["fisher_matrix"] - f_ex).square().sum().sqrt() / f_ex.square().sum().sqrt()).item()) < 0.15
    e1 = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    e2 = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    gap = compute_kronecker_separability_gap_v80(
        {"t1": e1, "t2": e2}, {"t1": e2, "t2": e1}, {"t1": 0.5, "t2": 0.5}, probe_e=e1
    )
    assert (
        abs(float(gap["q_exact_mixture"].item())) <= 1.0e-15
        and abs(float(gap["q_factorized_kfac"].item()) - 0.25) <= 1.0e-12
    )


def test_priority_budgets_protected_span_sequential_ridge_and_frontier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mandatory Regressions #3, #4, #5 & #11a: 5/15/30/45% budgets, [y,2y,3y]/M=0 span, seq Dual Ridge & frontier."""
    # Regression #3: Exact 7B whole-model checkpoint byte budgets for 5%/15%/30%/45%
    for key, cut_f in (("5pct", 0.05), ("15pct", 0.15), ("30pct", 0.30), ("45pct", 0.45)):
        plan = compute_exact_whole_model_width_plan_v80(
            QWEN25_7B_N_LAYERS, QWEN25_7B_D_MODEL, QWEN25_7B_D_FF, QWEN25_7B_BF16_CHECKPOINT_BYTES, cut_f
        )
        exp = QWEN25_7B_WHOLE_MODEL_BUDGETS[key]
        assert plan["width_sum"] == exp["width_sum_28"]
        assert plan["rank_sum_per_family"] == exp["rank_sum_per_family_28"]
        assert plan["exact_total_bytes"] == exp["exact_bf16_bytes"]
    with pytest.raises(ValueError, match="Infeasible matched down-proj rank"):
        compute_matched_width_and_down_rank_v80(16, 48, 20, require_feasible=True)
    infeas_m = compute_matched_width_and_down_rank_v80(16, 48, 20, require_feasible=False)
    assert infeas_m["rank_feasible"] is False and infeas_m["rank_down"] == 0

    # Regression #4: Rank-deficient [y, 2y, 3y], zero-M complementary exhaustion, ill-conditioned B
    g = torch.Generator().manual_seed(2026)
    wg = torch.randn((24, 8), generator=g, dtype=torch.float64)
    wu = torch.randn((24, 8), generator=g, dtype=torch.float64)
    wd = torch.randn((8, 24), generator=g, dtype=torch.float64)
    b_fac = torch.randn((8, 8), generator=g, dtype=torch.float64)
    b_met = b_fac @ b_fac.transpose(0, 1) + 0.5 * torch.eye(8, dtype=torch.float64)
    y1 = wd @ torch.randn((24, 1), generator=g, dtype=torch.float64)
    y_rd = torch.cat((y1, 2.0 * y1, 3.0 * y1), dim=1)
    ps_rd = primitive_protected_span_low_rank_v80(wd, torch.eye(8, dtype=torch.float64), b_met, y_rd, rank=1)
    assert ps_rd["protected_rank"] == 1 and ps_rd["complement_rank"] == 0
    assert float(ps_rd["protected_residual"].item()) <= 1.0e-12
    # Zero-M complementary rank exhaustion: rank=5 with k_prot=1 -> exact rank-5 (complement_rank=4, full rank!)
    ps_zm = primitive_protected_span_low_rank_v80(wd, torch.zeros((8, 8), dtype=torch.float64), b_met, y_rd, rank=5)
    assert ps_zm["protected_rank"] == 1 and ps_zm["complement_rank"] == 4
    _, s_uf, _, _ = jacobi_svd_f64(ps_zm["u_fac"])
    assert float(s_uf[4].item()) > 1.0e-6  # Full rank 5 even when M == 0!
    # Ill-conditioned B metric reports metric_clamped=True & large metric_cond
    b_ill = torch.diag(torch.tensor([1.0, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12], dtype=torch.float64))
    ps_ill = primitive_protected_span_low_rank_v80(wd, torch.eye(8, dtype=torch.float64), b_ill, y1, rank=3)
    assert bool(ps_ill["metric_clamped"].item()) is True and float(ps_ill["metric_cond"].item()) >= 1.0e11

    # PackedLowRankAllSwiGLUV80 & PackedWidthSwiGLUV80 byte accounting (kept_indices charged!)
    u1, v1 = primitive_ordinary_svd_v80(wd, 3)
    u2, v2, _ = primitive_onesided_asvd_v80(wd, torch.eye(8, dtype=torch.float64), 3)
    u3, v3, _ = primitive_output_gram_fisher_svd_v80(wd, torch.eye(8, dtype=torch.float64), b_met, 3)
    gu, gv = primitive_ordinary_svd_v80(wg, 3)
    uu, uv = primitive_ordinary_svd_v80(wu, 3)
    pla = PackedLowRankAllSwiGLUV80(gu, gv, uu, uv, u3, v3)
    plr = PackedLowRankDownSwiGLUV80(wg, wu, u2, v2)
    pw = PackedWidthSwiGLUV80(wg[:16], wu[:16], wd[:, :16], torch.arange(16))
    assert pla(torch.randn((4, 8), dtype=torch.float64)).shape == (4, 8)
    assert plr(torch.randn((4, 8), dtype=torch.float64)).shape == (4, 8)
    assert pw.serialized_payload_bytes() == pw.matrix_payload_bytes() + 16 * 8
    assert u1.shape == (8, 3) and v1.shape == (3, 24)

    # Regression #5: Sequential student-state weighted Dual Ridge + failed solve_ok=False rollback!
    torch.manual_seed(77)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    cal_b = {t: torch.randint(0, 64, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    ev_b = {t: torch.randint(0, 64, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    stats = collect_shared_swiglu_stats_v80(m, cal_b, sketch_dim=8, max_cached_tokens_per_tier=10)
    res_seq = evaluate_whole_model_packed_swiglu_v80(
        m,
        stats["layer_stats"],
        ev_b,
        keep_widths_by_layer={0: 32, 1: 32},
        mode="priority_width",
        tier_weights={"reasoning": 4.0, "code": 3.0, "scaffold": 2.0, "world": 0.25},
        use_dual_ridge=True,
        cal_batches=cal_b,
        chunk_v=16,
    )
    assert res_seq["dual_ridge_mode"] == "sequential_student_state" and res_seq["dual_ridge_failed_layers"] == []

    # Inject solve_ok=False -> MUST roll back delta_down and record failed layers!
    import chord_v80.swiglu_subcircuit.whole_model_compression as wmc_mod

    monkeypatch.setattr(
        wmc_mod,
        "fit_dual_ridge_down_compensation_v80",
        lambda a_k, res_r, **_kw: (
            torch.full((res_r.shape[1], a_k.shape[1]), 999.0, dtype=torch.float64),
            torch.zeros((), dtype=torch.bool),
        ),
    )
    res_fail = evaluate_whole_model_packed_swiglu_v80(
        m,
        stats["layer_stats"],
        ev_b,
        keep_widths_by_layer={0: 32, 1: 32},
        mode="priority_width",
        tier_weights={"reasoning": 4.0, "code": 3.0, "scaffold": 2.0, "world": 0.25},
        use_dual_ridge=True,
        cal_batches=cal_b,
        chunk_v=16,
    )
    res_nodr = evaluate_whole_model_packed_swiglu_v80(
        m,
        stats["layer_stats"],
        ev_b,
        keep_widths_by_layer={0: 32, 1: 32},
        mode="priority_width",
        tier_weights={"reasoning": 4.0, "code": 3.0, "scaffold": 2.0, "world": 0.25},
        use_dual_ridge=False,
        chunk_v=16,
    )
    assert res_fail["dual_ridge_failed_layers"] == [0, 1]
    assert res_fail["per_tier"]["reasoning"]["kl_p_qp"] == pytest.approx(
        res_nodr["per_tier"]["reasoning"]["kl_p_qp"], abs=1e-12
    )

    # Regression #11a: bridge_context_factory=None MUST explicitly report bridge_evaluated=False!
    cross_none = run_2x2_bridge_compression_crossing_v80(
        m, stats["layer_stats"], ev_b, keep_widths_by_layer={0: 48, 1: 32}, mode="magnitude_width", chunk_v=16
    )
    assert cross_none["bridge_evaluated"] is False and cross_none["bridge_interaction_I"] is None

    # Non-trivial bridge intervention MUST produce strictly non-zero arm_A_kl and bridge_interaction_I!
    @contextmanager
    def _mock_bridge() -> Any:
        h = m.model.layers[0].self_attn.register_forward_hook(lambda _m, _i, o: o + 0.15)
        try:
            yield
        finally:
            h.remove()

    cross_live = run_2x2_bridge_compression_crossing_v80(
        m,
        stats["layer_stats"],
        ev_b,
        keep_widths_by_layer={0: 48, 1: 32},
        mode="magnitude_width",
        bridge_context_factory=_mock_bridge,
        chunk_v=16,
    )
    assert cross_live["bridge_evaluated"] is True
    assert max(abs(v) for v in cross_live["arm_A_kl"].values()) > 1.0e-4
    assert max(abs(v) for v in cross_live["bridge_interaction_I"].values()) > 1.0e-6

    # Frontier hardening: rejects NaN, missing VRAM, negative controls, and preserves exact unrounded tie-break!
    cands_h = [
        {
            "name": "nan_cand",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": float("nan"), "world": 0.1},
        },
        {
            "name": "nan_world",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.01, "world": float("nan")},
        },
        {"name": "no_vram", "bytes": 100, "distortion_u": {"reasoning": 0.01, "world": 0.1}},
        {
            "name": "neg_ctrl",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.001, "world": 0.01},
            "is_negative_control": True,
        },
        {
            "name": "slightly_better",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.02, "world": 0.1},
        },
        {
            "name": "slightly_worse",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.02 + 1.0e-13, "world": 0.05},
        },
    ]
    fr = solve_epsilon_robust_frontier_v80(
        cands_h, byte_budget=150, eps_protected={"reasoning": 0.05}, max_vram_bytes=200
    )
    assert fr["feasible"] and fr["selected"] == "slightly_better"
    rej_names = {r["name"] for r in fr["rejected"]}
    assert {"nan_cand", "nan_world", "no_vram", "neg_ctrl"}.issubset(rej_names)


def test_moe_gram_1swap_cancellation_sparse_bf16_router_targets_and_dp() -> None:
    """Mandatory Regressions #7, #8, #9, #10 & #11b: 1-swap, PSD, [1e8,1-1e8], sparse BF16, router, DP & 4-arm."""
    # Regression #7a: diag(1,2) monotonicity + Astra 4-step R (opt=65) + [10,-10,1] exact 0.0
    g_d12 = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]], dtype=torch.float64)
    res_d12 = solve_gram_omission_bounds_v80(g_d12, k_active=1, n_exchange_steps=4)
    assert abs(float(res_d12["q_upper"].item()) - 1.0) <= 1.0e-12

    r_4step = torch.tensor([[[1.0, 0.0], [0.0, 8.0], [5.0, 0.0], [0.0, 12.0]]], dtype=torch.float64)
    g_4step = torch.einsum("mnd,mpd->mnp", r_4step, r_4step)
    res_4s0 = solve_gram_omission_bounds_v80(g_4step, k_active=2, n_exchange_steps=0, residuals=r_4step)
    res_4s = solve_gram_omission_bounds_v80(g_4step, k_active=2, n_exchange_steps=4, residuals=r_4step)
    assert abs(float(res_4s["q_upper"].item()) - 36.0) <= 1.0e-10
    assert float(res_4s["q_upper"].item()) <= float(res_4s0["q_upper"].item()) + 1.0e-12
    # Orthogonal-pair optimum witness: [1,0], [0,8], [0,9], [10,0] -> exact opt = 1^2 + 8^2 = 65 (never degraded!)
    r_65 = torch.tensor([[[1.0, 0.0], [0.0, 8.0], [0.0, 9.0], [10.0, 0.0]]], dtype=torch.float64)
    g_65 = torch.einsum("mnd,mpd->mnp", r_65, r_65)
    res_65 = solve_gram_omission_bounds_v80(g_65, k_active=2, n_exchange_steps=4, residuals=r_65)
    assert abs(float(res_65["q_upper"].item()) - 65.0) <= 1.0e-10

    r_can = torch.tensor([[[10.0], [-10.0], [1.0]]], dtype=torch.float64)
    g_can = torch.einsum("mnd,mpd->mnp", r_can, r_can)
    res_can = solve_gram_omission_bounds_v80(g_can, k_active=1, residuals=r_can)
    assert float(res_can["q_upper"].item()) <= 1.0e-12

    # Regression #7b: Indefinite [[1, 2.5], [2.5, 2]] MUST be rejected!
    g_indef = torch.tensor([[[1.0, 2.5], [2.5, 2.0]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_gram_omission_bounds_v80(g_indef, k_active=1, validate_psd=True)

    # Regression #7c: [1e8, 1 - 1e8] direct residual witness energy avoids 1e16 cancellation!
    r_big = torch.tensor([[[1.0e8], [1.0 - 1.0e8]]], dtype=torch.float64)
    g_big = torch.einsum("mnd,mpd->mnp", r_big, r_big)
    res_big = solve_gram_omission_bounds_v80(g_big, k_active=0, residuals=r_big)
    assert float(res_big["q_lower"].item()) <= 1.0 <= float(res_big["q_upper"].item()) <= 1.0 + 1.0e-6

    # Regression #8: Disjoint complete partition validation + BF16 all-on parity + sparse < N execution!
    g = torch.Generator().manual_seed(3030)
    wg = torch.randn((32, 8), generator=g, dtype=torch.bfloat16)
    wu = torch.randn((32, 8), generator=g, dtype=torch.bfloat16)
    wd = torch.randn((8, 32), generator=g, dtype=torch.bfloat16)
    gp, up, dp = (
        nn.Linear(8, 32, bias=False, dtype=torch.bfloat16),
        nn.Linear(8, 32, bias=False, dtype=torch.bfloat16),
        nn.Linear(32, 8, bias=False, dtype=torch.bfloat16),
    )
    with torch.no_grad():
        gp.weight.copy_(wg)
        up.weight.copy_(wu)
        dp.weight.copy_(wd)
    # Duplicate / missing partition indices MUST raise ValueError!
    with pytest.raises(ValueError, match="disjoint complete permutation"):
        AdditiveResidualMoELayerV80.from_dense_mlp(
            gp, up, dp, torch.tensor([0, 0, 1, 2]), torch.arange(4, 32).reshape(4, 7), k_active=2
        )
    with pytest.raises(ValueError, match="cover all d_ff"):
        AdditiveResidualMoELayerV80.from_dense_mlp(
            gp, up, dp, torch.tensor([0, 1]), torch.arange(2, 30).reshape(4, 7), k_active=2
        )
    with pytest.raises(ValueError, match="k_active"):
        AdditiveResidualMoELayerV80.from_dense_mlp(
            gp, up, dp, torch.arange(4), torch.arange(4, 32).reshape(4, 7), k_active=99
        )

    moe_bf = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp, up, dp, torch.arange(4), torch.arange(4, 32).reshape(4, 7), k_active=2
    )
    moe_bf_allon = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp, up, dp, torch.arange(4), torch.arange(4, 32).reshape(4, 7), k_active=4
    )
    x_bf = torch.randn((16, 8), generator=g, dtype=torch.bfloat16)
    y_dense_bf = dp(F.silu(gp(x_bf)) * up(x_bf))
    y_allon_bf = moe_bf_allon(x_bf, active_mask=torch.ones((16, 4), dtype=torch.bool))
    assert float((y_allon_bf.float() - y_dense_bf.float()).abs().amax().item()) <= 5.0e-2
    y_sparse_bf = moe_bf(x_bf)
    assert y_sparse_bf.dtype == torch.bfloat16 and moe_bf.last_forward_experts_per_token == 2  # Strictly < N=4!

    # Regression #9: Mask-consistent targets [10, 1] -> [+120, +1], per-prompt prompt_union & unique cross pairs
    r_mc = torch.tensor([[[10.0], [1.0]]], dtype=torch.float64)
    om_mc = torch.tensor([[False, True]], dtype=torch.bool)
    tgt_mc = compute_mask_consistent_router_targets_v80(r_mc, om_mc)
    assert float(tgt_mc[0, 0].item()) == pytest.approx(120.0, abs=1e-12)
    assert float(tgt_mc[0, 1].item()) == pytest.approx(1.0, abs=1e-12)

    x_cal = torch.randn((24, 8), generator=g, dtype=torch.float64)
    y_t = torch.randn((24, 4), generator=g, dtype=torch.float64)
    rt_ms, ok_ms = fit_mixed_signed_ridge_router_v80(x_cal, y_t, mode="mixed_signed", proj_dim=4, n_cross_pairs=6)
    assert bool(ok_ms.item())
    pairs = list(zip(rt_ms.pair_i.tolist(), rt_ms.pair_j.tolist(), strict=True))
    assert len(pairs) == 6 and len(set(pairs)) == 6 and (0, 3) in pairs
    assert rt_ms.serialized_payload_bytes() == (
        rt_ms.proj_p.numel() * 8 + rt_ms.w_router.numel() * 8 + rt_ms.pair_i.numel() * 8 + rt_ms.pair_j.numel() * 8
    )

    # Per-prompt prompt_union: changing prompt 1 MUST NOT alter prompt 0's scores!
    rt_pu, _ = fit_mixed_signed_ridge_router_v80(x_cal, y_t, mode="prompt_union", proj_dim=4, n_cross_pairs=2)
    xb = torch.randn((2, 6, 8), generator=g, dtype=torch.float64)
    sc_a = rt_pu(xb)
    xb2 = xb.clone()
    xb2[1] = xb2[1] * 5.0 + 3.0
    sc_b = rt_pu(xb2)
    assert torch.allclose(sc_a[0], sc_b[0], atol=1.0e-14)
    assert not torch.allclose(sc_a[1], sc_b[1], atol=1.0e-6)
    # Tokens within prompt 0 share identical pooled score
    assert torch.allclose(sc_a[0, 0], sc_a[0, 5], atol=1.0e-14)

    # Scale-aware RRR floor works even at tiny 1e-14 scale
    om_tiny = torch.tensor([[True, False], [False, True], [True, False], [False, True]], dtype=torch.bool)
    rrr_tiny = fit_mask_conditioned_background_rrr_v80(
        torch.randn((4, 4), dtype=torch.float64) * 1.0e-6,
        om_tiny,
        torch.ones((4, 1), dtype=torch.float64) * 1.0e-6,
        rank=2,
        ridge_lambda=1.0e-14,
    )
    assert bool(rrr_tiny["solver_ok"].item()) and float(rrr_tiny["gain_consistency_err"].item()) <= 1.0e-18

    # Regression #10: Exact-budget DP (150+150=300) auto-GCD + K=0 handling + Phase A leakage-free split
    dp_ex = solve_moe_layer_budget_dp_v80(
        torch.tensor([[0.5, 0.2], [0.4, 0.1]], dtype=torch.float64),
        torch.tensor([[150, 250], [150, 250]], dtype=torch.int64),
        byte_budget=300,
    )
    assert bool(dp_ex["ok"].item()) and int(dp_ex["chosen_total_bytes"].item()) == 300
    dp_k0 = solve_moe_layer_budget_dp_v80(torch.empty((2, 0)), torch.empty((2, 0), dtype=torch.int64), byte_budget=300)
    assert bool(dp_k0["ok"].item()) is False and dp_k0["chosen_idx"].shape == (2,)

    pa_sep = serialize_phase_a_sparsity_ceiling_v80(
        evaluate_phase_a_sparsity_ceiling_v80(
            wg.double(), wu.double(), wd.double(), x_cal[:12], x_cal=x_cal[12:], rhos=(0.25, 0.5)
        )
    )
    assert pa_sep["calibration_split_separated"] is True and pa_sep["all_on_identity_max_err"] <= 1.0e-13

    # Negative monomial gauge invariance (-c_j) & non-canceling signed sketch
    c_neg = -torch.exp(torch.randn((32,), generator=g, dtype=torch.float64))
    f1 = compute_gauge_invariant_neuron_features_v80(wg.double(), wu.double(), wd.double())
    f2 = compute_gauge_invariant_neuron_features_v80(
        wg.double(), wu.double() * c_neg.unsqueeze(1), wd.double() / c_neg.unsqueeze(0)
    )
    assert float((f1["signed_dir"] - f2["signed_dir"]).abs().amax().item()) <= 1.0e-13

    # Regression #11b: 4-arm factorial with bridge=None (explicit bridge_evaluated=False) vs non-trivial bridge
    torch.manual_seed(99)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    batches = {t: torch.randint(0, 64, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    r0_m = m.model.layers[1].mlp
    p_m = build_balanced_expert_partition_v80(
        r0_m.gate_proj.weight.detach(),
        r0_m.up_proj.weight.detach(),
        r0_m.down_proj.weight.detach(),
        w_shared=8,
        n_experts=4,
    )
    moe_l1 = AdditiveResidualMoELayerV80.from_dense_mlp(
        r0_m.gate_proj, r0_m.up_proj, r0_m.down_proj, p_m["shared_indices"], p_m["expert_groups"], k_active=2
    )
    fac_no = run_4arm_moe_bridge_factorial_v80(m, {1: moe_l1}, batches, chunk_v=16)
    assert fac_no["bridge_evaluated"] is False and fac_no["per_tier"]["reasoning"]["interaction_I"] is None

    @contextmanager
    def _mock_a7() -> Any:
        h = m.model.layers[0].self_attn.register_forward_hook(lambda _m, _i, o: o + 0.12)
        try:
            yield
        finally:
            h.remove()

    fac_yes = run_4arm_moe_bridge_factorial_v80(m, {1: moe_l1}, batches, bridge_context_factory=_mock_a7, chunk_v=16)
    assert fac_yes["bridge_evaluated"] is True
    assert max(abs(fac_yes["per_tier"][t]["kl_A"]) for t in CAPABILITY_TIERS_V80) > 1.0e-4
    assert all(fac_yes["per_tier"][t]["identity_max_residual_AM"] <= 1.0e-12 for t in CAPABILITY_TIERS_V80)
    assert isinstance(m.model.layers[1].mlp, type(r0_m))
    # Partition coarsening & union stats
    assert coarsen_nested_partition_v80(p_m["expert_groups"], 2).shape == (2, 20)
    ust = compute_expert_union_stats_v80(torch.ones((8, 4), dtype=torch.bool), group_sizes=(1, 4, 99))
    assert "m=1" in ust and "m=4" in ust and "m=99" not in ust
    assert compute_moe_bandwidth_ledger_v80()["theorem_criterion_matches"] is True


def test_observatory_dp_application_cli_manifest_and_real_gpu_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mandatory Regressions #10b & #12a: DP applied to deployed layers, locked manifest & REAL GPUMonitorThreadV80."""
    # Partial MoE layout overrides work independently!
    assert choose_moe_layout_v80(18944, None, None, None) == (2560, 64, 15)
    assert choose_moe_layout_v80(18944, None, None, 12) == (2560, 64, 12)
    assert choose_moe_layout_v80(48, None, 4, 3) == (8, 4, 3)
    assert choose_moe_layout_v80(48, 8, None, 3) == (8, 8, 3)

    torch.manual_seed(11)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    cal_b = {t: torch.randint(0, 64, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    val_b = {t: torch.randint(0, 64, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    ev_b = {t: torch.randint(0, 64, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}

    with pytest.raises(ValueError, match="Unsupported mode"):
        run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, mode="bad")
    with pytest.raises(ValueError, match="cut_fractions"):
        run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, mode="compression", cut_fractions=())
    with pytest.raises(ValueError, match="moe_bg_ranks"):
        run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, mode="moe", moe_bg_ranks=())

    obs_both = run_swiglu_subcircuit_observatory_v80(
        m,
        cal_b,
        ev_b,
        val_batches=val_b,
        mode="both",
        cut_fractions=(0.15,),
        layer27_keep_width=40,
        chunk_v=16,
        fisher_draws=4,
        moe_bg_ranks=(0, 2),
    )
    assert obs_both["stage0_shared_collector"]["validation_split_separated"] is True
    assert obs_both["track1_priority_compression"]["epsilon_robust_frontier"]["frontier_fit_split"] == "validation"
    assert obs_both["track2_residual_moe"]["heterogeneous_dp"]["applied_to_deployed_layers"] is True
    assert len(obs_both["track2_residual_moe"]["layout"]["chosen_k_active_by_layer"]) == 2
    assert obs_both["track2_residual_moe"]["deployed_b1_bandwidth_ledger"]["theorem_criterion_matches"] is True

    # CLI --self-test & --smoke with strict RFC-8259 & provenance
    st_out = tmp_path / "self_test.json"
    assert main(["--self-test", "--output", str(st_out)]) == 0
    st_obj = loads_strict_rfc8259(st_out.read_text())
    assert st_obj["self_test_passed"] is True and all(st_obj["checks"].values())

    sm_out = tmp_path / "smoke.json"
    assert main(["--smoke", "--mode", "both", "--output", str(sm_out)]) == 0
    sm_obj = loads_strict_rfc8259(sm_out.read_text())
    assert sm_obj["schema_version"] == SWIGLU_SUBCIRCUIT_SCHEMA_V80 and sm_obj["status"] == "completed"
    validate_run_provenance_v80(sm_obj["provenance"])
    assert run_smoke_v80(output_path=None, mode="compression")["status"] == "completed"

    # Facade exports Ozaki env vars BEFORE torch init & fails closed on --live-hf --device cpu
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            "-Werror",
            "benchmarks/v7_0_transport/swiglu_subcircuit_observatory_v80.py",
            "--live-hf",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1 and "CUDA GPU" in proc.stderr

    # Locked corpus manifest loader verification
    man_path = _write_test_manifest(tmp_path / "manifest.json", cal_n=2, val_n=1, eval_n=2)
    fake_tok = SimpleNamespace(encode=lambda s: [1 + (ord(c) % 30) for c in s[:8]], eos_token_id=2)
    bundle = load_locked_corpus_manifest_v80(man_path, fake_tok, seq_len=12, device=torch.device("cpu"))
    assert bundle["split_counts"] == {"calibration": 2, "validation": 1, "evaluation": 2}
    assert bundle["paired_world_controls_count"] == 1
    assert bundle["cal_batches"]["reasoning"].shape == (2, 12)
    with pytest.raises(FileNotFoundError):
        load_locked_corpus_manifest_v80(tmp_path / "missing.json", fake_tok, seq_len=8, device=torch.device("cpu"))

    # Regression #12a: REAL GPUMonitorThreadV80 context-manager test (mocking ONLY sample_nvidia_smi_v80!)
    import chord_v80.reasoning_anatomy.live_loader as ra_loader
    import chord_v80.swiglu_subcircuit.cli as cli_mod

    fake_rev = "a" * 40
    mini_m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    mini_m.config._commit_hash = fake_rev

    fake_tok_cls = SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_tok)
    fake_mod_cls = SimpleNamespace(from_pretrained=lambda *_a, **_kw: mini_m)
    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=fake_mod_cls, AutoTokenizer=fake_tok_cls)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(mini_m, "to", lambda _d: mini_m)
    monkeypatch.setattr(cli_mod, "run_self_test_v80", lambda: {"self_test_passed": True, "checks": {}})
    # Mock ONLY nvidia-smi sampling so the REAL GPUMonitorThreadV80.__enter__/__exit__/record_step executes!
    _smi = lambda st, g, c: {  # noqa: E731
        "stage": st,
        "available": True,
        "gpu_util_pct": g,
        "mem_util_pct": 70.0,
        "vram_used_mib": 12000.0,
        "vram_total_mib": 40960.0,
        "power_w": 250.0,
        "host_cpu_util_pct": c,
    }
    monkeypatch.setattr(ra_loader, "sample_nvidia_smi_v80", lambda stage, **_kw: _smi(stage, 92.0, 10.0))
    _ones = lambda bm: {t: torch.ones_like(b, dtype=torch.bool) for t, b in bm.items()}  # noqa: E731
    _zids = lambda bm: {t: torch.zeros_like(b, dtype=torch.int64) for t, b in bm.items()}  # noqa: E731
    monkeypatch.setattr(
        cli_mod,
        "load_locked_corpus_manifest_v80",
        lambda p, _t, **_kw: {
            "cal_batches": cal_b,
            "val_batches": val_b,
            "eval_batches": ev_b,
            "cal_scored_masks": _ones(cal_b),
            "val_scored_masks": _ones(val_b),
            "eval_scored_masks": _ones(ev_b),
            "cal_problem_ids": _zids(cal_b),
            "val_problem_ids": _zids(val_b),
            "eval_problem_ids": _zids(ev_b),
            "paired_world_batches": {},
            "paired_world_scored_masks": {},
            "split_counts": {"calibration": 2, "validation": 1, "evaluation": 2},
            "paired_world_controls_count": 1,
            "corpus_sha256": "c" * 64,
            "manifest_path": str(p),
        },
    )
    monkeypatch.setattr(
        cli_mod,
        "run_swiglu_subcircuit_observatory_v80",
        lambda _m, _cb, _eb, **kw: (
            kw["on_stage_complete"]("stage0_shared_collector", {"ok": True}),
            {"mode": kw["mode"]},
        )[1],
    )
    live_out = tmp_path / "live_real_mon.json"
    argv_l = [
        "--live-hf",
        "--device",
        "cuda",
        "--model-id",
        "org/m",
        "--model-revision",
        fake_rev,
        "--corpus-manifest",
        str(man_path),
        "--output",
        str(live_out),
    ]
    assert main(argv_l) == 0
    live_obj = loads_strict_rfc8259(live_out.read_text())
    assert live_obj["status"] == "completed" and len(live_obj["gpu_telemetry"]["step_timings"]) >= 1
    kw_live: dict[str, Any] = {"model_id": "org/m", "model_revision": fake_rev, "corpus_manifest": man_path}
    assert run_live_hf_swiglu_subcircuit_v80(output_path=None, **kw_live)["status"] == "completed"
    with pytest.raises(ValueError, match="corpus-manifest"):
        run_live_hf_swiglu_subcircuit_v80(model_id="org/m", model_revision=fake_rev, corpus_manifest=None)
    with pytest.raises(ValueError, match="Unsupported mode"):
        run_live_hf_swiglu_subcircuit_v80(mode="bad", **kw_live)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        run_live_hf_swiglu_subcircuit_v80(dtype_name="int8", **kw_live)
    # Rule 3 stop-and-fix abort with REAL GPUMonitorThreadV80 via 3 consecutive low-GPU samples!
    monkeypatch.setattr(ra_loader, "sample_nvidia_smi_v80", lambda stage, **_kw: _smi(stage, 5.0, 85.0))

    def _trigger_3_stages(_m: Any, _cb: Any, _eb: Any, **kw: Any) -> dict[str, Any]:
        for idx in range(4):
            kw["on_stage_complete"](f"stage_{idx}", {"idx": idx})
        return {"mode": "both"}

    monkeypatch.setattr(cli_mod, "run_swiglu_subcircuit_observatory_v80", _trigger_3_stages)
    ab_out = tmp_path / "abort_real_mon.json"
    with pytest.raises(RuntimeError, match="stop-and-fix"):
        run_live_hf_swiglu_subcircuit_v80(output_path=ab_out, **kw_live)
    assert loads_strict_rfc8259(ab_out.read_text())["status"] == "aborted_stop_and_fix"
    _persist_stop_and_fix_abort_v80(
        None, model_id="x", model_revision="y", mon=SimpleNamespace(samples=[], stop_and_fix_alerts=[])
    )
    monkeypatch.delenv("CUBLAS_EMULATE_DOUBLE_PRECISION", raising=False)
    with pytest.raises(RuntimeError, match="Ozaki FP64"):
        run_live_hf_swiglu_subcircuit_v80(**kw_live)


def test_genuine_transformers_qwen2_swiglu_contract() -> None:
    """Real ``transformers`` ``Qwen2ForCausalLM`` end-to-end SwiGLU contract (0 lm_head calls, 0 KV cache)."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen2Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(20260852)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    lm_calls = [0]
    h = model.lm_head.register_forward_hook(lambda *_a: lm_calls.__setitem__(0, lm_calls[0] + 1))
    try:
        cal_b = {t: torch.randint(0, 96, (1, 12), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
        val_b = {t: torch.randint(0, 96, (1, 12), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
        ev_b = {t: torch.randint(0, 96, (1, 12), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
        res = run_swiglu_subcircuit_observatory_v80(
            model,
            cal_b,
            ev_b,
            val_batches=val_b,
            mode="both",
            cut_fractions=(0.15,),
            layer27_keep_width=80,
            chunk_v=24,
            fisher_draws=8,
            max_cached_tokens_per_tier=12,
            moe_w_shared=16,
            moe_n_experts=4,
            moe_k_active=2,
            moe_bg_ranks=(0, 4),
        )
    finally:
        h.remove()
    assert lm_calls[0] == 0, "Genuine HF Qwen2ForCausalLM lm_head MUST NEVER be called!"
    assert res["stage0_shared_collector"]["stat_regime"] == "strict_zero_backprop_forward"
    assert len(res["track1_priority_compression"]["layer27_matched_size_shootout"]["primitives"]) == 8
    assert res["track2_residual_moe"]["phase_a_sparsity_ceiling"]["all_on_identity_max_err"] <= 1.0e-12
    assert res["track2_residual_moe"]["heterogeneous_dp"]["applied_to_deployed_layers"] is True
    assert res["track2_residual_moe"]["qwen25_7b_b1_bandwidth_ledger"]["theorem_criterion_matches"]


def test_edge_cases_and_validation_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all remaining validation guards, edge cases & fallback branches across the 17 modules."""
    g = torch.Generator().manual_seed(909)
    wg = torch.randn((32, 8), generator=g, dtype=torch.float64)
    wu = torch.randn((32, 8), generator=g, dtype=torch.float64)
    wd = torch.randn((8, 32), generator=g, dtype=torch.float64)
    x = torch.randn((16, 8), generator=g, dtype=torch.float64)
    m_out = torch.eye(8, dtype=torch.float64)

    # 1. packed_modules & priority_primitives guards
    with pytest.raises(ValueError, match="Invalid model dims"):
        compute_exact_whole_model_width_plan_v80(0, 8, 16, 1000, 0.1)
    with pytest.raises(ValueError, match="cut_fraction"):
        compute_exact_whole_model_width_plan_v80(2, 8, 16, 10000, 1.0)
    with pytest.raises(ValueError, match="dense_swiglu_bytes"):
        compute_exact_whole_model_width_plan_v80(2, 8, 16, 10, 0.1)
    with pytest.raises(ValueError, match="exceeds SwiGLU capacity"):
        compute_exact_whole_model_width_plan_v80(2, 8, 16, 20000, 0.99)
    with pytest.raises(ValueError, match="Invalid dimensions"):
        compute_matched_width_and_down_rank_v80(0, 16, 8)
    with pytest.raises(ValueError, match="shape mismatch"):
        PackedWidthSwiGLUV80(wg[:16], wu[:12], wd[:, :16], torch.arange(16))
    with pytest.raises(ValueError, match="shape mismatch"):
        PackedLowRankDownSwiGLUV80(wg, wu, torch.zeros((4, 2)), torch.zeros((2, 32)))
    with pytest.raises(ValueError, match="shape mismatch"):
        PackedLowRankAllSwiGLUV80(
            torch.zeros((32, 2)),
            torch.zeros((2, 4)),
            torch.zeros((32, 2)),
            torch.zeros((2, 8)),
            torch.zeros((8, 2)),
            torch.zeros((2, 32)),
        )
    assert (
        primitive_protected_span_low_rank_v80(wd, m_out, m_out, torch.empty((8, 0), dtype=torch.float64), rank=3)[
            "protected_rank"
        ]
        == 0
    )
    # Full rank == d_out triggers k_cols == d_out in complement & exact rank == k_prot
    ps_full = primitive_protected_span_low_rank_v80(wd, m_out, m_out, torch.eye(8, dtype=torch.float64), rank=8)
    assert ps_full["protected_rank"] == 8 and ps_full["complement_rank"] == 0
    with pytest.raises(ValueError, match="Infeasible"):
        primitive_protected_span_low_rank_v80(wd, m_out, m_out, torch.eye(8, dtype=torch.float64)[:, :3], rank=2)
    with pytest.raises(ValueError, match="rank must satisfy"):
        primitive_onesided_asvd_v80(wd, m_out, rank=0)
    with pytest.raises(ValueError, match="rank must satisfy"):
        primitive_output_gram_fisher_svd_v80(wd, m_out, m_out, rank=99)
    with pytest.raises(ValueError, match="rank must satisfy"):
        primitive_protected_span_low_rank_v80(wd, m_out, m_out, torch.eye(8)[:, :2], rank=0)
    with pytest.raises(ValueError, match="y_protected"):
        primitive_protected_span_low_rank_v80(wd, m_out, m_out, torch.zeros((4, 2)), rank=2)
    en_map = {"reasoning": torch.ones(32, dtype=torch.float64), "world": torch.ones(32, dtype=torch.float64)}
    with pytest.raises(ValueError, match="keep_width"):
        select_width_channels_v80(wg, wu, wd, 0, mode="magnitude_width")
    with pytest.raises(ValueError, match="neuron_energy_by_tier"):
        select_width_channels_v80(wg, wu, wd, 8, mode="unweighted_activation_width")
    with pytest.raises(ValueError, match="tier_weights"):
        select_width_channels_v80(wg, wu, wd, 8, mode="priority_width", neuron_energy_by_tier=en_map)
    with pytest.raises(ValueError, match="never reward destruction"):
        select_width_channels_v80(
            wg, wu, wd, 8, mode="priority_width", neuron_energy_by_tier=en_map, tier_weights={"world": -1.0}
        )
    with pytest.raises(ValueError, match="Unsupported"):
        select_width_channels_v80(wg, wu, wd, 8, mode="bogus")
    with pytest.raises(ValueError, match="matching N"):
        fit_dual_ridge_down_compensation_v80(torch.zeros((4, 8)), torch.zeros((5, 8)))
    with pytest.raises(ValueError, match="ridge_mu"):
        fit_dual_ridge_down_compensation_v80(torch.zeros((4, 8)), torch.zeros((4, 8)), ridge_mu=0.0)

    # 2. moe_oracle_and_partition, moe_router_and_dp, residual_moe & observatory_moe guards
    for strat in PARTITION_STRATEGIES_V80:
        pt = build_balanced_expert_partition_v80(
            wg,
            wu,
            wd,
            w_shared=8,
            n_experts=4,
            strategy=strat,
            signed_sketch=torch.randn((32, 4), dtype=torch.float64),
            neuron_energy_by_tier=en_map,
            x_cal=x if strat == "activation_cooccurrence" else None,
        )
        assert pt["expert_groups"].shape == (4, 6)
    pt_np2 = build_balanced_expert_partition_v80(
        wg, wu, wd, w_shared=2, n_experts=5, strategy="residual_energy_cooccurrence", x_cal=x
    )
    assert pt_np2["expert_groups"].shape == (5, 6)
    pt_0 = build_balanced_expert_partition_v80(wg, wu, wd, w_shared=0, n_experts=4, strategy="gate_cosine")
    assert pt_0["shared_indices"].numel() == 0
    with pytest.raises(ValueError, match="Unsupported"):
        build_balanced_expert_partition_v80(wg, wu, wd, w_shared=8, n_experts=4, strategy="invalid")
    with pytest.raises(ValueError, match="Invalid partition"):
        build_balanced_expert_partition_v80(wg, wu, wd, w_shared=32, n_experts=4)
    with pytest.raises(ValueError, match="divisible"):
        build_balanced_expert_partition_v80(wg, wu, wd, w_shared=7, n_experts=4)
    with pytest.raises(ValueError, match="2D"):
        coarsen_nested_partition_v80(torch.zeros((8,), dtype=torch.int64), 2)
    with pytest.raises(ValueError, match="divisible"):
        coarsen_nested_partition_v80(torch.zeros((4, 6), dtype=torch.int64), 3)

    g_id = torch.eye(4, dtype=torch.float64).unsqueeze(0).expand(3, 4, 4).clone()
    assert float(solve_gram_omission_bounds_v80(g_id, k_active=4)["q_upper"].amax().item()) == 0.0
    assert float(solve_gram_omission_bounds_v80(g_id, k_active=0)["q_upper"].amin().item()) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="3D"):
        solve_gram_omission_bounds_v80(g_id[0], k_active=2)
    with pytest.raises(ValueError, match="k_active"):
        solve_gram_omission_bounds_v80(g_id, k_active=99)
    with pytest.raises(ValueError, match="residuals"):
        solve_gram_omission_bounds_v80(g_id, k_active=2, residuals=torch.zeros((2, 4, 4)))
    with pytest.raises(ValueError, match="2D"):
        evaluate_phase_a_sparsity_ceiling_v80(wg, wu, wd, x.unsqueeze(0))
    with pytest.raises(ValueError, match="x_cal"):
        evaluate_phase_a_sparsity_ceiling_v80(wg, wu, wd, x, x_cal=x[:, :4])
    with pytest.raises(ValueError, match="rho"):
        evaluate_phase_a_sparsity_ceiling_v80(wg, wu, wd, x, rhos=(0.0,))
    # shared_frac == rho covers w_rem == 0 branch
    pa_eq = evaluate_phase_a_sparsity_ceiling_v80(wg, wu, wd, x, rhos=(0.25,), shared_frac=0.25)
    assert "0.25" in pa_eq["curves"]

    # Routers (all 5 modes + d_in > 64 top_k_eigh_f64 + n_cross_pairs=0 + guards)
    t_rt = torch.randn((16, 4), generator=g, dtype=torch.float64)
    for r_mode in ROUTER_MODES_V80:
        rt_m, ok_m = fit_mixed_signed_ridge_router_v80(
            x, t_rt, mode=r_mode, proj_dim=4, n_cross_pairs=0 if r_mode == "quadratic" else 2
        )
        assert bool(ok_m.item()) and rt_m(x).shape == (16, 4)
    x_hi = torch.randn((16, 80), generator=g, dtype=torch.float64)
    rt_hi, ok_hi = fit_mixed_signed_ridge_router_v80(x_hi, t_rt, mode="linear", proj_dim=4)
    assert bool(ok_hi.item()) and rt_hi(x_hi).shape == (16, 4)
    with pytest.raises(ValueError, match="Unsupported"):
        fit_mixed_signed_ridge_router_v80(x, t_rt, mode="bad")
    with pytest.raises(ValueError, match="matching M"):
        fit_mixed_signed_ridge_router_v80(x[:4], t_rt)
    with pytest.raises(ValueError, match="proj_p"):
        fit_mixed_signed_ridge_router_v80(x, t_rt, proj_p=torch.zeros((2, 4)))
    with pytest.raises(ValueError, match="Expected r_exp"):
        compute_mask_consistent_router_targets_v80(torch.zeros((2, 4)), torch.zeros((2, 4), dtype=torch.bool))
    with pytest.raises(ValueError, match="2D"):
        compute_expert_union_stats_v80(torch.zeros((2, 4, 4), dtype=torch.bool))
    with pytest.raises(ValueError, match="Invalid bandwidth"):
        compute_moe_bandwidth_ledger_v80(rho_active=1.5)
    with pytest.raises(ValueError, match="2D"):
        solve_moe_layer_budget_dp_v80(torch.zeros((2,)), torch.zeros((2,), dtype=torch.int64), byte_budget=10)
    with pytest.raises(ValueError, match="Invalid DP"):
        solve_moe_layer_budget_dp_v80(torch.zeros((1, 1)), torch.zeros((1, 1), dtype=torch.int64), byte_budget=-1)
    # Coprime large budget triggers 4096-bin fallback cleanly
    dp_big = solve_moe_layer_budget_dp_v80(
        torch.tensor([[0.2, 0.1]], dtype=torch.float64),
        torch.tensor([[10001, 20003]], dtype=torch.int64),
        byte_budget=25000,
    )
    assert bool(dp_big["ok"].item())

    # residual_moe & RRR edge cases
    assert build_background_features_v80(x, None).shape == (16, 1)
    om = torch.zeros((16, 4), dtype=torch.bool)
    om[:, 2:].fill_(True)
    assert (
        fit_mask_conditioned_background_rrr_v80(x, om, torch.ones((16, 1), dtype=torch.float64), rank=0)["rank_used"]
        == 0
    )
    with pytest.raises(ValueError, match="2D"):
        fit_mask_conditioned_background_rrr_v80(x.unsqueeze(0), om, torch.ones((16, 1)), rank=2)
    with pytest.raises(ValueError, match="M dimension"):
        fit_mask_conditioned_background_rrr_v80(x[:4], om, torch.ones((16, 1)), rank=2)
    with pytest.raises(ValueError, match="Need rank"):
        fit_mask_conditioned_background_rrr_v80(x, om, torch.ones((16, 1)), rank=-1)
    gp, up, dp = (
        nn.Linear(8, 32, bias=False, dtype=torch.float64),
        nn.Linear(8, 32, bias=False, dtype=torch.float64),
        nn.Linear(32, 8, bias=False, dtype=torch.float64),
    )
    with torch.no_grad():
        gp.weight.copy_(wg)
        up.weight.copy_(wu)
        dp.weight.copy_(wd)
    with pytest.raises(ValueError, match="1D shared_indices"):
        AdditiveResidualMoELayerV80.from_dense_mlp(
            gp, up, dp, torch.zeros((2, 2), dtype=torch.int64), pt_0["expert_groups"], k_active=1
        )
    moe_k0 = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp, up, dp, pt_0["shared_indices"], pt_0["expert_groups"], k_active=0
    )
    assert float(moe_k0(x).abs().amax().item()) == 0.0
    assert float(moe_k0(x, active_mask=torch.zeros((16, 4), dtype=torch.bool)).abs().amax().item()) == 0.0
    moe_kn = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp, up, dp, pt_0["shared_indices"], pt_0["expert_groups"], k_active=4
    )
    assert torch.allclose(moe_kn(x), dp(F.silu(gp(x)) * up(x)), atol=1.0e-12)
    valid_idx = torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(16, 4).contiguous()
    assert moe_kn(x, active_indices=valid_idx).shape == (16, 8)
    with pytest.raises(ValueError, match="width 2 != layer k_active=4"):
        moe_kn(x, active_indices=torch.zeros((16, 2), dtype=torch.int64))
    with pytest.raises(ValueError, match="must lie in"):
        moe_kn(x, active_indices=torch.tensor([[0, 1, 2, 9]]).expand(16, 4))
    with pytest.raises(ValueError, match="duplicate"):
        moe_kn(x, active_indices=torch.tensor([[0, 1, 1, 2]]).expand(16, 4))
    assert moe_kn.compute_all_expert_outputs_and_backgrounds(x)[0].abs().amax().item() == 0.0

    # observatory_moe layout, high-d eigenspace & dp_ok=False fallback
    assert choose_moe_layout_v80(20, None, None, None) == (4, 4, 1)
    assert choose_moe_layout_v80(25, None, 4, None) == (5, 4, 1)
    with pytest.raises(ValueError, match="Incompatible MoE layout"):
        choose_moe_layout_v80(48, 3, 4, 2)
    with pytest.raises(ValueError, match="Incompatible MoE layout"):
        choose_moe_layout_v80(48, None, 0, None)
    import chord_v80.swiglu_subcircuit.observatory_moe as obs_moe_mod
    from chord_v80.swiglu_subcircuit.observatory_moe import shared_input_eigenspace_v80

    assert shared_input_eigenspace_v80(x_hi, 4).shape == (4, 80)
    torch.manual_seed(5)
    m_dp = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    b_dp = {t: torch.randint(0, 64, (1, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    orig_dp_fn = obs_moe_mod.solve_moe_layer_budget_dp_v80
    monkeypatch.setattr(
        obs_moe_mod,
        "solve_moe_layer_budget_dp_v80",
        lambda ol, ob, **kw: {
            "ok": torch.zeros((), dtype=torch.bool),
            "chosen_idx": torch.zeros((ol.shape[0],), dtype=torch.int64),
            "opt_loss": torch.tensor(float("inf"), dtype=torch.float64),
            "chosen_total_bytes": torch.tensor(0, dtype=torch.int64),
            "byte_budget": kw["byte_budget"],
            "bin_bytes_used": 1,
            "within_budget": torch.zeros((), dtype=torch.bool),
        },
    )
    obs_dp_fail = run_swiglu_subcircuit_observatory_v80(
        m_dp, b_dp, b_dp, mode="moe", chunk_v=16, fisher_draws=2, moe_bg_ranks=(0, 2)
    )
    assert obs_dp_fail["track2_residual_moe"]["heterogeneous_dp"]["applied_to_deployed_layers"] is False
    monkeypatch.setattr(obs_moe_mod, "solve_moe_layer_budget_dp_v80", orig_dp_fn)

    # 3. shared_collector, spectral_diagnostics, terminal_fisher_and_kl, priority_compression & whole_model guards
    torch.manual_seed(5)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    # Exercise MiniSwiGLUGqaModelV80.forward directly
    assert m(torch.randint(0, 64, (1, 4))).logits.shape == (1, 4, 64)
    batches = {t: torch.randint(0, 64, (1, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    stats_in = collect_shared_swiglu_stats_v80(m, batches, collect_input_cov=True, collect_output_cov=True)
    assert len(stats_in["layer_stats"][1].input_cov_by_tier) == 4
    with pytest.raises(ValueError, match="layer_indices"):
        collect_shared_swiglu_stats_v80(m, batches, layer_indices=[])
    with pytest.raises(ValueError, match="tier_batches"):
        collect_shared_swiglu_stats_v80(m, {})
    with pytest.raises(ValueError, match="No overlapping tiers"):
        compute_kronecker_separability_gap_v80({"a": m_out}, {"b": m_out}, {"c": 1.0}, probe_e=m_out)
    with pytest.raises(ValueError, match="non-empty"):
        compute_passive_spectral_observables_v80({})
    # FakeTensor incomplete backbone guard & tuple-returning backbone
    with FakeTensorMode(), torch.device("cuda:0"):
        bad_fm = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="Incomplete FakeTensor"):
            extract_swiglu_layers_v80(bad_fm)
    from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80

    bb_m, _ = extract_swiglu_layers_v80(m)
    tup_bb = UnwrappedBackboneV80(
        root_model=bb_m.root_model,
        text_backbone=lambda ids: (torch.zeros((ids.shape[0], ids.shape[1], 16)),),  # type: ignore[arg-type]
        decoder_layers=bb_m.decoder_layers,
        final_norm=bb_m.final_norm,
        embed_tokens=bb_m.embed_tokens,
        lm_head=bb_m.lm_head,
        text_config=bb_m.text_config,
        is_vlm_wrapped=False,
        is_tied_embeddings=False,
    )
    assert forward_text_backbone_hidden_v80(tup_bb, torch.zeros((1, 4), dtype=torch.int64)).shape == (1, 4, 16)
    bad_m = SimpleNamespace(
        model=SimpleNamespace(layers=nn.ModuleList([nn.Module()]), norm=nn.Identity(), embed_tokens=nn.Embedding(8, 4)),
        lm_head=nn.Linear(4, 8, bias=False),
    )
    with pytest.raises(ValueError, match="missing `.mlp`"):
        extract_swiglu_layers_v80(bad_m)  # type: ignore[arg-type]
    bad_l = nn.Module()
    bad_l.mlp = nn.Linear(4, 4)  # type: ignore[attr-defined]
    bad_m.model.layers = nn.ModuleList([bad_l])
    with pytest.raises(ValueError, match="gate_proj"):
        extract_swiglu_layers_v80(bad_m)  # type: ignore[arg-type]
    bad_mlp = nn.Module()
    bad_mlp.gate_proj = nn.Linear(4, 8, bias=False)  # type: ignore[attr-defined]
    bad_mlp.up_proj = nn.Linear(4, 6, bias=False)  # type: ignore[attr-defined]
    bad_mlp.down_proj = nn.Linear(8, 4, bias=False)  # type: ignore[attr-defined]
    bad_l.mlp = bad_mlp  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="shape mismatch"):
        extract_swiglu_layers_v80(bad_m)  # type: ignore[arg-type]

    # terminal_fisher_and_kl remaining guards (M=1 problem_ids, 3D input, w_lm mismatch, n_draws=0)
    h1 = torch.randn((1, 8), dtype=torch.float64)
    wlm = torch.randn((16, 8), dtype=torch.float64)
    assert (
        float(compute_signed_bridge_interaction_v80(h1, h1, h1, wlm, problem_ids=torch.tensor([0]))["kl_p_qp"].item())
        == 0.0
    )
    with pytest.raises(ValueError, match="2D"):
        compute_signed_bridge_interaction_v80(h1.unsqueeze(0), h1, h1, wlm)
    with pytest.raises(ValueError, match="w_lm"):
        compute_signed_bridge_interaction_v80(h1, h1, h1, wlm[:, :4])
    with pytest.raises(ValueError, match="Need M"):
        compute_signed_bridge_interaction_v80(h1[:0], h1[:0], h1[:0], wlm)
    with pytest.raises(ValueError, match="matching d"):
        estimate_terminal_fisher_zero_backprop_v80(h1, torch.ones(8), wlm[:, :4])
    with pytest.raises(ValueError, match="n_draws"):
        estimate_terminal_fisher_zero_backprop_v80(h1, torch.ones(8), wlm, n_draws=0)
    with pytest.raises(ValueError, match="matching d"):
        exact_terminal_fisher_matrix_v80(h1, torch.ones(8), wlm[:, :4])

    # priority_compression & whole_model_compression remaining edge branches
    st1 = stats_in["layer_stats"][1]
    sh_infeas = run_layer27_matched_size_shootout_v80(
        m,
        st1,
        torch.eye(16, dtype=torch.float64),
        u_pre_eval=stats_in["cached_final_u_pre"],
        x_mlp_eval=st1.cached_x,
        h_teacher_eval=stats_in["cached_final_h_norm"],
        u_pre_mlp_eval=None,
        keep_width=16,  # Infeasible matched down-proj rank!
        tier_weights={},
        protected_outputs=st1.cached_y[:2].transpose(0, 1),
        alphas=(0.5, 1.0),
        chunk_v=16,
    )
    assert sh_infeas["primitives"]["ordinary_svd"]["feasible"] is False
    # Teacher-cached Dual Ridge fallback (cal_batches=None) & frontier tie_tol / task_lcb / infeasible
    res_tc = evaluate_whole_model_packed_swiglu_v80(
        m,
        stats_in["layer_stats"],
        batches,
        keep_widths_by_layer={0: 48, 1: 32},
        mode="unweighted_activation_width",
        use_dual_ridge=True,
        cal_batches=None,
        chunk_v=16,
    )
    assert res_tc["dual_ridge_mode"] == "teacher_cached_fallback"
    c_fr = [
        {
            "name": "ok1",
            "bytes": 100,
            "peak_vram_bytes": 120,
            "distortion_u": {"reasoning": 0.02, "world": 0.2},
            "task_lcb": {"reasoning": 0.9},
        },
        {
            "name": "ok2",
            "bytes": 110,
            "peak_vram_bytes": 120,
            "distortion_u": {"reasoning": 0.02, "world": 0.1},
            "task_lcb": {"reasoning": 0.9},
        },
        {
            "name": "bad_vram",
            "bytes": 100,
            "peak_vram_bytes": 500,
            "distortion_u": {"reasoning": 0.01},
            "task_lcb": {"reasoning": 0.9},
        },
        {
            "name": "bad_lcb",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.01},
            "task_lcb": {"reasoning": 0.1},
        },
        {"name": "nan_lcb", "bytes": 100, "peak_vram_bytes": 100, "distortion_u": {"reasoning": 0.01}, "task_lcb": {}},
        {
            "name": "big",
            "bytes": 999,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.01},
            "task_lcb": {"reasoning": 0.9},
        },
        {
            "name": "high_eps",
            "bytes": 100,
            "peak_vram_bytes": 100,
            "distortion_u": {"reasoning": 0.5},
            "task_lcb": {"reasoning": 0.9},
        },
    ]
    fr_tol = solve_epsilon_robust_frontier_v80(
        c_fr,
        byte_budget=150,
        eps_protected={"reasoning": 0.05},
        min_task_lcb={"reasoning": 0.8},
        max_vram_bytes=200,
        tie_tol=1.0e-6,
    )
    assert fr_tol["feasible"] and fr_tol["selected"] == "ok2"
    assert (
        solve_epsilon_robust_frontier_v80(c_fr, byte_budget=10, eps_protected={"reasoning": 0.05})["feasible"] is False
    )
    with pytest.raises(ValueError, match="finite and > 0"):
        solve_epsilon_robust_frontier_v80(c_fr, byte_budget=150, eps_protected={"reasoning": 0.0})
    with pytest.raises(ValueError, match="cover at least one"):
        solve_epsilon_robust_frontier_v80(c_fr, byte_budget=150, eps_protected={"other": 1.0})
    with pytest.raises(ValueError, match="tie_tol"):
        solve_epsilon_robust_frontier_v80(c_fr, byte_budget=150, eps_protected={"reasoning": 0.05}, tie_tol=-1.0)

    # 4. cli manifest error guards & live_hf failure paths
    bad_man1 = tmp_path / "bad1.json"
    bad_man1.write_text("[]", encoding="utf-8")
    fake_tok = SimpleNamespace(encode=lambda s: [] if "empty" in s else list(range(20)), eos_token_id=2)
    with pytest.raises(ValueError, match="items_by_tier"):
        load_locked_corpus_manifest_v80(bad_man1, fake_tok, seq_len=8, device=torch.device("cpu"))
    bad_man2 = tmp_path / "bad2.json"
    bad_man2.write_text(json.dumps({"items_by_tier": {"reasoning": []}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing non-empty"):
        load_locked_corpus_manifest_v80(bad_man2, fake_tok, seq_len=8, device=torch.device("cpu"))
    man_edge = _write_test_manifest(tmp_path / "edge_man.json", cal_n=1, val_n=1, eval_n=1)
    # Test both empty-encode and truncation (len >= seq_len)
    b_trunc = load_locked_corpus_manifest_v80(man_edge, fake_tok, seq_len=8, device=torch.device("cpu"))
    assert b_trunc["cal_batches"]["reasoning"].shape == (1, 8)
    b_emp = load_locked_corpus_manifest_v80(
        man_edge, SimpleNamespace(encode=lambda _s: [], eos_token_id=3), seq_len=8, device=torch.device("cpu")
    )
    assert int(b_emp["cal_batches"]["reasoning"][0, 0].item()) == 3
    assert main(["--live-hf", "--device", "cpu"]) == 1
    # Pre-flight self-test fail in live_hf
    import chord_v80.swiglu_subcircuit.cli as cli_mod

    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli_mod, "run_self_test_v80", lambda: {"self_test_passed": False, "checks": {"x": False}})
    with pytest.raises(RuntimeError, match="self-test FAILED"):
        run_live_hf_swiglu_subcircuit_v80(model_id="org/m", model_revision="a" * 40, corpus_manifest=man_edge)


def test_r3_regressions_and_mutation_killers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 3 complete regression suite + kills ALL 5 Round 2 surviving mutants."""
    import math
    import types

    # Mutant #1 killer: ordinary SVD Frobenius reconstruction error matches exact tail singular values!
    torch.manual_seed(301)
    w_svd = torch.randn((12, 20), dtype=torch.float64)
    u_svd, v_svd = primitive_ordinary_svd_v80(w_svd, 5)
    sv_exact = torch.linalg.svdvals(w_svd)
    expected_tail = float(torch.sqrt(sv_exact[5:].square().sum()).item())
    actual_err = float(torch.linalg.norm(w_svd - u_svd @ v_svd, ord="fro").item())
    assert abs(actual_err - expected_tail) < 1.0e-11 and expected_tail > 0.1

    # Mutant #2 killer: Astra's exact Gram exchange witness (68 -> 26 on k_active=2)!
    r_wit = torch.tensor(
        [[5.0, 0.0, 8.0], [-5.0, 8.0, -6.0], [9.0, -5.0, 7.0], [10.0, -5.0, 0.0]],
        dtype=torch.float64,
    )
    g_wit = (r_wit @ r_wit.transpose(0, 1)).unsqueeze(0)
    b_no_ex = solve_gram_omission_bounds_v80(g_wit, k_active=2, n_exchange_steps=0)
    b_ex = solve_gram_omission_bounds_v80(g_wit, k_active=2, n_exchange_steps=4)
    assert abs(float(b_no_ex["q_upper"][0].item()) - 68.0) < 1.0e-9
    assert abs(float(b_ex["q_upper"][0].item()) - 26.0) < 1.0e-9
    assert float(b_ex["q_upper"][0].item()) < float(b_no_ex["q_upper"][0].item())

    # P1-08: Astra's near-PSD indefinite witness rejected; exact rank-1 accepted; huge 1e200 Gram finite!
    ones4 = torch.ones((4, 1), dtype=torch.float64)
    g_rank1 = (ones4 @ ones4.transpose(0, 1)).unsqueeze(0)
    r1_res = solve_gram_omission_bounds_v80(g_rank1, k_active=2, validate_psd=True)
    assert bool(r1_res["psd_valid"].item()) is True
    # Indefinite perturbation with lam_min ~= -3.98e-9 must be rejected!
    h_neg = torch.tensor(
        [[-39.8, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    g_indef = (ones4 @ ones4.transpose(0, 1) + 1.0e-10 * h_neg).unsqueeze(0)
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_gram_omission_bounds_v80(g_indef, k_active=2, validate_psd=True)
    g_huge = torch.diag(torch.tensor([1.0e200, 2.0e200], dtype=torch.float64)).unsqueeze(0)
    res_huge = solve_gram_omission_bounds_v80(g_huge, k_active=1, validate_psd=True)
    assert math.isfinite(float(res_huge["q_lower"][0].item()))
    assert math.isfinite(float(res_huge["q_upper"][0].item()))
    assert abs(float(res_huge["q_lower"][0].item()) / 1.0e200 - (2.0 / 3.0)) < 1.0e-7
    assert abs(float(res_huge["q_upper"][0].item()) / 1.0e200 - 1.0) < 1.0e-9

    # P1-09: Astra's mixed-scale RRR witness (diag(1, 1e-8), y=[0, 1], ridge=1e-16 -> gain == 0.5, solver_ok=True)
    phi_ms = torch.diag(torch.tensor([1.0, 1.0e-8], dtype=torch.float64))
    om_ms = torch.ones((2, 1), dtype=torch.bool)
    y_ms = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    rrr_ms = fit_mask_conditioned_background_rrr_v80(y_ms, om_ms, phi_ms, rank=1, ridge_lambda=1.0e-16)
    assert bool(rrr_ms["solver_ok"].item()) is True
    assert abs(float(rrr_ms["analytical_obj_gain"].item()) - 0.5) < 1.0e-6
    assert abs(float(rrr_ms["measured_obj_gain"].item()) - 0.5) < 1.0e-6

    # P1-11: Exact 7B rank-16 DP preserves uniform 15-expert baseline (28L, opt_loss==0.0, exact 5,505,024 B GCD)
    b_unit = 5_505_024
    base_b = 3_862_211_584 // 28
    costs_7b = torch.tensor([[base_b - b_unit, base_b, base_b + b_unit]] * 28, dtype=torch.int64)
    losses_7b = torch.tensor([[64.0, 0.0, 0.0]] * 28, dtype=torch.float64)
    dp_7b = solve_moe_layer_budget_dp_v80(losses_7b, costs_7b, byte_budget=int(base_b * 28))
    assert bool(dp_7b["ok"].item()) is True
    assert float(dp_7b["opt_loss"].item()) == 0.0
    assert int(dp_7b["bin_bytes_used"]) == b_unit
    assert int(dp_7b["chosen_total_bytes"].item()) == int(base_b * 28)

    # P0-03: Streamed KL & streamed Fisher (with sample_weights) match exact untiled math!
    torch.manual_seed(302)
    ht = torch.randn((32, 16), dtype=torch.float64)
    ha = ht + 0.15 * torch.randn_like(ht)
    hc = ht + 0.20 * torch.randn_like(ht)
    w_lm_s = torch.randn((64, 16), dtype=torch.float64)
    kl_full = compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm_s, chunk_v=32, max_temp_bytes=16 * 1024 * 1024)
    kl_tiny = compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm_s, chunk_v=16, max_temp_bytes=4096)
    for k_name in ("kl_p_qp", "kl_p_q", "kl_q_qp", "bridge_signed_cross"):
        assert abs(float(kl_full[k_name].item()) - float(kl_tiny[k_name].item())) < 1.0e-12
    rms_w = torch.ones((16,), dtype=torch.float64)
    sw_f = torch.cat([torch.ones(16, dtype=torch.float64), torch.zeros(16, dtype=torch.float64)])
    f_w = estimate_terminal_fisher_zero_backprop_v80(
        ht, rms_w, w_lm_s, chunk_v=16, n_draws=16, max_temp_bytes=4096, sample_weights=sw_f
    )
    assert bool(torch.isfinite(f_w["fisher_matrix"]).all().item())
    with pytest.raises(ValueError, match="sample_weights"):
        estimate_terminal_fisher_zero_backprop_v80(ht, rms_w, w_lm_s, sample_weights=torch.ones(4))
    b_full = estimate_collector_bytes_v80(
        n_selected_layers=28,
        n_cov_layers=1,
        n_tiers=4,
        d_model=3584,
        d_ff=18944,
        sketch_dim=16,
        max_cached_tokens_per_tier=64,
        total_tokens=16384,
        keep_full_final_streams=True,
    )
    b_nofull = estimate_collector_bytes_v80(
        n_selected_layers=28,
        n_cov_layers=1,
        n_tiers=4,
        d_model=3584,
        d_ff=18944,
        sketch_dim=16,
        max_cached_tokens_per_tier=64,
        total_tokens=16384,
        keep_full_final_streams=False,
    )
    assert b_full > b_nofull

    # P1-12 / P2: internal TypeError propagates without use_cache=True retry;
    # non-power-of-2 bisection raises; k_active=0 union = 0.0; overlapping corpus seed "2" succeeds!
    from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
    from chord_v80.swiglu_subcircuit.moe_oracle_and_partition import _balanced_recursive_bisection_v80
    from chord_v80.swiglu_subcircuit.observatory_moe import _score_router_prompt_isolated_v80

    calls_seen: list[dict[str, Any]] = []

    def _boom_backbone(input_ids: torch.Tensor, *, use_cache: bool = True) -> Any:
        calls_seen.append({"use_cache": use_cache})
        raise TypeError("internal bug inside forward")

    m_small = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    bb_s, _ = extract_swiglu_layers_v80(m_small)
    boom_bb = UnwrappedBackboneV80(
        root_model=bb_s.root_model,
        text_backbone=_boom_backbone,  # type: ignore[arg-type]
        decoder_layers=bb_s.decoder_layers,
        final_norm=bb_s.final_norm,
        embed_tokens=bb_s.embed_tokens,
        lm_head=bb_s.lm_head,
        text_config=bb_s.text_config,
        is_vlm_wrapped=False,
        is_tied_embeddings=False,
    )
    with pytest.raises(TypeError, match="internal bug"):
        forward_text_backbone_hidden_v80(boom_bb, torch.zeros((1, 4), dtype=torch.int64))
    assert calls_seen == [{"use_cache": False}]

    with pytest.raises(ValueError, match="power of 2"):
        _balanced_recursive_bisection_v80(torch.randn((12, 4), dtype=torch.float64), n_groups=3)

    obs_k0 = run_swiglu_subcircuit_observatory_v80(
        m_small,
        {t: torch.randint(0, 64, (2, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80},
        {t: torch.randint(0, 64, (2, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80},
        mode="moe",
        moe_w_shared=8,
        moe_n_experts=4,
        moe_k_active=0,
        moe_bg_ranks=(0,),
        chunk_v=16,
        fisher_draws=4,
    )
    assert obs_k0["track2_residual_moe"]["expert_union_stats"]["m=1"]["measured_union_experts"] == 0.0

    # P1-10: prompt_union router scoring isolates prompts (0.0 diff on prompt 0 when last prompt changes!)
    torch.manual_seed(303)
    x_p1 = torch.randn((12, 16), dtype=torch.float64)
    y_p1 = torch.randn((12, 4), dtype=torch.float64)
    r_pu, ok_pu = fit_mixed_signed_ridge_router_v80(x_p1, y_p1, proj_dim=4, mode="prompt_union")
    assert bool(ok_pu.item()) is True
    x_p2 = x_p1.clone()
    x_p2[8:] = x_p2[8:] + 25.0  # Perturb prompt 2 dramatically!
    pidx = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int64)
    sc1 = _score_router_prompt_isolated_v80(r_pu, x_p1, pidx)
    sc2 = _score_router_prompt_isolated_v80(r_pu, x_p2, pidx)
    assert float((sc1[:4] - sc2[:4]).abs().amax().item()) == 0.0
    assert float((sc1[8:] - sc2[8:]).abs().amax().item()) > 1.0e-3

    # P2: Overlapping cross-tier corpus group assignment succeeds for seed "2"!
    ov_items = {
        "reasoning": [StratifiedItemV80("r0", "reasoning", "shared_g", "r0", ())]
        + [StratifiedItemV80(f"r{i}", "reasoning", f"r_only{i}", f"r{i}", ()) for i in (1, 2, 3)],
        "code": [StratifiedItemV80("c0", "code", "shared_g", "c0", ())]
        + [StratifiedItemV80(f"c{i}", "code", f"c_only{i}", f"c{i}", ()) for i in (1, 2)],
        "scaffold": [StratifiedItemV80(f"s{i}", "scaffold", f"s_only{i}", f"s{i}", ()) for i in (0, 1, 2)],
        "world": [StratifiedItemV80(f"w{i}", "world", f"w_only{i}", f"w{i}", ()) for i in (0, 1, 2)],
    }
    ov_splits = build_locked_3way_tier_splits_v80(ov_items, cal_count=1, val_count=1, eval_count=1, seed="2")
    assert len(ov_splits["calibration"]["code"]) == 1

    # P1-02: World-only cached stats produces protected_rank == 0 (never treats world as protected!)
    w_only_b = {"world": torch.randint(0, 64, (2, 8), dtype=torch.int64)}
    w_stats = collect_shared_swiglu_stats_v80(m_small, w_only_b, cov_layer_indices=(1,), collect_output_cov=True)
    sh_w = run_layer27_matched_size_shootout_v80(
        m_small,
        w_stats["layer_stats"][1],
        torch.eye(16, dtype=torch.float64),
        u_pre_eval=w_stats["cached_final_u_pre"],
        x_mlp_eval=w_stats["layer_stats"][1].cached_x,
        h_teacher_eval=w_stats["cached_final_h_norm"],
        keep_width=44,
        tier_weights={"world": 1.0},
        tier_names=("world",),
        chunk_v=16,
    )
    assert sh_w["primitives"]["protected_span_low_rank"]["protected_rank"] == 0

    # P1-05: Missing "world" distortion rejected; separate frontiers_by_cut; invalid cut_fractions rejected!
    miss_cands = [
        {"name": "no_world", "bytes": 100, "distortion_u": {"reasoning": 0.01}},
        {"name": "with_world", "bytes": 100, "distortion_u": {"reasoning": 0.02, "world": 0.05}},
    ]
    fr_mw = solve_epsilon_robust_frontier_v80(miss_cands, byte_budget=100, eps_protected={"reasoning": 0.1})
    assert fr_mw["feasible"] and fr_mw["selected"] == "with_world"
    assert any("missing_distortion_world" in r["reasons"] for r in fr_mw["rejected"])

    cal_b = {t: torch.randint(0, 64, (2, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    val_b = {t: torch.randint(0, 64, (2, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    ev_b = {t: torch.randint(0, 64, (2, 8), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    with pytest.raises(ValueError, match="strictly in"):
        run_swiglu_subcircuit_observatory_v80(m_small, cal_b, ev_b, mode="compression", cut_fractions=(1.5,))
    with pytest.raises(ValueError, match="strictly in"):
        run_swiglu_subcircuit_observatory_v80(m_small, cal_b, ev_b, mode="compression", cut_fractions=(0.0,))

    # Mutant #3 killer + P0-07: bridge changes BOTH uncompressed AND compressed/MoE arms + Layer-27 shootout!
    from contextlib import contextmanager

    @contextmanager
    def _nontrivial_bridge() -> Any:
        orig_w = m_small.model.norm.weight.detach().clone()
        m_small.model.norm.weight.mul_(1.65)
        try:
            yield
        finally:
            m_small.model.norm.weight.copy_(orig_w)

    st_cal_m = collect_shared_swiglu_stats_v80(m_small, cal_b, cov_layer_indices=(1,), collect_output_cov=True)
    cr_2x2 = run_2x2_bridge_compression_crossing_v80(
        m_small,
        st_cal_m["layer_stats"],
        ev_b,
        keep_widths_by_layer={0: 40, 1: 40},
        tier_weights={"reasoning": 4.0, "code": 3.0, "scaffold": 2.0, "world": 0.25},
        bridge_context_factory=_nontrivial_bridge,
        chunk_v=16,
    )
    assert cr_2x2["bridge_evaluated"] is True
    for tn in CAPABILITY_TIERS_V80:
        assert abs(cr_2x2["arm_A_kl"][tn]) > 1.0e-5
        assert abs(cr_2x2["arm_Ac"]["per_tier"][tn]["kl_p_qp"] - cr_2x2["arm_Tc"]["per_tier"][tn]["kl_p_qp"]) > 1.0e-5
        assert abs(cr_2x2["arm_Ac"]["per_tier"][tn]["bridge_signed_cross"]) > 1.0e-5

    # Mutant #4 killer: Force heterogeneous DP & intercept ACTUAL deployed k_active & executed experts!
    import chord_v80.swiglu_subcircuit.observatory_moe as obs_moe_mod

    orig_run_4arm = obs_moe_mod.run_4arm_moe_bridge_factorial_v80
    observed_deployed_k: list[int] = []
    observed_exec_k: list[int] = []

    def _spy_4arm(model_arg: Any, moe_layers: Any, ev_arg: Any, **kw: Any) -> dict[str, Any]:
        observed_deployed_k.extend(int(ml.k_active) for ml in moe_layers.values())
        res_4 = orig_run_4arm(model_arg, moe_layers, ev_arg, **kw)
        observed_exec_k.extend(int(ml.last_forward_experts_per_token) for ml in moe_layers.values())
        return res_4

    orig_dp_s = obs_moe_mod.solve_moe_layer_budget_dp_v80

    def _force_hetero_dp(ol: torch.Tensor, ob: torch.Tensor, **kw: Any) -> dict[str, Any]:
        out_dp = orig_dp_s(ol, ob, **kw)
        out_dp["ok"] = torch.ones((), dtype=torch.bool)
        out_dp["chosen_idx"] = torch.tensor([0, min(2, int(ol.shape[1]) - 1)], dtype=torch.int64)
        return out_dp

    monkeypatch.setattr(obs_moe_mod, "solve_moe_layer_budget_dp_v80", _force_hetero_dp)
    monkeypatch.setattr(obs_moe_mod, "run_4arm_moe_bridge_factorial_v80", _spy_4arm)

    # Also test P0-07 manifest paired controls, scored_masks, problem_ids, corpus_sha256, and observatory execution!
    man_p = _write_test_manifest(tmp_path / "r3_man.json", cal_n=2, val_n=2, eval_n=2)
    fake_tok_r3 = SimpleNamespace(encode=lambda s: [1 + (ord(c) % 60) for c in s[:6]], eos_token_id=0)
    bundle = load_locked_corpus_manifest_v80(man_p, fake_tok_r3, seq_len=10, device=torch.device("cpu"))
    assert len(bundle["corpus_sha256"]) == 64
    assert set(bundle["paired_world_batches"].keys()) == {
        "closed_book",
        "relevant_fact",
        "unrelated_fact",
        "nonce_extract",
    }
    assert int(bundle["cal_scored_masks"]["reasoning"].to(torch.int64).sum().item()) < int(
        bundle["cal_scored_masks"]["reasoning"].numel()
    )
    obs_full = run_swiglu_subcircuit_observatory_v80(
        m_small,
        bundle["cal_batches"],
        bundle["eval_batches"],
        val_batches=bundle["val_batches"],
        cal_scored_masks=bundle["cal_scored_masks"],
        eval_scored_masks=bundle["eval_scored_masks"],
        val_scored_masks=bundle["val_scored_masks"],
        cal_problem_ids=bundle["cal_problem_ids"],
        eval_problem_ids=bundle["eval_problem_ids"],
        paired_world_batches=bundle["paired_world_batches"],
        paired_world_scored_masks=bundle["paired_world_scored_masks"],
        mode="both",
        cut_fractions=(0.05, 0.15),
        eps_protected={"reasoning": 5.0, "code": 5.0, "scaffold": 5.0},
        layer27_keep_width=40,
        chunk_v=16,
        fisher_draws=4,
        moe_w_shared=8,
        moe_n_experts=4,
        moe_k_active=2,
        moe_bg_ranks=(0, 2),
        bridge_context_factory=_nontrivial_bridge,
    )
    # Mutant #3 check on Layer-27 shootout & Track 2 4-arm factorial!
    l27_crosses = [
        abs(p["per_alpha"]["1.00"]["bridge_signed_cross"])
        for p in obs_full["track1_priority_compression"]["layer27_matched_size_shootout"]["primitives"].values()
        if "per_alpha" in p
    ]
    assert max(l27_crosses) > 1.0e-5
    t2_4arm = obs_full["track2_residual_moe"]["factorial_4arm_D_A_M_AM"]
    assert t2_4arm["bridge_evaluated"] is True
    for tn in CAPABILITY_TIERS_V80:
        assert abs(t2_4arm["per_tier"][tn]["kl_AM"] - t2_4arm["per_tier"][tn]["kl_M"]) > 1.0e-5
        assert abs(t2_4arm["per_tier"][tn]["signed_bridge_cross_AM"]) > 1.0e-5
    # Mutant #4 check: heterogeneous deployed & executed k_active match DP!
    assert len(set(observed_deployed_k)) == 2 and observed_deployed_k == observed_exec_k
    # P0-07 & P1-05 checks on report
    assert obs_full["paired_world_controls_eval"]["evaluated"] is True
    assert set(obs_full["paired_world_controls_eval"]["arms"].keys()) == {
        "closed_book",
        "relevant_fact",
        "unrelated_fact",
        "nonce_extract",
    }
    assert set(obs_full["track1_priority_compression"]["frontiers_by_cut"].keys()) == {"5pct", "15pct"}
    assert obs_full["stage0_shared_collector"]["problem_ids_propagated"] is True
    monkeypatch.setattr(obs_moe_mod, "solve_moe_layer_budget_dp_v80", orig_dp_s)
    monkeypatch.setattr(obs_moe_mod, "run_4arm_moe_bridge_factorial_v80", orig_run_4arm)

    # Mutant #5 killer: Explicit val-vs-eval winner flip proves frontier selects VALIDATION winner, NOT eval winner!
    import chord_v80.swiglu_subcircuit.observatory as obs_mod

    orig_eval_wm = obs_mod.evaluate_whole_model_packed_swiglu_v80

    def _flipped_eval(
        model_arg: Any,
        lstats: Any,
        b_map: Any,
        *,
        mode: str = "priority_width",
        use_dual_ridge: bool = False,
        **kw: Any,
    ) -> dict[str, Any]:
        is_val = b_map is val_b
        # On validation, priority_ridge wins cleanly; on evaluation, unweighted wins cleanly!
        if mode == "priority_width" and use_dual_ridge:
            val_d = 0.01 if is_val else 0.90
        elif mode == "unweighted_activation_width":
            val_d = 0.90 if is_val else 0.01
        else:
            val_d = 0.50
        return {
            "compressed_total_bytes": 1000,
            "compressed_swiglu_bytes": 500,
            "per_tier": {t: {"kl_p_qp": val_d} for t in CAPABILITY_TIERS_V80},
        }

    monkeypatch.setattr(obs_mod, "evaluate_whole_model_packed_swiglu_v80", _flipped_eval)
    obs_flip = run_swiglu_subcircuit_observatory_v80(
        m_small,
        cal_b,
        ev_b,
        val_batches=val_b,
        mode="compression",
        cut_fractions=(0.15,),
        eps_protected={"reasoning": 0.2, "code": 0.2, "scaffold": 0.2},
        layer27_keep_width=40,
        chunk_v=16,
        fisher_draws=4,
    )
    assert obs_flip["track1_priority_compression"]["epsilon_robust_frontier"]["selected"] == "priority_ridge_15pct"
    monkeypatch.setattr(obs_mod, "evaluate_whole_model_packed_swiglu_v80", orig_eval_wm)

    # P1-01: Fail-closed on failed eigensolver, failed RRR, failed router, and failed passive spectral!
    monkeypatch.setattr(
        obs_moe_mod,
        "jacobi_eigh_f64",
        lambda c: (
            torch.ones(c.shape[0], dtype=torch.float64),
            torch.eye(c.shape[0], dtype=torch.float64),
            torch.zeros((), dtype=torch.bool),
            torch.zeros((), dtype=torch.int64),
            torch.ones((), dtype=torch.float64),
        ),
    )
    with pytest.raises(RuntimeError, match="failed to converge"):
        obs_moe_mod.shared_input_eigenspace_v80(torch.randn((16, 8), dtype=torch.float64), 4)
    monkeypatch.undo()

    monkeypatch.setattr(
        obs_mod,
        "serialize_passive_spectral_observables_v80",
        lambda _o: {"spectra": {}, "cross_tier_capture": {}, "solver_ok": False},
    )
    with pytest.raises(RuntimeError, match="passive spectral eigensolver failed"):
        run_swiglu_subcircuit_observatory_v80(m_small, cal_b, ev_b, mode="moe", moe_bg_ranks=(0,))
    monkeypatch.undo()

    orig_rrr_fit = obs_moe_mod.fit_mask_conditioned_background_rrr_v80
    monkeypatch.setattr(
        obs_moe_mod,
        "fit_mask_conditioned_background_rrr_v80",
        lambda *a, **k: {**orig_rrr_fit(*a, **k), "solver_ok": torch.zeros((), dtype=torch.bool)},
    )
    with pytest.raises(RuntimeError, match="RRR background solver failed"):
        run_swiglu_subcircuit_observatory_v80(
            m_small, cal_b, ev_b, mode="moe", moe_w_shared=8, moe_n_experts=4, moe_k_active=2, moe_bg_ranks=(2,)
        )
    monkeypatch.undo()

    orig_router_fit = obs_moe_mod.fit_mixed_signed_ridge_router_v80
    monkeypatch.setattr(
        obs_moe_mod,
        "fit_mixed_signed_ridge_router_v80",
        lambda *a, **k: (orig_router_fit(*a, **k)[0], torch.zeros((), dtype=torch.bool)),
    )
    with pytest.raises(RuntimeError, match="router solve failed"):
        run_swiglu_subcircuit_observatory_v80(
            m_small, cal_b, ev_b, mode="moe", moe_w_shared=8, moe_n_experts=4, moe_k_active=2, moe_bg_ranks=(0,)
        )
    monkeypatch.undo()

    # P0-02: Conflicting loaded _commit_hash != expected_rev fails closed in run_live_hf_swiglu_subcircuit_v80!
    import chord_v80.swiglu_subcircuit.cli as cli_mod

    fake_tf = types.ModuleType("transformers")

    class _BadRevTok:
        eos_token_id = 0

        @staticmethod
        def from_pretrained(*_a: Any, **_k: Any) -> Any:
            return _BadRevTok()

        def encode(self, s: str) -> list[int]:
            return [1, 2, 3, 4]

    class _BadRevModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(_commit_hash="b" * 40)

        @staticmethod
        def from_pretrained(*_a: Any, **_k: Any) -> Any:
            return _BadRevModel()

    fake_tf.AutoTokenizer = _BadRevTok  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _BadRevModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli_mod, "run_self_test_v80", lambda: {"self_test_passed": True, "checks": {}})
    monkeypatch.setattr(cli_mod, "_resolve_preload_immutable_revision_v80", lambda _mid, rev: (rev, rev))
    monkeypatch.setattr(cli_mod, "load_locked_corpus_manifest_v80", lambda *_a, **_k: bundle)
    monkeypatch.setattr(nn.Module, "to", lambda self, *_a, **_k: self)
    with pytest.raises(RuntimeError, match="conflicts with pinned revision"):
        run_live_hf_swiglu_subcircuit_v80(
            model_id="org/m", model_revision="a" * 40, corpus_manifest=man_p, device="cuda"
        )


def test_r3_package_ozaki_env_never_masks_strict_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Package import sets Ozaki env vars only before torch init, never masking the live strict check."""
    import importlib

    import chord_v80.swiglu_subcircuit as pkg

    # torch already imported -> environment must stay untouched (strict live check remains meaningful)
    monkeypatch.delenv("CUBLAS_EMULATE_DOUBLE_PRECISION", raising=False)
    monkeypatch.delenv("CUBLAS_EMULATION_STRATEGY", raising=False)
    importlib.reload(pkg)
    assert "CUBLAS_EMULATE_DOUBLE_PRECISION" not in os.environ
    assert "CUBLAS_EMULATION_STRATEGY" not in os.environ

    # torch not yet imported -> package exports both Ozaki env vars before any torch/CUDA init
    monkeypatch.delitem(sys.modules, "torch")
    importlib.reload(pkg)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] == "1"
    assert os.environ["CUBLAS_EMULATION_STRATEGY"] == "performant"


def test_r4_hardening_padding_psd_purity_and_backtracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 4 complete closure tests: P0-03/04/07/08, P1-01/04/05/08/13/15."""
    import itertools

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    from chord_v80.numerics.purity_spy import FOUR_DTYPES_V80
    from chord_v80.swiglu_subcircuit.self_test import _StrictLiftFreshFakeSpyV80

    # 1. P1-08: Astra R3 exact counterexample rejected + borderline eps certified + integer Grams accepted!
    h_r3 = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.7, -0.5], [1.0, 2.7, 2.0, -2.2], [1.0, -0.5, -2.2, 2.0]],
        dtype=torch.float64,
    )
    ones4 = torch.ones((4, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_gram_omission_bounds_v80((ones4 + 8.0e-11 * h_r3).unsqueeze(0), k_active=2, validate_psd=True)
    for eps in (2.0e-11, 5.0e-12):
        g_b = (ones4 + eps * h_r3).unsqueeze(0)
        res_b = solve_gram_omission_bounds_v80(g_b, k_active=2, validate_psd=True)
        opt_b = min(float(g_b[0][list(c)][:, list(c)].sum().item()) for c in itertools.combinations(range(4), 2))
        assert float(res_b["q_lower"][0].item()) <= opt_b + 1.0e-15
    torch.manual_seed(404)
    for n_e in (4, 6):
        r_int = torch.randint(-15, 16, (50, n_e, 3), dtype=torch.float64)
        g_int = torch.einsum("mnd,mpd->mnp", r_int, r_int)
        res_int = solve_gram_omission_bounds_v80(g_int, k_active=n_e // 2, residuals=r_int, validate_psd=True)
        assert bool(res_int["psd_valid"].all().item())

    # 2. P0-04: Reject non-integer active_indices & over-budget / non-bool active_mask!
    torch.manual_seed(405)
    gp = nn.Linear(8, 32, bias=False, dtype=torch.float64)
    up = nn.Linear(8, 32, bias=False, dtype=torch.float64)
    dp = nn.Linear(32, 8, bias=False, dtype=torch.float64)
    moe2 = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp, up, dp, torch.arange(4), torch.arange(4, 32).reshape(4, 7), k_active=2
    )
    x_m = torch.randn((4, 8), dtype=torch.float64)
    with pytest.raises(ValueError, match="integer tensor"):
        moe2(x_m, active_indices=torch.tensor([[-0.5, 2.0]]).expand(4, 2))
    with pytest.raises(ValueError, match="integer tensor"):
        moe2(x_m, active_indices=torch.tensor([[True, False]]).expand(4, 2))
    with pytest.raises(ValueError, match="dtype=torch.bool"):
        moe2(x_m, active_mask=torch.ones((4, 4), dtype=torch.int64))
    with pytest.raises(ValueError, match="exceeds layer k_active=2"):
        moe2(x_m, active_mask=torch.ones((4, 4), dtype=torch.bool))

    # 3. P0-07: Exact padding invariance (0.0 diff!), problem-ID sensitivity, & NO duplicate final_norm on bridge!
    torch.manual_seed(406)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    with torch.no_grad():
        m.model.norm.weight.copy_(torch.linspace(0.5, 2.5, 16))
    cal_b = {t: torch.randint(1, 60, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    ev_b1 = {t: torch.randint(1, 60, (2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    ev_b2 = {t: b.clone() for t, b in ev_b1.items()}
    sc_mask = {t: torch.tensor([[True] * 6 + [False] * 4, [True] * 7 + [False] * 3]) for t in CAPABILITY_TIERS_V80}
    for t in CAPABILITY_TIERS_V80:
        ev_b2[t][0, 6:] = torch.tensor([61, 62, 63, 61])
        ev_b2[t][1, 7:] = torch.tensor([63, 62, 61])
    pw1 = {
        a: torch.randint(1, 60, (2, 10), dtype=torch.int64)
        for a in ("closed_book", "relevant_fact", "unrelated_fact", "nonce_extract")
    }
    pw2 = {a: b.clone() for a, b in pw1.items()}
    pwm = {a: torch.tensor([[True] * 6 + [False] * 4, [True] * 7 + [False] * 3]) for a in pw1}
    for a in pw2:
        pw2[a][0, 6:] = torch.tensor([61, 62, 63, 61])
        pw2[a][1, 7:] = torch.tensor([63, 62, 61])
    pid_sep = {t: torch.tensor([[0] * 10, [1] * 10], dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    pid_zero = {t: torch.zeros((2, 10), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}

    @contextmanager
    def _bridge_ctx() -> Any:
        orig_w = m.model.layers[0].self_attn.o_proj.weight.detach().clone()
        with torch.no_grad():
            m.model.layers[0].self_attn.o_proj.weight.mul_(1.25)
        try:
            yield
        finally:
            with torch.no_grad():
                m.model.layers[0].self_attn.o_proj.weight.copy_(orig_w)

    kw_r12: dict[str, Any] = {
        "cal_scored_masks": sc_mask,
        "eval_scored_masks": sc_mask,
        "cal_problem_ids": pid_sep,
        "eval_problem_ids": pid_sep,
        "paired_world_scored_masks": pwm,
        "mode": "both",
        "cut_fractions": (0.049, 0.051),
        "eps_protected": {"reasoning": 5.0, "code": 5.0, "scaffold": 5.0},
        "layer27_keep_width": 40,
        "chunk_v": 16,
        "fisher_draws": 4,
        "moe_w_shared": 8,
        "moe_n_experts": 4,
        "moe_k_active": 2,
        "moe_bg_ranks": (0, 2),
        "bridge_context_factory": _bridge_ctx,
    }
    r1 = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b1, paired_world_batches=pw1, **kw_r12)
    r2 = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b2, paired_world_batches=pw2, **kw_r12)
    r3 = run_swiglu_subcircuit_observatory_v80(
        m,
        cal_b,
        ev_b1,
        cal_scored_masks=sc_mask,
        eval_scored_masks=sc_mask,
        cal_problem_ids=pid_sep,
        eval_problem_ids=pid_zero,
        paired_world_batches=pw1,
        mode="compression",
        cut_fractions=(0.15,),
        layer27_keep_width=None,
        chunk_v=16,
        fisher_draws=4,
    )
    # P1-05: 0.049 and 0.051 stay distinct!
    assert set(r1["track1_priority_compression"]["frontiers_by_cut"].keys()) == {"4.9pct", "5.1pct"}
    # Padding perturbations produce 0.0 change across compression, MoE, paired-world, and frontier!
    a1_r = r1["track1_priority_compression"]["whole_model_packed_arms"]["priority_4.9pct"]["per_tier"]["reasoning"]
    a2_r = r2["track1_priority_compression"]["whole_model_packed_arms"]["priority_4.9pct"]["per_tier"]["reasoning"]
    assert abs(a1_r["kl_p_qp"] - a2_r["kl_p_qp"]) < 1.0e-13
    f1_m = r1["track2_residual_moe"]["factorial_4arm_D_A_M_AM"]["per_tier"]["reasoning"]["kl_M"]
    f2_m = r2["track2_residual_moe"]["factorial_4arm_D_A_M_AM"]["per_tier"]["reasoning"]["kl_M"]
    assert abs(f1_m - f2_m) < 1.0e-13
    p1_rf = r1["paired_world_controls_eval"]["kl_closed_book_to_arm"]["relevant_fact"]
    p2_rf = r2["paired_world_controls_eval"]["kl_closed_book_to_arm"]["relevant_fact"]
    assert abs(p1_rf - p2_rf) < 1.0e-13
    # P0-07b: No duplicate final_norm on paired_world_controls_eval under nonuniform norm weights!
    with torch.no_grad():
        h_cb_ref = forward_text_backbone_hidden_v80(m, pw1["closed_book"]).reshape(-1, 16)
        h_rf_ref = forward_text_backbone_hidden_v80(m, pw1["relevant_fact"]).reshape(-1, 16)
        kw_pw = {"scored_mask": pwm["relevant_fact"].reshape(-1), "chunk_v": 16}
        pw_ref = compute_signed_bridge_interaction_v80(h_cb_ref, h_cb_ref, h_rf_ref, m.lm_head.weight, **kw_pw)[
            "kl_p_qp"
        ]
        h_cb_n, h_rf_n = m.model.norm(h_cb_ref), m.model.norm(h_rf_ref)
        pw_dbl = compute_signed_bridge_interaction_v80(h_cb_n, h_cb_n, h_rf_n, m.lm_head.weight, **kw_pw)["kl_p_qp"]
    assert abs(p1_rf - pw_ref) < 1.0e-13 and abs(p1_rf - pw_dbl) > 1.0e-4
    # Problem-ID change measurably updates evaluation KL!
    st_r4 = collect_shared_swiglu_stats_v80(m, cal_b, scored_masks=sc_mask)["layer_stats"]
    kw_15: dict[str, Any] = {
        "keep_widths_by_layer": {0: 40, 1: 40},
        "mode": "priority_width",
        "tier_weights": {"reasoning": 4.0, "code": 3.0, "scaffold": 2.0, "world": 0.25},
        "eval_scored_masks": sc_mask,
        "chunk_v": 16,
    }
    r1_15 = evaluate_whole_model_packed_swiglu_v80(m, st_r4, ev_b1, eval_problem_ids=pid_sep, **kw_15)
    r3_15 = evaluate_whole_model_packed_swiglu_v80(m, st_r4, ev_b1, eval_problem_ids=pid_zero, **kw_15)
    assert abs(r1_15["per_tier"]["reasoning"]["kl_p_qp"] - r3_15["per_tier"]["reasoning"]["kl_p_qp"]) > 1.0e-8
    assert (
        r3["track1_priority_compression"]["whole_model_packed_arms"]["priority_15pct"]["per_tier"]["reasoning"][
            "kl_p_qp"
        ]
        >= 0.0
    )

    # 4. P1-04: Mismatched max_cal_tokens_per_tier captures genuine teacher-state outputs (NOT dense-on-student)!
    st_small = collect_shared_swiglu_stats_v80(m, cal_b, max_cached_tokens_per_tier=4)["layer_stats"]
    res_mis = evaluate_whole_model_packed_swiglu_v80(
        m,
        st_small,
        ev_b1,
        keep_widths_by_layer={0: 36, 1: 36},
        mode="priority_width",
        tier_weights={"reasoning": 4.0, "code": 3.0, "scaffold": 2.0, "world": 0.25},
        use_dual_ridge=True,
        cal_batches=cal_b,
        max_cal_tokens_per_tier=12,
        max_batch_tokens=16,
        chunk_v=16,
    )
    assert res_mis["dual_ridge_mode"] == "sequential_student_state"

    # 5. P1-05 / P2: Reject infeasible 90% cut, duplicate cuts, & min_task_lcb without candidate_task_lcbs!
    with pytest.raises(ValueError, match="Duplicate cut_fraction"):
        run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b1, mode="compression", cut_fractions=(0.05, 0.05))
    with pytest.raises(ValueError, match="Infeasible whole-model cut_fraction"):
        run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b1, mode="compression", cut_fractions=(0.90,))
    with pytest.raises(ValueError, match="candidate_task_lcbs"):
        run_swiglu_subcircuit_observatory_v80(
            m, cal_b, ev_b1, mode="compression", cut_fractions=(0.15,), min_task_lcb={"reasoning": 0.8}
        )

    # 6. P1-01: Compression eigensolver/SVD failures fail closed!
    import chord_v80.swiglu_subcircuit.priority_primitives as pp_mod

    w_t, m_t = torch.randn((8, 16), dtype=torch.float64), torch.eye(8, dtype=torch.float64)
    z_f = torch.zeros((), dtype=torch.bool)
    bad_svd = lambda a, rank=1: (  # noqa: E731
        torch.zeros((a.shape[0], rank), dtype=torch.float64),
        torch.zeros((rank,), dtype=torch.float64),
        torch.zeros((a.shape[1], rank), dtype=torch.float64),
        z_f,
    )
    bad_eigh = lambda a: (  # noqa: E731
        torch.ones(a.shape[0], dtype=torch.float64),
        torch.eye(a.shape[0], dtype=torch.float64),
        z_f,
        torch.zeros((), dtype=torch.int64),
        torch.ones((), dtype=torch.float64),
    )
    monkeypatch.setattr(pp_mod, "jacobi_svd_f64", bad_svd)
    with pytest.raises(RuntimeError, match="jacobi_svd_f64 failed"):
        pp_mod.primitive_ordinary_svd_v80(w_t, 4)
    monkeypatch.undo()
    monkeypatch.setattr(pp_mod, "jacobi_eigh_f64", bad_eigh)
    with pytest.raises(RuntimeError, match="jacobi_eigh_f64 failed"):
        pp_mod.primitive_onesided_asvd_v80(w_t, m_t, 4)
    with pytest.raises(RuntimeError, match="B-metric eigensolve failed"):
        pp_mod.primitive_output_gram_fisher_svd_v80(w_t, m_t, m_t, 4)
    with pytest.raises(RuntimeError, match="B-metric eigensolve failed"):
        pp_mod.primitive_protected_span_low_rank_v80(w_t, m_t, m_t, torch.randn((8, 2), dtype=torch.float64), 4)
    monkeypatch.undo()
    call_n, orig_eigh = {"n": 0}, pp_mod.jacobi_eigh_f64

    def _fail_second_eigh(a: torch.Tensor) -> Any:
        call_n["n"] += 1
        return bad_eigh(a) if call_n["n"] == 2 else orig_eigh(a)

    monkeypatch.setattr(pp_mod, "jacobi_eigh_f64", _fail_second_eigh)
    with pytest.raises(RuntimeError, match="whitened Gram eigensolve failed"):
        pp_mod.primitive_output_gram_fisher_svd_v80(w_t, m_t, m_t, 4)
    call_n["n"] = 0
    with pytest.raises(RuntimeError, match="complement eigensolve failed"):
        pp_mod.primitive_protected_span_low_rank_v80(w_t, m_t, m_t, torch.randn((8, 2), dtype=torch.float64), 4)
    monkeypatch.undo()

    # 7. P1-13: Complete backtracking solves tricky 4-tier overlapping-group graph for ALL seeds!
    tricky = {
        t: [
            StratifiedItemV80(f"{t[0]}1", t, g1, f"{t[0]}q1", ()),
            StratifiedItemV80(f"{t[0]}2", t, g2, f"{t[0]}q2", ()),
        ]
        for t, g1, g2 in (
            ("reasoning", "g1", "g2"),
            ("code", "g2", "g3"),
            ("scaffold", "g3", "g4"),
            ("world", "g1", "g4"),
        )
    }
    for sd in ("0", "1", "2", "3", "4"):
        sp_ok = build_locked_3way_tier_splits_v80(tricky, cal_count=1, val_count=0, eval_count=0, seed=sd)
        assert all(len(sp_ok["calibration"][t]) == 1 for t in CAPABILITY_TIERS_V80)

    # 8. P0-08 / P1-15: ZERO _local_scalar_dense / lift_fresh on unmodified smoke + 4-dtype FakeCUDA full orchestration!
    lsd_ops: list[str] = []

    class _ZeroSyncSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            s = str(func)
            if "_local_scalar_dense" in s or "lift_fresh" in s:
                lsd_ops.append(s)
            return func(*args, **(kwargs or {}))

    with _ZeroSyncSpy():
        run_smoke_v80(mode="both", device="cpu")
    assert lsd_ops == []

    man_f = _write_test_manifest(tmp_path / "r4_fake.json", cal_n=1, val_n=1, eval_n=1)
    ftok_f = SimpleNamespace(encode=lambda s: [1, 2, 3], eos_token_id=0)
    for dt_name, dt in FOUR_DTYPES_V80:
        old_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dt)
            with FakeTensorMode():
                dev_c = torch.device("cuda:0")
                with torch.device("cuda:0"):
                    mf = MiniSwiGLUGqaModelV80(
                        vocab_size=16, d_model=4, d_ff=12, n_layers=2, num_heads=2, num_kv_heads=1
                    )
                with _StrictLiftFreshFakeSpyV80(expected_device="cuda:0") as sp_f:
                    bf = load_locked_corpus_manifest_v80(man_f, ftok_f, seq_len=4, device=dev_c)
                    run_swiglu_subcircuit_observatory_v80(
                        mf,
                        bf["cal_batches"],
                        bf["eval_batches"],
                        val_batches=bf["val_batches"],
                        cal_scored_masks=bf["cal_scored_masks"],
                        eval_scored_masks=bf["eval_scored_masks"],
                        val_scored_masks=bf["val_scored_masks"],
                        cal_problem_ids=bf["cal_problem_ids"],
                        val_problem_ids=bf["val_problem_ids"],
                        eval_problem_ids=bf["eval_problem_ids"],
                        paired_world_batches=bf["paired_world_batches"],
                        paired_world_scored_masks=bf["paired_world_scored_masks"],
                        mode="both",
                        cut_fractions=(0.15,),
                        layer27_keep_width=10,
                        chunk_v=8,
                        fisher_draws=2,
                        max_cached_tokens_per_tier=4,
                        moe_w_shared=4,
                        moe_n_experts=2,
                        moe_k_active=1,
                        moe_bg_ranks=(0, 2),
                    )
                assert sp_f.violations == [], f"FakeCUDA {dt_name} violations: {sp_f.violations[:5]}"
        finally:
            torch.set_default_dtype(old_dt)


def test_r5_closure_and_mutation_killers() -> None:
    """Round 5 complete closure + BOTH R4 mutation killers (P0-03/07, P1-04/05/08/13/15)."""
    import itertools

    from chord_v80.swiglu_subcircuit.observatory import _format_cut_label_v80
    from chord_v80.swiglu_subcircuit.spectral_diagnostics import gather_aligned_tier_rows_v80

    # 1. Mutation Killer #2 (P1-08 pivot selection): R = [[1,0],[1,0],[0,1],[0,1]] -> G = R R^T MUST pass!
    r_piv = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]], dtype=torch.float64)
    g_piv = torch.einsum("mnd,mpd->mnp", r_piv, r_piv)
    res_piv = solve_gram_omission_bounds_v80(g_piv, k_active=2, validate_psd=True)
    assert bool(res_piv["psd_valid"].all().item())

    # 2. P1-08 Signed-cancellation near-PSD witness: v = (1,1,-1,-1), G = v v^T - 1e-11 I_4, k_active = 2!
    v_s = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    g_neg = (torch.outer(v_s, v_s) - 1.0e-11 * torch.eye(4, dtype=torch.float64)).unsqueeze(0)
    res_neg = solve_gram_omission_bounds_v80(g_neg, k_active=2, validate_psd=True)
    opt_neg = min(float(g_neg[0][list(c)][:, list(c)].sum().item()) for c in itertools.combinations(range(4), 2))
    assert bool(res_neg["psd_valid"][0].item())
    assert opt_neg < -1.0e-11
    assert float(res_neg["q_lower"][0].item()) <= opt_neg <= float(res_neg["q_upper"][0].item())
    assert float(res_neg["q_upper"][0].item()) <= opt_neg + 1.0e-13

    # 3. P1-13: Preserve alternative (group, question) edges + transposed + 256 items/tier iterative stack!
    base_sw = {
        "scaffold": [StratifiedItemV80("s1", "scaffold", "g3", "q3", ())],
        "world": [StratifiedItemV80("w1", "world", "g4", "q4", ())],
    }
    r1_it = StratifiedItemV80("r1", "reasoning", "g1", "q1", ())
    alt_g = {
        **base_sw,
        "reasoning": [r1_it, StratifiedItemV80("r2", "reasoning", "g1", "q2", ())],
        "code": [StratifiedItemV80("c1", "code", "g2", "q1", ())],
    }
    alt_t = {
        **base_sw,
        "reasoning": [r1_it, StratifiedItemV80("r2", "reasoning", "g2", "q1", ())],
        "code": [StratifiedItemV80("c1", "code", "g1", "q2", ())],
    }
    kw_s = {"cal_count": 1, "val_count": 0, "eval_count": 0}
    for sd in map(str, range(8)):
        assert build_locked_3way_tier_splits_v80(alt_g, seed=sd, **kw_s)["calibration"]["reasoning"][0].item_id == "r2"
        assert build_locked_3way_tier_splits_v80(alt_t, seed=sd, **kw_s)["calibration"]["reasoning"][0].item_id == "r2"
    big_items = {
        t: [StratifiedItemV80(f"{t}_{i}", t, f"g_{t}_{i}", f"q_{t}_{i}", ()) for i in range(260)]
        for t in CAPABILITY_TIERS_V80
    }
    sp_big = build_locked_3way_tier_splits_v80(big_items, cal_count=128, val_count=64, eval_count=64, seed="0")
    assert all(
        len(sp_big["calibration"][t]) == 128 and len(sp_big["evaluation"][t]) == 64 for t in CAPABILITY_TIERS_V80
    )
    infeas_g = {**base_sw, "reasoning": [r1_it], "code": [StratifiedItemV80("c1", "code", "g1", "q2", ())]}
    with pytest.raises(ValueError, match="No disjoint cross-tier assignment"):
        build_locked_3way_tier_splits_v80(infeas_g, cal_count=1, val_count=0, eval_count=0, seed="0")

    # 4. P1-05: Lossless cut labels (0.1500001 vs 0.1500002 do NOT collide!)
    assert _format_cut_label_v80(0.1500001) == "15.00001pct"
    assert _format_cut_label_v80(0.1500002) == "15.00002pct"

    # 5. P0-07 + P1-04 + Mutation Killer #1 (direct shootout nonuniform-RMSNorm + padded multi-prompt alignment!)
    torch.manual_seed(505)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    with torch.no_grad():
        m.model.norm.weight.copy_(torch.linspace(0.5, 2.5, 16))
    cal_b1 = {t: torch.randint(1, 50, (4, 16), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    cal_b2 = {t: b.clone() for t, b in cal_b1.items()}
    val_b1 = {t: torch.randint(1, 50, (4, 16), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    val_b2 = {t: b.clone() for t, b in val_b1.items()}
    ev_b1 = {t: torch.randint(1, 50, (4, 16), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    ev_b2 = {t: b.clone() for t, b in ev_b1.items()}
    sc = {
        t: torch.tensor(
            [[True] * 4 + [False] * 12, [True] * 6 + [False] * 10, [True] * 4 + [False] * 12, [True] * 6 + [False] * 10]
        )
        for t in CAPABILITY_TIERS_V80
    }
    for t in CAPABILITY_TIERS_V80:
        cal_b2[t][~sc[t]] = val_b2[t][~sc[t]] = ev_b2[t][~sc[t]] = 63

    @contextmanager
    def _bctx() -> Any:
        w0 = m.model.layers[0].self_attn.o_proj.weight.detach().clone()
        with torch.no_grad():
            m.model.layers[0].self_attn.o_proj.weight.mul_(1.3)
        try:
            yield
        finally:
            with torch.no_grad():
                m.model.layers[0].self_attn.o_proj.weight.copy_(w0)

    kw_both: dict[str, Any] = {
        "cal_scored_masks": sc,
        "val_scored_masks": sc,
        "eval_scored_masks": sc,
        "mode": "both",
        "cut_fractions": (0.1500001, 0.1500002),
        "max_cached_tokens_per_tier": 8,
        "chunk_v": 16,
        "fisher_draws": 2,
        "moe_w_shared": 8,
        "moe_n_experts": 4,
        "moe_k_active": 2,
        "moe_bg_ranks": (0, 2),
        "bridge_context_factory": _bctx,
    }
    o1 = run_swiglu_subcircuit_observatory_v80(m, cal_b1, ev_b1, val_batches=val_b1, **kw_both)
    o2 = run_swiglu_subcircuit_observatory_v80(m, cal_b2, ev_b2, val_batches=val_b2, **kw_both)
    assert set(o1["track1_priority_compression"]["frontiers_by_cut"].keys()) == {"15.00001pct", "15.00002pct"}
    # MoE rank selection, sweep, all 5 routers, and factorial KL are strictly 0.0-drift under cal/val/eval padding!
    t2_1, t2_2 = o1["track2_residual_moe"], o2["track2_residual_moe"]
    assert t2_1["layout"]["bg_rank"] == t2_2["layout"]["bg_rank"]
    for rk in t2_1["rrr_rank_sweep"]:
        assert abs(t2_1["rrr_rank_sweep"][rk]["sel_rel_l2"] - t2_2["rrr_rank_sweep"][rk]["sel_rel_l2"]) < 1.0e-13
    for rm in ("static", "linear", "quadratic", "mixed_signed", "prompt_union"):
        assert (
            abs(t2_1["router_comparison"][rm]["eval_rel_l2"] - t2_2["router_comparison"][rm]["eval_rel_l2"]) < 1.0e-13
        )
    kl_m1 = t2_1["factorial_4arm_D_A_M_AM"]["per_tier"]["reasoning"]["kl_M"]
    kl_m2 = t2_2["factorial_4arm_D_A_M_AM"]["per_tier"]["reasoning"]["kl_M"]
    assert abs(kl_m1 - kl_m2) < 1.0e-13
    p1_w = o1["track1_priority_compression"]["layer27_matched_size_shootout"]["primitives"]["priority_width"]
    p2_w = o2["track1_priority_compression"]["layer27_matched_size_shootout"]["primitives"]["priority_width"]
    sh1, sh2 = p1_w["per_alpha"]["1.00"], p2_w["per_alpha"]["1.00"]
    assert (
        abs(sh1["kl_p_q"] - sh2["kl_p_q"]) < 1.0e-13
        and abs(sh1["bridge_signed_cross"] - sh2["bridge_signed_cross"]) < 1.0e-13
    )
    a1 = o1["track1_priority_compression"]["whole_model_packed_arms"]["priority_ridge_15.00001pct"]["per_tier"]
    a2 = o2["track1_priority_compression"]["whole_model_packed_arms"]["priority_ridge_15.00001pct"]["per_tier"]
    assert abs(a1["reasoning"]["kl_p_qp"] - a2["reasoning"]["kl_p_qp"]) < 1.0e-13

    # Mutation Killer #1: Shootout kl_p_q matches un-double-normed aligned bridge hidden states (< 1e-13)
    ev_st = collect_shared_swiglu_stats_v80(m, ev_b1, scored_masks=sc, max_cached_tokens_per_tier=8)
    br_rows: list[torch.Tensor] = []
    with _bctx(), torch.no_grad():
        for tn in ev_st["tier_names"]:
            src_t = ev_st["cached_source_flat_idx_by_tier"][tn]
            h_f = forward_text_backbone_hidden_v80(m, ev_b1[tn]).reshape(-1, 16)
            br_rows.append(
                gather_aligned_tier_rows_v80(
                    h_f, src_t, 0, int(h_f.shape[0]), torch.zeros((int(src_t.numel()), 16), dtype=h_f.dtype)
                )
            )
    h_br_ref, h_fn = torch.cat(br_rows, dim=0), ev_st["cached_final_h_norm"]
    kw_br: dict[str, Any] = {
        "scored_mask": ev_st["cached_final_scored_mask"],
        "problem_ids": ev_st["cached_final_problem_ids"],
        "chunk_v": 16,
    }
    with torch.no_grad():
        sh_ref = compute_signed_bridge_interaction_v80(h_fn, h_br_ref, h_fn, m.lm_head.weight, **kw_br)["kl_p_q"]
        sh_dbl = compute_signed_bridge_interaction_v80(h_fn, m.model.norm(h_br_ref), h_fn, m.lm_head.weight, **kw_br)[
            "kl_p_q"
        ]
    assert abs(sh1["kl_p_q"] - float(sh_ref.item())) < 1.0e-13 and abs(sh1["kl_p_q"] - float(sh_dbl.item())) > 1.0e-3

    # 6. P0-03: Candidate-specific pre-execution VRAM admission rejects over-budget ridge arm!
    kw_v: dict[str, Any] = {
        "cal_scored_masks": sc,
        "eval_scored_masks": sc,
        "mode": "compression",
        "cut_fractions": (0.15,),
        "eps_protected": {"reasoning": 5.0, "code": 5.0, "scaffold": 5.0},
        "chunk_v": 16,
        "fisher_draws": 2,
        "max_cached_tokens_per_tier": 16,
    }
    o_pr = run_swiglu_subcircuit_observatory_v80(m, cal_b1, ev_b1, **kw_v)
    arms_pr = o_pr["track1_priority_compression"]["whole_model_packed_arms"]
    nr_v15, rd_v15 = (
        int(arms_pr["priority_15pct"]["estimated_peak_vram_bytes"]),
        int(arms_pr["priority_ridge_15pct"]["estimated_peak_vram_bytes"]),
    )
    assert nr_v15 < rd_v15
    o_v1 = run_swiglu_subcircuit_observatory_v80(m, cal_b1, ev_b1, max_vram_bytes=nr_v15, **kw_v)
    f_v1 = o_v1["track1_priority_compression"]["epsilon_robust_frontier"]
    rej_v1 = {r["name"]: r["reasons"] for r in f_v1["rejected"]}
    assert "priority_ridge_15pct" in rej_v1 and "exceeds_vram_budget" in rej_v1["priority_ridge_15pct"]
    assert (
        o_v1["track1_priority_compression"]["whole_model_packed_arms"]["priority_ridge_15pct"][
            "skipped_over_vram_budget"
        ]
        is True
    )
    assert f_v1["feasible"] is True and f_v1["selected"] != "priority_ridge_15pct"
    lcbs_v2 = {
        k: {"reasoning": 0.9 if k == "priority_ridge_15pct" else 0.4}
        for k in ("priority_ridge_15pct", "priority_15pct", "unweighted_15pct", "neg_swapped_15pct")
    }
    o_v2 = run_swiglu_subcircuit_observatory_v80(
        m, cal_b1, ev_b1, max_vram_bytes=nr_v15, candidate_task_lcbs=lcbs_v2, min_task_lcb={"reasoning": 0.8}, **kw_v
    )
    assert o_v2["track1_priority_compression"]["epsilon_robust_frontier"]["feasible"] is False


def test_r6_vram_rounding_and_rank_mask_killer() -> None:
    """Round 6–8 closure: strict rational Gram intervals, traced residency (NR/ridge/KL/bridge) & mutant killers."""
    import itertools
    import weakref
    from contextlib import nullcontext
    from fractions import Fraction

    from torch.utils._python_dispatch import TorchDispatchMode

    import chord_v80.swiglu_subcircuit.observatory as obs_mod
    import chord_v80.swiglu_subcircuit.whole_model_compression as wmc_mod
    from chord_v80.swiglu_subcircuit.spectral_diagnostics import (
        estimate_compression_arm_peak_vram_v80,
        max_microbatch_tokens_v80,
    )

    # 1. P1-08a/b + P1-R7-01 + P1-R8-01 + P1-R9-01/02: Strict exact-rational bounds (subnormals, 2**511, FP32, NaN!)
    x_s, d_s, a_big = 2.0**-498, 2.0**-540, 2.0**511
    for vals, k_act in (
        ([134217728, 150994944, 167772160, 1, 184549376, 13], 3),
        ([134217728, 150994944, 167772160, 1, 184549376, 13], 0),
        ([536870912, 7], 0),
        ([2**54, 1, -(2**54), -1], 0),
        ([2**27, 1, 2**28], 1),
        ([2**54, 1, -(2**54), 2**56], 1),
        ([x_s, -(x_s + d_s)], 0),
        ([x_s, -(x_s + d_s), 3.0 * x_s], 1),
        ([1.0e-150, -1.0000000001e-150], 0),
        ([1.25 * 2.0**-537] * 6, 1),
        ([1.875 * 2.0**-537] * 4, 1),
        ([1.25 * 2.0**-537] * 8, 2),
        ([1.5 * a_big, 1.0], 1),
        ([a_big, -a_big], 0),
        ([a_big, a_big, a_big, a_big], 3),
    ):
        v_t = torch.tensor(vals, dtype=torch.float64)
        g_t, r_t = torch.outer(v_t, v_t).unsqueeze(0), v_t.view(1, len(vals), 1)
        fvals = [Fraction(float(z)) for z in vals]
        combs = list(itertools.combinations(range(len(vals)), len(vals) - k_act))
        ex_r = min(sum(fvals[i] for i in c) ** 2 for c in combs)
        ex_g = min(sum(Fraction(float(g_t[0, i, j].item())) for i in c for j in c) for c in combs)
        for kw, ex in (({}, ex_g), ({"residuals": r_t}, ex_r)):
            out = solve_gram_omission_bounds_v80(g_t, k_active=k_act, validate_psd=True, **kw)
            assert (
                bool(out["psd_valid"][0].item())
                and torch.isfinite(out["q_lower"]).all()
                and torch.isfinite(out["q_upper"]).all()
            )
            assert Fraction(float(out["q_lower"][0].item())) <= ex <= Fraction(float(out["q_upper"][0].item()))
    # P2-R9-03 (1.1 FP32 rounding), P2-R9-02 (d_res=256 error term), P2-R9-01 (NaN/Inf), P1-R9-02 (overflow)
    v_fp = torch.full((4,), 1.1, dtype=torch.float64)
    o_fp = solve_gram_omission_bounds_v80(
        torch.outer(v_fp, v_fp).unsqueeze(0).to(torch.float32),
        k_active=1,
        validate_psd=True,
        residuals=v_fp.view(1, 4, 1),
    )
    assert (
        Fraction(float(o_fp["q_lower"][0].item()))
        <= (3 * Fraction(1.1)) ** 2
        <= Fraction(float(o_fp["q_upper"][0].item()))
    )
    r_hd = torch.ones((1, 4, 256), dtype=torch.float64)
    o_hd = solve_gram_omission_bounds_v80(
        torch.einsum("mnd,mpd->mnp", r_hd, r_hd), k_active=1, validate_psd=True, residuals=r_hd
    )
    assert 8.0e-10 < (2304.0 - float(o_hd["q_lower"][0].item())) < 1.0e-7 and float(o_hd["q_upper"][0].item()) >= 2304.0
    g_id2 = torch.eye(2, dtype=torch.float64).unsqueeze(0)
    # P2-R9-01: test k_active == E (h_omit == 0!) & k_active == 1 with NaN/Inf residuals matching PSD/finite guard!
    for bad_r, k_bad in ((float("nan"), 2), (float("inf"), 1)):
        with pytest.raises(ValueError, match="must be finite and positive semidefinite"):
            solve_gram_omission_bounds_v80(
                g_id2,
                k_active=k_bad,
                validate_psd=True,
                residuals=torch.tensor([[[bad_r], [1.0]]], dtype=torch.float64),
            )
    # P1-R10-01: Mixed-scale Gram-only witnesses (diag([2^1022, 2^-54]) & rank-1 [2^511, 2^-26, -1.5*2^-26])!
    g_ms1 = torch.diag(torch.tensor([2.0**1022, 2.0**-54], dtype=torch.float64)).unsqueeze(0)
    o_ms1 = solve_gram_omission_bounds_v80(g_ms1, k_active=1, validate_psd=True)
    assert bool(o_ms1["psd_valid"][0].item()) and Fraction(float(o_ms1["q_lower"][0].item())) <= Fraction(
        2.0**-54
    ) <= Fraction(float(o_ms1["q_upper"][0].item()))
    v_ms2 = torch.tensor([2.0**511, 2.0**-26, -1.5 * 2.0**-26], dtype=torch.float64)
    o_ms2 = solve_gram_omission_bounds_v80(torch.outer(v_ms2, v_ms2).unsqueeze(0), k_active=1, validate_psd=True)
    assert bool(o_ms2["psd_valid"][0].item()) and float(o_ms2["q_upper"][0].item()) > 0.0
    assert (
        Fraction(float(o_ms2["q_lower"][0].item())) <= Fraction(2.0**-54) <= Fraction(float(o_ms2["q_upper"][0].item()))
    )
    # P2-R10-01/02: zero Gram, unchecked/mixed-batch/Gram-interior/lower-only overflow mutant killers!
    o_z4 = solve_gram_omission_bounds_v80(torch.zeros((1, 4, 4), dtype=torch.float64), k_active=2, validate_psd=True)
    assert (
        bool(o_z4["psd_valid"][0].item())
        and float(o_z4["q_lower"][0].item()) == 0.0
        and float(o_z4["q_upper"][0].item()) == 0.0
    )
    r_ov2 = torch.tensor([[[1.0e200], [-1.0e200]]], dtype=torch.float64)
    o_unc = solve_gram_omission_bounds_v80(g_id2, k_active=0, validate_psd=False, residuals=r_ov2)
    assert (not bool(o_unc["psd_valid"][0].item())) and (not bool(torch.isfinite(o_unc["q_upper"][0]).item()))
    for g_b, k_b, r_b in (
        (g_id2, 0, r_ov2),
        (
            g_id2.expand(2, 2, 2).clone(),
            0,
            torch.tensor([[[1.0], [1.0]], [[1.0e200], [-1.0e200]]], dtype=torch.float64),
        ),
        (torch.full((1, 3, 3), 1.0e308, dtype=torch.float64), 1, None),
    ):
        with pytest.raises(ValueError, match="overflowed"):
            solve_gram_omission_bounds_v80(g_b, k_active=k_b, validate_psd=True, residuals=r_b)
    o_lo = solve_gram_omission_bounds_v80(
        torch.tensor([[[-1.7976931348623157e308, 0.0], [0.0, 0.0]]], dtype=torch.float64),
        k_active=0,
        validate_psd=False,
    )
    assert (
        bool(torch.isfinite(o_lo["q_upper"][0]).item())
        and (not bool(torch.isfinite(o_lo["q_lower"][0]).item()))
        and (not bool(o_lo["psd_valid"][0].item()))
    )

    # 2. Mutation Killer (sc_sel_w = None in observatory_moe.py:346): validation-only padding with cache > scored!
    torch.manual_seed(606)
    m = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=2, num_heads=4, num_kv_heads=2)
    cal_b, val_b1, ev_b = (
        {t: torch.randint(1, 50, (4, 16), dtype=torch.int64) for t in CAPABILITY_TIERS_V80} for _ in range(3)
    )
    val_b2 = {t: b.clone() for t, b in val_b1.items()}
    sc_row = [[True] * 4 + [False] * 12, [True] * 6 + [False] * 10] * 2
    sc = {t: torch.tensor(sc_row) for t in CAPABILITY_TIERS_V80}
    for t in CAPABILITY_TIERS_V80:
        val_b2[t][~sc[t]] = 63
    val_st = collect_shared_swiglu_stats_v80(
        m, val_b1, scored_masks=sc, max_cached_tokens_per_tier=32, layer_indices=(1,), keep_full_final_streams=False
    )
    assert int((~val_st["layer_stats"][1].cached_scored_mask).sum().item()) == 48
    kw_m: dict[str, Any] = dict(
        cal_scored_masks=sc,
        val_scored_masks=sc,
        eval_scored_masks=sc,
        mode="moe",
        max_cached_tokens_per_tier=32,
        chunk_v=16,
        fisher_draws=2,
        moe_w_shared=8,
        moe_n_experts=4,
        moe_k_active=2,
        moe_bg_ranks=(0, 2),
    )
    m1 = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, val_batches=val_b1, **kw_m)
    m2 = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, val_batches=val_b2, **kw_m)
    t2_1, t2_2 = m1["track2_residual_moe"], m2["track2_residual_moe"]
    assert t2_1["layout"]["bg_rank"] == t2_2["layout"]["bg_rank"]
    for rk in ("r=0", "r=2"):
        assert abs(t2_1["rrr_rank_sweep"][rk]["sel_rel_l2"] - t2_2["rrr_rank_sweep"][rk]["sel_rel_l2"]) < 1.0e-13

    # 3. P0-03a/c/d + P0-R7-01 + P2-R7-01: 8 production-aligned 7B scenarios (incl. 45% N=8192 & 5% N=16384)!
    d_m, d_f, n_l, dense_b = QWEN25_7B_D_MODEL, QWEN25_7B_D_FF, QWEN25_7B_N_LAYERS, QWEN25_7B_BF16_CHECKPOINT_BYTES
    base_col = {
        "n_tiers": 4,
        "d_model": d_m,
        "d_ff": d_f,
        "sketch_dim": 16,
        "collect_input_cov": False,
        "hidden_elem_bytes": 2,
    }
    for cf, has_val, ch_v, n_cal, lim_b, nr_ok, rd_ok in (
        (0.05, True, 1024, 256, 26 * 1024**3, True, False),
        (0.106, False, 1024, 256, 26 * 1024**3, True, False),
        (0.05, False, 1024, 256, 28_940_000_000, True, False),
        (0.05, True, 49152, 256, 29_587_654_623, False, False),
        (0.05, False, 1024, 4096, 32_469_933_569, True, False),
        (0.05, False, 1024, 8192, 41_390_263_809, True, False),
        (0.45, False, 1024, 8192, 34_442_363_053, True, False),
        (0.05, False, 1024, 16384, 69_133_836_059, True, False),
    ):
        cap_t = n_cal // 4
        cal_mb = max_microbatch_tokens_v80({"t": torch.empty((max(1, cap_t // 512), 512), dtype=torch.int64)})
        col_c = estimate_collector_bytes_v80(
            n_selected_layers=n_l,
            n_cov_layers=1,
            max_cached_tokens_per_tier=cap_t,
            collect_output_cov=True,
            total_tokens=max(4 * 512, n_cal),
            keep_full_final_streams=True,
            **base_col,
        )
        col_e = estimate_collector_bytes_v80(
            n_selected_layers=1,
            n_cov_layers=0,
            max_cached_tokens_per_tier=cap_t,
            collect_output_cov=False,
            total_tokens=4 * 64 * 512,
            keep_full_final_streams=False,
            **base_col,
        )
        plan = compute_exact_whole_model_width_plan_v80(n_l, d_m, d_f, dense_b, cf, align=16, bytes_per_elem=2)
        kw_arm: dict[str, Any] = {
            "dense_total_bytes": dense_b,
            "compressed_swiglu_bytes": sum(6 * d_m * w for w in plan["widths_by_layer"].values()),
            "collector_live_bytes": col_c + col_e + (col_e if has_val else 0),
            "d_model": d_m,
            "d_ff": d_f,
            "max_keep_width": max(plan["widths_by_layer"].values()),
            "vocab_size": 152064,
            "elem_bytes": 2,
            "eval_mb_tokens": 2048,
            "cal_mb_tokens": cal_mb,
            "n_cal_tokens_total": n_cal,
            "chunk_v": ch_v,
            "max_tier_eval_tokens": 64 * 512,
        }
        nr_p = estimate_compression_arm_peak_vram_v80(use_dual_ridge=False, **kw_arm)
        rd_p = estimate_compression_arm_peak_vram_v80(use_dual_ridge=True, **kw_arm)
        assert (nr_p <= lim_b) is nr_ok and (rd_p <= lim_b) is rd_ok
    assert max_microbatch_tokens_v80({"t": torch.zeros((2, 4096), dtype=torch.int64)}) == 4096

    # 4. P0-03b + P0-R7-01..03 + P2-01: traced storage peak checks (NR, N=256 ridge, chunk_v=1, bridge seq=4096)!
    def _trace_arms(
        mod: MiniSwiGLUGqaModelV80, cb: dict[str, torch.Tensor], eb: dict[str, torch.Tensor], **obs_kw: Any
    ) -> tuple[dict[str, Any], dict[str, int]]:
        ext_s = {p.untyped_storage().data_ptr() for p in mod.parameters()}
        for k_m in (
            cb,
            eb,
            obs_kw.get("cal_scored_masks"),
            obs_kw.get("eval_scored_masks"),
            obs_kw.get("eval_problem_ids"),
        ):
            if isinstance(k_m, dict):
                ext_s.update(b.untyped_storage().data_ptr() for b in k_m.values())
        base_b = sum(int(p.numel()) * int(p.element_size()) for p in mod.parameters())

        class _ArmStorageSpy(TorchDispatchMode):
            def __init__(self) -> None:
                self.rc: dict[int, int] = {}
                self.sb: dict[int, int] = {}
                self.cur, self.tag = base_b, ""
                self.peaks: dict[str, int] = {"nr": 0, "rd": 0, "tc": 0, "ac": 0}

            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                out = func(*args, **(kwargs or {}))

                def _reg(obj: Any) -> None:
                    if isinstance(obj, torch.Tensor):
                        st = obj.untyped_storage()
                        sid = st.data_ptr()
                        if not sid or sid in ext_s:
                            return
                        if self.rc.get(sid, 0) == 0:
                            nb = int(st.nbytes())
                            self.sb[sid] = nb
                            self.cur += nb
                            if self.tag and self.cur > self.peaks[self.tag]:
                                self.peaks[self.tag] = self.cur
                        self.rc[sid] = self.rc.get(sid, 0) + 1

                        def _rel(_sid: int = sid) -> None:
                            c = self.rc.get(_sid, 0) - 1
                            if c <= 0:
                                self.rc.pop(_sid, None)
                                self.cur -= self.sb.pop(_sid, 0)
                            else:
                                self.rc[_sid] = c

                        weakref.finalize(obj, _rel)
                    elif isinstance(obj, (tuple, list)):
                        for x in obj:
                            _reg(x)

                _reg(out)
                return out

        spy = _ArmStorageSpy()
        orig_o, orig_w = obs_mod.evaluate_whole_model_packed_swiglu_v80, wmc_mod.evaluate_whole_model_packed_swiglu_v80

        def _wo(*a: Any, **kw: Any) -> Any:
            spy.tag = "rd" if kw.get("use_dual_ridge") else "nr"
            try:
                return orig_o(*a, **kw)
            finally:
                spy.tag = ""

        def _ww(*a: Any, **kw: Any) -> Any:
            spy.tag = "ac" if kw.get("bridge_context_factory") is not None else "tc"
            try:
                return orig_w(*a, **kw)
            finally:
                spy.tag = ""

        obs_mod.evaluate_whole_model_packed_swiglu_v80 = _wo
        wmc_mod.evaluate_whole_model_packed_swiglu_v80 = _ww
        try:
            with spy:
                rep = run_swiglu_subcircuit_observatory_v80(mod, cb, eb, **obs_kw)
        finally:
            obs_mod.evaluate_whole_model_packed_swiglu_v80 = orig_o
            wmc_mod.evaluate_whole_model_packed_swiglu_v80 = orig_w
        return rep, spy.peaks

    kw_nv: dict[str, Any] = dict(
        cal_scored_masks=sc,
        eval_scored_masks=sc,
        mode="compression",
        cut_fractions=(0.106,),
        eps_protected={"reasoning": 5.0, "code": 5.0, "scaffold": 5.0},
        chunk_v=16,
        fisher_draws=2,
        max_cached_tokens_per_tier=16,
    )
    o_p = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, **kw_nv)
    arms_p = o_p["track1_priority_compression"]["whole_model_packed_arms"]
    nr_est = int(arms_p["priority_10.6pct"]["estimated_peak_vram_bytes"])
    rd_est = int(arms_p["priority_ridge_10.6pct"]["estimated_peak_vram_bytes"])
    assert nr_est < rd_est
    o_nv, pk_nv = _trace_arms(m, cal_b, ev_b, max_vram_bytes=nr_est, **kw_nv)
    assert pk_nv["nr"] <= nr_est
    f_nv = o_nv["track1_priority_compression"]["epsilon_robust_frontier"]
    rej_nv = {r["name"]: r["reasons"] for r in f_nv["rejected"]}
    assert f_nv["frontier_fit_split"] == "evaluation_fallback" and f_nv["feasible"] is True
    assert "priority_ridge_10.6pct" in rej_nv and "exceeds_vram_budget" in rej_nv["priority_ridge_10.6pct"]
    assert (
        o_nv["track1_priority_compression"]["whole_model_packed_arms"]["priority_ridge_10.6pct"][
            "skipped_over_vram_budget"
        ]
        is True
    )
    assert o_nv["track1_priority_compression"]["bridge_2x2_crossing"]["status"] == "skipped_over_vram_budget"

    # P0-R7-01 (N=256 BF16 ridge), P0-R7-02 (chunk_v=1 & large-tier w/ pids), P0-R7-03 (bridge seq=4096 chunk_v=7)!
    m_bf = MiniSwiGLUGqaModelV80(64, 16, 48, 2, 4, 2).to(torch.bfloat16)
    o_256, pk_256 = _trace_arms(
        m_bf,
        cal_b,
        cal_b,
        mode="compression",
        cut_fractions=(0.15,),
        chunk_v=16,
        fisher_draws=2,
        max_cached_tokens_per_tier=64,
    )
    assert pk_256["rd"] <= int(
        o_256["track1_priority_compression"]["whole_model_packed_arms"]["priority_ridge_15pct"][
            "estimated_peak_vram_bytes"
        ]
    )
    ev_c1 = {t: torch.randint(1, 50, (64, 64), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    pids_c1 = {t: torch.arange(64, dtype=torch.int64).unsqueeze(1).expand(64, 64).clone() for t in CAPABILITY_TIERS_V80}
    kw_o: dict[str, Any] = dict(mode="compression", cut_fractions=(0.15,), fisher_draws=2, max_cached_tokens_per_tier=8)
    o_c1, pk_c1 = _trace_arms(m_bf, cal_b, ev_c1, eval_problem_ids=pids_c1, chunk_v=1, **kw_o)
    est_c1 = int(
        o_c1["track1_priority_compression"]["whole_model_packed_arms"]["priority_15pct"]["estimated_peak_vram_bytes"]
    )
    assert pk_c1["nr"] <= est_c1
    # P2-R8-02 killer: same eval_mb_tokens=2048, half tier size (32x64 vs 64x64) MUST give strictly lower estimate!
    ev_2k = {t: b[:32] for t, b in ev_c1.items()}
    o_2k = run_swiglu_subcircuit_observatory_v80(m_bf, cal_b, ev_2k, chunk_v=1, **kw_o)
    assert est_c1 > int(
        o_2k["track1_priority_compression"]["whole_model_packed_arms"]["priority_15pct"]["estimated_peak_vram_bytes"]
    )
    ev_4k = {t: torch.randint(1, 50, (1, 4096), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    o_4k, pk_4k = _trace_arms(m_bf, cal_b, ev_4k, chunk_v=7, bridge_context_factory=nullcontext, **kw_o)
    a4k = o_4k["track1_priority_compression"]["whole_model_packed_arms"]["priority_15pct"]
    c4k = o_4k["stage0_shared_collector"]
    br_est_4k = estimate_compression_arm_peak_vram_v80(
        dense_total_bytes=int(a4k["dense_total_bytes"]),
        compressed_swiglu_bytes=int(a4k["compressed_swiglu_bytes"]),
        collector_live_bytes=int(c4k["cal_collector_estimated_bytes"]) + int(c4k["eval_collector_estimated_bytes"]),
        d_model=16,
        d_ff=48,
        max_keep_width=35,
        vocab_size=64,
        elem_bytes=2,
        eval_mb_tokens=4096,
        cal_mb_tokens=64,
        n_cal_tokens_total=32,
        chunk_v=7,
        use_dual_ridge=True,
        max_tier_eval_tokens=4096,
        include_bridge_stream=True,
    )
    assert pk_4k["tc"] <= br_est_4k and pk_4k["ac"] <= br_est_4k

    def _arm(rep: dict[str, Any], name: str = "priority_15pct") -> dict[str, Any]:
        return rep["track1_priority_compression"]["whole_model_packed_arms"][name]

    ord_rd_4k = int(_arm(o_4k, "priority_ridge_15pct")["estimated_peak_vram_bytes"])
    o_4k_lim = run_swiglu_subcircuit_observatory_v80(
        m_bf, cal_b, ev_4k, chunk_v=7, bridge_context_factory=nullcontext, max_vram_bytes=ord_rd_4k, **kw_o
    )
    assert "skipped_over_vram_budget" not in _arm(o_4k_lim, "priority_ridge_15pct")
    assert o_4k_lim["track1_priority_compression"]["bridge_2x2_crossing"]["status"] == "skipped_over_vram_budget"

    # Mutant killers: Fisher, packing, KL, bridge stream, validation-only layer scoping & early-del of mod_tmp!
    kw_z: dict[str, Any] = {
        "dense_total_bytes": 0,
        "compressed_swiglu_bytes": 0,
        "collector_live_bytes": 0,
        "elem_bytes": 2,
        "eval_mb_tokens": 1,
        "cal_mb_tokens": 1,
        "n_cal_tokens_total": 1,
        "chunk_v": 2,
        "use_dual_ridge": False,
    }
    assert estimate_compression_arm_peak_vram_v80(d_model=64, d_ff=64, max_keep_width=1, vocab_size=8, **kw_z) > 36864
    assert (
        estimate_compression_arm_peak_vram_v80(d_model=256, d_ff=512, max_keep_width=480, vocab_size=16, **kw_z)
        >= 256 * 256 * 8 + 4 * 256 * 480 * 2
    )
    kw_b = {**kw_z, "d_model": 16, "d_ff": 48, "max_keep_width": 40, "vocab_size": 64, "eval_mb_tokens": 64}
    assert estimate_compression_arm_peak_vram_v80(
        include_bridge_stream=True, **kw_b
    ) > estimate_compression_arm_peak_vram_v80(include_bridge_stream=False, **kw_b)
    o_c8 = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, chunk_v=8, **kw_o)
    o_c32 = run_swiglu_subcircuit_observatory_v80(m, cal_b, ev_b, chunk_v=32, **kw_o)
    assert _arm(o_c32)["estimated_peak_vram_bytes"] > _arm(o_c8)["estimated_peak_vram_bytes"]
    m3 = MiniSwiGLUGqaModelV80(vocab_size=64, d_model=16, d_ff=48, n_layers=3, num_heads=4, num_kv_heads=2)
    o3_nv = run_swiglu_subcircuit_observatory_v80(m3, cal_b, ev_b, chunk_v=16, **kw_o)
    o3_v = run_swiglu_subcircuit_observatory_v80(m3, cal_b, ev_b, val_batches=val_b1, chunk_v=16, **kw_o)
    assert (_arm(o3_v)["estimated_peak_vram_bytes"] - _arm(o3_nv)["estimated_peak_vram_bytes"]) == int(
        o3_nv["stage0_shared_collector"]["eval_collector_estimated_bytes"]
    )
    m_d = MiniSwiGLUGqaModelV80(vocab_size=32, d_model=64, d_ff=192, n_layers=1, num_heads=4, num_kv_heads=2)
    cal_d = {t: torch.randint(1, 30, (1, 4), dtype=torch.int64) for t in CAPABILITY_TIERS_V80}
    st_d = collect_shared_swiglu_stats_v80(m_d, cal_d, max_cached_tokens_per_tier=4)["layer_stats"]
    tmp_refs, orig_bp = [], wmc_mod.build_packed_width_swiglu_v80

    def _spy_bp(*a: Any, **kw: Any) -> Any:
        if kw.get("delta_down") is not None:
            assert tmp_refs and tmp_refs[-1]() is None, "mod_tmp must be freed before final packing!"
        res_m = orig_bp(*a, **kw)
        if kw.get("delta_down") is None:
            tmp_refs.append(weakref.ref(res_m))
        return res_m

    wmc_mod.build_packed_width_swiglu_v80 = _spy_bp
    try:
        evaluate_whole_model_packed_swiglu_v80(
            m_d,
            st_d,
            cal_d,
            keep_widths_by_layer={0: 160},
            mode="unweighted_activation_width",
            use_dual_ridge=True,
            cal_batches=cal_d,
            max_cal_tokens_per_tier=4,
            chunk_v=16,
        )
    finally:
        wmc_mod.build_packed_width_swiglu_v80 = orig_bp
