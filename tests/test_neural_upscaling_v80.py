# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive adversarial & mutation-killing test suite for Chord v8.0 Neural Model Upscaling."""

from __future__ import annotations

import ast
import gc
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import tokenize
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.hub.run_provenance import validate_run_provenance_v80
from chord_v80.neural_upscaling import (
    DEFAULT_QWEN25_7B_MODEL_ID_V80,
    DEFAULT_QWEN25_7B_REVISION_V80,
    L4_24GB_TOTAL_BYTES,
    L4_CONDITIONAL_ARENA_CAP_BYTES,
    NEURAL_UPSCALING_SCHEMA_V80,
    QWEN25_7B_BF16_BYTES,
    QWEN25_7B_OTHER_BYTES,
    QWEN25_7B_SWIGLU_BYTES,
    WORLD_CONDITIONS_V80,
    CanonicalPackedSwiGLUV80,
    InferenceScheduleLedgerV80,
    MiniQwen2SwiGLUV80,
    MiniRMSNormV80,
    MiniSwiGLUMLPV80,
    PairedNonlinearSwiGLUV80,
    SharedOutputDictionaryV80,
    StrictFakeCudaSpyV80,
    TemporalLagUpscalerV80,
    UpscalingItemV80,
    apply_c5_paired_activation_v80,
    build_c1_shared_dict_ledger_v80,
    build_c2_temporal_lag_ledger_v80,
    build_canonical_packed_from_mlp_v80,
    build_d10_repeated_mlp_ledger_v80,
    build_document_causal_mask_v80,
    build_instantiated_width_plan_v80,
    build_locked_disjoint_splits_v80,
    build_locked_disjoint_splits_with_world_facts_v80,
    build_mini_qwen2_swiglu_v80,
    build_paired_from_mlp_v80,
    build_qwen25_7b_reference_table_v80,
    build_randomized_world_controls_v80,
    build_synthetic_upscaling_batches_v80,
    build_width_schedule_ledger_v80,
    check_l4_memory_admission_v80,
    check_ozaki_fp64_env_v80,
    compute_aligned_width_plan_v80,
    compute_convex_dual_upper_bound_v80,
    compute_equal_problem_stratum_weights_v80,
    compute_equal_stratum_weights_v80,
    compute_signed_a7_interaction_v80,
    evaluate_upscaling_gates_v80,
    exact_kl_gain_and_certs_v80,
    fit_push_through_down_ridge_v80,
    fit_shared_dictionary_c1_v80,
    fit_temporal_lag_c2_v80,
    fit_terminal_fisher_32atoms_v80,
    full_eigh_f64_v80,
    gpu_stratified_cluster_bootstrap_v80,
    main_neural_upscaling_v80,
    normalize_question_fingerprint_v80,
    phi_stable_f64_v80,
    resolve_stage_layers_v80,
    run_live_hf_neural_upscaling_v80,
    run_neural_upscaling_experiment_v80,
    run_neural_upscaling_self_test_v80,
    run_neural_upscaling_smoke_v80,
    solve_spd_eigh_f64_v80,
    stratified_cluster_means_device_v80,
    stream_fit_stage_arms_v80,
    tiled_kl_and_certs_from_hidden_v80,
    verify_c5_algebraic_noncontainment_v80,
    verify_three_way_budget_match_v80,
    widen_swiglu_exact_v80,
)
from chord_v80.neural_upscaling.cli import (
    GPUMonitorThreadV80,
    _load_manifest_raw_v80,
    _tokenize_split_items_v80,
    sample_nvidia_smi_v80,
)
from chord_v80.neural_upscaling.ledgers import _distribute_aligned_widths
from chord_v80.neural_upscaling.streaming_helpers import (
    _expand_per_seq_to_scored_rows,
    _extract_backbone_hidden_v80,
    _extract_rms_params_v80,
    _select_best_step_fraction_v80,
    _select_scored_flat_rows,
    _validate_step_fractions_v80,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "chord_v80" / "neural_upscaling"
CLI_FACADE = REPO_ROOT / "benchmarks" / "v7_0_transport" / "neural_upscaling_v80.py"


def _independent_gaussian_elim_solve(a_mat: torch.Tensor, b_mat: torch.Tensor) -> torch.Tensor:
    """Pure-Python FP64 Gaussian elimination oracle (zero torch.linalg) to verify solver parity."""
    n = int(a_mat.shape[0])
    was_1d = b_mat.ndim == 1
    b2 = b_mat.unsqueeze(1) if was_1d else b_mat
    k = int(b2.shape[1])
    aug = [[float(a_mat[i, j].item()) for j in range(n)] + [float(b2[i, c].item()) for c in range(k)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + k):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            for j in range(col, n + k):
                aug[r][j] -= fac * aug[col][j]
    sol = torch.tensor([[aug[i][n + c] for c in range(k)] for i in range(n)], dtype=torch.float64)
    return sol.squeeze(1) if was_1d else sol


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene & Transitive Import Prohibition (F16)
# ---------------------------------------------------------------------------
def test_neural_upscaling_static_ast_hygiene_and_transitive_import_isolation() -> None:
    """Verify 0 NumPy/SciPy/torch.linalg/cholesky_woodbury/assert/pragma AND transitive F16 block."""
    py_files = sorted(PKG_DIR.glob("*.py")) + [CLI_FACADE]
    assert len(py_files) == 21
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert "pragma: no cover" not in text, f"Forbidden pragma in {path}"
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NAME:
                assert tok.string not in ("linalg", "numpy", "scipy", "cholesky_woodbury"), (
                    f"Forbidden code token {tok.string} in {path}"
                )
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"Forbidden bare assert in {path}:{node.lineno}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("numpy", "scipy", "chord_v80.numerics")), alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("numpy", "scipy", "chord_v80.numerics")), node.module
            elif isinstance(node, ast.Attribute) and node.attr == "linalg":
                pytest.fail(f"Forbidden .linalg attribute access in {path}:{node.lineno}")
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert not alias.name.startswith("transformers"), f"Top-level transformers import in {path}"
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert not stmt.module.startswith("transformers"), f"Top-level transformers import in {path}"

    # F16: Subprocess sys.meta_path blocker proving ZERO transitive cholesky_woodbury / numerics / transformers!
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    probe = (
        "import sys, torch\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for bad in ('cholesky_woodbury', 'chord_v80.numerics', 'chord_v80.reasoning_anatomy', "
        "'transformers', 'scipy'):\n"
        "            if bad in fullname:\n"
        "                raise ImportError(f'BLOCKED:{fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import chord_v80.neural_upscaling as nu\n"
        "assert 'chord_v80.numerics' not in sys.modules\n"
        "assert not any('cholesky_woodbury' in k for k in sys.modules)\n"
        "print('OK', len(nu.__all__))\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-Werror", "-c", probe], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().startswith("OK ")


# ---------------------------------------------------------------------------
# 2. Exact Qwen2.5-7B Integer Ledgers, F02 Instantiated Plans, F13 Validation
# ---------------------------------------------------------------------------
def test_qwen25_7b_exact_integer_reference_table_special_ops_and_elem_bytes() -> None:
    """Exact bit-for-bit verification including special_ops (kills special_ops mutant) & elem_bytes=4 (F02)."""
    assert QWEN25_7B_BF16_BYTES == 15_231_233_024
    assert QWEN25_7B_SWIGLU_BYTES == 11_406_409_728
    assert QWEN25_7B_OTHER_BYTES == 15_231_233_024 - 11_406_409_728

    tbl = build_qwen25_7b_reference_table_v80(context_len=4096)
    expected_rows = {
        "Full": (15_231_233_024, 14_141_245_440, 14_376_126_464, 15_784_738_816, 15_798_440_744, 4_425_034),
        "T0": (12_184_890_368, 11_094_902_784, 11_329_783_808, 12_738_396_160, 12_751_531_432, 4_141_706),
        "T1": (12_336_966_656, 11_246_979_072, 11_481_860_096, 12_890_472_448, 12_903_636_008, 4_155_850),
        "T2": (12_489_387_008, 11_399_399_424, 11_634_280_448, 13_042_892_800, 13_056_084_712, 4_170_026),
        "T3": (12_641_807_360, 11_551_819_776, 11_786_700_800, 13_195_313_152, 13_208_533_416, 4_184_202),
        "S0": (12_949_744_640, 11_859_757_056, 12_094_638_080, 13_503_250_432, 13_516_527_976, 4_212_842),
        "S1": (13_063_973_888, 11_973_986_304, 12_208_867_328, 13_617_479_680, 13_630_778_472, 4_223_466),
        "S2": (13_177_859_072, 12_087_871_488, 12_322_752_512, 13_731_364_864, 13_744_684_840, 4_234_058),
        "S3": (13_292_088_320, 12_202_100_736, 12_436_981_760, 13_845_594_112, 13_858_935_336, 4_244_682),
        "S+T1": (13_102_164_992, 12_012_177_408, 12_247_058_432, 13_655_670_784, 13_668_976_680, 4_227_018),
        "S+T2": (13_254_241_280, 12_164_253_696, 12_399_134_720, 13_807_747_072, 13_821_081_256, 4_241_162),
        "S+T3": (13_406_661_632, 12_316_674_048, 12_551_555_072, 13_960_167_424, 13_973_529_960, 4_255_338),
    }
    for arm, (res_b, act_w, h0_b, mat_f, all_f, spec_ops) in expected_rows.items():
        led = tbl[arm]["ledger"]
        assert led["resident_bytes"] == res_b, arm
        assert led["active_weight_bytes"] == act_w, arm
        assert led["h0_stream_bytes"] == h0_b, arm
        assert led["matrix_flops"] == mat_f, arm
        assert led["all_basic_flops"] == all_f, arm
        assert led["special_ops"] == spec_ops, arm
        assert led["metadata_bytes"] == 0, arm

    assert tbl["T0"]["plan"]["width_sum"] == 388_768
    assert tbl["T2"]["plan"]["increment_width"] == 14_160
    assert tbl["T2"]["plan"]["increment_bytes"] == 304_496_640

    # D10 repeated MLP exact match including special_ops = 4,419,476
    t0_plan = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=0, budget_mode="total")
    t0_led = build_width_schedule_ledger_v80(t0_plan, context_len=4096)
    d10_led = build_d10_repeated_mlp_ledger_v80(t0_led, d_model=3584, repeat_widths=(13_888,) * 10)
    assert d10_led.resident_bytes == t0_led.resident_bytes
    assert d10_led.active_weight_bytes == 14_081_449_984
    assert d10_led.h0_stream_bytes == 14_316_331_008
    assert d10_led.matrix_flops == 15_724_871_680
    assert d10_led.all_basic_flops == 15_738_741_682
    assert d10_led.special_ops == 4_419_476

    # F02: Matrix FLOPs MUST stay invariant when elem_bytes doubles from 2 (BF16) to 4 (FP32)!
    p_fp16 = build_instantiated_width_plan_v80([16, 20], d_model=16, d_ff_full=32, other_bytes=2000, elem_bytes=2)
    p_fp32 = build_instantiated_width_plan_v80(
        [16, 20], d_model=16, d_ff_full=32, other_bytes=4000, base_layer_widths=[16, 16], elem_bytes=4
    )
    l_fp16 = build_width_schedule_ledger_v80(
        p_fp16, context_len=16, vocab_size=32, kv_dim=8, h_q=4, norm_bias_bytes=128, elem_bytes=2
    )
    l_fp32 = build_width_schedule_ledger_v80(
        p_fp32, context_len=16, vocab_size=32, kv_dim=8, h_q=4, norm_bias_bytes=256, elem_bytes=4
    )
    assert l_fp16.matrix_flops == l_fp32.matrix_flops
    assert l_fp32.resident_bytes == 2 * l_fp16.resident_bytes
    assert p_fp32.increment_width == 4 and p_fp32.increment_bytes == 4 * 3 * 16 * 4

    # F02: tied_embeddings=True adds exact 2 * vocab_size * d_model matrix FLOPs & rejects non-bool!
    l_tied = build_width_schedule_ledger_v80(
        p_fp16,
        context_len=16,
        vocab_size=32,
        kv_dim=8,
        h_q=4,
        norm_bias_bytes=128,
        elem_bytes=2,
        tied_embeddings=True,
    )
    assert l_tied.matrix_flops - l_fp16.matrix_flops == 2 * 32 * 16
    assert l_tied.active_weight_bytes - l_fp16.active_weight_bytes == 2 * 32 * 16
    with pytest.raises(ValueError, match="strict bool"):
        build_width_schedule_ledger_v80(p_fp16, tied_embeddings=1)  # type: ignore[arg-type]


def test_three_way_unequal_tokens_c1_c2_ledgers_and_all_f13_adversarial_probes() -> None:
    """Kill token-count cross-product mutants, verify C1/C2 ledgers & reject all F13 adversarial inputs."""
    t0_plan = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=0, budget_mode="total")
    t2_plan = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=2, budget_mode="total")
    t0_led = build_width_schedule_ledger_v80(t0_plan, context_len=4096)
    t2_direct = build_width_schedule_ledger_v80(t2_plan, context_len=4096, arm_name="T2_direct")
    t2_c5 = build_width_schedule_ledger_v80(t2_plan, context_len=4096, arm_name="T2_C5")

    assert verify_three_way_budget_match_v80(t2_c5, t2_direct).matched

    # Unequal token-count exact cross-multiplication (n_cand=2, n_direct=3) — kills cross-product mutants!
    led_a = InferenceScheduleLedgerV80(
        arm_name="A",
        context_len=64,
        resident_bytes=1000,
        metadata_bytes=0,
        active_weight_bytes=900,
        h0_stream_bytes=200,
        matrix_flops=600,
        all_basic_flops=620,
        special_ops=20,
        state_bytes_per_seq=16,
        state_rw_bytes_per_step=40,
    )
    led_b = InferenceScheduleLedgerV80(
        arm_name="B",
        context_len=64,
        resident_bytes=1000,
        metadata_bytes=0,
        active_weight_bytes=900,
        h0_stream_bytes=300,
        matrix_flops=900,
        all_basic_flops=930,
        special_ops=30,
        state_bytes_per_seq=16,
        state_rw_bytes_per_step=60,
    )
    assert verify_three_way_budget_match_v80(led_a, led_b, n_cand=2, n_direct=3).matched
    # Swapping n_cand/n_direct MUST fail FLOPs, HBM, special_ops & state_rw!
    m_swapped = verify_three_way_budget_match_v80(led_a, led_b, n_cand=3, n_direct=2)
    assert not m_swapped.matched and not m_swapped.flops_equal and not m_swapped.hbm_equal
    assert not m_swapped.special_ops_equal and not m_swapped.state_equal
    # Context-length mismatch MUST fail even with identical costs (F13)!
    led_ctx = InferenceScheduleLedgerV80(**{**led_a.to_dict(), "context_len": 128})
    m_ctx = verify_three_way_budget_match_v80(led_ctx, led_a)
    assert not m_ctx.matched and not m_ctx.context_equal

    # C1 sequential vs parallel & C2 lag + joint current_width accounting
    c1_seq = build_c1_shared_dict_ledger_v80(
        t0_led, d_model=3584, n_layers=28, rank=32, feature_width=64, sequential=True
    )
    c1_par = build_c1_shared_dict_ledger_v80(
        t0_led, d_model=3584, n_layers=28, rank=32, feature_width=64, sequential=False
    )
    assert c1_seq.resident_bytes == c1_par.resident_bytes and c1_seq.h0_stream_bytes > c1_par.h0_stream_bytes
    c2_full = build_c2_temporal_lag_ledger_v80(t0_led, d_model=3584, n_layers=28, lag_width=3584)
    c2_joint = build_c2_temporal_lag_ledger_v80(t0_led, d_model=3584, n_layers=28, lag_width=128, current_width=128)
    assert c2_full.state_bytes_per_seq == 200_704 and c2_full.state_rw_bytes_per_step == 401_408
    assert c2_joint.state_bytes_per_seq == 7_168
    assert c2_joint.resident_bytes - t0_led.resident_bytes == 2 * 28 * 256 * 3584

    # All mismatch reasons simultaneously
    bad_cand = InferenceScheduleLedgerV80(
        arm_name="bad",
        context_len=2048,
        resident_bytes=t2_direct.resident_bytes + 16,
        metadata_bytes=8,
        active_weight_bytes=t2_direct.active_weight_bytes,
        h0_stream_bytes=t2_direct.h0_stream_bytes + 32,
        matrix_flops=t2_direct.matrix_flops + 64,
        all_basic_flops=t2_direct.all_basic_flops + 64,
        special_ops=t2_direct.special_ops + 1,
        state_bytes_per_seq=4,
        state_rw_bytes_per_step=8,
    )
    m_bad = verify_three_way_budget_match_v80(bad_cand, t2_direct, peak_cand_bytes=L4_CONDITIONAL_ARENA_CAP_BYTES + 1)
    assert not m_bad.matched and len(m_bad.reasons) == 8 and m_bad.to_dict()["matched"] is False

    # L4 VRAM admission: 1-layer admitted, simultaneous copy rejected, small-model branch & P0-03 seq sizing!
    adm_ok = check_l4_memory_admission_v80(hold_simultaneous_packed_copy=False)
    adm_bad = check_l4_memory_admission_v80(hold_simultaneous_packed_copy=True)
    adm_small = check_l4_memory_admission_v80(resident_weights_bytes=1024, d_model=32, d_ff=64, n_cal_rows=16)
    # P0-03 & R3-03: B=224,T=512 AND full-width c2_lag_width=3584 rejected; B=4,T=512,c2=8 admitted!
    q7 = dict(d_model=3584, d_ff=18944, n_layers_cached=28, seq_len=512)
    adm_p03_bad = check_l4_memory_admission_v80(n_cal_rows=224, batch_size=224, elem_bytes=2, **q7)
    adm_p03_ok = check_l4_memory_admission_v80(n_cal_rows=512, batch_size=4, n_heads=28, c2_lag_width=8, **q7)
    adm_c2_bad = check_l4_memory_admission_v80(n_cal_rows=512, batch_size=4, c2_lag_width=3584, **q7)
    assert adm_ok.admitted and adm_ok.estimated_peak_bytes == L4_CONDITIONAL_ARENA_CAP_BYTES
    assert adm_ok.headroom_bytes == L4_24GB_TOTAL_BYTES - L4_CONDITIONAL_ARENA_CAP_BYTES
    assert not adm_bad.admitted and "exceeds" in adm_bad.reason
    assert adm_small.admitted and adm_small.to_dict()["admitted"] is True
    assert not adm_p03_bad.admitted and adm_p03_bad.estimated_peak_bytes > L4_CONDITIONAL_ARENA_CAP_BYTES
    assert adm_p03_ok.admitted and not adm_c2_bad.admitted
    with pytest.raises(ValueError, match="batch_size"):
        check_l4_memory_admission_v80(batch_size=4, seq_len=0)

    # ALL F13 adversarial input probes MUST raise ValueError!
    with pytest.raises(ValueError, match="width_sum"):
        _distribute_aligned_widths(0, 2, 16, 64)
    with pytest.raises(ValueError, match="positive aligned width"):
        _distribute_aligned_widths(16, 2, 16, 64)  # blocks (0, 16) rejected!
    with pytest.raises(ValueError, match="multiple of align"):
        _distribute_aligned_widths(15, 2, 16, 64)
    with pytest.raises(ValueError, match="exceeds"):
        _distribute_aligned_widths(160, 2, 16, 64)
    with pytest.raises(ValueError, match="strict int"):
        compute_aligned_width_plan_v80(cut_pct=20.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strict int"):
        compute_aligned_width_plan_v80(cut_pct=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="other_bytes"):
        compute_aligned_width_plan_v80(other_bytes=-1)
    with pytest.raises(ValueError, match="cut_pct"):
        compute_aligned_width_plan_v80(cut_pct=100, eps_pct=0)
    with pytest.raises(ValueError, match="eps_pct"):
        compute_aligned_width_plan_v80(cut_pct=10, eps_pct=12)
    with pytest.raises(ValueError, match="budget_mode"):
        compute_aligned_width_plan_v80(budget_mode="invalid")
    with pytest.raises(ValueError, match="non-MLP bytes"):
        compute_aligned_width_plan_v80(cut_pct=90, eps_pct=0, budget_mode="total")
    with pytest.raises(ValueError, match="layer_widths"):
        build_instantiated_width_plan_v80([], d_model=16, d_ff_full=32, other_bytes=100)
    with pytest.raises(ValueError, match="base_layer_widths"):
        build_instantiated_width_plan_v80([16], d_model=16, d_ff_full=32, other_bytes=100, base_layer_widths=[16, 16])
    with pytest.raises(ValueError, match="context_len"):
        build_width_schedule_ledger_v80(t0_plan, context_len=0)
    with pytest.raises(ValueError, match="rank"):
        build_c1_shared_dict_ledger_v80(t0_led, d_model=32, n_layers=2, rank=0, feature_width=4)
    with pytest.raises(ValueError, match="lag_width"):
        build_c2_temporal_lag_ledger_v80(t0_led, d_model=32, n_layers=2, lag_width=64)  # lag > d_model!
    with pytest.raises(ValueError, match="repeat_widths"):
        build_d10_repeated_mlp_ledger_v80(t0_led, d_model=32, repeat_widths=())
    with pytest.raises(ValueError, match="repeat_widths"):
        build_d10_repeated_mlp_ledger_v80(t0_led, d_model=32, repeat_widths=(8, 0))
    with pytest.raises(ValueError, match="peak_cand_bytes"):
        verify_three_way_budget_match_v80(t2_c5, t2_direct, peak_cand_bytes=-1, max_vram_bytes=1)
    # F13: peak_cand_bytes / peak_direct_bytes < resident_bytes (including 0 bypass on 1 B cap!) MUST raise ValueError!
    with pytest.raises(ValueError, match="peak_cand_bytes"):
        verify_three_way_budget_match_v80(t2_c5, t2_direct, peak_cand_bytes=0, peak_direct_bytes=0, max_vram_bytes=1)
    with pytest.raises(ValueError, match="peak_direct_bytes"):
        verify_three_way_budget_match_v80(
            t2_c5, t2_direct, peak_cand_bytes=t2_c5.resident_bytes, peak_direct_bytes=0, max_vram_bytes=1
        )
    with pytest.raises(ValueError, match="n_cand"):
        verify_three_way_budget_match_v80(t2_c5, t2_direct, n_cand=0)
    with pytest.raises(ValueError, match="d_ff"):
        check_l4_memory_admission_v80(resident_weights_bytes=L4_24GB_TOTAL_BYTES + 1, d_ff=-1000)


# ---------------------------------------------------------------------------
# 3. Canonical Packing, C5 Non-Containment, Regime A (F14), Doc Mask (F15) & C2 Joint (F18)
# ---------------------------------------------------------------------------
def test_modules_c5_widen_bf16_c1_c2_joint_and_integrated_doc_isolation() -> None:
    """Verify C5 semantics, BF16/FP64 widening (F14), C2 joint readout (F18) & 0.0 cross-doc leak (F15)."""
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((5, 8), generator=gen, dtype=torch.float64)

    g_pre = torch.randn((5, 10), generator=gen, dtype=torch.float64)
    u_pre = torch.randn((5, 10), generator=gen, dtype=torch.float64)
    out_paired = apply_c5_paired_activation_v80(g_pre, u_pre, d_base=4, n_pairs=3, pair_mode="paired")
    out_ord = apply_c5_paired_activation_v80(g_pre, u_pre, d_base=4, n_pairs=3, pair_mode="ordinary")
    expected_base = torch.nn.functional.silu(g_pre[:, :4]) * u_pre[:, :4]
    sg = torch.nn.functional.silu(g_pre[:, 4:])
    expected_tail = torch.stack((sg[:, 0::2] * sg[:, 1::2], u_pre[:, 4::2] * u_pre[:, 5::2]), dim=-1).flatten(-2)
    assert torch.allclose(out_paired, torch.cat((expected_base, expected_tail), dim=-1), atol=1e-14)
    assert torch.allclose(out_ord, torch.nn.functional.silu(g_pre) * u_pre, atol=1e-14)
    assert apply_c5_paired_activation_v80(g_pre[:, :4], u_pre[:, :4], d_base=0, n_pairs=2).shape == (5, 4)
    assert torch.allclose(
        apply_c5_paired_activation_v80(g_pre[:, :4], u_pre[:, :4], d_base=4, n_pairs=0),
        torch.nn.functional.silu(g_pre[:, :4]) * u_pre[:, :4],
        atol=1e-14,
    )

    src_mlp = MiniSwiGLUMLPV80(8, 16, dtype=torch.float64)
    keep = torch.arange(10, dtype=torch.long)
    p_direct = build_canonical_packed_from_mlp_v80(src_mlp, keep)
    p_c5_ord = build_paired_from_mlp_v80(src_mlp, keep[:6], keep[6:10], pair_mode="ordinary")
    p_c5_pair = build_paired_from_mlp_v80(src_mlp, keep[:6], keep[6:10], pair_mode="paired")
    assert p_direct.exact_resident_bytes() == p_c5_pair.exact_resident_bytes()
    assert p_direct.exact_metadata_bytes() == 0 and p_c5_pair.exact_metadata_bytes() == 0
    assert float((p_direct(x) - p_c5_ord(x)).abs().max().item()) <= 1e-14
    assert float((p_direct(x) - p_c5_pair(x)).abs().max().item()) > 1e-6

    # F14: FP64 exact fiber preservation + honest BF16 finite replay check
    assert float((widen_swiglu_exact_v80(p_direct, 10)(x) - p_direct(x)).abs().max().item()) <= 1e-14
    assert float((widen_swiglu_exact_v80(p_direct, 23)(x) - p_direct(x)).abs().max().item()) <= 1e-13
    p_bf16 = build_canonical_packed_from_mlp_v80(MiniSwiGLUMLPV80(8, 16, dtype=torch.bfloat16), keep)
    w_bf16 = widen_swiglu_exact_v80(p_bf16, 22)
    x_bf16 = x.to(dtype=torch.bfloat16)
    assert torch.isfinite(w_bf16(x_bf16)).all()

    witness = verify_c5_algebraic_noncontainment_v80()
    assert witness["passed"] is True and witness["ordinary_even_defect"] <= 1e-12
    assert witness["c5_even_defect"] > 1e-3 and witness["ordinary_odd_det"] > 1e-2 and witness["c5_odd_det"] <= 1e-13

    # SharedOutputDictionaryV80 & TemporalLagUpscalerV80 with BOTH lag-only & joint current_width (F18)
    c1_mod = SharedOutputDictionaryV80(8, rank=3, n_layers=2, feature_width=4, dtype=torch.float64)
    c1_mod.u_global.data.copy_(torch.randn((8, 3), generator=gen, dtype=torch.float64))
    c1_mod.layer_maps.data.copy_(torch.randn((2, 3, 4), generator=gen, dtype=torch.float64))
    assert c1_mod.predict_layer(1, x[:, :4]).shape == (5, 8)
    assert c1_mod.exact_resident_bytes() == 8 * (8 * 3 + 2 * 3 * 4)
    assert c1_mod.sequential_stream_bytes() == 8 * 2 * 3 * (8 + 4)

    c2_lag_only = TemporalLagUpscalerV80(8, lag_width=4, dtype=torch.float64)
    c2_joint = TemporalLagUpscalerV80(8, lag_width=4, current_width=3, dtype=torch.float64)
    assert c2_lag_only.exact_resident_bytes() == 8 * 8 * 4
    assert c2_joint.exact_resident_bytes() == 8 * 8 * 7
    assert c2_joint.state_bytes_per_seq(n_layers=28) == 28 * 4 * 8
    seq = torch.randn((2, 5, 8), generator=gen, dtype=torch.float64)
    ds = torch.zeros((2, 5), dtype=torch.bool)
    ds[:, 0].fill_(True)
    ds[0, 3] = True
    lag = TemporalLagUpscalerV80.build_causal_lag_features(seq, 4, doc_starts=ds)
    assert float(lag[:, 0].abs().max().item()) == 0.0 and float(lag[0, 3].abs().max().item()) == 0.0
    assert torch.allclose(lag[1, 3], seq[1, 2, :4], atol=1e-15)
    assert c2_joint(seq, doc_starts=ds).shape == (2, 5, 8)
    assert float(TemporalLagUpscalerV80.build_causal_lag_features(seq[:, :1, :], 4).abs().max().item()) == 0.0

    # F15: Document causal mask + integrated backbone cross-document isolation = exact 0.0 leak!
    mask4d = build_document_causal_mask_v80(ds)
    assert mask4d.shape == (2, 1, 5, 5)
    assert not bool(mask4d[0, 0, 3, 2].item()) and not bool(mask4d[0, 0, 4, 1].item())
    assert bool(mask4d[0, 0, 4, 3].item()) and bool(mask4d[1, 0, 3, 2].item())
    mini = build_mini_qwen2_swiglu_v80(vocab_size=48, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=19)
    ids_2doc = torch.tensor([[1, 2, 3, 10, 11, 12], [20, 21, 22, 10, 11, 12]], dtype=torch.long)
    ds_2doc = torch.tensor([[True, False, False, True, False, False], [True, False, False, True, False, False]])
    with torch.no_grad():
        h_iso = _extract_backbone_hidden_v80(mini.model, ids_2doc, doc_starts=ds_2doc)
        assert float((h_iso[0, 3:] - h_iso[1, 3:]).abs().max().item()) == 0.0
        lag_iso = TemporalLagUpscalerV80.build_causal_lag_features(h_iso, 4, doc_starts=ds_2doc)
        assert float((lag_iso[0, 3:] - lag_iso[1, 3:]).abs().max().item()) == 0.0

    # Validation errors across modules.py
    with pytest.raises(ValueError, match="d_base"):
        apply_c5_paired_activation_v80(g_pre, u_pre, d_base=3, n_pairs=3)
    with pytest.raises(ValueError, match="pair_mode"):
        apply_c5_paired_activation_v80(g_pre, u_pre, d_base=4, n_pairs=3, pair_mode="bogus")
    with pytest.raises(ValueError, match="positive"):
        CanonicalPackedSwiGLUV80(0, 4)
    with pytest.raises(ValueError, match="Invalid geometry"):
        PairedNonlinearSwiGLUV80(8, 0, 0)
    with pytest.raises(ValueError, match="pair_mode"):
        PairedNonlinearSwiGLUV80(8, 4, 2, pair_mode="bad")
    bad_mlp = SimpleNamespace(gate_proj=None, up_proj=None, down_proj=None)
    with pytest.raises(TypeError, match="gate_proj"):
        build_canonical_packed_from_mlp_v80(bad_mlp, keep)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="keep_idx"):
        build_canonical_packed_from_mlp_v80(src_mlp, torch.arange(20))
    with pytest.raises(TypeError, match="gate_proj"):
        build_paired_from_mlp_v80(bad_mlp, keep[:4], keep[4:6])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="even"):
        build_paired_from_mlp_v80(src_mlp, keep[:4], keep[4:7])
    with pytest.raises(ValueError, match="target_width"):
        widen_swiglu_exact_v80(p_direct, 5)
    with pytest.raises(ValueError, match="positive"):
        SharedOutputDictionaryV80(8, 0, 2, 4)
    with pytest.raises(IndexError, match="layer_idx"):
        c1_mod.predict_layer(5, x[:, :4])
    with pytest.raises(ValueError, match="lag_width"):
        TemporalLagUpscalerV80(8, 12)
    with pytest.raises(ValueError, match="current_width"):
        TemporalLagUpscalerV80(8, 4, current_width=12)
    with pytest.raises(ValueError, match="3D"):
        TemporalLagUpscalerV80.build_causal_lag_features(x, 4)
    with pytest.raises(ValueError, match="lag_width"):
        TemporalLagUpscalerV80.build_causal_lag_features(seq, 12)
    with pytest.raises(ValueError, match="2D"):
        build_document_causal_mask_v80(ds[0])


# ---------------------------------------------------------------------------
# 4. Pure-Device FP64 Eigensolver & Zero-linalg Solvers (F03, F04, F17, F18, F19)
# ---------------------------------------------------------------------------
def test_full_eigh_f64_and_spd_solver_f03_singular_and_residual_mutants() -> None:
    """Verify full_eigh_f64_v80 edge dims, Gaussian-elim parity, F03 rank-1 singular & solve_tol mutants."""
    # Direct full_eigh_f64_v80 coverage: n=0, 1, 2 (diag + rotated + swap), 3 (odd pad), 6 (even), zero, NaN, asym
    e0, v0, ok0, _, _ = full_eigh_f64_v80(torch.empty((0, 0), dtype=torch.float64))
    assert bool(ok0.item()) and e0.shape == (0,) and v0.shape == (0, 0)
    e1, v1, ok1, _, _ = full_eigh_f64_v80(torch.tensor([[3.5]], dtype=torch.float64))
    assert bool(ok1.item()) and abs(float(e1[0].item()) - 3.5) <= 1e-15 and abs(float(v1[0, 0].item()) - 1.0) <= 1e-15
    e2_d, _, ok2_d, _, _ = full_eigh_f64_v80(torch.tensor([[1.0, 0.0], [0.0, 5.0]], dtype=torch.float64))
    assert bool(ok2_d.item()) and torch.allclose(e2_d, torch.tensor([5.0, 1.0], dtype=torch.float64))
    e_z, _, ok_z, _, _ = full_eigh_f64_v80(torch.zeros((4, 4), dtype=torch.float64))
    assert bool(ok_z.item()) and float(e_z.abs().max().item()) == 0.0
    with pytest.raises(ValueError, match="square"):
        full_eigh_f64_v80(torch.ones((2, 3)))
    with pytest.raises(ValueError, match="residual_tol"):
        full_eigh_f64_v80(torch.eye(2), residual_tol=0.0)
    with pytest.raises(ValueError, match="n_sweeps"):
        full_eigh_f64_v80(torch.eye(3), n_sweeps=0)

    gen = torch.Generator().manual_seed(23)
    for n in (1, 2, 3, 7):
        a = torch.randn((n, n + 4), generator=gen, dtype=torch.float64)
        g = a @ a.transpose(0, 1) + 0.5 * torch.eye(n, dtype=torch.float64)
        b1 = torch.randn((n,), generator=gen, dtype=torch.float64)
        b2 = torch.randn((n, 3), generator=gen, dtype=torch.float64)
        res1 = solve_spd_eigh_f64_v80(g, b1, use_cuda_graph=False)
        res2 = solve_spd_eigh_f64_v80(g, b2, use_cuda_graph=False)
        assert bool(res1["ok"].item()) and float(res1["solve_rel_res"].item()) <= 1e-12
        assert bool(res2["ok"].item()) and float(res2["solve_rel_res"].item()) <= 1e-12
        assert torch.allclose(res1["solution"], _independent_gaussian_elim_solve(g, b1), atol=1e-11, rtol=1e-11)
        assert torch.allclose(res2["solution"], _independent_gaussian_elim_solve(g, b2), atol=1e-11, rtol=1e-11)

    # F03: Exact Astra rank-1 singular system [[16,12],[12,9]] with consistent RHS MUST return ok=False!
    g_sing = torch.tensor([[16.0, 12.0], [12.0, 9.0]], dtype=torch.float64)
    b_sing = torch.tensor([16.0, 12.0], dtype=torch.float64)
    r_sing = solve_spd_eigh_f64_v80(g_sing, b_sing, use_cuda_graph=False)
    assert not bool(r_sing["ok"].item()), "Singular rank-1 system must NEVER receive ok=True!"

    # F03: Empty-col RHS with negative-definite G MUST still run eigensolver and return ok=False!
    r_ec_bad = solve_spd_eigh_f64_v80(-torch.eye(4, dtype=torch.float64), torch.empty((4, 0)), use_cuda_graph=False)
    assert not bool(r_ec_bad["ok"].item())
    r_ec_ok = solve_spd_eigh_f64_v80(torch.eye(4, dtype=torch.float64), torch.empty((4, 0)), use_cuda_graph=False)
    assert bool(r_ec_ok["ok"].item()) and r_ec_ok["solution"].shape == (4, 0)

    # Strict solve_tol mutant killer: rotated 4x4 cond=1e10 passes SPD (> 1e-12) but fails tight solve_tol!
    h_mat = torch.tensor(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5, 0.5],
        ],
        dtype=torch.float64,
    )
    g_ill = h_mat @ torch.diag(torch.tensor([1.0, 1e-3, 1e-6, 1e-10], dtype=torch.float64)) @ h_mat.T
    b_ill = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float64)
    r_loose = solve_spd_eigh_f64_v80(g_ill, b_ill, solve_tol=1e-4)
    assert bool(r_loose["ok"].item()) and float(r_loose["solve_rel_res"].item()) > 1e-12
    r_tight = solve_spd_eigh_f64_v80(g_ill, b_ill, solve_tol=1e-14)
    assert not bool(r_tight["ok"].item())

    # Edge cases: n=0, zero-RHS, 1e180 & 1e308 scale (F03), skew-symmetric (F03), Hadamard cond=1e11 (F03), NaN
    assert bool(solve_spd_eigh_f64_v80(torch.empty((0, 0)), torch.empty((0,)))["ok"].item())
    r_zero = solve_spd_eigh_f64_v80(torch.eye(4, dtype=torch.float64), torch.zeros((4, 2)))
    assert bool(r_zero["ok"].item()) and float(r_zero["solve_rel_res"].item()) == 0.0
    r_huge = solve_spd_eigh_f64_v80(
        1e180 * torch.eye(4, dtype=torch.float64), 1e180 * torch.ones((4, 2), dtype=torch.float64)
    )
    assert bool(r_huge["ok"].item()) and torch.allclose(r_huge["solution"], torch.ones((4, 2), dtype=torch.float64))
    r_308 = solve_spd_eigh_f64_v80(
        1e308 * torch.eye(3, dtype=torch.float64), 1e308 * torch.ones((3,), dtype=torch.float64)
    )
    assert bool(r_308["ok"].item()) and torch.allclose(r_308["solution"], torch.ones((3,), dtype=torch.float64))
    # F03: Skew-symmetric [[0,1],[-1,0]] MUST fail full_eigh_f64_v80 (symmetric part vanishes!)
    _, _, ok_skew, _, _ = full_eigh_f64_v80(torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64))
    assert not bool(ok_skew.item())
    # F03: Hadamard cond=1e11 MUST be rejected under default solve_tol=1e-7 (Higham eval-error floor!)
    g_h11 = h_mat @ torch.diag(torch.tensor([1.0, 1e-3, 1e-5, 1e-11], dtype=torch.float64)) @ h_mat.T
    g_h8 = h_mat @ torch.diag(torch.tensor([1.0, 1e-3, 1e-5, 1e-8], dtype=torch.float64)) @ h_mat.T
    assert bool(solve_spd_eigh_f64_v80(g_h8, b_ill)["ok"].item())
    assert not bool(solve_spd_eigh_f64_v80(g_h11, b_ill)["ok"].item())
    assert not bool(solve_spd_eigh_f64_v80(torch.diag(torch.tensor([2.0, -1.0, 3.0])), torch.ones(3))["ok"].item())
    assert not bool(solve_spd_eigh_f64_v80(torch.tensor([[2.0, 5.0], [0.0, 2.0]]), torch.ones(2))["ok"].item())
    g_nan = torch.eye(3, dtype=torch.float64)
    g_nan[0, 0] = float("nan")
    assert not bool(solve_spd_eigh_f64_v80(g_nan, torch.ones(3))["ok"].item())
    assert not bool(solve_spd_eigh_f64_v80(torch.eye(3), torch.tensor([1.0, float("nan"), 1.0]))["ok"].item())

    with pytest.raises(ValueError, match="square"):
        solve_spd_eigh_f64_v80(torch.ones((2, 3)), torch.ones(2))
    with pytest.raises(ValueError, match="incompatible"):
        solve_spd_eigh_f64_v80(torch.eye(3), torch.ones(4))
    with pytest.raises(ValueError, match="solve_tol"):
        solve_spd_eigh_f64_v80(torch.eye(3), torch.ones(3), solve_tol=0.0)
    with pytest.raises(ValueError, match="min_eig_floor"):
        solve_spd_eigh_f64_v80(torch.eye(3), torch.ones(3), min_eig_floor=-1.0)


def test_push_through_ridge_c1_f04_f17_and_c2_f18_joint_deployment() -> None:
    """Verify push-through parity, F04 65-dim rank-2 C1, F17 raw vs penalized & F18 C2 joint deployment."""
    gen = torch.Generator().manual_seed(31)
    n_rows, f_kept, d_m = 6, 15, 5
    act = torch.randn((n_rows, f_kept), generator=gen, dtype=torch.float64)
    res = torch.randn((n_rows, d_m), generator=gen, dtype=torch.float64)
    w_rows = torch.tensor([0.5, 1.5, 2.0, 0.25, 1.0, 0.75], dtype=torch.float64)
    for w_arg in (None, w_rows):
        out_t1 = fit_push_through_down_ridge_v80(act, res, row_weights=w_arg, lambda_scale=1e-2, feature_tile=4)
        out_t2 = fit_push_through_down_ridge_v80(act, res, row_weights=w_arg, lambda_scale=1e-2, feature_tile=100)
        assert bool(out_t1["ok"].item()) and torch.allclose(out_t1["delta_down"], out_t2["delta_down"], atol=1e-13)
        sw = torch.ones((n_rows, 1), dtype=torch.float64) if w_arg is None else torch.sqrt(w_arg).unsqueeze(1)
        aw, rw = act * sw, res * sw
        lam = float(out_t1["lam"].item())
        oracle = _independent_gaussian_elim_solve(aw.T @ aw + lam * torch.eye(f_kept, dtype=torch.float64), aw.T @ rw).T
        assert torch.allclose(out_t1["delta_down"], oracle, atol=1e-12, rtol=1e-12)
    assert not bool(
        fit_push_through_down_ridge_v80(act, res, row_weights=torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, 1.0]))[
            "ok"
        ].item()
    )
    with pytest.raises(ValueError, match="2D"):
        fit_push_through_down_ridge_v80(act[0], res)
    with pytest.raises(ValueError, match="mismatch"):
        fit_push_through_down_ridge_v80(act, res[:3])
    with pytest.raises(ValueError, match="lambda_scale"):
        fit_push_through_down_ridge_v80(act, res, lambda_scale=0.0)
    with pytest.raises(ValueError, match="feature_tile"):
        fit_push_through_down_ridge_v80(act, res, feature_tile=0)
    with pytest.raises(ValueError, match="row_weights"):
        fit_push_through_down_ridge_v80(act, res, row_weights=torch.ones(2))

    # F04: Exact Astra 65-dim rank-2 witness where dominant direction is orthogonal to low-index Krylov basis!
    d65 = 65
    x65 = torch.eye(2, dtype=torch.float64)
    y65 = torch.zeros((2, d65), dtype=torch.float64)
    y65[0, 0] = 1.0  # weaker direction in coord 0 (raw gain ~1.0)
    y65[1, d65 - 1] = 2.0  # dominant direction in coord 64 (raw gain ~4.0)
    c1_65 = fit_shared_dictionary_c1_v80([x65], [y65], rank=1, lambda_scale=1e-6, objective="raw")
    assert bool(c1_65["ok"].item())
    assert float(c1_65["shared_gain"].item()) > 3.99, f"Missed dominant direction! gain={c1_65['shared_gain'].item()}"
    assert abs(float(c1_65["u_global"][d65 - 1, 0].item())) > 0.999999

    # F17: Exact Astra raw vs penalized objective witness: X=diag(1,2), Y=diag(1.45,1), rank=1, lam=2.5!
    x17 = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64))
    y17 = torch.diag(torch.tensor([1.45, 1.0], dtype=torch.float64))
    # tr_mean = (1 + 4)/2 = 2.5 -> lambda_scale = 1.0 gives exact lam = 2.5!
    c1_raw = fit_shared_dictionary_c1_v80([x17], [y17], rank=1, lambda_scale=1.0, objective="raw")
    c1_pen = fit_shared_dictionary_c1_v80([x17], [y17], rank=1, lambda_scale=1.0, objective="penalized")
    assert bool(c1_raw["ok"].item()) and bool(c1_pen["ok"].item())
    assert abs(float(c1_raw["u_global"][0, 0].item())) > 0.9999  # raw selects direction 0!
    assert abs(float(c1_pen["u_global"][1, 0].item())) > 0.9999  # penalized selects direction 1!
    assert abs(float(c1_pen["penalized_gain"].item()) - (4.0 / 6.5)) <= 1e-12

    # F04 & R3-10: Cancellation-free C1 shared_gain + finite overflow-safe base_norm/resid_norm at 1e180!
    for big_r in (1e10, 1e180):
        x_big = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        y_big = torch.tensor([[2.0, 0.0], [0.0, big_r]], dtype=torch.float64)
        c1_big = fit_shared_dictionary_c1_v80([x_big], [y_big], rank=1, lambda_scale=1e-12, objective="raw")
        assert bool(c1_big["ok"].item()) and bool(c1_big["spectral_certified"].item()) is True
        assert abs(float(c1_big["shared_gain"].item()) - 4.0) <= 1e-9
        assert bool(torch.isfinite(c1_big["base_norm"]).item()) and bool(
            torch.isfinite(c1_big["shared_resid_norm"]).item()
        )
    # R3-06: C2 cancellation-free raw_innovation immune to orthogonal M=1e10 and M=1e180 residual!
    for m_orth in (0.0, 1e10, 1e180):
        c2_orth = fit_temporal_lag_c2_v80(
            torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64),
            torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64),
            torch.tensor([[0.0], [2.0], [m_orth]], dtype=torch.float64),
            lambda_scale=1e-4,
        )
        assert bool(c2_orth["ok"].item()) and abs(float(c2_orth["raw_innovation"].item()) - 3.99999996) <= 1e-6
        assert bool(torch.isfinite(c2_orth["innovation_frac"]).item()) and bool(
            torch.isfinite(c2_orth["base_norm"]).item()
        )
    y_nan_c1 = y17.clone()
    y_nan_c1[0, 0] = float("nan")
    c1_bad = fit_shared_dictionary_c1_v80([x17], [y_nan_c1], rank=1, lambda_scale=1e-4)
    assert not bool(c1_bad["ok"].item()) and bool(c1_bad["spectral_certified"].item()) is False

    # C1 separation + reversal witnesses
    a_v = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    b_v = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
    y_blk = torch.stack((a_v, b_v), dim=0)
    x_blk = torch.eye(2, dtype=torch.float64)
    c1_sep = fit_shared_dictionary_c1_v80(
        [x_blk] * 4, [y_blk] * 4, rank=2, private_ranks=[1, 1, 1, 1], lambda_scale=1e-12
    )
    assert bool(c1_sep["ok"].item()) and float(c1_sep["spectral_advantage"].item()) > 7.9
    d1 = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    d2 = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    d3 = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
    c1_rev = fit_shared_dictionary_c1_v80(
        [x_blk] * 4,
        [torch.stack((d, d), dim=0) for d in (d1, d2, d3, d1)],
        rank=2,
        private_ranks=[1, 1, 1, 1],
        lambda_scale=1e-12,
    )
    assert bool(c1_rev["ok"].item()) and float(c1_rev["spectral_advantage"].item()) <= -7.9
    assert float(fit_shared_dictionary_c1_v80([x_blk], [y_blk], rank=2)["private_gain_bound"].item()) == 0.0
    assert (
        float(
            fit_shared_dictionary_c1_v80([x_blk, x_blk], [y_blk, y_blk], rank=2, private_ranks=[0, 1])[
                "private_gain_bound"
            ].item()
        )
        > 0.0
    )

    # F18: C2 Schur complement + deployed joint TemporalLagUpscalerV80 matches fitted joint residual energy!
    x_c = torch.randn((10, 3), generator=gen, dtype=torch.float64)
    z_l = torch.randn((10, 4), generator=gen, dtype=torch.float64)
    y_t = torch.randn((10, 5), generator=gen, dtype=torch.float64)
    c2_res = fit_temporal_lag_c2_v80(x_c, z_l, y_t, lambda_scale=1e-2)
    xz = torch.cat((x_c, z_l), dim=1)
    j_sol = _independent_gaussian_elim_solve(
        xz.T @ xz + float(c2_res["lam"].item()) * torch.eye(7, dtype=torch.float64), xz.T @ y_t
    )
    assert bool(c2_res["ok"].item()) and torch.allclose(c2_res["w_x"], j_sol[:3], atol=1e-12)
    assert torch.allclose(c2_res["w_z"], j_sol[3:], atol=1e-12)
    # Duplicate-feature witness: deployed joint module (cur_proj + lag_proj) reproduces joint residual < 1e-5!
    seq_dup = torch.randn((1, 8, 4), generator=gen, dtype=torch.float64)
    seq_dup[0, 1:, :] = seq_dup[0, 0:1, :]  # identical current & lag features on positions 1..7
    lag_dup = TemporalLagUpscalerV80.build_causal_lag_features(seq_dup, 4)
    y_dup = seq_dup[0, 1:] * 1.5
    c2_dup = fit_temporal_lag_c2_v80(seq_dup[0, 1:], lag_dup[0, 1:], y_dup, lambda_scale=1e-6)
    c2_dep = TemporalLagUpscalerV80(4, lag_width=4, current_width=4, dtype=torch.float64)
    with torch.no_grad():
        c2_dep.lag_proj.weight.copy_(c2_dup["w_z"].T)
        assert c2_dep.cur_proj is not None
        c2_dep.cur_proj.weight.copy_(c2_dup["w_x"].T)
    dep_resid = float((y_dup - c2_dep(seq_dup)[0, 1:]).square().sum().item())
    assert dep_resid < 1e-5, f"Deployed C2 joint residual too large: {dep_resid}"

    with pytest.raises(ValueError, match="objective"):
        fit_shared_dictionary_c1_v80([x_blk], [y_blk], rank=1, objective="bad")
    with pytest.raises(ValueError, match="non-empty"):
        fit_shared_dictionary_c1_v80([], [], rank=1)
    with pytest.raises(ValueError, match="rank"):
        fit_shared_dictionary_c1_v80([x_blk], [y_blk], rank=0)
    with pytest.raises(ValueError, match="lambda_scale"):
        fit_shared_dictionary_c1_v80([x_blk], [y_blk], rank=1, lambda_scale=-1.0)
    with pytest.raises(ValueError, match="private_ranks"):
        fit_shared_dictionary_c1_v80([x_blk], [y_blk], rank=1, private_ranks=[1, 1])
    with pytest.raises(ValueError, match="private_ranks"):
        fit_shared_dictionary_c1_v80([x_blk], [y_blk], rank=1, private_ranks=[99])
    with pytest.raises(ValueError, match="mismatch"):
        fit_shared_dictionary_c1_v80([torch.ones((3, 2))], [y_blk], rank=1)
    with pytest.raises(ValueError, match="2D"):
        fit_temporal_lag_c2_v80(x_c[0], z_l, y_t)
    with pytest.raises(ValueError, match="mismatch"):
        fit_temporal_lag_c2_v80(x_c, z_l[:2], y_t)
    with pytest.raises(ValueError, match="lambda_scale"):
        fit_temporal_lag_c2_v80(x_c, z_l, y_t, lambda_scale=0.0)
    with pytest.raises(ValueError, match="positive"):
        fit_temporal_lag_c2_v80(torch.empty((4, 0)), z_l[:4], y_t[:4])


def test_terminal_fisher_oracle_parity_and_f19_shift_weights_tile_guards() -> None:
    """Verify exact Jacobian parity, F19 1e6 head-shift invariance, invalid weights & vocab_tile < V guard."""
    gen = torch.Generator().manual_seed(53)
    m_rows, d_m, v_sz, p_at = 5, 8, 29, 4
    hb = torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    ht = hb + 0.15 * torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    amp = torch.randn((m_rows, p_at), generator=gen, dtype=torch.float64)
    v_dirs = torch.randn((d_m, p_at), generator=gen, dtype=torch.float64)
    gam = torch.ones((d_m,), dtype=torch.float64) + 0.1 * torch.randn((d_m,), generator=gen, dtype=torch.float64)
    lm_w = torch.randn((v_sz, d_m), generator=gen, dtype=torch.float64)
    w_rows = torch.tensor([0.1, 0.2, 0.3, 0.25, 0.15], dtype=torch.float64)
    eps = 1e-6

    tiled = fit_terminal_fisher_32atoms_v80(
        hb, ht, amp, v_dirs, gam, lm_w, row_weights=w_rows, rms_eps=eps, vocab_tile=7, lambda_grid=(1e-4, 1e-2)
    )
    assert bool(tiled["ok"].item())

    # F19: Constant 1e6 shift invariance + exact binary 2**32 shift (kills remove-head-centering mutant by >1e3!)
    shift_vec = torch.linspace(0.5, 1.5, d_m, dtype=torch.float64) * 1e6
    tiled_shifted = fit_terminal_fisher_32atoms_v80(
        hb,
        ht,
        amp,
        v_dirs,
        gam,
        lm_w + shift_vec.unsqueeze(0),
        row_weights=w_rows,
        rms_eps=eps,
        vocab_tile=7,
        lambda_grid=(1e-4, 1e-2),
    )
    assert bool(tiled_shifted["ok"].item())
    for k in ("fisher_gram", "fisher_rhs", "base_fisher_energy", "base_kl", "theta"):
        assert torch.allclose(tiled[k], tiled_shifted[k], atol=1e-9, rtol=1e-9), k
    lm_w_int = torch.randint(-4, 5, (v_sz, d_m), generator=gen).to(dtype=torch.float64)
    t_int = fit_terminal_fisher_32atoms_v80(
        hb, ht, amp, v_dirs, gam, lm_w_int, row_weights=w_rows, rms_eps=eps, vocab_tile=7, lambda_grid=(1e-4, 1e-2)
    )
    t_int_sh = fit_terminal_fisher_32atoms_v80(
        hb,
        ht,
        amp,
        v_dirs,
        gam,
        lm_w_int + float(2**32),
        row_weights=w_rows,
        rms_eps=eps,
        vocab_tile=7,
        lambda_grid=(1e-4, 1e-2),
    )
    assert bool(t_int["ok"].item()) and bool(t_int_sh["ok"].item())
    for k in ("fisher_gram", "fisher_rhs", "base_fisher_energy", "base_kl", "theta"):
        assert torch.allclose(t_int[k], t_int_sh[k], atol=1e-10, rtol=1e-10), k

    # F19: Near-identical teacher/base MUST produce nonnegative base_kl >= 0.0 (never negative cancellation!)
    ht_near = hb + 1e-12 * torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    r_near = fit_terminal_fisher_32atoms_v80(
        hb, ht_near, amp, v_dirs, gam, lm_w, row_weights=w_rows, rms_eps=eps, vocab_tile=7
    )
    assert bool(r_near["ok"].item()) and float(r_near["base_kl"].item()) >= 0.0

    # F19 + Mutant killer: Negative, all-zero, or overflowing [1e308, 1e308] row_weights MUST return ok=False!
    r_neg = fit_terminal_fisher_32atoms_v80(
        hb, ht, amp, v_dirs, gam, lm_w, row_weights=torch.tensor([1.0, -0.5, 1.0, 1.0, 1.0]), vocab_tile=7
    )
    r_zero = fit_terminal_fisher_32atoms_v80(
        hb, ht, amp, v_dirs, gam, lm_w, row_weights=torch.zeros(m_rows), vocab_tile=7
    )
    # Explicit dtype=torch.float64 so inputs are genuinely finite & ONLY their sum overflows (kills R3-09 mutant!)
    r_ovf_w = fit_terminal_fisher_32atoms_v80(
        hb[:2],
        ht[:2],
        amp[:2],
        v_dirs,
        gam,
        lm_w,
        row_weights=torch.tensor([1e308, 1e308], dtype=torch.float64),
        vocab_tile=7,
    )
    assert not bool(r_neg["ok"].item()) and not bool(r_zero["ok"].item()) and not bool(r_ovf_w["ok"].item())

    # F19: vocab_tile >= V rejected by default; allow_full_vocab_tile=True permitted explicitly
    with pytest.raises(ValueError, match="strictly < vocab_size"):
        fit_terminal_fisher_32atoms_v80(hb, ht, amp, v_dirs, gam, lm_w, vocab_tile=v_sz)
    r_full = fit_terminal_fisher_32atoms_v80(hb, ht, amp, v_dirs, gam, lm_w, vocab_tile=64, allow_full_vocab_tile=True)
    assert bool(r_full["ok"].item())

    # Independent explicit dense Jacobian oracle
    s2_b = hb.square().mean(dim=-1, keepdim=True) + eps
    s_b = torch.sqrt(s2_b)
    nb, nt = (hb / s_b) * gam, (ht / torch.sqrt(ht.square().mean(dim=-1, keepdim=True) + eps)) * gam
    zb, zt = nb @ lm_w.T, nt @ lm_w.T
    log_p, log_q = torch.log_softmax(zt, dim=-1), torch.log_softmax(zb, dim=-1)
    p = torch.exp(log_p)
    k_ref, b_ref, f0_ref, kl_ref = (
        torch.zeros((p_at, p_at), dtype=torch.float64),
        torch.zeros((p_at,), dtype=torch.float64),
        0.0,
        0.0,
    )
    for i in range(m_rows):
        wi, hi, si = float(w_rows[i].item()), hb[i], float(s_b[i, 0].item())
        j_rms = torch.diag(gam) @ (torch.eye(d_m, dtype=torch.float64) / si - torch.outer(hi, hi) / (d_m * (si**3)))
        d_i = ((lm_w @ j_rms) @ v_dirs) * amp[i].unsqueeze(0)
        pi = p[i]
        f_mat = torch.diag(pi) - torch.outer(pi, pi)
        u_i = zt[i] - zb[i]
        k_ref = k_ref + wi * (d_i.T @ f_mat @ d_i)
        b_ref = b_ref + wi * (d_i.T @ (f_mat @ u_i))
        f0_ref += wi * float((u_i @ (f_mat @ u_i)).item())
        kl_ref += wi * float((pi * (log_p[i] - log_q[i])).sum().item())
    assert torch.allclose(tiled["fisher_gram"], k_ref, atol=1e-11, rtol=1e-11)
    assert torch.allclose(tiled["fisher_rhs"], b_ref, atol=1e-11, rtol=1e-11)
    assert abs(float(tiled["base_fisher_energy"].item()) - f0_ref) <= 1e-11
    assert abs(float(tiled["base_kl"].item()) - kl_ref) <= 1e-12

    with pytest.raises(ValueError, match="2D"):
        fit_terminal_fisher_32atoms_v80(hb[0], ht, amp, v_dirs, gam, lm_w, vocab_tile=7)
    with pytest.raises(ValueError, match="mismatch"):
        fit_terminal_fisher_32atoms_v80(hb, ht[:2], amp, v_dirs, gam, lm_w, vocab_tile=7)
    with pytest.raises(ValueError, match="atom_dirs"):
        fit_terminal_fisher_32atoms_v80(hb, ht, amp[:, :2], v_dirs, gam, lm_w, vocab_tile=7)
    with pytest.raises(ValueError, match="lm_head_weight"):
        fit_terminal_fisher_32atoms_v80(hb, ht, amp, v_dirs, gam[:2], lm_w, vocab_tile=7)
    with pytest.raises(ValueError, match="vocab_tile"):
        fit_terminal_fisher_32atoms_v80(hb, ht, amp, v_dirs, gam, lm_w, vocab_tile=0)
    with pytest.raises(ValueError, match="non-empty"):
        fit_terminal_fisher_32atoms_v80(hb, ht, amp, v_dirs, gam, lm_w, vocab_tile=7, lambda_grid=())
    with pytest.raises(ValueError, match="row_weights"):
        fit_terminal_fisher_32atoms_v80(hb, ht, amp, v_dirs, gam, lm_w, vocab_tile=7, row_weights=torch.ones(2))


# ---------------------------------------------------------------------------
# 5. Certificates, Counterexamples A/B/C (F05), Dual (F06), Gates (F07), Bootstrap (F09), Phi (F24), A7 (F25)
# ---------------------------------------------------------------------------
def test_phi_f24_kl_counterexamples_f05_dual_f06_and_a7_f25() -> None:
    """Close F05 (Counterexamples A/B/C), F06 (1e-200/1e200 + tightness mutant), F24 (+710) & F25 (A7 shift)."""
    # F24: phi(+710), phi(722.949) unclipped accuracy, phi(+inf)=+inf (NOT NaN!) & phi(-1e-4) < 1e-15!
    s_vals = torch.tensor(
        [0.0, 1e-10, -1e-4, 2.0, -1000.0, -1e150, 710.0, 722.949, 800.0, float("+inf"), float("-inf"), float("nan")],
        dtype=torch.float64,
    )
    p_vals = phi_stable_f64_v80(s_vals)
    assert abs(float(p_vals[0].item()) - 0.5) <= 1e-15
    assert abs(float(p_vals[1].item()) - (0.5 + 1e-10 / 6.0)) <= 1e-15
    ref_m1e4 = 0.5 - 1e-4 / 6.0 + 1e-8 / 24.0 - 1e-12 / 120.0 + 1e-16 / 720.0
    assert abs(float(p_vals[2].item()) - ref_m1e4) <= 1e-15
    assert abs(float(p_vals[3].item()) - (math.expm1(2.0) - 2.0) / 4.0) <= 1e-15
    assert abs(float(p_vals[4].item()) - 999.0 / 1_000_000.0) <= 1e-15
    assert abs(float(p_vals[5].item()) - 1e-150) <= 1e-165
    ref_710 = math.exp(710.0 - 2.0 * math.log(710.0))
    assert math.isfinite(float(p_vals[6].item())) and abs(float(p_vals[6].item()) - ref_710) / ref_710 <= 1e-13
    ref_722 = math.exp(722.949 - 2.0 * math.log(722.949))
    assert math.isfinite(float(p_vals[7].item())) and abs(float(p_vals[7].item()) - ref_722) / ref_722 <= 1e-12
    assert math.isinf(float(p_vals[8].item())) and float(p_vals[8].item()) > 0.0
    assert math.isinf(float(p_vals[9].item())) and float(p_vals[9].item()) > 0.0
    assert float(p_vals[10].item()) == 0.0 and math.isnan(float(p_vals[11].item()))

    # F05 Counterexample A: z_P = z_C = (0, -26), z_Q = (0, -50) -> rho_cert <= 1.0 on BOTH exact and tiled!
    zp_a = torch.tensor([[0.0, -26.0]], dtype=torch.float64)
    zq_a = torch.tensor([[0.0, -50.0]], dtype=torch.float64)
    eye2 = torch.eye(2, dtype=torch.float64)
    for res_a in (
        exact_kl_gain_and_certs_v80(zp_a, zq_a, zp_a),
        tiled_kl_and_certs_from_hidden_v80(zp_a, zq_a, zp_a, eye2, vocab_tile=1),
    ):
        assert bool(res_a["bounds_valid"].item()) and bool(res_a["rho_cert_valid"].item())
        assert float(res_a["rho_cert"].item()) <= 1.0 + 1e-15
        assert float(res_a["rho_cert"].item()) <= float(res_a["r_kl"].item()) + 1e-15

    # F05 Counterexample B: z_C = z_Q + 1e9 -> B^- == B^+ == 0, bounds_valid=True!
    zp_b = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    zq_b = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    res_b = exact_kl_gain_and_certs_v80(zp_b, zq_b, zq_b + 1e9)
    assert bool(res_b["bounds_valid"].item())
    assert float(res_b["b_minus_mean"].item()) == 0.0 and float(res_b["b_plus_mean"].item()) == 0.0
    assert abs(float(res_b["exact_gain"].item())) <= 1e-15

    # F05 Counterexample C: z_P = (0, 2), z_Q = z_C = (1e16, 1e16) -> positive exact KL 0.3278133255!
    zp_c = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    zq_c = torch.tensor([[1e16, 1e16]], dtype=torch.float64)
    for res_c in (
        exact_kl_gain_and_certs_v80(zp_c, zq_c, zq_c),
        tiled_kl_and_certs_from_hidden_v80(zp_c, zq_c, zq_c, eye2, vocab_tile=1),
    ):
        assert bool(res_c["bounds_valid"].item())
        assert abs(float(res_c["kl_base"].item()) - 0.3278133254727378) <= 1e-12
        assert abs(float(res_c["kl_cand"].item()) - 0.3278133254727378) <= 1e-12

    # Tiled == exact parity + overflowing weight sum + nonfinite direct + zero denom rho_cert_valid=False
    gen = torch.Generator().manual_seed(67)
    m_rows, d_m, v_sz = 6, 8, 37
    lm_w = torch.randn((v_sz, d_m), generator=gen, dtype=torch.float64)
    ht = torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    hb = ht + 0.3 * torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    hc = ht + 0.1 * torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    hd = ht + 0.2 * torch.randn((m_rows, d_m), generator=gen, dtype=torch.float64)
    w_rows = torch.tensor([1.0, 2.0, 1.0, 3.0, 1.0, 2.0], dtype=torch.float64)
    ex = exact_kl_gain_and_certs_v80(ht @ lm_w.T, hb @ lm_w.T, hc @ lm_w.T, weights=w_rows, z_direct=hd @ lm_w.T)
    ti = tiled_kl_and_certs_from_hidden_v80(ht, hb, hc, lm_w, norm_h_direct=hd, weights=w_rows, vocab_tile=7)
    assert bool(ex["bounds_valid"].item()) and bool(ti["rho_cert_valid"].item())
    for k in ("kl_base", "kl_cand", "kl_direct", "exact_gain", "cert_gain_lower", "r_kl", "rho_cert"):
        assert abs(float(ex[k].item()) - float(ti[k].item())) <= 1e-12, k

    # P0-01 / R3-01 (F05): Decisive near-identical, shifted near-identical, pre-matmul 1e16 head & mutant killers!
    zt_dec = torch.tensor([[0.0, 1.8620982857828356]], dtype=torch.float64)
    zb_dec = torch.tensor([[0.0, 1.8620982857828363]], dtype=torch.float64)
    zc_dec = torch.tensor([[0.0, 1.8620982857828348]], dtype=torch.float64)
    for res_dec in (
        exact_kl_gain_and_certs_v80(zt_dec, zb_dec, zc_dec),
        tiled_kl_and_certs_from_hidden_v80(zt_dec, zb_dec, zc_dec, eye2, vocab_tile=1),
    ):
        # Strictly kills BOTH remove-Sterbenz-diff AND remove-FP64-margins mutants!
        assert bool(res_dec["bounds_valid"].item()) and bool(res_dec["rho_cert_valid"].item())
        assert abs(float(res_dec["r_kl"].item()) - (-0.7777777777777785)) <= 1e-10
        assert float(res_dec["cert_gain_lower"].item()) < float(res_dec["exact_gain"].item())
        assert float(res_dec["rho_cert"].item()) < float(res_dec["r_kl"].item())
        assert float(res_dec["rho_cert"].item()) <= -0.7777777777777785

    # R3-01 shifted near-identical witness: teacher=[4, 6-2^-50], base=[0, 2], cand=[-1-2^-52, 1] -> exact -0.5625!
    zt_sh = torch.tensor([[4.0, 5.999999999999999]], dtype=torch.float64)
    zb_sh = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    zc_sh = torch.tensor([[-1.0000000000000002, 1.0]], dtype=torch.float64)
    for res_sh in (
        exact_kl_gain_and_certs_v80(zt_sh, zb_sh, zc_sh),
        tiled_kl_and_certs_from_hidden_v80(zt_sh, zb_sh, zc_sh, eye2, vocab_tile=1),
    ):
        assert bool(res_sh["bounds_valid"].item()) and bool(res_sh["rho_cert_valid"].item())
        assert abs(float(res_sh["r_kl"].item()) - (-0.5625)) <= 1e-11
        assert float(res_sh["rho_cert"].item()) <= -0.5625

    # R3-01 pre-matmul head common offset [[1e16, 0], [1e16, 1]] -> exact r_kl = -4.594114182!
    ti_h16 = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 2.0]], dtype=torch.float64),
        torch.tensor([[1.0, -1.0]], dtype=torch.float64),
        torch.tensor([[1e16, 0.0], [1e16, 1.0]], dtype=torch.float64),
        vocab_tile=1,
    )
    assert bool(ti_h16["bounds_valid"].item()) and bool(ti_h16["rho_cert_valid"].item())
    assert abs(float(ti_h16["r_kl"].item()) - (-4.594114182)) <= 1e-6
    assert float(ti_h16["rho_cert"].item()) <= -4.594114182

    # R3-09 mutant killer (replace tiled pre-matmul deltas with post-matmul subtraction):
    # Post-matmul swallows 1e-10 into 2e8; pre-matmul preserves exact KL_base=1.25e-21, KL_cand=5e-21, r_kl=-3.0!
    ti_pre = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[0.0, 1e8, -1e8]], dtype=torch.float64),
        torch.tensor([[1e-10, 1e8, -1e8]], dtype=torch.float64),
        torch.tensor([[2e-10, 1e8, -1e8]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0, 1.0], [1.0, 2.0, 2.0]], dtype=torch.float64),
        vocab_tile=1,
    )
    assert bool(ti_pre["bounds_valid"].item()) and abs(float(ti_pre["r_kl"].item()) - (-3.0)) <= 1e-4

    # Tail underflow (-400, -800, -401) -> bounds_valid=False (never B+=0 with bounds_valid=True!)
    zt_u = torch.tensor([[0.0, -400.0]], dtype=torch.float64)
    zb_u = torch.tensor([[0.0, -800.0]], dtype=torch.float64)
    zc_u = torch.tensor([[0.0, -401.0]], dtype=torch.float64)
    assert not bool(exact_kl_gain_and_certs_v80(zt_u, zb_u, zc_u)["bounds_valid"].item())
    assert not bool(tiled_kl_and_certs_from_hidden_v80(zt_u, zb_u, zc_u, eye2, vocab_tile=1)["bounds_valid"].item())
    # Finite z_direct=[1e308, -1e308] producing kl_direct=inf MUST set bounds_valid=False!
    zd_inf = torch.tensor([[1e308, -1e308]], dtype=torch.float64)
    assert not bool(exact_kl_gain_and_certs_v80(zp_b, zq_b, zq_b, z_direct=zd_inf)["bounds_valid"].item())
    assert not bool(
        tiled_kl_and_certs_from_hidden_v80(zp_b, zq_b, zq_b, eye2, norm_h_direct=zd_inf, vocab_tile=1)[
            "bounds_valid"
        ].item()
    )

    # P0-01 / R3-09: Exact 90-digit Decimal oracle (converts BEFORE subtraction!) across ALL 6 families + shifted!
    import decimal

    def _dec_kl(z1_row: list[float], z2_row: list[float]) -> decimal.Decimal:
        with decimal.localcontext() as ctx:
            ctx.prec = 90
            d1 = [decimal.Decimal(x) for x in z1_row]
            d2 = [decimal.Decimal(x) for x in z2_row]
            m1, m2 = max(d1), max(d2)
            e1 = [(x - m1).exp() for x in d1]
            e2 = [(x - m2).exp() for x in d2]
            s1, s2 = sum(e1), sum(e2)
            p1 = [v / s1 for v in e1]
            lp1 = [(x - m1) - s1.ln() for x in d1]
            lp2 = [(x - m2) - s2.ln() for x in d2]
            return sum(pi * (a - b) for pi, a, b in zip(p1, lp1, lp2, strict=True))

    gen_dec = torch.Generator().manual_seed(713)
    dec_cases: list[tuple[list[float], list[float], list[float]]] = []
    for scale in (1.0, 1e-6, 1e-10, 1e-15, 15.0):
        for _ in range(8):
            base_x = float(torch.randn((), generator=gen_dec, dtype=torch.float64).item()) * 3.0
            db = float(torch.randn((), generator=gen_dec, dtype=torch.float64).item()) * scale
            dc = float(torch.randn((), generator=gen_dec, dtype=torch.float64).item()) * scale
            dec_cases.append(([0.0, base_x], [0.0, base_x + db], [0.0, base_x + dc]))
    # Family 6: large common shifts (1e9, 1e16) & shifted 6 - k*2^-50 family!
    for k_sh in range(1, 9):
        dec_cases.append(([4.0, 6.0 - k_sh * (2.0**-50)], [0.0, 2.0], [-1.0000000000000002, 1.0]))
    for sh_c in (1e9, 1e16):
        dec_cases.append(([0.0, 2.0], [sh_c, sh_c + 2.0], [sh_c, sh_c]))
    for z1, z2, z3 in dec_cases:
        kl_b_d = _dec_kl(z1, z2)
        kl_c_d = _dec_kl(z1, z3)
        gain_d = kl_b_d - kl_c_d
        t1, t2, t3 = (
            torch.tensor([z1], dtype=torch.float64),
            torch.tensor([z2], dtype=torch.float64),
            torch.tensor([z3], dtype=torch.float64),
        )
        for out_k in (
            exact_kl_gain_and_certs_v80(t1, t2, t3),
            tiled_kl_and_certs_from_hidden_v80(t1, t2, t3, eye2, vocab_tile=1),
        ):
            if bool(out_k["bounds_valid"].item()):
                assert decimal.Decimal(out_k["cert_gain_lower"].item()) <= gain_d
            if bool(out_k["rho_cert_valid"].item()) and kl_b_d > 0:
                assert decimal.Decimal(out_k["rho_cert"].item()) <= gain_d / kl_b_d

    # Zero base KL -> rho_cert_valid MUST be False!
    c_ext = exact_kl_gain_and_certs_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1000.0]], dtype=torch.float64),
    )
    assert bool(c_ext["bounds_valid"].item()) and not bool(c_ext["rho_cert_valid"].item())
    # Mutant killer: Overflowing [1e308, 1e308] weight sum MUST fail on ALL certificate functions!
    w_ovf2 = torch.tensor([1e308, 1e308], dtype=torch.float64)
    res_ovf_ex = exact_kl_gain_and_certs_v80(zp_c.repeat(2, 1), zq_c.repeat(2, 1), zq_c.repeat(2, 1), weights=w_ovf2)
    assert not bool(res_ovf_ex["bounds_valid"].item()) and not bool(res_ovf_ex["rho_cert_valid"].item())
    res_ovf_ti = tiled_kl_and_certs_from_hidden_v80(
        zp_c.repeat(2, 1), zq_c.repeat(2, 1), zq_c.repeat(2, 1), eye2, weights=w_ovf2, vocab_tile=1
    )
    assert not bool(res_ovf_ti["bounds_valid"].item()) and not bool(res_ovf_ti["rho_cert_valid"].item())
    assert not bool(
        compute_signed_a7_interaction_v80(zp_c.repeat(2, 1), zq_c.repeat(2, 1), zq_c.repeat(2, 1), weights=w_ovf2)[
            "weights_valid"
        ].item()
    )
    zd_nan = (hd @ lm_w.T).clone()
    zd_nan[0, 0] = float("nan")
    assert not bool(
        exact_kl_gain_and_certs_v80(ht @ lm_w.T, hb @ lm_w.T, hc @ lm_w.T, z_direct=zd_nan)["bounds_valid"].item()
    )

    # F06 / P0-02: Extreme scaling + common-offset cancellation witness (1e16+2, 1e16) + NaN design_a + ovf weights!
    zp_d = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    zq_d = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    a_tiny = torch.tensor([[[1e-200], [0.0]]], dtype=torch.float64)
    dual_ext = compute_convex_dual_upper_bound_v80(zp_d, zq_d, a_tiny, radius=1e200)
    feasible_gain = float(exact_kl_gain_and_certs_v80(zp_d, zq_d, zp_d)["exact_gain"].item())
    assert float(dual_ext["upper_bound_gain"].item()) >= feasible_gain - 1e-12
    # P0-02 / R3-02 witnesses: common 1e16 offset (kills remove-offset-strip!), [1e308,-1e308]*1e-308 & R=2^-52!
    zp_p02 = torch.tensor([[4.0, 0.0]], dtype=torch.float64)
    a_p02 = torch.tensor([[[1e16 + 2.0], [1e16]]], dtype=torch.float64)
    a_p02_ref = torch.tensor([[[2.0], [0.0]]], dtype=torch.float64)
    dual_p02 = compute_convex_dual_upper_bound_v80(zp_p02, zq_d, a_p02, radius=1.0)
    dual_p02_ref = compute_convex_dual_upper_bound_v80(zp_p02, zq_d, a_p02_ref, radius=1.0)
    assert bool(dual_p02["weights_valid"].item()) and float(dual_p02["upper_bound_gain"].item()) >= 0.5302467495
    assert abs(float(dual_p02["dual_grad_norm"].item()) - float(dual_p02_ref["dual_grad_norm"].item())) <= 1e-12
    # Also exact 2**53 offset with small prob diff (0.0498 * 2 < ULP(0.0498 * 2**53)) -> 0.0 without offset strip!
    d_53 = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.2, 0.0]], dtype=torch.float64),
        zq_d,
        torch.tensor([[[float(2**53) + 2.0], [float(2**53)]]], dtype=torch.float64),
        radius=1.0,
    )
    d_53_ref = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.2, 0.0]], dtype=torch.float64), zq_d, a_p02_ref, radius=1.0
    )
    assert abs(float(d_53["dual_grad_norm"].item()) - float(d_53_ref["dual_grad_norm"].item())) <= 1e-12
    # R3-02: mixed-sign [1e308, -1e308] * 1e-308 MUST NOT overflow offset subtraction!
    d_308 = compute_convex_dual_upper_bound_v80(
        zp_p02, zq_d, torch.tensor([[[1e308], [-1e308]]], dtype=torch.float64), radius=1e-308
    )
    assert bool(d_308["weights_valid"].item()) and float(d_308["upper_bound_gain"].item()) >= 0.5302467495
    d_308_ovf = compute_convex_dual_upper_bound_v80(
        zp_p02, zq_d, torch.tensor([[[1e308], [-1e308]]], dtype=torch.float64), radius=1e308
    )
    assert not bool(d_308_ovf["weights_valid"].item()) and math.isnan(float(d_308_ovf["upper_bound_gain"].item()))
    d_r52 = compute_convex_dual_upper_bound_v80(
        zt_sh, zb_sh, torch.tensor([[[1.0], [0.0]]], dtype=torch.float64), radius=2.0**-52
    )
    assert bool(d_r52["weights_valid"].item()) and float(d_r52["upper_bound_gain"].item()) > 1e-32
    # P0-02: NaN design_a & overflowing weight sum MUST return weights_valid=False & NaN bound!
    a_nan = torch.tensor([[[float("nan")], [0.0]]], dtype=torch.float64)
    dual_nan = compute_convex_dual_upper_bound_v80(zp_d, zq_d, a_nan, radius=1.0)
    assert not bool(dual_nan["weights_valid"].item()) and math.isnan(float(dual_nan["upper_bound_gain"].item()))
    assert not bool(
        compute_convex_dual_upper_bound_v80(
            zp_d.repeat(2, 1), zq_d.repeat(2, 1), a_tiny.repeat(2, 1, 1), radius=1.0, weights=w_ovf2
        )["weights_valid"].item()
    )
    # Kill 2x support_slack mutant: at intermediate z_dual = z_base, support_slack = 1.0 * R * ||grad|| (+ eps)!
    dual_mid = compute_convex_dual_upper_bound_v80(
        zp_d, zq_d, torch.tensor([[[1.0], [0.0]]], dtype=torch.float64), radius=1.0
    )
    expected_slack = float(torch.softmax(zp_d, dim=-1)[0, 0].item() - 0.5)
    assert abs(float(dual_mid["support_slack"].item()) - expected_slack) <= 1e-12
    assert abs(float(dual_mid["upper_bound_gain"].item()) - expected_slack) <= 1e-12

    # F25: Signed A7 interaction invariant under +1e8 AND +1e16 logit shifts!
    for shift in (0.0, 1e8, 1e16):
        a7 = compute_signed_a7_interaction_v80(ht @ lm_w.T, hd @ lm_w.T + shift, hc @ lm_w.T - shift, weights=w_rows)
        assert bool(a7["weights_valid"].item()) and float(a7["raw_identity_residual"].item()) <= 1e-12

    # Validation errors across certificates.py (100% branch coverage!)
    zt_m = ht @ lm_w.T
    zb_m = hb @ lm_w.T
    zc_m = hc @ lm_w.T
    with pytest.raises(ValueError, match="2D"):
        exact_kl_gain_and_certs_v80(zt_m[0], zb_m, zc_m)
    with pytest.raises(ValueError, match="positive"):
        exact_kl_gain_and_certs_v80(torch.empty((2, 0)), torch.empty((2, 0)), torch.empty((2, 0)))
    with pytest.raises(ValueError, match="n_rows"):
        exact_kl_gain_and_certs_v80(torch.empty((0, 4)), torch.empty((0, 4)), torch.empty((0, 4)))
    with pytest.raises(ValueError, match="weights length"):
        exact_kl_gain_and_certs_v80(zt_m, zb_m, zc_m, weights=torch.ones(2))
    with pytest.raises(ValueError, match="z_direct"):
        exact_kl_gain_and_certs_v80(zt_m, zb_m, zc_m, z_direct=zb_m[:2])
    with pytest.raises(ValueError, match="identical"):
        tiled_kl_and_certs_from_hidden_v80(ht[0], hb, hc, lm_w)
    with pytest.raises(ValueError, match="lm_head_weight"):
        tiled_kl_and_certs_from_hidden_v80(ht, hb, hc, lm_w[:, :2])
    with pytest.raises(ValueError, match="vocab_tile"):
        tiled_kl_and_certs_from_hidden_v80(ht, hb, hc, lm_w, vocab_tile=0)
    with pytest.raises(ValueError, match="strictly < vocab_size"):
        tiled_kl_and_certs_from_hidden_v80(ht, hb, hc, lm_w, vocab_tile=v_sz)
    with pytest.raises(ValueError, match="norm_h_direct"):
        tiled_kl_and_certs_from_hidden_v80(ht, hb, hc, lm_w, norm_h_direct=hd[:2], vocab_tile=7)
    assert bool(
        compute_convex_dual_upper_bound_v80(zp_d, zq_d, a_tiny, radius=1.0, z_dual=zp_d)["weights_valid"].item()
    )
    with pytest.raises(ValueError, match="2D"):
        compute_convex_dual_upper_bound_v80(zp_d[0], zq_d, a_tiny, radius=1.0)
    with pytest.raises(ValueError, match="positive"):
        compute_convex_dual_upper_bound_v80(
            torch.empty((1, 0)), torch.empty((1, 0)), torch.empty((1, 0, 1)), radius=1.0
        )
    with pytest.raises(ValueError, match="design_a"):
        compute_convex_dual_upper_bound_v80(zp_d, zq_d, torch.ones((1, 1, 1)), radius=1.0)
    with pytest.raises(ValueError, match="finite nonnegative"):
        compute_convex_dual_upper_bound_v80(zp_d, zq_d, a_tiny, radius=float("nan"))
    with pytest.raises(ValueError, match="finite nonnegative"):
        compute_convex_dual_upper_bound_v80(zp_d, zq_d, a_tiny, radius=float("inf"))
    with pytest.raises(ValueError, match="z_dual"):
        compute_convex_dual_upper_bound_v80(
            zp_d.repeat(2, 1), zq_d.repeat(2, 1), a_tiny.repeat(2, 1, 1), radius=1.0, z_dual=zp_d
        )
    with pytest.raises(ValueError, match="2D"):
        compute_signed_a7_interaction_v80(zt_m[0], zb_m, zc_m)
    with pytest.raises(ValueError, match="positive"):
        compute_signed_a7_interaction_v80(torch.empty((2, 0)), torch.empty((2, 0)), torch.empty((2, 0)))


def test_cluster_bootstrap_f09_and_all_f07_adversarial_gate_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close F09 (2-problem x 40-repeat cluster preservation) and ALL 10 F07 adversarial gate probes!"""
    # F09: 2 independent problems repeated 40 times each MUST preserve [0.0, 1.0] interval via cluster_ids!
    vals_2 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    st_2 = torch.tensor([0, 0], dtype=torch.long)
    vals_80 = torch.cat((torch.zeros(40, dtype=torch.float64), torch.ones(40, dtype=torch.float64)))
    st_80 = torch.zeros(80, dtype=torch.long)
    cl_80 = torch.cat((torch.zeros(40, dtype=torch.long), torch.ones(40, dtype=torch.long)))
    b2 = gpu_stratified_cluster_bootstrap_v80(vals_2, st_2, n_boot=400, seed=13)
    b80_clustered = gpu_stratified_cluster_bootstrap_v80(vals_80, st_80, cluster_ids=cl_80, n_boot=400, seed=13)
    assert b80_clustered["n_clusters"] == 2
    assert abs(b80_clustered["lcb_one_sided"] - b2["lcb_one_sided"]) <= 1e-12
    assert abs(b80_clustered["ucb_one_sided"] - b2["ucb_one_sided"]) <= 1e-12
    assert b80_clustered["lcb_one_sided"] == 0.0 and b80_clustered["ucb_one_sided"] == 1.0

    # Pure-device stratified_cluster_means_device_v80, singleton cluster & validation branches (100% branch cov!)
    b_one = gpu_stratified_cluster_bootstrap_v80(torch.tensor([1.5]), torch.tensor([0]), n_boot=20, chunk_boot=8)
    assert abs(b_one["point_mean"] - 1.5) <= 1e-12 and b_one["n_clusters"] == 1
    cm, cs, mask = stratified_cluster_means_device_v80(
        torch.tensor([1.0, 3.0, 10.0], dtype=torch.float64),
        torch.tensor([0, 0, 1], dtype=torch.long),
        torch.tensor([5, 5, 5], dtype=torch.long),
    )
    assert mask.tolist() == [True, False, True] and abs(float(cm[0].item()) - 2.0) <= 1e-15 and cs[2].item() == 1
    for fn, args, kw, msg in (
        (gpu_stratified_cluster_bootstrap_v80, (vals_2.unsqueeze(0), st_2), {}, "1D"),
        (gpu_stratified_cluster_bootstrap_v80, (vals_2, st_2), {"chunk_boot": 0}, "required"),
        (gpu_stratified_cluster_bootstrap_v80, (torch.tensor([1.0, float("nan")]), st_2), {}, "finite"),
        (gpu_stratified_cluster_bootstrap_v80, (vals_2, torch.tensor([0.0, float("nan")])), {}, "integer dtype"),
        (
            gpu_stratified_cluster_bootstrap_v80,
            (vals_2, st_2),
            {"cluster_ids": torch.tensor([0.0, 1.0])},
            "cluster_ids",
        ),
        (stratified_cluster_means_device_v80, (vals_2.unsqueeze(0), st_2, st_2), {}, "1D"),
        (stratified_cluster_means_device_v80, (vals_2, st_2, st_2[:1]), {}, "identical length"),
        (stratified_cluster_means_device_v80, (vals_2, torch.tensor([0.0, 1.0]), st_2), {}, "integer dtype"),
    ):
        with pytest.raises(ValueError, match=msg):
            fn(*args, **kw)

    # F07: Passing baseline + ALL 10 adversarial records + inclusive == 0.0 boundary mutant killers!
    base_kw: dict[str, Any] = dict(
        three_way_matched=True,
        solvers_ok=True,
        live_evidence_authenticated=True,
        evidence_mode="locked_capability_panel",
        kl_base=1.0,
        kl_direct=0.6,
        kl_cand=0.4,
        kl_cut_diff_ucb=-0.05,
        kl_half_rec_lcb=0.05,
        composite_task_diff_lcb=0.02,
        protected_vs_direct_lcbs={"scaffold": 0.0, "world": -0.005},
        protected_vs_dense_lcbs={"scaffold": -0.01, "world": -0.015},
        closed_book_vs_direct_lcb=-0.01,
        calibration_increase_ucb=0.005,
    )
    # R7-05: Offline bare live_evidence_authenticated=True WITHOUT runtime token + CUDA MUST NEVER emit PASS!
    g_offline = evaluate_upscaling_gates_v80(**base_kw)
    assert g_offline["passed"] is False and g_offline["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"
    from chord_v80.neural_upscaling.stats_and_gates import (
        _mint_live_execution_token_v80,
        authenticate_live_evidence_v80,
    )

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        mp.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
        sp_hex = {
            k: (f"{i}" + "0123456789abcde") * 4 for i, k in enumerate(("calibration", "validation", "evaluation"))
        }
        m_hex = "f0123456789abcde" * 4
        p_kw = dict(model_id="Qwen/Qwen2.5-7B-Instruct", revision="abc1234", manifest_sha256=m_hex, split_sha256=sp_hex)
        g_kw = dict(vocab_size=152_064, d_model=3584, n_layers=28)
        f_kw = dict(post_tokenization_quotas_satisfied=True, corpus_disjoint_ok=True, ozaki_fp64_env_ok=True)
        tok_f07 = _mint_live_execution_token_v80(**p_kw, **g_kw, **f_kw)
        pm_names = (
            "composite_task_diff_lcb protected_vs_direct_lcbs protected_vs_dense_lcbs "
            "closed_book_vs_direct_lcb calibration_increase_ucb"
        ).split()
        pm_f07 = {k: base_kw[k] for k in pm_names}
        p_hex = hashlib.sha256(json.dumps(pm_f07, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        prov_f07 = {**p_kw, **f_kw, "capability_panel_sha256": p_hex, "runtime_attestation_token": tok_f07}
        a_kw = dict(
            synthetic_verification_only=False, synthetic_model_detected=False, device_type="cuda", cuda_available=True
        )
        ok_f07, _ = authenticate_live_evidence_v80(
            n_eval_clusters=1761,
            n_eval_strata=4,
            capability_panel_metrics=pm_f07,
            live_evidence_provenance=prov_f07,
            **a_kw,
            **g_kw,
        )
        assert ok_f07 is True
        base_kw["runtime_attestation_token"] = tok_f07
        g_pass = evaluate_upscaling_gates_v80(**base_kw)
        assert g_pass["passed"] is True and g_pass["verdict"] == "PASS"

        # Strict bool & argument validation loops (exact ValueError guards)
        for bad_kw, msg in (
            ({"three_way_matched": "False"}, "strict bool"),
            ({"evidence_mode": "invalid"}, "evidence_mode"),
            ({"kl_cut_threshold": float("nan")}, "finite real"),
            ({"kl_cut_threshold": 1.0}, "strictly in"),
            ({"calibration_max_increase": -0.1}, "nonnegative"),
            ({"required_protected_keys": ()}, "required_protected_keys"),
        ):
            with pytest.raises(ValueError, match=msg):
                evaluate_upscaling_gates_v80(**{**base_kw, **bad_kw})

        # ALL remaining adversarial probes + F07/F08 unrelated protected keys & integrity_ok=False + ==0.0 killers!
        p_ext = ({"scaffold": 0.0, "world": 0.0, "extra_a": 0.0}, {"scaffold": 0.0, "world": 0.0, "extra_b": 0.0})
        adversarial_fails = [
            *({"kl_cand": v} for v in (float("nan"), float("inf"), -1.0, 2.0)),
            *({k: 0.0} for k in ("kl_cut_diff_ucb", "kl_half_rec_lcb", "composite_task_diff_lcb")),
            *({k: 0.99} for k in ("kl_cut_threshold", "kl_rec_threshold")),
            *({k: {}} for k in ("protected_vs_direct_lcbs", "protected_vs_dense_lcbs")),
            *({k: False} for k in ("integrity_ok", "live_evidence_authenticated", "solvers_ok")),
            {"kl_base": float("inf")},
            {"kl_cut_diff_ucb": float("-inf")},
            {"kl_half_rec_lcb": float("inf")},
            {"synthetic_verification_only": True},
            {"runtime_attestation_token": "forged-token"},
            {"evidence_mode": "kl_only_synthetic"},
            {"closed_book_vs_direct_lcb": -0.03},
            {"calibration_increase_ucb": 0.02},
            {"protected_vs_direct_lcbs": {"x": 0.0}, "protected_vs_dense_lcbs": {"y": 0.0}},
            {"protected_vs_direct_lcbs": p_ext[0], "protected_vs_dense_lcbs": p_ext[1]},
        ]
        for override in adversarial_fails:
            g_fail = evaluate_upscaling_gates_v80(**{**base_kw, **override})
            assert g_fail["passed"] is False, f"Adversarial override unexpectedly passed: {override}"
            if override.get("evidence_mode") == "kl_only_synthetic":
                assert g_fail["verdict"] == "INCOMPLETE_KL_ONLY_NO_CAPABILITY_PANEL"
            elif override.get("synthetic_verification_only") is True:
                assert g_fail["verdict"] == "INCOMPLETE_SYNTHETIC_VERIFICATION_ONLY"
            elif (
                override.get("live_evidence_authenticated") is False
                or override.get("runtime_attestation_token") == "forged-token"
            ):
                assert g_fail["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"
            else:
                assert g_fail["verdict"] == "KILL_OR_INCONCLUSIVE"


# ---------------------------------------------------------------------------
# 6. Corpus Disjointness (F11), Causal Answer Scoring (F12) & Quotas (F26)
# ---------------------------------------------------------------------------
def test_corpus_f11_content_dedup_world_isolation_f12_weights_and_f26_quotas() -> None:
    """Close F11 (content dedup, full-content SHA, zero cross-split distractors), F12 & F26."""
    assert normalize_question_fingerprint_v80("  What is 2+2?! ") == normalize_question_fingerprint_v80("what is 2 2")

    # > 256 facts exercises 3-syllable nonce pool + deduplicates duplicate input facts!
    facts = [(f"Entity{i}", "capital", f"City{i}") for i in range(265)] + [("Entity0", "capital", "City0")]
    groups = build_randomized_world_controls_v80(facts)
    assert len(groups) == 265 and len({g.nonce_entity for g in groups}) == 265
    assert all(g.distractor_entity != g.entity and len(g.items) == 4 for g in groups)
    assert tuple(it.condition for it in groups[0].items) == WORLD_CONDITIONS_V80
    assert groups[0].items[0].to_dict()["condition"] == "closed_book"

    # F11: Identical prompts with DIFFERENT group_ids MUST NOT appear in multiple splits!
    items_dup: list[UpscalingItemV80] = []
    for st in ("reasoning", "code", "scaffold"):
        for g in range(6):
            items_dup.append(
                UpscalingItemV80(f"{st}_{g}", f"grp_{st}_{g}", st, f"ds_{st}", f"Unique {st} Q{g}", f"Ans{g}")
            )
        # Inject identical content under a brand-new group_id
        items_dup.append(
            UpscalingItemV80(f"{st}_clone", f"grp_{st}_CLONE_999", st, f"ds_{st}", f"Unique {st} Q0", "Ans0")
        )
    w_facts = [(f"WorldEnt{i}", "capital", f"WorldCity{i}") for i in range(9)]
    b1 = build_locked_disjoint_splits_with_world_facts_v80(
        items_dup, w_facts, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert b1["disjoint_ok"] is True
    # Zero eval world facts may appear inside any calibration distractor prompt!
    eval_entities = {
        it.prompt.split(" of ")[-1].rstrip("?")
        for it in b1["splits"]["evaluation"]
        if it.stratum == "world" and it.condition == "closed_book"
    }
    cal_world_prompts = [it.prompt for it in b1["splits"]["calibration"] if it.stratum == "world"]
    assert eval_entities and all(ent.startswith("WorldEnt") for ent in eval_entities) and cal_world_prompts
    for ent in eval_entities:
        assert all(ent not in p for p in cal_world_prompts), f"Eval world fact {ent} leaked into calibration!"

    # F11 / R3-09: Edit ONLY prompt OR ONLY reference_answer on a NON-duplicated item (i==1, no clone!)
    items_edited_p = [
        UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, it.prompt + " edited", it.reference_answer)
        if i == 1
        else it
        for i, it in enumerate(items_dup)
    ]
    items_edited_a = [
        UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, it.prompt, it.reference_answer + "_alt")
        if i == 1
        else it
        for i, it in enumerate(items_dup)
    ]
    b2 = build_locked_disjoint_splits_with_world_facts_v80(
        items_edited_p, w_facts, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    b3 = build_locked_disjoint_splits_with_world_facts_v80(
        items_edited_a, w_facts, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert b1["split_sha256"] != b2["split_sha256"] and b1["split_sha256"] != b3["split_sha256"]
    # F11: Injective JSON digest rejects tab/newline boundary collisions ("Q\ta","b") vs ("Q","a\tb")!
    it_tab1 = [
        UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, "Q\ta", "b") if i == 0 else it
        for i, it in enumerate(items_dup)
    ]
    it_tab2 = [
        UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, "Q", "a\tb") if i == 0 else it
        for i, it in enumerate(items_dup)
    ]
    sp_t1 = build_locked_disjoint_splits_with_world_facts_v80(
        it_tab1, w_facts, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    sp_t2 = build_locked_disjoint_splits_with_world_facts_v80(
        it_tab2, w_facts, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert sp_t1["split_sha256"] != sp_t2["split_sha256"]
    # F11: Conflicting facts on same (entity, attribute) deduplicated so no self-equivalent distractors!
    g_conf = build_randomized_world_controls_v80(
        [("A", "color", "red"), ("A", "color", "green"), ("B", "city", "Rome")]
    )
    assert len(g_conf) == 2

    # F11: Synthetic batches at V=16, T=4, seed=21 MUST have zero overlapping sequences across splits!
    syn = build_synthetic_upscaling_batches_v80(
        vocab_size=16, seq_len=4, n_cal_seqs=8, n_val_seqs=4, n_eval_seqs=8, seed=21
    )
    cal_rows = {tuple(r.tolist()) for r in syn["calibration"]["input_ids"]}
    val_rows = {tuple(r.tolist()) for r in syn["validation"]["input_ids"]}
    eval_rows = {tuple(r.tolist()) for r in syn["evaluation"]["input_ids"]}
    assert cal_rows.isdisjoint(val_rows) and cal_rows.isdisjoint(eval_rows) and val_rows.isdisjoint(eval_rows)

    # F12: Equal problem-stratum weights preserve equal problem mass across unequal answer lengths!
    # Stratum 0 has Problem 0 (1 token) & Problem 1 (4 tokens); Stratum 1 has Problem 2 (2 tokens)
    s_w = torch.tensor([0, 0, 0, 0, 0, 1, 1], dtype=torch.long)
    p_w = torch.tensor([0, 1, 1, 1, 1, 2, 2], dtype=torch.long)
    w_ep = compute_equal_problem_stratum_weights_v80(s_w, p_w)
    assert abs(float(w_ep[0].item()) - 0.25) <= 1e-14
    assert abs(float(w_ep[1:5].sum().item()) - 0.25) <= 1e-14
    assert abs(float(w_ep[5:].sum().item()) - 0.50) <= 1e-14
    assert abs(float(compute_equal_stratum_weights_v80(s_w)[s_w == 0].sum().item()) - 0.5) <= 1e-14

    # F26 + Mutant killer: 255 complete 4-condition world groups MUST fail (kills 256->1 mutant!),
    # 256 incomplete 1-condition world groups MUST fail (F26!), and 256 complete 4-condition groups PASS!
    from chord_v80.neural_upscaling.corpus import _check_locked_panel_quotas_v80

    base_full_eval: list[UpscalingItemV80] = []
    for ds_name, st_name, cnt in (
        ("gsm8k", "reasoning", 200),
        ("math500", "reasoning", 200),
        ("humaneval", "code", 164),
        ("mbpp", "code", 200),
        ("ifeval", "scaffold", 541),
        ("squad", "scaffold", 200),
    ):
        for k in range(cnt):
            base_full_eval.append(
                UpscalingItemV80(f"{ds_name}_{k}", f"g_{ds_name}_{k}", st_name, ds_name, f"P{k}", "A")
            )
    w255_complete = [
        UpscalingItemV80(f"wc_{g}_{c}", f"wg_{g}", "world", "world_controls", f"WP{g}_{c}", "V", c)
        for g in range(255)
        for c in WORLD_CONDITIONS_V80
    ]
    w256_complete = w255_complete + [
        UpscalingItemV80(f"wc_255_{c}", "wg_255", "world", "world_controls", f"WP255_{c}", "V", c)
        for c in WORLD_CONDITIONS_V80
    ]
    w256_incomplete = [
        UpscalingItemV80(f"wi_{g}", f"wgi_{g}", "world", "world_controls", f"WI{g}", "V", "closed_book")
        for g in range(256)
    ]
    q_255 = _check_locked_panel_quotas_v80(base_full_eval + w255_complete)
    q_256 = _check_locked_panel_quotas_v80(base_full_eval + w256_complete)
    q_inc = _check_locked_panel_quotas_v80(base_full_eval + w256_incomplete)
    assert not q_255["satisfied"] and any("world_groups:255/256" in m for m in q_255["missing"])
    assert q_256["satisfied"] is True and q_256["complete_world_groups"] == 256
    assert not q_inc["satisfied"] and q_inc["complete_world_groups"] == 0
    # R3-08: Wrong stratum bindings (assigning all non-world quota items to "code") MUST fail quotas!
    wrong_strata_eval = [
        UpscalingItemV80(it.item_id, it.group_id, "code", it.dataset, it.prompt, it.reference_answer, it.condition)
        for it in base_full_eval
    ]
    q_wrong_st = _check_locked_panel_quotas_v80(wrong_strata_eval + w256_complete)
    assert not q_wrong_st["satisfied"] and len(q_wrong_st["missing"]) == 4

    # F26: enforce_locked_quotas=True rejects undersized split!
    with pytest.raises(ValueError, match="Locked panel quotas unsatisfied"):
        build_locked_disjoint_splits_with_world_facts_v80(
            items_dup,
            w_facts,
            n_cal_groups_per_stratum=2,
            n_val_groups_per_stratum=2,
            n_eval_groups_per_stratum=2,
            enforce_locked_quotas=True,
        )
    # R4-07: squad in "world" MUST fail quotas; squad in "scaffold" + raw world_facts satisfies complete panel!
    bad_squad_world = [
        UpscalingItemV80(it.item_id, it.group_id, "world", it.dataset, it.prompt, it.reference_answer, it.condition)
        if it.dataset == "squad"
        else it
        for it in base_full_eval
    ]
    assert not _check_locked_panel_quotas_v80(bad_squad_world + w256_complete)["satisfied"]
    # F11, R3-07 & R4-06: Pre-expanded World Controls (canonical, leading space, "Context :", or unparseable) FAIL!
    all_4_leak = items_dup + [it for g in build_randomized_world_controls_v80(w_facts) for it in g.items]
    assert not build_locked_disjoint_splits_v80(
        all_4_leak, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]
    for mod_fn in (
        lambda p: " " + p,
        lambda p: p.replace("Context:", "Context :"),
        lambda p: p.replace("Context:", "Factoid:"),
    ):
        all_4_mut_leak = items_dup + [
            UpscalingItemV80(
                it.item_id, it.group_id, it.stratum, it.dataset, mod_fn(it.prompt), it.reference_answer, it.condition
            )
            for g in build_randomized_world_controls_v80(w_facts)
            for it in g.items
        ]
        assert not build_locked_disjoint_splits_v80(
            all_4_mut_leak, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"]
    all_4_clean = items_dup + [
        UpscalingItemV80(f"w_plain_{k}", f"grp_w_plain_{k}", "world", "squad", f"Plain world Q{k}", f"WAns{k}")
        for k in range(6)
    ]
    assert build_locked_disjoint_splits_v80(
        all_4_clean, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]
    all_4 = all_4_clean
    with pytest.raises(ValueError, match="at least 2"):
        build_randomized_world_controls_v80([("A", "b", "c"), ("A", "b", "c")])
    with pytest.raises(ValueError, match="positive"):
        build_locked_disjoint_splits_v80(
            all_4, n_cal_groups_per_stratum=0, n_val_groups_per_stratum=1, n_eval_groups_per_stratum=1
        )
    with pytest.raises(ValueError, match="Unknown stratum"):
        build_locked_disjoint_splits_v80(
            [UpscalingItemV80("x", "g", "bad", "d", "p", "a")],
            n_cal_groups_per_stratum=1,
            n_val_groups_per_stratum=1,
            n_eval_groups_per_stratum=1,
        )
    with pytest.raises(ValueError, match="distinct groups"):
        build_locked_disjoint_splits_v80(
            all_4, n_cal_groups_per_stratum=4, n_val_groups_per_stratum=4, n_eval_groups_per_stratum=4
        )
    with pytest.raises(ValueError, match="distinct world facts"):
        build_locked_disjoint_splits_with_world_facts_v80(
            items_dup, w_facts[:2], n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )
    with pytest.raises(ValueError, match="non-empty"):
        compute_equal_stratum_weights_v80(torch.empty((0,), dtype=torch.long))
    with pytest.raises(ValueError, match="non-empty"):
        compute_equal_problem_stratum_weights_v80(
            torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.long)
        )
    with pytest.raises(ValueError, match="identical length"):
        compute_equal_problem_stratum_weights_v80(s_w, p_w[:2])
    with pytest.raises(ValueError, match="vocab_size"):
        build_synthetic_upscaling_batches_v80(vocab_size=8)
    with pytest.raises(ValueError, match="at least 4"):
        build_synthetic_upscaling_batches_v80(vocab_size=32, n_cal_seqs=2)


# ---------------------------------------------------------------------------
# 7. Streaming Fit Lifetimes (F01/F21), Buffer Rollback (F22), Failed C2 (F10), Gates (F08)
# ---------------------------------------------------------------------------
def test_streaming_f01_bounded_lifetimes_f21_11_forwards_f22_rollback_and_f10_failed_c2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove <= L+1 live packed MLPs (F01), exactly 11 full forwards (F21), buffer rollback (F22) & failed C2 (F10)."""
    assert resolve_stage_layers_v80("layer27", 28) == (27,)
    assert resolve_stage_layers_v80("five-layer", 28) == (0, 7, 14, 21, 27)
    assert resolve_stage_layers_v80("five-layer", 4) == (0, 1, 2, 3)
    assert resolve_stage_layers_v80("five-layer", 12) == (0, 3, 6, 8, 11)
    assert resolve_stage_layers_v80("full-t2", 4) == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="positive"):
        resolve_stage_layers_v80("layer27", 0)
    with pytest.raises(ValueError, match="Unsupported stage"):
        resolve_stage_layers_v80("bad-stage", 4)

    # F22: Invalid step fractions rejected
    with pytest.raises(ValueError, match="non-empty"):
        _validate_step_fractions_v80(())
    for bad_step in (-0.5, 2.0, float("nan"), True):
        with pytest.raises(ValueError, match="Step fraction"):
            _validate_step_fractions_v80((0.0, bad_step))  # type: ignore[arg-type]

    model = build_mini_qwen2_swiglu_v80(vocab_size=48, d_model=16, d_ff=32, n_layers=3, n_heads=4, seed=9)
    batches = build_synthetic_upscaling_batches_v80(
        vocab_size=48, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=9
    )

    # F01 & F21: Track peak simultaneously live packed/paired/widened MLPs AND actual full backbone forwards!
    import chord_v80.neural_upscaling.streaming_fit as sf_mod

    live_mods: weakref.WeakSet[nn.Module] = weakref.WeakSet()
    peak_live = [0]
    fwd_cnt = [0]

    def _track_factory(fn: Any) -> Any:
        def _wrapped(*a: Any, **k: Any) -> Any:
            gc.collect()
            mod = fn(*a, **k)
            live_mods.add(mod)
            peak_live[0] = max(peak_live[0], len(live_mods))
            return mod

        return _wrapped

    orig_bb_fwd = model.model.forward

    def _counted_bb(*a: Any, **k: Any) -> Any:
        fwd_cnt[0] += 1
        return orig_bb_fwd(*a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "build_canonical_packed_from_mlp_v80", _track_factory(build_canonical_packed_from_mlp_v80))
        mp.setattr(sf_mod, "build_paired_from_mlp_v80", _track_factory(build_paired_from_mlp_v80))
        mp.setattr(sf_mod, "widen_swiglu_exact_v80", _track_factory(widen_swiglu_exact_v80))
        mp.setattr(model.model, "forward", _counted_bb)
        res_life = stream_fit_stage_arms_v80(
            model,
            batches,
            stage="full-t2",
            layer_base_widths={0: 20, 1: 20, 2: 20},
            layer_inc_widths={0: 4, 1: 4, 2: 4},
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            use_cuda_graph=False,
        )
    # Peak live packed/paired/widened MLPs MUST be <= L + 1 = 4 (vs 4*L = 12 in R1!) & forwards == 11 (vs 47!)
    assert peak_live[0] <= 4, f"Arms coexisted in memory! peak_live={peak_live[0]}"
    assert fwd_cnt[0] == 11 and res_life["fit_diagnostics"]["full_backbone_forwards"] == 11

    # P0-03: collect_scored_hidden_states_v80 MUST retain ONLY compact [N_scored, d] rows (0 [B,T,d] layer banks!)
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
    from chord_v80.neural_upscaling.streaming_helpers import (
        _derive_feature_terminal_atoms_v80,
        collect_scored_hidden_states_v80,
    )

    uw_chk = unwrap_text_backbone_v80(model)
    cap_chk = collect_scored_hidden_states_v80(
        uw_chk,
        batches["calibration"],
        capture_layer_indices=(0, 1, 2),
        capture_pre_norm=True,
        capture_entry_layer=0,
        capture_c2_lag_width=2,
    )
    n_sc_cal = int(batches["calibration"]["answer_mask"].sum().item())
    assert "mlp_in_seq" not in cap_chk and "mlp_out_seq" not in cap_chk
    for l_c in (0, 1, 2):
        assert cap_chk["mlp_in_rows"][l_c].shape == (n_sc_cal, 16)
        assert cap_chk["mlp_out_rows"][l_c].shape == (n_sc_cal, 16)
        assert cap_chk["c2_lag_rows"][l_c].shape == (n_sc_cal, 2)
    # R3-09 mutant killer: recursively audit ALL retained tensors/storages (not just specific keys!)
    entry_hidden_obj = cap_chk["layer_entry"]["hidden"]
    max_compact_elems = n_sc_cal * 16

    def _check_compact_tree(obj: Any, path_k: str) -> None:
        if isinstance(obj, torch.Tensor):
            if obj is entry_hidden_obj:
                return
            assert int(obj.numel()) <= max_compact_elems, f"Hidden full-seq bank retained at {path_k}: {obj.shape}"
            assert int(obj.untyped_storage().nbytes()) <= max(max_compact_elems * obj.element_size(), 512), (
                f"Oversized backing storage at {path_k}: {obj.untyped_storage().nbytes()} B"
            )
        elif isinstance(obj, dict):
            for kk, vv in obj.items():
                _check_compact_tree(vv, f"{path_k}.{kk}")
        elif isinstance(obj, (list, tuple)):
            for ii, vv in enumerate(obj):
                _check_compact_tree(vv, f"{path_k}[{ii}]")

    _check_compact_tree(cap_chk, "cap_chk")

    # Mutant killer (replace feature-derived amplitudes with ones): amplitudes MUST vary with input features!
    atom_dirs, atom_amps = _derive_feature_terminal_atoms_v80(
        cap_chk["mlp_in_rows"][2].to(dtype=torch.float64),
        cap_chk["mlp_out_rows"][2].to(dtype=torch.float64),
        n_atoms=4,
    )
    assert atom_amps.shape == (n_sc_cal, 4) and atom_dirs.shape == (16, 4)
    assert float(atom_amps.std(dim=0).min().item()) > 1e-3
    assert not torch.allclose(atom_amps, torch.ones_like(atom_amps))

    # Mutant killer (zero deployed C2 current coefficients): verify deployed cur_proj.weight is non-zero!
    c2_cur_norms: list[float] = []
    orig_c2_cls = sf_mod.TemporalLagUpscalerV80

    class _SpyC2(orig_c2_cls):  # type: ignore[misc]
        def forward(self, x: torch.Tensor, *, doc_starts: torch.Tensor | None = None) -> torch.Tensor:
            if self.cur_proj is not None:
                c2_cur_norms.append(float(self.cur_proj.weight.detach().abs().max().item()))
            return super().forward(x, doc_starts=doc_starts)

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "TemporalLagUpscalerV80", _SpyC2)
        stream_fit_stage_arms_v80(
            model,
            batches,
            stage="layer27",
            layer_base_widths={2: 20},
            layer_inc_widths={2: 4},
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            use_cuda_graph=False,
        )
    assert c2_cur_norms and max(c2_cur_norms) > 1e-6, "Deployed C2 cur_proj.weight must be non-zero!"

    # F13: Invalid layer width args rejected before touching model
    with pytest.raises(ValueError, match="layer_base_widths"):
        stream_fit_stage_arms_v80(model, batches, stage="layer27", layer_base_widths={2: 0}, layer_inc_widths={2: 2})
    with pytest.raises(ValueError, match="layer_inc_widths"):
        stream_fit_stage_arms_v80(model, batches, stage="layer27", layer_base_widths={2: 16}, layer_inc_widths={2: -2})
    with pytest.raises(ValueError, match="exceeds"):
        stream_fit_stage_arms_v80(model, batches, stage="layer27", layer_base_widths={2: 28}, layer_inc_widths={2: 8})

    # F22: Transactional rollback restores original MLPs, in-place mutated buffers AND reassigned buffers!
    model.register_buffer("sentinel_counter", torch.tensor([7.0, 11.0], dtype=torch.float32))
    for idx_b, lyr in enumerate(model.model.layers):
        lyr.register_buffer("reassign_buf", torch.full((3,), float(idx_b + 1), dtype=torch.float32))
    orig_reassign_ids = [id(lyr.reassign_buf) for lyr in model.model.layers]
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    orig_mlps = [layer.mlp for layer in model.model.layers]

    def _boom_mutating(*_a: Any, **_kw: Any) -> dict[str, Any]:
        model.sentinel_counter.add_(99.0)  # in-place buffer mutation!
        for lyr in model.model.layers:
            lyr.register_buffer("reassign_buf", torch.full((3,), -777.0, dtype=torch.float32))  # reassignment!
        raise RuntimeError("injected_fault_with_buffer_mutation")

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_push_through_down_ridge_v80", _boom_mutating)
        with pytest.raises(RuntimeError, match="injected_fault_with_buffer_mutation"):
            stream_fit_stage_arms_v80(
                model,
                batches,
                stage="layer27",
                layer_base_widths={2: 20},
                layer_inc_widths={2: 4},
                vocab_tile=16,
                c1_rank=2,
                c2_lag_width=2,
                n_terminal_atoms=4,
                use_cuda_graph=False,
            )
    for idx, orig_m in enumerate(orig_mlps):
        assert model.model.layers[idx].mlp is orig_m
        assert id(model.model.layers[idx].reassign_buf) == orig_reassign_ids[idx]
    for k, v in model.state_dict().items():
        assert torch.equal(v, snap[k]), f"Buffer or weight {k} mutated after rollback!"

    # Mutant killers (ignore C1 / Fisher solver success flag) WITH FINITE ZERO TENSORS!
    def _fail_c1_finite(x_list: Any, y_list: Any, **kw: Any) -> dict[str, Any]:
        r = int(kw.get("rank", 2))
        d = int(y_list[0].shape[1])
        return {
            "u_global": torch.zeros((d, r), dtype=torch.float64),
            "layer_maps": [torch.zeros((r, int(x.shape[1])), dtype=torch.float64) for x in x_list],
            "ok": torch.tensor(False),
            "spectral_certified": False,
            "shared_gain": torch.tensor(0.0, dtype=torch.float64),
            "penalized_gain": torch.tensor(0.0, dtype=torch.float64),
            "spectral_advantage": torch.tensor(0.0, dtype=torch.float64),
            "objective": "raw",
        }

    def _fail_fisher_finite(*_a: Any, **kw: Any) -> dict[str, Any]:
        p = int(_a[3].shape[1])
        return {
            "ok": torch.tensor(False),
            "theta": torch.zeros((p,), dtype=torch.float64),
            "fisher_gain": torch.tensor(0.0, dtype=torch.float64),
            "rho_f": torch.tensor(0.0, dtype=torch.float64),
            "base_fisher_energy": torch.tensor(1.0, dtype=torch.float64),
            "base_kl": torch.tensor(0.1, dtype=torch.float64),
            "best_lambda": torch.tensor(1e-3, dtype=torch.float64),
        }

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_shared_dictionary_c1_v80", _fail_c1_finite)
        rep_c1f = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
        )
    assert (
        rep_c1f["fit_diagnostics"]["c1_solver_ok"] is False
        and rep_c1f["ok"] is False
        and rep_c1f["gates"]["passed"] is False
    )

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_terminal_fisher_32atoms_v80", _fail_fisher_finite)
        rep_ff = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
        )
    assert (
        rep_ff["fit_diagnostics"]["terminal_fisher_ok"] is False
        and rep_ff["ok"] is False
        and rep_ff["gates"]["passed"] is False
    )

    # F10: 1e100 FP64->FP32 cast overflow across Direct, C5, C1 & C2 rejected with ZERO non-finite forwards!
    nonfinite_fwds = [0]
    orig_l2_fwd = model.model.layers[2].forward

    def _watch_nonfinite(*a: Any, **k: Any) -> Any:
        for p in model.model.layers[2].mlp.parameters():
            if not bool(torch.isfinite(p).all().item()):
                nonfinite_fwds[0] += 1
        return orig_l2_fwd(*a, **k)

    def _ovf_pt(act_rows: torch.Tensor, residual_rows: torch.Tensor, **_kw: Any) -> dict[str, torch.Tensor]:
        return {
            "delta_down": torch.full((int(residual_rows.shape[1]), int(act_rows.shape[1])), 1e100, dtype=torch.float64),
            "ok": torch.tensor(True),
        }

    with monkeypatch.context() as mp:
        mp.setattr(model.model.layers[2], "forward", _watch_nonfinite)
        mp.setattr(sf_mod, "fit_push_through_down_ridge_v80", _ovf_pt)
        rep_pt_ovf = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
        )
    assert nonfinite_fwds[0] == 0, f"Executed {nonfinite_fwds[0]} forwards with non-finite FP32 cast weights!"
    assert not rep_pt_ovf["fit_diagnostics"]["direct_solver_ok"] and not rep_pt_ovf["fit_diagnostics"]["c5_solver_ok"]
    assert rep_pt_ovf["ok"] is False

    def _ovf_c1(x_list: Any, y_list: Any, **kw: Any) -> dict[str, Any]:
        d = int(y_list[0].shape[1])
        r = int(kw.get("rank", 2))
        return {
            "u_global": torch.full((d, r), 1e100, dtype=torch.float64),
            "layer_maps": [torch.ones((r, int(x.shape[1])), dtype=torch.float64) for x in x_list],
            "ok": torch.tensor(True),
            "spectral_certified": True,
            "shared_gain": torch.tensor(1.0, dtype=torch.float64),
            "penalized_gain": torch.tensor(1.0, dtype=torch.float64),
            "spectral_advantage": torch.tensor(0.0, dtype=torch.float64),
            "objective": "raw",
        }

    def _ovf_c2(cur_x: torch.Tensor, lag_z: torch.Tensor, target_y: torch.Tensor, **_kw: Any) -> dict[str, Any]:
        return {
            "w_x": torch.full((int(cur_x.shape[1]), int(target_y.shape[1])), 1e100, dtype=torch.float64),
            "w_z": torch.zeros((int(lag_z.shape[1]), int(target_y.shape[1])), dtype=torch.float64),
            "ok": torch.tensor(True),
            "innovation_frac": torch.tensor(0.5, dtype=torch.float64),
        }

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_shared_dictionary_c1_v80", _ovf_c1)
        rep_c1_ovf = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
        )
    assert rep_c1_ovf["fit_diagnostics"]["c1_solver_ok"] is False and rep_c1_ovf["ok"] is False

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_temporal_lag_c2_v80", _ovf_c2)
        rep_c2_ovf = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
        )
    assert rep_c2_ovf["fit_diagnostics"]["c2_solver_ok"] is False and rep_c2_ovf["ok"] is False

    # F10: Failed C2 NaN fit MUST NOT install NaN weights & MUST force pipeline ok=False!
    def _fail_c2(*_a: Any, **_kw: Any) -> dict[str, torch.Tensor]:
        return {
            "w_x": torch.full((2, 16), float("nan"), dtype=torch.float64),
            "w_z": torch.full((2, 16), float("nan"), dtype=torch.float64),
            "ok": torch.tensor(False),
            "innovation_frac": torch.tensor(float("nan"), dtype=torch.float64),
        }

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_temporal_lag_c2_v80", _fail_c2)
        rep_c2_fail = run_neural_upscaling_experiment_v80(
            model,
            batches,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
        )
    assert rep_c2_fail["ok"] is False
    assert rep_c2_fail["fit_diagnostics"]["c2_solver_ok"] is False
    assert rep_c2_fail["arm_certificates"]["c2_lag"]["bounds_valid"] is True  # finite fallback!
    assert rep_c2_fail["gates"]["passed"] is False

    # F10: NaN delta_down & failed solver in direct/C5 rejected cleanly
    def _nan_delta(act_rows: torch.Tensor, residual_rows: torch.Tensor, **_kw: Any) -> dict[str, torch.Tensor]:
        return {
            "delta_down": torch.full(
                (int(residual_rows.shape[1]), int(act_rows.shape[1])), float("nan"), dtype=torch.float64
            ),
            "ok": torch.tensor(True),  # inconsistent ok=True with NaN delta MUST still be caught!
        }

    with monkeypatch.context() as mp:
        mp.setattr(sf_mod, "fit_push_through_down_ridge_v80", _nan_delta)
        out_nan = stream_fit_stage_arms_v80(
            model,
            batches,
            stage="layer27",
            layer_base_widths={2: 20},
            layer_inc_widths={2: 4},
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            use_cuda_graph=False,
        )
    assert out_nan["fit_diagnostics"]["direct_solver_ok"] is False
    assert out_nan["fit_diagnostics"]["c5_solver_ok"] is False

    # Direct _select_best_step_fraction_v80 NaN delta & fallback full-forward path
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80

    uw = unwrap_text_backbone_v80(model)
    mod_p = build_canonical_packed_from_mlp_v80(uw.decoder_layers[2].mlp, torch.arange(20))
    st_f, kl_f, ok_f = _select_best_step_fraction_v80(
        uw,
        2,
        mod_p,
        torch.full((16, 20), float("nan"), dtype=torch.float64),
        batches["validation"],
        torch.zeros((12, 16)),
        torch.zeros((12, 16)),
        torch.ones(12) / 12.0,
        uw.lm_head.weight.detach(),
        vocab_tile=16,
    )
    assert float(st_f.item()) == 0.0 and math.isnan(float(kl_f.item())) and (not bool(ok_f.item()))
    # Restore layer 2 cleanly & test non-entry fallback path
    st_ok, _, ok_fb = _select_best_step_fraction_v80(
        uw,
        2,
        mod_p,
        torch.zeros((16, 20), dtype=torch.float64),
        batches["validation"],
        torch.zeros((12, 16)),
        torch.zeros((12, 16)),
        torch.ones(12) / 12.0,
        uw.lm_head.weight.detach(),
        vocab_tile=16,
        step_fractions=(0.0, 0.5),
    )
    assert bool(ok_fb.item()) is True and float(st_ok.item()) == 0.0
    uw.decoder_layers[2].mlp = orig_mlps[2]

    # Helper edge cases in streaming_helpers.py & synthetic_model.py
    ids = torch.randint(0, 48, (2, 6))
    assert model(ids, return_dict=True).logits.shape == (2, 6, 48)
    assert model(ids, return_dict=False).shape == (2, 6, 48)
    assert model.model(ids, return_dict=False).shape == (2, 6, 16)
    with pytest.raises(ValueError, match="divisible"):
        MiniQwen2SwiGLUV80(vocab_size=48, d_model=15, d_ff=32, n_layers=2, n_heads=4)

    class _RawTensorBB(nn.Module):
        def forward(self, input_ids: torch.Tensor, **_kw: Any) -> torch.Tensor:
            return input_ids.to(dtype=torch.float32)

    class _BadBB(nn.Module):
        def forward(self, input_ids: torch.Tensor, **_kw: Any) -> object:
            return SimpleNamespace(last_hidden_state=None)

    class _SlidingBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(sliding_window=2, layer_types=["full_attention", "sliding_attention"])
            self.seen_mask: Any = None

        def forward(self, input_ids: torch.Tensor, **kw: Any) -> torch.Tensor:
            self.seen_mask = kw.get("attention_mask")
            return input_ids.to(dtype=torch.float32)

    assert _extract_backbone_hidden_v80(_RawTensorBB(), ids).shape == (2, 6)
    sl_bb = _SlidingBB()
    ds_sl = torch.tensor([[True, False, False, True, False, False], [True, False, False, True, False, False]])
    _extract_backbone_hidden_v80(sl_bb, ids, doc_starts=ds_sl)
    assert isinstance(sl_bb.seen_mask, dict) and set(sl_bb.seen_mask) == {"full_attention", "sliding_attention"}
    assert float(sl_bb.seen_mask["sliding_attention"][0, 0, 2, 0].item()) < -1e30  # distance 2 >= window 2!
    assert float(sl_bb.seen_mask["sliding_attention"][0, 0, 2, 1].item()) == 0.0  # distance 1 < window 2!
    with pytest.raises(TypeError, match="last_hidden_state"):
        _extract_backbone_hidden_v80(_BadBB(), ids)
    w_rms, eps_rms = _extract_rms_params_v80(MiniRMSNormV80(8, eps=1e-5))
    assert w_rms.shape == (8,) and eps_rms == 1e-5
    with pytest.raises(ValueError, match="Tensor weight"):
        _extract_rms_params_v80(nn.Identity())
    with pytest.raises(ValueError, match="at least one scored token"):
        _select_scored_flat_rows(torch.zeros((2, 4, 8)), torch.zeros((2, 4), dtype=torch.bool))
    with pytest.raises(ValueError, match="at least one scored token"):
        _expand_per_seq_to_scored_rows(torch.tensor([0, 1]), torch.zeros((2, 4), dtype=torch.bool))


def test_smoke_f02_exact_instantiated_bytes_f08_no_kl_proxy_pass_and_admission(tmp_path: Path) -> None:
    """Verify exact instantiated ledger byte parity (F02), no KL-proxy PASS (F08) & admission reject."""
    for st in ("layer27", "five-layer", "full-t2"):
        out_p = tmp_path / f"smoke_{st}.json"
        rep = run_neural_upscaling_smoke_v80(stage=st, output_json=out_p)
        assert rep["schema_version"] == NEURAL_UPSCALING_SCHEMA_V80 and rep["ok"] is True
        assert rep["synthetic_verification_only"] is True
        # F08: Without locked capability panel, verdict MUST NEVER be PASS!
        assert rep["gates"]["passed"] is False
        assert rep["gates"]["verdict"] == "INCOMPLETE_KL_ONLY_NO_CAPABILITY_PANEL"
        # F02: Reported direct_t2 resident bytes MUST match actual instantiated model bytes to the exact byte!
        geom = rep["model_geometry"]
        t_widths = rep["plans"]["t_eps"]["layer_widths"]
        expected_res = geom["other_bytes"] + sum(t_widths) * 3 * geom["elem_bytes"] * geom["d_model"]
        assert rep["ledgers"]["direct_t2"]["resident_bytes"] == expected_res
        assert rep["ledgers"]["three_way_match_c5_vs_direct"]["matched"] is True
        # F25: Full-vocab tiled A7 diagnostic present and exact!
        assert rep["signed_a7_diagnostic"]["vocab_size"] == geom["vocab_size"]
        assert rep["signed_a7_diagnostic"]["raw_identity_residual"] <= 1e-12
        assert "entrypoint" in validate_run_provenance_v80(
            json.loads(out_p.read_text(encoding="utf-8"))["run_provenance"]
        )

    # Explicit capability_panel_metrics path + admission rejection
    m = build_mini_qwen2_swiglu_v80(vocab_size=48, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=5)
    b = build_synthetic_upscaling_batches_v80(vocab_size=48, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4)
    rep_panel = run_neural_upscaling_experiment_v80(
        m,
        b,
        stage="layer27",
        align=4,
        vocab_tile=16,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=4,
        n_boot=20,
        use_cuda_graph=False,
        capability_panel_metrics={
            "composite_task_diff_lcb": 0.05,
            "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
            "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
            "closed_book_vs_direct_lcb": 0.0,
            "calibration_increase_ucb": 0.002,
        },
    )
    assert rep_panel["ok"] is True and rep_panel["gates"]["evidence_mode"] == "locked_capability_panel"
    # R3-04: Synthetic run with passing panel metrics MUST NEVER emit verdict=="PASS"!
    m_syn1 = build_mini_qwen2_swiglu_v80(vocab_size=16, d_model=4, d_ff=12, n_layers=1, n_heads=2, seed=37)
    b_syn1 = build_synthetic_upscaling_batches_v80(
        vocab_size=16, seq_len=4, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=713
    )
    rep_syn_panel = run_neural_upscaling_experiment_v80(
        m_syn1,
        b_syn1,
        stage="layer27",
        align=2,
        vocab_tile=8,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=2,
        n_boot=20,
        synthetic_verification_only=True,
        use_cuda_graph=False,
        capability_panel_metrics={
            "composite_task_diff_lcb": 0.05,
            "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
            "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
            "closed_book_vs_direct_lcb": 0.0,
            "calibration_increase_ucb": 0.002,
        },
    )
    assert rep_syn_panel["gates"]["passed"] is False
    assert rep_syn_panel["gates"]["verdict"] == "INCOMPLETE_SYNTHETIC_VERIFICATION_ONLY"
    assert rep_syn_panel["gates"]["checks"]["non_synthetic_live_evidence"] is False
    # F08: Injected failed widening replay alongside passing capability panel MUST NEVER produce verdict=="PASS"!
    import chord_v80.neural_upscaling.pipeline as pipe_mod

    orig_stream = pipe_mod.stream_fit_stage_arms_v80

    def _bad_widen_stream(*a: Any, **k: Any) -> dict[str, Any]:
        out = orig_stream(*a, **k)
        out["fit_diagnostics"]["widened_vs_m80_max_hidden_diff"] = 1.0
        return out

    orig_pipe_stream = pipe_mod.stream_fit_stage_arms_v80
    pipe_mod.stream_fit_stage_arms_v80 = _bad_widen_stream  # type: ignore[assignment]
    try:
        rep_bad_widen = run_neural_upscaling_experiment_v80(
            m,
            b,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=20,
            use_cuda_graph=False,
            capability_panel_metrics={
                "composite_task_diff_lcb": 0.05,
                "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
                "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
                "closed_book_vs_direct_lcb": 0.0,
                "calibration_increase_ucb": 0.002,
            },
        )
    finally:
        pipe_mod.stream_fit_stage_arms_v80 = orig_pipe_stream  # type: ignore[assignment]
    assert rep_bad_widen["ok"] is False and rep_bad_widen["gates"]["verdict"] != "PASS"
    assert rep_bad_widen["gates"]["checks"]["pipeline_integrity_and_replay_ok"] is False

    with pytest.raises(RuntimeError, match="L4 memory admission rejected"):
        run_neural_upscaling_experiment_v80(
            m, b, stage="layer27", align=4, cap_bytes=1, enforce_memory_admission=True, use_cuda_graph=False
        )
    # R3-09 mutant killer: prove pipeline passes (batch_size, seq_len, c2_lag_width) into memory admission!
    b_long = build_synthetic_upscaling_batches_v80(
        vocab_size=48, seq_len=64, n_cal_seqs=8, n_val_seqs=8, n_eval_seqs=8, seed=17
    )
    n_cal_l = int(b_long["calibration"]["answer_mask"].sum().item())
    res_b_m = sum(p.numel() * p.element_size() for p in m.parameters())
    peak_no_seq = check_l4_memory_admission_v80(
        resident_weights_bytes=res_b_m,
        d_model=16,
        d_ff=32,
        n_cal_rows=max(1, n_cal_l),
        n_layers_cached=1,
        n_atoms=4,
        vocab_tile=16,
        batch_size=0,
        seq_len=0,
        c2_lag_width=0,
        elem_bytes=4,
    ).estimated_peak_bytes
    peak_with_seq = check_l4_memory_admission_v80(
        resident_weights_bytes=res_b_m,
        d_model=16,
        d_ff=32,
        n_cal_rows=max(1, n_cal_l),
        n_layers_cached=1,
        n_atoms=4,
        vocab_tile=16,
        batch_size=8,
        seq_len=64,
        n_heads=4,
        c2_lag_width=2,
        elem_bytes=4,
    ).estimated_peak_bytes
    assert peak_with_seq > peak_no_seq
    mid_cap = (peak_no_seq + peak_with_seq) // 2
    with pytest.raises(RuntimeError, match="L4 memory admission rejected"):
        run_neural_upscaling_experiment_v80(
            m,
            b_long,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c2_lag_width=2,
            n_terminal_atoms=4,
            cap_bytes=mid_cap,
            enforce_memory_admission=True,
            use_cuda_graph=False,
        )


def test_self_test_and_f20_strict_fakecuda_spy_positive_controls(tmp_path: Path) -> None:
    """Verify --self-test passes 10/10 AND StrictFakeCudaSpyV80 traps ALL forbidden ops & (7,7) feature Grams."""
    out_p = tmp_path / "self_test.json"
    res = run_neural_upscaling_self_test_v80(output_json=out_p)
    assert res["passed"] is True and all(res["checks"].values())
    assert "regime_a_widening_fp64_fiber_preservation" in res["checks"]
    assert res["fakecuda_4dtype_audit"]["strict_zero_linalg_ops"] > 0
    assert res["fakecuda_4dtype_audit"]["strict_violations"] == []
    assert "entrypoint" in validate_run_provenance_v80(json.loads(out_p.read_text(encoding="utf-8"))["run_provenance"])

    # F20 positive controls: trap (7,7) feature Gram, linalg, mv_elem_cap, CPU tensor, nonzero & _local_scalar_dense!
    from torch._subclasses.fake_tensor import FakeTensorMode

    with (
        FakeTensorMode(),
        StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=50, forbidden_sq_dims=(7,)) as spy,
    ):
        a = torch.ones((4, 7), device="cuda:0", dtype=torch.float64)
        _ = a.T @ a  # forbidden (7, 7) feature Gram!
        _ = torch.linalg.vector_norm(a)  # forbidden linalg!
        _ = torch.ones((10, 10), device="cuda:0", dtype=torch.float64)  # >= mv_elem_cap=50!
        _ = torch.ones((2, 2), device="cpu", dtype=torch.float64)  # wrong device!
    joined = "\n".join(spy.violations)
    assert "forbidden square tensor shape=(7, 7)" in joined
    assert "forbidden_op" in joined and "linalg" in joined
    assert "mv_elem_cap" in joined
    assert "unexpected device" in joined


def test_cli_f12_causal_tokenizer_gpu_monitor_live_hf_and_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F12 exact causal answer positions, self-contained GPU monitor, live-HF guards & CLI subprocess."""

    # F12: Prompt [1,2,3] + answer [4,5] -> scored hidden positions strictly [2, 3], NOT [3, 4]!
    class _ExactTok:
        pad_token_id = 9
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            t = text.strip()
            if not t:
                return []
            if t == "P3":
                return [1, 2, 3]
            if t == "A2":
                return [4, 5]
            if t == "LONG_P":
                return [1, 2, 3, 4, 5, 6]
            return [((ord(ch) + idx) % 40) + 1 for idx, ch in enumerate(t[:6])]

    it_valid = UpscalingItemV80("v1", "g1", "reasoning", "d", "P3", "A2")
    it_empty_ans = UpscalingItemV80("v2", "g2", "reasoning", "d", "P3", "")
    it_trunc = UpscalingItemV80("v3", "g3", "reasoning", "d", "LONG_P", "A2")
    tok_out = _tokenize_split_items_v80(
        [it_valid, it_empty_ans, it_trunc], _ExactTok(), max_seq_len=5, device=torch.device("cpu")
    )
    assert tok_out["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert tok_out["answer_mask"].tolist() == [[False, False, True, True, False]]
    assert tok_out["problem_ids"].tolist() == [0]
    with pytest.raises(ValueError, match="0 valid scored tokens"):
        _tokenize_split_items_v80([it_empty_ans, it_trunc], _ExactTok(), max_seq_len=5, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="empty split"):
        _tokenize_split_items_v80([], _ExactTok(), max_seq_len=8, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="max_seq_len"):
        _tokenize_split_items_v80([it_valid], _ExactTok(), max_seq_len=1, device=torch.device("cpu"))

    # F12: Space-preserving tokenizer (real HF Qwen2Tokenizer): empty/whitespace & truncated answers excluded!
    class _SpacePreservingTok:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [(ord(ch) % 30) + 1 for ch in text]

    tok_sp = _tokenize_split_items_v80(
        [
            UpscalingItemV80("sp1", "g1", "reasoning", "d", "abc", ""),
            UpscalingItemV80("sp2", "g2", "reasoning", "d", "abc", "   "),
            UpscalingItemV80("sp3", "g3", "reasoning", "d", "   ", "xy"),
            UpscalingItemV80("sp4", "g4", "reasoning", "d", "abc", "defg"),  # 3 + 5 = 8 > max_seq_len=5 -> excluded!
            UpscalingItemV80("sp5", "g5", "reasoning", "d", "ab", "x"),  # 2 + 2 = 4 <= 5 -> kept!
        ],
        _SpacePreservingTok(),
        max_seq_len=5,
        device=torch.device("cpu"),
    )
    assert tok_sp["input_ids"].shape[0] == 1 and int(tok_sp["answer_mask"].sum().item()) == 2

    # Self-contained sample_nvidia_smi_v80 & GPUMonitorThreadV80 branches (including stop-and-fix!)
    import chord_v80.neural_upscaling.cli as cli_mod

    with monkeypatch.context() as mp:
        mp.setattr(
            cli_mod.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(returncode=0, stdout="85, 42, 12000, 23000, 55.5\n"),
        )
        s_ok = sample_nvidia_smi_v80("test_ok", host_cpu_util_pct=12.0, step_time_s=0.1)
        assert s_ok["available"] is True and s_ok["gpu_util_pct"] == 85.0
        mp.setattr(cli_mod.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
        assert sample_nvidia_smi_v80("test_rc1")["available"] is False
        mp.setattr(cli_mod.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="bad,csv"))
        assert sample_nvidia_smi_v80("test_short")["available"] is False

        def _os_err(*_a: Any, **_k: Any) -> Any:
            raise OSError("no nvidia-smi")

        mp.setattr(cli_mod.subprocess, "run", _os_err)
        assert sample_nvidia_smi_v80("test_err")["available"] is False

    # GPUMonitorThreadV80 periodic tick + strict stop-and-fix trigger on low GPU utilization
    with monkeypatch.context() as mp:
        mp.setattr(
            cli_mod,
            "sample_nvidia_smi_v80",
            lambda stage, *, host_cpu_util_pct=0.0, step_time_s=None: {
                "available": True,
                "stage": stage,
                "gpu_util_pct": 5.0,
                "host_cpu_util_pct": host_cpu_util_pct,
                "step_time_s": step_time_s,
            },
        )
        with GPUMonitorThreadV80(interval_s=0.05, max_consecutive_low_gpu_ticks=2, strict_stop_and_fix=True) as mon:
            time.sleep(0.08)  # let periodic tick run!
            with pytest.raises(RuntimeError, match="stop-and-fix"):
                mon.record_step("low_step_1", 0.01)
                mon.record_step("low_step_2", 0.01)

    # Ozaki env, CPU fail-closed & manifest loader guards
    monkeypatch.delenv("CUBLAS_EMULATE_DOUBLE_PRECISION", raising=False)
    monkeypatch.delenv("CUBLAS_EMULATION_STRATEGY", raising=False)
    assert check_ozaki_fp64_env_v80()["ok"] is False
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        run_live_hf_neural_upscaling_v80(corpus_manifest=tmp_path / "m.json", device="cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        run_live_hf_neural_upscaling_v80(corpus_manifest=tmp_path / "m.json", device="cuda")
    with pytest.raises(RuntimeError, match="Ozaki FP64 env"):
        run_live_hf_neural_upscaling_v80(
            corpus_manifest=tmp_path / "m.json", device="cuda", model_loader=lambda *a, **k: (nn.Linear(2, 2), None)
        )
    bad_json = tmp_path / "list.json"
    bad_json.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        _load_manifest_raw_v80(bad_json)
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="zero items"):
        _load_manifest_raw_v80(empty_json)

    # End-to-end mocked live-HF execution with manifest_sha256 provenance & real measured step timings (F21/F26)
    manifest_items = [
        {
            "item_id": f"{st}_{g}",
            "group_id": f"grp_{st}_{g}",
            "stratum": st,
            "dataset": f"ds_{st}",
            "prompt": f"Prompt {st} {g}",
            "reference_answer": f"Ans {g}",
        }
        for st in ("reasoning", "code", "scaffold")
        for g in range(6)
    ]
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "items": manifest_items,
                "world_facts": [{"entity": f"FactE{i}", "attribute": "color", "value": f"Val{i}"} for i in range(6)],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    monkeypatch.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
    assert check_ozaki_fp64_env_v80()["ok"] is True

    monkeypatch.setattr(
        cli_mod,
        "sample_nvidia_smi_v80",
        lambda stage, *, host_cpu_util_pct=0.0, step_time_s=None: {
            "available": True,
            "stage": stage,
            "gpu_util_pct": 88.0,
            "host_cpu_util_pct": host_cpu_util_pct,
            "step_time_s": step_time_s,
        },
    )
    cpu_model = build_mini_qwen2_swiglu_v80(vocab_size=48, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=17)

    def _mock_loader(mid: str, rev: str, *, device: torch.device, dtype: torch.dtype) -> tuple[nn.Module, Any]:
        assert mid == DEFAULT_QWEN25_7B_MODEL_ID_V80 and rev == DEFAULT_QWEN25_7B_REVISION_V80
        _ = (device, dtype)
        return cpu_model, _ExactTok()

    orig_tok = cli_mod._tokenize_split_items_v80
    monkeypatch.setattr(
        cli_mod,
        "_tokenize_split_items_v80",
        lambda items, tok, *, max_seq_len, device: orig_tok(
            items, tok, max_seq_len=max_seq_len, device=torch.device("cpu")
        ),
    )
    orig_exp = cli_mod.run_neural_upscaling_experiment_v80
    monkeypatch.setattr(
        cli_mod,
        "run_neural_upscaling_experiment_v80",
        lambda model, batches, **kw: orig_exp(
            model,
            batches,
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            use_cuda_graph=False,
            **kw,
        ),
    )
    live_out = tmp_path / "live_report.json"
    rep_live = run_live_hf_neural_upscaling_v80(
        corpus_manifest=manifest_p,
        stage="layer27",
        device="cuda",
        n_cal_groups_per_stratum=2,
        n_val_groups_per_stratum=2,
        n_eval_groups_per_stratum=2,
        n_boot=40,
        monitor_interval_s=0.05,
        output_json=live_out,
        model_loader=_mock_loader,
    )
    assert rep_live["ok"] is True and rep_live["synthetic_verification_only"] is True
    assert rep_live["synthetic_model_detected"] is True
    assert all(st["step_time_s"] > 0.0 for st in rep_live["gpu_monitor"]["step_timings"])
    prov_extra = rep_live["run_provenance"]["extra"]
    assert len(prov_extra["manifest_sha256"]) == 64
    assert len(prov_extra["split_sha256"]) == 3 and all(len(v) == 64 for v in prov_extra["split_sha256"].values())
    assert "entrypoint" in validate_run_provenance_v80(
        json.loads(live_out.read_text(encoding="utf-8"))["run_provenance"]
    )

    # CLI dispatch branches, disjoint_ok=False guard & R3-08 post-tokenization quota rejection!
    orig_split = cli_mod.build_locked_disjoint_splits_with_world_facts_v80
    monkeypatch.setattr(
        cli_mod, "build_locked_disjoint_splits_with_world_facts_v80", lambda *a, **k: {"disjoint_ok": False}
    )
    with pytest.raises(RuntimeError, match="disjointness"):
        run_live_hf_neural_upscaling_v80(corpus_manifest=manifest_p, device="cuda", model_loader=_mock_loader)
    # R3-08 & R4-08 Mutant #4 killer: REAL initially-valid 2,529+ item panel (NO mocked split bundle!) where
    # tokenizer drops ONLY the 256 nonce_extract eval prompts -> post-tokenization quotas MUST reject!
    panel_specs = (
        ("gsm", "rg", "reasoning", "gsm8k", "G", "1", 1),
        ("m5", "rg", "reasoning", "math500", "M", "2", 1),
        ("he", "cg", "code", "humaneval", "H", "3", 1),
        ("mb", "cg", "code", "mbpp", "B", "4", 1),
        ("sq", "sg", "scaffold", "squad", "S", "5", 1),
        ("if", "sg", "scaffold", "ifeval", "I", "6", 3),
    )
    full_items = [
        {
            "item_id": f"{pfx}_{g}_{j}",
            "group_id": f"{gpfx}_{g}",
            "stratum": st,
            "dataset": ds,
            "prompt": f"{pp}{g}_{j}",
            "reference_answer": ans,
        }
        for g in range(260)
        for pfx, gpfx, st, ds, pp, ans, rep_k in panel_specs
        for j in range(rep_k)
    ]
    full_manifest = tmp_path / "full_panel_manifest.json"
    full_manifest.write_text(
        json.dumps(
            {
                "items": full_items,
                "world_facts": [{"entity": f"FactE{i}", "attribute": "color", "value": f"V{i}"} for i in range(260)],
            }
        ),
        encoding="utf-8",
    )

    class _DropNonceTok:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if "Context:" in text and "FactE" not in text:
                return [1] * 24  # exceeds max_seq_len=16 -> drops ONLY nonce_extract items!
            return [2, 3] if text.strip() else []

    monkeypatch.setattr(cli_mod, "build_locked_disjoint_splits_with_world_facts_v80", orig_split)
    with pytest.raises(ValueError, match="Post-tokenization locked panel quotas unsatisfied"):
        run_live_hf_neural_upscaling_v80(
            corpus_manifest=full_manifest,
            device="cuda",
            max_seq_len=16,
            n_cal_groups_per_stratum=2,
            n_val_groups_per_stratum=2,
            n_eval_groups_per_stratum=256,
            enforce_locked_quotas=True,
            model_loader=lambda *a, **k: (cpu_model, _DropNonceTok()),
        )

    assert main_neural_upscaling_v80([]) == 2
    monkeypatch.setattr(
        cli_mod,
        "run_neural_upscaling_self_test_v80",
        lambda **_k: {"passed": True, "checks": {"ok": True}},
    )
    assert main_neural_upscaling_v80(["--self-test"]) == 0
    assert main_neural_upscaling_v80(["--live-hf", "--device", "cpu"]) == 1
    assert main_neural_upscaling_v80(["--live-hf", "--device", "cpu", "--corpus-manifest", str(manifest_p)]) == 1
    assert main_neural_upscaling_v80(["--smoke", "--stage", "layer27"]) == 0
    monkeypatch.setattr(
        cli_mod,
        "run_live_hf_neural_upscaling_v80",
        lambda **_k: {"ok": True, "stage": "layer27", "gates": {"verdict": "INCOMPLETE_KL_ONLY_NO_CAPABILITY_PANEL"}},
    )
    assert main_neural_upscaling_v80(["--live-hf", "--device", "cuda", "--corpus-manifest", str(manifest_p)]) == 0

    # Strict -B -O -Werror subprocess CLI facade checks
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    proc_fail = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(CLI_FACADE), "--live-hf", "--device", "cpu"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_fail.returncode == 1 and "ERROR:" in proc_fail.stderr
    smoke_json = tmp_path / "cli_smoke.json"
    proc_ok = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            "-Werror",
            str(CLI_FACADE),
            "--smoke",
            "--stage",
            "layer27",
            "--output-json",
            str(smoke_json),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    stdout_obj = json.loads(proc_ok.stdout.strip())
    assert stdout_obj["ok"] is True and stdout_obj["three_way_matched"] is True and smoke_json.exists()


def test_genuine_hf_qwen2_contract_when_transformers_installed() -> None:
    """Verify genuine transformers.Qwen2ForCausalLM full-t2 (11 forwards) + 0.0 doc isolation."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    batches = build_synthetic_upscaling_batches_v80(
        vocab_size=64, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=99
    )
    fwd_cnt = [0]
    orig_fwd = model.model.forward

    def _counted(*a: Any, **k: Any) -> Any:
        fwd_cnt[0] += 1
        return orig_fwd(*a, **k)

    model.model.forward = _counted  # type: ignore[method-assign]
    rep = run_neural_upscaling_experiment_v80(
        model,
        batches,
        stage="full-t2",
        align=4,
        vocab_tile=32,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=4,
        n_boot=40,
        use_cuda_graph=False,
    )
    assert rep["ok"] is True and fwd_cnt[0] == 11
    assert rep["synthetic_verification_only"] is True and rep["synthetic_model_detected"] is False
    assert rep["ledgers"]["three_way_match_c5_vs_direct"]["matched"] is True
    # Also verify exact 0.0 cross-document isolation on genuine HF Qwen2Model!
    ids_2doc = torch.tensor([[1, 2, 3, 10, 11, 12], [20, 21, 22, 10, 11, 12]], dtype=torch.long)
    ds_2doc = torch.tensor([[True, False, False, True, False, False], [True, False, False, True, False, False]])
    with torch.no_grad():
        h_iso = _extract_backbone_hidden_v80(model.model, ids_2doc, doc_starts=ds_2doc)
        assert float((h_iso[0, 3:] - h_iso[1, 3:]).abs().max().item()) == 0.0

    # F21: Mixed full + sliding attention HF Qwen2 suffix replay MUST be bit-exact (diff == 0.0)!
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
    from chord_v80.neural_upscaling.streaming_helpers import _advance_layers_v80, collect_scored_hidden_states_v80

    cfg_mix = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_sliding_window=True,
        sliding_window=2,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        tie_word_embeddings=False,
    )
    m_mix = transformers.Qwen2ForCausalLM(cfg_mix).eval()
    uw_mix = unwrap_text_backbone_v80(m_mix)
    cap_mix = collect_scored_hidden_states_v80(uw_mix, batches["validation"], capture_entry_layer=0)
    le = cap_mix["layer_entry"]
    h_rep = _advance_layers_v80(uw_mix, le["hidden"], 0, 3, le["layer_extra_args"], le["layer_kwargs"])
    rep_rows = uw_mix.final_norm(h_rep).reshape(-1, 16)[batches["validation"]["answer_mask"].reshape(-1).bool()]
    assert float((rep_rows - cap_mix["norm_h_rows"]).abs().max().item()) == 0.0
    # R3-05: Packed 2-doc forward on mixed sliding-window HF Qwen2 preserves sliding-window semantics!
    doc1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    doc2 = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    packed_sw = torch.cat((doc1, doc2), dim=1)
    ds_sw = torch.tensor([[True, False, False, False, True, False, False, False]], dtype=torch.bool)
    with torch.no_grad():
        h_doc1_standalone = _extract_backbone_hidden_v80(m_mix.model, doc1)
        h_doc1_packed = _extract_backbone_hidden_v80(m_mix.model, packed_sw, doc_starts=ds_sw)[:, :4]
        assert float((h_doc1_packed - h_doc1_standalone).abs().max().item()) <= 1e-5

    # F02: Tied-embedding HF Qwen2 exact matrix FLOPs + heterogeneous per-layer width preservation!
    cfg_tied = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=True,
    )
    m_tied = transformers.Qwen2ForCausalLM(cfg_tied).eval()
    rep_tied = run_neural_upscaling_experiment_v80(
        m_tied,
        batches,
        stage="layer27",
        align=2,
        vocab_tile=16,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=4,
        n_boot=20,
        use_cuda_graph=False,
    )
    w_t = rep_tied["plans"]["m80"]["layer_widths"]
    exp_mat_p = 64 * 16 + 3 * (4 * 16 * 16) + sum(3 * 16 * w for w in w_t)
    assert rep_tied["ledgers"]["m80"]["matrix_flops"] == 2 * exp_mat_p + 4 * 3 * 16 * 4096

    m_het = transformers.Qwen2ForCausalLM(cfg).eval()
    m_het.model.layers[1].mlp.gate_proj = nn.Linear(16, 20, bias=False)
    m_het.model.layers[1].mlp.up_proj = nn.Linear(16, 20, bias=False)
    m_het.model.layers[1].mlp.down_proj = nn.Linear(20, 16, bias=False)
    rep_het = run_neural_upscaling_experiment_v80(
        m_het,
        batches,
        stage="layer27",
        align=2,
        vocab_tile=16,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=4,
        n_boot=20,
        synthetic_verification_only=False,
        use_cuda_graph=False,
    )
    assert rep_het["synthetic_verification_only"] is False and rep_het["synthetic_model_detected"] is False
    assert rep_het["plans"]["m80"]["layer_widths"][1] == 20
    assert rep_het["plans"]["t_eps"]["layer_widths"][1] == 20


def test_r4_01_to_11_and_all_seven_mutation_killers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial regressions for ALL R4-01..R4-11 findings AND all 7 surviving R4 mutations (R4-08)."""
    eye2 = torch.eye(2, dtype=torch.float64)
    # R4-01: Small-offset exact & tiled witnesses (-3.0 & -8.0) + exact constant shift (kl_base==0, invalid)!
    for zt_l, zb_l, zc_l, exp_r in (
        ([[0.5 + 1e-16, 2.5]], [[0.0, 2.0]], [[0.25 - 1e-16, 2.25]], -3.0),
        ([[0.5 - 1e-16, 0.5]], [[0.0, 0.0]], [[0.75 + 2e-16, 0.75]], -8.0),
    ):
        zt, zb, zc = (torch.tensor(v, dtype=torch.float64) for v in (zt_l, zb_l, zc_l))
        for res in (
            exact_kl_gain_and_certs_v80(zt, zb, zc),
            tiled_kl_and_certs_from_hidden_v80(zt, zb, zc, eye2, vocab_tile=1),
        ):
            assert bool(res["rho_cert_valid"].item()) and abs(float(res["r_kl"].item()) - exp_r) <= 1e-10
            assert float(res["rho_cert"].item()) <= exp_r
            # R4-09: bare B- <= D(q||c) <= B+ strictly!
            assert (
                float(res["b_minus_mean"].item()) <= float(res["d_q_c_mean"].item()) <= float(res["b_plus_mean"].item())
            )
    res_zero_shift = exact_kl_gain_and_certs_v80(
        torch.tensor([[0.5, 2.5]], dtype=torch.float64),
        torch.tensor([[0.0, 2.0]], dtype=torch.float64),
        torch.tensor([[0.25, 2.25]], dtype=torch.float64),
    )
    assert float(res_zero_shift["kl_base"].item()) == 0.0 and not bool(res_zero_shift["rho_cert_valid"].item())

    # R4-01 + R4-08 Mutant #3 (zero tiled Higham mul margin) & Mutant #7 (remove extra coord/matmul err)!
    w3 = torch.tensor([[3.0, 0.0], [0.0, 3.0]], dtype=torch.float64)
    ti_s3 = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[(0.5 + 1e-16) / 3.0, 2.5 / 3.0]], dtype=torch.float64),
        torch.tensor([[0.0, 2.0 / 3.0]], dtype=torch.float64),
        torch.tensor([[(0.25 - 1e-16) / 3.0, 2.25 / 3.0]], dtype=torch.float64),
        w3,
        vocab_tile=1,
    )
    assert not bool(ti_s3["rho_cert_valid"].item())
    w_cancel = torch.tensor([[1e16, -1e16], [0.0, 1.0]], dtype=torch.float64)
    ti_can = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[1.0 + 1e-16, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0 - 1e-16, 1.0]], dtype=torch.float64),
        w_cancel,
        vocab_tile=1,
    )
    assert not bool(ti_can["rho_cert_valid"].item()) and float(ti_can["cert_gain_lower"].item()) < -10.0

    # R4-08 Mutant #6 killer: positive-gain recovery MUST strictly satisfy rho_cert < cert_gain_lower / kl_base!
    res_pos = exact_kl_gain_and_certs_v80(
        torch.tensor([[0.0, 2.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
    )
    assert bool(res_pos["rho_cert_valid"].item()) and float(res_pos["rho_cert"].item()) > 0.0
    assert float(res_pos["rho_cert"].item()) < float(res_pos["cert_gain_lower"].item()) / float(
        res_pos["kl_base"].item()
    )

    # R4-02: All 4 convex-dual witnesses (extreme gap 40 & 100, small offset R=2^-53, subnormal 1e-320, overflow 1e308)!
    d10 = torch.tensor([[[1.0], [0.0]]], dtype=torch.float64)
    for base_gap in (40.0, 100.0):
        du_g = compute_convex_dual_upper_bound_v80(
            torch.tensor([[base_gap + 1.0, 0.0]], dtype=torch.float64),
            torch.tensor([[base_gap, 0.0]], dtype=torch.float64),
            d10,
            radius=1.0,
        )
        assert bool(du_g["weights_valid"].item()) and float(du_g["upper_bound_gain"].item()) > 0.0
    du_off = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.5 + 1e-16, 0.5]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        d10,
        radius=2.0**-53,
    )
    assert bool(du_off["weights_valid"].item()) and float(du_off["upper_bound_gain"].item()) > 0.0
    du_sub = compute_convex_dual_upper_bound_v80(
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[[1e-320], [-1e-320]]], dtype=torch.float64),
        radius=1.0,
    )
    assert bool(du_sub["weights_valid"].item()) and float(du_sub["upper_bound_gain"].item()) > 0.0
    du_ovf = compute_convex_dual_upper_bound_v80(
        torch.tensor([[20.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 20.0]], dtype=torch.float64),
        torch.tensor([[[1e308], [-1e308]]], dtype=torch.float64),
        radius=1e-308,
    )
    assert not bool(du_ovf["weights_valid"].item()) and math.isnan(float(du_ovf["dual_grad_norm"].item()))

    # R4-11: Signed A7 exact component KLs on shifted witness (not just zero residual!)
    a7_sh = compute_signed_a7_interaction_v80(
        torch.tensor([[4.0, 6.0 - 2.0**-50]], dtype=torch.float64),
        torch.tensor([[0.0, 2.0]], dtype=torch.float64),
        torch.tensor([[-1.0 - 2.0**-52, 1.0]], dtype=torch.float64),
    )
    assert bool(a7_sh["weights_valid"].item())
    assert abs(float(a7_sh["kl_attn_a7"].item()) - 4.14126674e-32) <= 1e-34
    assert abs(float(a7_sh["kl_joint"].item()) - 6.47072928e-32) <= 1e-34
    assert abs(float(a7_sh["kl_a7_to_joint"].item()) - 2.58829171e-33) <= 1e-35

    # R4-05 & R4-10: C2 fitted-energy cancellation immunity & push-through nonfinite diagnostic rejection!
    c2_r4 = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1e10], [2.0], [0.0]], dtype=torch.float64),
        lambda_scale=1e-8,
        use_cuda_graph=False,
    )
    assert bool(c2_r4["ok"].item()) and abs(float(c2_r4["raw_innovation"].item()) - 4.0) <= 1e-4
    pt_r4 = fit_push_through_down_ridge_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1e180], [0.0]], dtype=torch.float64),
        use_cuda_graph=False,
    )
    assert not bool(pt_r4["ok"].item())

    # R4-04: KL & Terminal-Fisher row-chunking parity + validation + admission sizing + Mutants #1, #2, #5!
    gen = torch.Generator().manual_seed(91)
    ht6, hb6, hc6 = (torch.randn((6, 4), generator=gen, dtype=torch.float64) for _ in range(3))
    w6 = torch.randn((10, 4), generator=gen, dtype=torch.float64)
    kl_c2 = tiled_kl_and_certs_from_hidden_v80(ht6, hb6, hc6, w6, vocab_tile=3, row_chunk=2)
    kl_c6 = tiled_kl_and_certs_from_hidden_v80(ht6, hb6, hc6, w6, vocab_tile=3, row_chunk=64)
    assert abs(float(kl_c2["kl_base"].item()) - float(kl_c6["kl_base"].item())) <= 1e-14
    with pytest.raises(ValueError, match="row_chunk"):
        tiled_kl_and_certs_from_hidden_v80(ht6, hb6, hc6, w6, vocab_tile=3, row_chunk=0)
    amp6, dirs6 = torch.randn((6, 2), generator=gen), torch.randn((4, 2), generator=gen)
    tf_c2 = fit_terminal_fisher_32atoms_v80(
        hb6, ht6, amp6, dirs6, torch.ones(4), w6, vocab_tile=3, row_chunk=2, use_cuda_graph=False
    )
    tf_c6 = fit_terminal_fisher_32atoms_v80(
        hb6, ht6, amp6, dirs6, torch.ones(4), w6, vocab_tile=3, row_chunk=64, use_cuda_graph=False
    )
    assert bool(tf_c2["ok"].item()) and bool(tf_c6["ok"].item())
    assert float((tf_c2["fisher_gram"] - tf_c6["fisher_gram"]).abs().max().item()) <= 1e-13
    with pytest.raises(ValueError, match="row_chunk"):
        fit_terminal_fisher_32atoms_v80(hb6, ht6, amp6, dirs6, torch.ones(4), w6, vocab_tile=3, row_chunk=0)
    # Admission: default vocab_tile=1024 with n_eval_rows=10220 admitted via row_chunk; Astra vocab_tile=3456 rejected!
    adm_r4_ok = check_l4_memory_admission_v80(n_cal_rows=512, n_eval_rows=10220, vocab_tile=1024, kl_row_chunk=256)
    adm_r4_big = check_l4_memory_admission_v80(n_cal_rows=512, n_eval_rows=10220, vocab_tile=3456, kl_row_chunk=256)
    assert adm_r4_ok.admitted and not adm_r4_big.admitted
    # R4-08 Mutant #5 killer: exact C2 solve workspace charge (3*W*d + 4*W^2)*8 in solver_arena_bytes!
    c2_adm_kw: dict[str, int] = dict(
        resident_weights_bytes=1024, d_model=32, d_ff=64, n_cal_rows=8, n_layers_cached=2, n_atoms=4, vocab_tile=8
    )
    a_no_c2 = check_l4_memory_admission_v80(c2_lag_width=0, **c2_adm_kw)
    a_w_c2 = check_l4_memory_admission_v80(c2_lag_width=32, **c2_adm_kw)
    assert a_w_c2.breakdown_bytes["solver_arena_bytes"] - a_no_c2.breakdown_bytes["solver_arena_bytes"] == 57_344

    # R4-03 + R4-08 Mutant #1 (c2_lag_width=0 from pipeline) & Mutant #2 (retain FP64 C2 fit dict)!
    m_r4 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=41)
    b_r4 = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=41
    )
    for bad_syn in (None, 0, "no"):
        with pytest.raises(ValueError, match="strict bool"):
            run_neural_upscaling_experiment_v80(m_r4, b_r4, synthetic_verification_only=bad_syn, use_cuda_graph=False)  # type: ignore[arg-type]
    exp_kw: dict[str, Any] = dict(
        stage="layer27", align=4, vocab_tile=16, c1_rank=2, n_terminal_atoms=4, n_boot=20, use_cuda_graph=False
    )
    pm_r4 = {
        "composite_task_diff_lcb": 0.05,
        "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
        "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
        "closed_book_vs_direct_lcb": 0.0,
        "calibration_increase_ucb": 0.002,
    }
    rep_syn_auto = run_neural_upscaling_experiment_v80(
        m_r4, b_r4, c2_lag_width=4, synthetic_verification_only=False, capability_panel_metrics=pm_r4, **exp_kw
    )
    assert rep_syn_auto["synthetic_verification_only"] is True and rep_syn_auto["synthetic_model_detected"] is True
    assert (
        rep_syn_auto["gates"]["passed"] is False
        and rep_syn_auto["gates"]["verdict"] == "INCOMPLETE_SYNTHETIC_VERIFICATION_ONLY"
    )

    # Mutant #1 killer: isolate c2_lag_width=0 vs c2_lag_width=16 in pipeline admission!
    pk_kw: dict[str, int] = dict(
        resident_weights_bytes=sum(p.numel() * p.element_size() for p in m_r4.parameters()),
        d_model=16,
        d_ff=32,
        n_cal_rows=int(b_r4["calibration"]["answer_mask"].sum().item()),
        n_eval_rows=int(b_r4["evaluation"]["answer_mask"].sum().item()),
        n_layers_cached=1,
        n_atoms=4,
        vocab_tile=16,
        batch_size=4,
        seq_len=6,
        n_heads=4,
        c1_rank=2,
        elem_bytes=4,
    )
    pk_c2_0 = check_l4_memory_admission_v80(c2_lag_width=0, **pk_kw).estimated_peak_bytes
    pk_c2_16 = check_l4_memory_admission_v80(c2_lag_width=16, **pk_kw).estimated_peak_bytes
    assert pk_c2_16 > pk_c2_0
    with pytest.raises(RuntimeError, match="L4 memory admission rejected"):
        run_neural_upscaling_experiment_v80(
            m_r4, b_r4, c2_lag_width=16, cap_bytes=(pk_c2_0 + pk_c2_16) // 2, enforce_memory_admission=True, **exp_kw
        )

    # Mutant #2 killer: prove original FP64 C2 fit tensors (w_x, w_z, w_x_only) are GC-collected before eval forward!
    import chord_v80.neural_upscaling.streaming_fit as sf_mod

    c2_refs: list[weakref.ref[torch.Tensor]] = []
    seen_dead_at_eval: list[bool] = []
    orig_fit_c2, orig_c2_fwd = sf_mod.fit_temporal_lag_c2_v80, sf_mod.TemporalLagUpscalerV80.forward

    def _spy_fit_c2(*a: Any, **k: Any) -> dict[str, torch.Tensor]:
        out = orig_fit_c2(*a, **k)
        c2_refs.extend(weakref.ref(out[k_]) for k_ in ("w_x", "w_z", "w_x_only"))
        return out

    def _spy_c2_fwd(self: Any, *a: Any, **k: Any) -> torch.Tensor:
        gc.collect()
        seen_dead_at_eval.append(all(r() is None for r in c2_refs))
        return orig_c2_fwd(self, *a, **k)

    monkeypatch.setattr(sf_mod, "fit_temporal_lag_c2_v80", _spy_fit_c2)
    monkeypatch.setattr(sf_mod.TemporalLagUpscalerV80, "forward", _spy_c2_fwd)
    rep_c2_gc = run_neural_upscaling_experiment_v80(m_r4, b_r4, c2_lag_width=4, **exp_kw)
    assert rep_c2_gc["ok"] is True and len(c2_refs) >= 3 and seen_dead_at_eval and all(seen_dead_at_eval)
