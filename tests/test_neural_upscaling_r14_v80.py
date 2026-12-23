# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 14 regression & mutation-killer suite closing ALL 12 Astra R13 findings (R13-01..R13-12)."""

from __future__ import annotations

import math
import subprocess
import sys
import time
import unicodedata
import weakref
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.neural_upscaling import (
    UpscalingItemV80,
    build_locked_disjoint_splits_v80,
    build_locked_disjoint_splits_with_world_facts_v80,
    build_mini_qwen2_swiglu_v80,
    build_synthetic_upscaling_batches_v80,
    check_l4_memory_admission_v80,
    compute_convex_dual_upper_bound_v80,
    compute_signed_a7_interaction_v80,
    exact_kl_gain_and_certs_v80,
    fit_push_through_down_ridge_v80,
    fit_shared_dictionary_c1_v80,
    fit_temporal_lag_c2_v80,
    fit_terminal_fisher_32atoms_v80,
    run_neural_upscaling_experiment_v80,
    tiled_kl_and_certs_from_hidden_v80,
)
from chord_v80.neural_upscaling.certificates import _safe_l2_norm_f64
from chord_v80.neural_upscaling.corpus import (
    _extract_atomic_world_facts_v80,
    _kmp_match_starts_v80,
    _scan_fact_templates_v80,
    build_randomized_world_controls_v80,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _t(x: Any) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float64)


def test_r13_01_convex_dual_overflow_safe_reduction_and_norm_fail_closed() -> None:
    """Close R13-01 (P0): Overflow-safe permutation-invariant support reduction & nonfinite _safe_l2_norm_f64."""
    # Direct _safe_l2_norm_f64 NaN / Inf fail-closed killer (NEVER return 0.0 on NaN!)
    assert math.isnan(float(_safe_l2_norm_f64(_t([float("nan"), 8e302])).item()))
    assert math.isnan(float(_safe_l2_norm_f64(_t([float("inf"), 1.0])).item()))
    assert float(_safe_l2_norm_f64(_t([0.0, 0.0])).item()) == 0.0

    # Astra R13-01 exact 8-row counterexample across all critical row orderings (exact primal gain ~1e302)
    h_big = 1e302
    te, ba = [[0.0, -100.0]] * 8, [[-h_big, 0.0]] * 8
    des_alt = [[[0.0, 0.0], [((-1) ** i) * 1.45e308, -h_big]] for i in range(8)]
    des_pos_first = [des_alt[0], des_alt[2], des_alt[4], des_alt[6], des_alt[1], des_alt[3], des_alt[5], des_alt[7]]
    des_neg_first = list(reversed(des_pos_first))
    ubs: list[float] = []
    for des_p in (des_alt, des_pos_first, des_neg_first, list(reversed(des_alt))):
        res = compute_convex_dual_upper_bound_v80(_t(te), _t(ba), _t(des_p), 8.0)
        assert bool(res["weights_valid"].item())
        ub = float(res["upper_bound_gain"].item())
        assert ub >= 7.99e302 and float(res["dual_grad_norm"].item()) >= 0.99e302
        ubs.append(ub)
    assert max(ubs) - min(ubs) <= 1e-12 * max(ubs)

    # Genuine final-sum overflow (8 * +1.45e308 = 1.16e309 > float64 max) MUST fail closed with NaN!
    des_ov = [[[0.0, 0.0], [1.45e308, -h_big]] for _ in range(8)]
    res_ov = compute_convex_dual_upper_bound_v80(_t(te), _t(ba), _t(des_ov), 8.0)
    assert (not bool(res_ov["weights_valid"].item())) and math.isnan(float(res_ov["upper_bound_gain"].item()))

    # Reduction-error abs_scale killer: 64 cancelling +-1e200 rows make red_err_vec dominate em_err_vec!
    des_can = [[[0.0], [((-1) ** i) * 1e200]] for i in range(64)]
    res_can = compute_convex_dual_upper_bound_v80(_t([[0.0, -1.0]] * 64), _t([[-1.0, 0.0]] * 64), _t(des_can), 64.0)
    assert bool(res_can["weights_valid"].item()) and float(res_can["dual_grad_norm"].item()) == 0.0
    assert float(res_can["support_slack"].item()) > 5.0e188


def test_r13_02_signed_a7_false_zero_and_perturbation_all_apis() -> None:
    """Close R13-02 (P1): False zero & 1+1e-15 perturbation fail closed across standalone, dense & tiled."""
    eye3 = torch.eye(3, dtype=torch.float64)
    za = _t([[0.0, 1.0, 0.0]])
    zc_z = _t([[0.0, 1.0, -1e18]])
    zc_n = _t([[0.0, 2.0, -1e18]])

    # Astra R13-02 exact 1e-16 false-zero witness + sub-ULP 2^-55 witness -> fail closed on ALL 3 APIs!
    for eps_t in (1e-16, 2.0**-55):
        zt_eps = _t([[1.0, eps_t, 0.0]])
        assert not bool(compute_signed_a7_interaction_v80(zt_eps, za, zc_z)["weights_valid"].item())
        ex_eps = exact_kl_gain_and_certs_v80(zt_eps, za, zc_z)
        assert (not bool(ex_eps["bounds_valid"].item())) and math.isnan(float(ex_eps["signed_a7_cross"].item()))
        for vt in (1, 2):
            ti_eps = tiled_kl_and_certs_from_hidden_v80(zt_eps, za, zc_z, eye3, vocab_tile=vt)
            assert (not bool(ti_eps["bounds_valid"].item())) and math.isnan(float(ti_eps["signed_a7_cross"].item()))

    # Astra R13-02 1+1e-15 attention perturbation -> fail closed on ALL 3 APIs (never emit 141.55 with valid=True!)
    zt_ref = _t([[1.0, 0.0, 0.0]])
    za_pert = _t([[0.0, 1.0 + 1e-15, 0.0]])
    assert not bool(compute_signed_a7_interaction_v80(zt_ref, za_pert, zc_n)["weights_valid"].item())
    ex_p = exact_kl_gain_and_certs_v80(zt_ref, za_pert, zc_n)
    assert (not bool(ex_p["bounds_valid"].item())) and math.isnan(float(ex_p["signed_a7_cross"].item()))
    for vt in (1, 2):
        ti_p = tiled_kl_and_certs_from_hidden_v80(zt_ref, za_pert, zc_n, eye3, vocab_tile=vt)
        assert (not bool(ti_p["bounds_valid"].item())) and math.isnan(float(ti_p["signed_a7_cross"].item()))

    # Exact symmetric same_lse controls (both nonzero 0.364175 and exact 0.0) MUST stay accepted across ALL 3 APIs!
    for zc_ok, exp_c in ((zc_n, 0.3641753271487436648), (zc_z, 0.0)):
        a7_ok = compute_signed_a7_interaction_v80(zt_ref, za, zc_ok)
        assert bool(a7_ok["weights_valid"].item()) and abs(float(a7_ok["signed_cross_term"].item()) - exp_c) <= 1e-15
        ex_ok = exact_kl_gain_and_certs_v80(zt_ref, za, zc_ok)
        assert bool(ex_ok["bounds_valid"].item()) and abs(float(ex_ok["signed_a7_cross"].item()) - exp_c) <= 1e-15
        for vt in (1, 2):
            ti_ok = tiled_kl_and_certs_from_hidden_v80(zt_ref, za, zc_ok, eye3, vocab_tile=vt)
            assert bool(ti_ok["bounds_valid"].item()) and abs(float(ti_ok["signed_a7_cross"].item()) - exp_c) <= 1e-15

    # Pipeline a7_diag exposes bounds_valid and stays True on clean smoke run
    mdl = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=8, d_ff=16, n_layers=2, n_heads=2, seed=14)
    bat = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=4, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=14
    )
    rep = run_neural_upscaling_experiment_v80(
        mdl,
        bat,
        stage="layer27",
        align=4,
        context_len=32,
        vocab_tile=16,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=2,
        n_boot=16,
        use_cuda_graph=False,
    )
    assert rep["ok"] is True and rep["signed_a7_diagnostic"]["bounds_valid"] is True


def test_r13_03_04_c2_per_entry_resolution_and_veltkamp_underflow() -> None:
    """Close R13-03 & R13-04 (P1): Per-entry C2 X/Z cancellation & Veltkamp prescaling erasure."""
    # Astra R13-03 exact 2-feature X masked cancellation witness (lambda_scale=3e-12)
    c2_x = fit_temporal_lag_c2_v80(
        _t([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1e6], [0.0, 0.0]]),
        _t([[0.0], [0.0], [0.0], [0.0], [1.0]]),
        _t([[1e16], [1.0], [-1e16], [0.01], [2.0]]),
        lambda_scale=3e-12,
        use_cuda_graph=False,
    )
    assert not bool(c2_x["ok"].item())

    # Symmetric Z-side 2-feature masked cancellation witness (kills global Frobenius b_resolved uniquely!)
    c2_z = fit_temporal_lag_c2_v80(
        _t([[0.0], [0.0], [0.0], [0.0], [1.0]]),
        _t([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        _t([[1e16], [1.0], [-1e16], [1e12], [2.0]]),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c2_z["ok"].item())

    # Large-n (>1024) exact cancellation witness (kills removing n_rows > 1024 guard in _exact_zero_xty_ok_f64!)
    n_big = 1025
    x_big = torch.zeros((n_big, 1), dtype=torch.float64)
    z_big = torch.zeros((n_big, 1), dtype=torch.float64)
    y_big = torch.zeros((n_big, 1), dtype=torch.float64)
    x_big[:1024, 0] = torch.where(torch.arange(1024) % 2 == 0, 1.0, -1.0)
    y_big[:1024, 0] = 1.0
    z_big[1024, 0], y_big[1024, 0] = 1.0, 2.0
    assert not bool(fit_temporal_lag_c2_v80(x_big, z_big, y_big, lambda_scale=0.5, use_cuda_graph=False)["ok"].item())

    # Astra R13-04 exact Veltkamp prescaling erasure witness (2^-830 underflows during 2^250 column prescaling!)
    c2_v = fit_temporal_lag_c2_v80(
        _t([[2.0**250], [2.0**-830], [-(2.0**250)], [0.0]]),
        _t([[0.0], [0.0], [0.0], [1.0]]),
        _t([[2.0**990], [2.0**990], [2.0**990], [2.0**480]]),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c2_v["ok"].item())


def test_r13_05_06_c1_column_rank_cert_and_weighted_ridge_prescaling() -> None:
    """Close R13-05 & R13-06 (P1): C1 column-wise perp certification & split-exponent weighted ridge."""
    eye2, eye3 = torch.eye(2, dtype=torch.float64), torch.eye(3, dtype=torch.float64)

    # Astra R13-05 exact rank-2 & rank-3 halved-eigenvalue / dropped-coordinate witnesses -> MUST fail closed!
    c1_r2 = fit_shared_dictionary_c1_v80(
        [eye2], [_t([[1e20, 1.0, -1.0], [1e20, -1.0, 1.0]])], rank=2, lambda_scale=0.5, use_cuda_graph=False
    )
    assert (not bool(c1_r2["ok"].item())) and (not bool(c1_r2["spectral_certified"].item()))
    c1_r3 = fit_shared_dictionary_c1_v80(
        [eye3],
        [_t([[1e20, 1e10, 1.0, -1.0], [1e20, -1e10, -1.0, 1.0], [0.0, 0.0, 1.0, -1.0]])],
        rank=3,
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert (not bool(c1_r3["ok"].item())) and (not bool(c1_r3["spectral_certified"].item()))

    # Well-conditioned counterpart (1e5 vs 1) rotates cleanly and recovers exact 2nd eigenvalue 32/9 = 3.5555556!
    c1_ok = fit_shared_dictionary_c1_v80(
        [eye2], [_t([[1e5, 1.0, -1.0], [1e5, -1.0, 1.0]])], rank=2, lambda_scale=0.5, use_cuda_graph=False
    )
    assert bool(c1_ok["ok"].item()) and bool(c1_ok["spectral_certified"].item())
    assert abs(float(c1_ok["top_evals"][1].item()) - (32.0 / 9.0)) <= 1e-4

    # Astra R13-06 exact weighted ridge pre-prescaling underflow witness -> exact 1e-24 coeff & 2e-200 gain!
    rg6 = fit_push_through_down_ridge_v80(
        _t([[1e-200]]), _t([[1e284]]), row_weights=_t([1e-260]), lambda_scale=1e-140, use_cuda_graph=False
    )
    assert bool(rg6["ok"].item())
    assert abs(float(rg6["delta_down"][0, 0].item()) - 1e-24) <= 1e-34
    assert abs(float(rg6["quadratic_gain"].item()) - 2e-200) <= 1e-210

    # Symmetric Y-side pre-prescaling underflow (X=1e-100, Y=1e-200, w=1e-260) fails closed without silent collapse!
    rg6_y = fit_push_through_down_ridge_v80(
        _t([[1e-100]]), _t([[1e-200]]), row_weights=_t([1e-260]), lambda_scale=1e-10, use_cuda_graph=False
    )
    assert not bool(rg6_y["ok"].item())


def test_r13_07_12_corpus_delims_overlapping_facts_and_linear_scanner() -> None:
    """Close R13-07 (P1) & R13-12 (P2): Control-char/colon delims, overlapping facts & strict O(N) fact scanner."""
    nw = [
        UpscalingItemV80(f"nw14_{s}_{k}", f"g14_{s}_{k}", s, "d", f"U14 {s} {k}?", f"a_{k}")
        for s in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"BaseEnt{i}", "color", f"BaseVal{i}") for i in range(6)]
    sp0 = build_locked_disjoint_splits_with_world_facts_v80(
        nw, facts, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2, seed="r14_c"
    )
    assert sp0["disjoint_ok"] is True
    # Build split-isolated world items matching build_locked_disjoint_splits_v80's group ranking
    from chord_v80.neural_upscaling import build_randomized_world_controls_v80

    wp = [it for g in build_randomized_world_controls_v80(facts, seed="r14_w") for it in g.items]
    sp_p = build_locked_disjoint_splits_v80(
        nw + wp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gf = {
        g.group_id: (g.entity, g.attribute, g.true_value)
        for g in build_randomized_world_controls_v80(facts, seed="r14_w")
    }
    cw = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(
            [gf[gid] for gid in sorted({x.group_id for x in sp_p["splits"][sn] if x.stratum == "world"})],
            seed=f"r14_w_{sn}",
        )
        for it in g.items
    ]
    sp = build_locked_disjoint_splits_v80(
        nw + cw, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert sp["disjoint_ok"] is True
    base_items = nw + cw
    ev_rels = [x for x in sp["splits"]["evaluation"] if x.stratum == "world" and x.condition == "relevant_fact"]
    cal_u = [x for x in sp["splits"]["calibration"] if x.stratum == "world" and x.condition == "unrelated_fact"][0]

    def _with_edits(edits: dict[str, tuple[str, str]]) -> bool:
        patched = [
            UpscalingItemV80(
                x.item_id, x.group_id, x.stratum, x.dataset, edits[x.item_id][0], edits[x.item_id][1], x.condition
            )
            if x.item_id in edits
            else x
            for x in base_items
        ]
        return bool(
            build_locked_disjoint_splits_v80(
                patched, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
            )["disjoint_ok"]
        )

    # Overlapping shorter + longer facts in evaluation: BOTH shorter-leak and longer-leak caught, non-leak clean!
    ov_base = {
        ev_rels[0].item_id: ("Context: The capital of Alpha is New. Question: What?", "New"),
        ev_rels[1].item_id: ("Context: The capital of Alpha is New York. Question: What?", "New York"),
    }
    assert not _with_edits(
        {
            **ov_base,
            cal_u.item_id: (
                "Context: Intro. The capital of Alpha is New York. End. Question: What?",
                cal_u.reference_answer,
            ),
        }
    )
    assert not _with_edits(
        {
            **ov_base,
            cal_u.item_id: (
                "Context: Intro. The capital of Alpha is New. York City. Question: What?",
                cal_u.reference_answer,
            ),
        }
    )
    assert _with_edits(
        {
            **ov_base,
            cal_u.item_id: ("Context: The capital of Alpha is New York City. Question: What?", cal_u.reference_answer),
        }
    )
    # Two distinct facts sharing the exact same last token ("Paris"): BOTH must be checked (kills [:1] bucket cut!)
    same_end = {
        ev_rels[0].item_id: ("Context: The capital of Alpha is Paris. Question: What?", "Paris"),
        ev_rels[1].item_id: ("Context: The river of Beta is Paris. Question: What?", "Paris"),
    }
    assert not _with_edits(
        {
            **same_end,
            cal_u.item_id: (
                "Context: Intro. The capital of Alpha is Paris. End. Question: What?",
                cal_u.reference_answer,
            ),
        }
    )
    assert not _with_edits(
        {
            **same_end,
            cal_u.item_id: ("Context: Intro. The river of Beta is Paris. End. Question: What?", cal_u.reference_answer),
        }
    )

    # Control-char & colon delimiters: NEL (U+0085), \v, \f, :, \t all caught!
    for delim in ("\u0085", "\v", "\f", ":", "\t"):
        assert not _with_edits(
            {
                ev_rels[0].item_id: ("Context: The capital of Alpha is Beta. Question: What?", "Beta"),
                cal_u.item_id: (
                    f"Context: The capital of Alpha is Beta{delim}Next. Question: What?",
                    cal_u.reference_answer,
                ),
            }
        ), f"Missed delimiter {delim!r}"

    # R13-12: Strict O(N) scaling on repeated template fragments (no superlinear regex backtracking!)
    s_small = "the a of b " * 1500
    s_large = "the a of b " * 6000
    t0 = time.perf_counter()
    _ = _extract_atomic_world_facts_v80(s_small, s_small.strip(), "xyz")
    dt_small = max(1e-6, time.perf_counter() - t0)
    t1 = time.perf_counter()
    _ = _extract_atomic_world_facts_v80(s_large, s_large.strip(), "xyz")
    dt_large = time.perf_counter() - t1
    assert dt_large < 1.5 and (dt_large / dt_small) < 10.0
    # Empty reference_answer branch also scans linearly & finds structured fact
    f_emp = _extract_atomic_world_facts_v80("The capital of Alpha is Paris.", "the capital of alpha is paris", "")
    assert "the capital of alpha is paris" in f_emp


def test_r13_08_terminal_fisher_erased_derivatives_symmetric_rejection() -> None:
    """Close R13-08 (P1): Erased derivatives at amp=2^28 fail closed symmetrically across coordinate permutations."""
    hb, ht, gm = _t([[0.0, 0.0, 0.0]]), _t([[0.0, 1.0, 0.0]]), _t([1.0, 1.0, 1.0])
    hd = _t([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    for amp_v in (float(2**28), float(2**14)):
        for dvec in ([[1.0], [2.0**-53], [-1.0]], [[1.0], [-1.0], [2.0**-53]]):
            tf_r = fit_terminal_fisher_32atoms_v80(
                hb, ht, _t([[amp_v]]), _t(dvec), gm, hd, rms_eps=1.0, vocab_tile=1, use_cuda_graph=False
            )
            assert (not bool(tf_r["ok"].item())) and float(tf_r["rho_f"].item()) == 0.0
    # Clean well-conditioned atom remains accepted with high rho_f <= 1.0
    tf_ok = fit_terminal_fisher_32atoms_v80(
        hb, ht, _t([[1.0]]), _t([[1.0], [1.0], [-1.0]]), gm, hd, rms_eps=1.0, vocab_tile=1, use_cuda_graph=False
    )
    assert bool(tf_ok["ok"].item()) and 0.0 < float(tf_ok["rho_f"].item()) <= 1.0


def test_r13_09_10_pipeline_admission_chunked_kl_and_cli_no_abbrev() -> None:
    """Close R13-09 (P1) & R13-10 (P2): Sound admission > live FakeCUDA peak & CLI allow_abbrev=False RC=2."""

    class _StoragePeakMode(TorchDispatchMode):
        def __init__(self) -> None:
            self.live: dict[int, int] = {}
            self.cur = 0
            self.peak = 0
            self.max_single = 0

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                st = obj.untyped_storage()
                sid = id(st)
                if sid not in self.live:
                    nb = int(st.nbytes())
                    self.live[sid] = nb
                    self.cur += nb
                    if self.cur > self.peak:
                        self.peak = self.cur
                    if nb > self.max_single:
                        self.max_single = nb

                    def _drop(_ref: Any, _sid: int = sid, _nb: int = nb) -> None:
                        if _sid in self.live:
                            del self.live[_sid]
                            self.cur -= _nb

                    weakref.finalize(st, _drop, None)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    self._track(item)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    # Astra R13-09 exact 500k-row BF16 witness MUST be rejected against 320 MB cap!
    adm_500k = check_l4_memory_admission_v80(
        resident_weights_bytes=1024,
        d_model=16,
        d_ff=24,
        n_cal_rows=64,
        n_eval_rows=500_000,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        kl_row_chunk=4096,
        tf_row_chunk=4096,
        cap_bytes=320_000_000,
        device_total_bytes=1_000_000_000,
        elem_bytes=2,
    )
    assert not adm_500k.admitted and adm_500k.estimated_peak_bytes > 320_000_000

    # Live FakeCUDA storage-lifetime peak (7 retained BF16 eval states + chunked tiled_kl) strictly < admitted peak!
    m_ev, d_m, v_sz = 32_768, 16, 32
    adm_32k = check_l4_memory_admission_v80(
        resident_weights_bytes=1024,
        d_model=d_m,
        d_ff=24,
        n_cal_rows=64,
        n_eval_rows=m_ev,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        kl_row_chunk=2048,
        tf_row_chunk=2048,
        cap_bytes=1_000_000_000,
        device_total_bytes=1_000_000_000,
        elem_bytes=2,
    )
    with FakeTensorMode(), _StoragePeakMode() as pm:
        dev = torch.device("cuda:0")
        eval_mats = [torch.randn((m_ev, d_m), device=dev, dtype=torch.bfloat16) for _ in range(7)]
        w_r = torch.full((m_ev,), 1.0 / m_ev, device=dev, dtype=torch.float64)
        lm_w = torch.randn((v_sz, d_m), device=dev, dtype=torch.bfloat16)
        _ = tiled_kl_and_certs_from_hidden_v80(
            eval_mats[0],
            eval_mats[1],
            eval_mats[2],
            lm_w,
            norm_h_direct=eval_mats[3],
            weights=w_r,
            vocab_tile=16,
            row_chunk=2048,
        )
    assert pm.peak < adm_32k.estimated_peak_bytes
    # Kills unchunked full [M, d] FP64 cast (which would allocate 4x larger m_ev*d_m*8 = 4 MB single tensor!)
    assert pm.max_single <= m_ev * d_m * 2

    # R13-10: CLI strictly rejects prohibited abbreviated flags (--self-t, --smo, --out) with RC=2!
    cli_path = str(_REPO_ROOT / "benchmarks/v7_0_transport/neural_upscaling_v80.py")
    for bad_flag in ("--self-t", "--smo", "--out"):
        proc = subprocess.run(
            [sys.executable, "-B", "-O", "-Werror", cli_path, bad_flag],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"Expected RC=2 for {bad_flag}, got {proc.returncode}"


def test_r14_01_02_exact_lse_pair_sort_and_hash_free_tiled_a7() -> None:
    """Close R14-01 & R14-02 (P1): Exact (z_s, e) pair multiset equality & hash-free / projection-sound tiled A7."""
    # R14-01: Swapped TwoDiff residual across distinct shifted logits -> equal marginals, unequal pairs -> fail closed!
    e53 = 2.0**-53
    zt1, za1 = _t([[2.0, e53, -1.0, 0.0]]), _t([[0.0, 2.0, -1.0 + e53, 0.0]])
    zc1 = _t([[0.0, 2.0, -1.0 + e53, -1e18]])
    assert not bool(compute_signed_a7_interaction_v80(zt1, za1, zc1)["weights_valid"].item())
    ex1 = exact_kl_gain_and_certs_v80(zt1, za1, zc1)
    assert (not bool(ex1["bounds_valid"].item())) and math.isnan(float(ex1["signed_a7_cross"].item()))
    # Distinct shifted logits with identical zero residuals (kills ignoring z_s in _same_lse_pairs_f64!)
    zt1_z, za1_z, zc1_z = _t([[40.0, 39.0, 0.0, 40.0]]), _t([[39.0, 40.0, -1.0, 40.0]]), _t([[39.0, 40.0, -1.0, -1e18]])
    assert not bool(compute_signed_a7_interaction_v80(zt1_z, za1_z, zc1_z)["weights_valid"].item())
    assert not bool(exact_kl_gain_and_certs_v80(zt1_z, za1_z, zc1_z)["bounds_valid"].item())

    # R14-02 (a): Former SplitMix64 collision witness M=335544320 MUST fail closed on tiled (tiles 1 & 2)!
    m_col = 335544320.0
    zt2 = _t([[40.0, 39.0, 0.0, 40.0]])
    za2 = _t([[m_col - 1.0, m_col, 2.0**-158, m_col]])
    zc2 = _t([[m_col - 1.0, m_col, 2.0**-158, -1e18]])
    eye4 = torch.eye(4, dtype=torch.float64)
    for vt in (1, 2):
        ti2 = tiled_kl_and_certs_from_hidden_v80(zt2, za2, zc2, eye4, vocab_tile=vt)
        assert (not bool(ti2["bounds_valid"].item())) and math.isnan(float(ti2["signed_a7_cross"].item()))

    # R14-02 (b): Rounded-projection erasure with proj_ok=True (mul_mask=[1,1,0,0] so err_zc[2]=0 even at -1e18)!
    w_rp = _t([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    for ht_rp, hb_rp, hc_rp in (
        # Identical rounded logits (osc_bt=0!) where matmul rounding erases 2^-45 inside (1e10+1) + (1-1+2^-45)
        (_t([[1e10, 1.0, 0.0, 1e10]]), _t([[1e10 + 1.0, 2.0**-45, -1.0, 1e10]]), _t([[1e10, 1.0, 0.0, -1e18]])),
        # Permuted rounded logits where matmul rounding erases 2^-35 into 1e10 (kills dropping max_err_bt == 0.0!)
        (_t([[1e10, 1.0, 0.0, 1e10]]), _t([[1e10, 2.0**-35, 1.0, 1e10]]), _t([[1e10, 2.0**-35, 1.0, -1e18]])),
    ):
        ti_rp = tiled_kl_and_certs_from_hidden_v80(ht_rp, hb_rp, hc_rp, w_rp, vocab_tile=1)
        assert (not bool(ti_rp["bounds_valid"].item())) and math.isnan(float(ti_rp["signed_a7_cross"].item()))
    # Identical hidden rows with mul_mask=[1,1,0,0] & proj_ok=True STILL pass exact zero interaction even at -1e18!
    ti_same = tiled_kl_and_certs_from_hidden_v80(
        _t([[1e10, 1.0, 0.0, 1e10]]), _t([[1e10, 1.0, 0.0, 1e10]]), _t([[1e10, 1.0, 0.0, -1e18]]), w_rp, vocab_tile=1
    )
    assert bool(ti_same["bounds_valid"].item()) and float(ti_same["signed_a7_cross"].item()) == 0.0
    # Streaming difference set overflow (|D| = 18 > _EXACT_LSE_K=16) conservatively fails closed (zero hash!)
    v20 = 20
    zt20, zb20, zc20 = (torch.zeros((1, v20), dtype=torch.float64) for _ in range(3))
    for k in range(18):
        zt20[0, k], zb20[0, k] = float(k % 2), float((k + 1) % 2)
    zc20[0, 19] = -1e18
    ti20 = tiled_kl_and_certs_from_hidden_v80(zt20, zb20, zc20, torch.eye(v20, dtype=torch.float64), vocab_tile=4)
    assert (not bool(ti20["bounds_valid"].item())) and math.isnan(float(ti20["signed_a7_cross"].item()))


def test_r14_03_04_05_c2_schur_c1_dd_mgs_and_ridge_exponent_lam() -> None:
    """Close R14-03, R14-04 & R14-05 (P1): Unprojected C2 exact-zero, 106-bit C1 DD-MGS & exponent-safe ridge lam."""
    # R14-03: Astra exact erased-Schur-coefficient witness MUST fail closed (never certify w_x=0, w_z[0]=0!)
    c2_3 = fit_temporal_lag_c2_v80(
        _t([[1.0], [1.0], [4.0], [0.0]]),
        _t([[-1.0, 0.0], [-1.0 + 2.0**-53, 0.0], [4.0, 0.0], [0.0, 1.0]]),
        _t([[2.0**54], [-(2.0**54)], [0.0], [2.0**44]]),
        lambda_scale=30.0 / 37.0,
        use_cuda_graph=False,
    )
    assert not bool(c2_3["ok"].item())

    # R14-04: Astra exact 2^50 rank-2 witness + non-pow2 rotated + Veltkamp-split X witness -> ALL reject!
    a50 = float(2**50)
    eye2 = torch.eye(2, dtype=torch.float64)
    for x_m, y_m in (
        (eye2, _t([[a50 + 1.0, a50 - 1.0], [a50 - 1.0, a50 + 1.0]])),
        (eye2, _t([[3.0 * a50 + 4.0, 4.0 * a50 - 3.0], [3.0 * a50 - 4.0, 4.0 * a50 + 3.0]])),
        (_t([[1.0, 1.0], [1.0, 1.0 + 2.0**-5]]), _t([[a50 + 1.0, a50 - 1.0], [a50 - 1.0, a50 + 1.0]])),
    ):
        c1_bad = fit_shared_dictionary_c1_v80([x_m], [y_m], rank=2, lambda_scale=0.5, use_cuda_graph=False)
        assert (not bool(c1_bad["ok"].item())) and (not bool(c1_bad["spectral_certified"].item()))
    # Genuine rank-1 controls (non-pow2 [[1,2,3],[2,4,6]] AND 1-feature m_tot < rank) STAY certified!
    c1_r1 = fit_shared_dictionary_c1_v80(
        [eye2], [_t([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])], rank=2, lambda_scale=0.5, use_cuda_graph=False
    )
    assert bool(c1_r1["ok"].item()) and bool(c1_r1["spectral_certified"].item())
    c1_1f = fit_shared_dictionary_c1_v80(
        [_t([[1.0], [2.0]])], [_t([[1.0, 2.0], [2.0, 4.0]])], rank=2, lambda_scale=0.5, use_cuda_graph=False
    )
    assert bool(c1_1f["ok"].item()) and bool(c1_1f["spectral_certified"].item())

    # R14-05: Weighted ridge preserves exact 5e129 & 7.5e-65 via (lam_m, e_lam) AND rejects underflowed lam=0.0!
    rg5 = fit_push_through_down_ridge_v80(
        _t([[1e-130]]), _t([[1.0]]), row_weights=_t([1e-64]), lambda_scale=1e-312, use_cuda_graph=False
    )
    assert abs(float(rg5["delta_down"].item()) - 5e129) <= 1e119
    assert abs(float(rg5["quadratic_gain"].item()) - 7.5e-65) <= 1e-75
    assert not bool(rg5["ok"].item())
    # Normal-lam subnormal-k0 counterpart recovers ok=True with exact normal lam >= 1e-307!
    rg5_ok = fit_push_through_down_ridge_v80(
        _t([[1e-130]]), _t([[1.0]]), row_weights=_t([1e-64]), lambda_scale=1e-290, use_cuda_graph=False
    )
    assert bool(rg5_ok["ok"].item()) and float(rg5_ok["lam"].item()) >= 1e-307


def test_r14_06_09_control_separators_and_kmp_linear_scanner() -> None:
    """Close R14-06 (P1) & R14-09 (P2): ASCII/C1 control separators & strict Θ(N) KMP growing-answer scanner."""
    from chord_v80.neural_upscaling import build_randomized_world_controls_v80
    from chord_v80.neural_upscaling.corpus import _kmp_match_starts_v80

    # Direct KMP edge coverage (empty/too-long pattern, LPS fallback on "a b a c" in "a b a b a c")
    assert _kmp_match_starts_v80(["a", "b"], []) == []
    assert _kmp_match_starts_v80(["a"], ["a", "b"]) == []
    assert _kmp_match_starts_v80(["a", "b", "a", "b", "a", "c"], ["a", "b", "a", "c"]) == [2]

    nw = [
        UpscalingItemV80(f"nw15_{s}_{k}", f"g15_{s}_{k}", s, "d", f"U15 {s} {k}?", f"a_{k}")
        for s in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"Ent15_{i}", "color", f"Val15_{i}") for i in range(6)]
    wp = [it for g in build_randomized_world_controls_v80(facts, seed="r15_c") for it in g.items]
    sp_p = build_locked_disjoint_splits_v80(
        nw + wp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gf = {
        g.group_id: (g.entity, g.attribute, g.true_value)
        for g in build_randomized_world_controls_v80(facts, seed="r15_c")
    }
    cw = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(
            [gf[gid] for gid in sorted({x.group_id for x in sp_p["splits"][sn] if x.stratum == "world"})],
            seed=f"r15_c_{sn}",
        )
        for it in g.items
    ]
    sp = build_locked_disjoint_splits_v80(
        nw + cw, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert sp["disjoint_ok"] is True
    ev_rel = [x for x in sp["splits"]["evaluation"] if x.stratum == "world" and x.condition == "relevant_fact"][0]
    cal_u = [x for x in sp["splits"]["calibration"] if x.stratum == "world" and x.condition == "unrelated_fact"][0]
    for sep in ("\x1c", "\x1d", "\x1e", "\x1f", "\x00", "\x7f"):
        patched = [
            UpscalingItemV80(
                x.item_id,
                x.group_id,
                x.stratum,
                x.dataset,
                "Context: The capital of Alpha is Paris. Question: What?",
                "Paris",
                x.condition,
            )
            if x.item_id == ev_rel.item_id
            else UpscalingItemV80(
                x.item_id,
                x.group_id,
                x.stratum,
                x.dataset,
                f"Context: The capital of Alpha is Paris{sep}Next. Question: What?",
                x.reference_answer,
                x.condition,
            )
            if x.item_id == cal_u.item_id
            else x
            for x in (nw + cw)
        ]
        assert not build_locked_disjoint_splits_v80(
            patched, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"], f"Missed separator {sep!r}"

    # R14-09: Growing-answer witness & overlapping all-"x" witness both scale strictly linearly Θ(N)!
    d_t: list[float] = []
    for n_rep in (500, 4000):
        cl = "the a of b " + ("is " * n_rep) + ("x " * n_rep)
        ans = " ".join(["x"] * n_rep)
        t0 = time.perf_counter()
        got = _extract_atomic_world_facts_v80(cl, cl.strip(), ans)
        d_t.append(max(1e-6, time.perf_counter() - t0))
        assert len(got) >= 1
    assert d_t[1] < 1.5 and (d_t[1] / d_t[0]) < 20.0
    # R14-10 Survivor #3 killer: embedded template in empty-answer branch strictly smaller than clause_norm & s_norm!
    f_emp = _extract_atomic_world_facts_v80(
        "Intro words the capital of Alpha is Paris trailing words",
        "intro words the capital of alpha is paris trailing words",
        "",
    )
    assert "the capital of alpha is paris" in f_emp


def test_r14_07_08_10_fisher_projection_pipeline_admission_and_mutation_killers() -> None:
    """Close R14-07 (P1), R14-08 (P1) & ALL 7/7 Astra R14-10 surviving mutations."""
    import chord_v80.neural_upscaling.pipeline as pl_mod

    # R14-07: Erased teacher projection rejects symmetrically across ALL coordinate permutations!
    hb7, gm7, hd7 = _t([[0.0, 0.0, 0.0]]), _t([1.0, 1.0, 1.0]), _t([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    for ht7 in ([[1.0, 2.0**-60, -1.0]], [[1.0, -1.0, 2.0**-60]], [[-1.0, 2.0**-60, 1.0]]):
        tf7 = fit_terminal_fisher_32atoms_v80(
            hb7,
            _t(ht7),
            _t([[1.0]]),
            _t([[1.0], [0.0], [0.0]]),
            gm7,
            hd7,
            rms_eps=1.0,
            vocab_tile=1,
            use_cuda_graph=False,
        )
        assert (not bool(tf7["ok"].item())) and float(tf7["rho_f"].item()) == 0.0
    # Identical teacher == base control remains accepted with exact f0 == 0, rho_f == 0!
    tf_id = fit_terminal_fisher_32atoms_v80(
        hb7, hb7, _t([[1.0]]), _t([[1.0], [0.0], [0.0]]), gm7, hd7, rms_eps=1.0, vocab_tile=1, use_cuda_graph=False
    )
    assert bool(tf_id["ok"].item()) and float(tf_id["base_fisher_energy"].item()) == 0.0
    # Tiny 1e-12 teacher perturbation uses exact diff_z path (kills mutating use_diff_z in Pass 2 or Pass 3!)
    tf_tiny = fit_terminal_fisher_32atoms_v80(
        _t([[1.0, 2.0, -0.5]]),
        _t([[1.0 + 1e-12, 2.0, -0.5]]),
        _t([[1.0]]),
        _t([[1.0], [0.0], [0.0]]),
        gm7,
        _t([[0.3, -0.7, 0.2], [-0.4, 0.6, 0.5], [0.1, 0.1, -0.7]]),
        rms_eps=1e-6,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert bool(tf_tiny["ok"].item()) and float(tf_tiny["base_fisher_energy"].item()) > 0.0
    assert abs(float(tf_tiny["base_kl"].item()) - 0.5 * float(tf_tiny["base_fisher_energy"].item())) <= 1e-3 * float(
        tf_tiny["base_fisher_energy"].item()
    )

    # R14-08: Astra exact 500k BF16 [125000, 8] 2-head geometry MUST reject 500 MB cap AND exceed 912 MB peak!
    adm8 = check_l4_memory_admission_v80(
        resident_weights_bytes=16384,
        d_model=16,
        d_ff=24,
        n_cal_rows=64,
        n_eval_rows=500_000,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        kl_row_chunk=256,
        tf_row_chunk=64,
        batch_size=125_000,
        seq_len=8,
        n_heads=2,
        c2_lag_width=2,
        cap_bytes=500_000_000,
        device_total_bytes=2_000_000_000,
        elem_bytes=2,
    )
    assert (not adm8.admitted) and adm8.estimated_peak_bytes > 912_081_709
    # Live FakeCUDA backbone forward peak strictly < check_l4_memory_admission_v80!
    from chord_v80.neural_upscaling.streaming_helpers import _extract_backbone_hidden_v80

    class _PeakTracker(TorchDispatchMode):
        def __init__(self) -> None:
            self.live: dict[int, int] = {}
            self.cur, self.peak = 0, 0

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                st = obj.untyped_storage()
                sid = id(st)
                if sid not in self.live:
                    nb = int(st.nbytes())
                    self.live[sid] = nb
                    self.cur += nb
                    if self.cur > self.peak:
                        self.peak = self.cur

                    def _drop(_r: Any, _s: int = sid, _n: int = nb) -> None:
                        if _s in self.live:
                            del self.live[_s]
                            self.cur -= _n

                    weakref.finalize(st, _drop, None)
            elif isinstance(obj, (tuple, list)):
                for x in obj:
                    self._track(x)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    with torch.no_grad(), FakeTensorMode():
        dev = torch.device("cuda:0")
        m_fk = build_mini_qwen2_swiglu_v80(
            vocab_size=32, d_model=16, d_ff=24, n_layers=2, n_heads=4, device=dev, dtype=torch.bfloat16
        )
        ids_fk = torch.zeros((4096, 8), device=dev, dtype=torch.long)
        ds_fk = torch.zeros((4096, 8), device=dev, dtype=torch.bool)
        ds_fk[:, 0] = True
        with _PeakTracker() as pt_fk:
            _ = _extract_backbone_hidden_v80(m_fk.model, ids_fk, doc_starts=ds_fk)
    adm_fk = check_l4_memory_admission_v80(
        resident_weights_bytes=16384,
        d_model=16,
        d_ff=24,
        n_cal_rows=64,
        n_eval_rows=16384,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        batch_size=4096,
        seq_len=8,
        n_heads=4,
        c2_lag_width=2,
        cap_bytes=1_000_000_000,
        device_total_bytes=2_000_000_000,
        elem_bytes=2,
    )
    assert pt_fk.peak < adm_fk.estimated_peak_bytes

    # R14-10 Survivor #1 killer (kl_primitives.py _sc3 vs direct exp2): e_ref > 1024 with finite cancelled sum!
    des_sc3 = [[[0.0], [1e308]], [[0.0], [-(1e308 - 1e300)]]]
    du_sc3 = compute_convex_dual_upper_bound_v80(
        _t([[0.0, -100.0]] * 2), _t([[-100.0, 0.0]] * 2), _t(des_sc3), float(2**20)
    )
    assert bool(du_sc3["weights_valid"].item()) and float(du_sc3["upper_bound_gain"].item()) > 1e305

    # R14-10 Survivor #4 killer (terminal_fisher.py Gram-error term): row 1 has u_c=0, err_u_c=0 & huge err_k_mat!
    tf_g = fit_terminal_fisher_32atoms_v80(
        _t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        _t([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        _t([[1e-6], [3e11]]),
        _t([[1.0], [0.0], [0.0]]),
        gm7,
        hd7,
        rms_eps=1e-12,
        vocab_tile=1,
        lambda_grid=(1e-4,),
        use_cuda_graph=False,
    )
    assert not bool(tf_g["ok"].item())

    # R14-10 Survivor #5 killer (terminal_fisher.py + err_mean_d): amp=1.5e4 fails ONLY with err_mean_d propagated!
    tf_md = fit_terminal_fisher_32atoms_v80(
        _t([[0.0, 0.0, 0.0, 0.0]]),
        _t([[0.0, 0.0, 0.0, 2.0]]),
        _t([[1.5e4]]),
        _t([[1.0], [-1.0], [0.0], [0.0]]),
        _t([1.0, 1.0, 1.0, 1.0]),
        _t([[1.0, 1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0], [-1.0, -1.0, 0.0, -2.0]]),
        rms_eps=1.0,
        vocab_tile=1,
        lambda_grid=(1.0,),
        use_cuda_graph=False,
    )
    assert not bool(tf_md["ok"].item())

    # R14-10 Survivor #6 killer (pipeline.py `and a7_valid`): inject bounds_valid=False ONLY on the 6th (A7) call!
    mdl_p = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=8, d_ff=16, n_layers=2, n_heads=2, seed=15)
    bat_p = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=4, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=15
    )
    orig_tkl = pl_mod.tiled_kl_and_certs_from_hidden_v80
    call_cnt = [0]

    def _bad_a7_only(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        call_cnt[0] += 1
        out = orig_tkl(*args, **kwargs)
        if call_cnt[0] == 6:
            out = dict(out)
            out["bounds_valid"] = torch.tensor(False)
            out["signed_a7_cross"] = torch.tensor(float("nan"), dtype=torch.float64)
        return out

    pl_mod.tiled_kl_and_certs_from_hidden_v80 = _bad_a7_only
    try:
        rep_a7 = run_neural_upscaling_experiment_v80(
            mdl_p,
            bat_p,
            stage="layer27",
            align=4,
            context_len=32,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=2,
            n_boot=16,
            use_cuda_graph=False,
        )
    finally:
        pl_mod.tiled_kl_and_certs_from_hidden_v80 = orig_tkl
    assert call_cnt[0] == 6 and rep_a7["signed_a7_diagnostic"]["bounds_valid"] is False
    assert rep_a7["ok"] is False and rep_a7["gates"]["passed"] is False

    # R14-10 Survivor #7 killer (ledger_admission.py + 4*eff_kl_rows*d_model*8) + n_heads validation!
    kw7 = dict(
        resident_weights_bytes=1024,
        d_ff=64,
        n_cal_rows=16,
        n_eval_rows=256,
        n_layers_cached=1,
        n_atoms=1,
        vocab_tile=1,
        kl_row_chunk=256,
        tf_row_chunk=1,
        elem_bytes=2,
    )
    h64 = check_l4_memory_admission_v80(d_model=64, **kw7).breakdown_bytes["head_and_kl_arena_bytes"]
    h128 = check_l4_memory_admission_v80(d_model=128, **kw7).breakdown_bytes["head_and_kl_arena_bytes"]
    assert h128 - h64 == 4 * 1 * 64 * 8 + 4 * 256 * 64 * 8
    try:
        check_l4_memory_admission_v80(n_heads=0)
        raise AssertionError("Expected ValueError for n_heads=0")
    except ValueError as exc:
        assert "n_heads" in str(exc)


def test_r15_07_08_10_11_12_real_domain_and_mutation_killers() -> None:
    """Close ALL R15 real-domain blockers (R15-07/08/10/12) + R15-11 & kill ALL 8/8 confirmed survivors."""
    import chord_v80.neural_upscaling.streaming_fit as sf_mod
    from chord_v80.neural_upscaling.streaming_helpers import _extract_backbone_hidden_v80

    # --- R15-07 & R15-08: Split-isolated corpus Unicode Zs/Cf separator leakage & multi-same-answer extraction ---
    non_w = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"Ent{i}", "capital", f"City{i}") for i in range(6)]
    w_probe = [it for g in build_randomized_world_controls_v80(facts) for it in g.items]
    sp_p = build_locked_disjoint_splits_v80(
        non_w + w_probe, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_f = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts)}
    clean_w = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(
            [gid_f[gid] for gid in sorted({x.group_id for x in sp_p["splits"][sn] if x.stratum == "world"})],
            seed=f"r16_{sn}",
        )
        for it in g.items
    ]
    sp_ok = build_locked_disjoint_splits_v80(
        non_w + clean_w, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert sp_ok["disjoint_ok"] is True
    cal_u = next(
        x.item_id for x in sp_ok["splits"]["calibration"] if x.stratum == "world" and x.condition == "unrelated_fact"
    )
    eval_r = next(
        x.item_id for x in sp_ok["splits"]["evaluation"] if x.stratum == "world" and x.condition == "relevant_fact"
    )

    def _split_ok(eval_p: str, eval_ans: str, cal_p: str) -> bool:
        tamp = [
            UpscalingItemV80(x.item_id, x.group_id, x.stratum, x.dataset, eval_p, eval_ans, x.condition)
            if x.item_id == eval_r
            else UpscalingItemV80(x.item_id, x.group_id, x.stratum, x.dataset, cal_p, x.reference_answer, x.condition)
            if x.item_id == cal_u
            else x
            for x in (non_w + clean_w)
        ]
        return bool(
            build_locked_disjoint_splits_v80(
                tamp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
            )["disjoint_ok"]
        )

    eval_std = "Context: The capital of Alpha is Paris. Question: What?"
    for bad_cal in (
        "Context: The capital of Alpha is Paris.\u200bNext. Question: What?",
        "Context: The capital of Alpha is Paris\u2063Next. Question: What?",
        "Context: The capital of Al\u200bpha is Paris.\u200bNext. Question: What?",
    ):
        assert _split_ok(eval_std, "Paris", bad_cal) is False
    # Eval-side Cf separator extracts both facts so calibration leak is caught (and covers eval Cf branch!)
    assert (
        _split_ok(
            "Context: The capital of Beta is Rome.\u200bThe capital of Alpha is Paris. Question: What?",
            "Paris",
            "Context: The capital of Alpha is Paris. Question: What?",
        )
        is False
    )
    # Full sweep of ALL 16 non-ASCII Zs spaces & ALL 170 Cf format separators!
    zs_chars = [chr(cp) for cp in range(128, 0x110000) if unicodedata.category(chr(cp)) == "Zs"]
    cf_chars = [chr(cp) for cp in range(128, 0x110000) if unicodedata.category(chr(cp)) == "Cf"]
    assert len(zs_chars) >= 16 and len(cf_chars) >= 170
    for sep in zs_chars + cf_chars:
        assert (
            _split_ok(eval_std, "Paris", f"Context: The capital of Alpha is Paris{sep}Next. Question: What?") is False
        )

    # R15-08: Second same-answer fact in one sentence extracted & linear non-overlapping scan preserved!
    assert (
        _split_ok(
            "Context: The capital of Beta is Paris and The capital of Alpha is Paris. Question: What?",
            "Paris",
            "Context: The capital of Alpha is Paris. Question: What?",
        )
        is False
    )
    toks_two = "the capital of beta is paris and the capital of alpha is paris".split()
    assert _scan_fact_templates_v80(toks_two, 1, {5, 12}) == [
        "the capital of beta is paris",
        "the capital of alpha is paris",
    ]
    assert _scan_fact_templates_v80("the a of b is x and the c of d is y".split(), 0, set()) == [
        "the a of b is x",
        "the c of d is y",
    ]
    s_rep = " ".join(["the a of b is"] * 1600)
    ans_rep = " ".join(["the a of b is"] * 400)
    t_r0 = time.perf_counter()
    _ = _extract_atomic_world_facts_v80(s_rep, s_rep, ans_rep)
    assert time.perf_counter() - t_r0 < 0.5

    # R15-11: Repeated punctuation without whitespace runs in strict linear O(N) time!
    t_b0 = time.perf_counter()
    _ = _extract_atomic_world_facts_v80("!" * 16000 + "X", "x", "x")
    assert time.perf_counter() - t_b0 < 0.25

    # R15-12 Survivor #8 killer (corpus.py:233 KMP LPS link vs j=0 reset)!
    assert _kmp_match_starts_v80(["a", "a", "a"], ["a", "a"]) == [0, 1]
    assert _kmp_match_starts_v80(["a", "b", "a", "b", "a"], ["a", "b", "a"]) == [0, 2]

    # --- R15-10 & R15-12 Survivors #4 & #7: Sound BF16/FP64 explicit & omitted-head memory admission ---
    class _LivePeak(TorchDispatchMode):
        def __init__(self) -> None:
            self.live: dict[int, int] = {}
            self.cur, self.peak = 0, 0

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor) and obj.device.type == "cuda":
                st = obj.untyped_storage()
                sid = id(st)
                if sid not in self.live:
                    nb = int(st.nbytes())
                    self.live[sid] = nb
                    self.cur += nb
                    if self.cur > self.peak:
                        self.peak = self.cur

                    def _drop(_r: Any, _s: int = sid, _n: int = nb) -> None:
                        if _s in self.live:
                            del self.live[_s]
                            self.cur -= _n

                    weakref.finalize(st, _drop, None)
            elif isinstance(obj, (tuple, list)):
                for x in obj:
                    self._track(x)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    def _measure_backbone_peak(
        d_m: int, d_f: int, h_q: int, n_l: int, v_s: int, b_s: int, t_s: int, dt: torch.dtype
    ) -> tuple[int, int]:
        with torch.no_grad(), FakeTensorMode():
            dev = torch.device("cuda:0")
            mdl = build_mini_qwen2_swiglu_v80(
                vocab_size=v_s, d_model=d_m, d_ff=d_f, n_layers=n_l, n_heads=h_q, device=dev, dtype=dt
            )
            res_b = sum(p.numel() * p.element_size() for p in mdl.parameters())
            ids = torch.zeros((b_s, t_s), device=dev, dtype=torch.long)
            ds = torch.zeros((b_s, t_s), device=dev, dtype=torch.bool)
            in_b = ids.numel() * 8 + ds.numel()
            tr = _LivePeak()
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), tr:
                _ = _extract_backbone_hidden_v80(mdl.model, ids, doc_starts=ds)
        return res_b, res_b + in_b + tr.peak

    # Explicit-head BF16 witness (Astra R15-10: cap=2.5 GB, peak ~2.639 GB -> MUST reject & strictly upper-bound!)
    res_e, tot_e = _measure_backbone_peak(128, 128, 2, 2, 32768, 65536, 8, torch.bfloat16)
    adm_e = check_l4_memory_admission_v80(
        resident_weights_bytes=res_e,
        d_model=128,
        d_ff=128,
        n_cal_rows=64,
        n_eval_rows=64,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        batch_size=65536,
        seq_len=8,
        n_heads=2,
        c2_lag_width=2,
        cap_bytes=2_500_000_000,
        device_total_bytes=4_000_000_000,
        elem_bytes=2,
    )
    assert (not adm_e.admitted) and adm_e.estimated_peak_bytes > max(tot_e, 2_638_782_720)

    # Omitted-head witnesses across BF16, FP16, FP32, FP64 (T=2048, H=16 actual, n_heads=None) + R15-12 FP64 slope!
    for dt_o, eb_o, cap_o in (
        (torch.bfloat16, 2, 500_000_000),
        (torch.float16, 2, 500_000_000),
        (torch.float32, 4, 500_000_000),
        (torch.float64, 8, 1_000_000_000),
    ):
        res_o, tot_o = _measure_backbone_peak(128, 512, 16, 2, 32768, 1, 2048, dt_o)
        adm_o = check_l4_memory_admission_v80(
            resident_weights_bytes=res_o,
            d_model=128,
            d_ff=512,
            n_cal_rows=64,
            n_eval_rows=1024,
            n_layers_cached=2,
            n_atoms=2,
            vocab_tile=16,
            batch_size=1,
            seq_len=2048,
            n_heads=None,
            c2_lag_width=2,
            cap_bytes=cap_o,
            device_total_bytes=8_000_000_000,
            elem_bytes=eb_o,
        )
        assert (not adm_o.admitted) and adm_o.estimated_peak_bytes > tot_o

    # R15-12 Survivor #4 killer (ledger_admission.py:227 4*btt*eff_heads*sdpa_elem vs 2*... on BF16 & FP64!)
    for eb_s, sdpa_e in ((2, 4), (8, 8)):
        kw_s = dict(
            resident_weights_bytes=16384,
            d_model=128,
            d_ff=512,
            n_cal_rows=64,
            n_eval_rows=64,
            n_layers_cached=2,
            n_atoms=2,
            vocab_tile=16,
            batch_size=1,
            seq_len=2048,
            c2_lag_width=2,
            cap_bytes=8_000_000_000,
            device_total_bytes=8_000_000_000,
            elem_bytes=eb_s,
        )
        p8 = check_l4_memory_admission_v80(n_heads=8, **kw_s).estimated_peak_bytes
        p16 = check_l4_memory_admission_v80(n_heads=16, **kw_s).estimated_peak_bytes
        assert p16 - p8 == 4 * (1 * 2048 * 2048) * 8 * sdpa_e

    # R15-12 Survivor #7 killer (pipeline.py:182 n_heads=geom["h_q"] vs n_heads=None -> d_model fallback rejects!)
    m_h8 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=2, seed=16)
    b_h8 = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=32, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=16
    )
    kw_h8 = dict(
        resident_weights_bytes=sum(p.numel() * p.element_size() for p in m_h8.parameters()),
        d_model=16,
        d_ff=32,
        n_cal_rows=int(b_h8["calibration"]["answer_mask"].sum().item()),
        n_eval_rows=max(
            int(b_h8["validation"]["answer_mask"].sum().item()), int(b_h8["evaluation"]["answer_mask"].sum().item())
        ),
        n_layers_cached=1,
        n_atoms=2,
        vocab_tile=16,
        batch_size=4,
        seq_len=32,
        c1_rank=2,
        c2_lag_width=2,
        elem_bytes=4,
    )
    pk_none = check_l4_memory_admission_v80(n_heads=None, **kw_h8).estimated_peak_bytes
    pk_h2 = check_l4_memory_admission_v80(n_heads=2, **kw_h8).estimated_peak_bytes
    assert pk_none > pk_h2
    rep_h2 = run_neural_upscaling_experiment_v80(
        m_h8,
        b_h8,
        stage="layer27",
        align=4,
        context_len=32,
        vocab_tile=16,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=2,
        n_boot=16,
        cap_bytes=(pk_h2 + pk_none) // 2,
        enforce_memory_admission=True,
        use_cuda_graph=False,
    )
    assert rep_h2["ok"] is True

    # --- R15-12 Survivor #5 killer (streaming_fit.py:192 compute_weights=False -> True) ---
    m_cw = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=8, d_ff=16, n_layers=2, n_heads=2, seed=17)
    b_cw = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=4, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=17
    )
    orig_collect = sf_mod.collect_scored_hidden_states_v80
    cw_flags: list[bool] = []

    def _spy_collect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        cw_flags.append(bool(kwargs.get("compute_weights", True)))
        return orig_collect(*args, **kwargs)

    sf_mod.collect_scored_hidden_states_v80 = _spy_collect
    try:
        rep_cw = run_neural_upscaling_experiment_v80(
            m_cw,
            b_cw,
            stage="layer27",
            align=4,
            context_len=32,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=2,
            n_boot=16,
            use_cuda_graph=False,
        )
    finally:
        sf_mod.collect_scored_hidden_states_v80 = orig_collect
    assert rep_cw["ok"] is True and cw_flags.count(False) == 6 and cw_flags[5] is False

    # --- R15-12 Survivors #1, #2, #3 killers (terminal_fisher.py:258, :260, :311) ---
    tf_12 = fit_terminal_fisher_32atoms_v80(
        _t([[1.0, 2.0, -0.5]]),
        _t([[1.0 + 1e-12, 2.0, -0.5]]),
        _t([[1.0]]),
        _t([[1.0], [0.0], [0.0]]),
        _t([1.0, 1.0, 1.0]),
        _t([[0.3, -0.7, 0.2], [-0.4, 0.6, 0.5], [0.1, 0.1, -0.7]]),
        rms_eps=1e-6,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert bool(tf_12["ok"].item()) and float(tf_12["rho_f"].item()) > 0.9999
    tf_29 = fit_terminal_fisher_32atoms_v80(
        _t([[0.0, 0.0, 0.0]]),
        _t([[1.0, 2.9e-11, -1.0]]),
        _t([[1.0]]),
        _t([[1.0], [0.0], [0.0]]),
        _t([1.0, 1.0, 1.0]),
        _t([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        rms_eps=1.0,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert (not bool(tf_29["ok"].item())) and float(tf_29["rho_f"].item()) == 0.0

    # --- R15-12 Survivor #6 killer (tiled_kl.py:312 n_diff_bt <= _EXACT_LSE_K vs <) ---
    for k_perm, exp_valid in ((16, True), (17, False)):
        vals = [float(i + 1) * 0.5 for i in range(k_perm)]
        ht_k = _t([vals + [0.0]])
        hb_k = _t([vals[1:] + vals[:1] + [0.0]])
        hc_k = hb_k.clone()
        hc_k[0, k_perm] = -1e18
        head_k = torch.cat(
            [torch.zeros((1, k_perm + 1), dtype=torch.float64), torch.eye(k_perm + 1, dtype=torch.float64)]
        )
        res_k = tiled_kl_and_certs_from_hidden_v80(ht_k, hb_k, hc_k, head_k, vocab_tile=4)
        assert bool(res_k["bounds_valid"].item()) is exp_valid
        if exp_valid:
            assert float(res_k["signed_a7_cross"].item()) == 0.0


def test_r16_01_to_08_real_domain_and_mutation_killers() -> None:
    """Close ALL 8 Astra R16 real-domain blocking findings (R16-01..R16-08)."""
    import chord_v80.neural_upscaling.solvers as slv_mod
    from chord_v80.neural_upscaling.streaming_helpers import _extract_backbone_hidden_v80

    # --- R16-01, R16-02, R16-03, R16-06: Corpus coordinated-clause, mixed-Cf, ref-answer & eval-Cf leakage ---
    non_w = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"Ent{i}", "capital", f"City{i}") for i in range(6)]
    w_probe = [it for g in build_randomized_world_controls_v80(facts) for it in g.items]
    sp_p = build_locked_disjoint_splits_v80(
        non_w + w_probe, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_f = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts)}
    clean_w = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(
            [gid_f[gid] for gid in sorted({x.group_id for x in sp_p["splits"][sn] if x.stratum == "world"})],
            seed=f"r17_{sn}",
        )
        for it in g.items
    ]
    sp_ok = build_locked_disjoint_splits_v80(
        non_w + clean_w, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert sp_ok["disjoint_ok"] is True
    cal_u = next(
        x.item_id for x in sp_ok["splits"]["calibration"] if x.stratum == "world" and x.condition == "unrelated_fact"
    )
    cal_r = next(x.item_id for x in sp_ok["splits"]["calibration"] if x.stratum == "reasoning")
    eval_r = next(
        x.item_id for x in sp_ok["splits"]["evaluation"] if x.stratum == "world" and x.condition == "relevant_fact"
    )

    def _run_split(
        eval_p: str, eval_ans: str, cal_id: str, cal_p: str | None = None, cal_ans: str | None = None
    ) -> bool:
        tamp = []
        for x in non_w + clean_w:
            if x.item_id == eval_r:
                tamp.append(
                    UpscalingItemV80(x.item_id, x.group_id, x.stratum, x.dataset, eval_p, eval_ans, x.condition)
                )
            elif x.item_id == cal_id:
                tamp.append(
                    UpscalingItemV80(
                        x.item_id,
                        x.group_id,
                        x.stratum,
                        x.dataset,
                        cal_p if cal_p is not None else x.prompt,
                        cal_ans if cal_ans is not None else x.reference_answer,
                        x.condition,
                    )
                )
            else:
                tamp.append(x)
        return bool(
            build_locked_disjoint_splits_v80(
                tamp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
            )["disjoint_ok"]
        )

    ev_jp = "Context: The capital of Japan is Tokyo. Question: What is the capital of Japan?"
    # R16-01: Coordinated clauses (and, while, but, because) & ASCII separators (-, /, &, bare .) ALL caught!
    for leak_c in (
        "The capital of Japan is Tokyo and the capital of Canada is Ottawa. How many cities are named?",
        "The capital of Japan is Tokyo while the capital of Canada is Ottawa.",
        "The capital of Japan is Tokyo-Ottawa is another capital.",
        "The capital of Japan is Tokyo/Ottawa is another capital.",
        "The capital of Japan is Tokyo&Ottawa is another capital.",
        "The capital of Japan is Tokyo.Next sentence here.",
    ):
        assert _run_split(ev_jp, "Tokyo", cal_r, cal_p=leak_c) is False, f"Missed R16-01: {leak_c}"
    # Clean multiword continuation control still passes!
    ev_ny = "Context: The capital of Alpha is New York. Question: What?"
    assert _run_split(ev_ny, "New York", cal_u, cal_p="Context: The capital of Alpha is New York City. Question: What?")
    # Fact containing "and" inside entity still caught!
    ev_tt = "Context: The capital of Trinidad and Tobago is Port. Question: What?"
    assert _run_split(ev_tt, "Port", cal_r, cal_p="Note: The capital of Trinidad and Tobago is Port.") is False

    # R16-02: Mixed intra-word \u200b + ALL 170 bare Cf separators (and prefix+intra+suffix Cf!) ALL caught!
    ev_ap = "Context: The capital of Alpha is Paris. Question: What?"
    cf_chars = [chr(cp) for cp in range(128, 0x110000) if unicodedata.category(chr(cp)) == "Cf"]
    assert len(cf_chars) >= 170
    for sep in cf_chars:
        assert (
            _run_split(
                ev_ap, "Paris", cal_u, cal_p=f"Context: The capital of Al\u200bpha is Paris{sep}Next. Question: What?"
            )
            is False
        )
    assert (
        _run_split(
            ev_ap,
            "Paris",
            cal_u,
            cal_p="Context: Prefix\u2063The capital of Al\u200bpha is Paris\u2063Next. Question: What?",
        )
        is False
    )

    # R16-03: Reference-answer contamination & prompt/answer split contamination BOTH caught!
    assert (
        _run_split(
            ev_jp,
            "Tokyo",
            cal_r,
            cal_p="Write a sentence naming this capital.",
            cal_ans="The capital of Japan is Tokyo. It is in Europe.",
        )
        is False
    )
    assert _run_split(ev_jp, "Tokyo", cal_r, cal_p="The capital of Japan is", cal_ans="Tokyo") is False

    # R16-06 (Mutation killer for corpus.py eval-side Cf extraction): bare \u2063 without period on eval side!
    assert (
        _run_split(
            "Context: The capital of Alpha is Paris\u2063Next. Question: What?",
            "Paris",
            cal_u,
            cal_p="Context: The capital of Alpha is Paris. Question: What?",
        )
        is False
    )

    # --- R16-04, R16-05, R16-07, R16-08: Memory admission & pipeline/MLP/C1 mutation killers ---
    class _PeakTrack(TorchDispatchMode):
        def __init__(self) -> None:
            self.live: dict[int, int] = {}
            self.cur, self.peak = 0, 0

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor) and obj.device.type == "cuda":
                st = obj.untyped_storage()
                sid = id(st)
                if sid not in self.live:
                    nb = int(st.nbytes())
                    self.live[sid] = nb
                    self.cur += nb
                    if self.cur > self.peak:
                        self.peak = self.cur

                    def _drop(_r: Any, _s: int = sid, _n: int = nb) -> None:
                        if _s in self.live:
                            del self.live[_s]
                            self.cur -= _n

                    weakref.finalize(st, _drop, None)
            elif isinstance(obj, (tuple, list)):
                for x in obj:
                    self._track(x)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    # R16-04: Omitted-head admission for d_model=3584 (112 actual heads, BF16/FP16/FP32 T=5120, FP64 T=3328)!
    for dt_4, eb_4, t_4, ref_peak_4 in (
        (torch.bfloat16, 2, 5120, 25_088_354_304),
        (torch.float16, 2, 5120, 25_088_354_304),
        (torch.float32, 4, 5120, 26_148_543_488),
        (torch.float64, 8, 3328, 24_455_300_352),
    ):
        _ = dt_4
        adm4 = check_l4_memory_admission_v80(
            resident_weights_bytes=512_000_000 * (eb_4 // 2),
            d_model=3584,
            d_ff=6144,
            n_cal_rows=64,
            n_eval_rows=1024,
            n_layers_cached=2,
            n_atoms=2,
            vocab_tile=16,
            batch_size=1,
            seq_len=t_4,
            n_heads=None,
            c2_lag_width=2,
            elem_bytes=eb_4,
        )
        assert (not adm4.admitted) and adm4.estimated_peak_bytes > ref_peak_4

    # R16-05: C1 FP64 [d_model, d_model] eigensolver workspace in solver_arena + live FakeCUDA C1 peak bound!
    for n_l5, res_5, cap_5, lower_5 in (
        (2, 232_000_000, 450_000_000, 498_949_324),
        (16, 892_000_000, 1_120_000_000, 1_159_767_244),
    ):
        adm5 = check_l4_memory_admission_v80(
            resident_weights_bytes=res_5,
            d_model=1536,
            d_ff=3072,
            n_cal_rows=64,
            n_eval_rows=64,
            n_layers_cached=1,
            n_atoms=2,
            vocab_tile=16,
            batch_size=4,
            seq_len=32,
            n_heads=24,
            c2_lag_width=2,
            cap_bytes=cap_5,
            device_total_bytes=4_000_000_000,
            elem_bytes=2,
        )
        assert (not adm5.admitted) and adm5.estimated_peak_bytes > lower_5, f"R16-05 failed L={n_l5}"
    # Exact c1_eigh_bytes solver_arena slope + live FakeCUDA C1 peak strictly < 9*d^2*8!
    s_128 = check_l4_memory_admission_v80(
        resident_weights_bytes=1024, d_model=128, d_ff=256, n_cal_rows=16, n_layers_cached=1, c1_rank=8
    ).breakdown_bytes["solver_arena_bytes"]
    s_256 = check_l4_memory_admission_v80(
        resident_weights_bytes=1024, d_model=256, d_ff=256, n_cal_rows=16, n_layers_cached=1, c1_rank=8
    ).breakdown_bytes["solver_arena_bytes"]
    assert s_256 - s_128 == 9 * (256 * 256 - 128 * 128) * 8 + 4 * 16 * (256 - 128) * 8
    orig_eigh = slv_mod.full_eigh_f64_v80
    slv_mod.full_eigh_f64_v80 = lambda mat, **kw: orig_eigh(mat, n_sweeps=1)
    try:
        with torch.no_grad(), FakeTensorMode():
            dev = torch.device("cuda:0")
            xs_c1 = [torch.zeros((64, 4), device=dev, dtype=torch.bfloat16)]
            ys_c1 = [torch.zeros((64, 256), device=dev, dtype=torch.bfloat16)]
            tr_c1 = _PeakTrack()
            with tr_c1:
                _ = fit_shared_dictionary_c1_v80(xs_c1, ys_c1, rank=2, use_cuda_graph=False)
    finally:
        slv_mod.full_eigh_f64_v80 = orig_eigh
    assert tr_c1.peak < 9 * 256 * 256 * 8

    # R16-07 (Mutation killer for pipeline.py max(eval_ks) vs eval_ks[-1]): validation has MORE scored rows than eval!
    m_v7 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=18)
    b_v7 = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=16, n_cal_seqs=4, n_val_seqs=64, n_eval_seqs=4, seed=18
    )
    n_val7 = int(b_v7["validation"]["answer_mask"].sum().item())
    n_ev7 = int(b_v7["evaluation"]["answer_mask"].sum().item())
    assert n_val7 > n_ev7
    kw_v7 = dict(
        resident_weights_bytes=sum(p.numel() * p.element_size() for p in m_v7.parameters()),
        d_model=16,
        d_ff=32,
        n_cal_rows=int(b_v7["calibration"]["answer_mask"].sum().item()),
        n_layers_cached=1,
        n_atoms=2,
        vocab_tile=16,
        batch_size=64,
        seq_len=16,
        n_heads=4,
        c1_rank=2,
        c2_lag_width=2,
        elem_bytes=4,
    )
    pk_ev_only = check_l4_memory_admission_v80(n_eval_rows=n_ev7, **kw_v7).estimated_peak_bytes
    pk_val_max = check_l4_memory_admission_v80(n_eval_rows=n_val7, **kw_v7).estimated_peak_bytes
    assert pk_val_max > pk_ev_only
    try:
        run_neural_upscaling_experiment_v80(
            m_v7,
            b_v7,
            stage="layer27",
            align=4,
            context_len=32,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=2,
            n_boot=16,
            cap_bytes=(pk_ev_only + pk_val_max) // 2,
            enforce_memory_admission=True,
            use_cuda_graph=False,
        )
        raise AssertionError("Expected RuntimeError when validation rows exceed evaluation rows")
    except RuntimeError as exc:
        assert "L4 memory admission rejected" in str(exc)

    # R16-08 (Mutation killer for ledger_admission.py 4*bt*d_ff*elem_bytes): BF16 MLP-dominated geometry!
    with torch.no_grad(), FakeTensorMode():
        dev = torch.device("cuda:0")
        m_m8 = build_mini_qwen2_swiglu_v80(
            vocab_size=32, d_model=256, d_ff=3072, n_layers=2, n_heads=4, device=dev, dtype=torch.bfloat16
        )
        res_m8 = sum(p.numel() * p.element_size() for p in m_m8.parameters())
        ids_m8 = torch.zeros((4096, 32), device=dev, dtype=torch.long)
        ds_m8 = torch.zeros((4096, 32), device=dev, dtype=torch.bool)
        tr_m8 = _PeakTrack()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), tr_m8:
            _ = _extract_backbone_hidden_v80(m_m8.model, ids_m8, doc_starts=ds_m8)
    tot_m8 = res_m8 + ids_m8.numel() * 8 + ds_m8.numel() + tr_m8.peak
    adm_m8 = check_l4_memory_admission_v80(
        resident_weights_bytes=res_m8,
        d_model=256,
        d_ff=3072,
        n_cal_rows=64,
        n_eval_rows=64,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        batch_size=4096,
        seq_len=32,
        n_heads=4,
        c2_lag_width=2,
        cap_bytes=3_000_000_000,
        device_total_bytes=8_000_000_000,
        elem_bytes=2,
    )
    assert (not adm_m8.admitted) and adm_m8.estimated_peak_bytes > tot_m8
    adm_m8_small = check_l4_memory_admission_v80(
        resident_weights_bytes=res_m8,
        d_model=256,
        d_ff=2048,
        n_cal_rows=64,
        n_eval_rows=64,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        batch_size=4096,
        seq_len=32,
        n_heads=4,
        c2_lag_width=2,
        cap_bytes=8_000_000_000,
        device_total_bytes=8_000_000_000,
        elem_bytes=2,
    )
    assert (
        adm_m8.breakdown_bytes["feature_arena_bytes"] - adm_m8_small.breakdown_bytes["feature_arena_bytes"]
        == 4 * (4096 * 32) * (3072 - 2048) * 2
    )


def test_r17_01_to_06_c1_streaming_corpus_ac_and_mutation_killers() -> None:
    """Close ALL 6 Astra R17 real-domain blocking findings (R17-01..R17-06) & kill ALL 5/5 R17-06 survivors."""
    from torch.multiprocessing.reductions import StorageWeakRef

    import chord_v80.neural_upscaling.solvers as slv_mod
    import chord_v80.neural_upscaling.spd_solve as spd_mod
    from chord_v80.neural_upscaling.corpus import (
        _build_ac_v80,
        _extract_mixed_cf_world_facts_v80,
        _prompt_boundary_index_v80,
        _scan_ac_v80,
        _verify_split_disjointness_v80,
    )
    from chord_v80.neural_upscaling.eigh_f64 import full_eigh_f64_v80
    from chord_v80.neural_upscaling.ledgers import L4_CONDITIONAL_ARENA_CAP_BYTES

    class _WeakPeak(TorchDispatchMode):
        def __init__(self) -> None:
            self.live: dict[Any, int] = {}
            self.base: set[Any] = set()
            self.cur, self.peak = 0, 0

        def snap(self, tensors: list[torch.Tensor]) -> None:
            for t in tensors:
                self.base.add(StorageWeakRef(t.untyped_storage()))

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor) and obj.device.type == "cuda":
                ref = StorageWeakRef(obj.untyped_storage())
                if ref not in self.base and ref not in self.live:
                    nb = int(obj.untyped_storage().nbytes())
                    self.live[ref] = nb
                    self.cur += nb
                    if self.cur > self.peak:
                        self.peak = self.cur
            elif isinstance(obj, (tuple, list)):
                for x in obj:
                    self._track(x)
            elif isinstance(obj, dict):
                for x in obj.values():
                    self._track(x)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            for ref in [k for k in self.live if k.expired()]:
                self.cur -= self.live.pop(ref)
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    # --- R17-01: Rank-aware C1 admission, pipeline c1_rank forwarding & bounded streaming FakeCUDA peak ---
    adm_q7_r8 = check_l4_memory_admission_v80(
        n_cal_rows=512, n_layers_cached=28, batch_size=4, seq_len=512, n_heads=28, c1_rank=8, c2_lag_width=8
    )
    adm_q7_r512 = check_l4_memory_admission_v80(
        n_cal_rows=512, n_layers_cached=28, batch_size=4, seq_len=512, n_heads=28, c1_rank=512, c2_lag_width=8
    )
    assert adm_q7_r8.admitted and adm_q7_r8.estimated_peak_bytes == L4_CONDITIONAL_ARENA_CAP_BYTES
    assert (not adm_q7_r512.admitted) and adm_q7_r512.estimated_peak_bytes > L4_CONDITIONAL_ARENA_CAP_BYTES
    # Default c1_rank=None handles small d_model < 8 cleanly; invalid explicit c1_rank raises ValueError!
    assert check_l4_memory_admission_v80(resident_weights_bytes=1024, d_model=4, d_ff=8, n_cal_rows=4).admitted
    for bad_r in (0, 9, True):
        try:
            check_l4_memory_admission_v80(resident_weights_bytes=1024, d_model=8, d_ff=16, n_cal_rows=4, c1_rank=bad_r)
            raise AssertionError(f"Expected ValueError for c1_rank={bad_r!r}")
        except ValueError as exc:
            assert "c1_rank" in str(exc)

    # Pipeline forwards c1_rank to admission (kills omitting c1_rank in pipeline.py!)
    m_r1 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=21)
    b_r1 = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=8, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=21
    )
    kw_r1 = dict(
        resident_weights_bytes=sum(p.numel() * p.element_size() for p in m_r1.parameters()),
        d_model=16,
        d_ff=32,
        n_cal_rows=int(b_r1["calibration"]["answer_mask"].sum().item()),
        n_eval_rows=max(
            int(b_r1["validation"]["answer_mask"].sum().item()), int(b_r1["evaluation"]["answer_mask"].sum().item())
        ),
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        batch_size=4,
        seq_len=8,
        n_heads=4,
        c2_lag_width=2,
        elem_bytes=4,
    )
    pk_r2 = check_l4_memory_admission_v80(c1_rank=2, **kw_r1).estimated_peak_bytes
    pk_r16 = check_l4_memory_admission_v80(c1_rank=16, **kw_r1).estimated_peak_bytes
    assert pk_r16 > pk_r2
    mid_cap = (pk_r2 + pk_r16) // 2
    assert (
        run_neural_upscaling_experiment_v80(
            m_r1,
            b_r1,
            stage="full-t2",
            align=4,
            context_len=32,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=2,
            n_boot=16,
            cap_bytes=mid_cap,
            enforce_memory_admission=True,
            use_cuda_graph=False,
        )["ok"]
        is True
    )
    try:
        run_neural_upscaling_experiment_v80(
            m_r1,
            b_r1,
            stage="full-t2",
            align=4,
            context_len=32,
            vocab_tile=16,
            c1_rank=16,
            c2_lag_width=2,
            n_terminal_atoms=2,
            n_boot=16,
            cap_bytes=mid_cap,
            enforce_memory_admission=True,
            use_cuda_graph=False,
        )
        raise AssertionError("Expected RuntimeError when pipeline c1_rank exceeds cap")
    except RuntimeError as exc:
        assert "L4 memory admission rejected" in str(exc)

    # Multi-layer high-rank C1 FakeCUDA peak bounded strictly < c1_eigh_bytes (NOT O(L*p*d)!)
    orig_slv_eigh, orig_spd_eigh = slv_mod.full_eigh_f64_v80, spd_mod.full_eigh_f64_v80

    def _fast_eigh(mat: torch.Tensor, **kw: Any) -> Any:
        return orig_slv_eigh(mat, n_sweeps=1, **{k: v for k, v in kw.items() if k != "n_sweeps"})

    slv_mod.full_eigh_f64_v80 = _fast_eigh
    spd_mod.full_eigh_f64_v80 = _fast_eigh
    try:
        for d_f, n_l_f, r_f in ((64, 2, 4), (64, 8, 16), (32, 12, 16)):
            n_cal_f = d_f // 4
            p_f = min(d_f, max(4, 2 * r_f))
            bud_f = (
                9 * d_f * d_f * 8
                + 9 * p_f * p_f * 8
                + 4 * p_f * d_f * 8
                + n_l_f * r_f * p_f * 8
                + n_l_f * n_cal_f * p_f * 2
            )
            with torch.no_grad(), FakeTensorMode():
                dev = torch.device("cuda:0")
                xs_f = [torch.empty((n_cal_f, p_f), device=dev, dtype=torch.bfloat16) for _ in range(n_l_f)]
                ys_f = [torch.empty((n_cal_f, d_f), device=dev, dtype=torch.bfloat16) for _ in range(n_l_f)]
                pt_f = _WeakPeak()
                pt_f.snap(xs_f + ys_f)
                with pt_f:
                    out_f = fit_shared_dictionary_c1_v80(
                        xs_f, ys_f, rank=r_f, private_ranks=[1] + [0] * (n_l_f - 1), use_cuda_graph=False
                    )
                    del out_f
            assert pt_f.peak < bud_f, f"C1 peak {pt_f.peak} >= budget {bud_f} at L={n_l_f}, r={r_f}"
            if n_l_f == 2 and r_f == 4:
                # R17-06 Survivor #5 killer (eigh_f64.py del a_clean, a_u_raw, a_u_sym): < 8.8 * d^2 * 8!
                assert pt_f.peak < int(8.8 * d_f * d_f * 8)
    finally:
        slv_mod.full_eigh_f64_v80 = orig_slv_eigh
        spd_mod.full_eigh_f64_v80 = orig_spd_eigh
    # Direct full_eigh_f64_v80 FakeCUDA peak < 6.5 * d^2 * 8 (doubles down on R17-06 Survivor #5!)
    with torch.no_grad(), FakeTensorMode():
        dev = torch.device("cuda:0")
        a_fk = torch.empty((64, 64), device=dev, dtype=torch.float64)
        pt_e = _WeakPeak()
        pt_e.snap([a_fk])
        with pt_e:
            _ = full_eigh_f64_v80(a_fk, n_sweeps=1)
    assert pt_e.peak < int(6.5 * 64 * 64 * 8)

    # --- R17-02, R17-03, R17-04, R17-05 & R17-06 Survivor #1 (corpus.py) ---
    non_w = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"Ent{i}", "capital", f"City{i}") for i in range(6)]
    w_probe = [it for g in build_randomized_world_controls_v80(facts) for it in g.items]
    sp_p = build_locked_disjoint_splits_v80(
        non_w + w_probe, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_f = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts)}
    clean_w = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(
            [gid_f[gid] for gid in sorted({x.group_id for x in sp_p["splits"][sn] if x.stratum == "world"})],
            seed=f"r18_{sn}",
        )
        for it in g.items
    ]
    sp_ok = build_locked_disjoint_splits_v80(
        non_w + clean_w, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert sp_ok["disjoint_ok"] is True
    cal_u = next(
        x.item_id for x in sp_ok["splits"]["calibration"] if x.stratum == "world" and x.condition == "unrelated_fact"
    )
    cal_r = next(x.item_id for x in sp_ok["splits"]["calibration"] if x.stratum == "reasoning")
    eval_r = next(
        x.item_id for x in sp_ok["splits"]["evaluation"] if x.stratum == "world" and x.condition == "relevant_fact"
    )

    def _run_s(eval_p: str, eval_ans: str, cal_id: str, cal_p: str | None = None, cal_ans: str | None = None) -> bool:
        tamp = [
            UpscalingItemV80(x.item_id, x.group_id, x.stratum, x.dataset, eval_p, eval_ans, x.condition)
            if x.item_id == eval_r
            else UpscalingItemV80(
                x.item_id,
                x.group_id,
                x.stratum,
                x.dataset,
                cal_p if cal_p is not None else x.prompt,
                cal_ans if cal_ans is not None else x.reference_answer,
                x.condition,
            )
            if x.item_id == cal_id
            else x
            for x in (non_w + clean_w)
        ]
        return bool(
            build_locked_disjoint_splits_v80(
                tamp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
            )["disjoint_ok"]
        )

    # R17-02: Eval-side mixed intra-word + ALL 170 bare Cf + prefix+suffix + delimiter-Cf + inside-answer!
    cf_chars = [chr(cp) for cp in range(128, 0x110000) if unicodedata.category(chr(cp)) == "Cf"]
    assert len(cf_chars) >= 170
    for sep in cf_chars:
        assert (
            _run_s(
                f"Context: The capital of Al\u200bpha is Paris{sep}Next. Question: Name this capital?",
                "Paris",
                cal_r,
                cal_p="The capital of Alpha is Paris.",
            )
            is False
        )
    for ev_m in (
        "Context: Prefix\u2063The capital of Al\u200bpha is Paris\u2063Next. Question: Name this capital?",
        "Context: Prefix\u2063the capital of Al\u200bpha is Paris\u2063next. Question: Name this capital?",
        "Context: The capital of Al\u200bpha is Par\u200bis\u2063Next. Question: Name this capital?",
        "Context: The capital of Al\u200bpha is\u2063Paris\u2063Next. Question: Name this capital?",
        "Con\u200btext: Prefix\u2063The capital of Al\u200bpha is Paris\u2063Next. Ques\u200btion: Name this capital?",
    ):
        assert _run_s(ev_m, "Paris", cal_r, cal_p="The capital of Alpha is Paris.") is False
    # Direct M10 / (c+3) / empty-ans / no-split-pts coverage & mutation killers for _extract_mixed_cf_world_facts_v80!
    assert "the capital of alpha is paris" in _extract_mixed_cf_world_facts_v80(
        "prefix\u241fthe capital of Al\u241fpha is Paris\u241fnext.", "Paris"
    )
    assert "the capital of alpha is paris" in _extract_mixed_cf_world_facts_v80(
        "prefix\u241fthe\u241fcapital of Al\u241fpha is Paris\u241fnext.", "Paris"
    )
    assert "the capital of alpha is paris" in _extract_mixed_cf_world_facts_v80(
        "prefix\u241fthe capital of Alpha is Paris.", ""
    )
    assert _extract_mixed_cf_world_facts_v80("The capital of Al\u241fpha is Paris.", "Paris") == set()

    # R17-03 + R17-06 Survivor #1 (corpus.py prose transitions & capitalized Because!)
    ev_ap = "Context: The capital of Alpha is Paris. Question: Name this capital?"
    for leak in (
        "The capital of Alpha is Paris according to the map.",
        "The capital of Alpha is Paris as the guide explains.",
        "The capital of Alpha is Paris even though our train goes elsewhere.",
        "The capital of Alpha is Paris despite what the map says.",
        "The capital of Alpha is Paris rather than Lyon.",
        "The capital of Alpha is Paris today.",
        "The capital of Alpha is Paris because the guide says so.",
        "The capital of Alpha is Paris Because we checked.",
        "The capital of Alpha is Paris and Rome is the capital of Beta.",
        "The capital of Alpha is Paris and The capital of Beta is Rome.",
    ):
        assert _run_s(ev_ap, "Paris", cal_r, cal_p=leak) is False
        assert _run_s(ev_ap, "Paris", cal_r, cal_p="Answer carefully.", cal_ans=leak) is False
    assert (
        _run_s(ev_ap, "Paris", cal_r, cal_p="The capital of Alpha is", cal_ans="Paris according to the map.") is False
    )
    assert _run_s(ev_ap, "Paris", cal_r, cal_p="The capital of Alpha is Paris", cal_ans="today.") is False

    # R17-04: Clean multi-word coordinated proper-name controls ALL pass!
    for short_v, full_v in (
        ("New York", "New York City"),
        ("Trinidad", "Trinidad and Tobago"),
        ("Antigua", "Antigua and Barbuda"),
        ("Bosnia", "Bosnia and Herzegovina"),
        ("Rio", "Rio de Janeiro"),
        ("United States", "United States of America"),
    ):
        assert (
            _run_s(
                f"Context: The capital of Alpha is {short_v}. Question: What?",
                short_v,
                cal_u,
                cal_p=f"Context: The capital of Alpha is {full_v}. Question: What?",
            )
            is True
        )

    # R17-05: Strict O(N) Aho-Corasick scaling on shared final token "English" & repeated intra-token ZWSP!
    ac_nested = _build_ac_v80({"the capital of alpha is paris", "of alpha is paris"})
    assert _scan_ac_v80(ac_nested, "xthe capital of alpha is paris", {30}, set()) is True
    assert _scan_ac_v80(ac_nested, "xthe capital of alpha is paris", {29}, set()) is False
    t_eng: list[float] = []
    for n_sz in (256, 2048):
        ev_n = [
            UpscalingItemV80(
                f"e_{i}",
                f"ge_{i}",
                "world",
                "world_controls",
                f"Context: The language of Country{i} is English. Question: Lang?",
                "English",
                "relevant_fact",
            )
            for i in range(n_sz)
        ]
        cal_n = [
            UpscalingItemV80(
                f"c_{i}", f"gc_{i}", "reasoning", "ds_r", f"What is the language of Other{i}? English", "English"
            )
            for i in range(n_sz)
        ]
        sp_n = {
            "calibration": cal_n,
            "validation": [UpscalingItemV80("v0", "gv0", "reasoning", "ds_r", "V", "A")],
            "evaluation": ev_n,
        }
        gs_n = {k: {x.group_id for x in v} for k, v in sp_n.items()}
        t0 = time.perf_counter()
        assert _verify_split_disjointness_v80(sp_n, gs_n) is True
        t_eng.append(max(1e-6, time.perf_counter() - t0))
    assert t_eng[1] < 8.0 and (t_eng[1] / t_eng[0]) < 18.0
    t_zw: list[float] = []
    for k_zw in (2000, 8000):
        txt_zw = "Context: " + ("a\u200b" * k_zw) + "b Question: What?"
        t0 = time.perf_counter()
        _ = _prompt_boundary_index_v80(txt_zw, split_cf=False)
        t_zw.append(max(1e-6, time.perf_counter() - t0))
    assert t_zw[1] < 0.5 and (t_zw[1] / t_zw[0]) < 10.0

    # --- R17-06 Survivor #2 killer (ledger_admission.py omitted-head fallback cap 48 vs d_model) ---
    kw_oh = dict(
        resident_weights_bytes=16384, d_model=128, d_ff=256, n_cal_rows=32, n_layers_cached=2, batch_size=1, seq_len=512
    )
    assert (
        check_l4_memory_admission_v80(n_heads=None, **kw_oh).estimated_peak_bytes
        == check_l4_memory_admission_v80(n_heads=128, **kw_oh).estimated_peak_bytes
    )
    adm_oh_7b = check_l4_memory_admission_v80(
        resident_weights_bytes=512_000_000,
        d_model=3584,
        d_ff=6144,
        n_cal_rows=64,
        n_eval_rows=1024,
        n_layers_cached=2,
        n_atoms=2,
        vocab_tile=16,
        batch_size=1,
        seq_len=4096,
        n_heads=None,
        c2_lag_width=2,
        elem_bytes=2,
    )
    assert (not adm_oh_7b.admitted) and adm_oh_7b.estimated_peak_bytes > 23_731_521_536

    # --- R17-06 Survivor #3 killer (solvers.py accumulated pen_gain_u across layers vs final-layer only) ---
    x_l0, y_l0 = _t([[1.0], [0.0]]), _t([[2.0, 0.0], [0.0, 0.0]])
    x_l1, y_l1 = _t([[0.0], [1.0]]), _t([[0.0, 0.0], [0.0, 2.0]])
    for obj_s in ("penalized", "raw"):
        c1_s = fit_shared_dictionary_c1_v80(
            [x_l0, x_l1], [y_l0, y_l1], rank=2, lambda_scale=1e-6, objective=obj_s, use_cuda_graph=False
        )
        assert bool(c1_s["ok"].item())
        exp_pen = 8.0 / (1.0 + 1e-6)
        exp_raw = 8.0 * (2.0 / (1.0 + 1e-6) - 1.0 / ((1.0 + 1e-6) ** 2))
        assert abs(float(c1_s["penalized_gain"].item()) - exp_pen) < 1e-9
        assert abs(float(c1_s["raw_gain"].item()) - exp_raw) < 1e-9
        assert abs(float(c1_s["shared_gain"].item()) - (exp_raw if obj_s == "raw" else exp_pen)) < 1e-9

    # --- R17-06 Survivor #4 killer (eigh_f64.py eig_res <= residual_tol vs orth_tol) ---
    g_e4 = torch.Generator().manual_seed(7)
    m_e4 = torch.randn((8, 8), generator=g_e4, dtype=torch.float64)
    s_e4 = 0.5 * (m_e4 + m_e4.T)
    _, _, ok_strict, res_e4, orth_e4 = full_eigh_f64_v80(s_e4, n_sweeps=3, residual_tol=1e-4, orth_tol=1e-1)
    assert 1e-4 < float(res_e4.item()) < 1e-1 and float(orth_e4.item()) < 1e-10 and (not bool(ok_strict.item()))
    _, _, ok_loose, _, _ = full_eigh_f64_v80(s_e4, n_sweeps=3, residual_tol=1e-1, orth_tol=1e-1)
    assert bool(ok_loose.item()) is True
