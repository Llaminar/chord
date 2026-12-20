# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Core unit tests for ``chord_v80.adaptive_retrieval`` (config, numerics, tree, scoring, prefill, oracle, probes)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from tests._adaptive_retrieval_selftest import run_synthetic_smoke_v80

from chord_v80.adaptive_retrieval import (
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    adaptive_best_first_diagnostic_oracle_v80,
    adaptive_dyadic_attention_v80,
    build_adaptive_envelope_tree_v80,
    compute_adaptive_tree_layout_v80,
    compute_doc_runs_device_v80,
    compute_exact_p95_from_histogram_v80,
    generate_multidepth_distractor_probes_v80,
    score_complete_answer_v80,
    stable_select_topw_device_v80,
)
from chord_v80.adaptive_retrieval.config import (
    _import_eval_suite_v73,
    _is_fake_mode_active,
    _validate_bool_strict,
    _validate_int_strict,
    _validate_seed_strict,
)
from chord_v80.adaptive_retrieval.numerics import (
    _build_default_dir_bank_device,
    _lookup_doc_run_provenance,
    _rotary_pair_norms_ub,
    _safe_l2_norm_ub,
    _validate_layout_coverage_v80,
    _validate_qkv_shapes,
)


class _ByteTokenizer:
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [int(b) + 1 for b in text.encode("utf-8")]}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = [int(i) - 1 for i in ids if (not skip_special_tokens or int(i) != 0) and 1 <= int(i) <= 256]
        return bytes(raw).decode("utf-8", errors="replace")


def test_smoke_and_eval_suite_loader() -> None:
    assert _is_fake_mode_active() is False
    ev = _import_eval_suite_v73()
    assert hasattr(ev, "build_provenance_metadata")
    sm = run_synthetic_smoke_v80()
    assert sm["synthetic_verification_only"] is True
    assert sm["arm_results"]["adaptive_envelope"]["synthetic_needle_recall_pct"] == 100.0


def test_config_and_validator_branches() -> None:
    with pytest.raises(ValueError):
        _validate_int_strict(True, "x")
    with pytest.raises(ValueError):
        _validate_int_strict(1.5, "x")
    with pytest.raises(ValueError):
        _validate_int_strict(-1, "x", min_val=0)
    with pytest.raises(ValueError):
        _validate_int_strict(10, "x", max_val=5)
    with pytest.raises(ValueError):
        _validate_bool_strict(1, "flag")
    assert _validate_seed_strict(7) == 7
    with pytest.raises(ValueError):
        AdaptiveDyadicConfigV80(rotary_dim=3)
    with pytest.raises(ValueError):
        AdaptiveDyadicConfigV80(envelope_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdaptiveDyadicConfigV80(rope_layout="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdaptiveDyadicConfigV80(routing_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdaptiveDyadicConfigV80(routing_mode="adaptive_envelope", extra_page_budget=2, beam_width=0)
    with pytest.raises(ValueError):
        AdaptiveDyadicConfigV80(routing_mode="fixed_dyadic_k9", page_size=8, num_dir_inv=4, num_dir_full=4)

    cfg = AdaptiveDyadicConfigV80(extra_page_budget=0, beam_width=2)
    assert cfg.level_quota(0) == 0 and cfg.level_quota(1) == 0
    assert len(cfg.policy_hash({"tag": "unit"})) == 64

    with pytest.raises(ValueError):
        compute_adaptive_tree_layout_v80(1 << 20, AdaptiveDyadicConfigV80(max_levels=1, page_size=2, window_size=1))

    assert compute_exact_p95_from_histogram_v80(torch.zeros((4,), dtype=torch.int64)) == 0.0
    assert compute_exact_p95_from_histogram_v80(torch.tensor([0, 0, 0, 10], dtype=torch.int64)) == 3.0
    with pytest.raises(ValueError):
        compute_exact_p95_from_histogram_v80(torch.zeros((2, 2), dtype=torch.int64))
    with pytest.raises(ValueError):
        compute_exact_p95_from_histogram_v80(torch.zeros((4,), dtype=torch.float32))
    with pytest.raises(ValueError):
        compute_exact_p95_from_histogram_v80(torch.tensor([1, -1], dtype=torch.int64))


def test_qkv_shape_doc_runs_layout_and_norms() -> None:
    dev = torch.device("cpu")
    q = torch.randn((1, 8, 2, 4), device=dev)
    k = torch.randn((1, 8, 1, 4), device=dev)
    v = torch.randn((1, 8, 1, 4), device=dev)

    for args in (
        (q[0], k, v, None, None),
        (q.to(torch.int64), k, v, None, None),
        (torch.randn((2, 8, 2, 4)), k, v, None, None),
        (torch.randn((1, 7, 2, 4)), k, v, None, None),
        (q, k, torch.randn((1, 8, 2, 4)), None, None),
        (torch.randn((1, 8, 3, 4)), torch.randn((1, 8, 2, 4)), torch.randn((1, 8, 2, 4)), None, None),
        (q, torch.randn((1, 8, 1, 6)), v, None, None),
        (torch.empty((1, 8, 2, 0)), torch.empty((1, 8, 1, 0)), torch.empty((1, 8, 1, 0)), None, None),
        (
            torch.randn((1, 8, 2, 3)),
            torch.randn((1, 8, 1, 3)),
            torch.randn((1, 8, 1, 3)),
            None,
            AdaptiveDyadicConfigV80(rotary_dim=4, envelope_mode="box_ball_pair"),
        ),
        (q, k, v, torch.zeros((2, 8), dtype=torch.int64), None),
        (q, k, v, torch.zeros((1, 8), dtype=torch.bool), None),
    ):
        with pytest.raises(ValueError):
            _validate_qkv_shapes(*args)

    s0, e0 = compute_doc_runs_device_v80(1, 0, dev)
    assert s0.shape == (1, 0) and e0.shape == (1, 0)
    s0d, _ = compute_doc_runs_device_v80(1, 0, dev, torch.empty((1, 0), dtype=torch.int64))
    assert _lookup_doc_run_provenance(s0d) is not None
    s1, e1 = compute_doc_runs_device_v80(1, 1, dev, torch.zeros((1, 1), dtype=torch.int64))
    assert int(s1[0, 0].item()) == 0 and int(e1[0, 0].item()) == 1
    assert _lookup_doc_run_provenance(torch.zeros((1, 1), dtype=torch.int64)) is None

    cfg = AdaptiveDyadicConfigV80(sink_tokens=2, window_size=4, page_size=4, beam_width=1, extra_page_budget=1)
    lay = compute_adaptive_tree_layout_v80(32, cfg)
    _validate_layout_coverage_v80(lay, 32, cfg)
    for bad_lay in (
        replace(lay, seqlen=16),
        replace(lay, n_levels=0),
        replace(lay, total_slots=0),
        replace(lay, level_widths=()),
        replace(lay, level_widths=(999,) + lay.level_widths[1:]),
        replace(lay, level_caps=(-1,) + lay.level_caps[1:]),
        replace(lay, level_offsets=(1,) + lay.level_offsets[1:]),
        replace(lay, level_caps=(0,) + lay.level_caps[1:], total_slots=lay.total_slots),
        replace(lay, level_quotas=(999,) + lay.level_quotas[1:]),
        AdaptiveTreeLayoutV80(
            seqlen=64,
            n_levels=lay.n_levels + 1,
            level_widths=lay.level_widths + (cfg.page_size << lay.n_levels,),
            level_caps=lay.level_caps + (1,),
            level_offsets=lay.level_offsets + (lay.total_slots,),
            level_quotas=lay.level_quotas + (-1,),
            total_slots=lay.total_slots + 1,
        ),
        replace(lay, total_slots=lay.total_slots + 1),
    ):
        with pytest.raises(ValueError):
            _validate_layout_coverage_v80(bad_lay, 32, cfg)

    x = torch.tensor([[0.0, 0.0, 3.0, 4.0], [float("nan"), 1.0, 2.0, 3.0]], dtype=torch.float32)
    ub = _safe_l2_norm_ub(x)
    assert math.isfinite(float(ub[0].item())) and not math.isfinite(float(ub[1].item()))
    assert _rotary_pair_norms_ub(x.to(torch.bfloat16), 4, "interleaved").shape == (2, 2)
    assert _build_default_dir_bank_device(
        2, 8, AdaptiveDyadicConfigV80(num_dir_inv=0, num_dir_full=0), dev, torch.float32
    ).shape == (2, 0, 8)
    assert _build_default_dir_bank_device(
        2, 16, AdaptiveDyadicConfigV80(num_dir_inv=2, num_dir_full=2, rotary_dim=8), dev, torch.float32
    ).shape == (2, 4, 16)


def test_tree_prefill_baselines_and_validation() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(17)
    # T=0 across all routing modes
    for mode in ("dense_exact", "fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9", "adaptive_envelope"):
        cfg0 = AdaptiveDyadicConfigV80(
            sink_tokens=2,
            window_size=4,
            page_size=16,
            beam_width=1,
            extra_page_budget=1 if mode == "adaptive_envelope" else 0,
            routing_mode=mode,  # type: ignore[arg-type]
        )
        o0, st0 = adaptive_dyadic_attention_v80(
            torch.empty((1, 0, 2, 8)), torch.empty((1, 0, 1, 8)), torch.empty((1, 0, 1, 8)), cfg0
        )
        assert o0.shape == (1, 0, 2, 8) and st0.opened_pages.shape == (1, 2, 0)

    # All envelope modes + rope layouts + key_valid_mask + packed docs + threshold prune + compute_certificates=False
    q = torch.randn((1, 64, 4, 8), dtype=torch.float64)
    k = torch.randn((1, 64, 2, 8), dtype=torch.float64)
    v = torch.randn((1, 64, 2, 8), dtype=torch.float64)
    doc_ids = torch.cat([torch.zeros((1, 32), dtype=torch.int64), torch.ones((1, 32), dtype=torch.int64)], dim=1)
    km = torch.ones((1, 64), dtype=torch.bool)
    km[0, 5] = False
    km[0, 38] = False

    ss, se = compute_doc_runs_device_v80(1, 64, dev, doc_ids)
    for emode in ("box", "box_ball", "box_ball_pair"):
        for rlay in ("split_half", "interleaved"):
            cfg = AdaptiveDyadicConfigV80(
                sink_tokens=2,
                window_size=8,
                page_size=4,
                beam_width=2,
                extra_page_budget=3,
                envelope_mode=emode,  # type: ignore[arg-type]
                rope_layout=rlay,  # type: ignore[arg-type]
                rotary_dim=4,
                use_safe_threshold_prune=(emode == "box_ball_pair"),
                compute_certificates=(emode != "box"),
            )
            tr = build_adaptive_envelope_tree_v80(k, v, ss, se, cfg, key_valid_mask=km)
            o, st = adaptive_dyadic_attention_v80(q, k, v, cfg, doc_ids=doc_ids, tree=tr, key_valid_mask=km)
            assert o.shape == q.shape and st.opened_pages.shape == (1, 4, 64)
            if not cfg.compute_certificates:
                assert not st.argmax_certified.any().item()

    # Full-open adaptive == dense exact parity (with nonfinite masked-out token check)
    k_nf = k.clone()
    v_nf = v.clone()
    k_nf[0, 5] = float("nan")
    v_nf[0, 38] = float("inf")
    cfg_dense = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=8, page_size=4, extra_page_budget=0, routing_mode="dense_exact"
    )
    cfg_full = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=8, page_size=4, beam_width=2, extra_page_budget=20, rotary_dim=4
    )
    od, _ = adaptive_dyadic_attention_v80(q, k_nf, v_nf, cfg_dense, doc_ids=doc_ids, key_valid_mask=km)
    oa, _ = adaptive_dyadic_attention_v80(q, k_nf, v_nf, cfg_full, doc_ids=doc_ids, key_valid_mask=km)
    assert float((od - oa).abs().amax().item()) < 1e-12

    # External tree validation rejections (mutated k, wrong dtype, wrong doc_ids, wrong key_valid_mask, wrong config,
    # inference_mode)
    cfg_v = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=8, page_size=4, beam_width=1, extra_page_budget=2, rotary_dim=4
    )
    ss_u, se_u = compute_doc_runs_device_v80(1, 64, dev)
    tr_v = build_adaptive_envelope_tree_v80(k, v, ss_u, se_u, cfg_v)
    with pytest.raises(ValueError):
        adaptive_dyadic_attention_v80(q, k, v, replace(cfg_v, window_size=12), tree=tr_v)
    with pytest.raises(ValueError):
        adaptive_dyadic_attention_v80(q.float(), k.float(), v.float(), cfg_v, tree=tr_v)
    with pytest.raises(ValueError):
        adaptive_dyadic_attention_v80(q, k, v, cfg_v, doc_ids=doc_ids, tree=tr_v)
    with pytest.raises(ValueError):
        adaptive_dyadic_attention_v80(q, k, v, cfg_v, tree=tr_v, key_valid_mask=km)
    k_mut = k.clone()
    tr_mut = build_adaptive_envelope_tree_v80(k_mut, v, ss_u, se_u, cfg_v)
    k_mut.add_(1.0)
    with pytest.raises(ValueError):
        adaptive_dyadic_attention_v80(q, k_mut, v, cfg_v, tree=tr_mut)
    with torch.inference_mode():
        k_inf = k.clone()
        v_inf = v.clone()
        s_i, e_i = compute_doc_runs_device_v80(1, 64, dev)
        tr_inf = build_adaptive_envelope_tree_v80(k_inf, v_inf, s_i, e_i, cfg_v)
        with pytest.raises(ValueError):
            adaptive_dyadic_attention_v80(q.clone(), k_inf, v_inf, cfg_v, tree=tr_inf)

    # Fixed/beam baselines with B=2, packed docs, key_valid_mask, BF16
    for arm in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
        cfg_b = AdaptiveDyadicConfigV80(
            sink_tokens=2,
            window_size=8,
            page_size=16,
            beam_width=2,
            extra_page_budget=0,
            rotary_dim=4,
            routing_mode=arm,  # type: ignore[arg-type]
        )
        ob, stb = adaptive_dyadic_attention_v80(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), cfg_b, doc_ids=doc_ids, key_valid_mask=km
        )
        assert ob.shape == q.shape and stb.opened_pages.shape == (1, 4, 64)

    # stable_select_topw w_k == 0
    s_keep, s_idx, s_val = stable_select_topw_device_v80(
        torch.tensor([[[[1.0, 2.0]]]]),
        torch.tensor([[[[0, 1]]]], dtype=torch.int64),
        torch.tensor([[[[True, True]]]]),
        0,
    )
    assert s_keep.shape[-1] == 2 and s_idx.shape[-1] == 0 and s_val.shape[-1] == 0


def test_oracle_and_probes_comprehensive() -> None:
    torch.manual_seed(5)
    q1 = torch.randn((8,), dtype=torch.float64)
    k1 = torch.randn((48, 8), dtype=torch.float64)
    v1 = torch.randn((48, 8), dtype=torch.float64)
    for emode in ("box", "box_ball", "box_ball_pair"):
        cfg_or = AdaptiveDyadicConfigV80(
            sink_tokens=2,
            window_size=4,
            page_size=4,
            beam_width=1,
            extra_page_budget=1,
            envelope_mode=emode,
            rotary_dim=4,  # type: ignore[arg-type]
        )
        r_small = adaptive_best_first_diagnostic_oracle_v80(q1, k1[:4], v1[:4], cfg_or)
        assert r_small["exact_argmax_recovered"] is True
        r_full = adaptive_best_first_diagnostic_oracle_v80(q1, k1, v1, cfg_or)
        assert r_full["exact_argmax_recovered"] is True

    # Nonfinite key in oracle
    k_nan = k1.clone()
    k_nan[10, 0] = float("nan")
    r_nan = adaptive_best_first_diagnostic_oracle_v80(
        q1, k_nan, v1, AdaptiveDyadicConfigV80(sink_tokens=2, window_size=4, page_size=4, rotary_dim=4)
    )
    assert r_nan["inputs_finite"] is False

    # Strict scorer & token-exact probes + char probes
    assert score_complete_answer_v80("  004821.", "004821") == (True, True)
    assert score_complete_answer_v80("  004821. extra", "004821") == (False, True)
    assert score_complete_answer_v80("004821", "004821", require_period_delimiter=False) == (True, True)
    assert score_complete_answer_v80("004821", "004821", require_period_delimiter=True)[0] is False
    assert score_complete_answer_v80("bad", "004821", generated_token_ids=[], expected_first_token_id=9) == (
        False,
        False,
    )
    assert score_complete_answer_v80("004821.", "004821", generated_token_ids=[5, 6], expected_first_token_id=5) == (
        True,
        True,
    )
    assert score_complete_answer_v80("004821.", "004821", generated_token_ids=[9, 6], expected_first_token_id=5) == (
        True,
        False,
    )

    tok = _ByteTokenizer()
    p_tok = generate_multidepth_distractor_probes_v80(
        context_lengths=(400,),
        depths=(0.05, 0.5, 0.95),
        decoy_counts=(0, 1, 2),
        trials_per_cell=1,
        tokenizer=tok,
        page_size=16,
    )
    assert len(p_tok) == 9
    for pr in p_tok:
        assert pr.prompt_token_ids is not None and len(pr.prompt_token_ids) == 400
    p_chr = generate_multidepth_distractor_probes_v80(
        context_lengths=(256,), depths=(0.25,), decoy_counts=(2,), trials_per_cell=1
    )
    assert len(p_chr) == 1 and p_chr[0].prompt_token_ids is None

    for bad_kw in (
        {"context_lengths": ()},
        {"depths": ()},
        {"depths": (1.5,)},
        {"decoy_counts": ()},
        {"decoy_counts": (999999,)},
        {"context_lengths": (16,), "decoy_counts": (4,), "tokenizer": tok},
    ):
        with pytest.raises(ValueError):
            generate_multidepth_distractor_probes_v80(**bad_kw)  # type: ignore[arg-type]
