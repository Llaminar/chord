# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for incremental decode cache, carry-chain closure, and all 5 decode arms."""

from __future__ import annotations

import pytest
import torch

from chord_v80.adaptive_retrieval import (
    AdaptiveDyadicConfigV80,
    AdaptiveDyadicDecodeCacheV80,
    adaptive_dyadic_attention_v80,
)


@pytest.mark.parametrize(
    "arm",
    ["dense_exact", "fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9", "adaptive_envelope"],
)
def test_incremental_decode_matches_prefill_all_5_arms(arm: str) -> None:
    torch.manual_seed(123)
    dev = torch.device("cpu")
    bsz, t_tot, h_q, h_kv, d_k = 2, 72, 4, 2, 8
    t_pre = 40
    cfg = AdaptiveDyadicConfigV80(
        sink_tokens=2,
        window_size=8,
        page_size=16,
        beam_width=2,
        extra_page_budget=3 if arm == "adaptive_envelope" else 0,
        envelope_mode="box_ball_pair",
        rotary_dim=4,
        routing_mode=arm,  # type: ignore[arg-type]
    )
    q = torch.randn((bsz, t_tot, h_q, d_k), dtype=torch.float64, device=dev)
    k = torch.randn((bsz, t_tot, h_kv, d_k), dtype=torch.float64, device=dev)
    v = torch.randn((bsz, t_tot, h_kv, d_k), dtype=torch.float64, device=dev)
    doc_ids = torch.zeros((bsz, t_tot), dtype=torch.int64, device=dev)
    doc_ids[0, 36:] = 1
    doc_ids[1, 48:] = 1
    km = torch.ones((bsz, t_tot), dtype=torch.bool, device=dev)
    km[0, 6] = False
    km[1, 52] = False

    o_ref, _ = adaptive_dyadic_attention_v80(q, k, v, cfg, doc_ids=doc_ids, key_valid_mask=km)

    cache = AdaptiveDyadicDecodeCacheV80(bsz, t_tot + 8, h_q, h_kv, d_k, d_k, cfg, device=dev, dtype=torch.float64)
    o_pre, _ = cache.prefill_init(
        q[:, :t_pre], k[:, :t_pre], v[:, :t_pre], doc_ids=doc_ids[:, :t_pre], key_valid_mask=km[:, :t_pre]
    )
    assert float((o_pre - o_ref[:, :t_pre]).abs().amax().item()) < 1e-11
    for t in range(t_pre, t_tot):
        ot, st = cache.decode_step(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], doc_id=doc_ids[:, t], key_valid=km[:, t]
        )
        assert float((ot - o_ref[:, t : t + 1]).abs().amax().item()) < 1e-11
        assert st.opened_pages.shape == (bsz, h_q, 1)
    assert cache.total_closures >= 0


def test_decode_cache_edge_modes_and_validations() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(9)
    # Multi-level carry chain (page_size=4 triggers levels 0, 1, 2!) across box, box_ball, interleaved, and threshold
    # prune
    for emode, rlay, prune in (
        ("box", "split_half", False),
        ("box_ball", "interleaved", False),
        ("box_ball_pair", "interleaved", True),
        ("box_ball_pair", "split_half", False),
    ):
        cfg = AdaptiveDyadicConfigV80(
            sink_tokens=2,
            window_size=4,
            page_size=4,
            beam_width=1,
            extra_page_budget=2,
            envelope_mode=emode,  # type: ignore[arg-type]
            rope_layout=rlay,  # type: ignore[arg-type]
            rotary_dim=4,
            use_safe_threshold_prune=prune,
            compute_certificates=(emode != "box"),
        )
        q = torch.randn((1, 40, 2, 8), dtype=torch.float32, device=dev)
        k = torch.randn((1, 40, 1, 8), dtype=torch.float32, device=dev)
        v = torch.randn((1, 40, 1, 8), dtype=torch.float32, device=dev)
        cache = AdaptiveDyadicDecodeCacheV80(1, 48, 2, 1, 8, 8, cfg, device=dev, dtype=torch.float32)
        # Direct decode_step from empty cache (cur_len == 0) + multi-level closures
        for t in range(40):
            ot, st = cache.decode_step(q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1])
            assert ot.shape == (1, 1, 2, 8) and st.opened_pages.shape == (1, 2, 1)
        assert cache.total_closures > 0

    # Fixed/beam carry chain at multi-level (page_size=16, T=80 -> level 0 + level 1 + level 2 closures)
    for arm in ("fixed_dyadic_k1", "beam_mean_k9"):
        cfg_f = AdaptiveDyadicConfigV80(
            sink_tokens=2,
            window_size=4,
            page_size=16,
            beam_width=2,
            extra_page_budget=0,
            rotary_dim=4,
            routing_mode=arm,  # type: ignore[arg-type]
        )
        qf = torch.randn((1, 80, 2, 8), dtype=torch.float32, device=dev)
        kf = torch.randn((1, 80, 1, 8), dtype=torch.float32, device=dev)
        vf = torch.randn((1, 80, 1, 8), dtype=torch.float32, device=dev)
        cf = AdaptiveDyadicDecodeCacheV80(1, 96, 2, 1, 8, 8, cfg_f, device=dev, dtype=torch.float32)
        cf.prefill_init(qf[:, :20], kf[:, :20], vf[:, :20])
        for t in range(20, 80):
            ot, _ = cf.decode_step(qf[:, t : t + 1], kf[:, t : t + 1], vf[:, t : t + 1])
            assert ot.shape == (1, 1, 2, 8)

    # Validation / error branches on DecodeCache
    cfg_ok = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=4, page_size=4, beam_width=1, extra_page_budget=1, rotary_dim=4
    )
    with pytest.raises(ValueError):
        AdaptiveDyadicDecodeCacheV80(1, 16, 3, 2, 8, 8, cfg_ok, device=dev, dtype=torch.float32)
    with pytest.raises(ValueError):
        AdaptiveDyadicDecodeCacheV80(1, 16, 2, 1, 3, 3, cfg_ok, device=dev, dtype=torch.float32)
    with pytest.raises(ValueError):
        AdaptiveDyadicDecodeCacheV80(1, 16, 2, 1, 8, 8, cfg_ok, device=dev, dtype=torch.int64)

    c_err = AdaptiveDyadicDecodeCacheV80(1, 8, 2, 1, 8, 8, cfg_ok, device=dev, dtype=torch.float32)
    with pytest.raises(ValueError):
        c_err.prefill_init(torch.randn((1, 10, 2, 8)), torch.randn((1, 10, 1, 8)), torch.randn((1, 10, 1, 8)))
    with pytest.raises(ValueError):
        c_err.prefill_init(
            torch.randn((1, 4, 2, 8), dtype=torch.float64), torch.randn((1, 4, 1, 8)), torch.randn((1, 4, 1, 8))
        )
    with pytest.raises(ValueError):
        c_err.prefill_init(torch.randn((2, 4, 2, 8)), torch.randn((2, 4, 1, 8)), torch.randn((2, 4, 1, 8)))
    with pytest.raises(ValueError):
        c_err.prefill_init(
            torch.randn((1, 4, 2, 8)),
            torch.randn((1, 4, 1, 8)),
            torch.randn((1, 4, 1, 8)),
            key_valid_mask=torch.ones((1, 4), dtype=torch.int64),
        )
    c_err.prefill_init(torch.randn((1, 8, 2, 8)), torch.randn((1, 8, 1, 8)), torch.randn((1, 8, 1, 8)))
    with pytest.raises(ValueError):
        c_err.decode_step(torch.randn((1, 1, 2, 8)), torch.randn((1, 1, 1, 8)), torch.randn((1, 1, 1, 8)))
    # Bad doc_id / key_valid dtype/shape on decode_step
    c_err2 = AdaptiveDyadicDecodeCacheV80(1, 16, 2, 1, 8, 8, cfg_ok, device=dev, dtype=torch.float32)
    with pytest.raises(ValueError):
        c_err2.decode_step(torch.randn((1, 2, 2, 8)), torch.randn((1, 2, 1, 8)), torch.randn((1, 2, 1, 8)))
    with pytest.raises(ValueError):
        c_err2.decode_step(
            torch.randn((1, 1, 2, 8)),
            torch.randn((1, 1, 1, 8)),
            torch.randn((1, 1, 1, 8)),
            doc_id=torch.ones((1,), dtype=torch.bool),
        )
    with pytest.raises(ValueError):
        c_err2.decode_step(
            torch.randn((1, 1, 2, 8)),
            torch.randn((1, 1, 1, 8)),
            torch.randn((1, 1, 1, 8)),
            key_valid=torch.ones((1,), dtype=torch.int64),
        )
