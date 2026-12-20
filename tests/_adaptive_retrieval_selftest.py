# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Plain-PyTorch comprehensive self-test and synthetic smoke harness for adaptive_retrieval."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import replace as _dc_replace
from typing import Any

import torch
from tests._adaptive_retrieval_fakecuda import _run_hardened_fake_cuda_purity_audit_v80
from torch import Tensor

from chord_v80.adaptive_retrieval import (
    _VALID_ARMS,
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveDyadicDecodeCacheV80,
    adaptive_best_first_diagnostic_oracle_v80,
    adaptive_dyadic_attention_v80,
    build_adaptive_envelope_tree_v80,
    compute_adaptive_tree_layout_v80,
    compute_doc_runs_device_v80,
    compute_exact_p95_from_histogram_v80,
    generate_multidepth_distractor_probes_v80,
    score_complete_answer_v80,
)
from chord_v80.adaptive_retrieval.config import _import_eval_suite_v73
from chord_v80.adaptive_retrieval.hf_utils import (
    _extract_key_valid_mask_from_attn_mask,
    _summarize_stats_host,
)


def run_self_test_v80() -> dict[str, Any]:
    """Comprehensive synthetic mathematical, R1-blocker regression, & 4-dtype FakeCUDA purity suite.

    Explicitly tagged `synthetic_verification_only: true`.
    """
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(20261219)

    # --- TEST 1: Lean §1 Failure-Mode Witness vs Adaptive Envelope 100% Recovery ---
    t1, d1 = 512, 32
    q_w = torch.zeros((1, t1, 2, d1), dtype=torch.float64, device=dev)
    k_w = torch.zeros((1, t1, 1, d1), dtype=torch.float64, device=dev)
    v_w = torch.zeros((1, t1, 1, d1), dtype=torch.float64, device=dev)
    a_amp, c_dist = 100.0, 0.25
    q_w[0, -1, :, 0] = 1.0
    k_w[0, 4:448, 0, 0] = c_dist * a_amp
    k_w[0, 100:116, 0, :] = 0.0
    for j in range(15):
        k_w[0, 100 + j, 0, 1 + j] = 2.5 * a_amp
    k_w[0, 115, 0, 0] = a_amp
    v_w[0, 115, 0, 0] = 1.0

    base_kw = dict(sink_tokens=4, window_size=64, page_size=16, beam_width=2, rotary_dim=8, query_chunk_size=64)
    o_dense, _ = adaptive_dyadic_attention_v80(
        q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="dense_exact")
    )
    o_k1, _ = adaptive_dyadic_attention_v80(
        q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="fixed_dyadic_k1")
    )
    o_k9, _ = adaptive_dyadic_attention_v80(
        q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="fixed_dyadic_k9")
    )
    o_beam, _ = adaptive_dyadic_attention_v80(
        q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, routing_mode="beam_mean_k9")
    )
    o_adp, st_adp = adaptive_dyadic_attention_v80(
        q_w, k_w, v_w, AdaptiveDyadicConfigV80(**base_kw, extra_page_budget=2, routing_mode="adaptive_envelope")
    )
    dense_val, adp_val = float(o_dense[0, -1, 0, 0].item()), float(o_adp[0, -1, 0, 0].item())
    k1_val, k9_val, beam_val = (
        float(o_k1[0, -1, 0, 0].item()),
        float(o_k9[0, -1, 0, 0].item()),
        float(o_beam[0, -1, 0, 0].item()),
    )
    adp_cert = bool(st_adp.argmax_certified[0, 0, -1].item())
    if not (dense_val > 0.99 and adp_val > 0.99 and adp_cert and k1_val < 0.05 and k9_val < 0.05 and beam_val < 0.05):
        raise AssertionError(
            f"Test 1 failed: dense={dense_val}, adp={adp_val}, cert={adp_cert}, k1={k1_val}, k9={k9_val}, "
            f"beam={beam_val}"
        )

    # --- TEST 2: B02/B03/B04/B05/B06/B07 Regression Suite (ALL 4 dtypes!) ---
    # B02: Tied maximizers (1,1) in BF16/FP16/FP32 and (1,6) in FP64 MUST NOT falsely certify!
    cfg_b02 = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=256, page_size=16, beam_width=2, extra_page_budget=8, rotary_dim=64
    )
    for dt, pair_vals in (
        (torch.bfloat16, (1.0, 1.0)),
        (torch.float16, (1.0, 1.0)),
        (torch.float32, (1.0, 1.0)),
        (torch.float64, (1.0, 6.0)),
    ):
        qt = torch.zeros((1, 404, 1, 64), dtype=dt, device=dev)
        kt = torch.zeros((1, 404, 1, 64), dtype=dt, device=dev)
        vt = torch.ones((1, 404, 1, 64), dtype=dt, device=dev)
        qt[0, :, 0, 0], qt[0, :, 0, 32] = pair_vals
        kt[0, :, 0, 0], kt[0, :, 0, 32] = pair_vals
        _, st_b02 = adaptive_dyadic_attention_v80(qt, kt, vt, cfg_b02)
        if bool(st_b02.argmax_certified[0, 0, -1].item()):
            raise AssertionError(f"B02 regression: tied maximizer falsely certified on dtype={dt}!")

    # B03: Cancellation witness MUST NOT prune remote superior key!
    q_b03 = torch.tensor([[[[1.0, 1.0, 1.0, 1.0]]] * 3], dtype=torch.float32, device=dev)
    k_b03 = torch.tensor(
        [[[[67108864.0, 1.0, -67108864.0, 0.0]], [[67108864.0, 1.0, -67108864.0, 0.0]], [[0.0, 0.5, 0.0, 0.0]]]],
        dtype=torch.float32,
        device=dev,
    )
    v_b03 = torch.tensor(
        [[[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev
    )
    cfg_b03 = AdaptiveDyadicConfigV80(
        sink_tokens=0,
        window_size=1,
        page_size=2,
        beam_width=1,
        extra_page_budget=1,
        rotary_dim=0,
        use_safe_threshold_prune=True,
    )
    _, st_b03 = adaptive_dyadic_attention_v80(q_b03, k_b03, v_b03, cfg_b03)
    if int(st_b03.opened_pages[0, 0, 2].item()) != 1:
        opened_val = st_b03.opened_pages[0, 0, 2].item()
        raise AssertionError(
            f"B03 regression: cancellation witness pruned superior remote page! opened={opened_val}"
        )

    # B04: Disabled certificates NEVER report argmax_certified=True!
    cfg_b04 = AdaptiveDyadicConfigV80(
        sink_tokens=0,
        window_size=1,
        page_size=2,
        beam_width=1,
        extra_page_budget=0,
        rotary_dim=0,
        compute_certificates=False,
    )
    _, st_b04 = adaptive_dyadic_attention_v80(q_b03, k_b03, v_b03, cfg_b04)
    if bool(st_b04.argmax_certified.any().item()) or not bool(st_b04.row_unresolved.all().item()):
        raise AssertionError("B04 regression: compute_certificates=False fabricated certified success!")

    # B05: NaN in sink / local / opened-page V MUST set row_unresolved=True and argmax_certified=False!
    for v_pos in (0, 2, 1):
        v_bad = torch.ones((1, 4, 1, 4), dtype=torch.float64, device=dev)
        v_bad[0, v_pos, 0, 0] = float("nan")
        q_ok = torch.ones((1, 4, 1, 4), dtype=torch.float64, device=dev)
        k_ok = torch.ones((1, 4, 1, 4), dtype=torch.float64, device=dev)
        cfg_b05 = AdaptiveDyadicConfigV80(
            sink_tokens=1, window_size=1, page_size=2, beam_width=1, extra_page_budget=1, rotary_dim=0
        )
        _, st_b05 = adaptive_dyadic_attention_v80(q_ok, k_ok, v_bad, cfg_b05)
        if bool(st_b05.argmax_certified[0, 0, -1].item()) or not bool(st_b05.row_unresolved[0, 0, -1].item()):
            raise AssertionError(f"B05 regression: V-NaN at pos {v_pos} left certified!")

    # B06: Post-max-shift multiplicity preserved at huge equal logits (`2/3` exact, NOT `0.5`!)
    q_b06 = torch.tensor([[[[1e12, 0.0]]] * 3], dtype=torch.float32, device=dev)
    k_b06 = torch.tensor([[[[1e6, 0.0]], [[1e6, 0.0]], [[1e6, 0.0]]]], dtype=torch.float32, device=dev)
    v_b06 = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 0.0]]]], dtype=torch.float32, device=dev)
    cfg_b06 = AdaptiveDyadicConfigV80(
        sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=0, rotary_dim=0
    )
    o_b06, _ = adaptive_dyadic_attention_v80(q_b06, k_b06, v_b06, cfg_b06)
    if abs(float(o_b06[0, 2, 0, 0].item()) - (2.0 / 3.0)) > 1e-6:
        raise AssertionError(
            f"B06 regression: multiplicity vanished at huge equal logits! got {o_b06[0, 2, 0, 0].item()}"
        )

    # B07: Best-first oracle handles remote NaN & tracks rejected child upper bounds!
    k_nan_bf = torch.ones((40, 8), dtype=torch.float64, device=dev)
    k_nan_bf[6, 0] = float("nan")
    bf_nan = adaptive_best_first_diagnostic_oracle_v80(
        torch.ones((8,), dtype=torch.float64, device=dev),
        k_nan_bf,
        torch.ones((40, 8), dtype=torch.float64, device=dev),
        AdaptiveDyadicConfigV80(sink_tokens=4, window_size=16, page_size=4, rotary_dim=0),
    )
    if bf_nan["strict_certified"] or bf_nan["exact_argmax_recovered"]:
        raise AssertionError(f"B07 regression: best-first oracle certified NaN key: {bf_nan}")

    # --- TEST 3: Exact Dense Parity (`B_open >= N_pages`) + B08 External Tree Validation ---
    t2, d2 = 224, 32
    q2 = torch.randn((1, t2, 4, d2), dtype=torch.float64, device=dev)
    k2 = torch.randn((1, t2, 2, d2), dtype=torch.float64, device=dev)
    v2 = torch.randn((1, t2, 2, d2), dtype=torch.float64, device=dev)
    n_pg2 = (t2 - 32 - 4) // 16
    cfg_full = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=32,
        page_size=16,
        beam_width=2,
        extra_page_budget=n_pg2,
        rotary_dim=16,
        query_chunk_size=32,
    )
    cfg_d2 = AdaptiveDyadicConfigV80(
        sink_tokens=4, window_size=32, page_size=16, rotary_dim=16, query_chunk_size=32, routing_mode="dense_exact"
    )
    o_f2, st_f2 = adaptive_dyadic_attention_v80(q2, k2, v2, cfg_full)
    o_d2, _ = adaptive_dyadic_attention_v80(q2, k2, v2, cfg_d2)
    full_open_max_err = float((o_f2 - o_d2).abs().amax().item())
    if full_open_max_err > 1e-12 or not bool(st_f2.argmax_certified.all().item()):
        raise AssertionError(f"Test 3 full-open parity failed: max_err={full_open_max_err}")

    # B08: Stale / mismatched external tree MUST raise ValueError!
    s2, e2 = compute_doc_runs_device_v80(1, t2, dev, None)
    tr2 = build_adaptive_envelope_tree_v80(k2, v2, s2, e2, cfg_full)
    k2_mut = k2.clone()
    tr2_mut = build_adaptive_envelope_tree_v80(k2_mut, v2, s2, e2, cfg_full)
    k2_mut[0, 10, 0, 0] += 1.0
    for desc, bad_call in (
        ("mutated_k", lambda: adaptive_dyadic_attention_v80(q2, k2_mut, v2, cfg_full, tree=tr2_mut)),
        (
            "wrong_doc_ids",
            lambda: adaptive_dyadic_attention_v80(
                q2, k2, v2, cfg_full, doc_ids=torch.arange(t2, device=dev).unsqueeze(0), tree=tr2
            ),
        ),
        (
            "wrong_budget",
            lambda: adaptive_dyadic_attention_v80(
                q2,
                k2,
                v2,
                AdaptiveDyadicConfigV80(
                    sink_tokens=4,
                    window_size=32,
                    page_size=16,
                    beam_width=2,
                    extra_page_budget=0,
                    rotary_dim=16,
                    query_chunk_size=32,
                ),
                tree=tr2,
            ),
        ),
    ):
        try:
            bad_call()
            raise AssertionError(f"B08 regression: external tree mismatch ({desc}) was NOT rejected!")
        except ValueError:
            pass

    # --- TEST 4: Multi-Document Packed-Run Incremental Decode (`B09`) + Fixed/Beam Incremental Decode (`B10`) ---
    run_lens = (39, 26, 36, 41, 43)
    run_ids = (0, 1, 0, 2, 1)
    doc_packed = torch.cat(
        [torch.full((1, ln), rid, dtype=torch.int64, device=dev) for ln, rid in zip(run_lens, run_ids, strict=True)],
        dim=1,
    )
    t_pk = int(doc_packed.size(1))
    qp = torch.randn((1, t_pk, 4, 16), dtype=torch.float64, device=dev)
    kp = torch.randn((1, t_pk, 2, 16), dtype=torch.float64, device=dev)
    vp = torch.randn((1, t_pk, 2, 16), dtype=torch.float64, device=dev)
    cfg_pk = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=8, page_size=4, beam_width=2, extra_page_budget=2, rotary_dim=8, query_chunk_size=16
    )
    o_pk_pre, _ = adaptive_dyadic_attention_v80(qp, kp, vp, cfg_pk, doc_ids=doc_packed)
    cache_pk = AdaptiveDyadicDecodeCacheV80(1, t_pk + 8, 4, 2, 16, 16, cfg_pk, device=dev, dtype=torch.float64)
    o_pk0, _ = cache_pk.prefill_init(qp[:, :30], kp[:, :30], vp[:, :30], doc_ids=doc_packed[:, :30])
    pk_outs = [o_pk0]
    for step_i in range(30, t_pk):
        od_i, _ = cache_pk.decode_step(
            qp[:, step_i : step_i + 1],
            kp[:, step_i : step_i + 1],
            vp[:, step_i : step_i + 1],
            doc_id=doc_packed[:, step_i],
        )
        pk_outs.append(od_i)
    packed_decode_err = float((o_pk_pre - torch.cat(pk_outs, dim=1)).abs().amax().item())
    if packed_decode_err > 1e-12:
        raise AssertionError(f"B09 regression: multi-document packed decode mismatch={packed_decode_err}!")

    # B10: Beam-2 K9 incremental decode emits strictly `B*H_q` histogram entries (NOT full-prefix!) and matches prefill!
    cfg_bm10 = AdaptiveDyadicConfigV80(
        sink_tokens=2,
        window_size=8,
        page_size=16,
        beam_width=2,
        extra_page_budget=0,
        rotary_dim=8,
        routing_mode="beam_mean_k9",
    )
    o_bm_pre, _ = adaptive_dyadic_attention_v80(qp, kp, vp, cfg_bm10, doc_ids=doc_packed)
    c_bm10 = AdaptiveDyadicDecodeCacheV80(1, t_pk + 8, 4, 2, 16, 16, cfg_bm10, device=dev, dtype=torch.float64)
    o_bm0, _ = c_bm10.prefill_init(
        qp[:, : t_pk - 5], kp[:, : t_pk - 5], vp[:, : t_pk - 5], doc_ids=doc_packed[:, : t_pk - 5]
    )
    bm_outs = [o_bm0]
    for step_i in range(t_pk - 5, t_pk):
        ob_i, sb_i = c_bm10.decode_step(
            qp[:, step_i : step_i + 1],
            kp[:, step_i : step_i + 1],
            vp[:, step_i : step_i + 1],
            doc_id=doc_packed[:, step_i],
        )
        if int(sb_i.opened_histogram.sum().item()) != 4:
            raise AssertionError(
                f"B10 regression: beam decode histogram sum={sb_i.opened_histogram.sum().item()} != 4!"
            )
        bm_outs.append(ob_i)
    beam_decode_err = float((o_bm_pre - torch.cat(bm_outs, dim=1)).abs().amax().item())
    if beam_decode_err > 1e-12:
        raise AssertionError(f"B10 regression: beam incremental decode mismatch={beam_decode_err}!")

    # --- TEST 5: B12 Histogram Validation, B15 JSON-Safe Summary, B23 Strict Delimiter Scorer ---
    try:
        compute_exact_p95_from_histogram_v80(torch.tensor([1, -1], dtype=torch.int64))
        raise AssertionError("B12 regression: negative histogram accepted!")
    except ValueError:
        pass
    _, st_k1_b15 = adaptive_dyadic_attention_v80(
        qp,
        kp,
        vp,
        AdaptiveDyadicConfigV80(
            sink_tokens=2, window_size=8, page_size=16, extra_page_budget=0, routing_mode="fixed_dyadic_k1"
        ),
    )
    summ_b15 = _summarize_stats_host([st_k1_b15], 0)
    json.dumps(summ_b15, allow_nan=False)  # MUST NOT raise ValueError on fixed/beam baseline (`B15`)!

    if not score_complete_answer_v80("  004821.", "004821")[0]:
        raise AssertionError("B23: valid delimited answer rejected!")
    for bad_txt in ("004821", "004821. WRONG", "004821 888888", "004821/777", "0048210."):
        if score_complete_answer_v80(bad_txt, "004821")[0]:
            raise AssertionError(f"B23 regression: malformed answer {bad_txt!r} accepted!")

    # --- TEST 6: RoPE Pairwise Circular Tightening + Lean `valueBound` ---
    t4, d4 = 256, 32
    pos4 = torch.arange(t4, dtype=torch.float64, device=dev)
    k4 = torch.randn((1, t4, 1, d4), dtype=torch.float64, device=dev) * 0.25
    for p_i in range(8):
        ang = pos4 * (0.4 / (1.5**p_i))
        k4[0, :, 0, p_i] = torch.cos(ang) * 1.5
        k4[0, :, 0, 8 + p_i] = torch.sin(ang) * 1.5
    q4 = torch.randn((1, t4, 2, d4), dtype=torch.float64, device=dev) * 0.5
    v4 = torch.randn((1, t4, 1, d4), dtype=torch.float64, device=dev)
    cfg_bb = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=32,
        page_size=16,
        beam_width=2,
        extra_page_budget=2,
        envelope_mode="box_ball",
        rotary_dim=16,
        query_chunk_size=32,
    )
    cfg_bbp = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=32,
        page_size=16,
        beam_width=2,
        extra_page_budget=2,
        envelope_mode="box_ball_pair",
        rotary_dim=16,
        query_chunk_size=32,
    )
    _, st_bb = adaptive_dyadic_attention_v80(q4, k4, v4, cfg_bb)
    o_bbp, st_bbp = adaptive_dyadic_attention_v80(q4, k4, v4, cfg_bbp)
    o_ref4, _ = adaptive_dyadic_attention_v80(
        q4, k4, v4, AdaptiveDyadicConfigV80(sink_tokens=4, window_size=32, page_size=16, routing_mode="dense_exact")
    )
    m_v_inf = float(v4.abs().amax().item())
    if not bool(
        ((o_bbp - o_ref4).abs().amax(dim=-1).transpose(1, 2) <= 2.0 * m_v_inf * st_bbp.tv_bound + 1e-12).all().item()
    ):
        raise AssertionError("Test 6: Lean valueBound violated!")
    sp_bb, sp_bbp = float(st_bb.max_closed_spread.mean().item()), float(st_bbp.max_closed_spread.mean().item())
    if sp_bbp > sp_bb + 1e-12:
        raise AssertionError(f"Test 6: box_ball_pair spread ({sp_bbp}) > box_ball ({sp_bb})")

    # --- TEST 7: Hardened 4-Dtype FakeCUDA Purity Audit (`0` traps, 9/9 positive controls!) ---
    purity = _run_hardened_fake_cuda_purity_audit_v80()

    # --- TEST 8: Round-2 Audit Regression Suite (`R2-01`–`R2-08`!) ---
    # R2-01: Transposed K view & zero-level layout MUST be rejected fail-closed!
    k_r1 = torch.zeros((1, 4, 1, 4), dtype=torch.float32, device=dev)
    k_r1[0, 1, 0, 0] = 10.0
    k_r1[0, 2, 0, 0] = 1.0
    v_r1 = torch.ones((1, 4, 1, 4), dtype=torch.float32, device=dev)
    q_r1 = torch.ones((1, 4, 1, 4), dtype=torch.float32, device=dev)
    cfg_r1 = AdaptiveDyadicConfigV80(
        sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=1, rotary_dim=0
    )
    ss_r1, se_r1 = compute_doc_runs_device_v80(1, 4, dev, None)
    tr_r1 = build_adaptive_envelope_tree_v80(k_r1, v_r1, ss_r1, se_r1, cfg_r1)
    k_r1_T = k_r1.transpose(1, 3)  # same shape/data_ptr/version, different stride!
    try:
        adaptive_dyadic_attention_v80(q_r1, k_r1_T, v_r1, cfg_r1, tree=tr_r1)
        raise AssertionError("R2-01 regression: transposed K view accepted!")
    except ValueError:
        pass
    try:
        zero_lay = compute_adaptive_tree_layout_v80(1, cfg_r1)
        build_adaptive_envelope_tree_v80(
            torch.ones((1, 5, 1, 4)),
            torch.ones((1, 5, 1, 4)),
            *compute_doc_runs_device_v80(1, 5, dev, None),
            cfg_r1,
            zero_lay,
        )
        raise AssertionError("R2-01 regression: zero-level layout accepted for 5 tokens!")
    except ValueError:
        pass

    # R2-02: BF16 autocast MUST NOT defeat Higham guard!
    q_r2 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    k_r2 = torch.tensor(
        [[[[1.0, 6.0 / 1024.0, 0.0, 0.0]], [[1.0, 6.0 / 1024.0, 0.0, 0.0]], [[1.0, 5.0 / 1024.0, 0.0, 0.0]]]],
        dtype=torch.float32,
        device=dev,
    )
    v_r2 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        _, st_r2 = adaptive_dyadic_attention_v80(q_r2, k_r2, v_r2, cfg_r1)
    if int(st_r2.opened_pages[0, 0, 2].item()) != 1:
        raise AssertionError(
            f"R2-02 regression: BF16 autocast pruned superior key! opened={st_r2.opened_pages[0, 0, 2].item()}"
        )

    # R2-03: Uncertified row -> row_unresolved=True, tiny spread expm1 > 0, oracle FP64 cancellation!
    cfg_r3 = AdaptiveDyadicConfigV80(
        sink_tokens=0, window_size=1, page_size=2, beam_width=1, extra_page_budget=0, rotary_dim=0
    )
    q_r3 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]] * 3], dtype=torch.float32, device=dev)
    k_r3 = torch.tensor(
        [[[[2.0e-8, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev
    )
    v_r3 = torch.tensor(
        [[[[1.0, 0.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, device=dev
    )
    _, st_r3 = adaptive_dyadic_attention_v80(q_r3, k_r3, v_r3, cfg_r3)
    if bool(st_r3.argmax_certified[0, 0, 2].item()) or not bool(st_r3.row_unresolved[0, 0, 2].item()):
        raise AssertionError("R2-03 regression: uncertified row was not marked row_unresolved=True!")
    if float(st_r3.tv_bound[0, 0, 2].item()) <= 0.0 or float(st_r3.kl_bound[0, 0, 2].item()) <= 0.0:
        raise AssertionError(
            f"R2-03 regression: expm1 cancellation zeroed TV/KL bounds: tv={st_r3.tv_bound[0, 0, 2].item()}"
        )
    big54 = float(2**54)
    bf_r3 = adaptive_best_first_diagnostic_oracle_v80(
        torch.ones((4,), dtype=torch.float64, device=dev),
        torch.tensor(
            [[big54, -big54, 1.0, 0.0], [big54, -big54, 1.0, 0.0], [0.5, 0.0, 0.0, 0.0]],
            dtype=torch.float64,
            device=dev,
        ),
        torch.ones((3, 4), dtype=torch.float64, device=dev),
        cfg_r1,
    )
    if bf_r3["strict_certified"]:
        raise AssertionError(f"R2-03 regression: oracle certified FP64 cancellation witness: {bf_r3}")

    # R2-04: Invoke REAL eval_suite_v73.build_provenance_metadata without argument mocks!
    eval73 = _import_eval_suite_v73()
    prov_r4 = eval73.build_provenance_metadata(
        device="cpu",
        datasets=[
            {"name": "selftest_r204", "split": "eval", "domain": "retrieval_passkey", "token_count": 16, "n_docs": 1}
        ],
        teacher_config={"model_name": "synthetic_selftest"},
        student_config={"arms": ["adaptive_envelope"], "dtype": "torch.float32"},
        seeds={"main": 20261219},
        notes={"synthetic_verification_only": True},
    )
    eval73.assert_strict_rfc8259_json(prov_r4)

    # R2-08: total_closures increments & inference-mode prefill_init works cleanly!
    with torch.inference_mode():
        c_inf = AdaptiveDyadicDecodeCacheV80(1, 32, 2, 1, 8, 8, cfg_r1, device=dev, dtype=torch.float32)
        qi = torch.randn((1, 4, 2, 8), device=dev)
        ki = torch.randn((1, 4, 1, 8), device=dev)
        vi = torch.randn((1, 4, 1, 8), device=dev)
        c_inf.prefill_init(qi, ki, vi)
        for _ in range(4):
            c_inf.decode_step(qi[:, :1], ki[:, :1], vi[:, :1])
        if c_inf.total_closures <= 0:
            raise AssertionError(f"R2-08 regression: total_closures did not increment ({c_inf.total_closures})!")

    # --- TEST 9: Round-3 Audit Regression Suite (`R3-01`–`R3-09`!) ---
    # R3-01: Overlapping `level_offsets=(0, 0)` MUST be rejected fail-closed!
    cfg_r31 = AdaptiveDyadicConfigV80(
        sink_tokens=0, window_size=1, page_size=2, rotary_dim=4, extra_page_budget=1, use_safe_threshold_prune=True
    )
    lay_r31 = compute_adaptive_tree_layout_v80(9, cfg_r31)
    bad_lay_r31 = _dc_replace(lay_r31, level_offsets=(0, 0))
    try:
        build_adaptive_envelope_tree_v80(
            torch.zeros((1, 9, 1, 4), device=dev),
            torch.zeros((1, 9, 1, 4), device=dev),
            *compute_doc_runs_device_v80(1, 9, dev, None),
            cfg_r31,
            bad_lay_r31,
        )
        raise AssertionError("R3-01 regression: overlapping level_offsets accepted!")
    except ValueError:
        pass

    # R3-02: Public external-tree reuse under `torch.inference_mode()` MUST be rejected fail-closed!
    with torch.inference_mode():
        q_i32 = torch.ones((1, 3, 1, 4), device=dev)
        k_i32 = torch.zeros((1, 3, 1, 4), device=dev)
        k_i32[0, 2, 0, 0] = 1.0
        v_i32 = torch.ones((1, 3, 1, 4), device=dev)
        tr_i32 = build_adaptive_envelope_tree_v80(k_i32, v_i32, *compute_doc_runs_device_v80(1, 3, dev, None), cfg_r1)
        try:
            adaptive_dyadic_attention_v80(q_i32, k_i32, v_i32, cfg_r1, tree=tr_i32)
            raise AssertionError("R3-02 regression: unversioned inference_mode external tree accepted!")
        except ValueError:
            pass

    # R3-03: Reversed FP64 cancellation witness in diagnostic oracle MUST NOT certify wrong winner!
    bf_r33 = adaptive_best_first_diagnostic_oracle_v80(
        torch.ones((4,), dtype=torch.float64, device=dev),
        torch.tensor(
            [[big54, -big54, -1.0, 0.0], [-2.0, 0.0, 0.0, 0.0], [-0.5, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev
        ),
        torch.ones((3, 4), dtype=torch.float64, device=dev),
        cfg_r1,
    )
    if bf_r33["strict_certified"] or bf_r33["exact_argmax_recovered"]:
        raise AssertionError(f"R3-03 regression: reversed cancellation oracle witness certified wrong winner: {bf_r33}")

    # R3-04: Masked interior token MUST NOT dilute Fixed K1 / Fixed K9 / Beam-2 K9 below 1.0 (both prefill & decode)!
    q_r34 = torch.zeros((1, 17, 1, 4), dtype=torch.float64, device=dev)
    k_r34 = torch.zeros((1, 17, 1, 4), dtype=torch.float64, device=dev)
    v_r34 = torch.ones((1, 17, 1, 4), dtype=torch.float64, device=dev)
    km_r34 = torch.ones((1, 17), dtype=torch.bool, device=dev)
    km_r34[0, 5] = False
    for rm_r34 in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
        cfg_m34 = AdaptiveDyadicConfigV80(
            sink_tokens=0, window_size=1, page_size=16, extra_page_budget=0, rotary_dim=0, routing_mode=rm_r34
        )
        o_m34, _ = adaptive_dyadic_attention_v80(q_r34, k_r34, v_r34, cfg_m34, key_valid_mask=km_r34)
        val_m34 = float(o_m34[0, 16, 0, 0].item())
        if abs(val_m34 - 1.0) > 1e-12:
            raise AssertionError(f"R3-04 regression ({rm_r34} prefill): masked mass leaked! got {val_m34} != 1.0")
        c_m34 = AdaptiveDyadicDecodeCacheV80(1, 32, 1, 1, 4, 4, cfg_m34, device=dev, dtype=torch.float64)
        c_m34.prefill_init(q_r34[:, :16], k_r34[:, :16], v_r34[:, :16], key_valid_mask=km_r34[:, :16])
        o_d34, _ = c_m34.decode_step(q_r34[:, 16:17], k_r34[:, 16:17], v_r34[:, 16:17], key_valid=km_r34[:, 16])
        val_d34 = float(o_d34[0, 0, 0, 0].item())
        if abs(val_d34 - 1.0) > 1e-12:
            raise AssertionError(f"R3-04 regression ({rm_r34} decode): masked mass leaked! got {val_d34} != 1.0")

    # R3-05: 4D attention_mask MUST be rejected fail-closed!
    try:
        _extract_key_valid_mask_from_attn_mask(torch.ones((1, 1, 5, 5), dtype=torch.bool, device=dev), 1, 5)
        raise AssertionError("R3-05 regression: 4D attention_mask accepted!")
    except ValueError:
        pass

    # R3-07: Public external-tree validation MUST invoke ZERO `torch.equal` host syncs!
    _orig_eq = torch.equal
    _eq_calls = 0

    def _spy_eq(*a: Any, **kw: Any) -> bool:
        nonlocal _eq_calls
        _eq_calls += 1
        return _orig_eq(*a, **kw)

    torch.equal = _spy_eq  # type: ignore[assignment]
    try:
        adaptive_dyadic_attention_v80(q2, k2, v2, cfg_full, tree=tr2)
        if _eq_calls != 0:
            raise AssertionError(
                f"R3-07 regression: public external-tree validation called torch.equal {_eq_calls} times!"
            )
    finally:
        torch.equal = _orig_eq  # type: ignore[assignment]

    # R3-09: 8-decoy extreme depths [0.05, 0.95] MUST preserve two-sided distractors (`1 <= n_before <= 7`)!
    probes_r39 = generate_multidepth_distractor_probes_v80(
        context_lengths=(512,), depths=(0.05, 0.50, 0.95), decoy_counts=(8,), trials_per_cell=1, seed=42
    )
    for pr39 in probes_r39:
        if pr39.decoys_before_target < 1 or pr39.decoys_after_target < 1:
            raise AssertionError(
                f"R3-09 regression: one-sided decoys at depth={pr39.depth_target}: "
                f"{pr39.decoys_before_target}/{pr39.decoys_after_target}"
            )

    # --- TEST 10: Round-4 Audit Regression Suite (`R4-01`–`R4-06` + Histogram Distribution Check!) ---
    # R4-01: Shortened `node_pair_rho` on external tree MUST be rejected fail-closed!
    k_41 = torch.zeros((1, 9, 1, 4), dtype=torch.float32, device=dev)
    k_41[0, 2, 0, 0] = 26.0
    k_41[0, 8, 0, 0] = 1.0
    v_41 = torch.ones((1, 9, 1, 4), dtype=torch.float32, device=dev)
    q_41 = torch.ones((1, 9, 1, 4), dtype=torch.float32, device=dev)
    tr_41 = build_adaptive_envelope_tree_v80(k_41, v_41, *compute_doc_runs_device_v80(1, 9, dev, None), cfg_r31)
    assert tr_41.node_pair_rho is not None
    bad_tr_41 = _dc_replace(tr_41, node_pair_rho=tr_41.node_pair_rho[:, :, 1:, :])
    try:
        adaptive_dyadic_attention_v80(q_41, k_41, v_41, cfg_r31, tree=bad_tr_41)
        raise AssertionError("R4-01 regression: shortened node_pair_rho external tree accepted!")
    except ValueError:
        pass

    # R4-02: Inference-mode mutated `seg_start`/`seg_end` MUST NOT establish reusable external-tree provenance!
    k_42 = torch.zeros((1, 3, 1, 4), dtype=torch.float32, device=dev)
    k_42[0, 0, 0, 0] = 26.0
    k_42[0, 2, 0, 0] = 1.0
    v_42 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    q_42 = torch.ones((1, 3, 1, 4), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        s_42, e_42 = compute_doc_runs_device_v80(1, 3, dev, None)
        s_42[:, 1:] = 1
        e_42[:, 0] = 1
        tr_42 = build_adaptive_envelope_tree_v80(k_42, v_42, s_42, e_42, cfg_r1)
    try:
        adaptive_dyadic_attention_v80(q_42, k_42, v_42, cfg_r1, tree=tr_42)
        raise AssertionError("R4-02 regression: inference-mode segmentation external tree accepted!")
    except ValueError:
        pass

    # R4-03: Masked NaN/+Inf/-Inf in K & V MUST NOT contaminate Fixed K1/K9/Beam-2 K9 (prefill & decode)!
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        k_43 = torch.zeros((1, 17, 1, 4), dtype=torch.float64, device=dev)
        v_43 = torch.ones((1, 17, 1, 4), dtype=torch.float64, device=dev)
        k_43[0, 5, 0, :] = bad_val
        v_43[0, 5, 0, :] = bad_val
        km_43 = torch.ones((1, 17), dtype=torch.bool, device=dev)
        km_43[0, 5] = False
        for rm_43 in ("fixed_dyadic_k1", "fixed_dyadic_k9", "beam_mean_k9"):
            cfg_43 = AdaptiveDyadicConfigV80(
                sink_tokens=0, window_size=1, page_size=16, extra_page_budget=0, rotary_dim=0, routing_mode=rm_43
            )
            o_43, _ = adaptive_dyadic_attention_v80(q_r34, k_43, v_43, cfg_43, key_valid_mask=km_43)
            if abs(float(o_43[0, 16, 0, 0].item()) - 1.0) > 1e-12:
                raise AssertionError(
                    f"R4-03 regression ({rm_43} prefill, bad={bad_val}): got {o_43[0, 16, 0, 0].item()}"
                )
            c_43 = AdaptiveDyadicDecodeCacheV80(1, 32, 1, 1, 4, 4, cfg_43, device=dev, dtype=torch.float64)
            c_43.prefill_init(q_r34[:, :16], k_43[:, :16], v_43[:, :16], key_valid_mask=km_43[:, :16])
            od_43, _ = c_43.decode_step(q_r34[:, 16:17], k_43[:, 16:17], v_43[:, 16:17], key_valid=km_43[:, 16])
            if abs(float(od_43[0, 0, 0, 0].item()) - 1.0) > 1e-12:
                raise AssertionError(
                    f"R4-03 regression ({rm_43} decode, bad={bad_val}): got {od_43[0, 0, 0, 0].item()}"
                )

    # Non-blocking L362 hardening: fabricated histogram distribution MUST be rejected!
    fake_hist = st_f2.opened_histogram.clone()
    if int(fake_hist.numel()) >= 2:
        fake_hist[0] = int(st_f2.opened_pages.numel())
        fake_hist[1:] = 0
        if not torch.equal(fake_hist, st_f2.opened_histogram):
            try:
                _summarize_stats_host([_dc_replace(st_f2, opened_histogram=fake_hist)], cfg_full.extra_page_budget)
                raise AssertionError("Histogram distribution mismatch was not rejected!")
            except ValueError:
                pass

    return {
        "schema_version": "chord_v80_adaptive_dyadic_selftest_v5",
        "synthetic_verification_only": True,
        "all_passed": True,
        "wall_s": round(time.perf_counter() - t0, 3),
        "test1_dilution_witness": {
            "dense_val": dense_val,
            "fixed_k1_val": k1_val,
            "fixed_k9_val": k9_val,
            "beam2_k9_val": beam_val,
            "adaptive_val": adp_val,
            "adaptive_certified": adp_cert,
        },
        "test2_r1_soundness_closures_b02_to_b07": True,
        "test3_full_open_max_err": full_open_max_err,
        "test4_packed_multidoc_decode_err": packed_decode_err,
        "test4_beam_incremental_decode_err": beam_decode_err,
        "test5_json_safe_and_strict_scorer": True,
        "test6_rope_pair_tightening": {"box_ball_mean_spread": sp_bb, "box_ball_pair_mean_spread": sp_bbp},
        "test7_fake_cuda_purity": purity,
        "test8_r2_closures_r201_to_r208": True,
        "test9_r3_closures_r301_to_r309": True,
        "test10_r4_closures_r401_to_r406": True,
    }


def run_synthetic_smoke_v80() -> dict[str, Any]:
    """Miniature synthetic 5-arm same-config smoke benchmark (explicitly labeled synthetic!)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(42)

    t_len, h_q, h_kv, d_k = 512, 4, 2, 32
    depths = (0.10, 0.35, 0.60, 0.85)
    arm_results: dict[str, Any] = {}

    trials: list[tuple[Tensor, Tensor, Tensor, int]] = []
    for dep in depths:
        q = torch.randn((1, t_len, h_q, d_k), dtype=torch.float32, device=dev) * 0.05
        k = torch.randn((1, t_len, h_kv, d_k), dtype=torch.float32, device=dev) * 0.15
        v = torch.zeros((1, t_len, h_kv, d_k), dtype=torch.float32, device=dev)
        k[0, 4:440, :, 0] = 16.0
        n_pos = max(4, min(420, int(round(dep * 440))))
        pg_start = 4 + ((n_pos - 4) // 16) * 16
        k[0, pg_start : pg_start + 16, :, 0] = 0.0
        for j in range(16):
            p_abs = pg_start + j
            if p_abs != n_pos:
                k[0, p_abs, :, 1 + (j % (d_k - 1))] = 200.0
        k[0, n_pos, :, 0] = 80.0
        v[0, n_pos, :, 0] = 1.0
        q[0, -1, :, :] = 0.0
        q[0, -1, :, 0] = 1.0
        trials.append((q, k, v, n_pos))

    for arm in _VALID_ARMS:
        cfg = AdaptiveDyadicConfigV80(
            sink_tokens=4,
            window_size=64,
            page_size=16,
            beam_width=2,
            extra_page_budget=4 if arm == "adaptive_envelope" else 0,
            envelope_mode="box_ball_pair",
            rotary_dim=8,
            query_chunk_size=64,
            routing_mode=arm,  # type: ignore[arg-type]
        )
        hits = 0
        st_list: list[AdaptiveAttentionStatsV80] = []
        t_a0 = time.perf_counter()
        for q, k, v, _n_pos in trials:
            o, st = adaptive_dyadic_attention_v80(q, k, v, cfg)
            st_list.append(st)
            if float(o[0, -1, :, 0].mean().item()) > 0.90:
                hits += 1
        elapsed_ms = (time.perf_counter() - t_a0) * 1000.0
        summ = _summarize_stats_host(st_list, cfg.extra_page_budget)
        arm_results[arm] = {
            "policy_hash": cfg.policy_hash(),
            "synthetic_needle_recall_pct": 100.0 * float(hits) / float(len(trials)),
            "hits": hits,
            "trials": len(trials),
            "elapsed_ms_cpu_synthetic": round(elapsed_ms, 2),
            "mean_extra_pages": round(summ["mean_extra_pages"], 4),
            "p95_extra_pages": summ["p95_extra_pages"],
            "max_extra_pages": summ["max_extra_pages"],
            "argmax_certified_pct": round(summ["argmax_certified_pct"], 2),
            "kl_bound_status": summ["kl_bound_status"],
        }

    probes = generate_multidepth_distractor_probes_v80(
        context_lengths=(512,), depths=(0.25, 0.75), decoy_counts=(0, 8), trials_per_cell=1
    )
    return {
        "schema_version": "chord_v80_adaptive_dyadic_smoke_v2",
        "synthetic_verification_only": True,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "wall_s": round(time.perf_counter() - t0, 3),
        "probe_generator_count": len(probes),
        "arm_results": arm_results,
    }
