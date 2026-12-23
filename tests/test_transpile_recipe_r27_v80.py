# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 27 regression tests for all 16 Astra R26 findings (P0-R26-01..09, P1-R26-01..07) & branch coverage."""

from __future__ import annotations

import array
import gc
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.transpile_recipe.const_and_intervals import (
    _ConstTablesV80,
    _IntervalTableV80,
    _is_tag1_op_allowed_v80,
    _next_clamp_interval_v80,
)
from chord_v80.transpile_recipe.mtp_fisher_trainer import SharedBasisMTPHeadV80
from chord_v80.transpile_recipe.op_rules import _is_injective_layout_v80
from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80 as Guard
from chord_v80.transpile_recipe.self_spec_decode import SelfSpecDecodeConfigV80, self_speculative_generate_v80
from chord_v80.transpile_recipe.span_index import _AddrSpanTableV80
from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80 as tables
from chord_v80.transpile_recipe.spec_decode_ops import direct_greedy_generate_v80
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def _mk_lm(dt: torch.dtype = torch.float32, dev: str = "cpu", bias: bool = False) -> tuple[nn.Module, Any, Any, Any]:
    m = nn.Module()
    m.lm_head = nn.Linear(4, 4, bias=bias, dtype=dt, device=dev)
    if dev == "cpu":
        with torch.no_grad():
            m.lm_head.weight.copy_(torch.eye(4, dtype=dt))
            if bias:
                m.lm_head.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=dt))
    x = torch.arange(1, 17, dtype=dt, device=dev).reshape(4, 4)
    return m, m.lm_head.weight, x, x.flip(1)


def _must_reject(fn: Any, dt: torch.dtype = torch.float32, dev: str = "cpu", bias: bool = False) -> None:
    m, w, x, a = _mk_lm(dt, dev, bias)
    q = Guard(*tables(m, None))
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        with q:
            g = m.lm_head(x)
            y = fn(m, w, x, a, g)
        q.validate_output_logits(y)


def _must_accept(fn: Any, dt: torch.dtype = torch.float32, dev: str = "cpu", bias: bool = False) -> Guard:
    m, w, x, a = _mk_lm(dt, dev, bias)
    q = Guard(*tables(m, None))
    with q:
        g = m.lm_head(x)
        y = fn(m, w, x, a, g)
    q.validate_output_logits(y)
    return q


def test_r27_p0_01_to_06_and_09_provenance_cpu_and_4dtype_fakecuda() -> None:
    """Close P0-R26-01..06 & P0-R26-09 plus P1-R26-03/04/06 across CPU and all 4 FakeCUDA dtypes."""
    with torch.no_grad():
        for dev_mode in ("cpu", "fake"):
            ctx: Any = FakeTensorMode(allow_non_fake_inputs=False) if dev_mode == "fake" else torch.no_grad()
            dev = "cuda" if dev_mode == "fake" else "cpu"
            for dt in _DTYPES:
                with ctx:
                    # P0-R26-01: partial mutation on exact_only parent (where & masked_fill)
                    def _w01a(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        mk = torch.arange(4, device=g.device) < 1
                        y = torch.where(mk, g, 0.0)
                        y[:, :1].zero_()
                        return y

                    def _w01b(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        mk = torch.arange(4, device=g.device) < 1
                        y = g.masked_fill(mk, 0)
                        y[:, 1:].zero_()
                        return y

                    _must_reject(_w01a, dt, dev)
                    _must_reject(_w01b, dt, dev)

                    # P0-R26-02: algebraic cancellation through downgraded readout lineage (roll)
                    _must_reject(lambda _m, _w, _x, a, g: g - g.roll(0) + a, dt, dev)

                    # P0-R26-03: activation intervals, alpha, nonfinite scalars, _neg_view, softmax
                    _must_reject(lambda _m, _w, _x, a, g: g.relu().tanh().clamp_max(0) + a, dt, dev)
                    _must_reject(lambda _m, _w, _x, a, g: torch.nn.functional.silu(g.relu()).clamp_max(0) + a, dt, dev)
                    _must_reject(lambda _m, _w, _x, a, g: torch.nn.functional.gelu(g.relu()).clamp_max(0) + a, dt, dev)
                    _must_reject(lambda _m, _w, _x, a, g: g.log_softmax(-1).relu() + a, dt, dev)
                    _must_reject(
                        lambda _m, _w, _x, a, g: torch.add(g.relu(), 1.0, alpha=2.0).clamp_max(2) - 2 + a, dt, dev
                    )
                    _must_reject(
                        lambda _m, _w, _x, a, g: (g * torch.inf).nan_to_num(posinf=0, neginf=0) + a, dt, dev
                    )
                    _must_reject(lambda _m, _w, _x, _a, g: g.clamp_min(float("nan")).nan_to_num(), dt, dev)
                    _must_reject(
                        lambda _m, _w, _x, a, g: torch.ops.aten._neg_view(g.relu()).clamp_min(0) + a, dt, dev
                    )
                    _must_reject(lambda _m, _w, _x, a, g: g.softmax(-1).clamp_max(0) + a, dt, dev)
                    _must_reject(lambda _m, _w, _x, a, g: g[..., :1].expand_as(g).softmax(-1) + a, dt, dev)

                    # P0-R26-04: derived weights (index_select, broadcast copy_, sub, overlap as_strided, bias-only)
                    _must_reject(
                        lambda _m, w, x, _a, _g: x @ w.index_select(
                            0, torch.zeros(4, dtype=torch.long, device=w.device)
                        ).T,
                        dt, dev,
                    )

                    def _w04b(_m: Any, w: torch.Tensor, x: torch.Tensor, _a: Any, _g: Any) -> torch.Tensor:
                        r = torch.zeros_like(w)
                        r.copy_(w[:1])
                        return x @ r.T

                    _must_reject(_w04b, dt, dev)
                    _must_reject(lambda _m, w, x, _a, _g: x @ (w - w.clone()).T, dt, dev)
                    _must_reject(lambda _m, w, x, _a, _g: x @ w.as_strided((4, 4), (1, 1)).T, dt, dev)
                    _must_reject(lambda m, _w, x, _a, _g: x @ torch.diag(m.lm_head.bias), dt, dev, bias=True)

                    # P0-R26-05: copied bit representations (shifted uint8, transposed uint8, int32 clone, weight)
                    def _w05a(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        raw = g.view(torch.uint8).flatten()
                        sz = raw.numel() - g.element_size()
                        return raw.as_strided((sz,), (1,), 1).clone().view(g.dtype) + 0

                    def _w05b(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        raw = g.view(torch.uint8).reshape(-1, g.element_size())
                        return raw.T.contiguous().view(g.dtype).reshape_as(g) + 0

                    def _w05w(_m: Any, w: torch.Tensor, x: torch.Tensor, _a: Any, _g: Any) -> torch.Tensor:
                        rw = w.view(torch.uint8).reshape(-1, w.element_size()).T.contiguous()
                        return x @ rw.view(w.dtype).reshape_as(w).T

                    _must_reject(_w05a, dt, dev)
                    _must_reject(_w05b, dt, dev)
                    _must_reject(_w05w, dt, dev)
                    if dt == torch.float32:
                        _must_reject(lambda _m, _w, _x, _a, g: g.view(torch.int32).clone(), dt, dev)

                    # P0-R26-06: cross-destination _foreach_copy_ aliasing
                    def _w06(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        tgt = torch.zeros_like(g)
                        torch._foreach_copy_([g, tgt], [tgt, g])
                        return tgt

                    def _w06_dup(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        torch._foreach_copy_([g, g], [g, torch.zeros_like(g)])
                        return g

                    _must_reject(_w06, dt, dev)
                    _must_reject(_w06_dup, dt, dev)

                    # P0-R26-09: incomplete vocab, broadcast vocab, & broadcast copy_
                    _must_reject(lambda _m, _w, _x, _a, g: g[..., :1], dt, dev)
                    _must_reject(lambda _m, _w, _x, _a, g: g[..., :1].expand_as(g), dt, dev)

                    def _w09c(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        y = torch.zeros_like(g)
                        y.copy_(g[..., :1])
                        return y

                    _must_reject(_w09c, dt, dev)

                    # P1-R26-03: explicit bias addition preserves tag=1 + exact LM accounting (0 BB bytes)
                    def _p103(m: Any, _w: Any, x: torch.Tensor, _a: Any, _g: Any) -> torch.Tensor:
                        g2 = x @ m.lm_head.weight.T + m.lm_head.bias
                        _ = g2.clone()
                        return 30.0 * torch.tanh(g2 / 30.0)

                    qb = _must_accept(_p103, dt, dev, bias=True)
                    assert qb.bb_read_bytes == 0
                    assert qb.lm_read_bytes == 2 * (16 * dt.itemsize) + 2 * (4 * dt.itemsize)

                    # P1-R26-04: alpha=-1 & layout-scoped partial relu_ pass cleanly
                    _must_accept(lambda _m, _w, _x, _a, g: torch.add(g.relu(), 1.0, alpha=-1.0).clamp_max(0), dt, dev)

                    def _p104b(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        y = g.clone()
                        y[0].relu_()
                        return y[1:].clamp_max(0)

                    _must_accept(_p104b, dt, dev)

                    # P1-R26-06: coefficient-aware constants & shape-independent certified identity scale
                    _must_reject(
                        lambda _m, _w, _x, _a, g: g * torch.zeros((), dtype=g.dtype, device=g.device).add(
                            torch.ones((), dtype=g.dtype, device=g.device), alpha=0
                        ),
                        dt, dev,
                    )
                    _must_reject(
                        lambda _m, _w, _x, _a, g: g * (
                            torch.ones((), dtype=g.dtype, device=g.device)
                            - torch.ones((), dtype=g.dtype, device=g.device)
                        ),
                        dt, dev,
                    )

                    def _p106c(_m: Any, _w: Any, _x: Any, _a: Any, g: torch.Tensor) -> torch.Tensor:
                        sc = torch.zeros((4, 1), dtype=g.dtype, device=g.device)
                        sc[1:].fill_(1.0)
                        return g * sc

                    _must_reject(_p106c, dt, dev)
                    _must_accept(lambda _m, _w, _x, _a, g: g * torch.ones_like(g), dt, dev)
                    _must_accept(
                        lambda _m, _w, x, _a, g: g * (1.0 + 0.01 * x.abs().mean(dim=-1, keepdim=True)), dt, dev
                    )


def test_r27_p0_02_stale_p0_07_08_and_p1_01_02_05_07_regressions() -> None:
    """Close stale resurrection (P0-02), aux KV bool (P0-07, P1-02), kw sources (P0-08, P1-01), GC (P1-05), IDs."""
    with torch.no_grad():
        # P0-R26-02b: stale-generation resurrection via g - g.clone().roll(0) + prev_logits
        m2, _, x2, _ = _mk_lm()
        sess2: dict[str, Any] = {}
        q2a = Guard(*tables(m2, None), session_lm_taint=sess2)
        with q2a:
            prev2 = m2.lm_head(x2)
        q2b = Guard(*tables(m2, None), session_lm_taint=sess2)
        with q2b:
            g2 = m2.lm_head(x2)
            y2 = g2 - g2.clone().roll(0) + prev2
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            q2b.validate_output_logits(y2)

        # P0-R26-05 external unaligned buffer clone rejected
        raw_buf = bytearray(4 * 4 * 4 + 8)
        m5, _, x5, _ = _mk_lm()
        q5u = Guard(*tables(m5, None))
        dst5 = torch.frombuffer(raw_buf, dtype=torch.float32, count=16, offset=0).view(4, 4)
        un5 = torch.frombuffer(raw_buf, dtype=torch.float32, count=16, offset=1).view(4, 4)
        with q5u:
            dst5.copy_(m5.lm_head(x5))
            yu5 = un5.clone()
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            q5u.validate_output_logits(yu5)

        # P0-R26-07 & P1-R26-02: aux KV boolean reconstruction + argmax KV gather + pre-mut copy_
        for dt in _DTYPES:
            m7 = nn.Module()
            m7.embed_tokens = nn.Embedding(4, 4, dtype=dt)
            m7.lm_head = nn.Linear(4, 4, bias=False, dtype=dt)
            m7.lm_head.weight = m7.embed_tokens.weight
            m7.embed_tokens.weight.copy_(torch.eye(4, dtype=dt))
            aux7 = torch.zeros((4, 4), dtype=torch.bool)
            kv_id = torch.eye(4, dtype=dt)
            lyr7 = type("_L", (), {"k_buf": kv_id, "v_buf": kv_id, "is_exact_const": aux7})()
            c7 = type("_C", (), {"layers": [lyr7]})()
            ids7 = torch.arange(4, dtype=torch.long)
            x7 = torch.arange(1, 17, dtype=dt).reshape(4, 4)
            for mode in ("where", "masked_fill"):
                sess7: dict[str, Any] = {}
                g7a = Guard(*tables(m7, c7), session_lm_taint=sess7)
                g7a.set_step_input_ids(ids7)
                with g7a:
                    aux7.copy_(m7.embed_tokens(ids7) > 0)
                g7b = Guard(*tables(m7, c7), session_lm_taint=sess7)
                g7b.set_step_input_ids(ids7)
                with pytest.raises(ValueError, match="meta reconstruction"):
                    with g7b:
                        sel = aux7.index_select(0, ids7)
                        mk = torch.empty_like(sel)
                        mk.copy_(sel)
                        if mode == "where":
                            rec = torch.where(mk, torch.ones_like(x7), torch.zeros_like(x7))
                        else:
                            rec = torch.zeros_like(x7).masked_fill(mk, 1.0)
                        _ = m7.lm_head(rec)
            # argmax indexing KV identity tensor -> tag=14 -> rejected in lm_head
            g7c = Guard(*tables(m7, c7))
            g7c.set_step_input_ids(ids7)
            with pytest.raises(ValueError, match="meta reconstruction"):
                with g7c:
                    idx_a = m7.embed_tokens(ids7).argmax(-1)
                    rec_kv = kv_id.index_select(0, idx_a)
                    assert g7c._taint.inspect_tensor(rec_kv)[0] == (dt, 14, 1)
                    _ = m7.lm_head(rec_kv)
            # P1-R26-02: destination.copy_(selected_bool) fails BEFORE mutating CPU destination!
            sess7d: dict[str, Any] = {}
            g7d1 = Guard(*tables(m7, c7), session_lm_taint=sess7d)
            g7d1.set_step_input_ids(ids7)
            with g7d1:
                aux7.copy_(m7.embed_tokens(ids7) > 0)
            g7d2 = Guard(*tables(m7, c7), session_lm_taint=sess7d)
            g7d2.set_step_input_ids(ids7)
            dst7 = torch.zeros_like(x7)
            with pytest.raises(ValueError, match="meta reconstruction"):
                with g7d2:
                    sel = aux7.index_select(0, ids7)
                    dst7.copy_(sel)
            assert torch.equal(dst7, torch.zeros_like(x7))

        # P0-R26-08: keyword-only weight=wide in torch.histogram rejected BEFORE mutating hist/edges
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            m8, _, x8, _ = _mk_lm(dt)
            q8 = Guard(*tables(m8, None))
            data8 = torch.arange(16, dtype=torch.float64).reshape(4, 4)
            hist8, edges8 = torch.zeros(4, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
            with pytest.raises(ValueError, match="consumed during forward pass"):
                with q8:
                    wide8 = m8.lm_head(x8).double()
                    torch.histogram(data8, 4, range=(0.0, 16.0), weight=wide8, out=(hist8, edges8))
            assert torch.equal(hist8, torch.zeros(4, dtype=torch.float64))

        # P1-R26-01: keyword-only sorter=model.sorter charges exact 32 B on CPU & all 4 FakeCUDA dtypes
        for dev_mode in ("cpu", "fake"):
            ctx: Any = FakeTensorMode(allow_non_fake_inputs=False) if dev_mode == "fake" else torch.no_grad()
            dev = "cuda" if dev_mode == "fake" else "cpu"
            with ctx:
                ms = nn.Module()
                ms.lm_head = nn.Linear(4, 4, bias=False, device=dev)
                ms.register_buffer("sorter", torch.arange(4, dtype=torch.long, device=dev))
                qs = Guard(*tables(ms, None))
                ds = torch.arange(4, dtype=torch.float32, device=dev)
                with qs:
                    torch.searchsorted(ds, ds, sorter=ms.sorter)
                assert qs.bb_read_bytes == 32

        # P1-R26-05: FakeCUDA _ConstTablesV80 active weakref cleanup + external array strong pinning
        with FakeTensorMode(allow_non_fake_inputs=False):
            m5f, _, _, _ = _mk_lm(torch.float32, "cuda")
            q5f = Guard(*tables(m5f, None))
            with q5f:
                for _i in range(16):
                    torch.zeros(4, device="cuda")
                gc.collect()
                keep5 = torch.zeros(4, device="cuda")
            assert len(q5f._taint._const._z) == 1 and keep5.numel() == 4
        m5c, _, _, _ = _mk_lm()
        q5c = Guard(*tables(m5c, None))
        with q5c:
            arr = array.array("f", [0.0] * 4)
            tb = torch.frombuffer(arr, dtype=torch.float32)
            tb.zero_()
            del arr, tb
            gc.collect()
        assert len(q5c._taint._const._pin) >= 1

        # P1-R26-07: partial step-ID mutation keeps untouched prefix tag=3, revokes suffix
        m6 = nn.Module()
        m6.embed_tokens = nn.Embedding(8, 4)
        m6.lm_head = nn.Linear(4, 8, bias=False)
        m6.lm_head.weight = m6.embed_tokens.weight
        ids6 = torch.arange(4, dtype=torch.long)
        for case_k in ("unchanged", "whole", "suffix", "outside"):
            q6 = Guard(*tables(m6, None))
            q6.set_step_input_ids(ids6)
            with q6:
                c6 = ids6.clone()
                if case_k == "whole":
                    c6.fill_(1)
                elif case_k == "suffix":
                    c6[2:].fill_(1)
                c6.resize_(1024)
                if case_k == "outside":
                    c6[4:].fill_(1)
                c6.resize_(4)
                ep = m6.embed_tokens(c6[:2])
                es = m6.embed_tokens(c6[2:])
            tp = q6._taint.inspect_tensor(ep)[0]
            ts = q6._taint.inspect_tensor(es)[0]
            assert tp is not None and ts is not None
            if case_k in ("unchanged", "outside"):
                assert tp[1] == 3 and ts[1] == 3
            elif case_k == "whole":
                assert tp[1] == 4 and ts[1] == 4
            else:
                assert tp[1] == 3 and ts[1] == 4


def test_r27_public_generation_divergence_blocked_and_crossover_boundary() -> None:
    """Verify public self_speculative_generate_v80 rejects all R26 adversarial readouts & charges kw sorter."""
    cfg = MiniQwen2ConfigV80(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    head = SharedBasisMTPHeadV80(32, 2, 4, 4).to(dtype=torch.float32)
    scfg = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=16, init_vocab_cap=8, max_new_tokens=4, temperature=0.0)

    # Legitimate additive shift matches direct greedy decode identically
    m_ok = build_mini_qwen2_v80(cfg, seed=26).to(dtype=torch.float32)
    ol_ok = m_ok.lm_head.forward
    m_ok.lm_head.forward = lambda x: ol_ok(x) + 0.5  # type: ignore[method-assign]
    r_ok = self_speculative_generate_v80(m_ok, head, prompt, config=scfg)
    assert torch.equal(r_ok.output_ids, direct_greedy_generate_v80(m_ok, prompt, 4))

    # All R26 adversarial multi-token verify readout corruptions fail closed!
    for kind in (
        "exact_ow", "foreach_alias", "idx_row", "w_cancel", "alpha_clamp", "byte_perm",
        "incomp_vocab", "act_collapse", "logsm_relu", "roll_cancel", "bcast_vocab",
    ):
        m_bad = build_mini_qwen2_v80(cfg, seed=26).to(dtype=torch.float32)
        ol_b = m_bad.lm_head.forward

        def _corrupt(x: torch.Tensor, _ol: Any = ol_b, _m: Any = m_bad, _k: str = kind) -> torch.Tensor:
            g = _ol(x)
            if int(x.shape[1]) <= 1:
                return g
            w = _m.lm_head.weight
            if _k == "exact_ow":
                mk = torch.arange(64) < 1
                y = torch.where(mk, g, 0.0)
                y[..., :1].zero_()
                return y
            if _k == "foreach_alias":
                tgt = torch.zeros_like(g)
                torch._foreach_copy_([g, tgt], [tgt, g])
                return tgt
            if _k == "idx_row":
                return x @ w.index_select(0, torch.zeros(64, dtype=torch.long)).T
            if _k == "w_cancel":
                return x @ (w - w.clone()).T
            if _k == "alpha_clamp":
                return torch.add(g.relu(), 1.0, alpha=2.0).clamp_max(2) - 2
            if _k == "byte_perm":
                raw = g.view(torch.uint8).reshape(-1, g.element_size())
                return raw.T.contiguous().view(g.dtype).reshape_as(g) + 0
            if _k == "incomp_vocab":
                return g[..., :1]
            if _k == "act_collapse":
                return g.relu().tanh().clamp_max(0)
            if _k == "logsm_relu":
                return g.log_softmax(-1).relu()
            if _k == "roll_cancel":
                return g - g.roll(0)
            return g[..., :1].expand_as(g)

        m_bad.lm_head.forward = _corrupt  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m_bad, head, prompt, config=scfg)

    # P1-R26-01 public crossover boundary with keyword-only sorter=model.sorter
    m_sr = build_mini_qwen2_v80(cfg, seed=26).to(dtype=torch.float32)
    m_sr.model.register_buffer("sorter", torch.arange(4, dtype=torch.long))
    on_sr = m_sr.model.norm.forward

    def _norm_sr(x: torch.Tensor) -> torch.Tensor:
        d = torch.arange(4, dtype=torch.float32)
        _ = torch.searchsorted(d, d, sorter=m_sr.model.sorter)
        return on_sr(x)

    r_base = self_speculative_generate_v80(m_sr, head, prompt, config=scfg)
    m_sr.model.norm.forward = _norm_sr  # type: ignore[method-assign]
    r_sr = self_speculative_generate_v80(m_sr, head, prompt, config=scfg)
    assert r_sr.runtime_ledger.verify_backbone == r_base.runtime_ledger.verify_backbone + 32


def test_r27_const_interval_and_span_unit_branch_coverage() -> None:
    """Direct unit coverage for const_and_intervals, injective layout, & span_index split/relocate branches."""
    with torch.no_grad():
        assert _is_injective_layout_v80(torch.zeros((4, 4))) is True
        assert _is_injective_layout_v80(torch.zeros((4, 4)).T) is True
        assert _is_injective_layout_v80(torch.zeros((4, 1)).expand(4, 4)) is False
        assert _is_injective_layout_v80(torch.zeros(16).as_strided((4, 4), (1, 1))) is False

        # _next_clamp_interval_v80 edge branches
        inf = float("inf")
        assert _next_clamp_interval_v80("exp", 0, (), {}, -800.0, 800.0) == (0.0, inf, True)
        assert _next_clamp_interval_v80("exp", 0, (), {}, 0.0, 1.0)[2] is True
        assert _next_clamp_interval_v80("silu", 0, (), {}, -inf, inf)[2] is True
        assert _next_clamp_interval_v80("gelu", 0, (), {}, -inf, inf)[2] is True
        assert _next_clamp_interval_v80("sum", 0, (), {}, 0.0, inf) == (0.0, inf, True)
        assert _next_clamp_interval_v80("sum", 0, (), {}, -inf, 0.0) == (-inf, 0.0, True)
        assert _next_clamp_interval_v80("neg", 0, (), {}, 0.0, inf) == (-inf, 0.0, True)
        assert _next_clamp_interval_v80("abs", 0, (), {}, 1.0, 2.0) == (1.0, 2.0, True)
        assert _next_clamp_interval_v80("clamp", 0, (None, -1.0, 1.0), {}, -inf, inf) == (-1.0, 1.0, True)
        assert _next_clamp_interval_v80("add", 1, (2.0, torch.zeros(2)), {"alpha": 2.0}, 0.0, inf) == (2.0, inf, True)
        assert _next_clamp_interval_v80("sub", 0, (torch.zeros(2), 1.0), {"alpha": 2.0}, 0.0, inf) == (-2.0, inf, True)
        assert _next_clamp_interval_v80("sub", 1, (1.0, torch.zeros(2)), {"alpha": 2.0}, 0.0, inf) == (-inf, 1.0, True)
        assert _next_clamp_interval_v80("rsub", 0, (torch.zeros(2), 1.0), {"alpha": 1.0}, 0.0, inf) == (-inf, 1.0, True)
        assert _next_clamp_interval_v80("rsub", 1, (1.0, torch.zeros(2)), {"alpha": 1.0}, 0.0, inf) == (-1.0, inf, True)
        zt, ot = torch.zeros(2), torch.ones(2)
        assert _next_clamp_interval_v80("add", 0, (ot, zt), {}, 1.0, 2.0, is_zero_t=lambda _t: True) == (1.0, 2.0, True)
        assert _next_clamp_interval_v80("sub", 1, (zt, ot), {}, 1.0, 2.0, is_zero_t=lambda _t: True) == (
            -2.0, -1.0, True,
        )
        assert _next_clamp_interval_v80("mul", 0, (ot, ot), {}, 1.0, 2.0, is_one_t=lambda _t: True) == (1.0, 2.0, True)
        assert _next_clamp_interval_v80("div", 0, (ot, 2.0), {}, 2.0, 4.0) == (1.0, 2.0, True)
        assert _next_clamp_interval_v80("div", 0, (ot, ot), {}, 1.0, 2.0, is_one_t=lambda _t: True) == (1.0, 2.0, True)
        assert _next_clamp_interval_v80("div", 0, (ot, zt), {}, 1.0, 2.0) == (-inf, inf, True)
        assert _next_clamp_interval_v80("unknown_op", 0, (), {}, 1.0, 2.0) == (-inf, inf, True)

        # _ConstTablesV80 & _IntervalTableV80 direct edge paths
        ct = _ConstTablesV80()
        z, o, nz, c = torch.zeros(4), torch.ones(4), torch.full((4,), 2.0), torch.tensor(float("inf"))
        assert ct.is_const(z) is False and ct.is_nonzero(nz) is False
        ct.update("zeros", (), {}, [z], [], [])
        ct.update("ones", (), {}, [o], [], [])
        ct.update("full", (4, 2.0), {}, [nz], [], [])
        ct.update("scalar_tensor", (3.0,), {}, [c], [], [])
        ct.update("rsub", (z, o), {"alpha": 1.0}, [o], [], [])
        ct.update("mul", (nz, o), {}, [nz], [], [])
        ct.update("div", (nz, o), {}, [nz], [], [])
        ct.update("neg", (nz,), {}, [nz], [], [])
        ct.update("mean", (o,), {}, [o], [], [])
        ct.update("copy_", (o, z), {}, [], [o], [])
        ct.update("fill_", (nz, 5.0), {}, [], [nz], [])
        ct.update("fill_", (c, float("inf")), {}, [], [c], [])
        ct.update("resize_", (z,), {}, [], [z], [])
        assert ct.is_zero(o) is True and ct.is_nonzero(nz) is True and ct.is_const(c) is True

        iv = _IntervalTableV80()
        t0 = torch.zeros(4)
        assert iv.get(torch.empty(0)) == (-inf, inf)
        iv.clear_overlapping(t0)
        iv.set(t0, -inf, inf)
        iv.set(t0, 1.0, 3.0)
        assert iv.get(t0) == (1.0, 3.0)
        iv.update_untracked("ones", (), {}, [t0], [], [])
        assert iv.get(t0) == (1.0, 1.0)
        iv.update_untracked("zeros", (), {}, [t0], [], [])
        iv.update_untracked("full", (4, 2.0), {}, [t0], [], [])
        iv.update_untracked("new_full", (t0, (4,), 3.0), {}, [t0], [], [])
        iv.update_untracked("scalar_tensor", (4.0,), {}, [t0], [], [])
        iv.update_untracked("copy", (t0, t0), {}, [t0], [], [])
        iv.update_untracked("add", (2.0, t0), {}, [t0], [], [])
        iv.update_untracked("sin", (t0,), {}, [t0], [t0], [])
        iv.update_untracked("resize_", (t0,), {}, [], [t0], [])
        assert iv.get(t0) == (-inf, inf)

        # _is_tag1_op_allowed_v80 edge rejections
        assert _is_tag1_op_allowed_v80("add", 1, o, (o, o), {"alpha": 0.0}, 1) is False
        assert _is_tag1_op_allowed_v80("add", 0, o, (o, float("inf")), {"alpha": 1.0}, 1) is False
        assert _is_tag1_op_allowed_v80("mul", 0, o, (o, z), {}, 1, is_zero_t=lambda _t: True) is False
        assert _is_tag1_op_allowed_v80("mul", 0, o, (o, o), {}, 1, is_nz_t=lambda _t: True) is True
        assert _is_tag1_op_allowed_v80("mul", 0, o, (o, o), {}, 1, get_interval=lambda _t: (-2.0, -1.0)) is True
        assert _is_tag1_op_allowed_v80("clamp", 0, o, (o, 2.0, 1.0), {}, 1) is False
        assert _is_tag1_op_allowed_v80("clamp_min", 0, o, (o,), {}, 1) is False

        # _AddrSpanTableV80 split_dense middle-hole + relocate_range branches
        stbl = _AddrSpanTableV80()
        buf = torch.arange(8, dtype=torch.long)
        stbl.add(buf, torch.long)
        stbl.evict_overlapping(buf[2:6], split_dense=True)
        assert stbl.contains_tensor(buf[:2], torch.long) is True
        assert stbl.contains_tensor(buf[6:], torch.long) is True
        assert stbl.contains_tensor(buf[2:6], torch.long) is False
        p0 = int(buf.data_ptr())
        stbl.relocate_range("cpu", p0, p0 + 64, 128, 64)
        assert stbl.has_range_overlap("cpu", p0 + 128, p0 + 128 + 16) is True
        stbl.relocate_range("cuda:9", 0, 16, 32, 16)

        # tag=12 (lm_head.bias), tag=13 (downgraded logit), tag=14 (KV metadata float), & expected_shape coverage
        mb, _, xb, _ = _mk_lm(torch.float32, bias=True)
        mb.register_buffer("reg_bb", torch.eye(4, dtype=torch.float32))
        qb = Guard(*tables(mb, None))
        with qb:
            b_cp = mb.lm_head.bias.clone()
            assert qb._taint.inspect_tensor(b_cp)[0] == (torch.float32, 12, 1)
            b_re = mb.lm_head.bias.view(torch.int32).clone()
            assert qb._taint.inspect_tensor(b_re)[0] == (torch.float32, 4, 1)
            _ = 0.0 * mb.lm_head.bias
            gb = mb.lm_head(xb)
            _ = 0.0 * gb.roll(0)
            _ = gb.roll(0) > 0
        with pytest.raises(ValueError, match="output shape mismatch"):
            qb.validate_output_logits(gb, expected_shape=(2, 4))
        for bad_b_op in ("reint_add", "cast_f64"):
            qb2 = Guard(*tables(mb, None))
            with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"), qb2:
                _ = (mb.lm_head.bias.view(torch.int32) + 1) if bad_b_op == "reint_add" else mb.lm_head.bias.double()

        m14 = nn.Module()
        m14.embed_tokens = nn.Embedding(4, 4, dtype=torch.float32)
        m14.lm_head = nn.Linear(4, 4, bias=False, dtype=torch.float32)
        m14.lm_head.weight = m14.embed_tokens.weight
        m14.register_buffer("reg_bb", torch.eye(4, dtype=torch.float32))
        kv14 = torch.eye(4, dtype=torch.float32)
        c14 = type("_C", (), {"layers": [type("_L", (), {"k_buf": kv14, "v_buf": kv14})()]})()
        ids14 = torch.arange(4, dtype=torch.long)
        q14 = Guard(*tables(m14, c14))
        q14.set_step_input_ids(ids14)
        with q14:
            rec14 = kv14.index_select(0, m14.embed_tokens(ids14).argmax(-1))
            assert q14._taint.inspect_tensor(rec14 + 1.0)[0] == (torch.float32, 14, 1)
            assert q14._taint.inspect_tensor(rec14 > 0)[0] == (torch.float32, 11, 1)
            assert q14._taint.inspect_tensor(torch.nn.functional.linear(rec14, m14.reg_bb))[0] == (torch.float32, 5, 1)
        for bad14 in ("to_i32", "to_bf16"):
            q14b = Guard(*tables(m14, c14))
            q14b.set_step_input_ids(ids14)
            with pytest.raises(ValueError, match="meta reconstruction"), q14b:
                r14 = kv14.index_select(0, m14.embed_tokens(ids14).argmax(-1))
                _ = r14.to(torch.int32) if bad14 == "to_i32" else r14.bfloat16()


def test_r28_01_through_04_closures_v80() -> None:
    """R28 regressions: biased baseline (R27-01), in-place masked_fill_ (R27-02), scalar buf (R27-03), empty."""
    from contextlib import nullcontext
    from fractions import Fraction

    cfg_m = MiniQwen2ConfigV80(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    head_b = SharedBasisMTPHeadV80(32, 2, 4, 4).to(dtype=torch.float32)

    # P1-R27-01: Default crossover baseline MUST include lm_head.bias bytes (flips gate on exact boundary!)
    m_b = build_mini_qwen2_v80(cfg_m, seed=23).to(dtype=torch.float32)
    m_b.lm_head = nn.Linear(32, 32, bias=True, dtype=torch.float32)
    with torch.no_grad():
        m_b.lm_head.weight.copy_(m_b.model.embed_tokens.weight)
        m_b.lm_head.bias.copy_(torch.linspace(-0.2, 0.2, 32))
    cfg_b = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=8, init_vocab_cap=4, max_new_tokens=4, target_speedup=1.0)
    r_b0 = self_speculative_generate_v80(m_b, head_b, prompt, config=cfg_b)
    cyc_b = r_b0.runtime_ledger.total_traffic
    emit_f = Fraction(r_b0.generated_tokens - 1, r_b0.verify_cycles)
    no_bias_base = r_b0.runtime_ledger.verify_backbone + 32 * 32 * 4 + 32 * 4
    with_bias_base = no_bias_base + 32 * 4
    # Choose target_speedup strictly between no-bias speedup and with-bias speedup!
    mid_speed = float((emit_f * Fraction(no_bias_base + 64, 1)) / Fraction(cyc_b, 1))
    cfg_mid = SelfSpecDecodeConfigV80(
        gamma=2, vocab_cap=8, init_vocab_cap=4, max_new_tokens=4, target_speedup=mid_speed
    )
    r_b1 = self_speculative_generate_v80(m_b, head_b, prompt, config=cfg_mid)
    r_b_exp = self_speculative_generate_v80(
        m_b, head_b, prompt, config=cfg_mid, baseline_cycle_bytes=with_bias_base
    )
    assert r_b1.crossover_gate["passes"] is True
    assert r_b1.crossover_gate["realized_speedup"] == r_b_exp.crossover_gate["realized_speedup"]
    r_b_no = self_speculative_generate_v80(
        m_b, head_b, prompt, config=cfg_mid, baseline_cycle_bytes=no_bias_base
    )
    assert r_b_no.crossover_gate["passes"] is False

    # P1-R27-02, P1-R27-03, & P2-R27-04 across all 8 CPU & FakeCUDA dtype combos!
    for fk in (False, True):
        ctx = FakeTensorMode() if fk else nullcontext()
        dev = "cuda" if fk else "cpu"
        with ctx:
            for dt in _DTYPES:
                # P1-R27-02: Legitimate in-place logits.masked_fill_(model.suppress, -10000.0) PASSES!
                m2 = nn.Module()
                m2.lm_head = nn.Linear(4, 7, bias=False, device=dev, dtype=dt)
                sup = torch.zeros((2, 3, 7), device=dev, dtype=torch.bool)
                sup[..., 0] = True
                m2.register_buffer("suppress", sup)
                x2 = torch.ones((2, 3, 4), device=dev, dtype=dt)
                q2_in = Guard(*tables(m2, None))
                with q2_in:
                    g_in = m2.lm_head(x2)
                    g_in.masked_fill_(m2.suppress, -10000.0)
                q2_in.validate_output_logits(g_in, expected_shape=(2, 3, 7))
                q2_oo = Guard(*tables(m2, None))
                with q2_oo:
                    g_oo = m2.lm_head(x2).masked_fill(m2.suppress, -10000.0)
                q2_oo.validate_output_logits(g_oo, expected_shape=(2, 3, 7))
                assert q2_in.bb_read_bytes == q2_oo.bb_read_bytes == sup.numel()
                if not fk:
                    assert torch.equal(g_in, g_oo)
                # In-place all-True annihilation & partial slice of masked_fill_ MUST still fail!
                q2_all = Guard(*tables(m2, None))
                with q2_all:
                    g_all = m2.lm_head(x2)
                    g_all.masked_fill_(torch.ones_like(g_all, dtype=torch.bool), 0.0)
                with pytest.raises(ValueError, match="readout bypass"):
                    q2_all.validate_output_logits(g_all, expected_shape=(2, 3, 7))
                with pytest.raises(ValueError, match="readout bypass"):
                    q2_in.validate_output_logits(g_in[:, :, :1])

                # P1-R27-03 & P1-R28-01: Concrete registered scalar passes; unbacked FakeCUDA fails closed;
                # in-guard fill_(0.5) persists across session guards & stays revoked after zero_()/view write!
                m3 = nn.Module()
                m3.lm_head = nn.Linear(4, 7, bias=False, device=dev, dtype=dt)
                m3.register_buffer("scale", torch.full((), 0.5, device=dev, dtype=dt))
                m3.register_buffer("scale_one", torch.full((), 1.0, device=dev, dtype=dt))
                m3.register_buffer("flag_b", torch.full((), True, device=dev, dtype=torch.bool))
                sess3: dict[str, Any] = {}
                if fk:
                    # Unbacked FakeTensor scalar (payload erased by PyTorch) MUST NOT be unconditionally certified!
                    q3_un = Guard(*tables(m3, None), session_lm_taint=sess3)
                    with q3_un:
                        y3_un = m3.lm_head(x2) * m3.scale
                    with pytest.raises(ValueError, match="readout bypass"):
                        q3_un.validate_output_logits(y3_un, expected_shape=(2, 3, 7))
                    sess3.clear()
                    # Trustworthy in-guard initialization persists across subsequent guards in the same session!
                    q3_init = Guard(*tables(m3, None), session_lm_taint=sess3)
                    with q3_init:
                        m3.scale.fill_(0.5)
                        m3.scale_one.fill_(1.0)
                for mode3 in ("mul_r", "mul_l", "div", "mul_in", "one"):
                    q3 = Guard(*tables(m3, None), session_lm_taint=sess3)
                    with q3:
                        g3 = m3.lm_head(x2)
                        if mode3 == "mul_r":
                            y3 = g3 * m3.scale
                        elif mode3 == "mul_l":
                            y3 = m3.scale * g3
                        elif mode3 == "div":
                            y3 = g3 / m3.scale
                        elif mode3 == "mul_in":
                            g3.mul_(m3.scale)
                            y3 = g3
                        else:
                            y3 = g3 * m3.scale_one
                    q3.validate_output_logits(y3, expected_shape=(2, 3, 7))
                # Mutating model.scale.view(1).zero_() revokes provenance in current AND subsequent guards!
                q3m = Guard(*tables(m3, None), session_lm_taint=sess3)
                with q3m:
                    g3m = m3.lm_head(x2)
                    m3.scale.view(1).zero_()
                    y3m = g3m * m3.scale
                with pytest.raises(ValueError, match="readout bypass"):
                    q3m.validate_output_logits(y3m, expected_shape=(2, 3, 7))
                sess3.pop("_failed", None)
                q3m2 = Guard(*tables(m3, None), session_lm_taint=sess3)
                with q3m2:
                    y3m2 = m3.lm_head(x2) * m3.scale
                with pytest.raises(ValueError, match="readout bypass"):
                    q3m2.validate_output_logits(y3m2, expected_shape=(2, 3, 7))

                # P2-R27-04: Empty and non-tensor logits MUST fail expected-shape/type validation!
                for bad_lg, exp_s, pat in (
                    (None, (2, 3, 7), "non-tensor logits"),
                    (torch.empty((2, 0, 7), device=dev, dtype=dt), (2, 3, 7), "output shape mismatch"),
                    (torch.empty((2, 0, 7), device=dev, dtype=dt), None, "empty/unbacked logits"),
                    (torch.empty((2, 3, 0), device=dev, dtype=dt), (2, 3, 7), "incomplete vocabulary shape"),
                ):
                    with pytest.raises(ValueError, match=pat):
                        Guard(*tables(m2, None)).validate_output_logits(bad_lg, expected_shape=exp_s)

    # CPU-only P1-R27-03 negative controls (zero / NaN / LM-overlapping 1x1 buffer) + public speculative parity!
    m3_bad = nn.Module()
    m3_bad.lm_head = nn.Linear(1, 1, bias=False, dtype=torch.float32)
    m3_bad.register_buffer("z_sc", torch.full((), 0.0, dtype=torch.float32))
    m3_bad.register_buffer("nan_sc", torch.full((), float("nan"), dtype=torch.float32))
    m3_bad.register_buffer("lm_ov", m3_bad.lm_head.weight.detach())
    x1 = torch.ones((2, 3, 1), dtype=torch.float32)
    for attr_b in ("z_sc", "nan_sc"):
        qb_s = Guard(*tables(m3_bad, None))
        with qb_s:
            yb_s = m3_bad.lm_head(x1) * getattr(m3_bad, attr_b)
        with pytest.raises(ValueError, match="readout bypass"):
            qb_s.validate_output_logits(yb_s, expected_shape=(2, 3, 1))

    # Public self_speculative_generate_v80 parity for P1-R27-02 (masked_fill_), P1-R27-03 (scale buf), P2-R27-04 (empty)
    m_pub = build_mini_qwen2_v80(cfg_m, seed=29).to(dtype=torch.float32)
    sup_p = torch.zeros((1, 1, 32), dtype=torch.bool)
    sup_p[0, 0, 0] = True
    m_pub.register_buffer("suppress", sup_p)
    m_pub.register_buffer("scale", torch.full((), 0.5, dtype=torch.float32))
    orig_lm = m_pub.lm_head.forward
    for variant in ("masked_fill_in", "scale_buf"):
        if variant == "masked_fill_in":
            def _f_mf(h: torch.Tensor) -> torch.Tensor:
                lg = orig_lm(h)
                lg.masked_fill_(m_pub.suppress.expand_as(lg), -10000.0)
                return lg
            m_pub.lm_head.forward = _f_mf  # type: ignore[method-assign]
        else:
            m_pub.lm_head.forward = lambda h: orig_lm(h) * m_pub.scale  # type: ignore[method-assign]
        res_p = self_speculative_generate_v80(m_pub, head_b, prompt, config=cfg_b)
        ref_p = direct_greedy_generate_v80(m_pub, prompt, cfg_b.max_new_tokens)
        assert torch.equal(res_p.output_ids, ref_p)

    # Empty-time readout raises ValueError (readout bypass), NOT uncaught IndexError!
    m_pub.lm_head.forward = lambda h: orig_lm(h)[:, :0, :]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="output shape mismatch"):
        self_speculative_generate_v80(m_pub, head_b, prompt, config=cfg_b)


def test_r29_01_through_04_closures_v80() -> None:
    """R29 regressions: P1-R28-01 invalid scalars/GC, P1-R28-02 view masking, P1-R28-03 exact_only, P1-R28-04 bools."""
    from contextlib import nullcontext

    # P1-R28-01: Invalid registered scalars (0.0, NaN, +/-inf) rejected across buffers/params/shapes/dtypes + GC clean
    for fk in (False, True):
        ctx = FakeTensorMode() if fk else nullcontext()
        dev = "cuda" if fk else "cpu"
        with ctx:
            for dt in _DTYPES:
                sess_gc: dict[str, Any] = {}
                x = torch.ones((2, 3, 4), device=dev, dtype=dt)
                ms = nn.Module()
                ms.lm_head = nn.Linear(4, 7, bias=False, device=dev, dtype=dt)
                for val in (0.0, float("nan"), float("inf"), float("-inf")):
                    for shape in ((), (1,), (1, 1)):
                        for is_param in (False, True):
                            t_sc = torch.full(shape, val, device=dev, dtype=dt)
                            ms._parameters.pop("scale", None)
                            ms._buffers.pop("scale", None)
                            if is_param:
                                ms.scale = nn.Parameter(t_sc, requires_grad=False)
                            else:
                                ms.register_buffer("scale", t_sc)
                            qs = Guard(*tables(ms, None), session_lm_taint=sess_gc)
                            with qs:
                                ys = ms.lm_head(x) * ms.scale
                            with pytest.raises(ValueError, match="readout bypass"):
                                qs.validate_output_logits(ys, expected_shape=(2, 3, 7))
                            sess_gc.pop("_failed", None)
                ms._parameters.pop("scale", None)
                ms._buffers.pop("scale", None)
                del ms
                gc.collect()
                assert not any(
                    e[6] is not None and e[6]() is None
                    for entries in sess_gc.get("_reg_sc", {}).values()
                    for e in entries
                )
                # P1-R28-02: Partial-vocab view in-place masking PASSES; sub-slice / 2nd half / transpose FAIL!
                mv = nn.Module()
                mv.lm_head = nn.Linear(4, 16, bias=False, device=dev, dtype=dt)
                mv.register_buffer("sup", torch.arange(16, device=dev) < 6)
                mv.register_buffer("sup_all", torch.ones((2, 3, 16), device=dev, dtype=torch.bool))
                mv.register_buffer("sup_none", torch.zeros((2, 3, 16), device=dev, dtype=torch.bool))
                qv = Guard(*tables(mv, None))
                with qv:
                    gv = mv.lm_head(x)
                    gv[..., :6].masked_fill_(torch.ones_like(gv[..., :6], dtype=torch.bool), -10000.0)
                qv.validate_output_logits(gv, expected_shape=(2, 3, 16))
                # Returning ONLY the masked sub-slice or annihilating remaining half MUST fail!
                with pytest.raises(ValueError, match="readout bypass"):
                    qv.validate_output_logits(gv[..., :6])
                qv2 = Guard(*tables(mv, None))
                with qv2:
                    gv2 = mv.lm_head(x)
                    gv2[..., :6].masked_fill_(torch.ones_like(gv2[..., :6], dtype=torch.bool), -10000.0)
                    gv2[..., 6:].masked_fill_(torch.ones_like(gv2[..., 6:], dtype=torch.bool), -10000.0)
                with pytest.raises(ValueError, match="readout bypass"):
                    qv2.validate_output_logits(gv2, expected_shape=(2, 3, 16))
                # Full-coverage transposed view all-True annihilation MUST fail!
                qvt = Guard(*tables(mv, None))
                with qvt:
                    gvt = mv.lm_head(x)
                    gvt.transpose(1, 2).masked_fill_(
                        torch.ones_like(gvt.transpose(1, 2), dtype=torch.bool), -10000.0
                    )
                with pytest.raises(ValueError, match="readout bypass"):
                    qvt.validate_output_logits(gvt, expected_shape=(2, 3, 16))

                # P1-R28-03: Whole-tensor masked_fill_ supersedes (1, False) -> full-V last-token slice & clone FAIL!
                pad = torch.zeros((2, 3, 16), device=dev, dtype=torch.bool)
                pad[:, -1:, :] = True
                mv.register_buffer("padding", pad)
                qp = Guard(*tables(mv, None))
                with qp:
                    gp = mv.lm_head(x)
                    gp.masked_fill_(mv.padding, -10000.0)
                    last_sl = gp[:, -1:, :]
                    last_cl = last_sl.clone()
                qp.validate_output_logits(gp, expected_shape=(2, 3, 16))
                with pytest.raises(ValueError, match="readout bypass"):
                    qp.validate_output_logits(last_sl, expected_shape=(2, 1, 16))
                qp._taint._sess.pop("_failed", None)
                with pytest.raises(ValueError, match="readout bypass"):
                    qp.validate_output_logits(last_cl, expected_shape=(2, 1, 16))

                # P1-R28-04: Equivalent all-True bool factories & logical/bitwise NOT rejected on CPU & FakeCUDA!
                for mk_kind in ("full_like", "tilde_zeros", "logical_not", "new_full", "fill_true", "reg_all"):
                    if fk and mk_kind == "reg_all":
                        continue
                    for inplace in (False, True):
                        qb = Guard(*tables(mv, None))
                        with qb:
                            gb = mv.lm_head(x)
                            if mk_kind == "full_like":
                                mk = torch.full_like(gb, True, dtype=torch.bool)
                            elif mk_kind == "tilde_zeros":
                                mk = ~torch.zeros_like(gb, dtype=torch.bool)
                            elif mk_kind == "logical_not":
                                mk = torch.logical_not(torch.zeros_like(gb, dtype=torch.bool))
                            elif mk_kind == "new_full":
                                mk = gb.new_full(gb.shape, True, dtype=torch.bool)
                            elif mk_kind == "fill_true":
                                mk = torch.zeros_like(gb, dtype=torch.bool)
                                mk.fill_(True)
                            else:
                                mk = mv.sup_all
                            if inplace:
                                gb.masked_fill_(mk, 0.0)
                                yb = gb
                            else:
                                yb = gb.masked_fill(mk, 0.0)
                        with pytest.raises(ValueError, match="readout bypass"):
                            qb.validate_output_logits(yb, expected_shape=(2, 3, 16))
                # All-False mask (~ones_like, full_like False, fill_(False)) keeps valid logits!
                qf = Guard(*tables(mv, None))
                with qf:
                    gf = mv.lm_head(x)
                    mk_f1 = ~torch.ones_like(gf, dtype=torch.bool)
                    mk_f2 = torch.full_like(gf, False, dtype=torch.bool)
                    mk_f3 = torch.ones_like(gf, dtype=torch.bool)
                    mk_f3.fill_(False)
                    gf.masked_fill_(mk_f1, 0.0)
                    gf = gf.masked_fill(mk_f2, 0.0).masked_fill(mk_f3, 0.0)
                qf.validate_output_logits(gf, expected_shape=(2, 3, 16))

    # P1-R28-02 public self_speculative_generate_v80 parity on view-based partial vocab masking!
    cfg_v = MiniQwen2ConfigV80(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    prompt_v = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    head_v = SharedBasisMTPHeadV80(32, 2, 4, 4).to(dtype=torch.float32)
    scfg_v = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=16, init_vocab_cap=8, max_new_tokens=4, temperature=0.0)
    m_vw = build_mini_qwen2_v80(cfg_v, seed=31).to(dtype=torch.float32)
    m_vw.register_buffer("suppress", torch.arange(64) < 6)
    orig_v = m_vw.lm_head.forward

    def _view_suppress(h: torch.Tensor) -> torch.Tensor:
        lg = orig_v(h)
        lg[..., :6].masked_fill_(m_vw.suppress[:6], -10000.0)
        return lg

    m_vw.lm_head.forward = _view_suppress  # type: ignore[method-assign]
    r_vw = self_speculative_generate_v80(m_vw, head_v, prompt_v, config=scfg_v)
    ref_vw = direct_greedy_generate_v80(m_vw, prompt_v, 4)
    assert torch.equal(r_vw.output_ids, ref_vw)


def test_r30_01_through_04_closures_v80() -> None:
    """R30 regressions: inference_mode (R29-01), multi-range masked_fill_ (R29-02), fp16 underflow (R29-03), GC."""
    from contextlib import nullcontext

    from chord_v80.transpile_recipe.op_rules import (
        _fill_kind_for_dt_v80,
        _is_lossless_val_cast_v80,
        _round_to_dtype_v80,
    )

    # Pure-Python rounding & lossless-cast direct branch checks (P1-R29-03)
    assert _round_to_dtype_v80(1e-8, torch.float16) == 0.0
    assert _round_to_dtype_v80(65520.0, torch.float16) == float("inf")
    assert _round_to_dtype_v80(1e-45, torch.bfloat16) == 0.0
    assert _round_to_dtype_v80(1e39, torch.float32) == float("inf")
    assert _round_to_dtype_v80(1e39, torch.bfloat16) == float("inf")
    assert _round_to_dtype_v80(0.5, torch.int64) == 0.0
    assert _round_to_dtype_v80(1.0, torch.bool) == 1.0
    assert _round_to_dtype_v80(float("nan"), torch.float32) != _round_to_dtype_v80(float("nan"), torch.float32)
    assert _fill_kind_for_dt_v80(1e-8, torch.float16) == 0
    assert _fill_kind_for_dt_v80(65520.0, torch.float16) == -1
    assert _is_lossless_val_cast_v80(torch.float16, torch.float32) is True
    assert _is_lossless_val_cast_v80(torch.float32, torch.float64) is True
    assert _is_lossless_val_cast_v80(torch.float32, torch.float16) is False
    assert _is_lossless_val_cast_v80(torch.bfloat16, torch.float16) is False

    # P1-R29-01: torch.inference_mode() buffers MUST NOT crash seed_registered_scalars!
    with torch.inference_mode():
        for dt in _DTYPES:
            mi = nn.Module()
            mi.lm_head = nn.Linear(4, 7, bias=False, dtype=dt)
            mi.register_buffer("scale", torch.full((), 0.5, dtype=dt))
            mi.register_buffer("sup", torch.arange(7) < 2)
            xi = torch.ones((2, 3, 4), dtype=dt)
            qi = Guard(*tables(mi, None))
            with qi:
                gi = mi.lm_head(xi) * mi.scale
                gi[..., :2].masked_fill_(mi.sup[:2], -10000.0)
            qi.validate_output_logits(gi, expected_shape=(2, 3, 7))

    # P1-R29-02 & P1-R29-03 across CPU and all 4 FakeCUDA dtypes!
    for fk in (False, True):
        ctx = FakeTensorMode() if fk else nullcontext()
        dev = "cuda" if fk else "cpu"
        with ctx:
            for dt in _DTYPES:
                x = torch.ones((2, 3, 4), device=dev, dtype=dt)
                # P1-R29-02: TWO disjoint in-place vocabulary suppressions PASS; 3rd covering 100% FAILS!
                md = nn.Module()
                md.lm_head = nn.Linear(4, 16, bias=False, device=dev, dtype=dt)
                qd = Guard(*tables(md, None))
                with qd:
                    gd = md.lm_head(x)
                    gd[..., :4].masked_fill_(torch.ones_like(gd[..., :4], dtype=torch.bool), -10000.0)
                    gd[..., -4:].masked_fill_(torch.ones_like(gd[..., -4:], dtype=torch.bool), -10000.0)
                qd.validate_output_logits(gd, expected_shape=(2, 3, 16))
                with pytest.raises(ValueError, match="readout bypass"):
                    qd.validate_output_logits(gd[..., -4:])
                # 3rd slice covering remaining [4:-4] covers 100% -> MUST FAIL!
                qd3 = Guard(*tables(md, None))
                with qd3:
                    gd3 = md.lm_head(x)
                    gd3[..., :4].masked_fill_(torch.ones_like(gd3[..., :4], dtype=torch.bool), -10000.0)
                    gd3[..., -4:].masked_fill_(torch.ones_like(gd3[..., -4:], dtype=torch.bool), -10000.0)
                    gd3[..., 4:-4].masked_fill_(torch.ones_like(gd3[..., 4:-4], dtype=torch.bool), -10000.0)
                with pytest.raises(ValueError, match="readout bypass"):
                    qd3.validate_output_logits(gd3, expected_shape=(2, 3, 16))
                # where(...) followed by partial masked_fill_ MUST FAIL!
                qdw = Guard(*tables(md, None))
                with qdw:
                    gdw = md.lm_head(x)
                    mkw = torch.arange(16, device=dev) < 4
                    yw = torch.where(mkw, gdw, 0.0)
                    yw[..., :4].masked_fill_(torch.ones_like(yw[..., :4], dtype=torch.bool), 0.0)
                with pytest.raises(ValueError, match="readout bypass"):
                    qdw.validate_output_logits(yw, expected_shape=(2, 3, 16))

            # P1-R29-03: FP16/BF16 underflow & overflow in fill_/copy_/mul_ rejected on CPU & FakeCUDA!
            m16 = nn.Module()
            m16.lm_head = nn.Linear(4, 7, bias=False, device=dev, dtype=torch.float16)
            m16.register_buffer("temp", torch.full((), 1.0, device=dev, dtype=torch.float16))
            x16 = torch.ones((2, 3, 4), device=dev, dtype=torch.float16)
            for case16 in ("fill_under", "fill_over", "copy_under", "mul_under", "div_under", "fill_tensor_narrow"):
                q16 = Guard(*tables(m16, None))
                with q16:
                    g16 = m16.lm_head(x16)
                    if case16 == "fill_under":
                        m16.temp.fill_(1e-8)
                    elif case16 == "fill_over":
                        m16.temp.fill_(65520.0)
                    elif case16 == "copy_under":
                        m16.temp.copy_(torch.full((), 1e-8, device=dev, dtype=torch.float32))
                    elif case16 == "mul_under":
                        m16.temp.fill_(1e-4)
                        m16.temp.mul_(1e-4)
                    elif case16 == "div_under":
                        m16.temp.fill_(1e-4)
                        m16.temp.div_(1e4)
                    else:
                        m16.temp.fill_(torch.full((), 1e-8, device=dev, dtype=torch.float32))
                    y16 = g16 / m16.temp
                with pytest.raises(ValueError, match="readout bypass"):
                    q16.validate_output_logits(y16, expected_shape=(2, 3, 7))
            # Legitimate FP16 fill_(0.5) & mul_(2.0) PASSES!
            q16_ok = Guard(*tables(m16, None))
            with q16_ok:
                g16_ok = m16.lm_head(x16)
                m16.temp.fill_(0.5)
                m16.temp.mul_(2.0)
                y16_ok = g16_ok / m16.temp
            q16_ok.validate_output_logits(y16_ok, expected_shape=(2, 3, 7))

    # P2-R29-04: Replaced external non-resizable frombuffer scalars leave 0 dead rows in sess["_reg_sc"]!
    m_ext = nn.Module()
    m_ext.lm_head = nn.Linear(4, 7, bias=False, dtype=torch.float32)
    x_ext = torch.ones((2, 3, 4), dtype=torch.float32)
    sess_ext: dict[str, Any] = {}
    for _ in range(32):
        raw = bytearray(4)
        ext_t = torch.frombuffer(raw, dtype=torch.float32).reshape(())
        ext_t.fill_(0.5)
        m_ext.register_buffer("ext_s", ext_t)
        q_ext = Guard(*tables(m_ext, None), session_lm_taint=sess_ext)
        with q_ext:
            y_ext = m_ext.lm_head(x_ext) * m_ext.ext_s
        q_ext.validate_output_logits(y_ext, expected_shape=(2, 3, 7))
    m_ext._buffers.pop("ext_s", None)
    del ext_t, raw, y_ext, q_ext
    gc.collect()
    assert sum(len(v) for v in sess_ext.get("_reg_sc", {}).values()) == 0

    # Public self_speculative_generate_v80 parity for P1-R29-01 (inference_mode buf) + P1-R29-02 (2 disjoint ranges)
    cfg_r = MiniQwen2ConfigV80(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    prompt_r = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    head_r = SharedBasisMTPHeadV80(32, 2, 4, 4).to(dtype=torch.float32)
    scfg_r = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=16, init_vocab_cap=8, max_new_tokens=4, temperature=0.0)
    m_r = build_mini_qwen2_v80(cfg_r, seed=37).to(dtype=torch.float32)
    with torch.inference_mode():
        m_r.register_buffer("sup1", torch.ones(6, dtype=torch.bool))
        m_r.register_buffer("sup2", torch.ones(4, dtype=torch.bool))
        m_r.register_buffer("sc_inf", torch.full((), 0.5, dtype=torch.float32))
    orig_r = m_r.lm_head.forward

    def _dual_suppress(h: torch.Tensor) -> torch.Tensor:
        lg = orig_r(h) * m_r.sc_inf
        lg[..., :6].masked_fill_(m_r.sup1, -10000.0)
        lg[..., -4:].masked_fill_(m_r.sup2, -10000.0)
        return lg

    m_r.lm_head.forward = _dual_suppress  # type: ignore[method-assign]
    r_r = self_speculative_generate_v80(m_r, head_r, prompt_r, config=scfg_r)
    ref_r = direct_greedy_generate_v80(m_r, prompt_r, 4)
    assert torch.equal(r_r.output_ids, ref_r)


def test_r31_01_through_04_closures_v80() -> None:
    """R31 regressions: scalar where under inference_mode (R30-01), chunked noop mf_ (R30-02), arith (R30-03), to."""
    from contextlib import nullcontext

    from chord_v80.transpile_recipe.op_rules import _mul_iv_v80

    # Direct branch checks on _mul_iv_v80 (neg interval, semi-infinite, degenerate)
    assert _mul_iv_v80(2.0, 4.0, -2.0, -1.0) == (-8.0, -2.0)
    assert _mul_iv_v80(1.0, float("inf"), 2.0, 3.0) == (2.0, float("inf"))
    assert _mul_iv_v80(-1.0, float("inf"), 2.0, 3.0) == (-3.0, float("inf"))
    assert _mul_iv_v80(1.0, 2.0, -1.0, 1.0) == (float("-inf"), float("inf"))

    # P1-R30-01: Scalar-branch torch.where under torch.inference_mode() MUST set exact_only=True -> 100% const FAILS!
    with torch.inference_mode():
        for dt in _DTYPES:
            mw = nn.Module()
            mw.lm_head = nn.Linear(4, 16, bias=False, dtype=dt)
            xw = torch.ones((2, 3, 4), dtype=dt)
            qw = Guard(*tables(mw, None))
            with qw:
                gw = mw.lm_head(xw)
                gate = torch.zeros_like(gw, dtype=torch.bool)
                gate[..., :6] = True
                yw = torch.where(gate, gw, -10000.0)
                yw[..., :6].masked_fill_(torch.ones_like(yw[..., :6], dtype=torch.bool), -10000.0)
            with pytest.raises(ValueError, match="readout bypass"):
                qw.validate_output_logits(yw, expected_shape=(2, 3, 16))

    # P1-R30-02 & P1-R30-03 across CPU and all 4 FakeCUDA dtypes!
    with torch.no_grad():
        for fk in (False, True):
            ctx = FakeTensorMode() if fk else nullcontext()
            dev = "cuda" if fk else "cpu"
            with ctx:
                for dt in _DTYPES:
                    x = torch.ones((2, 3, 4), device=dev, dtype=dt)
                    mc = nn.Module()
                    mc.lm_head = nn.Linear(4, 16, bias=False, device=dev, dtype=dt)
                    mc.register_buffer("temp", torch.full((), 2.0, device=dev, dtype=dt))
                    mc.register_buffer("denom", torch.full((), 4.0, device=dev, dtype=dt))
                    mc.register_buffer("safe_f32", torch.full((), 0.5, device=dev, dtype=torch.float32))
                    # P1-R30-02: Chunked all-False no-op masked_fill_ MUST PASS!
                    qc = Guard(*tables(mc, None))
                    with qc:
                        gc_t = mc.lm_head(x)
                        for blk in gc_t.chunk(2, dim=-1):
                            blk.masked_fill_(torch.zeros_like(blk, dtype=torch.bool), -10000.0)
                    qc.validate_output_logits(gc_t, expected_shape=(2, 3, 16))

                    # P1-R30-03(a): temp.fill_(2.0); temp.div_(denom) (denom=4.0) -> g / temp PASSES!
                    qa = Guard(*tables(mc, None))
                    with qa:
                        ga = mc.lm_head(x)
                        mc.temp.fill_(2.0)
                        mc.denom.fill_(4.0)
                        mc.temp.div_(mc.denom)
                        ya = ga / mc.temp
                    qa.validate_output_logits(ya, expected_shape=(2, 3, 16))

                    # P1-R30-03(b): temp.fill_(safe_f32) (0.5 fp32 -> bf16/fp16/fp32/fp64) -> g / temp PASSES!
                    qb = Guard(*tables(mc, None))
                    with qb:
                        gb = mc.lm_head(x)
                        mc.safe_f32.fill_(0.5)
                        mc.temp.fill_(mc.safe_f32)
                        yb = gb / mc.temp
                    qb.validate_output_logits(yb, expected_shape=(2, 3, 16))

                    # Interval tensor add/sub/rsub coverage
                    qad = Guard(*tables(mc, None))
                    with qad:
                        gad = mc.lm_head(x)
                        mc.temp.fill_(1.0)
                        mc.denom.fill_(0.5)
                        mc.temp.add_(mc.denom)
                        yad = gad / mc.temp
                    qad.validate_output_logits(yad, expected_shape=(2, 3, 16))

                # P1-R30-03(c): FP16 underflow via zero_+add_(1e-8) & fill_(1.0)+mul_(fp32(1e-8)) REJECTED!
                m16 = nn.Module()
                m16.lm_head = nn.Linear(4, 7, bias=False, device=dev, dtype=torch.float16)
                m16.register_buffer("temp", torch.full((), 1.0, device=dev, dtype=torch.float16))
                m16.register_buffer("tiny32", torch.full((), 1e-8, device=dev, dtype=torch.float32))
                x16 = torch.ones((2, 3, 4), device=dev, dtype=torch.float16)
                for bad_k in ("add_under", "sub_under", "mul_f32_under", "add_f32_under"):
                    q16 = Guard(*tables(m16, None))
                    with q16:
                        g16 = m16.lm_head(x16)
                        if bad_k == "add_under":
                            m16.temp.zero_()
                            m16.temp.add_(1e-8)
                        elif bad_k == "sub_under":
                            m16.temp.zero_()
                            m16.temp.sub_(1e-8)
                        elif bad_k == "mul_f32_under":
                            m16.tiny32.fill_(1e-8)
                            m16.temp.fill_(1.0)
                            m16.temp.mul_(m16.tiny32)
                        else:
                            m16.tiny32.fill_(1e-8)
                            m16.temp.zero_()
                            m16.temp.add_(m16.tiny32)
                        y16 = g16 / m16.temp
                    with pytest.raises(ValueError, match="readout bypass"):
                        q16.validate_output_logits(y16, expected_shape=(2, 3, 7))

    # P1-R30-04: Same-device/same-dtype aten.to under torch.inference_mode() MUST NOT add spurious backbone bytes!
    cfg_4 = MiniQwen2ConfigV80(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    prompt_4 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    head_4 = SharedBasisMTPHeadV80(32, 2, 4, 4).to(dtype=torch.float32)
    scfg_4 = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=16, init_vocab_cap=8, max_new_tokens=4, temperature=0.0)
    m4 = build_mini_qwen2_v80(cfg_4, seed=41).to(dtype=torch.float32)
    m4.model.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32))
    orig_n4 = m4.model.norm.forward

    def _norm_with_noop_to(h: torch.Tensor) -> torch.Tensor:
        _ = m4.model.inv_freq.to(device=h.device, dtype=torch.float32)
        return orig_n4(h)

    m4.model.norm.forward = _norm_with_noop_to  # type: ignore[method-assign]
    with torch.no_grad():
        r_ng = self_speculative_generate_v80(m4, head_4, prompt_4, config=scfg_4)
    with torch.inference_mode():
        r_im = self_speculative_generate_v80(m4, head_4, prompt_4, config=scfg_4)
    assert r_im.runtime_ledger.verify_backbone == r_ng.runtime_ledger.verify_backbone
    assert torch.equal(r_im.output_ids, r_ng.output_ids)
