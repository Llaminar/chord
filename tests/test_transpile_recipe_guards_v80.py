# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 16 adversarial guard, rollback-isolation, taint-persistence, and mutation-killer tests."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.dense_bridge_decode import BridgeDecodeConfigV80
from chord_v80.transpile_recipe import (
    MiniQwen2ConfigV80,
    MTPConfigV80,
    SelfSpecDecodeConfigV80,
    SharedBasisMTPHeadV80,
    TranspileRecipeConfigV80,
    apply_offline_value_hadamard_v80,
    build_mini_qwen2_v80,
    compose_hadamard_and_chord_bridge_v80,
    direct_greedy_generate_v80,
    run_lean_guided_transpile_v80,
    self_speculative_generate_v80,
)

_CFG_M = MiniQwen2ConfigV80(
    vocab_size=32,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
)
_PROMPT = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
_CAL = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.int64)
_SCFG = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5)


def test_r15_01_02_03_slot_isolated_rollback_bias_structure_and_partial_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R15-01 per-slot rollback & retry recovery, R15-02 bias structure/requires_grad, R15-03 partial discovery."""
    import chord_v80.transpile_recipe.offline_hadamard_and_bridge as ohb_mod

    orig_rot = ohb_mod._rotate_and_measure_layer_vo_v80

    # R15-01: Permanent & transient registration failures on layer 0 v_proj.bias MUST STILL restore layer 0 v/o weights
    # AND layer 1 bit-for-bit, AND keep a recoverable handle attached so retry succeeds after transient fault!
    for transient in (False, True):
        m = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        v0, o0 = m.model.layers[0].self_attn.v_proj, m.model.layers[0].self_attn.o_proj
        v0.bias.requires_grad_(False)
        o0.weight.requires_grad_(False)
        orig_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        orig_bp = v0.bias
        orig_reg = v0.register_parameter
        calls, fail_left = [0], [1 if transient else 99]

        def _flaky_reg(
            name: str, param: nn.Parameter | None, _fl: list[int] = fail_left, _orig: Any = orig_reg
        ) -> None:
            if name == "bias" and _fl[0] > 0:
                _fl[0] -= 1
                raise RuntimeError("forced_bias_reg_fail")
            _orig(name, param)

        def _corrupt(ref: Any, hd: torch.Tensor, _c: list[int] = calls, _v: Any = v0, _o: Any = o0) -> Any:
            r = orig_rot(ref, hd)
            _c[0] += 1
            if _c[0] == 2:
                _v.weight.requires_grad_(False)
                _o.weight.requires_grad_(True)
                del _v.bias
                _v.register_parameter = _flaky_reg  # type: ignore[method-assign]
            return r

        with monkeypatch.context() as mp:
            mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _corrupt)
            with pytest.raises(RuntimeError, match="forced_bias_reg_fail"):
                apply_offline_value_hadamard_v80(m)
        # Layer 0 v_proj.weight, o_proj.weight, AND layer 1 MUST ALREADY be restored bit-for-bit!
        assert torch.equal(v0.weight, orig_sd["model.layers.0.self_attn.v_proj.weight"])
        assert torch.equal(o0.weight, orig_sd["model.layers.0.self_attn.o_proj.weight"])
        assert torch.equal(m.model.layers[1].self_attn.v_proj.weight, orig_sd["model.layers.1.self_attn.v_proj.weight"])
        assert torch.equal(m.model.layers[1].self_attn.o_proj.weight, orig_sd["model.layers.1.self_attn.o_proj.weight"])
        assert v0.weight.requires_grad is True and o0.weight.requires_grad is False
        rec_hdl = getattr(m, "_chord_hadamard_handle", None)
        assert rec_hdl is not None and rec_hdl.active is True and rec_hdl.report.applied is False
        if transient:
            rec_hdl.restore()
            assert getattr(m, "_chord_hadamard_handle", None) is None
            assert v0.bias is orig_bp and v0.bias.requires_grad is False
            for k, val in orig_sd.items():
                assert torch.equal(m.state_dict()[k], val)

    # Also test v_weight and o_weight slot-isolated rollback failures (covers both weight except handlers!)
    for fail_slot in ("v_w", "o_w"):
        m_s = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        v0, o0 = m_s.model.layers[0].self_attn.v_proj, m_s.model.layers[0].self_attn.o_proj
        orig_vw0, orig_ow0 = v0.weight.detach().clone(), o0.weight.detach().clone()
        orig_vw1 = m_s.model.layers[1].self_attn.v_proj.weight.detach().clone()
        tgt = v0 if fail_slot == "v_w" else o0
        c_s = [0]

        def _boom_slot(ref: Any, hd: torch.Tensor, _c: list[int] = c_s, _t: Any = tgt) -> Any:
            r = orig_rot(ref, hd)
            _c[0] += 1
            if _c[0] == 2:
                del _t.weight
                _t.register_parameter = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("slot_boom"))
            return r

        with monkeypatch.context() as mp:
            mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _boom_slot)
            with pytest.raises(RuntimeError, match="slot_boom"):
                apply_offline_value_hadamard_v80(m_s)
        assert torch.equal(m_s.model.layers[1].self_attn.v_proj.weight, orig_vw1)
        if fail_slot == "v_w":
            assert torch.equal(o0.weight, orig_ow0)
        else:
            assert torch.equal(v0.weight, orig_vw0)

    # R15-02a: Plain bias=None attribute MUST NOT be deleted on normal apply + restore!
    m_plain = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    v_pl = m_plain.model.layers[0].self_attn.v_proj
    v_pl._parameters.pop("bias", None)
    v_pl.__dict__["bias"] = None
    hdl_pl = apply_offline_value_hadamard_v80(m_plain)
    hdl_pl.restore()
    assert "bias" not in v_pl._parameters and "bias" in v_pl.__dict__ and v_pl.bias is None
    _ = m_plain(_PROMPT)

    # R15-02b/c: Deleting an originally registered bias=None slot OR flipping requires_grad is caught & restored!
    m_none = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    v_n, o_n = m_none.model.layers[0].self_attn.v_proj, m_none.model.layers[0].self_attn.o_proj
    v_n.register_parameter("bias", None)
    v_n.weight.requires_grad_(False)
    o_n.weight.requires_grad_(False)
    c_n = [0]

    def _del_none_slot(ref: Any, hd: torch.Tensor) -> Any:
        r = orig_rot(ref, hd)
        c_n[0] += 1
        if c_n[0] == 2:
            v_n.weight.requires_grad_(True)
            o_n.weight.requires_grad_(True)
            del v_n.bias
        return r

    with monkeypatch.context() as mp:
        mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _del_none_slot)
        with pytest.raises(RuntimeError, match="bias registration changed"):
            apply_offline_value_hadamard_v80(m_none)
    assert "bias" in v_n._parameters and v_n._parameters["bias"] is None
    assert v_n.weight.requires_grad is False and o_n.weight.requires_grad is False

    # R15-03: Custom non-nn.Linear projection on 1 of 2 layers MUST fail closed (no silent partial rotation!)
    class _CustomProj(nn.Module):
        def __init__(self, lin: nn.Linear) -> None:
            super().__init__()
            self.weight = nn.Parameter(lin.weight.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.weight)

    m_part = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_part.model.layers[1].self_attn.v_proj = _CustomProj(m_part.model.layers[1].self_attn.v_proj)
    with pytest.raises(ValueError, match="Partial attention-layer discovery"):
        apply_offline_value_hadamard_v80(m_part)
    with pytest.raises(ValueError, match="Partial attention-layer discovery"):
        compose_hadamard_and_chord_bridge_v80(m_part, BridgeDecodeConfigV80(max_seq_len=64, use_cuda_graph=False))


def test_r15_04_06_07_indexed_rmw_byte_spans_and_mutation_killers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R15-04 index_put_(accumulate=True)/scatter_(reduce), R15-06 byte-spans/emb/lm copy, R15-07 A05/N15/N16/N17."""
    h_r4 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)

    # R15-04: index_put_(accumulate=False) 1x overwrite vs index_put_(accumulate=True) 2x RMW (kwarg & pos arg 3)
    # + crossover flip at fixed baseline 106,016 B + scatter_ overwrite vs scatter_(reduce="add") RMW!
    for mode, exp_delta in (
        ("ip_over", 128),
        ("ip_acc_kw", 256),
        ("ip_acc_pos", 256),
        ("sc_over", 128),
        ("sc_add", 256),
    ):
        m = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m.model.register_buffer("dst_b", torch.zeros(32, dtype=torch.float32))
        idx_t = torch.arange(32, dtype=torch.int64)
        vals_t = torch.ones(32, dtype=torch.float32)
        onf = m.model.norm.forward

        def _f_rmw(
            x: torch.Tensor, _m: str = mode, _f: Any = onf, _buf: Any = m.model.dst_b, _i: Any = idx_t, _v: Any = vals_t
        ) -> torch.Tensor:
            if _m == "ip_over":
                _buf.index_put_((_i,), _v, accumulate=False)
            elif _m == "ip_acc_kw":
                _buf.index_put_((_i,), _v, accumulate=True)
            elif _m == "ip_acc_pos":
                torch.ops.aten.index_put_.default(_buf, [_i], _v, True)
            elif _m == "sc_over":
                _buf.scatter_(0, _i, _v)
            else:
                _buf.scatter_reduce_(0, _i, _v, reduce="sum")
            return _f(x)

        m.model.norm.forward = _f_rmw  # type: ignore[method-assign]
        res = self_speculative_generate_v80(m, h_r4, _PROMPT, config=_SCFG)
        assert res.runtime_ledger.verify_backbone == 74880 + exp_delta

    # Exact R15-04 crossover flip witness: midpoint between overwrite (1x) and accumulate=True (2x) flips PASS -> FAIL!
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    co_res: dict[bool, Any] = {}
    for acc_flag in (False, True):
        m_co = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m_co.model.register_buffer("dst_b", torch.zeros(32, dtype=torch.float32))
        m_co.model.register_buffer("idx_b", torch.arange(32, dtype=torch.int64))
        m_co.model.register_buffer("val_b", torch.ones(32, dtype=torch.float32))
        onf_co = m_co.model.norm.forward

        def _f_co(x: torch.Tensor, _m: Any = m_co, _f: Any = onf_co, _acc: bool = acc_flag) -> torch.Tensor:
            _m.model.dst_b.index_put_((_m.model.idx_b,), _m.model.val_b, accumulate=_acc)
            return _f(x)

        m_co.model.norm.forward = _f_co  # type: ignore[method-assign]
        co_res[acc_flag] = self_speculative_generate_v80(
            m_co, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=106016
        )
    assert co_res[False].runtime_ledger.verify_backbone == 74880 + 512
    assert co_res[True].runtime_ledger.verify_backbone == 74880 + 640
    assert co_res[False].crossover_gate["passes"] is True
    assert co_res[True].crossover_gate["passes"] is False

    # R15-06a: Disjoint 128-byte aux buffer packed inside embed_tokens.weight's backing storage MUST charge +128 B/cyc!
    m_pk = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_sep = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    big = torch.zeros(32 * 32 + 32, dtype=torch.float32)
    with torch.no_grad():
        big[: 32 * 32].copy_(m_pk.model.embed_tokens.weight.reshape(-1))
        big[32 * 32 :].fill_(0.0)
    m_pk.model.embed_tokens.weight = nn.Parameter(big[: 32 * 32].view(32, 32))
    m_pk.model.register_buffer("pk_aux", big[32 * 32 :])
    m_sep.model.register_buffer("pk_aux", torch.zeros(32, dtype=torch.float32))
    on_pk, on_sep = m_pk.model.norm.forward, m_sep.model.norm.forward
    m_pk.model.norm.forward = lambda x: on_pk(x) + m_pk.model.pk_aux  # type: ignore[method-assign]
    m_sep.model.norm.forward = lambda x: on_sep(x) + m_sep.model.pk_aux  # type: ignore[method-assign]
    d_pk = self_speculative_generate_v80(m_pk, h_r4, _PROMPT, config=_SCFG)
    d_sep = self_speculative_generate_v80(m_sep, h_r4, _PROMPT, config=_SCFG)
    assert d_pk.runtime_ledger.verify_backbone == d_sep.runtime_ledger.verify_backbone == 74880 + 128
    assert d_pk.executed_totals.total_traffic == d_sep.executed_totals.total_traffic

    # R15-06b: Non-embedding full read of embed_tokens.weight MUST be charged (+4,096 B/cyc)!
    m_er = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    on_er = m_er.model.norm.forward
    m_er.model.norm.forward = lambda x: on_er(x) + 0.0 * m_er.model.embed_tokens.weight.sum()
    d_er = self_speculative_generate_v80(m_er, h_r4, _PROMPT, config=_SCFG)
    assert d_er.runtime_ledger.verify_backbone == 74880 + 4096

    # R15-06c & R16-05: Registered auxiliary buffer inside lm_head receiving copy_(lm_head.weight) charges BOTH
    # +4,096 B/cyc destination write AND +4,096 B/cyc primary LM source read (+8,192 B/cyc)!
    m_cp = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_cp.lm_head.register_buffer("aux_w", torch.zeros_like(m_cp.lm_head.weight))
    ol_cp = m_cp.lm_head.forward

    def _lm_cp(x: torch.Tensor) -> torch.Tensor:
        m_cp.lm_head.aux_w.copy_(m_cp.lm_head.weight)
        return ol_cp(x)

    m_cp.lm_head.forward = _lm_cp  # type: ignore[method-assign]
    d_cp = self_speculative_generate_v80(m_cp, h_r4, _PROMPT, config=_SCFG)
    assert d_cp.runtime_ledger.verify_backbone == 74880 + 8192
    assert d_cp.executed_totals.verify_backbone == d_cp.verify_cycles * (74880 + 8192)

    # R15-07 Killers: A05 (+256 B selected backbone payload), N16 (embed_tokens subtree +128 B), N17 (copy_ 1x)!
    m_a05 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_a05.model.register_buffer("bb_tbl", torch.zeros((32, 32), dtype=torch.float32))
    idx_2 = torch.tensor([0, 1], dtype=torch.int64)
    on_a05 = m_a05.model.norm.forward

    def _a05_norm(x: torch.Tensor) -> torch.Tensor:
        _ = torch.index_select(m_a05.model.bb_tbl, 0, idx_2)
        return on_a05(x)

    m_a05.model.norm.forward = _a05_norm  # type: ignore[method-assign]
    r_a05 = self_speculative_generate_v80(m_a05, h_r4, _PROMPT, config=_SCFG)
    assert r_a05.runtime_ledger.verify_backbone == 74880 + 256

    m_n16 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_n16.model.embed_tokens.register_buffer("emb_aux", torch.zeros(32, dtype=torch.float32))
    oe_16 = m_n16.model.embed_tokens.forward
    m_n16.model.embed_tokens.forward = lambda ids: oe_16(ids) + m_n16.model.embed_tokens.emb_aux
    r_n16 = self_speculative_generate_v80(m_n16, h_r4, _PROMPT, config=_SCFG)
    assert r_n16.runtime_ledger.verify_backbone == 74880 + 128

    m_n17 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_n17.model.register_buffer("cp_buf", torch.zeros(32, dtype=torch.float32))
    src_17 = torch.ones(32, dtype=torch.float32)
    on_17 = m_n17.model.norm.forward

    def _n17_norm(x: torch.Tensor) -> torch.Tensor:
        m_n17.model.cp_buf.copy_(src_17)
        return on_17(x)

    m_n17.model.norm.forward = _n17_norm  # type: ignore[method-assign]
    r_n17 = self_speculative_generate_v80(m_n17, h_r4, _PROMPT, config=_SCFG)
    assert r_n17.runtime_ledger.verify_backbone == 74880 + 128

    # N15: Cyclic graph with apply_hadamard=False MUST reject BEFORE save_mtp_head_v80 (save_calls == 0)!
    import chord_v80.transpile_recipe.recipe as recipe_mod

    save_calls = [0]
    orig_save = recipe_mod.save_mtp_head_v80

    def _spy_save(*a: Any, **kw: Any) -> Any:
        save_calls[0] += 1
        return orig_save(*a, **kw)

    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    for loc in ("root", "inner", "embed"):
        m_c = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        node = m_c if loc == "root" else (m_c.model if loc == "inner" else m_c.model.embed_tokens)
        node._modules["cyc"] = node
        ck = tmp_path / f"n15_{loc}.pt"
        rc = TranspileRecipeConfigV80(
            apply_hadamard=False, mtp_config=mc4, decode_config=_SCFG, mtp_checkpoint_path=str(ck),
        )
        with monkeypatch.context() as mp:
            mp.setattr(recipe_mod, "save_mtp_head_v80", _spy_save)
            with pytest.raises(ValueError, match="Cyclic nn.Module graph"):
                run_lean_guided_transpile_v80(m_c, _CAL, _PROMPT, config=rc)
        assert not ck.exists()
    assert save_calls[0] == 0


def test_r15_05_all_seven_lm_contraction_and_cross_forward_cache_casts_rejected() -> None:
    """R15-05: Reject all 7 contraction/cache LM-weight casts while preserving _CastingLMHead & tied embeddings."""
    h_r4 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)

    def _build_single_coord_witness() -> nn.Module:
        m = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[0, 0] = 1.0
            m.lm_head.weight[1, 0] = 1.0 + 2.0**-9
            for lyr in m.model.layers:
                for p in lyr.parameters():
                    p.zero_()
            m.model.norm.weight.fill_(1.0)
            m.model.embed_tokens.weight.zero_()
            m.model.embed_tokens.weight[:, 0] = 1.0
        return m

    # All 7 R15-05 bypass paths + widened-then-consumed contraction + cross-forward cached contraction!
    paths = ("wi", "iw", "addmm", "bmm", "linear", "embed", "cache_add", "cache_wi", "widen_use")
    for kind in paths:
        m = _build_single_coord_witness()
        lm = m.lm_head
        eye_d = torch.eye(32, dtype=torch.float32)
        z_v = torch.zeros((32, 32), dtype=torch.float32)
        idx_v = torch.arange(32, dtype=torch.int64)
        state: dict[str, torch.Tensor | None] = {"cached": None}

        def _adv_lm(
            x: torch.Tensor,
            _k: str = kind,
            _l: nn.Linear = lm,
            _eye: torch.Tensor = eye_d,
            _z: torch.Tensor = z_v,
            _iv: torch.Tensor = idx_v,
            _st: dict[str, torch.Tensor | None] = state,
        ) -> torch.Tensor:
            w = _l.weight
            if _k == "wi":
                w2 = (w @ _eye).bfloat16().float()
            elif _k == "iw":
                w2 = (_eye @ w).bfloat16().float()
            elif _k == "addmm":
                w2 = torch.addmm(_z, w, _eye).bfloat16().float()
            elif _k == "bmm":
                w2 = torch.bmm(w.unsqueeze(0), _eye.unsqueeze(0))[0].bfloat16().float()
            elif _k == "linear":
                w2 = torch.nn.functional.linear(w, _eye).bfloat16().float()
            elif _k == "embed":
                w2 = torch.nn.functional.embedding(_iv, w).bfloat16().float()
            elif _k == "widen_use":
                w_dbl = (w @ _eye).double()
                return torch.nn.functional.linear(x.double(), w_dbl).float()
            else:
                if _st["cached"] is None:
                    _st["cached"] = (w + 0.0) if _k == "cache_add" else (w @ _eye)
                    return torch.nn.functional.linear(x, w)
                cached = _st["cached"]
                assert cached is not None
                w2 = cached.bfloat16().float()
            return torch.nn.functional.linear(x, w2)

        lm.forward = _adv_lm  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m, h_r4, _PROMPT, config=_SCFG)

    # Cross-stage cache: Stage 0 dense baseline caches (W + 0.0), Stage 3 casts cached weight -> REJECTED!
    m_cs = _build_single_coord_witness()
    lm_cs = m_cs.lm_head
    st_cs: dict[str, torch.Tensor | None] = {"w": None, "calls": 0}  # type: ignore[dict-item]

    def _cs_lm(x: torch.Tensor) -> torch.Tensor:
        w = lm_cs.weight
        if st_cs["w"] is None:
            st_cs["w"] = w + 0.0
            return torch.nn.functional.linear(x, w)
        if int(x.shape[1]) > 1 and st_cs["calls"]:  # trigger cast during Stage 3 verify!
            cached_w = st_cs["w"]
            assert cached_w is not None
            return torch.nn.functional.linear(x, cached_w.bfloat16().float())
        st_cs["calls"] = 1  # type: ignore[assignment]
        return torch.nn.functional.linear(x, w)

    lm_cs.forward = _cs_lm  # type: ignore[method-assign]
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc = BridgeDecodeConfigV80(max_seq_len=64, page_size=4, local_window=4, use_cuda_graph=False)
    rc_cs = TranspileRecipeConfigV80(
        context_len=64, apply_hadamard=False, bridge_config=bc, mtp_config=mc4,
        decode_config=_SCFG, verify_greedy_parity=True, restore_model_after_run=True,
    )
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        run_lean_guided_transpile_v80(m_cs, _CAL, _PROMPT, config=rc_cs)

    # Positive control + R16-08e: tied BF16 embeddings work cleanly & assert EXACT 0 backbone double-charge!
    m_tied = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    m_tied.lm_head.weight = m_tied.model.embed_tokens.weight
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
    d_tied = self_speculative_generate_v80(m_tied, h_bf, _PROMPT, config=_SCFG)
    ref_tied = direct_greedy_generate_v80(m_tied, _PROMPT, _SCFG.max_new_tokens)
    assert torch.equal(d_tied.output_ids, ref_tied)
    assert d_tied.runtime_ledger.verify_backbone == 37440


def test_r16_01_to_08_tied_taint_stage2_vaddr_strided_lm_reads_and_survivor_killers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R16-01..R16-08: tied emb escape, Stage 2 cache, offset storage base, strided aux, LM reads, bias & 5 killers."""
    import chord_v80.transpile_recipe.offline_hadamard_and_bridge as ohb_mod

    h_r4 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    orig_rot = ohb_mod._rotate_and_measure_layer_vo_v80

    def _single_coord_model(*, tied: bool = False) -> nn.Module:
        m = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[0, 0] = 1.0
            m.lm_head.weight[1, 0] = 1.0 + 2.0**-9
            for lyr in m.model.layers:
                for p in lyr.parameters():
                    p.zero_()
            m.model.norm.weight.fill_(1.0)
            if tied:
                m.model.embed_tokens.weight = m.lm_head.weight
            else:
                m.model.embed_tokens.weight.zero_()
                m.model.embed_tokens.weight[:, 0] = 1.0
        return m

    # R16-01: Tied embed_tokens(step_input_ids) with identity prompt 0..31 cached & cast -> REJECTED!
    id_prompt = torch.arange(32, dtype=torch.int64).unsqueeze(0)
    for tmode in ("cache_emb", "explicit_emb", "widen_tied_proj"):
        m_t1 = _single_coord_model(tied=True)
        if tmode == "widen_tied_proj":
            m_t1 = m_t1.to(dtype=torch.bfloat16)
            h_u = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
        else:
            h_u = h_r4
        oe1, ol1 = m_t1.model.embed_tokens.forward, m_t1.lm_head.forward
        box: dict[str, torch.Tensor | None] = {"w": None}

        def _cap_emb(
            ids: torch.Tensor, _oe: Any = oe1, _b: dict[str, Any] = box, _tm: str = tmode, _m: Any = m_t1
        ) -> torch.Tensor:
            out = _oe(ids)
            if _b["w"] is None and int(ids.shape[1]) == 32:
                _b["w"] = out[0] if _tm != "explicit_emb" else torch.nn.functional.embedding(ids, _m.lm_head.weight)[0]
            return out

        def _use_emb(x: torch.Tensor, _ol: Any = ol1, _b: dict[str, Any] = box, _tm: str = tmode) -> torch.Tensor:
            cw = _b["w"]
            if cw is not None:
                if _tm == "widen_tied_proj":
                    return torch.nn.functional.linear(x.float(), cw.float()).to(x.dtype)
                return torch.nn.functional.linear(x, cw.bfloat16().float())
            return _ol(x)

        m_t1.model.embed_tokens.forward = _cap_emb  # type: ignore[method-assign]
        m_t1.lm_head.forward = _use_emb  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m_t1, h_u, id_prompt, config=_SCFG)

    # R16-02: Stage 2 calibration materializes & caches lm_head.weight + 0.0 -> rejected in Stage 3 (parity=False)!
    m_s2 = _single_coord_model(tied=False)
    on_s2, ol_s2 = m_s2.model.norm.forward, m_s2.lm_head.forward
    s2_box: dict[str, torch.Tensor | None] = {"w": None}

    def _s2_norm(x: torch.Tensor) -> torch.Tensor:
        if s2_box["w"] is None:
            s2_box["w"] = m_s2.lm_head.weight + 0.0
        return on_s2(x)

    def _s2_lm(x: torch.Tensor) -> torch.Tensor:
        cw = s2_box["w"]
        if cw is not None and int(x.shape[1]) > 1:
            return torch.nn.functional.linear(x, cw.bfloat16().float())
        return ol_s2(x)

    m_s2.model.norm.forward = _s2_norm  # type: ignore[method-assign]
    m_s2.lm_head.forward = _s2_lm  # type: ignore[method-assign]
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc64 = BridgeDecodeConfigV80(max_seq_len=64, page_size=4, local_window=4, use_cuda_graph=False)
    rc_s2 = TranspileRecipeConfigV80(
        context_len=64, apply_hadamard=False, bridge_config=bc64, mtp_config=mc4,
        decode_config=_SCFG, verify_greedy_parity=False, restore_model_after_run=True,
    )
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        run_lean_guided_transpile_v80(m_s2, _CAL, _PROMPT, config=rc_s2)

    # R16-03: Identical virtual address with +4-byte shifted storage base (unregistered AND registered buffer!)
    for reg_buf in (False, True):
        m_off = _single_coord_model(tied=False)
        raw = bytearray((32 * 32 + 1) * 4)
        w_view = torch.frombuffer(raw, dtype=torch.float32, count=32 * 32 + 1, offset=0)[1:].view(32, 32)
        alias_view = torch.frombuffer(raw, dtype=torch.float32, count=32 * 32, offset=4).view(32, 32)
        with torch.no_grad():
            w_view.copy_(m_off.lm_head.weight)
        assert w_view.data_ptr() == alias_view.data_ptr()
        assert w_view.untyped_storage().data_ptr() != alias_view.untyped_storage().data_ptr()
        m_off.lm_head.weight = nn.Parameter(w_view)
        if reg_buf:
            m_off.lm_head.register_buffer("off_alias", alias_view)
        m_off.lm_head.forward = lambda x, _a=alias_view: torch.nn.functional.linear(x, _a.bfloat16().float())
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m_off, h_r4, _PROMPT, config=_SCFG)

    # R16-04: Disjoint strided [32, 33] column-32 aux buffer MUST charge exact +128 B/cyc (+512 B, flips crossover!)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    for op_kind in ("zero", "copy"):
        m_st = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        big2d = torch.zeros((32, 33), dtype=torch.float32)
        with torch.no_grad():
            big2d[:, :32].copy_(m_st.model.embed_tokens.weight)
        m_st.model.embed_tokens.weight = nn.Parameter(big2d[:, :32])
        m_st.model.register_buffer("col_aux", big2d[:, 32])
        src32 = torch.ones(32, dtype=torch.float32)
        on_st = m_st.model.norm.forward

        def _st_norm(
            x: torch.Tensor, _ok: str = op_kind, _m: Any = m_st, _f: Any = on_st, _s: Any = src32
        ) -> torch.Tensor:
            if _ok == "zero":
                _m.model.col_aux.zero_()
            else:
                _m.model.col_aux.copy_(_s)
            return _f(x)

        m_st.model.norm.forward = _st_norm  # type: ignore[method-assign]
        r_st = self_speculative_generate_v80(m_st, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r_st.runtime_ledger.verify_backbone == 74880 + 128
        assert r_st.crossover_gate["passes"] is False

    # R16-05: Non-projection primary LM read (lm_head.weight.sum()) charges +4,096 B/cyc (+16,384 B, flips crossover!)
    m_lmr = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    on_lmr = m_lmr.model.norm.forward
    m_lmr.model.norm.forward = lambda x: on_lmr(x) + 0.0 * m_lmr.lm_head.weight.sum()  # type: ignore[method-assign]
    r_lmr = self_speculative_generate_v80(m_lmr, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r_lmr.runtime_ledger.verify_backbone == 74880 + 4096
    assert r_lmr.crossover_gate["passes"] is False

    # R16-06: Deleting param_tensor bias + assigning plain bias=None recovers cleanly (0 KeyError!)
    # + R16-08a: Mutating v_proj.bias.requires_grad=False -> True (without deleting bias!) restores False!
    for bcase in ("plain_none_conflict", "bias_req_grad_flip"):
        m_r6 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        v0 = m_r6.model.layers[0].self_attn.v_proj
        v0.bias.requires_grad_(False)
        orig_bp, orig_bv = v0.bias, v0.bias.detach().clone()
        c_r6 = [0]

        def _mut_r6(ref: Any, hd: torch.Tensor, _bc: str = bcase, _v: Any = v0, _c: list[int] = c_r6) -> Any:
            r = orig_rot(ref, hd)
            _c[0] += 1
            if _c[0] == 2:
                if _bc == "plain_none_conflict":
                    del _v.bias
                    _v.__dict__["bias"] = None
                else:
                    _v.bias.requires_grad_(True)
                    _v.weight.add_(0.5)
            return r

        with monkeypatch.context() as mp:
            mp.setattr(ohb_mod, "_rotate_and_measure_layer_vo_v80", _mut_r6)
            with pytest.raises(RuntimeError):
                apply_offline_value_hadamard_v80(m_r6)
        assert v0.bias is orig_bp and v0.bias.requires_grad is False and torch.equal(v0.bias, orig_bv)
        assert getattr(m_r6, "_chord_hadamard_handle", None) is None

    # R16-07: Unregistered plain tensor v_proj.bias rejected BEFORE mutation!
    m_pt = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    v_pt = m_pt.model.layers[0].self_attn.v_proj
    orig_w_pt = v_pt.weight.detach().clone()
    v_pt._parameters.pop("bias", None)
    v_pt.__dict__["bias"] = torch.ones(16, dtype=torch.float32)
    with pytest.raises(ValueError, match="Unregistered non-Parameter v_proj.bias"):
        apply_offline_value_hadamard_v80(m_pt)
    assert torch.equal(v_pt.weight, orig_w_pt)

    # R16-08b: compose_hadamard_and_chord_bridge_v80(..., apply_hadamard=False) rejects partial non-Linear discovery!
    class _NonLinProj(nn.Module):
        def __init__(self, lin: nn.Linear) -> None:
            super().__init__()
            self.weight = nn.Parameter(lin.weight.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.weight)

    m_p2 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_p2.model.layers[1].self_attn.v_proj = _NonLinProj(m_p2.model.layers[1].self_attn.v_proj)
    with pytest.raises(ValueError, match="Partial attention-layer discovery"):
        compose_hadamard_and_chord_bridge_v80(m_p2, bc64, apply_hadamard=False)

    # R16-08c/d: Actual scatter_(reduce="add") RMW (2,560 B -> FAIL) & _index_put_impl_(False) (2,048 B -> PASS)!
    for k8, exp_b, exp_pass in (("scatter_add", 640, False), ("impl_overwrite", 512, True)):
        m8 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m8.model.register_buffer("dst_b", torch.zeros(32, dtype=torch.float32))
        m8.model.register_buffer("idx_b", torch.arange(32, dtype=torch.int64))
        m8.model.register_buffer("val_b", torch.ones(32, dtype=torch.float32))
        on8 = m8.model.norm.forward

        def _f8(x: torch.Tensor, _k: str = k8, _m: Any = m8, _f: Any = on8) -> torch.Tensor:
            if _k == "scatter_add":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    _m.model.dst_b.scatter_(0, _m.model.idx_b, _m.model.val_b, reduce="add")
            else:
                torch.ops.aten._index_put_impl_.default(_m.model.dst_b, [_m.model.idx_b], _m.model.val_b, False)
            return _f(x)

        m8.model.norm.forward = _f8  # type: ignore[method-assign]
        r8 = self_speculative_generate_v80(m8, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=106016)
        assert r8.runtime_ledger.verify_backbone == 74880 + exp_b
        assert r8.crossover_gate["passes"] is exp_pass

    # Direct strided-layout overlap & virtual-address table unit checks (dense, strided, broadcast, >65536, meta)!
    from chord_v80.transpile_recipe.span_index import (
        _AddrSpanTableV80,
        _layouts_overlap_v80,
        _tensor_byte_span_v80,
        _tensor_layout_v80,
    )

    base2d = torch.zeros((8, 9), dtype=torch.float32)
    l_cols = _tensor_layout_v80(base2d[:, :8])
    l_last = _tensor_layout_v80(base2d[:, 8])
    l_ovlp = _tensor_layout_v80(base2d[:, 4:9])
    l_bcast = _tensor_layout_v80(base2d[0:1, :4].expand(4, 4))
    l_coal = _tensor_layout_v80(torch.as_strided(base2d, (4, 3), (2, 1)))
    assert l_cols is not None and l_last is not None and l_ovlp is not None
    assert l_bcast is not None and l_coal is not None
    assert _layouts_overlap_v80(l_cols[1], l_last[1]) is False
    assert _layouts_overlap_v80(l_cols[1], l_ovlp[1]) is True
    assert _layouts_overlap_v80(l_cols[1], l_bcast[1]) is True
    assert _layouts_overlap_v80(l_cols[1], l_coal[1]) is True
    # Negative-stride layout tuple & O(1) same-stride periodic 70,000-row disjointness + fail-closed >65536 multi-dim!
    p0 = int(base2d.data_ptr())
    neg_lay = (p0, p0 + 16, p0 + 12, (4,), (-1,), 4, False)
    assert _layouts_overlap_v80(l_cols[1], neg_lay) is True
    # R17-03: 70,000-row same-stride periodic disjointness (O(1)) vs indeterminate 2D >65536 fail-closed ValueError!
    per_a = (p0, p0 + 70000 * 132, p0, (70000, 32), (33, 1), 4, False)
    per_b = (p0 + 128, p0 + 70000 * 132, p0 + 128, (70000,), (33,), 4, False)
    assert _layouts_overlap_v80(per_a, per_b) is False
    per_ov = (p0 + 64, p0 + 70000 * 132, p0 + 64, (70000,), (33,), 4, False)
    assert _layouts_overlap_v80(per_a, per_ov) is True
    huge_2d_a = (p0, p0 + 300 * 4000 * 4, p0, (300, 300), (4000, 3), 4, False)
    huge_2d_b = (p0 + 4, p0 + 300 * 4000 * 4, p0 + 4, (300, 300), (4000, 5), 4, False)
    with pytest.raises(ValueError, match="Indeterminate strided memory overlap"):
        _layouts_overlap_v80(huge_2d_a, huge_2d_b)
    meta_t = torch.empty((4,), device="meta", dtype=torch.float32)
    meta_lay = _tensor_layout_v80(meta_t)
    assert _tensor_byte_span_v80(meta_t) is None and meta_lay is not None and meta_lay[0].startswith("fake:meta:")
    assert _tensor_layout_v80(torch.empty(0, dtype=torch.float32)) is None
    tbl = _AddrSpanTableV80()
    tbl.add(meta_t)
    assert tbl.overlaps_tensor(meta_t) is True
    assert tbl.overlaps_layout("cuda:9", l_cols[1]) is False
    # Tied FP32 -> FP64 -> BF16 (tag 4 -> wrong dtype) rejected cleanly!
    m_t4 = _single_coord_model(tied=True)
    oe4, ol4 = m_t4.model.embed_tokens.forward, m_t4.lm_head.forward
    b4: dict[str, torch.Tensor | None] = {"w": None}

    def _cap4(ids: torch.Tensor) -> torch.Tensor:
        o = oe4(ids)
        b4["w"] = o[0].double().bfloat16().float()
        return o

    m_t4.model.embed_tokens.forward = _cap4  # type: ignore[method-assign]
    m_t4.lm_head.forward = ol4  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        self_speculative_generate_v80(m_t4, h_r4, id_prompt, config=_SCFG)


def test_r17_01_to_06_identity_proj_dense_shortcut_65537_partial_parent_lm_rmw_and_shape_only() -> None:
    """R17-01..R17-06: identity/q_proj tied escape, dense shortcut, 65537 segs, partial parent, LM RMW, shape-only."""
    from chord_v80.transpile_recipe.span_index import _layouts_overlap_v80, _tensor_layout_v80

    h_r4 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    id_prompt = torch.arange(32, dtype=torch.int64).unsqueeze(0)

    # R17-01: Tied embedding output passed through registered identity matrix OR identity q_proj, then BF16-cast!
    for pmode in ("reg_eye", "id_qproj"):
        m1 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m1.lm_head.weight.zero_()
            m1.lm_head.weight[0, 0] = 1.0
            m1.lm_head.weight[1, 0] = 1.0 + 2.0**-9
            for lyr in m1.model.layers:
                for p in lyr.parameters():
                    p.zero_()
            m1.model.norm.weight.fill_(1.0)
            m1.model.embed_tokens.weight = m1.lm_head.weight
            if pmode == "reg_eye":
                m1.model.register_buffer("reg_eye", torch.eye(32, dtype=torch.float32))
            else:
                m1.model.layers[0].self_attn.q_proj.weight.copy_(torch.eye(32, dtype=torch.float32))
        oe1, ol1 = m1.model.embed_tokens.forward, m1.lm_head.forward
        box1: dict[str, torch.Tensor | None] = {"w": None}

        def _cap1(
            ids: torch.Tensor, _oe: Any = oe1, _m: Any = m1, _pm: str = pmode, _b: dict[str, Any] = box1
        ) -> torch.Tensor:
            o = _oe(ids)
            if _b["w"] is None and int(ids.shape[1]) == 32:
                _b["w"] = (
                    torch.nn.functional.linear(o[0], _m.model.reg_eye)
                    if _pm == "reg_eye"
                    else _m.model.layers[0].self_attn.q_proj(o[0])
                )
            return o

        def _use1(x: torch.Tensor, _ol: Any = ol1, _b: dict[str, Any] = box1) -> torch.Tensor:
            if _b["w"] is not None and int(x.shape[1]) > 1:
                return torch.nn.functional.linear(x, _b["w"].bfloat16().float())
            return _ol(x)

        m1.model.embed_tokens.forward = _cap1  # type: ignore[method-assign]
        m1.lm_head.forward = _use1  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m1, h_r4, id_prompt, config=_SCFG)

    # Positive control: tied BF16 model WITH ChordBridge FP32 KV cache passes with exact greedy parity!
    m_tbf = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    m_tbf.lm_head.weight = m_tbf.model.embed_tokens.weight
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc_fp32 = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=4, min_cross_level=4, kv_dtype=torch.float32, use_cuda_graph=False
    )
    art_tbf = run_lean_guided_transpile_v80(
        m_tbf, _CAL, _PROMPT,
        config=TranspileRecipeConfigV80(
            context_len=64, apply_hadamard=False, bridge_config=bc_fp32, mtp_config=mc4,
            decode_config=_SCFG, verify_greedy_parity=True, restore_model_after_run=True,
        ),
    )
    assert art_tbf.spec_vs_installed_target_parity_exact is True

    # R17-02: (3, 3) strides (2, 2) is NOT dense (disjoint from odd holes!), AND (32, 32) strides (3, 30) in decode!
    buf9 = torch.zeros(9, dtype=torch.float32)
    l_s33 = _tensor_layout_v80(torch.as_strided(buf9, (3, 3), (2, 2)))
    l_odd = _tensor_layout_v80(torch.as_strided(buf9, (4,), (2,), storage_offset=1))
    assert l_s33 is not None and l_odd is not None
    assert l_s33[1][6] is False
    assert _layouts_overlap_v80(l_s33[1], l_odd[1]) is False

    m_s30 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    hole_buf = torch.zeros(31 * 3 + 31 * 30 + 1, dtype=torch.float32)
    emb_s30 = torch.as_strided(hole_buf, (32, 32), (3, 30))
    aux_hole = torch.as_strided(hole_buf, (32,), (3,), storage_offset=1)
    with torch.no_grad():
        emb_s30.copy_(m_s30.model.embed_tokens.weight)
    m_s30.model.embed_tokens.weight = nn.Parameter(emb_s30)
    m_s30.model.register_buffer("hole_aux", aux_hole)
    on_s30 = m_s30.model.norm.forward

    def _f_s30(x: torch.Tensor) -> torch.Tensor:
        m_s30.model.hole_aux.zero_()
        return on_s30(x)

    m_s30.model.norm.forward = _f_s30  # type: ignore[method-assign]
    r_s30 = self_speculative_generate_v80(m_s30, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r_s30.runtime_ledger.verify_backbone == 74880 + 128
    assert r_s30.crossover_gate["passes"] is False

    # R17-03: 65,537-segment disjoint registered auxiliary column MUST charge +512 B (no lossy fallback!)
    m_65k = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    big65k = torch.zeros((65537, 33), dtype=torch.float32)
    with torch.no_grad():
        big65k[:32, :32].copy_(m_65k.model.embed_tokens.weight)
    m_65k.model.embed_tokens.weight = nn.Parameter(big65k[:32, :32])
    m_65k.model.register_buffer("aux65k", big65k[:, 32])
    on_65k = m_65k.model.norm.forward

    def _f_65k(x: torch.Tensor) -> torch.Tensor:
        m_65k.model.aux65k[:32].zero_()
        return on_65k(x)

    m_65k.model.norm.forward = _f_65k  # type: ignore[method-assign]
    r_65k = self_speculative_generate_v80(m_65k, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r_65k.runtime_ledger.verify_backbone == 74880 + 128
    assert r_65k.crossover_gate["passes"] is False

    # R17-04: Full [32, 33] parent registered as buffer, cols 0..31 used for embed_tokens, col 32 overwritten!
    m_par = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    par2d = torch.zeros((32, 33), dtype=torch.float32)
    with torch.no_grad():
        par2d[:, :32].copy_(m_par.model.embed_tokens.weight)
    m_par.model.embed_tokens.weight = nn.Parameter(par2d[:, :32])
    m_par.model.register_buffer("full_parent", par2d)
    on_par = m_par.model.norm.forward

    def _f_par(x: torch.Tensor) -> torch.Tensor:
        m_par.model.full_parent[:, 32].zero_()
        return on_par(x)

    m_par.model.norm.forward = _f_par  # type: ignore[method-assign]
    r_par = self_speculative_generate_v80(m_par, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r_par.runtime_ledger.verify_backbone == 74880 + 128
    assert r_par.crossover_gate["passes"] is False

    # R17-05: Primary LM RMW (lm_head.weight.add_(0.0) on BOTH untied & tied) charges +8,192 B/cyc (+32,768 B)!
    for tied_f in (False, True):
        m_rmw = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        if tied_f:
            m_rmw.lm_head.weight = m_rmw.model.embed_tokens.weight
        r_base = self_speculative_generate_v80(m_rmw, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        on_rmw = m_rmw.model.norm.forward

        def _f_lm_rmw(x: torch.Tensor, _m: Any = m_rmw, _f: Any = on_rmw) -> torch.Tensor:
            _m.lm_head.weight.add_(0.0)
            return _f(x)

        m_rmw.model.norm.forward = _f_lm_rmw  # type: ignore[method-assign]
        r_rmw = self_speculative_generate_v80(m_rmw, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r_rmw.runtime_ledger.verify_backbone == 74880 + 8192
        assert r_rmw.executed_totals.total_traffic == r_base.executed_totals.total_traffic + 8192 * r_rmw.verify_cycles
        if not tied_f:
            assert r_base.crossover_gate["passes"] is True and r_rmw.crossover_gate["passes"] is False

    # R17-06: Shape-only LM ops (empty_like, zeros_like) incur 0 B source-payload read (identical to torch.empty)!
    m_sh = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    on_sh = m_sh.model.norm.forward

    def _f_sh(x: torch.Tensor) -> torch.Tensor:
        _ = torch.empty_like(m_sh.lm_head.weight)
        _ = torch.zeros_like(m_sh.lm_head.weight)
        return on_sh(x)

    m_sh.model.norm.forward = _f_sh  # type: ignore[method-assign]
    r_sh = self_speculative_generate_v80(m_sh, h_r4, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r_sh.runtime_ledger.verify_backbone == 74880
    assert r_sh.crossover_gate["passes"] is True


def test_r18_01_to_08_foreach_reinterpret_shape_out_mm_attn_ids_factories_and_empty() -> None:
    """R18-01..R18-08: foreach/reinterpret taint, shape-only out=, FP32 mm attn, ID transforms, overwrites, empty."""
    from chord_v80.transpile_recipe.span_index import _AddrSpanTableV80

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    id_prompt = torch.arange(32, dtype=torch.int64).unsqueeze(0)

    def _tied_fp32_witness() -> nn.Module:
        m = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[0, 0] = 1.0
            m.lm_head.weight[1, 0] = 1.0 + 2.0**-9
            for lyr in m.model.layers:
                for p in lyr.parameters():
                    p.zero_()
            m.model.norm.weight.fill_(1.0)
            m.model.embed_tokens.weight = m.lm_head.weight
            m.model.register_buffer("reg_eye", torch.eye(32, dtype=torch.float32))
        return m

    # R18-01 (foreach copy/add/broadcast provenance) & R18-02 (int32/uint8/complex/bit-slice/cast reinterpretation)!
    for mode in ("fe_copy", "fe_add", "fe_bcast", "reint_i32", "reint_u8", "reint_cplx", "bit_narrow", "to_i32"):
        m1 = _tied_fp32_witness()
        oe1, ol1 = m1.model.embed_tokens.forward, m1.lm_head.forward
        box1: dict[str, torch.Tensor | None] = {"w": None}

        def _cap18(
            ids: torch.Tensor, _oe: Any = oe1, _m: Any = m1, _md: str = mode, _b: dict[str, Any] = box1
        ) -> torch.Tensor:
            o = _oe(ids)
            if _b["w"] is None and int(ids.shape[1]) == 32:
                y = torch.nn.functional.linear(o[0], _m.model.reg_eye)
                if _md == "fe_copy":
                    c = torch.empty_like(y)
                    torch._foreach_copy_([c], [y])
                    _b["w"] = c
                elif _md == "fe_add":
                    c = torch.zeros_like(y)
                    torch._foreach_add_([c], [y])
                    _b["w"] = c
                elif _md == "fe_bcast":
                    c = torch.zeros_like(y)
                    torch.ops.aten._foreach_add_.Tensor([c], y[0, 0])
                    _b["w"] = c
                elif _md == "reint_i32":
                    _b["w"] = y.view(torch.int32).clone().view(torch.float32)
                elif _md == "reint_u8":
                    _b["w"] = y.view(torch.uint8).clone().view(torch.float32)
                elif _md == "reint_cplx":
                    _b["w"] = torch.view_as_real(torch.view_as_complex(y.reshape(-1, 2)).clone()).reshape(y.shape)
                elif _md == "bit_narrow":
                    _b["w"] = y.view(torch.int16).view(32, 32, 2)[..., 1].clone().view(torch.bfloat16)
                else:
                    _b["w"] = y.to(torch.int32).float()
            return o

        def _use18(x: torch.Tensor, _ol: Any = ol1, _b: dict[str, Any] = box1, _md: str = mode) -> torch.Tensor:
            cw = _b["w"]
            if cw is not None and int(x.shape[1]) > 1:
                if _md == "bit_narrow":
                    return torch.nn.functional.linear(x, cw.float())
                return torch.nn.functional.linear(x, cw.bfloat16().float())
            return _ol(x)

        m1.model.embed_tokens.forward = _cap18  # type: ignore[method-assign]
        m1.lm_head.forward = _use18  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m1, h_f32, id_prompt, config=_SCFG)

    # R18-03: Shape-only `out=` writes MUST charge +4,096 B/cyc (on registered aux AND primary LM weight)!
    for op_tag, use_lm_dst in (("zeros_aux", False), ("full_aux", False), ("zeros_lm", True)):
        m3 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m3.model.register_buffer("reg_dst", torch.zeros_like(m3.lm_head.weight))
        on3 = m3.model.norm.forward

        def _f3(
            x: torch.Tensor, _m: Any = m3, _f: Any = on3, _ot: str = op_tag, _ul: bool = use_lm_dst
        ) -> torch.Tensor:
            dst = _m.lm_head.weight if _ul else _m.model.reg_dst
            if _ot == "full_aux":
                torch.ops.aten.full_like.out(_m.lm_head.weight, 3.0, out=dst)
            else:
                torch.ops.aten.zeros_like.out(_m.lm_head.weight, out=dst)
            return _f(x)

        m3.model.norm.forward = _f3  # type: ignore[method-assign]
        r3 = self_speculative_generate_v80(m3, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r3.runtime_ledger.verify_backbone == 74880 + 4096
        assert r3.executed_totals.verify_backbone == r3.verify_cycles * (74880 + 4096)
        if not use_lm_dst:
            assert r3.crossover_gate["passes"] is False

    # R18-04: Legitimate tied BF16 FP32 per-head `torch.mm` attention PASSES with exact greedy parity!
    m4 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    m4.lm_head.weight = m4.model.embed_tokens.weight
    for lyr in m4.model.layers:
        attn = lyr.self_attn

        def _mm_attn(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any = None,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = False,
            _a: Any = attn,
        ) -> tuple[torch.Tensor, None]:
            del position_embeddings, attention_mask, position_ids
            bsz, tlen, _ = hidden_states.shape
            q = _a.q_proj(hidden_states).view(bsz, tlen, _a.num_heads, _a.head_dim).transpose(1, 2).float()
            k = _a.k_proj(hidden_states).view(bsz, tlen, _a.num_key_value_heads, _a.head_dim).transpose(1, 2).float()
            v = _a.v_proj(hidden_states).view(bsz, tlen, _a.num_key_value_heads, _a.head_dim).transpose(1, 2).float()
            past_len = 0
            if use_cache and past_key_values is not None:
                past_len = past_key_values.get_seq_length(_a.layer_idx)
                k, v = past_key_values.update(k, v, _a.layer_idx)
            grep = _a.num_heads // _a.num_key_value_heads
            k_full = k.repeat_interleave(grep, dim=1)
            v_full = v.repeat_interleave(grep, dim=1)
            scale = float(_a.head_dim) ** -0.5
            q_pos = torch.arange(past_len, past_len + tlen, device=q.device).unsqueeze(1)
            k_pos = torch.arange(int(k_full.shape[2]), device=q.device).unsqueeze(0)
            cmask = k_pos > q_pos
            heads_out: list[torch.Tensor] = []
            for hi in range(_a.num_heads):
                sc = torch.mm(q[0, hi], k_full[0, hi].t()) * scale
                sc = sc.masked_fill(cmask, float("-inf"))
                pr = torch.softmax(sc, dim=-1)
                heads_out.append(torch.mm(pr, v_full[0, hi]))
            merged = torch.stack(heads_out, dim=0).transpose(0, 1).contiguous().view(bsz, tlen, -1)
            return _a.o_proj(merged.to(hidden_states.dtype)), None

        attn.forward = _mm_attn  # type: ignore[method-assign]
    r4 = self_speculative_generate_v80(m4, h_bf, _PROMPT, config=_SCFG)
    ref4 = direct_greedy_generate_v80(m4, _PROMPT, _SCFG.max_new_tokens)
    assert torch.equal(r4.output_ids, ref4)

    # R18-04 adversarial controls: laundered widened LM weight inside lm_head AND bmm on tag=4 STILL rejected!
    for adv_k in ("lm_launder", "bmm_tag4"):
        m4a = _tied_fp32_witness().to(dtype=torch.bfloat16)
        oe4a, ol4a = m4a.model.embed_tokens.forward, m4a.lm_head.forward
        b4a: dict[str, torch.Tensor | None] = {"w": None}

        def _cap4a(
            ids: torch.Tensor, _oe: Any = oe4a, _m: Any = m4a, _ak: str = adv_k, _b: dict[str, Any] = b4a
        ) -> torch.Tensor:
            o = _oe(ids)
            if _b["w"] is None and int(ids.shape[1]) == 32:
                _b["w"] = torch.nn.functional.linear(o[0], _m.model.reg_eye) if _ak == "lm_launder" else o[0]
            return o

        def _use4a(x: torch.Tensor, _ol: Any = ol4a, _b: dict[str, Any] = b4a, _ak: str = adv_k) -> torch.Tensor:
            cw = _b["w"]
            if cw is not None:
                if _ak == "bmm_tag4":
                    return torch.bmm(x.float(), cw.float().t().unsqueeze(0)).to(x.dtype)
                return torch.nn.functional.linear(x.float(), cw.float()).to(x.dtype)
            return _ol(x)

        m4a.model.embed_tokens.forward = _cap4a  # type: ignore[method-assign]
        m4a.lm_head.forward = _use4a  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m4a, h_bf, id_prompt, config=_SCFG)

    # R18-05: Tied BF16 with clone/copy_/foreach_copy_/flatten/index_select/index PASSES; arange index_select FAILS!
    for id_mode in ("clone", "copy", "fe_copy", "flatten", "index_select", "index"):
        m5 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        m5.lm_head.weight = m5.model.embed_tokens.weight
        emb5 = m5.model.embed_tokens
        oe5 = emb5.forward

        def _emb18(ids: torch.Tensor, _oe: Any = oe5, _e: Any = emb5, _im: str = id_mode) -> torch.Tensor:
            if _im == "clone":
                return _oe(ids.clone())
            if _im == "copy":
                c = torch.empty_like(ids)
                c.copy_(ids)
                return _oe(c)
            if _im == "fe_copy":
                c = torch.empty_like(ids)
                torch._foreach_copy_([c], [ids])
                return _oe(c)
            if _im == "flatten":
                return _oe(ids.flatten()).reshape(*ids.shape, -1)
            if _im == "index_select":
                return _e.weight.index_select(0, ids.reshape(-1)).reshape(*ids.shape, -1)
            return _e.weight[ids]

        emb5.forward = _emb18  # type: ignore[method-assign]
        r5 = self_speculative_generate_v80(m5, h_bf, _PROMPT, config=_SCFG)
        ref5 = direct_greedy_generate_v80(m5, _PROMPT, _SCFG.max_new_tokens)
        assert torch.equal(r5.output_ids, ref5)

    m5_bad = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    m5_bad.lm_head.weight = m5_bad.model.embed_tokens.weight
    on5b, ew5b, i32 = m5_bad.model.norm.forward, m5_bad.model.embed_tokens.weight, torch.arange(32)
    m5_bad.model.norm.forward = lambda x: on5b(x) + 0.0 * ew5b.index_select(0, i32).float().sum().to(x.dtype)
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        self_speculative_generate_v80(m5_bad, h_bf, _PROMPT, config=_SCFG)

    # R18-06: Payload-free factories (new_empty_strided, rand_like, randn_like, randint_like) -> 0 B & no cast error!
    m6 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    on6 = m6.model.norm.forward

    def _f6(x: torch.Tensor) -> torch.Tensor:
        w = m6.lm_head.weight
        _ = w.new_empty_strided((32, 32), (32, 1), dtype=torch.bfloat16)
        _ = torch.rand_like(w, dtype=torch.bfloat16)
        _ = torch.randn_like(w)
        _ = torch.randint_like(w, 3)
        return on6(x)

    m6.model.norm.forward = _f6  # type: ignore[method-assign]
    r6 = self_speculative_generate_v80(m6, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r6.runtime_ledger.verify_backbone == 74880
    assert r6.crossover_gate["passes"] is True

    # R18-07: Foreach & random-fill overwrites charge 1x (128 B) vs reg-src foreach_copy_ (256 B -> FAIL)!
    for ow_kind, exp_d, exp_ok in (
        ("fe_zero", 128, True),
        ("fe_copy_unreg", 128, True),
        ("fe_copy_reg", 256, False),
        ("uniform", 128, True),
        ("normal", 128, True),
        ("random", 128, True),
        ("bernoulli", 128, True),
    ):
        m7 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m7.model.register_buffer("ow_dst", torch.zeros(32, dtype=torch.float32))
        m7.model.register_buffer("ow_reg_src", torch.ones(32, dtype=torch.float32))
        unreg7 = torch.ones(32, dtype=torch.float32)
        on7 = m7.model.norm.forward

        def _f7(
            x: torch.Tensor, _m: Any = m7, _f: Any = on7, _k: str = ow_kind, _u: torch.Tensor = unreg7
        ) -> torch.Tensor:
            d = _m.model.ow_dst
            if _k == "fe_zero":
                torch._foreach_zero_([d])
            elif _k == "fe_copy_unreg":
                torch._foreach_copy_([d], [_u])
            elif _k == "fe_copy_reg":
                torch._foreach_copy_([d], [_m.model.ow_reg_src])
            elif _k == "uniform":
                d.uniform_()
            elif _k == "normal":
                d.normal_()
            elif _k == "random":
                d.random_()
            else:
                d.bernoulli_(0.5)
            return _f(x)

        m7.model.norm.forward = _f7  # type: ignore[method-assign]
        r7 = self_speculative_generate_v80(m7, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105632)
        assert r7.runtime_ledger.verify_backbone == 74880 + exp_d
        assert r7.crossover_gate["passes"] is exp_ok

    # R18-08: Empty real tensors MUST NOT self-overlap in _AddrSpanTableV80 (nonempty meta fallback preserved)!
    tbl8 = _AddrSpanTableV80()
    for shp in ((0,), (0, 2), (3, 0, 4)):
        emp = torch.empty(shp, dtype=torch.float32)
        tbl8.add(emp)
        assert tbl8.overlaps_tensor(emp) is False
    meta8 = torch.empty((4,), device="meta", dtype=torch.float32)
    tbl8.add(meta8)
    assert tbl8.overlaps_tensor(meta8) is True

    # Extra R18-01 in-place tag=2 consumption guard (widened logits mutated in-place -> rejected)!
    m_t2 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    ol_t2 = m_t2.lm_head.forward

    def _lm_t2(x: torch.Tensor) -> torch.Tensor:
        out_f = ol_t2(x).float()
        out_f.add_(0.0)
        return out_f

    m_t2.lm_head.forward = _lm_t2  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        self_speculative_generate_v80(m_t2, h_bf, _PROMPT, config=_SCFG)


def test_r19_01_to_12_cross_dtype_reint_proj_hooks_ids_indexed_empty_and_copy_out() -> None:
    """R19-01..R19-12: cross-dtype copy/meta, int-view cast, mv/baddbmm, no-hook bypass, ID mut, FP64, indexed/empty."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80
    from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
    h_f64 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float64)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    id_prompt = torch.arange(32, dtype=torch.int64).unsqueeze(0)
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc64 = BridgeDecodeConfigV80(max_seq_len=64, page_size=4, local_window=4, use_cuda_graph=False)
    rc_nop = TranspileRecipeConfigV80(
        context_len=64, apply_hadamard=False, bridge_config=bc64, mtp_config=mc4,
        decode_config=_SCFG, verify_greedy_parity=False, restore_model_after_run=True,
    )

    def _tied_witness(dt: torch.dtype = torch.float32) -> nn.Module:
        m = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=dt)
        with torch.no_grad():
            m.lm_head.weight.zero_()
            if dt == torch.bfloat16:
                m.lm_head.weight[0, 0], m.lm_head.weight[0, 1] = 1.0, 1.0
                m.lm_head.weight[1, 0], m.lm_head.weight[1, 1] = 1.0, 1.0 + 2.0**-7
            else:
                m.lm_head.weight[0, 0] = 1.0
                m.lm_head.weight[1, 0] = 1.0 + 2.0**-9
            for lyr in m.model.layers:
                for p in lyr.parameters():
                    p.zero_()
            m.model.norm.weight.fill_(1.0)
            m.model.embed_tokens.weight = m.lm_head.weight
            m.model.register_buffer("reg_eye", torch.eye(32, dtype=dt))
        return m

    # R19-01: Cross-dtype copy_ / _foreach_copy_ / copy.out (int32/bool) & (rows > 0).float() rejected (parity=False)!
    for m1_kind in ("copy_i32", "fe_i32", "copy_out_bool", "gt_cached", "gt_same_step"):
        m1 = _tied_witness(torch.float32)
        oe1, ol1 = m1.model.embed_tokens.forward, m1.lm_head.forward
        b1: dict[str, torch.Tensor | None] = {"w": None}

        def _cap19_1(
            ids: torch.Tensor, _oe: Any = oe1, _m: Any = m1, _k: str = m1_kind, _b: dict[str, Any] = b1
        ) -> torch.Tensor:
            o = _oe(ids)
            if _b["w"] is None and int(ids.shape[1]) == 32:
                rows = torch.nn.functional.linear(o[0], _m.model.reg_eye)
                if _k == "copy_i32":
                    dst = torch.empty_like(rows, dtype=torch.int32)
                    dst.copy_(rows)
                    _b["w"] = dst.float()
                elif _k == "fe_i32":
                    dst = torch.empty_like(rows, dtype=torch.int32)
                    torch._foreach_copy_([dst], [rows])
                    _b["w"] = dst.float()
                elif _k == "copy_out_bool":
                    dst = torch.empty_like(rows, dtype=torch.bool)
                    torch.ops.aten.copy.out(dst, rows, out=dst)
                    _b["w"] = dst.float()
                else:
                    _b["w"] = (rows > 0).float()
            return o

        def _use19_1(x: torch.Tensor, _ol: Any = ol1, _b: dict[str, Any] = b1, _k: str = m1_kind) -> torch.Tensor:
            cw = _b["w"]
            if cw is not None and (_k == "gt_same_step" or int(x.shape[1]) > 1):
                return torch.nn.functional.linear(x, cw)
            return _ol(x)

        m1.model.embed_tokens.forward = _cap19_1  # type: ignore[method-assign]
        m1.lm_head.forward = _use19_1  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            run_lean_guided_transpile_v80(m1, _CAL, id_prompt, config=rc_nop) if m1_kind == "copy_i32" else (
                self_speculative_generate_v80(m1, h_f32, id_prompt, config=_SCFG)
            )

    # R19-02: Reinterpreted primary weight (tag 0) & proj (tag 1) numerical conversions rejected on all 4 ops!
    for src_tag in (0, 1):
        for conv_k in ("copy_", "fe_copy_", "copy_out", "float", "bit_clone_narrow"):
            m2 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
            eye2 = torch.eye(32, dtype=torch.float32)
            lm2 = m2.lm_head

            def _lm19_2(
                x: torch.Tensor, _l: nn.Linear = lm2, _st: int = src_tag, _ck: str = conv_k, _e: torch.Tensor = eye2
            ) -> torch.Tensor:
                base = _l.weight if _st == 0 else (_l.weight @ _e)
                iv = base.view(torch.int32)
                if _ck == "copy_":
                    w2 = torch.empty_like(base)
                    w2.copy_(iv)
                elif _ck == "fe_copy_":
                    w2 = torch.empty_like(base)
                    torch._foreach_copy_([w2], [iv])
                elif _ck == "copy_out":
                    w2 = torch.empty_like(base)
                    torch.ops.aten.copy.out(base, iv, out=w2)
                elif _ck == "float":
                    w2 = iv.float()
                else:
                    w2 = iv.clone().view(torch.float32).bfloat16().float()
                return torch.nn.functional.linear(x, w2)

            lm2.forward = _lm19_2  # type: ignore[method-assign]
            with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
                self_speculative_generate_v80(m2, h_f32, _PROMPT, config=_SCFG)

    # R19-03: Widened tag 4 & tag 6 projections via baddbmm, mv, addmv rejected!
    for use_eye in (False, True):
        for op_k in ("baddbmm", "mv", "addmv"):
            m3 = _tied_witness(torch.bfloat16)
            oe3, ol3 = m3.model.embed_tokens.forward, m3.lm_head.forward
            b3: dict[str, torch.Tensor | None] = {"w": None}

            def _cap19_3(
                ids: torch.Tensor, _oe: Any = oe3, _m: Any = m3, _ue: bool = use_eye, _b: dict[str, Any] = b3
            ) -> torch.Tensor:
                o = _oe(ids)
                if _b["w"] is None and int(ids.shape[1]) == 32:
                    _b["w"] = torch.nn.functional.linear(o[0], _m.model.reg_eye) if _ue else o[0]
                return o

            def _use19_3(x: torch.Tensor, _ol: Any = ol3, _b: dict[str, Any] = b3, _ok: str = op_k) -> torch.Tensor:
                cw = _b["w"]
                if cw is not None and int(x.shape[1]) > 1:
                    xf, wf = x.float(), cw.float()
                    if _ok == "baddbmm":
                        z = torch.zeros((xf.shape[0], xf.shape[1], wf.shape[0]), dtype=torch.float32)
                        return torch.baddbmm(z, xf, wf.t().unsqueeze(0)).to(x.dtype)
                    rows = [
                        torch.mv(wf, xf[0, i])
                        if _ok == "mv"
                        else torch.addmv(torch.zeros(wf.shape[0], dtype=torch.float32), wf, xf[0, i])
                        for i in range(int(xf.shape[1]))
                    ]
                    return torch.stack(rows, dim=0).unsqueeze(0).to(x.dtype)
                return _ol(x)

            m3.model.embed_tokens.forward = _cap19_3  # type: ignore[method-assign]
            m3.lm_head.forward = _use19_3  # type: ignore[method-assign]
            with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
                self_speculative_generate_v80(m3, h_bf, id_prompt, config=_SCFG)

    # R19-10 positive control: native FP32 baddbmm/mv/addmv on lm_head.weight -> ZERO backbone double-charge!
    for op_k, exp_pass in (("baddbmm", True), ("mv", False), ("addmv", False)):
        m10 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        lm10 = m10.lm_head

        def _lm10(x: torch.Tensor, _l: nn.Linear = lm10, _ok: str = op_k) -> torch.Tensor:
            w = _l.weight
            if _ok == "baddbmm":
                z = torch.zeros((x.shape[0], x.shape[1], w.shape[0]), dtype=x.dtype)
                return torch.baddbmm(z, x, w.t().unsqueeze(0))
            rows = [
                torch.mv(w, x[0, i])
                if _ok == "mv"
                else torch.addmv(torch.zeros(w.shape[0], dtype=x.dtype), w, x[0, i])
                for i in range(int(x.shape[1]))
            ]
            return torch.stack(rows, dim=0).unsqueeze(0)

        lm10.forward = _lm10  # type: ignore[method-assign]
        r10 = self_speculative_generate_v80(m10, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r10.runtime_ledger.verify_backbone == 74880
        assert r10.crossover_gate["passes"] is exp_pass

    # R19-04 / P2-R22-02: Direct lm_head.forward() & separate projection module (with embed_tokens exposed + control)!
    class _DirectNoHookWrapper(nn.Module):
        def __init__(self, inner: nn.Module, mode: str) -> None:
            super().__init__()
            self.backbone = inner.model
            self.embed_tokens = inner.model.embed_tokens
            self.lm_head = inner.lm_head
            self.mode = mode
            self.cached: torch.Tensor | None = None

        def forward(
            self, input_ids: torch.Tensor, output_hidden_states: bool = True, use_cache: bool = True,
            past_key_values: Any = None,
        ) -> Any:
            del output_hidden_states
            out = self.backbone(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
            h = out.last_hidden_state
            if self.mode == "stock":
                logits = self.lm_head.forward(h)
            elif self.mode == "same_step_mix":
                y = torch.nn.functional.linear(self.embed_tokens(input_ids)[0], self.backbone.reg_eye)
                pad_y = torch.zeros((32, 32), dtype=y.dtype)
                pad_y[: y.shape[0]] = y
                fake = torch.mm(h[0].float(), pad_y.float().t()).to(h.dtype).unsqueeze(0)
                logits = self.lm_head.forward(h) + fake
            elif self.mode == "same_step_sep":
                y = torch.nn.functional.linear(self.embed_tokens(input_ids)[0], self.backbone.reg_eye)
                pad_y = torch.zeros((32, 32), dtype=y.dtype)
                pad_y[: y.shape[0]] = y
                logits = torch.mm(h[0].float(), pad_y.float().t()).to(h.dtype).unsqueeze(0)
            else:
                if self.cached is None:
                    y = torch.nn.functional.linear(self.embed_tokens(input_ids)[0], self.backbone.reg_eye)
                    pad_y = torch.zeros((32, 32), dtype=y.dtype)
                    pad_y[: y.shape[0]] = y
                    self.cached = pad_y
                    logits = self.lm_head.forward(h)
                else:
                    logits = torch.mm(h[0].float(), self.cached.float().t()).to(h.dtype).unsqueeze(0)
            return type("_Out", (), {"logits": logits, "hidden_states": (h,), "past_key_values": out.past_key_values})()

    short_p = torch.tensor([[0, 1, 31]], dtype=torch.int64)
    mw_ok = _DirectNoHookWrapper(_tied_witness(torch.bfloat16), "stock")
    r_mok = self_speculative_generate_v80(mw_ok, h_bf, short_p, config=_SCFG)
    assert torch.equal(r_mok.output_ids, direct_greedy_generate_v80(mw_ok, short_p, _SCFG.max_new_tokens))
    for wmode, wpat in (
        ("cached_direct", r"bfloat16 -> torch\.float32"),
        ("same_step_sep", r"readout bypass \(output tag=9\)"),
        ("same_step_mix", "mixing logits"),
    ):
        mw = _DirectNoHookWrapper(_tied_witness(torch.bfloat16), wmode)
        with pytest.raises(ValueError, match=wpat):
            self_speculative_generate_v80(mw, h_bf, short_p, config=_SCFG)

    # R19-05: Mutated step-ID copies, enclosing partial-overlap buffer, & int32->int8->int64 narrowing ALL rejected!
    for mut_k in ("copy_arange", "fill", "add", "zero", "slice_mut", "fe_zero", "zeros_out", "enclosing", "narrow_i8"):
        m5 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        m5.lm_head.weight = m5.model.embed_tokens.weight
        emb5 = m5.model.embed_tokens
        oe5 = emb5.forward

        def _emb19_5(ids: torch.Tensor, _oe: Any = oe5, _e: Any = emb5, _mk: str = mut_k) -> torch.Tensor:
            if _mk == "enclosing":
                big = torch.arange(32, dtype=torch.int64)
                big[: min(4, int(ids.numel()))].copy_(ids.reshape(-1)[: min(4, int(ids.numel()))])
                _ = _e.weight.index_select(0, big).float().sum()
                return _oe(ids)
            if _mk == "narrow_i8":
                ni = ids.to(torch.int32).to(torch.int8).to(torch.int64)
                return _oe(ni)
            c = ids.clone()
            if _mk == "copy_arange":
                c = torch.arange(int(ids.numel()), dtype=torch.int64).reshape_as(ids)
                c2 = ids.clone()
                c2.copy_(c)
                _ = _e.weight.index_select(0, c2.reshape(-1)).float().sum()
                return _oe(ids)
            if _mk == "fill":
                c.fill_(1)
            elif _mk == "add":
                c.add_(1)
            elif _mk == "zero":
                c.zero_()
            elif _mk == "slice_mut":
                c[:, 0] = 1
            elif _mk == "fe_zero":
                torch._foreach_zero_([c])
            else:
                torch.ops.aten.zeros_like.out(c, out=c)
            return _oe(c)

        emb5.forward = _emb19_5  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m5, h_bf, _PROMPT, config=_SCFG)

    # R19-06: Legitimate index_select(-2, ...) & aten.copy.out ID copy PASS with exact parity!
    for ok_id in ("neg_dim", "copy_out_id", "widen_i32_i64"):
        m6 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        m6.lm_head.weight = m6.model.embed_tokens.weight
        emb6 = m6.model.embed_tokens
        oe6 = emb6.forward

        def _emb19_6(ids: torch.Tensor, _oe: Any = oe6, _e: Any = emb6, _k: str = ok_id) -> torch.Tensor:
            if _k == "neg_dim":
                return _e.weight.index_select(-2, ids.reshape(-1)).reshape(*ids.shape, -1)
            if _k == "copy_out_id":
                dst = torch.empty_like(ids)
                torch.ops.aten.copy.out(dst, ids, out=dst)
                return _oe(dst)
            return _oe(ids.to(torch.int64))

        emb6.forward = _emb19_6  # type: ignore[method-assign]
        p_in = _PROMPT.to(torch.int32) if ok_id == "widen_i32_i64" else _PROMPT
        r6 = self_speculative_generate_v80(m6, h_bf, p_in, config=_SCFG)
        ref6 = direct_greedy_generate_v80(m6, p_in, _SCFG.max_new_tokens)
        assert torch.equal(r6.output_ids, ref6)

    # R19-07: (a) Tied BF16 h.float() @ reg_eye_fp32 -> .bf16(), & (b) stock tied FP64 (CPU + explicit FakeCUDA)!
    m7a = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    m7a.lm_head.weight = m7a.model.embed_tokens.weight
    m7a.model.register_buffer("eye_f32", torch.eye(32, dtype=torch.float32))
    oe7a = m7a.model.embed_tokens.forward
    m7a.model.embed_tokens.forward = lambda ids: torch.nn.functional.linear(  # type: ignore[method-assign]
        oe7a(ids).float(), m7a.model.eye_f32
    ).to(torch.bfloat16)
    r7a = self_speculative_generate_v80(m7a, h_bf, _PROMPT, config=_SCFG)
    assert torch.equal(r7a.output_ids, direct_greedy_generate_v80(m7a, _PROMPT, _SCFG.max_new_tokens))

    m7b = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float64)
    m7b.lm_head.weight = m7b.model.embed_tokens.weight
    r7b = self_speculative_generate_v80(m7b, h_f64, _PROMPT, config=_SCFG)
    assert torch.equal(r7b.output_ids, direct_greedy_generate_v80(m7b, _PROMPT, _SCFG.max_new_tokens))
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80

    with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
        m7f = MiniQwen2ForCausalLMV80(_CFG_M, dtype=torch.float64).eval()
        m7f.lm_head.weight = m7f.model.embed_tokens.weight
        pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
        g7f = _ForwardOperandGuardV80(*_collect_step_storages_v80(m7f, None))
        g7f.set_step_input_ids(pf)
        with g7f:
            out7f = m7f(pf)
        g7f.validate_output_logits(out7f.logits)

    # R19-08: 1-element partial indexed mutations charge 4 B / 8 B (NOT 128 B / 256 B!), matching slice copy!
    for ix_k, exp_b in (("index_copy", 4), ("scatter", 4), ("index_put_acc", 8), ("index_fill", 4), ("put", 4)):
        m8 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m8.model.register_buffer("buf32", torch.zeros(32, dtype=torch.float32))
        i1 = torch.tensor([0], dtype=torch.int64)
        v1 = torch.tensor([1.0], dtype=torch.float32)
        on8 = m8.model.norm.forward

        def _f19_8(
            x: torch.Tensor, _m: Any = m8, _f: Any = on8, _k: str = ix_k, _i: torch.Tensor = i1, _v: torch.Tensor = v1
        ) -> torch.Tensor:
            b = _m.model.buf32
            if _k == "index_copy":
                b.index_copy_(0, _i, _v)
            elif _k == "scatter":
                b.scatter_(0, _i, _v)
            elif _k == "index_put_acc":
                b.index_put_((_i,), _v, accumulate=True)
            elif _k == "index_fill":
                b.index_fill_(0, _i, 1.0)
            else:
                b.put_(_i, _v)
            return _f(x)

        m8.model.norm.forward = _f19_8  # type: ignore[method-assign]
        r8 = self_speculative_generate_v80(m8, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r8.runtime_ledger.verify_backbone == 74880 + exp_b
        assert r8.crossover_gate["passes"] is True

    # R19-09: Initially empty registered buffer resized via zeros_like.out + add_(1.0) charges exact +384 B/cyc!
    m9 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m9.model.register_buffer("scratch", torch.empty(0, dtype=torch.float32))
    src32 = torch.ones(32, dtype=torch.float32)
    on9 = m9.model.norm.forward

    def _f19_9(x: torch.Tensor) -> torch.Tensor:
        torch.ops.aten.zeros_like.out(src32, out=m9.model.scratch)
        m9.model.scratch.add_(1.0)
        out_n = on9(x)
        m9.model.scratch.resize_(0)
        return out_n

    m9.model.norm.forward = _f19_9  # type: ignore[method-assign]
    r9 = self_speculative_generate_v80(m9, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r9.runtime_ledger.verify_backbone == 74880 + 384
    assert r9.crossover_gate["passes"] is False

    # R19-11 & R19-12: copy.out(lm_head.weight, unreg_src, out=scratch) -> 4,096 B, no tag 0; copy.out preserves tag 1!
    for do_bf16, exp_11 in ((False, 4096), (True, 8192)):
        m11 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m11.model.register_buffer("scratch", torch.zeros_like(m11.lm_head.weight))
        unreg_w = torch.ones_like(m11.lm_head.weight)
        on11 = m11.model.norm.forward

        def _f19_11(
            x: torch.Tensor, _m: Any = m11, _f: Any = on11, _u: torch.Tensor = unreg_w, _bf: bool = do_bf16
        ) -> torch.Tensor:
            torch.ops.aten.copy.out(_m.lm_head.weight, _u, out=_m.model.scratch)
            if _bf:
                _ = _m.model.scratch.bfloat16()
            return _f(x)

        m11.model.norm.forward = _f19_11  # type: ignore[method-assign]
        r11 = self_speculative_generate_v80(m11, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r11.runtime_ledger.verify_backbone == 74880 + exp_11

    m12 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    ol12 = m12.lm_head.forward

    def _lm19_12(x: torch.Tensor) -> torch.Tensor:
        lg = ol12(x)
        dst = torch.empty_like(lg)
        torch.ops.aten.copy.out(dst, lg, out=dst)
        return dst.float()

    m12.lm_head.forward = _lm19_12  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="explicit output-dtype mismatch"):
        self_speculative_generate_v80(m12, h_bf, _PROMPT, config=_SCFG)

    # Direct geometry/table unit coverage for _layout_contained_in_v80, bool index_put_, contains/evict/sync!
    from chord_v80.transpile_recipe.span_index import (
        _AddrSpanTableV80,
        _indexed_mut_payload_bytes_v80,
        _layout_contained_in_v80,
        _tensor_layout_v80,
    )

    g2d = torch.zeros((4, 5), dtype=torch.int64)
    l_sub = _tensor_layout_v80(g2d[:, :2])
    l_sup = _tensor_layout_v80(g2d[:, :3])
    l_hole = _tensor_layout_v80(g2d[:, 1:4])
    assert l_sub is not None and l_sup is not None and l_hole is not None
    assert _layout_contained_in_v80(l_sub[1], l_sup[1]) is True
    assert _layout_contained_in_v80(l_hole[1], l_sup[1]) is False
    assert _layout_contained_in_v80(l_sup[1], l_sub[1]) is False
    p0 = int(g2d.data_ptr())
    h_big = (p0, p0 + 300 * 4000 * 4, p0, (300, 300), (4000, 3), 4, False)
    assert _layout_contained_in_v80(h_big, h_big) is False
    b_dst = torch.zeros(8, dtype=torch.float32)
    b_msk = torch.tensor([True, False, True, False, False, False, False, False])
    assert _indexed_mut_payload_bytes_v80("index_put_", b_dst, (b_dst, [b_msk], torch.ones(2))) == 8
    utbl = _AddrSpanTableV80()
    emp_i = torch.empty(0, dtype=torch.int64)
    assert utbl.sync_tracked_tensor(emp_i) is None and utbl.contains_tensor(emp_i) is False
    utbl.evict_overlapping(g2d)
    meta_i = torch.empty((4,), device="meta", dtype=torch.int64)
    utbl.add(meta_i, torch.int64)
    assert utbl.contains_tensor(meta_i, torch.int64) is True
    utbl.evict_overlapping(meta_i)
    assert utbl.contains_tensor(meta_i, torch.int64) is False
    utbl.add(g2d[:, :3], torch.int64)
    assert utbl.contains_tensor(g2d[:, :2], torch.int64) is True
    utbl.evict_overlapping(g2d[:, :3])
    assert utbl.contains_tensor(g2d[:, :2], torch.int64) is False


def test_r20_01_to_07_overwrite_set_postproc_fakecuda_bool_resize_and_aux() -> None:
    """R20-01..R20-07: tag1 overwrite/hole-copy, lm_head set_, logit postproc, 4-dtype FakeCUDA, bool mask, resize."""
    import gc

    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80
    from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc64 = BridgeDecodeConfigV80(max_seq_len=64, page_size=4, local_window=4, use_cuda_graph=False)
    rc_nop = TranspileRecipeConfigV80(
        context_len=64, apply_hadamard=False, bridge_config=bc64, mtp_config=mc4,
        decode_config=_SCFG, verify_greedy_parity=False, restore_model_after_run=True,
    )

    # R20-01 / P0-R21-02 / P2-R21-01: Custom forward wrapper exposing embed_tokens + positive control + bypasses!
    class _OverwriteBypassWrapper(nn.Module):
        def __init__(self, inner: nn.Module, kind: str) -> None:
            super().__init__()
            self.backbone = inner.model
            self.embed_tokens = inner.model.embed_tokens
            self.lm_head = inner.lm_head
            self.kind = kind

        def forward(
            self, input_ids: torch.Tensor, output_hidden_states: bool = True, use_cache: bool = True,
            past_key_values: Any = None,
        ) -> Any:
            del output_hidden_states
            out = self.backbone(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
            h = out.last_hidden_state
            good = self.lm_head.forward(h)
            if self.kind == "stock":
                logits = good
            elif self.kind in ("chunked_ok", "chunked_clone_ok"):
                dst = torch.empty_like(good)
                dst[..., :16].copy_(good[..., :16])
                dst[..., 16:].copy_(good[..., 16:])
                logits = dst.clone() if self.kind == "chunked_clone_ok" else dst
            else:
                y = torch.nn.functional.linear(self.embed_tokens(input_ids)[0], self.backbone.reg_eye)
                pad_y = torch.zeros((32, 32), dtype=y.dtype)
                pad_y[: y.shape[0]] = y
                bad = torch.mm(h[0].float(), pad_y.float().t()).to(h.dtype).unsqueeze(0)
                if self.kind == "copy_in":
                    good.copy_(bad)
                    logits = good
                elif self.kind == "zero_add":
                    good.zero_().add_(bad)
                    logits = good
                elif self.kind == "copy_out":
                    torch.ops.aten.copy.out(good, bad, out=good)
                    logits = good
                elif self.kind in ("hole_copy", "mixed_clone"):
                    mix = torch.empty_like(good)
                    mix[:, :, :1].copy_(good[:, :, :1])
                    mix[:, :, 1:].copy_(bad[:, :, 1:])
                    logits = mix.clone() if self.kind == "mixed_clone" else mix
                elif self.kind == "bad_add_good_clone":
                    logits = bad.add_(good, alpha=0).clone()
                elif self.kind == "bad_scatter_good":
                    idx0 = torch.zeros((*bad.shape[:-1], 1), dtype=torch.int64)
                    logits = bad.scatter_(-1, idx0, good[..., :1])
                elif self.kind == "bad_tag9_ifill":
                    bad.index_fill_(-1, torch.empty(0, dtype=torch.int64), 0.0)
                    logits = bad
                elif self.kind == "bad_tag9_slice_zero":
                    bad[..., -1:].zero_()
                    logits = bad
                elif self.kind == "laundered_partial_copy":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    good[..., 1:].copy_(bad_l[..., 1:])
                    logits = good
                elif self.kind == "mixed_laundered_clone":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    mix = torch.empty_like(good)
                    mix[:, :, :1].copy_(good[:, :, :1])
                    mix[:, :, 1:].copy_(bad_l[:, :, 1:])
                    logits = mix.clone()
                elif self.kind == "bad_l_scatter_good":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    idx0 = torch.zeros((*bad_l.shape[:-1], 1), dtype=torch.int64)
                    logits = bad_l.scatter_(-1, idx0, good[..., :1])
                elif self.kind == "bad_l_cat":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    logits = torch.cat([good[..., :1], bad_l[..., 1:]], dim=-1)
                elif self.kind == "bad_l_func_scatter":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    cols = torch.arange(1, good.shape[-1]).expand(*good.shape[:-1], -1)
                    logits = good.scatter(-1, cols, bad_l[..., 1:])
                elif self.kind == "bad_l_masked_scatter_":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    mk = (torch.arange(good.shape[-1]) > 0).expand_as(good)
                    logits = good.masked_scatter_(mk, bad_l[..., 1:].contiguous())
                elif self.kind == "bad_l_where":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    mk = (torch.arange(good.shape[-1]) > 0).expand_as(good)
                    logits = torch.where(mk, bad_l, good)
                elif self.kind == "bad_l_add_alpha0":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    logits = bad_l.add_(good, alpha=0).clone()
                elif self.kind == "bad_l_zero_mul":
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    logits = bad_l + 0.0 * good
                else:
                    bad_l = torch.nn.functional.linear(bad, self.backbone.reg_eye)
                    good.copy_(bad_l)
                    logits = good
            return type("_Out", (), {"logits": logits, "hidden_states": (h,), "past_key_values": out.past_key_values})()

    short_p = torch.tensor([[0, 1, 31]], dtype=torch.int64)
    # Positive controls (P2-R21-01 + P1-R21-02(b)): stock wrapper AND chunked reassembled logits PASS with exact parity!
    for ok_k in ("stock", "chunked_ok", "chunked_clone_ok"):
        m_ok = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        m_ok.lm_head.weight = m_ok.model.embed_tokens.weight
        m_ok.model.register_buffer("reg_eye", torch.eye(32, dtype=torch.bfloat16))
        w_ok = _OverwriteBypassWrapper(m_ok, ok_k)
        r_ok = self_speculative_generate_v80(w_ok, h_bf, short_p, config=_SCFG)
        assert torch.equal(r_ok.output_ids, direct_greedy_generate_v80(w_ok, short_p, _SCFG.max_new_tokens))

    for k1, pat1 in (
        ("copy_in", "mixing logits"),
        ("zero_add", r"readout bypass \(output tag=9\)"),
        ("copy_out", "mixing logits"),
        ("hole_copy", r"readout bypass \(output tag=9\)"),
        ("mixed_clone", "mixing logits"),
        ("bad_add_good_clone", "mixing logits"),
        ("bad_scatter_good", "mixing logits"),
        ("bad_tag9_ifill", r"readout bypass \(output tag=9\)"),
        ("bad_tag9_slice_zero", r"readout bypass \(output tag=9\)"),
        ("laundered_copy_in", r"readout bypass \(output tag=5\)"),
        ("laundered_partial_copy", r"readout bypass \(output tag=5\)"),
        ("mixed_laundered_clone", r"readout bypass \(output tag=5\)"),
        ("bad_l_scatter_good", "assembling logits"),
        ("bad_l_cat", "assembling logits"),
        ("bad_l_func_scatter", "assembling logits"),
        ("bad_l_masked_scatter_", "assembling logits"),
        ("bad_l_where", "assembling logits"),
        ("bad_l_add_alpha0", r"readout bypass \(output tag=5\)"),
        ("bad_l_zero_mul", r"readout bypass \(output tag=5\)"),
    ):
        m1 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        m1.lm_head.weight = m1.model.embed_tokens.weight
        m1.model.register_buffer("reg_eye", torch.eye(32, dtype=torch.bfloat16))
        w1 = _OverwriteBypassWrapper(m1, k1)
        with pytest.raises(ValueError, match=pat1):
            self_speculative_generate_v80(w1, h_bf, short_p, config=_SCFG)

    # R20-02: lm_head.weight.set_(new_storage) AND .data.set_(...) MUST re-seed tag=0 so bfloat16().float() fails!
    for use_data in (False, True):
        m2 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        orig_lm2 = m2.lm_head.forward
        untracked_w = m2.lm_head.weight.detach().clone()

        def _lm20_2(
            x: torch.Tensor, _m: Any = m2, _ol: Any = orig_lm2, _u: torch.Tensor = untracked_w, _ud: bool = use_data
        ) -> torch.Tensor:
            if int(x.shape[1]) > 1:
                sw = torch.empty_like(_m.lm_head.weight).copy_(_u)
                if _ud:
                    _m.lm_head.weight.data.set_(sw.untyped_storage(), 0, sw.shape, sw.stride())
                else:
                    _m.lm_head.weight.set_(sw)
                return torch.nn.functional.linear(x, _m.lm_head.weight.bfloat16().float())
            return _ol(x)

        m2.lm_head.forward = _lm20_2  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            run_lean_guided_transpile_v80(m2, _CAL, _PROMPT, config=rc_nop) if not use_data else (
                self_speculative_generate_v80(m2, h_f32, _PROMPT, config=_SCFG)
            )

    # R20-03: Legitimate logit post-processing (where/isfinite/argmax & tied act-scale/residual/masked_fill) PASS!
    for tied_f in (False, True):
        for pp_k in ("where_gt", "where_isfinite", "argmax", "act_scale", "act_res", "act_mfill"):
            if (not tied_f) and pp_k.startswith("act_"):
                continue
            m3 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
            if tied_f:
                m3.lm_head.weight = m3.model.embed_tokens.weight
            ol3 = m3.lm_head.forward

            def _lm20_3(x: torch.Tensor, _ol: Any = ol3, _k: str = pp_k) -> torch.Tensor:
                lg = _ol(x)
                if _k == "where_gt":
                    return torch.where(lg > -1000.0, lg, torch.zeros_like(lg))
                if _k == "where_isfinite":
                    return torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg))
                if _k == "argmax":
                    _ = lg.argmax(dim=-1)
                    return lg
                if _k == "act_scale":
                    return lg * (1.0 + 0.01 * x.abs().mean(dim=-1, keepdim=True))
                if _k == "act_res":
                    return lg + 0.01 * x
                return lg.masked_fill(x < -4.0, -1000.0)

            m3.lm_head.forward = _lm20_3  # type: ignore[method-assign]
            r3 = self_speculative_generate_v80(m3, h_bf, _PROMPT, config=_SCFG)
            assert torch.equal(r3.output_ids, direct_greedy_generate_v80(m3, _PROMPT, _SCFG.max_new_tokens))

    # R20-04: Explicit 4-dtype tied MiniQwen2 under FakeTensorMode + repeated GC (0 id(stor) reuse false rejections)!
    for fdt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for _ in range(3):
            with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
                mf = MiniQwen2ForCausalLMV80(_CFG_M, dtype=fdt).eval()
                mf.lm_head.weight = mf.model.embed_tokens.weight
                pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
                sess_f: dict[str, Any] = {}
                for _step in range(2):
                    gf = _ForwardOperandGuardV80(*_collect_step_storages_v80(mf, None), session_lm_taint=sess_f)
                    gf.set_step_input_ids(pf)
                    with gf:
                        outf = mf(pf)
                    gf.validate_output_logits(outf.logits)
                    del outf, gf
                    gc.collect()

    # R20-05: Broadcast bool-mask index_put_ (128 B -> FAIL) vs 1-True scalar bool-mask (4 B -> PASS)!
    for bkind, exp_b, exp_ok in (("bcast_4x8", 128, False), ("scalar_1", 4, True)):
        m5 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        if bkind == "bcast_4x8":
            m5.model.register_buffer("bm_dst", torch.zeros((8, 8), dtype=torch.float32))
            bm = torch.tensor([True, False, True, False, True, False, True, False])
            bv = torch.ones((1, 8), dtype=torch.float32)
        else:
            m5.model.register_buffer("bm_dst", torch.zeros(32, dtype=torch.float32))
            bm = torch.zeros(32, dtype=torch.bool)
            bm[0] = True
            bv = torch.tensor(1.0, dtype=torch.float32)
        on5 = m5.model.norm.forward

        def _f20_5(
            x: torch.Tensor, _m: Any = m5, _f: Any = on5, _bm: torch.Tensor = bm, _bv: torch.Tensor = bv
        ) -> torch.Tensor:
            _m.model.bm_dst.index_put_((_bm,), _bv, accumulate=False)
            return _f(x)

        m5.model.norm.forward = _f20_5  # type: ignore[method-assign]
        r5 = self_speculative_generate_v80(m5, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r5.runtime_ledger.verify_backbone == 74880 + exp_b
        assert r5.crossover_gate["passes"] is exp_ok

    # R20-06: resize_ is 0 B metadata-only AND same-pointer growth indexes newly exposed [4:64] elements!
    for rkind in ("grow_new", "same_ptr_grow"):
        m6 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        if rkind == "grow_new":
            m6.model.register_buffer("r_buf", torch.zeros(4, dtype=torch.float32))
        else:
            big64 = torch.zeros(64, dtype=torch.float32)
            big64.resize_(4)
            m6.model.register_buffer("r_buf", big64)
        on6 = m6.model.norm.forward

        def _f20_6(x: torch.Tensor, _m: Any = m6, _f: Any = on6, _rk: str = rkind) -> torch.Tensor:
            if _rk == "grow_new":
                _m.model.r_buf.resize_(32)
                _m.model.r_buf.fill_(1.0)
            else:
                _m.model.r_buf.resize_(64)
                _m.model.r_buf[32:64].fill_(1.0)
            out_n = _f(x)
            _m.model.r_buf.resize_(4)
            return out_n

        m6.model.norm.forward = _f20_6  # type: ignore[method-assign]
        r6 = self_speculative_generate_v80(m6, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
        assert r6.runtime_ledger.verify_backbone == 74880 + 128
        assert r6.crossover_gate["passes"] is False

    # R20-07: Stashing tag=8 float OR bool->float in dyadic aux_kv_tbl (k_min / is_exact_const) across steps REJECTED!
    for st_mode in ("k_min_float", "exact_bool_to_float"):
        m7 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m7.lm_head.weight = m7.model.embed_tokens.weight
        m7.model.register_buffer("reg_eye", torch.eye(32, dtype=torch.float32))
        id_p = torch.arange(32, dtype=torch.int64).unsqueeze(0)
        k_min_buf = torch.zeros((32, 32), dtype=torch.float32)
        iso_buf = torch.zeros((32, 32), dtype=torch.bool)
        fake_cache = type("_C", (), {"layers": [type("_L", (), {"k_min": k_min_buf, "is_exact_const": iso_buf})()]})()
        sess7: dict[str, Any] = {}
        g0 = _ForwardOperandGuardV80(*_collect_step_storages_v80(m7, fake_cache), session_lm_taint=sess7)
        g0.set_step_input_ids(id_p)
        with g0:
            rows0 = torch.nn.functional.linear(m7.model.embed_tokens(id_p)[0], m7.model.reg_eye)
            if st_mode == "k_min_float":
                k_min_buf.copy_((rows0 > 0).float())
            else:
                iso_buf.copy_(rows0 > 0)
        g1 = _ForwardOperandGuardV80(*_collect_step_storages_v80(m7, fake_cache), session_lm_taint=sess7)
        g1.set_step_input_ids(_PROMPT)
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"), g1:
            if st_mode == "k_min_float":
                _ = k_min_buf + 0.0
            else:
                _ = iso_buf.float()

    # Direct unit coverage for _TaintStateV80 edge paths (meta/FakeTensor, empty, swap dtype err, eviction, logits)!
    from chord_v80.transpile_recipe.span_index import _AddrSpanTableV80
    from chord_v80.transpile_recipe.taint_state import _is_lossless_int_cast_v80, _TaintStateV80

    assert _is_lossless_int_cast_v80(torch.float32, torch.int64) is False
    empty_lm = _AddrSpanTableV80()
    ts0 = _TaintStateV80(empty_lm, {}, lambda _d, _lo, _hi: None)
    x_real = torch.ones(4, dtype=torch.float32)
    x_emp = torch.empty(0, dtype=torch.float32)
    x_meta = torch.empty(4, device="meta", dtype=torch.float32)
    assert ts0.lookup("cuda:9", (0, 16, 0, (), (), 4, True), x_real) is None
    ts0.add(x_emp, torch.float32, 3, 1)
    ts0.evict_nonperm(x_emp)
    ts0.evict_nonperm(x_real)
    ts0.validate_output_logits(x_emp)
    ts0.validate_output_logits(x_real)
    with pytest.raises(ValueError, match="via storage swap"):
        ts0.seed_primary_tensor(x_real.bfloat16(), torch.float32, None)
    with pytest.raises(ValueError, match="via storage swap"):
        ts0.check_failed()
    empty_lm.add(x_meta, torch.float32)
    ts1 = _TaintStateV80(empty_lm, {}, lambda _d, _lo, _hi: None)
    ts1.seed_primary_tensor(x_meta, torch.float32, empty_lm.iter_real_entries()[0][:2])
    ts1.evict_nonperm(x_meta)
    assert ts1.lookup_tensor(x_meta) == (torch.float32, 0, -1)
    m_tmp = torch.empty(4, device="meta", dtype=torch.float32)
    ts1.add(m_tmp, torch.float32, 5, 1)
    with pytest.raises(ValueError, match="readout bypass"):
        ts1.validate_output_logits(m_tmp)
    ts2 = _TaintStateV80(empty_lm, {}, lambda _d, _lo, _hi: None)
    ts2.add(m_tmp, torch.float32, 5, 1)
    ts2.evict_nonperm(m_tmp)
    assert ts2.lookup_tensor(m_tmp) is None
    with pytest.raises(ValueError, match="missing lm_head provenance"):
        ts2.validate_output_logits(x_real)
    ts3 = _TaintStateV80(empty_lm, {}, lambda _d, _lo, _hi: None)
    ts3.add(x_real, torch.float32, 5, 1)
    with pytest.raises(ValueError, match="readout bypass"):
        ts3.validate_output_logits(x_real)
    ts3.evict_nonperm(x_real)
    assert ts3.lookup_tensor(x_real) is None
    x_gc = torch.ones(4, dtype=torch.float32)
    ts3.add(x_gc, torch.float32, 5, 1)
    del x_gc
    gc.collect()


def test_r21_partial_evict_set_zero_scalar_bool_and_fakecuda_postproc() -> None:
    """R21 regressions: P0-R21-01 partial/empty/bool evict, P1-R21-01 set_ & 0-D bool, P1-R21-02 FakeCUDA postproc."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80
    from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80, _tensor_layout_v80
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80
    from chord_v80.transpile_recipe.taint_state import _layout_covered_by_union_v80

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)

    # P0-R21-01 Repro 1: Partial/empty/all-False overwrite of rep=w.clone() MUST NOT evict tag=0!
    for ev_k in ("slice_zero", "empty_ifill", "all_false_iput", "all_false_mfill"):
        m1 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m1.lm_head.weight[0, 0] = 1.0
            m1.lm_head.weight[1, 0] = 1.0 + (2.0**-9)

        def _lm_ev(x: torch.Tensor, _m: Any = m1, _ek: str = ev_k) -> torch.Tensor:
            rep = _m.lm_head.weight.clone()
            if _ek == "slice_zero":
                rep[-1].zero_()
            elif _ek == "empty_ifill":
                rep.index_fill_(0, torch.empty(0, dtype=torch.int64), 0.0)
            elif _ek == "all_false_iput":
                rep.index_put_((torch.zeros(rep.shape[0], dtype=torch.bool),), torch.tensor(0.0))
            else:
                rep.masked_fill_(torch.zeros_like(rep, dtype=torch.bool), 0.0)
            return torch.nn.functional.linear(x, rep.bfloat16().float())

        m1.lm_head.forward = _lm_ev  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m1, h_f32, _PROMPT, config=_SCFG)

    # P1-R21-01(a): buf.set_(src) is 0 B metadata-only (must NOT charge 256 B via src arg)!
    m_set = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
    m_set.model.register_buffer("s_buf", torch.zeros(64, dtype=torch.float32))
    src64 = torch.ones(64, dtype=torch.float32)
    on_set = m_set.model.norm.forward

    def _f_set(x: torch.Tensor, _m: Any = m_set, _f: Any = on_set, _s: torch.Tensor = src64) -> torch.Tensor:
        _m.model.s_buf.set_(_s)
        return _f(x)

    m_set.model.norm.forward = _f_set  # type: ignore[method-assign]
    r_set = self_speculative_generate_v80(m_set, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105504)
    assert r_set.runtime_ledger.verify_backbone == 74880
    assert r_set.crossover_gate["passes"] is True

    # P1-R21-01(b) / P1-R22-01 / P2-R22-01: Direct index_put_ 0-D bool standalone & mixed indices!
    for ikind, exp_b, exp_ok in (
        ("0d_true", 256, False),
        ("0d_false", 0, True),
        ("0d_false_idx3", 32, False),
        ("0d_false_idx3_acc", 64, False),
    ):
        m_0d = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m_0d.model.register_buffer("b0_dst", torch.zeros((8, 8), dtype=torch.float32))
        on_0d = m_0d.model.norm.forward

        def _f_0d(x: torch.Tensor, _m: Any = m_0d, _f: Any = on_0d, _ik: str = ikind) -> torch.Tensor:
            if _ik == "0d_true":
                _m.model.b0_dst.index_put_((torch.tensor(True),), torch.tensor(1.0), accumulate=False)
            elif _ik == "0d_false":
                _m.model.b0_dst.index_put_((torch.tensor(False),), torch.tensor(1.0), accumulate=False)
            elif _ik == "0d_false_idx3":
                _m.model.b0_dst.index_put_(
                    (torch.tensor(False), torch.tensor([3])), torch.tensor(1.0), accumulate=False
                )
            else:
                _m.model.b0_dst.index_put_(
                    (torch.tensor(False), torch.tensor([3])), torch.tensor(1.0), accumulate=True
                )
            return _f(x)

        m_0d.model.norm.forward = _f_0d  # type: ignore[method-assign]
        r_0d = self_speculative_generate_v80(m_0d, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105456)
        assert r_0d.runtime_ledger.verify_backbone == 74880 + exp_b
        assert r_0d.crossover_gate["passes"] is exp_ok

    # P1-R21-02(a): FakeCUDA tied scale/residual postproc PASS (BF16/FP32); FakeCUDA partial zero keeps tag0!
    for fdt in (torch.bfloat16, torch.float32):
        for pp_k in ("act_scale", "act_res"):
            with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
                mf = MiniQwen2ForCausalLMV80(_CFG_M, dtype=fdt).eval()
                mf.lm_head.weight = mf.model.embed_tokens.weight
                ol_f = mf.lm_head.forward

                def _lm_f(x: torch.Tensor, _ol: Any = ol_f, _k: str = pp_k) -> torch.Tensor:
                    lg = _ol(x)
                    if _k == "act_scale":
                        return lg * (1.0 + 0.01 * x.abs().mean(dim=-1, keepdim=True))
                    return lg + 0.01 * x

                mf.lm_head.forward = _lm_f  # type: ignore[method-assign]
                pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
                gf = _ForwardOperandGuardV80(*_collect_step_storages_v80(mf, None))
                gf.set_step_input_ids(pf)
                with gf:
                    outf = mf(pf)
                gf.validate_output_logits(outf.logits)

    with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
        mf2 = MiniQwen2ForCausalLMV80(_CFG_M, dtype=torch.float32).eval()
        gf2 = _ForwardOperandGuardV80(*_collect_step_storages_v80(mf2, None))
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"), gf2:
            rep_f = mf2.lm_head.weight.clone()
            rep_f[-1].zero_()
            _ = rep_f.bfloat16()

    # Direct coverage of _layout_covered_by_union_v80 (dense, overlapping, disjoint gap, huge stride fail-closed)!
    buf_u = torch.zeros((4, 8), dtype=torch.float32)
    l_all = _tensor_layout_v80(buf_u)
    l_r0 = _tensor_layout_v80(buf_u[:2])
    l_r1 = _tensor_layout_v80(buf_u[2:])
    l_r0b = _tensor_layout_v80(buf_u[1:3])
    assert l_all is not None and l_r0 is not None and l_r1 is not None and l_r0b is not None
    assert _layout_covered_by_union_v80(l_all[1], [l_r0[1], l_r1[1]]) is True
    assert _layout_covered_by_union_v80(l_all[1], [l_r0[1], l_r0b[1], l_r1[1]]) is True
    assert _layout_covered_by_union_v80(l_all[1], [l_r0[1]]) is False
    l_c0 = _tensor_layout_v80(buf_u[:, :3])
    l_c2 = _tensor_layout_v80(buf_u[:, 5:])
    assert l_c0 is not None and l_c2 is not None
    assert _layout_covered_by_union_v80(l_all[1], [l_c0[1], l_c2[1]]) is False
    huge_lay = (0, 2000000, 0, (70000, 1), (8, 1), 4, False)
    assert _layout_covered_by_union_v80(huge_lay, [l_r0[1]]) is False
    assert _layout_covered_by_union_v80((0, 32, 0, (), (), 4, True), [huge_lay]) is False


def test_r22_reloc_bitview_meta_masked_acc_scatter_and_fakecuda_partial() -> None:
    """R22 regressions: resize reloc, bit-view, meta/masked/0d/acc/scatter accounting, & FakeCUDA partial logits."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80
    from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80
    from chord_v80.transpile_recipe.taint_state import _is_zero_weighted_src_v80

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)

    # P0-R22-01: Dynamic LM replica relocation (resize_ / alias resize_) AND in-place bit-reinterpretation REJECTED!
    for rkind in ("resize_reloc", "alias_resize_reloc", "bit_and_i32", "bf16_lo_zero"):
        m_r = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m_r.lm_head.weight[0, 0] = 1.0
            m_r.lm_head.weight[1, 0] = 1.0 + (2.0**-9)

        def _lm_r22(x: torch.Tensor, _m: Any = m_r, _rk: str = rkind) -> torch.Tensor:
            w = _m.lm_head.weight
            if int(x.shape[1]) == 1:
                return torch.nn.functional.linear(x, w)
            rep = w.clone()
            if _rk == "resize_reloc":
                rep.resize_(64, 32)
                rep.resize_(32, 32)
                return torch.nn.functional.linear(x, rep.bfloat16().float())
            if _rk == "alias_resize_reloc":
                al = rep.view(-1)
                al.resize_(2048)
                rep.resize_(32, 32)
                return torch.nn.functional.linear(x, rep.bfloat16().float())
            if _rk == "bit_and_i32":
                rep.view(torch.int32).bitwise_and_(-65536)
                return torch.nn.functional.linear(x, rep)
            rep.view(torch.bfloat16).view(32, 32, 2)[..., 0].zero_()
            return torch.nn.functional.linear(x, rep)

        m_r.lm_head.forward = _lm_r22  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m_r, h_f32, _PROMPT, config=_SCFG)

    # P1-R22-02 & P1-R22-03: meta-ops 0 B, masked_fill_/masked_scatter_, 0-D index_fill_, uncapped acc, scatter src!
    for akind, exp_b in (
        ("transpose_", 0),
        ("unsqueeze_", 0),
        ("mfill_false", 0),
        ("mfill_diag", 32),
        ("mscatter_diag", 32),
        ("scalar_ifill", 4),
        ("scalar_ifill_empty", 0),
        ("acc_scatter_add", 48),
        ("acc_index_add", 48),
        ("acc_index_put", 48),
        ("acc_put", 48),
        ("reg_scatter_src", 24),
    ):
        m_a = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        m_a.model.register_buffer("buf88", torch.zeros((8, 8), dtype=torch.float32))
        m_a.model.register_buffer("src88", torch.ones((8, 8), dtype=torch.float32))
        m_a.model.register_buffer("buf0d", torch.zeros((), dtype=torch.float32))
        m_a.model.register_buffer("buf2", torch.zeros(2, dtype=torch.float32))
        on_a = m_a.model.norm.forward

        def _f_a(x: torch.Tensor, _m: Any = m_a, _f: Any = on_a, _ak: str = akind) -> torch.Tensor:
            if _ak == "transpose_":
                _m.model.buf88.transpose_(0, 1)
            elif _ak == "unsqueeze_":
                _m.model.buf88.unsqueeze_(0)
                _m.model.buf88.squeeze_(0)
            elif _ak == "mfill_false":
                _m.model.buf88.masked_fill_(torch.zeros((8, 8), dtype=torch.bool), 1.0)
            elif _ak == "mfill_diag":
                _m.model.buf88.masked_fill_(torch.eye(8, dtype=torch.bool), 1.0)
            elif _ak == "mscatter_diag":
                _m.model.buf88.masked_scatter_(torch.eye(8, dtype=torch.bool), torch.ones(8))
            elif _ak == "scalar_ifill":
                _m.model.buf0d.index_fill_(0, torch.tensor([0]), 1.0)
            elif _ak == "scalar_ifill_empty":
                _m.model.buf0d.index_fill_(0, torch.empty(0, dtype=torch.int64), 1.0)
            elif _ak == "acc_scatter_add":
                _m.model.buf2.scatter_add_(0, torch.zeros(6, dtype=torch.int64), torch.ones(6))
            elif _ak == "acc_index_add":
                _m.model.buf2.index_add_(0, torch.zeros(6, dtype=torch.int64), torch.ones(6))
            elif _ak == "acc_index_put":
                _m.model.buf2.index_put_((torch.zeros(6, dtype=torch.int64),), torch.ones(6), accumulate=True)
            elif _ak == "acc_put":
                _m.model.buf2.put_(torch.zeros(6, dtype=torch.int64), torch.ones(6), accumulate=True)
            else:
                _m.model.buf88.scatter_(0, torch.zeros((3, 1), dtype=torch.int64), _m.model.src88)
            return _f(x)

        m_a.model.norm.forward = _f_a  # type: ignore[method-assign]
        r_a = self_speculative_generate_v80(m_a, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105456)
        assert r_a.runtime_ledger.verify_backbone == 74880 + exp_b

    # P1-R22-04: FakeCUDA rejects incomplete logit coverage & its clone across ALL 4 dtypes (and accepts chunked full)!
    for fdt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
            mf = MiniQwen2ForCausalLMV80(_CFG_M, dtype=fdt).eval()
            mf.lm_head.weight = mf.model.embed_tokens.weight
            pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
            gf = _ForwardOperandGuardV80(*_collect_step_storages_v80(mf, None))
            gf.set_step_input_ids(pf)
            with gf:
                good_f = mf(pf).logits
                part_f = torch.zeros_like(good_f)
                part_f[..., 0].copy_(good_f[..., 0])
                part_cl = part_f.clone()
                full_f = torch.zeros_like(good_f)
                full_f[..., :16].copy_(good_f[..., :16])
                full_f[..., 16:].copy_(good_f[..., 16:])
                full_cl = full_f.clone()
            gf.validate_output_logits(full_f)
            gf.validate_output_logits(full_cl)
            with pytest.raises(ValueError, match="readout bypass"):
                gf.validate_output_logits(part_f)
            with pytest.raises(ValueError, match=r"readout bypass \(output tag=5\)"):
                gf.validate_output_logits(part_cl)

    # Direct unit coverage for _is_zero_weighted_src_v80, meta-tensor _dyn_fb multi-tag/GC/evict, & relocate_storage!
    import gc

    from chord_v80.transpile_recipe.span_index import _AddrSpanTableV80
    from chord_v80.transpile_recipe.taint_state import _TaintStateV80

    assert _is_zero_weighted_src_v80("addcmul", 1, (None, None, None), {"value": 0}) is True
    assert _is_zero_weighted_src_v80("lerp", 1, (None, None, 0.0), {}) is True
    assert _is_zero_weighted_src_v80("lerp", 0, (None, None, 1.0), {}) is True
    assert _is_zero_weighted_src_v80("lerp", 1, (None, None, 0.5), {}) is False
    mtbl = _AddrSpanTableV80()
    m_lm = torch.empty(4, device="meta", dtype=torch.float32)
    mtbl.add(m_lm, torch.float32)
    ts_m = _TaintStateV80(mtbl, {}, lambda _d, _lo, _hi: None)
    ts_m.seed_primary_tensor(m_lm, torch.float32, mtbl.iter_real_entries()[0][:2])  # dedup primary meta
    m_a = torch.empty(8, device="meta", dtype=torch.float32)
    assert ts_m.inspect_tensor(m_a) == (None, False, False)
    assert ts_m.inspect("", None, m_a) == (None, False, False)
    with pytest.raises(ValueError, match="missing lm_head provenance"):
        ts_m.validate_output_logits(m_a)
    ts_m = _TaintStateV80(mtbl, {}, lambda _d, _lo, _hi: None)
    ts_m.evict_nonperm(m_a)
    ts_m.add(m_a, torch.float32, 1, 1)
    ts_m.add(m_a, torch.float32, 1, 1)  # dedup
    ts_m.add(m_a, torch.float32, 5, 1)  # multi-tag prio (1 > 5)
    assert ts_m.inspect_tensor(m_a) == ((torch.float32, 1, 1), True, False)
    ts_m.validate_output_logits(m_a)
    ts_m.add(m_a, torch.float32, 9, 1)  # bad tag outranks 1
    assert ts_m.inspect_tensor(m_a) == ((torch.float32, 9, 1), True, True)
    with pytest.raises(ValueError, match=r"readout bypass \(output tag=9\)"):
        ts_m.validate_output_logits(m_a)
    ts_m.evict_nonperm(m_a[:4])  # non-full slice must NOT evict
    assert ts_m.inspect_tensor(m_a)[0] == (torch.float32, 9, 1)
    ts_m.add(m_lm, torch.float32, 5, 1)  # mixed perm + non-perm
    ts_m.evict_nonperm(m_lm)  # keeps perm entry
    assert ts_m.inspect_tensor(m_lm)[0] == (torch.float32, 0, -1)
    m_gc = torch.empty(4, device="meta", dtype=torch.float32)
    ts_m.add(m_gc, torch.float32, 5, 1)
    del m_gc
    gc.collect()
    # relocate_storage edge branches: missing dev, unchanged sibling, & dead weakref cleanup
    ts_m.relocate_storage("cuda:9", object(), 0, 16)
    r_keep = torch.ones(4, dtype=torch.float32)
    r_dead = torch.ones(4, dtype=torch.float32)
    ts_m.add(r_keep, torch.float32, 5, 1)
    ts_m.add(r_dead, torch.float32, 5, 1)
    ts_m.relocate_storage("cpu", object(), 0, 16)
    del r_dead
    gc.collect()
    ts_m.relocate_storage("cpu", r_keep.untyped_storage(), 0, 0)


def test_r23_kw_out_assembly_resize_as_zero_erase_views_manifest_and_fakecuda() -> None:
    """R23 regressions: P0-R23-01..05, P1-R23-01..04, & P2-R23-01 public FakeCUDA guarded generation."""
    from pathlib import Path

    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.op_rules import (
        _eval_lm_coverage_v80,
        _is_zero_weighted_src_v80,
        _merge_intervals_v80,
    )
    from chord_v80.transpile_recipe.recipe import _RECIPE_SOURCE_FILES
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80

    # P1-R23-04: _RECIPE_SOURCE_FILES MUST include EVERY module in src/chord_v80/transpile_recipe/!
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "chord_v80" / "transpile_recipe"
    expected_src = {f"src/chord_v80/transpile_recipe/{p.name}" for p in pkg_dir.glob("*.py")}
    assert set(_RECIPE_SOURCE_FILES) == expected_src

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)

    # P0-R23-01: Keyword out= on reinterpreted LM view (torch.zeros(..., out=low), torch.full(..., out=low)) REJECTED!
    for kw_k in ("zeros_out", "full_out"):
        m1 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        with torch.no_grad():
            m1.lm_head.weight[0, 0] = 1.0
            m1.lm_head.weight[1, 0] = 1.0 + (2.0**-9)
        ol1 = m1.lm_head.forward

        def _lm_kw(x: torch.Tensor, _m: Any = m1, _ol: Any = ol1, _k: str = kw_k) -> torch.Tensor:
            if int(x.shape[1]) == 1:
                return _ol(x)
            rep = _m.lm_head.weight.clone()
            low = rep.view(torch.bfloat16).reshape(32, 32, 2)[..., 0]
            if _k == "zeros_out":
                torch.zeros(low.shape, dtype=low.dtype, out=low)
            else:
                torch.full(low.shape, 0.0, dtype=low.dtype, out=low)
            return torch.nn.functional.linear(x, rep)

        m1.lm_head.forward = _lm_kw  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="via in-place reinterpreted view"):
            self_speculative_generate_v80(m1, h_f32, _PROMPT, config=_SCFG)

    # P0-R23-02..05: Tied BF16 assembly, resize_as_, zero-contrib, & overwrite-history bypasses ALL REJECTED!
    for bkind, bpat in (
        ("slice_scatter", "assembling logits"),
        ("slice_scatter_zero", "assembling incomplete logits"),
        ("select_scatter", "assembling logits"),
        ("cat_zeros", "assembling incomplete logits"),
        ("resize_as_good", r"readout bypass \(output tag=5\)"),
        ("addmm_beta0", r"readout bypass \(output tag=5\)"),
        ("addmm_alpha0", r"readout bypass \(output tag=5\)"),
        ("lerp_1", r"readout bypass \(output tag=5\)"),
        ("mul_zero_tensor", r"readout bypass \(output tag=5\)"),
        ("half_zero_add", r"readout bypass \(output tag=5\)"),
        ("evenodd_zero_add", r"readout bypass \(output tag=5\)"),
        ("add_out_good", r"readout bypass \(output tag=5\)"),
        ("mul0_direct", r"readout bypass \(output tag=5\)"),
    ):
        m2 = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        m2.lm_head.weight = m2.model.embed_tokens.weight
        ol2 = m2.lm_head.forward
        eye_bf = torch.eye(32, dtype=torch.bfloat16)

        def _lm_b(
            x: torch.Tensor, _ol: Any = ol2, _bk: str = bkind, _ey: torch.Tensor = eye_bf
        ) -> torch.Tensor:
            good = _ol(x)
            if int(x.shape[1]) == 1:
                return good
            if _bk == "slice_scatter":
                return good.slice_scatter(x, dim=-1)
            if _bk == "slice_scatter_zero":
                return good.slice_scatter(torch.zeros_like(good), dim=-1)
            if _bk == "select_scatter":
                return good.select_scatter(x[0], 0, 0)
            if _bk == "cat_zeros":
                return torch.cat((good[..., :1], torch.zeros_like(good[..., 1:])), dim=-1)
            if _bk == "resize_as_good":
                return x.clone().resize_as_(good)
            if _bk == "addmm_beta0":
                return torch.addmm(good[0], x[0], _ey, beta=0).unsqueeze(0)
            if _bk == "addmm_alpha0":
                return torch.addmm(x[0], good[0], _ey, alpha=0).unsqueeze(0)
            if _bk == "lerp_1":
                good.lerp_(x, 1.0)
                return good
            if _bk == "mul_zero_tensor":
                return x + good * torch.zeros((), dtype=good.dtype)
            if _bk == "half_zero_add":
                good[..., :16].zero_()
                good[..., 16:].zero_()
                return good + x
            if _bk == "evenodd_zero_add":
                good[..., 0::2].zero_()
                good[..., 1::2].zero_()
                return good + x
            if _bk == "add_out_good":
                torch.add(x, 0, out=good)
                return good
            good.mul_(0)
            return good

        m2.lm_head.forward = _lm_b  # type: ignore[method-assign]
        with pytest.raises(ValueError, match=bpat):
            self_speculative_generate_v80(m2, h_bf, _PROMPT, config=_SCFG)

    # Positive control: partial zero followed by restoring valid logits via copy_ STILL PASSES!
    m_rec = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
    m_rec.lm_head.weight = m_rec.model.embed_tokens.weight
    ol_rec = m_rec.lm_head.forward

    def _lm_rec(x: torch.Tensor, _ol: Any = ol_rec) -> torch.Tensor:
        g = _ol(x)
        g2 = g.clone()
        g[..., :16].zero_()
        g[..., :16].copy_(g2[..., :16])
        return g

    m_rec.lm_head.forward = _lm_rec  # type: ignore[method-assign]
    r_rec = self_speculative_generate_v80(m_rec, h_bf, _PROMPT, config=_SCFG)
    assert torch.equal(r_rec.output_ids, direct_greedy_generate_v80(m_rec, _PROMPT, _SCFG.max_new_tokens))

    # P1-R23-01 & P1-R23-02: diagonal/unfold 0 B, diagonal().zero_() 32 B, masked_scatter_ reg src 0/64 B!
    for vkind, exp_b, exp_ok in (
        ("diag_view", 0, True),
        ("unfold_view", 0, True),
        ("diag_zero", 32, True),
        ("mscatter_false", 0, True),
        ("mscatter_diag", 64, True),
    ):
        mv = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.float32)
        mv.model.register_buffer("v_dst", torch.zeros((8, 8), dtype=torch.float32))
        mv.model.register_buffer("v_src", torch.ones((8, 8), dtype=torch.float32))
        on_v = mv.model.norm.forward

        def _f_v(x: torch.Tensor, _m: Any = mv, _f: Any = on_v, _vk: str = vkind) -> torch.Tensor:
            if _vk == "diag_view":
                _ = _m.model.v_dst.diagonal()
            elif _vk == "unfold_view":
                _ = _m.model.v_dst.unfold(0, 2, 1)
            elif _vk == "diag_zero":
                _m.model.v_dst.diagonal().zero_()
            elif _vk == "mscatter_false":
                _m.model.v_dst.masked_scatter_(torch.zeros((8, 8), dtype=torch.bool), _m.model.v_src)
            else:
                _m.model.v_dst.masked_scatter_(torch.eye(8, dtype=torch.bool), _m.model.v_src)
            return _f(x)

        mv.model.norm.forward = _f_v  # type: ignore[method-assign]
        rv = self_speculative_generate_v80(mv, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105600)
        assert rv.runtime_ledger.verify_backbone == 74880 + exp_b
        assert rv.crossover_gate["passes"] is exp_ok

    # P1-R23-03: Metadata-only mutations on copied step IDs preserve trusted embedding provenance on tied models!
    for id_k in ("unsq_sq", "t_t", "resize_as", "as_strided"):
        mid = build_mini_qwen2_v80(_CFG_M, seed=19).to(dtype=torch.bfloat16)
        mid.lm_head.weight = mid.model.embed_tokens.weight
        oe_id = mid.model.embed_tokens.forward

        def _emb_id(ids: torch.Tensor, _oe: Any = oe_id, _ik: str = id_k) -> torch.Tensor:
            c = ids.clone()
            if _ik == "unsq_sq":
                c.unsqueeze_(0).squeeze_(0)
            elif _ik == "t_t":
                c.t_().t_()
            elif _ik == "resize_as":
                c.resize_as_(ids)
            else:
                c.as_strided_(c.shape, c.stride())
            return _oe(c)

        mid.model.embed_tokens.forward = _emb_id  # type: ignore[method-assign]
        rid = self_speculative_generate_v80(mid, h_bf, _PROMPT, config=_SCFG)
        assert torch.equal(rid.output_ids, direct_greedy_generate_v80(mid, _PROMPT, _SCFG.max_new_tokens))

    # P2-R23-01: Public self_speculative_generate_v80 under FakeTensorMode enforces guard across ALL 4 dtypes!
    cfg_f = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=8, init_vocab_cap=2, max_new_tokens=2, target_speedup=1.0)
    for fdt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
            mf = MiniQwen2ForCausalLMV80(_CFG_M, dtype=fdt).eval()
            mf.lm_head.weight = mf.model.embed_tokens.weight
            hf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(device="cuda", dtype=fdt)
            pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
            ol_f = mf.lm_head.forward

            def _partial_f(x: torch.Tensor, _ol: Any = ol_f) -> torch.Tensor:
                p = _ol(x)
                out_p = torch.zeros_like(p)
                out_p[..., 0].copy_(p[..., 0])
                return out_p

            mf.lm_head.forward = _partial_f  # type: ignore[method-assign]
            with pytest.raises(ValueError, match="readout bypass"):
                self_speculative_generate_v80(mf, hf, pf, config=cfg_f)

    # Edge unit coverage for op_rules helpers (_merge_intervals_v80, _eval_lm_coverage_v80, _is_zero_weighted_src_v80)
    assert _merge_intervals_v80([]) == []
    huge = (0, 3000000, 0, (70000, 1), (8, 1), 4, False)
    d32 = (0, 32, 0, (), (), 4, True)
    assert _eval_lm_coverage_v80(huge, [(d32, torch.float32, 1, 1, None), (d32, torch.float32, 10, 1, None)]) == (
        False, True
    )
    assert _eval_lm_coverage_v80(
        (0, 3000000, 0, (), (), 4, True),
        [(d32, torch.float32, 1, 1, None), (huge, torch.float32, 10, 1, None)],
    ) == (False, True)
    assert _is_zero_weighted_src_v80("lerp", 1, (None, None, torch.zeros(())), {}, lambda _t: True) is True
    assert _is_zero_weighted_src_v80("lerp", 1, (None, None, torch.zeros(())), {}) is True
    assert _is_zero_weighted_src_v80("lerp", 0, (None, None, torch.ones(())), {}) is True
    assert _is_zero_weighted_src_v80("mul", 0, (torch.ones(2), torch.ones(2)), {}) is False


def test_r24_premut_allowlist_failclosed_zerowt_erasure_alias_and_p1p2() -> None:
    """R25 regressions closing ALL 15 Astra R24 findings (P0-R24-01..07, P1-R24-01..07, P2-R24-01)."""
    import gc

    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.recipe import (
        MTPConfigV80,
        TranspileRecipeConfigV80,
        run_lean_guided_transpile_v80,
    )
    from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80
    from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80
    from chord_v80.transpile_recipe.spec_decode_ops import projected_q_on_support_v80, sliced_exact_metrics_v80
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80

    h_f32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    h_bf = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.bfloat16)

    # P0-R24-01: Pre-execution writable validation prevents mutation AND latches sticky session failure!
    for pkind in ("zeros_out", "zero_inplace", "tag2_inplace"):
        m1 = build_mini_qwen2_v80(_CFG_M, seed=24).to(dtype=torch.float32)
        mutated_flag = [False]

        def _lm_p01(x: torch.Tensor, _m: Any = m1, _pk: str = pkind, _fl: list[bool] = mutated_flag) -> torch.Tensor:
            w = _m.lm_head.weight
            if int(x.shape[1]) == 1:
                return torch.nn.functional.linear(x, w)
            if _pk == "tag2_inplace":
                wide = torch.nn.functional.linear(x, w).double()
                try:
                    wide.add_(0.0)
                except ValueError:
                    pass
                return torch.nn.functional.linear(x, w)
            rep = w.clone()
            low = rep.view(torch.bfloat16).view(32, 32, 2)[..., 0]
            try:
                if _pk == "zeros_out":
                    torch.zeros(low.shape, dtype=low.dtype, out=low)
                else:
                    low.zero_()
            except ValueError:
                pass
            _fl[0] = not bool(torch.equal(rep, w))
            return torch.nn.functional.linear(x, rep)

        m1.lm_head.forward = _lm_p01  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m1, h_f32, _PROMPT, config=_SCFG)
        assert mutated_flag[0] is False  # Blocked BEFORE func(*args, **kw) mutated replica!

    # P0-R24-02, P0-R24-03, P0-R24-04, P0-R24-05, P0-R24-06: All forged-tag1 / zero-wt / erasure / self-annih attacks!
    for akind in (
        "foreach_add_bleed", "foreach_copy_bleed", "addcmul_zero", "addcdiv_zero", "lerp_zero_t", "lerp_one_t",
        "nonallow_sin", "nonallow_maximum", "where_partial_fake", "where_all_false", "masked_fill_all_true",
        "missing_provenance", "tag0_addmm_beta0", "erase_then_zero", "erase_then_copy", "inplace_scatter_self",
        "sub_self", "div_self", "clamp_const", "clamp_tensor_eq", "rsub_self", "add_alpha_neg1",
        "inplace_sub_self", "inplace_div_self", "inplace_clamp_const",
    ):
        m2 = build_mini_qwen2_v80(_CFG_M, seed=24).to(dtype=torch.bfloat16)
        m2.lm_head.weight = m2.model.embed_tokens.weight
        ol2 = m2.lm_head.forward

        def _lm_p02(x: torch.Tensor, _m: Any = m2, _ol: Any = ol2, _ak: str = akind) -> torch.Tensor:
            good = _ol(x)
            if int(x.shape[1]) == 1:
                return good
            fake = torch.ones_like(good) * 0.25
            z = torch.zeros_like(good)
            if _ak == "foreach_add_bleed":
                return torch._foreach_add([good, fake], [0.0, 0.0])[1]
            if _ak == "foreach_copy_bleed":
                buf = torch.zeros_like(good)
                torch._foreach_copy_([fake, buf], [fake, good])
                return fake
            if _ak == "addcmul_zero":
                return torch.addcmul(fake, good, z)
            if _ak == "addcdiv_zero":
                return torch.addcdiv(fake, z, good + 1.0)
            if _ak == "lerp_zero_t":
                return torch.lerp(fake, good, z)
            if _ak == "lerp_one_t":
                return torch.lerp(good, fake, torch.ones_like(good))
            if _ak == "nonallow_sin":
                return torch.sin(good)
            if _ak == "nonallow_maximum":
                return torch.maximum(good, fake)
            if _ak == "where_partial_fake":
                mk = torch.zeros_like(good, dtype=torch.bool)
                mk[..., 0] = True
                return torch.where(mk, good, fake)
            if _ak == "where_all_false":
                return torch.where(torch.zeros_like(good, dtype=torch.bool), good, torch.zeros_like(good))
            if _ak == "masked_fill_all_true":
                return good.masked_fill(torch.ones_like(good, dtype=torch.bool), 0.0)
            if _ak == "missing_provenance":
                return fake
            if _ak == "tag0_addmm_beta0":
                w = _m.lm_head.weight
                return w.addmm(torch.ones((32, 32), dtype=w.dtype), torch.ones((32, 32), dtype=w.dtype), beta=0)[
                    : int(x.shape[1])
                ].unsqueeze(0)
            if _ak == "erase_then_zero":
                good[..., 1:].copy_(fake[..., 1:])
                good[..., 1:].zero_()
                return good
            if _ak == "erase_then_copy":
                good[..., 1:].copy_(fake[..., 1:])
                good[..., 1:].copy_(fake[..., 1:])
                return good
            if _ak == "inplace_scatter_self":
                idx = torch.zeros_like(good, dtype=torch.int64)
                good.scatter_(-1, idx, good.clone())
                return good
            if _ak == "sub_self":
                return (good - good) + fake
            if _ak == "div_self":
                return (good / good) * fake
            if _ak == "clamp_const":
                return torch.clamp(good, 0.0, 0.0) + fake
            if _ak == "clamp_tensor_eq":
                return torch.clamp(good, z, z) + fake
            if _ak == "rsub_self":
                return torch.rsub(good, good) + fake
            if _ak == "add_alpha_neg1":
                return torch.add(good, good, alpha=-1) + fake
            if _ak == "inplace_sub_self":
                good.sub_(good)
                return good + fake
            if _ak == "inplace_div_self":
                good.div_(good)
                return good * fake
            good.clamp_(0.0, 0.0)
            return good + fake

        m2.lm_head.forward = _lm_p02  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m2, h_bf, _PROMPT, config=_SCFG)

    # P0-R24-07: External-storage frombuffer alias survives del owner + gc.collect() (same-step & cross-step)!
    for cross in (False, True):
        m7 = build_mini_qwen2_v80(_CFG_M, seed=24).to(dtype=torch.float32)
        raw = bytearray(32 * 32 * 4 + 4)
        surv_box: list[Any] = [None]
        step_cnt = [0]

        def _lm_p07(
            x: torch.Tensor,
            _m: Any = m7,
            _raw: bytearray = raw,
            _sb: list[Any] = surv_box,
            _sc: list[int] = step_cnt,
            _cr: bool = cross,
        ) -> torch.Tensor:
            _sc[0] += 1
            w = _m.lm_head.weight
            if _sc[0] == 1:
                owner = torch.frombuffer(_raw, dtype=torch.float32)[1:].reshape(32, 32)
                _sb[0] = torch.frombuffer(_raw, dtype=torch.float32, offset=4).reshape(32, 32)
                owner.copy_(w)
                del owner
                gc.collect()
                if _cr:
                    return torch.nn.functional.linear(x, w)
            return torch.nn.functional.linear(x, _sb[0].bfloat16().float())

        m7.lm_head.forward = _lm_p07  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
            self_speculative_generate_v80(m7, h_f32, _PROMPT, config=_SCFG)

    # P1-R24-01 & P1-R24-02: unsafe_split/unsafe_chunk/_neg_view/conj 0 B + masked_scatter_ broadcast shape!
    cfg_co = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, target_speedup=1.0)
    for ak, exp_b in (("unsafe_views", 0), ("mscatter_bcast", 256)):
        ma = build_mini_qwen2_v80(_CFG_M, seed=24).to(dtype=torch.float32)
        ma.model.register_buffer("buf88", torch.zeros((8, 8), dtype=torch.float32))
        on_a = ma.model.norm.forward

        def _fa(x: torch.Tensor, _m: Any = ma, _f: Any = on_a, _ak: str = ak) -> torch.Tensor:
            if _ak == "unsafe_views":
                _ = torch.ops.aten.unsafe_split.Tensor(_m.model.buf88, 4, 0)
                _ = torch.ops.aten.unsafe_chunk.default(_m.model.buf88, 2, 0)
                _ = torch.ops.aten._neg_view.default(_m.model.buf88)
                _ = torch.ops.aten.conj.default(_m.model.buf88)
            else:
                _m.model.buf88.masked_scatter_(torch.ones((1, 8), dtype=torch.bool), torch.ones(64))
            return _f(x)

        ma.model.norm.forward = _fa  # type: ignore[method-assign]
        ra = self_speculative_generate_v80(ma, h_f32, _PROMPT, config=cfg_co, baseline_cycle_bytes=105456)
        assert ra.runtime_ledger.verify_backbone == 74880 + exp_b

    # P1-R24-03, P1-R24-04 (positive partial-zero + FakeCUDA const prop), P1-R24-05 (fill_ tensor), P1-R24-06 (addmm_)!
    for pkind in ("id_resize_reloc", "partial_zero_one", "addmm_inplace", "baddbmm_inplace", "where_full_const"):
        mp = build_mini_qwen2_v80(_CFG_M, seed=24).to(dtype=torch.bfloat16)
        mp.lm_head.weight = mp.model.embed_tokens.weight
        if pkind == "id_resize_reloc":
            oe = mp.model.embed_tokens.forward

            def _emb_reloc(ids: torch.Tensor, _oe: Any = oe) -> torch.Tensor:
                c = ids.clone()
                sh = c.shape
                c.resize_(2048)
                c.resize_(sh)
                return _oe(c)

            mp.model.embed_tokens.forward = _emb_reloc  # type: ignore[method-assign]
        else:
            olp = mp.lm_head.forward

            def _lm_pos(x: torch.Tensor, _m: Any = mp, _ol: Any = olp, _pk: str = pkind) -> torch.Tensor:
                w = _m.lm_head.weight
                if _pk == "addmm_inplace":
                    res = torch.empty((int(x.shape[1]), 32), dtype=w.dtype)
                    res.addmm_(x[0], w.T, beta=0)
                    return res.unsqueeze(0)
                if _pk == "baddbmm_inplace":
                    res = torch.empty((1, int(x.shape[1]), 32), dtype=w.dtype)
                    res.baddbmm_(x, w.T.unsqueeze(0), beta=0)
                    return res
                g = _ol(x)
                if _pk == "partial_zero_one":
                    pair = torch.ones(2, dtype=g.dtype)
                    pair[:1].zero_()
                    return g * pair[1]
                return torch.where(g > -1000.0, g, torch.full_like(g, -1e4))

            mp.lm_head.forward = _lm_pos  # type: ignore[method-assign]
        rp = self_speculative_generate_v80(mp, h_bf, _PROMPT, config=_SCFG)
        assert torch.equal(rp.output_ids, direct_greedy_generate_v80(mp, _PROMPT, _SCFG.max_new_tokens))

    # P1-R24-04 & P1-R24-05 on FakeCUDA across all 4 dtypes: const propagation + fill_(tensor_zero) no crash!
    for fdt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
            mf = MiniQwen2ForCausalLMV80(_CFG_M, dtype=fdt).eval()
            mf.lm_head.weight = mf.model.embed_tokens.weight
            pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
            gf = _ForwardOperandGuardV80(*_collect_step_storages_v80(mf, None))
            gf.set_step_input_ids(pf)
            with gf:
                good_f = mf(pf).logits
                z0 = torch.zeros((), device="cuda", dtype=fdt)
                z_cl = z0.clone()
                z_add = z0 + 0
                z_fill = torch.ones((), device="cuda", dtype=fdt)
                z_fill.fill_(z0)
                bad_z1 = good_f * z_cl
                bad_z2 = good_f * z_add
                bad_z3 = good_f * z_fill
                pair_f = torch.ones(2, device="cuda", dtype=fdt)
                pair_f[:1].zero_()
                ok_pair = good_f * pair_f[1]
            gf.validate_output_logits(ok_pair)
            for bz in (bad_z1, bad_z2, bad_z3):
                assert gf._taint.inspect_tensor(bz)[0] is None
            with pytest.raises(ValueError, match="missing lm_head provenance"):
                gf.validate_output_logits(bad_z1)

    # P1-R24-07: recipe.py threads _session_lm_taint into installed_ref direct_greedy_generate_v80!
    m_rec = build_mini_qwen2_v80(_CFG_M, seed=24).to(dtype=torch.float32)
    rec_calls = [0]
    orig_rec_lm = m_rec.lm_head.forward

    def _lm_late_cast(x: torch.Tensor) -> torch.Tensor:
        rec_calls[0] += 1
        if rec_calls[0] >= 5:  # Fires ONLY during installed_ref direct_greedy_generate_v80!
            return torch.nn.functional.linear(x, m_rec.lm_head.weight.bfloat16().float())
        return orig_rec_lm(x)

    m_rec.lm_head.forward = _lm_late_cast  # type: ignore[method-assign]
    rec_cfg = TranspileRecipeConfigV80(
        apply_hadamard=False,
        mtp_config=MTPConfigV80(
            gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, vocab_chunk_size=16, damped_steps=2
        ),
        decode_config=SelfSpecDecodeConfigV80(
            max_new_tokens=2, gamma=2, vocab_cap=16, init_vocab_cap=8, temperature=0.0
        ),
        verify_greedy_parity=True,
        restore_model_after_run=True,
    )
    with pytest.raises(ValueError, match="Dynamic lm_head weight/bias dtype"):
        run_lean_guided_transpile_v80(m_rec, _PROMPT, _PROMPT, config=rec_cfg, model_id="synthetic-r24-p1-07")

    # P2-R24-01: projected_q_on_support_v80 & sliced_exact_metrics_v80 fail closed on empty/non-bool/all-False!
    with pytest.raises(ValueError, match="Shape mismatch"):
        projected_q_on_support_v80(torch.empty((0,), dtype=torch.float64), torch.empty((0,), dtype=torch.bool))
    with pytest.raises(ValueError, match="Shape mismatch"):
        sliced_exact_metrics_v80(torch.empty((0,), dtype=torch.float64), torch.empty((0,), dtype=torch.bool))
    with pytest.raises(ValueError, match="must be bool"):
        projected_q_on_support_v80(torch.ones(3, dtype=torch.float64), torch.tensor([1, 0, 0], dtype=torch.int64))
    with pytest.raises(ValueError, match="at least one support token"):
        sliced_exact_metrics_v80(torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.bool))


def test_r25_all_18_findings_view_out_empty_foreach_reint_role_cancel_mask_gen_and_p1p2() -> None:
    """R26 regressions closing ALL 18 Astra R25 findings (P0-01..P0-08, P1-01..P1-09, P2-01)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.transpile_recipe.recipe import (
        MTPConfigV80,
        TranspileRecipeConfigV80,
        run_lean_guided_transpile_v80,
    )
    from chord_v80.transpile_recipe.runtime_guard import _ForwardOperandGuardV80 as Guard
    from chord_v80.transpile_recipe.span_index import _collect_step_storages_v80 as tables
    from chord_v80.transpile_recipe.spec_decode_ops import projected_q_on_support_v80, sliced_exact_metrics_v80
    from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ForCausalLMV80

    def _mk(dt: torch.dtype = torch.float32) -> tuple[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = nn.Module()
        m.lm_head = nn.Linear(4, 4, bias=False).to(dt)
        with torch.no_grad():
            m.lm_head.weight.copy_(torch.eye(4, dtype=dt))
        x = torch.arange(1, 17, dtype=dt).view(4, 4)
        return m, m.lm_head.weight, x, x.flip(1)

    def _reject(fn: Any, dt: torch.dtype = torch.float32) -> None:
        m, w, x, a = _mk(dt)
        q = Guard(*tables(m, None))
        with pytest.raises(ValueError):
            with q:
                g = m.lm_head(x)
                y = fn(m, w, x, a, g)
            q.validate_output_logits(y)

    # P0-01: Writable view overloads bypass dispatch validation
    _reject(lambda m, w, x, a, g: (torch.ops.aten._unsafe_view.out(a, list(g.shape), out=g), g)[1])
    _reject(lambda m, w, x, a, g: (torch.ops.aten.unsafe_split.Tensor_out(a, 2, 0, out=list(g.chunk(2))), g)[1])
    _reject(
        lambda m, w, x, a, g: (torch.ops.aten.unsafe_split_with_sizes.out(a, [2, 2], 0, out=list(g.chunk(2))), g)[1]
    )

    # P0-02: Empty writable destination view sharing protected LM storage
    def _p02(m: Any, w: Any, x: Any, a: Any, g: Any) -> torch.Tensor:
        r = w.clone()
        dst = r.view(torch.int32)[1:1]
        torch.zeros(r[1:].shape, dtype=torch.int32, out=dst)
        return x @ r.T

    _reject(_p02)

    # P0-03: Mixed _foreach_copy_ destination erasure (CPU + 4 FakeCUDA dtypes)
    def _p03(m: Any, w: Any, x: Any, a: Any, g: Any) -> torch.Tensor:
        b = g.clone()
        torch._foreach_copy_([g[:2], g[2:]], [b[:2], a[2:]])
        return g

    _reject(_p03)

    # P0-04: Widened-logit bit reinterpretation (BF16->FP32->BF16[::2], FP32->FP64->FP32[::2])
    _reject(lambda m, w, x, a, g: g.float().view(torch.bfloat16)[..., ::2], dt=torch.bfloat16)
    _reject(lambda m, w, x, a, g: g.double().view(torch.float32)[..., ::2], dt=torch.float32)

    # P0-05: Contraction role (addmm alpha=0), partial replica, broadcast/repeat row, partial zeroed replica
    _reject(lambda m, w, x, a, g: torch.addmm(w, x, a, alpha=0))
    _reject(lambda m, w, x, a, g: x @ w[:1].expand_as(w).T)
    _reject(lambda m, w, x, a, g: x @ w[:1].expand_as(w).clone().T)
    _reject(lambda m, w, x, a, g: x @ w[:1].repeat(4, 1).T)
    _reject(lambda m, w, x, a, g: x @ torch.cat([w[:1]] * 4, dim=0).T)

    def _p05_part(m: Any, w: Any, x: Any, a: Any, g: Any) -> torch.Tensor:
        r = torch.zeros_like(w)
        r[:1].copy_(w[:1])
        return (x @ r.T)[:, 1:]

    def _p05_zero(m: Any, w: Any, x: Any, a: Any, g: Any) -> torch.Tensor:
        r = w.clone()
        r[1:].zero_()
        return x @ r.T

    _reject(_p05_part)
    _reject(_p05_zero)

    # P0-06: Algebraic cancellation across clones, aliases, broadcasts, tensor clamp, chained clamp/relu/sigmoid, 0/g
    _reject(lambda m, w, x, a, g: g - g.clone() + a)
    _reject(lambda m, w, x, a, g: g + (-g) + a)
    _reject(lambda m, w, x, a, g: g[0] - g[0].expand_as(g) + a)
    _reject(lambda m, w, x, a, g: g.clamp(torch.zeros_like(g), torch.zeros_like(g)) + a)
    _reject(lambda m, w, x, a, g: g.clamp_min(0).clamp_max(0) + a)
    _reject(lambda m, w, x, a, g: g.relu().clamp_max(0) + a)
    _reject(lambda m, w, x, a, g: (-g.relu()).clamp_min(0) + a)
    _reject(lambda m, w, x, a, g: g.abs().clamp_max(0) + a)
    _reject(lambda m, w, x, a, g: g.sigmoid().clamp_min(1) + a)
    _reject(lambda m, w, x, a, g: g.tanh().clamp_min(1) + a)
    _reject(lambda m, w, x, a, g: torch.zeros_like(g) / g + a)

    # P0-07: Masked/broadcast replacement slicing & singleton softmax
    mk1 = torch.arange(4) < 1
    _reject(lambda m, w, x, a, g: torch.where(mk1, g, torch.zeros_like(g))[:, 1:])
    _reject(lambda m, w, x, a, g: (g * mk1)[:, 1:])
    _reject(lambda m, w, x, a, g: g.masked_fill(mk1, 0)[:, :1])
    _reject(lambda m, w, x, a, g: g[:, :1].softmax(-1) + a)

    # P0-08: Previous-step stale logits rejected in subsequent forward generation
    m8, _, x8, _ = _mk()
    sess8: dict[Any, Any] = {}
    q8a = Guard(*tables(m8, None), session_lm_taint=sess8)
    with q8a:
        saved8 = m8.lm_head(x8)
    q8b = Guard(*tables(m8, None), session_lm_taint=sess8)
    with q8b:
        y8 = saved8.clone()
    with pytest.raises(ValueError, match="readout bypass"):
        q8b.validate_output_logits(y8)

    # P1-01: _unsafe_view.out & unsafe_split.Tensor_out charge exact 64 B (no 0-B crossover bypass)
    m_v = nn.Module()
    m_v.lm_head = nn.Linear(4, 4, bias=False)
    m_v.register_buffer("buf", torch.ones(4, 4))
    qv = Guard(*tables(m_v, None))
    dv = torch.empty(4, 4)
    with qv:
        torch.ops.aten._unsafe_view.out(m_v.buf, [4, 4], out=dv)
        torch.ops.aten.unsafe_split.Tensor_out(m_v.buf, 2, 0, out=list(dv.chunk(2)))
    assert qv.bb_read_bytes == 128

    # P1-02: Prohibited tag=2 source copy_ rejected BEFORE mutating CPU dst
    m_c, _, x_c, _ = _mk()
    qc = Guard(*tables(m_c, None))
    dst_c = torch.zeros((4, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="consumed during forward pass"):
        with qc:
            gc_l = m_c.lm_head(x_c)
            dst_c.copy_(gc_l.double())
    assert torch.equal(dst_c, torch.zeros((4, 4), dtype=torch.float64))

    # P1-03: Legitimate scalar-branch torch.where(g > -100, g, -inf / 0.0) PASSES (CPU + 4 FakeCUDA)
    m_s, _, x_s, _ = _mk()
    qs = Guard(*tables(m_s, None))
    with qs:
        gs = m_s.lm_head(x_s)
        ys1 = torch.where(gs > -100, gs, -torch.inf)
        ys2 = torch.where(gs > -100, gs, 0.0)
        ys3 = 30.0 * torch.tanh(gs / 30.0)
    qs.validate_output_logits(ys1)
    qs.validate_output_logits(ys2)
    qs.validate_output_logits(ys3)

    # P1-04: Offset-aware meta tensor erasure (g[0].zero_() rejects g, passes g[1:])
    mm = nn.Module()
    mm.lm_head = nn.Linear(4, 4, bias=False).to("meta")
    qm = Guard(*tables(mm, None))
    with qm:
        gm = mm.lm_head(torch.empty((4, 4), device="meta"))
        gm[0].zero_()
    qm.validate_output_logits(gm[1:])
    with pytest.raises(ValueError, match="readout bypass"):
        qm.validate_output_logits(gm)

    # P1-06: Revoked step-ID copy stays untrusted after reallocating resize_
    m6 = nn.Module()
    m6.embed_tokens = nn.Embedding(8, 4)
    m6.lm_head = nn.Linear(4, 8, bias=False)
    m6.lm_head.weight = m6.embed_tokens.weight
    q6 = Guard(*tables(m6, None))
    ids6 = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    q6.set_step_input_ids(ids6)
    with q6:
        c6 = ids6.clone()
        c6.fill_(1)
        c6.resize_(1024)
        c6.resize_(4)
        emb6 = m6.embed_tokens(c6)
    assert q6._taint.inspect_tensor(emb6)[0] == (torch.float32, 4, 1)

    # P1-05, P1-07, P1-08 (reduced cache witness), & P1-09 (full FakeCUDA recipe) across all 4 dtypes!
    class _CacheLayer:
        def __init__(self, dev: str, dt: torch.dtype) -> None:
            self.k_buf = torch.zeros((1, 1, 4, 4), device=dev, dtype=dt)
            self.v_buf = torch.zeros((1, 1, 4, 4), device=dev, dtype=dt)
            self.is_exact_const = torch.zeros((4, 4), device=dev, dtype=torch.bool)

    class _CacheObj:
        def __init__(self, dev: str, dt: torch.dtype) -> None:
            self.layers = [_CacheLayer(dev, dt)]

    rec_fcfg = TranspileRecipeConfigV80(
        apply_hadamard=False,
        mtp_config=MTPConfigV80(
            gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=16, vocab_chunk_size=16, damped_steps=2
        ),
        decode_config=SelfSpecDecodeConfigV80(
            max_new_tokens=2, gamma=2, vocab_cap=16, init_vocab_cap=8, temperature=0.0
        ),
        verify_greedy_parity=True,
        restore_model_after_run=True,
    )
    for fdt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda"):
            mf = nn.Module()
            mf.embed_tokens = nn.Embedding(8, 4, dtype=fdt)
            mf.lm_head = nn.Linear(4, 8, bias=False, dtype=fdt)
            mf.lm_head.weight = mf.embed_tokens.weight
            mf.register_buffer("src32", torch.ones(32, dtype=fdt))
            cc = _CacheObj("cuda", fdt)
            sess_f: dict[Any, Any] = {}
            ids_f = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
            qf1 = Guard(*tables(mf, cc), session_lm_taint=sess_f)
            qf1.set_step_input_ids(ids_f)
            with qf1:
                cc.layers[0].is_exact_const.copy_(mf.embed_tokens(ids_f) > 0)
            qf2 = Guard(*tables(mf, cc), session_lm_taint=sess_f)
            qf2.set_step_input_ids(ids_f)
            with qf2:
                sel_f = cc.layers[0].is_exact_const.index_select(0, ids_f)
                assert (sel_f & sel_f).shape == (4, 4)
                _ = torch.zeros((1, 4), dtype=fdt).masked_scatter(torch.ones((4, 4), dtype=torch.bool), mf.src32)
                gf = mf.lm_head(torch.empty((4, 4), dtype=fdt))
                zf = torch.zeros(2, dtype=fdt)
                zf[1].fill_(1)
                ok_f = gf * (zf[1] + 0)
                ok_sw = torch.where(gf > -100, gf, -torch.inf)
                bad_f = gf * zf[0]
            assert qf2.bb_read_bytes == 16 * fdt.itemsize  # P1-07 capped at out.numel()=16
            qf2.validate_output_logits(ok_f)
            qf2.validate_output_logits(ok_sw)
            with pytest.raises(ValueError, match="missing lm_head provenance"):
                qf2.validate_output_logits(bad_f)
            # P1-09: Full FakeCUDA recipe completes cleanly with parity=None
            mq = MiniQwen2ForCausalLMV80(_CFG_M, dtype=fdt).eval()
            pf = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int64)
            art_f = run_lean_guided_transpile_v80(mq, pf, pf, config=rec_fcfg, model_id=f"fake-{fdt}")
            assert art_f.spec_vs_installed_target_parity_exact is None and art_f.original_dense_parity_exact is None

    # P2-01: projected_q_on_support_v80 & sliced_exact_metrics_v80 finite/non-degenerate domain validation
    for bad_z, bad_m in (
        (torch.tensor([float("inf"), 0.0]), torch.ones(2, dtype=torch.bool)),
        (torch.tensor([float("nan"), 0.0]), torch.ones(2, dtype=torch.bool)),
        (torch.tensor([float("-inf"), float("-inf")]), torch.ones(2, dtype=torch.bool)),
        (torch.tensor([float("-inf"), 0.0]), torch.tensor([True, False])),
    ):
        with pytest.raises(ValueError):
            projected_q_on_support_v80(bad_z, bad_m)
    res_fin = sliced_exact_metrics_v80(torch.tensor([float("-inf"), 0.0]), torch.ones(2, dtype=torch.bool))
    assert bool(res_fin["valid"].item()) is True and float(res_fin["tv"].item()) == 0.0
